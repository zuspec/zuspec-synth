"""Exploration database v0 (zuspec.synth.explore.db)."""
import copy
import json

import pytest

from zuspec.synth.explore.db import (ExploreDB, check_record, eval_key,
                                     inputs_from_qor, sha256_rtl, _main)


def _qor(platform="sky130hd", fidelity="F2", period=1500, lib="aa" * 32,
         sdc="bb" * 32, status="ok", wns=-12.5):
    return {
        "schema": "qor/v0", "design": "gcd", "status": status,
        "clock_target_ps": period, "cell_area_um2": 2489.0, "cell_count": 253,
        "ff_count": 35, "wns_ps": wns, "tns_ps": -100.0, "platform": platform,
        "run": {"task": "orfs.SynthReport", "fidelity": fidelity,
                "platform": platform, "liberty_sha256": lib,
                "script_sha256": "cc" * 32,
                "tools": {"yosys": "Yosys 0.71", "openroad": "26Q4"},
                "constraints": {"clock_period_ps": period, "sdc": "c.sdc",
                                "sdc_sha256": sdc},
                "knobs": {"abc_clock_period_ps": str(period)}},
    }


@pytest.fixture
def rtl(tmp_path):
    d = tmp_path / "rtl"
    d.mkdir()
    (d / "gcd.v").write_text("module gcd(); endmodule\n")
    return d


def test_rtl_hash_ignores_directory(tmp_path, rtl):
    other = tmp_path / "copy"
    other.mkdir()
    (other / "gcd.v").write_text((rtl / "gcd.v").read_text())
    assert sha256_rtl([str(rtl)]) == sha256_rtl([str(other / "gcd.v")])
    (other / "gcd.v").write_text("module gcd(input a); endmodule\n")
    assert sha256_rtl([str(rtl)]) != sha256_rtl([str(other)])


def test_key_depends_on_platform_and_liberty():
    q = _qor()
    base = inputs_from_qor(q, "r" * 64)
    k = eval_key(base)
    assert k == eval_key(copy.deepcopy(base))
    for f, v in (("platform", "asap7"), ("liberty_sha256", "dd" * 32),
                 ("fidelity", "F3"), ("seed", 1), ("rtl_sha256", "s" * 64)):
        alt = dict(base)
        alt[f] = v
        assert eval_key(alt) != k, f
    alt = copy.deepcopy(base)
    alt["constraints"]["clock_period_ps"] = 1400
    assert eval_key(alt) != k


def test_key_rejects_missing_and_unknown_fields():
    base = inputs_from_qor(_qor(), "r" * 64)
    with pytest.raises(ValueError):
        eval_key({k: v for k, v in base.items() if k != "seed"})
    with pytest.raises(ValueError):
        eval_key(dict(base, extra=1))


def test_add_lookup_roundtrip(tmp_path):
    db = ExploreDB(str(tmp_path / "db" / "x.sqlite"))
    assert db.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    did = db.design("gcd")
    assert db.design("gcd") == did
    vid = db.variant(did, "r" * 64)
    assert db.variant(did, "r" * 64) == vid
    inputs = inputs_from_qor(_qor(), "r" * 64)
    key = db.add_evaluation(vid, inputs, _qor(), runtime_s=5.0)
    e = db.lookup(key)
    assert e["wns_ps"] == -12.5 and e["cell_count"] == 253
    assert e["qor"]["run"]["platform"] == "sky130hd"
    assert e["inputs"] == inputs
    with pytest.raises(ValueError):
        db.add_evaluation(vid, inputs, _qor())
    db.add_evaluation(vid, inputs, _qor(wns=-1.0), replace=True)
    assert db.lookup(key)["wns_ps"] == -1.0
    assert db.lookup("0" * 64) is None
    db.close()


def test_failed_evaluation_is_stored(tmp_path):
    db = ExploreDB(str(tmp_path / "x.sqlite"))
    vid = db.variant(db.design("gcd"), "r" * 64)
    q = _qor(status="error", wns=None)
    q["failed_stage"] = "place"
    key = db.add_evaluation(vid, inputs_from_qor(q, "r" * 64), q)
    e = db.lookup(key)
    assert e["status"] == "error" and e["failed_stage"] == "place"


def test_stale_record_is_refused(tmp_path):
    """A sky130 qor.json read back for an asap7 request (shared rundir)
    must not be stored under the asap7 key."""
    db = ExploreDB(str(tmp_path / "x.sqlite"))
    vid = db.variant(db.design("gcd"), "r" * 64)
    want = inputs_from_qor(_qor(platform="asap7", lib="ee" * 32, period=400), "r" * 64)
    stale = _qor()
    assert check_record(stale, want)
    with pytest.raises(ValueError):
        db.add_evaluation(vid, want, stale)
    assert db.lookup(eval_key(want)) is None


def test_variant_rtl_conflict(tmp_path):
    db = ExploreDB(str(tmp_path / "x.sqlite"))
    did = db.design("gcd")
    db.variant(did, "r" * 64, {"ii": 1})
    assert db.variant(did, "s" * 64, {"ii": 2}) != db.variant(did, "r" * 64, {"ii": 1})
    with pytest.raises(ValueError):
        db.variant(did, "s" * 64, {"ii": 1})


def test_import_qor_twice_is_noop(tmp_path, rtl):
    p = tmp_path / "qor.json"
    p.write_text(json.dumps(_qor()))
    dbp = str(tmp_path / "x.sqlite")
    with ExploreDB(dbp) as db:
        k1 = db.import_qor(str(p), [str(rtl)])
        k2 = db.import_qor(str(p), [str(rtl)])
        assert k1 == k2
        assert len(db.evaluations()) == 1
        assert db.evaluations("gcd")[0]["design"] == "gcd"
    # Reopen: data persists; CLI list works.
    assert _main(["--db", dbp, "list"]) == 0
    with ExploreDB(dbp) as db:
        assert db.lookup(k1) is not None
