"""Evaluation driver (zuspec.synth.explore.evaluate) with dfm stubbed out."""
import json
import os

import pytest

from zuspec.synth.explore import evaluate as ev
from zuspec.synth.explore.db import ExploreDB


def _inputs(platform="asap7"):
    return {"rtl_sha256": "r" * 64, "fidelity": "F2", "platform": platform,
            "liberty_sha256": "l" * 64,
            "constraints": {"clock_period_ps": 400, "sdc_sha256": "s" * 64},
            "knobs": {}, "tools": {"yosys": "y"}, "flow_sha256": "f" * 64,
            "seed": 0}


def _qor(platform):
    lib = "l" * 64 if platform == "asap7" else "x" * 64
    return {"schema": "qor/v0", "design": "gcd", "status": "ok",
            "cell_area_um2": 41.0, "platform": platform,
            "run": {"fidelity": "F2", "platform": platform,
                    "liberty_sha256": lib,
                    "constraints": {"clock_period_ps": 400, "sdc_sha256": "s" * 64}}}


@pytest.fixture
def flow(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "key_inputs", lambda *a, **k: _inputs())
    calls = []
    # First (non-forced) run leaves a stale sky130 qor.json; -f fixes it.
    def fake_dfm(flow_dir, task, pdk, period, extra, force, log):
        calls.append(force)
        d = os.path.join(flow_dir, "rundir", "rungs." + task)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "qor.json"), "w") as f:
            json.dump(_qor("asap7" if force else "sky130hd"), f)
        return 0
    monkeypatch.setattr(ev, "_dfm", fake_dfm)
    return str(tmp_path), calls


def test_miss_then_hit_and_stale_retry(flow, tmp_path):
    d, calls = flow
    with ExploreDB(str(tmp_path / "x.sqlite")) as db:
        e, hit = ev.evaluate(db, d, "gcd", "F2", "asap7", 400)
        assert not hit and calls == [False, True]
        assert e["platform"] == "asap7" and e["cell_area_um2"] == 41.0
        e2, hit = ev.evaluate(db, d, "gcd", "F2", "asap7", 400)
        assert hit and e2["key"] == e["key"] and calls == [False, True]


def test_always_stale_fails(flow, tmp_path, monkeypatch):
    d, calls = flow
    monkeypatch.setattr(ev, "_dfm", lambda fd, task, *a: (
        os.makedirs(os.path.join(fd, "rundir", "rungs." + task), exist_ok=True),
        open(os.path.join(fd, "rundir", "rungs." + task, "qor.json"), "w").write(
            json.dumps(_qor("sky130hd")))))
    with ExploreDB(str(tmp_path / "x.sqlite")) as db:
        with pytest.raises(ValueError):
            ev.evaluate(db, d, "gcd", "F2", "asap7", 400)
        assert db.evaluations() == []


def test_sha256_flow_skips_pycache(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    h = ev.sha256_flow([str(tmp_path)])
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"junk")
    assert ev.sha256_flow([str(tmp_path)]) == h
    (tmp_path / "a.py").write_text("x = 2\n")
    assert ev.sha256_flow([str(tmp_path)]) != h


def test_timeout_stored_as_timeout(flow, tmp_path, monkeypatch):
    d, calls = flow
    monkeypatch.setattr(ev, "_dfm", lambda *a: ev.TIMED_OUT)
    with ExploreDB(str(tmp_path / "x.sqlite")) as db:
        e, hit = ev.evaluate(db, d, "gcd", "F2", "asap7", 400)
        assert not hit and e["status"] == "timeout" and e["cell_area_um2"] is None
        e2, hit = ev.evaluate(db, d, "gcd", "F2", "asap7", 400)
        assert hit and e2["status"] == "timeout"


def test_dfm_killed_on_timeout(tmp_path, monkeypatch):
    b = tmp_path / "bin"
    b.mkdir()
    (b / "dfm").write_text("#!/bin/sh\nsleep 30 &\nwait\n")
    (b / "dfm").chmod(0o755)
    monkeypatch.setenv("PATH", "%s:%s" % (b, os.environ["PATH"]))
    monkeypatch.setattr(ev, "TIMEOUT_S", 0.5)
    import time
    t0 = time.monotonic()
    rc = ev._dfm(str(tmp_path), "f2", "sky130hd", 1000, [], False,
                 str(tmp_path / "log"))
    assert rc == ev.TIMED_OUT and time.monotonic() - t0 < 10
    assert "timeout" in (tmp_path / "log").read_text()
