"""19.5: pooled move-kind model and leave-one-design-out evaluation."""
import json

from zuspec.synth.explore import pool


def _pt(opts, area, cyc, per, t=1.0):
    return {"opts": opts, "area": area, "cyc_p70": cyc, "period": per, "target": t, "check": "pass"}


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_kind():
    assert pool.kind("depth:rd_addr.desc=0h:len") == "depth=0h"
    assert pool.kind("depth:ram.r=2") == "depth=2"
    assert pool.kind("rate:all") == "rate:all" and pool.kind("rate:a.x>y") == "rate"
    assert pool.kind("fix:13a") == "fix:13a" and pool.kind("cstate:a.b") == "cstate"


def test_variant_names(tmp_path):
    assert pool.variant_of("/x/ahead_ad_rd_s_r_r1p.points.jsonl") == "ahead_ad_rd_s_r"
    assert pool.variant_of("/x/_plain_r0.points.jsonl") == "_plain"
    d = tmp_path / "run"
    d.mkdir()
    _write(d / "bypass_m_r0.points.jsonl", [_pt([], 100, 2, 1), _pt(["depth:a.x=0"], 90, 2, 1)])
    _write(d / "split_m_r0.points.jsonl", [_pt([], 80, 1, 1)])
    pts = pool.load_sources([("d", str(d))])
    # bypass is an option variant: pooled with plain; split is a structural base of its own
    assert {k[1] for k in pts} == {"_plain", "split_m"}


def test_lodo(tmp_path):
    srcs = []
    for i, (d, da) in enumerate((("a", -10), ("b", -20), ("c", -30))):
        rows = [_pt([], 100, 2, 1), _pt(["depth:m.x=0"], 100 + da, 2, 1),
                _pt(["depth:m.y=0"], 100 + da, 2, 1)]
        srcs.append((d, _write(tmp_path / f"{d}.jsonl", rows)))
    pts = pool.load_sources(srcs)
    r = pool.lodo(pts)
    # design a held out: b and c say -25 % -> error 15 pp; own model needs the same move name twice
    assert r["err"]["a"]["pooled"]["area"] == [15.0, 15.0]
    assert r["err"]["a"]["own"]["area"] == []
    assert r["err"]["a"]["sign"]["area"] == [1.0, 1.0]
    assert "Leave-one-design-out" in pool.report(pts)


def test_snapshot_label_star(tmp_path):
    rows = [dict(_pt([], 100, 2, 1), design="a"), dict(_pt(["depth:m.x=0"], 90, 2, 1), design="b"),
            _pt([], 50, 2, 1)]                                    # no design field: skipped under "*"
    pts = pool.load_sources([("*", _write(tmp_path / "snap.jsonl", rows))])
    assert sorted(k[0] for k in pts) == ["a", "b"]


def test_rank_pooled_area_tiebreak():
    """A design with no own model: pooled area orders variants only after simulated cycles."""
    from zuspec.synth.explore import portfolio_loop as PL
    from zuspec.synth.explore.portfolio import Variant
    rows = []
    for d in ("a", "b"):                                         # depth=0 shrinks, depth=2 grows, in both designs
        rows += [dict(_pt([], 100, 2, 1), design=d), dict(_pt(["depth:m.x=0"], 90, 2, 1), design=d),
                 dict(_pt(["depth:m.y=0"], 90, 2, 1), design=d), dict(_pt(["depth:m.x=2"], 120, 2, 1), design=d),
                 dict(_pt(["depth:m.y=2"], 120, 2, 1), design=d)]
    pts = {(r["design"], "_plain", frozenset(r["opts"]), 1.0): dict(r, variant="_plain") for r in rows}
    pm = pool.PoolModel(pts, ["a", "b"])
    base = {"opts": [], "area": 1000.0, "cyc_p70": 4.0, "period": 4.0, "t70": 16.0}
    vs = [Variant("grow", ["depth:q.r=2"], "D4", ""), Variant("shrink", ["depth:q.s=0"], "D4", ""),
          Variant("fewer", ["depth:q.t=2"], "D4", ""), Variant("split_q", ["split:q"], "D1", "")]
    cyc = {"grow": 400, "shrink": 400, "fewer": 300, "split_q": 400}
    r = {x["name"]: x for x in PL.rank(vs, cyc, 400, base, 4.0, 20.0, pooled=pm)}
    assert r["grow"]["area_src"] == "pooled" and r["grow"]["area_pooled"] == 1200.0
    assert r["shrink"]["area_pooled"] == 900.0 and r["grow"]["area_pred"] == 1000.0
    assert r["split_q"]["area_src"] == "base" and "area_pooled" not in r["split_q"]
    names = [x["name"] for x in PL.rank(vs, cyc, 400, base, 4.0, 20.0, pooled=pm)]
    # fewer cycles first despite growing; then shrink < _plain/split (base) < grow
    assert names == ["fewer", "shrink", "_plain", "split_q", "grow"]
