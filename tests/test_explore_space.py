"""Option spaces and variant copies (zuspec.synth.explore.space)."""
import json
import shutil

import pytest

from zuspec.synth.explore import perturb as pt
from zuspec.synth.explore import space as sp
from zuspec.synth.explore.db import ExploreDB

RTL = """module top #(
    parameter WIDTH = 8,
    parameter ARCH = "ripple",  // which adder
    parameter integer STAGES = 0
) (input wire clk, input wire [WIDTH-1:0] a, output reg [WIDTH-1:0] y);
  generate if (STAGES > 2) begin : g_bad
    nosuch_module u ();
  end endgenerate
  always @(posedge clk) y <= (ARCH == "ks") ? a + 1'b1 : a - 1'b1;
endmodule
module helper #(parameter WIDTH = 1) (); endmodule
"""
SPACE = {
    "params": {
        "ARCH": {"domain": ["ripple", "ks"], "kind": "implementation"},
        "WIDTH": {"domain": [8, 16], "kind": "functional"},
        "STAGES": {"domain": [0, 1, 3], "kind": "implementation", "latency": True},
    },
    "legal": ["not (ARCH == 'ripple' and STAGES > 0)"],
}


@pytest.fixture
def flow(tmp_path):
    d = tmp_path / "designs" / "top"
    (d / "tb").mkdir(parents=True)
    (d / "top.v").write_text(RTL)
    (d / "constraint.sdc").write_text("current_design top\n")
    (d / "tb" / "tb.v").write_text("module tb; top dut(); endmodule\n")
    (d / "space.json").write_text(json.dumps(SPACE))
    return str(tmp_path)


def test_points_legality(flow):
    s = sp.Space.load(flow, "top")
    pts = list(s.points())
    assert len(pts) == 2 * 2 + 2 * 1 * 2  # ks: 3 stages x 2 widths; ripple: 1 x 2
    assert all(not (p["ARCH"] == "ripple" and p["STAGES"]) for p in pts)
    assert len(list(s.points({"WIDTH": 16}))) == 4
    assert s.names("functional") == ["WIDTH"]
    with pytest.raises(ValueError):
        sp.Space("x", {"params": {"A": {"domain": [1], "kind": "free"}}})


def test_emit_variant(flow):
    ch = {"ARCH": "ks", "WIDTH": 16, "STAGES": 1}
    n = sp.emit_variant(flow, "top", ch)
    assert n == sp.variant_name("top", ch) and n.startswith("top__v")
    d = "%s/designs/%s" % (flow, n)
    v = open("%s/%s.v" % (d, n)).read()
    assert "module %s #(" % n in v
    assert "parameter WIDTH = 16," in v
    assert 'parameter ARCH = "ks",  // which adder' in v
    assert "parameter integer STAGES = 1\n" in v
    assert "module helper #(parameter WIDTH = 1)" in v  # other modules untouched
    assert open(d + "/constraint.sdc").read() == "current_design %s\n" % n
    assert open(d + "/tb/tb.v").read().startswith('`define P_ARCH "ks"\n')
    vj = sp.read_variant(flow, n)
    assert vj["base"] == "top" and vj["choices"] == ch
    assert vj["space_sha256"] == sp.Space.load(flow, "top").sha256
    # perturbed copy of a variant keeps variant.json
    p = pt.perturb(flow, n, 1)
    assert sp.read_variant(flow, p) == vj


def test_derived(flow):
    doc = dict(SPACE, derived={"bits_per_cycle": "WIDTH", "latency": "1 + STAGES"})
    open("%s/designs/top/space.json" % flow, "w").write(json.dumps(doc))
    ch = {"ARCH": "ks", "WIDTH": 16, "STAGES": 3}
    assert sp.Space.load(flow, "top").derived(ch) == {"bits_per_cycle": 16, "latency": 4}
    vj = sp.read_variant(flow, sp.emit_variant(flow, "top", ch))
    assert vj["derived"] == {"bits_per_cycle": 16, "latency": 4}
    # a space without derived writes none
    assert "derived" not in sp.Space("top", SPACE).doc


def test_unknown_parameter(flow):
    with pytest.raises(ValueError):
        sp.set_top(RTL, "top", "t2", {"DEPTH": 4})
    with pytest.raises(ValueError):
        sp.emit_variant(flow, "top", {"DEPTH": 4})


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="no iverilog")
def test_elaborate_and_illegal(flow, tmp_path):
    db = ExploreDB(str(tmp_path / "x.sqlite"))
    s = sp.Space.load(flow, "top")
    db.add_space("top", s.sha256, s.doc)
    ok_n = sp.emit_variant(flow, "top", {"ARCH": "ks", "WIDTH": 8, "STAGES": 1})
    bad_ch = {"ARCH": "ks", "WIDTH": 8, "STAGES": 3}
    bad_n = sp.emit_variant(flow, "top", bad_ch)
    assert sp.elaborate(flow, ok_n)[0]
    ok, msg = sp.elaborate(flow, bad_n)
    assert not ok and msg
    db.add_illegal(s.sha256, bad_ch, "elaborate", msg)
    assert [r["choices"] for r in db.illegal(s.sha256)] == [bad_ch]


def test_sweep_stubbed(flow, tmp_path, monkeypatch):
    """Sweep: illegal point skipped, k replicates, F3 only near the front, resumable."""
    from zuspec.synth.explore import sweep as sw
    truth = {("ripple", 0): (1000, 100.0), ("ks", 0): (800, 200.0), ("ks", 1): (1100, 300.0)}
    calls = []

    def ev(db, fd, name, rung, pdk, p, seed=0, core_utilization=40):
        ch = sp.read_variant(fd, name)["choices"]
        tm, area = truth[(ch["ARCH"], ch["STAGES"])]
        calls.append((name, rung, p))
        return ({"status": "ok", "wns_ps": float(p - tm), "cell_area_um2": area,
                 "runtime_s": 2.0}, False)
    monkeypatch.setattr(sw._ev, "evaluate", ev)
    db = ExploreDB(str(tmp_path / "x.sqlite"))
    res = sw.sweep(db, flow, "top", "sky130hd", 1500, k2=2, k3=3, fixed={"WIDTH": 8})
    assert res["illegal"] == 1 and res["evaluated"] == 3 and not res["sampled"]
    by = {(p["choices"]["ARCH"], p["choices"]["STAGES"]): p for p in res["points"]}
    assert by[("ks", 0)]["F2"]["period"] == 800 and by[("ks", 0)]["F2"]["k"] == 2
    assert by[("ks", 0)]["front_F2"] and by[("ripple", 0)]["front_F2"]
    assert not by[("ks", 1)]["near_front_F2"] and "F3" not in by[("ks", 1)]
    assert by[("ripple", 0)]["F3"]["k"] == 3
    assert {c[1] for c in calls if "__p2" in c[0]} == {"F3"}
    assert res["tool_time_s"] > 0
    assert "| ARCH=ks STAGES=0 WIDTH=8 | 800 (0.0%) | 800.0 (0.0%) |" in sw.table(res)
    # Rerun: illegal point not re-elaborated, copies reused; budget stops early.
    monkeypatch.setattr(sw._sp, "elaborate", lambda *a: pytest.fail("re-elaborated"))
    monkeypatch.setattr(sw._nz._pt, "perturb", lambda *a, **k: pytest.fail("re-perturbed"))
    res2 = sw.sweep(db, flow, "top", "sky130hd", 1500, k2=2, k3=3,
                    fixed={"WIDTH": 8}, budget_h=1e-4)
    assert res2["sampled"] and res2["evaluated"] < 3


def test_sweep_at_period(flow, tmp_path, monkeypatch):
    """At-period mode: one run per replicate at the target, infeasible points
    off the front, prior skips known-slow configs, timeouts counted."""
    from zuspec.synth.explore import sweep as sw
    truth = {("ripple", 0): (1000, 100.0), ("ks", 0): (800, 200.0), ("ks", 1): (1100, 300.0)}
    calls = []

    def ev(db, fd, name, rung, pdk, p, seed=0, core_utilization=40):
        ch = sp.read_variant(fd, name)["choices"]
        tm, area = truth[(ch["ARCH"], ch["STAGES"])]
        calls.append((name, rung, p))
        if ch["ARCH"] == "ks" and ch["STAGES"] == 0 and seed == 1:
            return ({"status": "timeout", "wns_ps": None, "cell_area_um2": None,
                     "runtime_s": 9.0}, False)
        return ({"status": "ok", "wns_ps": float(p - tm), "cell_area_um2": area,
                 "runtime_s": 2.0}, False)
    monkeypatch.setattr(sw._ev, "evaluate", ev)
    db = ExploreDB(str(tmp_path / "x.sqlite"))
    ks1 = sp.variant_name("top", {"ARCH": "ks", "STAGES": 1, "WIDTH": 8})
    res = sw.sweep(db, flow, "top", "sky130hd", 900, k2=3, k3=3, fixed={"WIDTH": 8},
                   at_period=True, prior={ks1: 1200.0})
    assert {c[2] for c in calls} == {900} and res["mode"] == "at_period"
    assert [q["name"] for q in res["skipped"]] == [ks1] and not res["sampled"]
    by = {(p["choices"]["ARCH"], p["choices"]["STAGES"]): p for p in res["points"]}
    ks, rp = by[("ks", 0)]["F2"], by[("ripple", 0)]["F2"]
    assert ks["feasible"] and ks["met"] == 2 and ks["timeouts"] == 1 and ks["time"] == 900
    assert not rp["feasible"] and rp["time"] is None and rp["area"] == 100.0
    assert by[("ks", 0)]["front_F2"] and not by[("ripple", 0)]["near_front_F2"]
    assert by[("ks", 0)]["F3"]["k"] == 3 and "F3" not in by[("ripple", 0)]
    assert "Mode at_period" in sw.table(res)


def test_front_per_functional_group():
    from zuspec.synth.explore import sweep as sw
    def pt(g, t, a):
        return {"group": g, "F2": {"time": t, "area": a}}
    pts = [pt("w8", 100, 100), pt("w8", 200, 200), pt("w16", 300, 300)]
    assert sw.pareto(pts, "F2") == [True, False, True]


def test_fronts_picks_and_ties(tmp_path):
    from zuspec.synth.explore import fronts as fr

    def pt(name, arch, t, a):
        s = {"time": t, "area": a, "period": t}
        return {"name": name, "choices": {"ARCH": arch, "W": 8}, "group": '{"W":8}',
                "bits_per_cycle": 1.0, "F2": s, "F3": s,
                "F3_rows": [{"min_period_ps": t, "area_um2": a}]}
    d = {"design": "x", "pdk": "p", "period_ps": 1000,
         "band_F2_pct": {"time": 5.0, "area": 1.0}, "band_F3_pct": {"time": 5.0, "area": 1.0},
         "points": [pt("a", "small", 1000, 100), pt("b", "fast", 500, 300),
                    pt("c", "mid", 510, 150), pt("d", "tiny", 2000, 100.5)]}
    f = tmp_path / "s.json"
    f.write_text(json.dumps(d))
    rows = fr.analyse(str(f), str(tmp_path / "out"))
    r = rows[0]
    assert r["area"]["best"] == "ARCH=small" and r["area"]["ties"] == ["ARCH=tiny"]
    assert r["freq"]["best"] == "ARCH=fast" and r["freq"]["ties"] == ["ARCH=mid"]
    assert r["balanced"]["best"] == "ARCH=mid"
    assert (tmp_path / "out" / "x_W8_p.svg").exists()


def test_widthfit_heldout(tmp_path):
    import math
    from zuspec.synth.explore import widthfit as wf

    def pt(arch, w, area, period):
        return {"name": "addN__%s%d" % (arch, w), "choices": {"ARCH": arch, "WIDTH": w},
                "F2": {"area": area, "period": period, "time": period}}

    def sweep(points):
        return {"design": "addN", "pdk": "p", "band_F2_pct": {"time": 5.0, "area": 1.0},
                "points": points}
    # ripple: area 10W, period 100W; ks: area 5 W log2W + 50, period 300 log2W
    tr = [pt(a, w, *v) for w in (16, 32, 64) for a, v in
          (("ripple", (10 * w, 100 * w)), ("ks", (5 * w * math.log2(w) + 50, 300 * math.log2(w))))]
    he = [pt("ripple", 24, 240, 2400), pt("ks", 24, 5 * 24 * math.log2(24) + 50, 300 * math.log2(24) * 1.2)]
    (tmp_path / "t.json").write_text(json.dumps(sweep(tr)))
    (tmp_path / "h.json").write_text(json.dumps(sweep(he)))
    res = wf.analyse([str(tmp_path / "t.json")], [str(tmp_path / "h.json")])
    rows = {(r["family"], r["metric"]): r for r in res["rows"]}
    assert abs(rows[("ARCH=ripple", "area")]["prior_err_pct"]) < 1e-6
    assert abs(rows[("ARCH=ks", "area")]["prior_err_pct"]) < 1e-6
    assert rows[("ARCH=ks", "period")]["prior_in_band"] is False  # 20 % off
    picks = {p["metric"]: p for p in res["picks"]}
    assert picks["area"]["measured_best"] == ["ARCH=ripple"] and picks["area"]["prior_ok"]
    assert "WIDTH" in wf.markdown(res)
