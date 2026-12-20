"""19.4a1: gate-log cycles, base point, rank/prune of explore.portfolio_loop."""
import os

from zuspec.synth.explore import portfolio_loop as PL
from zuspec.synth.explore.portfolio import Variant


def _w(d, name, text):
    p = os.path.join(d, name + ".log")
    open(p, "w").write(text)
    return p


def test_gate_cycles_formats(tmp_path):
    d = str(tmp_path)
    assert PL.gate_cycles(_w(d, "h", "REF SR SAME (10651)\ncycles ref CYCLES 23448 g CYCLES 34633\n")) == (34633, None)
    assert PL.gate_cycles(_w(d, "s", "cycles ref CYCLES 2147 src CYCLES 3674\n")) == (3674, None)
    assert PL.gate_cycles(_w(d, "m", "gate same 12/12 cycles cycles=10 cycles=20 cycles=5\n")) == (35, None)
    assert PL.gate_cycles(_w(d, "p", "spec 'a=2': got 40 cyc 355 (plain got 40 cyc 357) R SAME\n")) == (355, 357)
    assert PL.gate_cycles(_w(d, "r", "FW-E-NB-PORT ...\nREFUSED by emit\n# gate: refused\n")) == (None, None)
    assert PL._status(os.path.join(d, "r.log")) == "refused"
    assert PL._status(os.path.join(d, "h.log")) == "pass"
    assert PL._status(os.path.join(d, "none.log")) == "missing"


def test_rank_prunes_and_orders():
    base = {"opts": [], "area": 1000.0, "cyc_p70": 4.0, "period": 5.0, "t70": 20.0}
    vs = [Variant("slow", ["depth:a.x=2"], "D3", ""), Variant("fast", ["depth:a.y=0"], "D3", ""),
          Variant("gone", ["split:a"], "D1", "")]
    rows = PL.rank(vs, {"slow": 400, "fast": 300, "gone": None}, 400, base, period=4.0, t_star=14.0)
    names = [r["name"] for r in rows]
    # fast: 3.0 x 4.0 = 12 <= 14 kept; plain/slow: 16 > 14 pruned; gone: no cycles
    assert names[0] == "fast" and rows[0]["keep"] and abs(rows[0]["cyc_p70"] - 3.0) < 1e-9
    assert {r["name"]: r["keep"] for r in rows} == {"fast": True, "slow": False, PL.PLAIN: False, "gone": False}
    assert names == [r["name"] for r in PL.rank(vs, {"slow": 400, "fast": 300, "gone": None}, 400, base, 4.0, 14.0)]
    # inner-loop gain: best known cyc_p70 3.2 (< plain 4.0) -> plain floor 12.8 kept; fast 2.4 x 4 = 9.6
    rows = {r["name"]: r for r in PL.rank(vs, {"slow": 400, "fast": 300}, 400, base, 4.0, 14.0, best_cyc=3.2)}
    assert rows[PL.PLAIN]["keep"] and abs(rows["fast"]["t70_floor"] - 9.6) < 1e-9


def test_base_point_prefers_loop_target():
    pts = [{"opts": [], "area": 900, "period": 5, "cyc_p70": 2, "target": 3.0},
           {"opts": [], "area": 950, "period": 5, "cyc_p70": 2, "target": 4.9},
           {"opts": ["x"], "area": 800, "period": 4, "cyc_p70": 2, "target": 4.9}]
    assert PL.base_point(pts, 4.9)["area"] == 950
    assert PL.base_point(pts, None)["area"] == 900
    assert PL.best_period(pts) == 4


# 19.4a2: successive halving with a fake inner loop (a python script that writes points like loop.record)
FAKE = r'''
import json, os, sys
a = sys.argv[1:]
b = int(a[a.index("--max-iter") + 1])
opts = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] not in ("--max-iter", "--t70-max"))]
base = {"v:a": 100.0, "v:b": 90.0, "v:c": 120.0}
area = min([base[o] for o in opts if o in base] or [110.0])
start = [o for o in opts if o.startswith("it:")]
n0 = int(start[-1][3:]) if start else 0
with open(os.environ["POINTS"], "a") as f:
    for i in range(n0 + 1, n0 + b + 1):
        t70 = 9.0 if "v:c" in opts else 4.0
        f.write(json.dumps({"opts": [o for o in opts if not o.startswith("it:")] + ["it:%d" % i], "area": area - i,
                            "t70": t70, "check": "pass", "protocol": "v1"}) + "\n")
print("syntheses %d, screened 0" % b)
'''


def _fake_manifest(d):
    s = os.path.join(d, "fake.py")
    open(s, "w").write(FAKE)
    return {"design": "fake", "run": {"cmd": "python3 -I %s --t70-max {t_star}" % s}}


def _run(tmp_path, sub):
    out = os.path.join(str(tmp_path), sub)
    os.makedirs(out)
    m = _fake_manifest(str(tmp_path))
    entries = [(PL.PLAIN, []), ("a", ["v:a"]), ("b", ["v:b"]), ("c", ["v:c"])]
    return PL.halving(entries, PL.make_runner(m, str(tmp_path), 5.0, out, log=lambda *x: None), 5.0, b0=2, b_max=8,
                      log=lambda *x: None)


def test_halving_order_and_determinism(tmp_path):
    from zuspec.synth.explore import manifest as M
    if M.PROTOCOL != "v1":
        return
    r1 = _run(tmp_path, "o1")
    r0 = r1["rounds"][0]
    assert r0["b"] == 2 and r0["ran"] == [PL.PLAIN, "a", "b", "c"]
    assert r0["order"] == ["b", "a", PL.PLAIN, "c"]          # c misses T*: ranked last
    assert r0["kept"] == ["b", "a"]                           # plain runs in round 0 only
    assert r1["rounds"][1] == {"round": 1, "b": 4, "ran": ["b", "a"], "order": ["b", "a"], "kept": ["b"]}
    assert r1["rounds"][2]["b"] == 8 and r1["rounds"][2]["ran"] == ["b"]   # lone survivor gets b_max
    assert r1["winner"] == "b"
    vb = r1["variants"]["b"]
    assert [x["b"] for x in vb["runs"]] == [2, 4, 8]
    assert vb["runs"][1]["start"] == ["v:b", "it:2"]          # next round starts from the best point's options
    assert vb["best"]["area"] == 90.0 - 14 and vb["met"]
    assert r1["syntheses"] == 2 * 4 + 4 * 2 + 8
    r2 = _run(tmp_path, "o2")
    assert r2["rounds"] == r1["rounds"] and r2["winner"] == r1["winner"]
    assert not r1["variants"]["c"]["met"]


# 19.4a3: perturbation of a run that keeps nothing beyond its start
def test_perturb_candidates_order():
    pool = ["cstate:prod.o", "slot1:prod.o", "depth:cons.i=0", "depth:cons.i=1", "depth:prod.cmd=0"]
    cs = PL.perturb_candidates(["cstate:prod.o", "depth:cons.i=0"], pool, tried=[])
    assert cs[:2] == [["depth:cons.i=0", "slot1:prod.o"], ["cstate:prod.o", "depth:cons.i=1"]]  # swap 1, then ...
    assert cs[-1] == []                                                # ... drop 2
    assert ["depth:cons.i=0", "slot1:prod.o"] not in PL.perturb_candidates(
        ["cstate:prod.o", "depth:cons.i=0"], pool, tried=[["depth:cons.i=0", "slot1:prod.o"]])

    class M:   # model: predicts slot1 meets T*, depth:cons.i=1 misses, others unknown
        def predict(self, base, c):
            if "slot1:prod.o" in c:
                return {"missing": [], "t70": 1.0, "area": 200.0}
            if "depth:cons.i=1" in c:
                return {"missing": [], "t70": 9.0, "area": 100.0}
            return {"missing": ["x"], "t70": 0.0, "area": 0.0}
    cs = PL.perturb_candidates(["cstate:prod.o", "depth:cons.i=0"], pool, [], M(), {"opts": []}, 1.15)
    assert cs[0] == ["depth:cons.i=0", "slot1:prod.o"] and ["cstate:prod.o", "depth:cons.i=1"] not in cs


def test_halving_perturbs_stuck_variant():
    # "s" is stuck at area 150 from its start; its swap s:x -> t:x reaches area 50 (met)
    def run_one(name, opts, b, k):
        if "t:x" in opts:
            return [{"opts": sorted(opts), "area": 50.0, "t70": 1.0, "check": "pass", "protocol": "v1"}], b, 0.0
        if name == "s":
            return [{"opts": sorted(opts), "area": 150.0, "t70": 1.0, "check": "pass", "protocol": "v1"}], b, 0.0
        return [{"opts": sorted(opts) + ["it:%s" % k], "area": 100.0 - b, "t70": 1.0, "check": "pass",
                 "protocol": "v1"}], b, 0.0
    from zuspec.synth.explore import manifest as M
    if M.PROTOCOL != "v1":
        return
    ents = [("a", ["a:y"]), ("s", ["s:x"])]
    r = PL.halving(ents, run_one, 5.0, b0=2, b_max=4, log=lambda *x: None)
    assert r["winner"] == "a"                                          # without perturbation s loses
    r = PL.halving(ents, run_one, 5.0, b0=2, b_max=4, pool=["t:x"],
                   perturb=lambda st, known, tried: PL.perturb_candidates(st, known, tried), log=lambda *x: None)
    vs = r["variants"]["s"]
    assert [x.get("perturb", False) for x in vs["runs"]][:2] == [False, True] and vs["runs"][1]["start"] == ["t:x"]
    assert r["winner"] == "s" and vs["best"]["area"] == 50.0
    assert not any(x.get("perturb") for x in r["variants"]["a"]["runs"])


def test_runner_resume(tmp_path):
    from zuspec.synth.explore import manifest as M
    if M.PROTOCOL != "v1":
        return
    out = os.path.join(str(tmp_path), "o")
    os.makedirs(out)
    m = _fake_manifest(str(tmp_path))
    msgs = []
    r1 = PL.make_runner(m, str(tmp_path), 5.0, out, log=msgs.append)
    p1, n1, _ = r1("a", ["v:a"], 2, 0)
    lf = os.path.join(out, "a_r0.log")
    assert "# secs: " in open(lf).read()
    r2 = PL.make_runner(m, str(tmp_path), 5.0, out, log=msgs.append, resume=True)
    p2, n2, _ = r2("a", ["v:a"], 2, 0)
    assert (p2, n2) == (p1, n1) == (p1, 2) and "reused" in msgs[-1]
    p3, n3, _ = r2("a", ["v:a"], 3, 0)                       # other command: runs again
    assert n3 == 3 and "reused" not in msgs[-1]


def test_base_point_start():
    pts = [{"opts": ["a", "b"], "area": 500, "period": 1.0}, {"opts": ["b", "a"], "area": 450, "period": 1.0},
           {"opts": ["a"], "area": 400, "period": 1.0}]
    assert PL.base_point(pts, None) is None
    assert PL.base_point(pts, None, ["a", "b"])["area"] == 450


def test_drop_in_start():
    rows = [{"name": PL.PLAIN, "options": [], "keep": True}, {"name": "a", "options": ["x"], "keep": True},
            {"name": "b", "options": ["y"], "keep": True}]
    r = PL.drop_in_start(rows, ["x", "z"])
    assert [(x["name"], x["keep"]) for x in r] == [(PL.PLAIN, True), ("b", True), ("a", False)]
