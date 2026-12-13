"""Noise driver (zuspec.synth.explore.noise) with evaluate/perturb stubbed."""
import json
import os

from zuspec.synth.explore import noise as nz


def _fake_eval(true_min):
    calls = []

    def ev(db, flow, name, rung, pdk, p, seed=0):
        calls.append((name, rung, p, seed))
        tm = true_min[name]
        return ({"status": "ok", "wns_ps": float(p - tm),
                 "cell_area_um2": 1000.0 + (2000 - p) * 0.1, "cell_count": 100,
                 "logic_depth": 9, "runtime_s": 2.0}, False)
    return ev, calls


def test_min_period_bisection():
    ev, calls = _fake_eval({"d": 1234})
    r = nz.min_period(lambda p: ev(None, None, "d", "F2", "x", p)[0], 1500)
    # start-wns lands exactly on the limit; then a 5% step finds a failure.
    assert r["min_period_ps"] == 1234
    assert r["lo_fail_ps"] < 1234 and r["evals"] <= 6
    assert r["area_um2"] == 1000.0 + (2000 - 1234) * 0.1


def test_min_period_wns_noisy():
    # slack shrinks faster than the period (synthesis adapts): start-wns
    # (900) fails, then bracket and bisect to the true limit 1000.
    run = lambda p: {"status": "ok", "wns_ps": 1.2 * (p - 1000),
                     "cell_area_um2": 1.0, "runtime_s": 1.0}
    r = nz.min_period(run, 1500, tol=0.02, max_evals=8)
    assert 1000 <= r["min_period_ps"] <= 1000 * 1.03
    assert (r["min_period_ps"] - r["lo_fail_ps"]) / r["min_period_ps"] <= 0.02


def test_noise_reuses_copies(tmp_path, monkeypatch):
    flow = str(tmp_path)
    made = []

    def fake_perturb(fd, design, seed):
        d = os.path.join(fd, "designs", "%s__p%d" % (design, seed))
        os.makedirs(d)
        with open(os.path.join(d, "perturb.json"), "w") as f:
            json.dump({"period_factor": 1.1}, f)
        made.append(seed)
    monkeypatch.setattr(nz._pt, "perturb", fake_perturb)
    os.makedirs(os.path.join(flow, "designs", "d__p1"))   # existing copy
    ev, calls = _fake_eval({"d": 1200, "d__p1": 1210, "d__p2": 1190})
    monkeypatch.setattr(nz._ev, "evaluate", ev)
    rows = nz.noise(None, flow, "d", "F2", "sky130hd", 3, 1500)
    assert made == [2]
    assert [r["min_period_ps"] for r in rows] == [1200, 1210, 1190]
    assert {c[3] for c in calls} == {0, 1, 2}
    s = nz.summarize(rows)
    assert s["min_period_ps"]["median"] == 1200
    assert abs(s["min_period_ps"]["spread_pct"] - 100 * 20 / 1200) < 1e-9
    assert "| d | F2 | sky130hd | 3 |" in nz.table([("d", "F2", "sky130hd", 3, s)])
    # --fixed applies period_factor; F1 runs once at the given period.
    calls.clear()
    rows = nz.noise(None, flow, "d", "F2", "sky130hd", 3, 1000, fixed=True)
    assert [c[2] for c in calls] == [1000, 1000, 1100]   # p1 has no perturb.json
    calls.clear()
    rows = nz.noise(None, flow, "d", "F1", "sky130hd", 2, 1000)
    assert [c[2] for c in calls] == [1000, 1000] and rows[0]["depth"] == 9
