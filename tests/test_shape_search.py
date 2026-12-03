"""Shape search (proc/shape_search.py) on a small 4-round loop: the curve and
the pick for a goal (plan D1.2)."""
from zuspec.synth.proc import sched
from zuspec.synth.proc.delay import DelayModel
from zuspec.synth.proc.lower import lower
from zuspec.synth.proc.pipeline import pipeline_loops
from zuspec.synth.proc.shape import Shape
from zuspec.synth.proc.shape_search import Goal, dominates, pareto, search, space

from test_proc_pipeline import _strip, chain, qdesign

M = DelayModel.load("ecp5-s6")
ROUNDS = 4


def build(s: Shape):
    """params: ii (0 = as written, one item per pass of the 4 rounds), latency."""
    p = dict(s.params)
    d = qdesign(chain, max(p["ii"], 1), p.get("latency"), rounds=ROUNDS)
    if p["ii"] == 0:
        return lower(sched.schedule(_strip(d)))
    return lower(sched.schedule(pipeline_loops(d, M if s.period_ns else None, s.period_ns)))


def cycles(s: Shape):
    ii = dict(s.params)["ii"]
    return ii if ii else ROUNDS + 4        # as written: get, 4 rounds, put (a guess, for rate)


def shapes():
    return (space(params={"ii": [0], "latency": [0]}, cycles=cycles)
            + space(params={"ii": [1, 2], "latency": [1, 3]}, cycles=cycles)
            # cut at a period: more stages, more area, a shorter period
            + space(params={"ii": [1]}, periods=(10.0, 15.0, 20.0), cycles=cycles))


def test_space_is_the_product():
    ss = space(params={"ii": [1, 2], "latency": [1, 3]}, periods=(None, 9.0), cycles=cycles)
    assert len(ss) == 8 and len({s.name for s in ss}) == 8
    assert {s.cycles for s in ss} == {1, 2}


def test_curve_and_pick_meet_the_goal():
    goal = Goal(rate=0.5)
    r = search(build, shapes(), M, goal)
    assert not r.failed, r.table()
    assert len(r.points) == 8
    # a real trade-off: along the curve, more area buys a shorter period
    assert len(r.curve) >= 3
    assert all(a.est.period_ns > b.est.period_ns for a, b in zip(r.curve, r.curve[1:]))
    # the curve: nothing on it is dominated, everything off it is
    assert all(not dominates(q, p) for p in r.curve for q in r.points)
    off = [p for p in r.points if p not in r.curve]
    assert all(any(dominates(q, p) for q in r.points) for p in off)
    # the pick meets the goal, is on the curve, and no cheaper shape meets it
    assert r.pick is not None and goal.met(r.pick.est), r.table()
    assert r.pick in r.curve
    assert all(p.est.lut4 >= r.pick.est.lut4 for p in r.points if goal.met(p.est))
    # rate 1 needs ii=1
    r1 = search(build, shapes(), M, Goal(rate=1.0))
    assert dict(r1.pick.shape.params)["ii"] == 1 and r1.pick in r1.curve
    # a slow-rate goal takes the cheapest shape of all
    r0 = search(build, shapes(), M, Goal(rate=0.01))
    assert r0.pick.est.lut4 == min(p.est.lut4 for p in r0.points)
    # a clock goal: the cheapest cut that meets it, not the deepest pipeline
    goal = Goal(period_ns=16.0, rate=1.0)
    rp = search(build, shapes(), M, goal)
    assert goal.met(rp.pick.est) and rp.pick in rp.curve, rp.table()
    assert rp.pick.shape.period_ns == 15.0


def test_unmet_goal_picks_nothing():
    r = search(build, shapes(), M, Goal(period_ns=0.01))
    assert r.pick is None and r.curve


def test_failed_shape_is_reported():
    def bad(s):
        raise ValueError("no")
    r = search(bad, [Shape(name="x")], M, Goal())
    assert r.failed and not r.points and r.pick is None
    assert pareto([]) == []
