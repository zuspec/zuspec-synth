"""The delay engine (proc.sched.delay; fw-picorv32 impl-plan.md step 6).

Designs are ready/valid streams (as in test_proc_sched_random); the ``unit``
delay model costs every operator one level, so periods are in levels."""
import math
import shutil

import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import sched
from zuspec.synth.proc import term as T
from zuspec.synth.proc.delay import DelayModel
from zuspec.synth.proc.lower import lower, optimize
from zuspec.synth.proc.sched.delay import DelayEngine
from zuspec.synth.proc.threeaddr import ops, split_assign
from zuspec.synth.proc.timing import analyze

from test_proc_sched_random import K, Stream, V, cut, filt, merge, stream

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")

UNIT = DelayModel.load("unit")


def chain(k):
    """After a get, k adds in series (y_i = y_{i-1} + x), then a put."""
    s = Stream()
    x = s.reg("x")
    ys = [s.reg(f"y{i}") for i in range(k)]
    body, prev = [s.get("a", x)], x
    for y in ys:
        body.append(P.Assign(y, T.add(V(prev), V(x))))
        prev = y
    body.append(s.put(V(prev)))
    return s.design(body, "chain")


def arms(slow):
    """After a get, a branch on x[0]: one arm a chain of ``slow`` adds, the
    other one add; then a put of what the arm computed."""
    s = Stream()
    x, r = s.reg("x"), s.reg("r")
    ys = [s.reg(f"y{i}") for i in range(slow)]
    chain_, prev = [], x
    for y in ys:
        chain_.append(P.Assign(y, T.add(V(prev), V(x))))
        prev = y
    body = [s.get("a", x),
            P.If(T.slice_(V(x), 0, 1), chain_ + [P.Assign(r, V(prev))],
                 [P.Assign(r, T.add(V(x), K(1, 8)))]),
            s.put(V(r))]
    return s.design(body, "arms")


def one_expr(k):
    """After a get, one assignment of k adds in series, then a put."""
    s = Stream()
    x, y = s.reg("x"), s.reg("y")
    t = V(x)
    for i in range(k):
        t = T.add(t, T.xor(V(x), K(i + 1, 8)) if i % 2 else V(x))
    return s.design([s.get("a", x), P.Assign(y, t), s.put(V(y))], "one")


def states(d):
    """(states, worst state's arrival) of a schedule, lowered and analysed."""
    r = analyze(optimize(lower(sched.finish(d))), UNIT)
    ws = [st.worst.arrival for st in r.states if st.worst]
    return len(r.states), max(ws)


def edges_in(stmts, where=""):
    """{where: n} for the engine's edges (labels delay_*) by the list they're in."""
    out = {}
    for s in stmts:
        if isinstance(s, P.Await) and s.label.startswith("delay_"):
            out[where] = out.get(where, 0) + 1
        if isinstance(s, P.If):
            for k, v in edges_in(s.then, where + "/then").items():
                out[k] = out.get(k, 0) + v
            for k, v in edges_in(s.orelse, where + "/else").items():
                out[k] = out.get(k, 0) + v
        if isinstance(s, (P.Loop, P.Region)):
            for k, v in edges_in(s.body, where).items():
                out[k] = out.get(k, 0) + v
    return out


@pytest.mark.parametrize("period", [2, 3, 4, 5, 6, 9, 12])
def test_chain_cut_count(period):
    """k adds in series: the get's cycle has room for period - 1 of them (its
    writes are selected by the handshake), each later cycle for period."""
    k = 8
    s = sched.schedule(chain(k), f"delay:period={period}")
    want = max(0, math.ceil((k - (period - 1)) / period))
    assert DelayEngine.last.edges == want
    assert s.scheduled == f"delay:{period}"
    n, worst = states(s)
    assert worst <= period
    assert n == states(sched.schedule(chain(k)))[0] + want


def test_edge_in_the_slow_arm_only():
    d = arms(6)
    s = sched.schedule(d, "delay:period=4")
    where = edges_in(s.procs[0].body)
    assert set(where) == {"/then"} and where["/then"] >= 1
    assert states(s)[1] <= 4


def test_if_conversion_when_both_arms_fit():
    """Both arms fit: no edge, the branch stays in one cycle."""
    d = arms(3)
    s = sched.schedule(d, "delay:period=8")
    assert DelayEngine.last.edges == 0
    assert states(s)[0] == states(sched.schedule(d))[0]


@pytest.mark.parametrize("period", [2, 3, 5])
def test_one_slow_assignment_is_split(period):
    d = one_expr(8)
    s = sched.schedule(d, f"delay:period={period}")
    rep = DelayEngine.last
    assert rep.splits == 1 and rep.edges >= 1 and not rep.violations
    assert any(v.origin == "temporary" for v in s.vars if v.name.startswith("p_dly"))
    assert states(s)[1] <= period


def test_no_split_reports_it():
    sched.schedule(one_expr(8), "delay:period=3,split=0")
    rep = DelayEngine.last
    assert rep.splits == 0 and rep.violations
    assert any("assign y" in line for line in rep.lines())


def test_split_assign():
    x, y = P.Var("x", 8), P.Var("y", 8)
    a = P.Assign(y, T.add(T.add(V(x), V(x)), T.add(V(x), K(1, 8))), loc="f.sv:3")
    n = [0]

    def fresh(w):
        n[0] += 1
        return P.Var(f"t{n[0]}", w, origin="temporary")
    out = split_assign(a, fresh)
    assert [ops(s.value) for s in out] == [1, 1, 1]
    assert out[-1].var is y and all(s.loc == "f.sv:3" for s in out)
    one = P.Assign(y, T.add(V(x), V(x)))
    assert split_assign(one, fresh) == [one]


def test_timed_code_is_not_cut():
    """A put of a slow expression: the expression is the call's argument,
    evaluated inside the timed call, where no edge may go. It is reported,
    not cut and not split."""
    s = Stream()
    x = s.reg("x")
    slow = V(x)
    for _ in range(6):
        slow = T.add(slow, V(x))
    d = s.design([s.get("a", x), s.put(slow)], "tput")
    sched.schedule(d, "delay:period=3")
    rep = DelayEngine.last
    assert rep.edges == 0 and rep.splits == 0
    assert [v.what for v in rep.violations] == ["assign o_data"]


def test_netlist_check_includes_the_state_decode():
    """The default check holds the netlist's worst path, decode included: at
    2 levels no schedule of merge meets it, and the loop says so."""
    sched.schedule(merge(), "delay:period=2,rounds=2")
    rep = DelayEngine.last
    assert all(w > 2 for _, w in rep.rounds)


def test_options():
    with pytest.raises(ValueError, match="needs a period"):
        sched.schedule(chain(2), "delay")
    with pytest.raises(ValueError, match="unknown options"):
        sched.schedule(chain(2), "delay:period=3,bogus=1")
    with pytest.raises(ValueError, match="netlist or state"):
        sched.schedule(chain(2), "delay:period=3,check=x")
    s = sched.schedule(chain(4), "delay:3")
    assert s.scheduled == "delay:3"


def test_budget_loop_meets_the_period():
    """merge at 2 levels: the first round's estimate misses the shape the
    lowering gives the output handshake (3 levels); the second round, with
    the budget one level lower, meets the period. (check=state: in levels the
    state decode alone is more than 2.)"""
    s = sched.schedule(merge(), "delay:period=2,rounds=3,check=state")
    rep = DelayEngine.last
    assert [w for _, w in rep.rounds] == [3.0, 2.0]
    assert states(s)[1] <= 2


def test_budget_loop_stops_when_no_budget_changes_the_schedule():
    s = Stream()
    x = s.reg("x")
    slow = V(x)
    for _ in range(6):
        slow = T.add(slow, V(x))
    d = s.design([s.get("a", x), s.put(slow)], "tput")
    sched.schedule(d, "delay:period=3,rounds=5,check=state")
    rep = DelayEngine.last
    # the slow path is in the put: no budget changes the schedule, so the
    # loop lowers it once and stops
    assert len(rep.rounds) == 1 and rep.rounds[0][1] > 3
    assert rep.edges == 0 and [v.what for v in rep.violations] == ["assign o_data"]


@needs_iverilog
@pytest.mark.parametrize("make", [filt, merge, lambda: chain(8), lambda: arms(6)],
                         ids=["filt", "merge", "chain", "arms"])
@pytest.mark.parametrize("period", [2, 3, 4])
def test_streams_match_as_written(tmp_path, make, period):
    """Each design's output stream is as-written's, and every state meets the
    period by timing.analyze."""
    d = make()
    ref = stream(tmp_path, sched.schedule(d))
    assert len(ref["o"]) >= 40
    s = sched.schedule(d, f"delay:period={period},rounds=3,check=state")
    assert not DelayEngine.last.violations
    assert cut(stream(tmp_path, s)) == cut(ref)
    assert states(s)[1] <= period


def test_trace_maps_a_path_to_statements():
    """LowerOptions.trace: the terms on a timing path name the assignments
    that compute them, through the optimizer."""
    from zuspec.synth.proc.lower import LowerOptions
    d = chain(6)
    nl = optimize(lower(sched.finish(sched.schedule(d)), LowerOptions(trace=True)))
    rep = analyze(nl, UNIT)
    named = {x.var.name for st in rep.worst.path for x in nl.trace.get(st.term, [])
             if isinstance(x, P.Assign)}
    assert {"y4", "y5"} <= named


def test_traced_cut_goes_before_the_statement_that_splits_the_path():
    """No budget (place with an infinite one): the measured path at 4 levels
    maps back to the add whose cut leaves both halves within 4, and an edge
    goes before it."""
    from zuspec.synth.proc.sched.delay import _measure, _traced_cuts, place
    d = sched.schedule(chain(6))
    worst, nl, rep = _measure(d, UNIT)
    cuts = _traced_cuts(rep, nl, 4, UNIT)
    assert len(cuts) == 1
    s, edges, *_ = place(d, UNIT, float("inf"), forced=cuts)
    assert edges == 1
    assert _measure(sched.schedule(s), UNIT)[0] < worst


def test_budget_loop_uses_traced_cuts():
    s = sched.schedule(chain(8), "delay:period=4,rounds=3,check=netlist")
    rep = DelayEngine.last
    assert states(s)[1] <= 4
    assert rep.rounds


def test_merge_tails():
    """tails=1: per register, the arrival with the states merged less its
    worst single state's; the state register's under ""; raised only where
    higher."""
    from types import SimpleNamespace as N
    from zuspec.synth.proc.sched.delay import _merge_tails, _raise_tails
    from zuspec.synth.proc.timing import Endpoint, StateTiming
    E = lambda n, a: Endpoint(n, "reg", a, [])
    rep = N(states=[StateTiming("p", 0, "", "", [E("a", 5.0), E("p__state", 4.0)]),
                    StateTiming("p", 1, "", "", [E("a", 6.0), E("b", 3.0)])],
            registers=[E("a", 9.0), E("p__state", 7.0), E("b", 3.0)])
    nl = N(procs=[N(proc=N(name="p"), state_var="p__state")])
    new = _merge_tails(rep, nl)
    assert new == {"p": {"a": 3.0, "": 3.0}}
    tails = {"p": {"a": 4.0}}
    assert _raise_tails(tails, new) and tails == {"p": {"a": 4.0, "": 3.0}}
    assert not _raise_tails(tails, new)


def test_tails_option():
    """tails=1 is accepted; without a budget loop it changes nothing."""
    a = sched.schedule(chain(8), "delay:period=3")
    b = sched.schedule(chain(8), "delay:period=3,tails=1")
    assert states(a) == states(b)


def ladder(cheap_last=False, post=0):
    """After a get, two adds that fill its cycle, then an ``else if`` chain
    on x[1:0] whose three arms each add once more (so each is cut at its
    start at 3 levels); with *cheap_last* the last arm adds nothing (it
    fits). Then *post* adds of x in series, and a put of the result."""
    s = Stream()
    x, p, r = s.reg("x"), s.reg("p"), s.reg("r")
    last = [P.Assign(r, V(p))] if cheap_last else [P.Assign(r, T.add(V(p), K(3, 8)))]
    body = [s.get("a", x),
            P.Assign(p, T.add(T.add(V(x), V(x)), V(x))),
            P.If(T.slice_(V(x), 0, 1), [P.Assign(r, T.add(V(p), V(x)))],
                 [P.If(T.slice_(V(x), 1, 1), [P.Assign(r, T.add(V(p), K(1, 8)))], last)])]
    prev = r
    for i in range(post):
        y = s.reg(f"z{i}")
        body.append(P.Assign(y, T.add(V(prev), V(x))))
        prev = y
    return s.design(body + [s.put(V(prev))], "ladder")


def test_hoist_one_edge_before_the_chain():
    """Every arm cut at its start: hoist=1 puts one edge before the if
    instead, so the arms continue in one state; each path's cycles are the
    same (the states' count drops by the copies)."""
    a = sched.schedule(ladder(), "delay:period=3")
    assert DelayEngine.last.edges == 3
    assert set(edges_in(a.procs[0].body)) == {"/then", "/else/then", "/else/else"}
    b = sched.schedule(ladder(), "delay:period=3,hoist=1")
    assert DelayEngine.last.edges == 1
    assert set(edges_in(b.procs[0].body)) == {""}
    nb, worst = states(b)
    assert nb < states(a)[0] and worst <= 3


def test_hoist_walks_again():
    """After the hoist the arms' results meet in one state, a select the
    walk times; with three adds after the chain that needs two more edges
    there (as-placed, the per-arm states hid it: one edge after the chain)."""
    sched.schedule(ladder(post=3), "delay:period=3")
    assert DelayEngine.last.edges == 4
    s = sched.schedule(ladder(post=3), "delay:period=3,hoist=1")
    assert DelayEngine.last.edges == 3 and not DelayEngine.last.violations
    assert set(edges_in(s.procs[0].body)) == {""}
    assert states(s)[1] <= 3


def test_hoist_fraction():
    """Two of three arms cut: hoist=1 leaves them, hoist=0.5 hoists (the
    cheap arm then takes the edge too)."""
    a = sched.schedule(ladder(True), "delay:period=3,hoist=1")
    assert DelayEngine.last.edges == 2
    sched.schedule(ladder(True), "delay:period=3,hoist=0.5")
    assert DelayEngine.last.edges == 1


@needs_iverilog
@pytest.mark.parametrize("cheap,h", [(False, 1), (True, 0.5)])
def test_hoist_streams_match_as_written(tmp_path, cheap, h):
    d = ladder(cheap)
    ref = stream(tmp_path, sched.schedule(d))
    assert len(ref["o"]) >= 40
    s = sched.schedule(d, f"delay:period=3,hoist={h}")
    assert cut(stream(tmp_path, s)) == cut(ref)
