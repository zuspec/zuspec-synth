"""gen.procs: random small processes (plan A0b) lower, and cover every feature."""
import random

import pytest

from gen.procs import FEATURES, gen_proc
from zuspec.synth.proc import ir as P
from zuspec.synth.proc import sched
from zuspec.synth.proc.lower import lower

SEEDS = range(50)


def test_deterministic():
    a = P.dump(gen_proc(random.Random(7)).design)
    b = P.dump(gen_proc(random.Random(7)).design)
    assert a == b
    assert a != P.dump(gen_proc(random.Random(8)).design)


@pytest.mark.parametrize("seed", SEEDS)
def test_lowers(seed):
    g = gen_proc(random.Random(seed))
    nl = lower(sched.schedule(g.design))
    assert nl.outputs


def test_features_covered():
    seen = set()
    for seed in SEEDS:
        seen |= gen_proc(random.Random(seed)).features
    des = {"trip16", "table", "rotate56"}
    assert seen == set(FEATURES) - des
    for seed in SEEDS:
        seen |= gen_proc(random.Random(seed), des=True).features
    assert seen == set(FEATURES)


def _twice(n):
    """``await until ~pi; (await until ~pi) * (n-1); r = ~r`` in a loop."""
    from gen.procs import V
    from zuspec.synth.proc import term as T
    clk, rst, pi = P.Var("clk", 1, "in"), P.Var("rst", 1, "in"), P.Var("pi", 1, "in")
    r = P.Var("r", 1)
    body = [P.Await(None, initial=True, label="top")]
    body += [P.Await(T.not_(V(pi)), label=f"w{k}") for k in range(n)]
    body += [P.Assign(r, T.not_(V(r)))]
    return P.Design("m", clk, rst, ports=[P.Port("r_o", 1, "out", r)],
                    vars=[clk, rst, pi, r], procs=[P.Proc("p", [P.Loop(body=body)])])


def test_await_that_never_stops():
    """Found by gen_proc seed 46: a second ``await until c`` right after a
    first never stops (c held), so it is no state; lowering all states at
    once still reached it and failed (KeyError). Same netlist as one await."""
    from zuspec.synth.proc.equiv import check_equiv
    one, two = lower(_twice(1)), lower(_twice(2))
    assert len(two.regs) == len(one.regs)
    assert check_equiv(one, two).equal


def test_no_pins():
    seen = set()
    for seed in range(20):
        g = gen_proc(random.Random(seed), pins=False)
        lower(sched.schedule(g.design))
        seen |= g.features
    assert not seen & {"pin_get", "pin_put", "await_pin"}
    assert {"get", "put", "wait_loop", "trip_loop"} <= seen
