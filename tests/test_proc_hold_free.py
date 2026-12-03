"""A private register holds where its value is never read (LowerOptions.
hold_free; lower._dead_private's ``free``), and ``Await.observe`` with a
net's ``fw_observed_at_awaits`` (fw-des ppa-plan Q3).

What a cycle leaves in a private register at an await where the next cycle
writes it before reading it is never read, so the lowering holds the
register there (an enable) rather than selecting that value. A net whose
assignment reads the register and is observed only at some awaits (a put's
data pin, valid only while the put waits) keeps it live at those awaits
only."""
import random

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.lower import LowerOptions, lower


def V(v: P.Var) -> T.Term:
    return T.var(v.name, v.w)


def C(x: int, w: int) -> T.Term:
    return T.const(x, w)


def _design(observe: bool = False):
    """loop { v = a; edge e1; o = v; v = 5; edge e2 }: v is read after e1
    only; the 5 it holds at e2 is never read (the cycle from e2 writes v
    first). With ``observe``, a net p = v + 1 is observed at e2."""
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    a = P.Var("a", 8, "in")
    o = P.Var("o", 8, "reg")
    v = P.Var("v", 8, "reg")
    vs = [clk, rst, a, o, v]
    e2 = P.Await(None, label="e2")
    d = P.Design("t", clk, rst, ports=[P.Port("o", 8, "out", o)], vars=vs)
    if observe:
        p = P.Var("p", 8, "net", attrs={"fw_observed_at_awaits": True})
        vs.append(p)
        d.assigns.append(P.Assign(p, T.add(V(v), C(1, 8))))
        d.ports.append(P.Port("p", 8, "out", p))
        e2.observe.append(T.add(V(v), C(1, 8)))
    d.procs = [P.Proc("run", [
        P.Await(None, initial=True),
        P.Loop([P.Assign(v, V(a)), P.Await(None, label="e1"),
                P.Assign(o, V(v)), P.Assign(v, C(5, 8)), e2])])]
    return d


def _consts(t, seen=None):
    seen = set() if seen is None else seen
    if t in seen:
        return set()
    seen.add(t)
    out = {(t.val, t.w)} if t.op == "const" else set()
    for x in t.args:
        out |= _consts(x, seen)
    return out


def _next(nl, name):
    return next(r.next for r in nl.regs if r.name == name)


def test_a_value_never_read_is_held():
    held = lower(_design())
    assert (5, 8) not in _consts(_next(held, "v")), _next(held, "v")
    kept = lower(_design(), LowerOptions(hold_free=False))
    assert (5, 8) in _consts(_next(kept, "v")), _next(kept, "v")
    # the same outputs, cycle for cycle
    assert _run(held) == _run(kept)


def test_an_observed_value_is_kept_where_observed():
    # p reads v and is observed at e2, where v is 5: v keeps the 5
    nl = lower(_design(observe=True))
    assert (5, 8) in _consts(_next(nl, "v")), _next(nl, "v")


def test_an_observed_net_does_not_pin_the_register_elsewhere():
    # Without fw_observed_at_awaits, the assign reads v at every cycle: v is
    # not private, so nothing is free (the 5 stays, as without hold_free).
    d = _design(observe=True)
    d.var("p").attrs.clear()
    nl = lower(d)
    assert (5, 8) in _consts(_next(nl, "v"))


def _ev(t, env):
    r = T.substitute(t, {x: T.const(env.get(x.name, 0), x.w) for x in T.leaves(t)})
    assert r.is_const, r
    return r.val


def _run(nl, cycles=40):
    rnd = random.Random(1)
    st = {r.name: r.init for r in nl.regs}
    outs = []
    for _ in range(cycles):
        env = dict(st, a=rnd.randrange(256), rst=0)
        outs.append(env["o"])
        st = {r.name: _ev(r.next, env) for r in nl.regs}
    return outs
