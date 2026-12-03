"""Term -> dv-solve encoding (zuspec.synth.solve.bv), checked op by op.

For each op and width, the operands are fixed to random values and the
solver's value of the result is compared with the Term library's own
constant folding of the same term.
"""
import random

import pytest

from zuspec.synth.proc import term as T
from zuspec.synth.solve import BVEncoder, UnsupportedTermOp, SAT, UNSAT

WIDTHS = [1, 7, 8, 33, 64, 65]


def _eval(t, env):
    """Value of *t* with var leaves set from *env* (folding by the Term library)."""
    r = T.substitute(t, {v: T.const(x, v.w) for v, x in env.items()})
    assert r.op == "const", f"did not fold: {r}"
    return r.val


def _rand(rng, w):
    # bias toward edge values
    return rng.choice([0, 1, (1 << w) - 1, 1 << (w - 1), rng.getrandbits(w)])


def _check_value(t, env):
    enc = BVEncoder()
    r = T.var("__r", t.w)
    for v, x in env.items():
        enc.assert_(T.eq(v, T.const(x, v.w)))
    enc.assert_(T.eq(r, t))
    st, model = enc.check()
    assert st == SAT, f"{t}: {st}"
    want = _eval(t, env)
    assert model[r] == want, f"{t} env={env}: solver {model[r]:#x} != {want:#x}"


def _binop(name):
    return {
        "and": lambda a, b: T.and_(a, b), "or": lambda a, b: T.or_(a, b),
        "xor": lambda a, b: T.xor(a, b), "add": T.add, "sub": T.sub, "mul": T.mul,
        "eq": T.eq, "ult": T.ult, "slt": T.slt,
        "concat": lambda a, b: T.concat(a, b),
    }[name]


@pytest.mark.parametrize("w", WIDTHS)
@pytest.mark.parametrize("op", ["and", "or", "xor", "add", "sub", "mul",
                                "eq", "ult", "slt", "concat"])
def test_binary(op, w):
    rng = random.Random(hash((op, w)) & 0xffff)
    x, y = T.var("x", w), T.var("y", w)
    t = _binop(op)(x, y)
    assert t.op == op
    for _ in range(4):
        _check_value(t, {x: _rand(rng, w), y: _rand(rng, w)})


@pytest.mark.parametrize("w", WIDTHS)
@pytest.mark.parametrize("op", ["not", "redor", "redand", "redxor"])
def test_unary(op, w):
    rng = random.Random(hash((op, w)) & 0xffff)
    x = T.var("x", w)
    t = {"not": T.not_, "redor": T.redor, "redand": T.redand, "redxor": T.redxor}[op](x)
    for _ in range(4):
        _check_value(t, {x: _rand(rng, w)})


@pytest.mark.parametrize("w", [w for w in WIDTHS if w > 1])
@pytest.mark.parametrize("op", ["shl", "lshr", "ashr"])
def test_shift(op, w):
    rng = random.Random(hash((op, w)) & 0xffff)
    x, n = T.var("x", w), T.var("n", 7)
    t = {"shl": T.shl, "lshr": T.lshr, "ashr": T.ashr}[op](x, n)
    assert t.op == op
    for _ in range(4):
        k = rng.choice([0, 1, w - 1, w, w + 1, rng.randrange(128)])
        _check_value(t, {x: _rand(rng, w), n: k})


@pytest.mark.parametrize("op", ["shl", "lshr", "ashr"])
def test_shift_computed_amount(op):
    # the amount wraps at its own width: 3'h7 + 1 == 0 (dv-solve 0.5.0 drops
    # the narrowing cast here unless the encoder masks it; found by A0b fuzz)
    x, i = T.var("x", 59), T.var("i", 3)
    f = {"shl": T.shl, "lshr": T.lshr, "ashr": T.ashr}[op]
    for c in (6, 7):
        _check_value(f(x, T.add(T.const(c, 3), i)), {x: (1 << 59) - 2, i: 1})
    _check_value(f(x, T.sub(T.const(0, 3), i)), {x: (1 << 59) - 2, i: 1})


@pytest.mark.parametrize("w", [w for w in WIDTHS if w > 2])
def test_slice_ite(w):
    rng = random.Random(w)
    x, y, c = T.var("x", w), T.var("y", w), T.var("c", 1)
    t = T.concat(T.slice_(x, 1, w - 2), T.ite(c, T.slice_(y, 0, 2), T.slice_(x, w - 2, 2)))
    for _ in range(4):
        _check_value(t, {x: _rand(rng, w), y: _rand(rng, w), c: rng.getrandbits(1)})


def test_arrays():
    a, i, v = T.var("a", 32), T.var("i", 3), T.var("v", 8)
    t = T.aread(T.awrite(a, i, v), T.const(1, 3), 8)
    rng = random.Random(3)
    for _ in range(6):
        _check_value(t, {a: rng.getrandbits(32), i: rng.randrange(8), v: rng.getrandbits(8)})


def test_unsat_identities():
    for w in (8, 65):
        a, b = T.var("a", w), T.var("b", w)
        enc = BVEncoder()
        enc.assert_(T.ne(T.xor(a, T.not_(a)), T.ones(w)))
        assert enc.check()[0] == UNSAT
        # a+b == b+a: build the second order by hand (add() sorts its args)
        enc = BVEncoder()
        enc.assert_(T.ne(T._mk("add", w, (a, b)), T._mk("add", w, (b, a))))
        assert enc.check()[0] == UNSAT
        enc = BVEncoder()
        enc.assert_(T.ne(T._mk("xor", w, (a, a)), T.const(0, w)))
        assert enc.check()[0] == UNSAT


def test_sat_model():
    x, y = T.var("x", 16), T.var("y", 16)
    enc = BVEncoder()
    enc.assert_(T.ult(x, y))
    enc.assert_(T.ult(T.const(1000, 16), x))
    st, m = enc.check()
    assert st == SAT
    assert 1000 < m[x] < m[y]


def test_unsupported():
    enc = BVEncoder()
    with pytest.raises(UnsupportedTermOp):
        enc.encode(T._mk("frob", 4, (T.var("x", 4),)))


# ---------------------------------------------------------------- session
from zuspec.synth.solve import Session, UNKNOWN  # noqa: E402


@pytest.mark.parametrize("timeout_s", [None, 30.0])
def test_session_assumptions(timeout_s):
    x, y = T.var("x", 8), T.var("y", 8)
    s = Session(timeout_s=timeout_s)
    s.add(T.ult(x, y))
    r = s.check()
    assert r.sat and r.model[x] < r.model[y]
    # an assumption narrows one check only
    r = s.check([T.eq(y, T.const(0, 8))])
    assert r.unsat and r.model is None
    r = s.check([T.eq(y, T.const(5, 8))])
    assert r.sat and r.model[y] == 5 and r.model[x] < 5
    assert s.checks == 3


def test_session_prove_and_counterexample():
    a, b = T.var("a", 16), T.var("b", 16)
    s = Session()
    assert s.prove(T.eq(T._mk("xor", 16, (a, a)), T.const(0, 16))).unsat
    # a + b == a | b is false in general: the model is a counterexample
    r = s.prove(T.eq(T.add(a, b), T.or_(a, b)))
    assert r.sat
    va, vb = r.model[a], r.model[b]
    assert (va + vb) & 0xffff != va | vb


def test_session_budget_unknown():
    # x*y == y*x at 16 bits: easy for a human, hard for SAT (8 bits: 0.4 s;
    # 12 bits: over 20 s). (Factoring a 64-bit semiprime is solved in ms.)
    x, y = T.var("x", 16), T.var("y", 16)
    s = Session(timeout_s=0.3)
    r = s.prove(T.eq(T._mk("mul", 16, (x, y)), T._mk("mul", 16, (y, x))))
    assert r.status == UNKNOWN and r.timed_out and r.model is None
    assert r.seconds < 5


# ---------------------------------------------------------------- netlist cones
from zuspec.synth.proc.lower import Netlist, Reg  # noqa: E402
from zuspec.synth.solve.netlist import check_cone, cone_session, next_state_cones  # noqa: E402


def _counter_nl():
    """cnt (8 bits, reset 5) += inc; wire inc = {7'b0, en & go}; wire go = ~stop."""
    cnt, en, stop = T.var("cnt", 8), T.var("en", 1), T.var("stop", 1)
    go = T.var("go", 1)
    inc_t = T.concat(T.const(0, 7), T._bitwise("and", [en, go]))
    wires = [("inc", inc_t), ("go", T.not_(stop)), ("unused", T.not_(en))]
    nxt = T._mk("add", 8, (cnt, T.var("inc", 8)))
    return Netlist("ctr", [("clk", 1), ("rst", 1), ("en", 1), ("stop", 1)], [],
                   [Reg("cnt", 8, 5, nxt)], wires, [], "clk", "rst")


def test_netlist_cones():
    (c,) = next_state_cones(_counter_nl())
    assert c.name == "cnt" and c.root.w == 8
    assert sorted(n for n, _ in c.wires) == ["go", "inc"]   # transitive, not "unused"
    assert check_cone(c, timeout_s=10).sat
    s, ns = cone_session(c)
    rst, cnt = T.var("rst", 1), T.var("cnt", 8)
    # in reset the next value is the reset value
    r = s.check([T.eq(ns, c.root), rst], timeout_s=None)
    assert r.sat and r.model[ns] == 5
    assert s.check([T.eq(ns, c.root), rst, T.not_(T.eq(ns, T.const(5, 8)))]).unsat
    # out of reset, with stop set, the counter holds
    hold = [T.eq(ns, c.root), T.not_(rst), T.var("stop", 1)]
    assert s.check(hold + [T.not_(T.eq(ns, cnt))]).unsat
    # with en set and stop clear it counts
    r = s.check([T.eq(ns, c.root), T.not_(rst), T.not_(T.var("stop", 1)), T.var("en", 1),
                 T.eq(cnt, T.const(41, 8))])
    assert r.sat and r.model[ns] == 42
