"""Narrowing passes (opt/narrow.py, A3): hand cases, random terms checked
equal by the solver, and the pass in the pipeline under ``verify_passes``.

Seed count for random terms: ``ZS_NARROW_SEEDS`` (default 200).
"""
import os
import random

from zuspec.synth.opt.analysis import BitCount, Union, fact_seed
from zuspec.synth.opt.narrow import narrow_term
from zuspec.synth.proc import term as T
from zuspec.synth.proc.equiv import check_terms

SEEDS = int(os.environ.get("ZS_NARROW_SEEDS", "200"))

X4 = T.var("x4", 4)
Y4 = T.var("y4", 4)
X8 = T.var("x8", 8)


def nar(t, seeds=None):
    return narrow_term(t, BitCount(Union(seeds or {})), {})


def ops(t, acc=None):
    acc = {} if acc is None else acc
    if t in acc:
        return acc
    acc[t] = None
    for a in t.args:
        ops(a, acc)
    return acc


def widths(t, op):
    return sorted(u.w for u in ops(t) if u.op == op)


def equal(a, b, facts=()):
    r = check_terms(a, b, facts)
    assert r.status == "equal", (r, a, b)


def test_add_of_zero_extended_operands():
    t = T.add(T.zext(X4, 16), T.zext(Y4, 16))
    u = nar(t)
    assert widths(u, "add") == [5]
    equal(t, u)


def test_mul_of_zero_extended_operands():
    t = T.mul(T.zext(X4, 16), T.zext(Y4, 16))
    u = nar(t)
    assert widths(u, "mul") == [8]
    equal(t, u)


def test_sub_of_sign_extended_operands():
    t = T.sub(T.sext(X4, 16), T.sext(Y4, 16))
    u = nar(t)
    assert widths(u, "sub") == [5]
    equal(t, u)


def test_add_of_small_negative_constant():
    t = T.add(T.sext(X4, 16), T.const(-3, 16))
    u = nar(t)
    assert widths(u, "add") == [5]
    equal(t, u)


def test_compares_on_extended_operands():
    for f in (T.eq, T.ult, T.slt):
        for ext in (T.zext, T.sext):
            t = f(ext(X4, 12), ext(Y4, 12))
            u = nar(t)
            assert all(a.w <= 5 for x in ops(u) if x.op in ("eq", "ult", "slt") for a in x.args[:1]), (f, ext, u)
            equal(t, u)


def test_ite_of_narrow_arms():
    c = T.var("c", 1)
    t = T.ite(c, T.add(T.zext(X4, 16), T.const(1, 16)), T.zext(Y4, 16))
    u = nar(t)
    assert max(widths(u, "add")) <= 5
    equal(t, u)


def test_range_seed_narrows_a_full_width_var():
    # x8 in [0, 9]: x8 + 3 needs 4 bits
    seeds = {"x8": fact_seed("range", (0, 9, 1), 8)}
    t = T.add(X8, T.const(3, 8))
    u = nar(t, seeds)
    assert widths(u, "add") == [4]
    equal(t, u, facts=[T.ule(X8, T.const(9, 8))])


def test_wide_ops_unchanged():
    t = T.add(X8, T.var("y8", 8))
    assert nar(t) is t
    t = T.ult(X8, T.var("y8", 8))
    assert nar(t) is t


def test_idempotent():
    t = T.add(T.mul(T.zext(X4, 16), T.zext(Y4, 16)), T.sext(X4, 16))
    u = nar(t)
    assert nar(u) is u


def test_select_arm_bound_narrows():
    # x8 < 10 in the then arm: x8 + 1 needs 4 bits there
    t = T.ite(T.ult(X8, T.const(10, 8)), T.add(X8, T.const(1, 8)), T.const(0, 8))
    u = nar(t)
    assert widths(u, "add") == [4]
    equal(t, u)
    assert nar(u) is u
    # 20 < x8 in the else arm of a negated select: x8 <= 20 there
    t = T.ite(T.not_(T.ult(T.const(20, 8), X8)), T.add(X8, T.const(3, 8)), X8)
    u = nar(t)
    assert widths(u, "add") == [5]
    equal(t, u)


def test_select_arm_equal_is_constant():
    y8 = T.var("y8", 8)
    t = T.ite(T.eq(X8, T.const(3, 8)), T.mul(X8, y8), y8)
    u = nar(t)
    assert not any(x.op == "mul" and X8 in x.args for x in ops(u)), u
    equal(t, u)
    assert nar(u) is u


def test_nested_select_bounds():
    inner = T.ite(T.ult(X8, T.const(4, 8)), T.add(X8, X8), T.sub(X8, T.const(1, 8)))
    t = T.ite(T.ult(X8, T.const(12, 8)), inner, T.const(0, 8))
    u = nar(t)
    assert max(widths(u, "add") + widths(u, "sub")) <= 4, u
    equal(t, u)
    assert nar(u) is u


# --------------------------------------------------- add chains (A3.5)
def test_constant_add_chain_folded():
    t = T.add(T.add(T.add(X8, T.const(1, 8)), T.const(1, 8)), T.const(1, 8))
    u = nar(t)
    assert len(widths(u, "add")) == 1
    equal(t, u)


def test_add_chain_through_zero_extension():
    """``{0, x4 + 3} + 1`` (rpc4's step counter): the inner add cannot wrap
    when x4 < 8, so one add."""
    x = T.slice_(X4, 0, 3)
    t = T.add(T.zext(T.add(T.zext(x, 4), T.const(3, 4)), 5), T.const(1, 5))
    u = nar(t)
    assert len(widths(u, "add")) <= 1
    equal(t, u)


def test_add_chain_that_can_wrap_kept_wrapping():
    t = T.add(T.zext(T.add(X4, T.const(3, 4)), 5), T.const(1, 5))
    u = nar(t)
    equal(t, u)


def test_low_zero_bits_dropped_from_add():
    """``{x2, 00} + 4`` -> ``{x2 + 1, 00}``: a 2-bit add."""
    x2 = T.var("x2", 2)
    t = T.add(T.concat(x2, T.const(0, 2)), T.const(4, 4))
    u = nar(t)
    assert widths(u, "add") == [2]
    equal(t, u)
    assert nar(u) is u


def test_random_add_chains_equal():
    for seed in range(SEEDS):
        rng = random.Random(seed)
        w = rng.choice([3, 4, 5, 6])
        z = rng.randrange(0, 3)
        x = T.var("cx", w - z)
        t = T.concat(x, T.const(0, z)) if z else x
        for _ in range(rng.randint(1, 4)):
            k = rng.randrange(0, 1 << w)
            if rng.random() < 0.3:
                t, w = T.zext(t, w + 1), w + 1
            t = (T.add if rng.random() < 0.8 else T.sub)(t, T.const(k, w))
        u = nar(t)
        equal(t, u)
        assert nar(u) is u, seed


def _rand(rng, depth):
    """A random term of extended narrow leaves under arithmetic/compares."""
    from gen.terms import gen_term
    if depth == 0 or rng.random() < 0.25:
        w = rng.choice([2, 3, 4, 5])
        x = gen_term(rng, w, rng.randint(0, 2), [])
        return rng.choice([T.zext, T.sext])(x, 12)
    a, b = _rand(rng, depth - 1), _rand(rng, depth - 1)
    k = rng.randrange(7)
    if k < 3:
        return (T.add, T.sub, T.mul)[k](a, b)
    if k < 6:
        if rng.random() < 0.5:            # a bound for the arms (A3.3)
            b = T.const(rng.randrange(0, 40), 12)
        c = (T.eq, T.ult, T.slt)[k - 3](a, b)
        return T.ite(c, a, b)
    return T.const(rng.randrange(-8, 8), 12)


def test_random_terms_equal():
    for seed in range(SEEDS):
        rng = random.Random(seed)
        t = _rand(rng, rng.randint(1, 3))
        u = nar(t)
        equal(t, u)
        assert nar(u) is u, seed


def test_pipeline_runs_narrow_checked():
    """The default pipeline runs narrow; under verify_passes each pass is
    checked equivalent as it runs (raises otherwise)."""
    from zuspec.synth.opt.pipeline import default_manager
    assert "narrow" in default_manager().passes


# ------------------------------------------------------------ registers (A3.2)
def _reg_netlist(regs, outputs):
    from zuspec.synth.proc.lower import Netlist, Reg
    nl = Netlist("n", [("en", 1), ("x", 4)], [], [], [], [], "clk", None)
    nl.regs = [Reg(n, w, i, nx) for n, w, i, nx in regs]
    nl.outputs = outputs
    return nl


def _opt(nl):
    from zuspec.synth.opt.pipeline import optimize
    from zuspec.synth.proc.lower import LowerOptions
    return optimize(nl, LowerOptions(verify_passes=True))


def _high_zero(nl, name, b):
    r = {r.name: r for r in nl.regs}[name]
    hi = T.slice_(r.next, b, r.w - b)
    return hi.is_const and hi.val == 0


EN = T.var("en", 1)
C8 = T.var("c", 8)
D8 = T.var("d", 8)


def test_wrapping_counter_register_narrowed():
    """c counts 0..9 and wraps: its 4 high bits never change, though no
    single bit of its next value is constant by structure."""
    from zuspec.synth.opt.narrow import reg_bits
    nxt = T.ite(EN, T.ite(T.ult(C8, T.const(9, 8)), T.add(C8, T.const(1, 8)),
                          T.const(0, 8)), C8)
    nl = _reg_netlist([("c", 8, 0, nxt)], [("o", T.add(C8, C8))])
    assert reg_bits(nl, {}) == {"c": 4}
    _opt(nl)
    assert _high_zero(nl, "c", 4)


def test_counters_bounded_together():
    """d counts while c (0..9) is at 9, up to 2: an invariant over both."""
    from zuspec.synth.opt.narrow import reg_bits
    c = T.ite(T.ult(C8, T.const(9, 8)), T.add(C8, T.const(1, 8)), T.const(0, 8))
    d = T.ite(T.eq(C8, T.const(9, 8)),
              T.ite(T.ult(D8, T.const(2, 8)), T.add(D8, T.const(1, 8)), T.const(0, 8)), D8)
    nl = _reg_netlist([("c", 8, 0, c), ("d", 8, 0, d)], [("o", T.add(C8, D8))])
    assert reg_bits(nl, {}) == {"c": 4, "d": 2}
    _opt(nl)
    assert _high_zero(nl, "c", 4) and _high_zero(nl, "d", 2)


def test_free_running_register_kept():
    """c + 1 with no bound uses every bit; a reset value above the low bits
    keeps them too."""
    from zuspec.synth.opt.narrow import reg_bits
    nl = _reg_netlist([("c", 8, 0, T.add(C8, T.const(1, 8))),
                       ("d", 8, 0x80, T.ite(EN, T.const(3, 8), D8))],
                      [("o", T.add(C8, D8))])
    assert reg_bits(nl, {}) == {}
    _opt(nl)
    assert not _high_zero(nl, "c", 7)


def test_register_narrowing_idempotent():
    from zuspec.synth.opt.narrow import narrow_regs
    nxt = T.ite(EN, T.ite(T.ult(C8, T.const(9, 8)), T.add(C8, T.const(1, 8)),
                          T.const(0, 8)), C8)
    nl = _reg_netlist([("c", 8, 0, nxt)], [("o", T.add(C8, C8))])
    assert narrow_regs(nl, None)
    assert not narrow_regs(nl, None)


# ------------------------------------------------------------ tables (A3.4)
I5 = T.var("i5", 5)
SHIFT_T = T.const(sum(v << (2 * j) for j, v in
                      enumerate([1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1])), 32)


def _tables(t, seeds=None):
    from zuspec.synth.opt.narrow import table_terms
    m = table_terms([t], BitCount(Union(seeds or {})))
    return T.substitute(t, m) if m else t


def test_table_read_at_affine_index_reindexed():
    """SHIFT_T[16 - (i + 1)] with i in 0..15: a table on i, no subtractor."""
    i = T.zext(T.slice_(I5, 0, 4), 5)
    idx = T.sub(T.const(16, 32), T.zext(T.add(i, T.const(1, 5)), 32))
    t = T.eq(T.expand_arrays(T.aread(SHIFT_T, idx, 2)), T.const(2, 2))
    u = _tables(t)
    assert u is not t
    assert not any(x.op in ("add", "sub") for x in ops(u))
    equal(t, u)


def test_compare_of_increment_is_compare_of_var():
    x = T.var("x", 4)
    t = T.eq(T.add(T.zext(x, 5), T.const(1, 5)), T.const(15, 5))
    u = _tables(t)
    assert u is T.eq(x, T.const(14, 4))
    equal(t, u)


def test_wide_or_shared_arithmetic_kept():
    """The increment itself (as wide as its result) stays; a var with too
    many bits is not tabled; two vars are not tabled."""
    inc = T.add(X8, T.const(1, 8))
    assert _tables(inc) is inc
    t = T.eq(T.add(T.zext(X8, 9), T.const(1, 9)), T.const(15, 9))
    assert _tables(t) is t
    t2 = T.eq(T.add(T.zext(X4, 5), T.zext(Y4, 5)), T.const(15, 5))
    assert _tables(t2) is t2


def test_tables_idempotent_and_checked_in_pipeline():
    from zuspec.synth.opt.narrow import narrow_tables
    i = T.zext(T.slice_(I5, 0, 4), 5)
    idx = T.sub(T.const(15, 5), i)
    t = T.expand_arrays(T.aread(SHIFT_T, idx, 2))
    nl = _reg_netlist([("c", 8, 0, T.ite(EN, T.zext(t, 8), C8))], [("o", C8)])
    nl.inputs = list(nl.inputs) + [("i5", 5)]
    assert narrow_tables(nl, None)
    assert not narrow_tables(nl, None)
    nl = _reg_netlist([("c", 8, 0, T.ite(EN, T.zext(t, 8), C8))], [("o", C8)])
    nl.inputs = list(nl.inputs) + [("i5", 5)]
    _opt(nl)


def test_random_tables_equal():
    """Random compares of one 5-bit var through arithmetic: tabled, equal,
    and a second run changes nothing."""
    v5 = T.var("v5", 5)
    hit = 0
    for seed in range(SEEDS):
        rng = random.Random(seed)
        t = _rand(rng, rng.randint(1, 3))
        t = T.substitute(t, {x: T.resize(v5, x.w) for x in T.leaves(t)})
        t = (T.eq, T.ult, T.slt)[seed % 3](t, T.const(rng.randrange(-8, 40), 12))
        u = _tables(t)
        hit += u is not t
        equal(t, u)
        assert _tables(u) is u, seed
    assert hit
