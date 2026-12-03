"""Shared optimizer analyses (opt/analysis.py): hand cases.

Known bits, intervals, their union and the bit count on constants and each
operator; seeding from Z1b facts; invalidation by the pass manager.

Soundness (A1.3): random terms (tests/gen/terms.py), with and without range
seeds, and random processes (tests/gen/procs.py) lowered and simulated, never
take a value their analyses rule out; after each optimizer pass the pass
manager's (kept or invalidated) facts equal a fresh AnalysisManager's.
Seed counts: ``ZS_ANALYSIS_SEEDS`` (terms, default 150; long run 10000) and
``ZS_ANALYSIS_PROC_SEEDS`` (processes, default 12; long run 1000).
"""
import os
import random

from zuspec.synth.opt.analysis import (AnalysisManager, BitCount, Intervals, KnownBits,
                                       Union, fact_seed, seeds_from_facts)
from zuspec.synth.opt.manager import Context, Pass, PassManager
from zuspec.synth.proc import term as T
from zuspec.synth.proc.lower import Fact, Reg

X = T.var("x", 8)
Y = T.var("y", 8)
C = T.var("c", 1)


def kb(t, seeds=None):
    return KnownBits(seeds).get(t)


def iv(t, seeds=None):
    return Intervals(seeds).get(t)


def test_const_and_var():
    assert kb(T.const(0xA5, 8)) == (0xFF, 0xA5)
    assert iv(T.const(0xA5, 8)) == (0xA5, 0xA5)
    assert kb(X) == (0, 0)
    assert iv(X) == (0, 255)


def test_bitwise():
    t = T.and_(X, T.const(0x0F, 8))
    assert kb(t) == (0xF0, 0)
    assert iv(t) == (0, 15)
    t = T.or_(X, T.const(0x80, 8))
    assert kb(t) == (0x80, 0x80)
    assert iv(t) == (0x80, 255)
    t = T.xor(T.and_(X, T.const(0x0F, 8)), T.and_(Y, T.const(0x03, 8)))
    assert kb(t) == (0xF0, 0)
    assert iv(t) == (0, 15)
    t = T.not_(T.and_(X, T.const(0x0F, 8)))
    assert kb(t) == (0xF0, 0xF0)
    assert iv(t) == (0xF0, 0xFF)


def test_slice_concat():
    lo4 = T.slice_(X, 0, 4)
    t = T.concat(T.const(0, 4), lo4)              # zext of 4 bits
    assert kb(t) == (0xF0, 0)
    assert iv(t) == (0, 15)
    assert kb(T.slice_(t, 4, 4)) == (0xF, 0)


def test_shift():
    n = T.var("n", 3)
    t = T.shl(X, n)
    assert kb(t) == (0, 0)
    t = T.shl(T.or_(X, T.const(1, 8)), T.and_(n, T.const(0, 3)))   # folds to shift by 0
    assert kb(t)[0] & 1
    t = T.lshr(T.and_(X, T.const(0x0F, 8)), n)
    assert kb(t) == (0xF0, 0)
    assert iv(t) == (0, 15)
    t = T.shl(T.const(1, 8), T.concat(T.const(0, 2), T.slice_(n, 0, 1)))   # 1 or 2
    assert kb(t) == (0xFC, 0)
    assert iv(t) == (1, 2)


def test_add_sub_mul():
    a = T.concat(T.const(0, 4), T.slice_(X, 0, 4))          # [0, 15]
    b = T.concat(T.const(0, 4), T.slice_(Y, 0, 4))
    assert iv(T.add(a, b)) == (0, 30)
    assert kb(T.add(a, b))[0] & 0xE0 == 0xE0                 # sum < 32
    e = T.concat(T.slice_(X, 0, 7), T.const(0, 1))           # even
    assert kb(T.add(e, T.const(1, 8))) == (1, 1)
    assert iv(T.sub(T.const(20, 8), a)) == (5, 20)
    assert iv(T.sub(a, T.const(1, 8))) == (0, 255)           # wraps
    assert kb(T.mul(e, T.concat(T.slice_(Y, 0, 6), T.const(0, 2)))) == (0x07, 0)


def test_compare_and_ite():
    a = T.concat(T.const(0, 4), T.slice_(X, 0, 4))
    assert kb(T.ult(a, T.const(16, 8))) == (1, 1)
    assert iv(T.ult(a, T.const(16, 8))) == (1, 1)
    assert kb(T.eq(T.or_(X, T.const(1, 8)), T.const(2, 8))) == (1, 0)
    assert iv(T.eq(a, T.const(200, 8))) == (0, 0)
    neg = T.or_(X, T.const(0x80, 8))
    assert kb(T.slt(neg, T.const(0, 8))) == (1, 1)
    t = T.ite(C, T.const(3, 8), T.const(7, 8))
    assert kb(t) == (0xFB, 3)
    assert iv(t) == (3, 7)


def test_reductions():
    assert kb(T.redor(T.or_(X, T.const(4, 8)))) == (1, 1)
    assert kb(T.redand(T.and_(X, T.const(0x7F, 8)))) == (1, 0)
    assert kb(T.redxor(X)) == (0, 0)


def test_union_and_bitcount():
    seeds = {"x": fact_seed("range", (0, 15, 1), 8)}
    u = Union(seeds)
    assert u.get(X) == ((0xF0, 0), (0, 15))
    t = T.add(X, T.const(1, 8))
    assert u.interval(t) == (1, 16)
    assert u.known_bits(t)[0] & 0xE0 == 0xE0
    assert BitCount(u).get(t) == 5
    # the index's 1-bit test: x < 16 is known true
    assert u.get(T.ult(X, T.const(16, 8)))[0] == (1, 1)


def test_fact_seeds():
    assert fact_seed("range", (0, 15, 1), 8) == ((0xF0, 0), (0, 15))
    assert fact_seed("range", (2, 14, 4), 8) == ((0xF3, 2), (2, 14))
    assert fact_seed("range", (0, 300, 1), 8) is None
    assert fact_seed("codes", [1, 2, 4], 3) == ((0, 0), (1, 4))
    assert fact_seed("codes", [0, 2], 3) == ((0x5, 0), (0, 2))

    class NL:
        regs = [Reg("i", 8, 0, X), Reg("s", 3, 0, X)]
        facts = [Fact("range", "i", (0, 15, 1)), Fact("codes", "s", [0, 1, 2]),
                 Fact("range", "s", (0, 7, 1), status="failed")]
    s = seeds_from_facts(NL())
    assert s["i"] == ((0xF0, 0), (0, 15))
    assert s["s"] == ((0x4, 0), (0, 2))
    am = AnalysisManager(NL())
    assert am.intervals.get(T.var("i", 8)) == (0, 15)
    assert am.bit_count.get(T.var("i", 8)) == 4


def _eval(t, env):
    r = T.substitute(t, {v: T.const(x, v.w) for v, x in env.items()})
    assert r.op == "const", r
    return r.val


TERM_SEEDS = int(os.environ.get("ZS_ANALYSIS_SEEDS", "150"))
PROC_SEEDS = int(os.environ.get("ZS_ANALYSIS_PROC_SEEDS", "12"))


def _subterms(roots):
    out, st, seen = [], list(roots), set()
    while st:
        x = st.pop()
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
        st.extend(x.args)
    return out


def _check(seed, x, val, facts):
    for (km, kv), (lo, hi) in facts:
        assert val & km == kv, (seed, x, val, km, kv)
        assert lo <= val <= hi, (seed, x, val, lo, hi)


def _range_seed(rng, w):
    """A random (lo, hi, step) range of *w* bits and a value drawer for it."""
    step = rng.choice([1, 1, 2, 4, 3]) if w > 2 else 1
    lo = rng.randrange(0, 1 << w)
    n = rng.randint(0, min(40, ((1 << w) - 1 - lo) // step))
    hi = lo + n * step
    return (lo, hi, step), (lambda: lo + step * rng.randint(0, n))


def test_sound_on_random_terms():
    """Every value a term takes agrees with its known bits and lies in its
    interval; half the seeds give some inputs a range fact (values drawn
    inside it)."""
    from gen.terms import WIDTHS, gen_term, rand_value
    for seed in range(TERM_SEEDS):
        rng = random.Random(seed)
        ins = []
        t = gen_term(rng, rng.choice(WIDTHS), rng.randint(1, 4), ins)
        ins = sorted(set(ins), key=lambda v: v.name)
        draw = {v: (lambda v=v: rand_value(rng, v.w)) for v in ins}
        seeds = {}
        if seed % 2:
            for v in ins:
                if rng.random() < 0.6:
                    rs, draw[v] = _range_seed(rng, v.w)
                    seeds[v.name] = fact_seed("range", rs, v.w)
                    assert seeds[v.name] is not None, (seed, v, rs)
        u = Union(seeds)
        k = KnownBits({n: s[0] for n, s in seeds.items()})
        i = Intervals({n: s[1] for n, s in seeds.items()})
        subs = [x for x in _subterms([t]) if x.op not in ("aread", "awrite")]
        for _ in range(6):
            env = {v: draw[v]() for v in ins}
            for x in subs:
                _check(seed, x, _eval(x, env), ((k.get(x), i.get(x)), u.get(x)))


def test_manager_invalidates_after_change():
    class NL:
        regs = []
        facts = []
        report = []
    seen = []

    def touch(nl, ctx):
        seen.append(ctx.analyses.known_bits)
        return True

    def keep(nl, ctx):
        seen.append(ctx.analyses.known_bits)
        return True

    pm = PassManager([Pass("touch", touch), Pass("keep", keep, preserves=("known_bits",)),
                      Pass("idle", lambda nl, ctx: False)])
    ctx = Context()
    pm.run(NL(), ["keep", "keep", "touch", "idle", "touch"], ctx)
    assert seen[0] is seen[1] is seen[2]
    assert seen[3] is not seen[2]
    assert ctx.analyses.invalidations == 4      # every changing pass; not "idle"


# ---------------------------------------------------------------- netlists
def _netlists(seed, des):
    """A random process lowered, and lowered then optimized (pass by pass
    checked); memories (aread) are left out."""
    from gen.procs import gen_proc
    from zuspec.synth.proc import sched
    from zuspec.synth.proc.lower import lower, optimize
    d = gen_proc(random.Random(seed), des=des).design
    nl = lower(sched.schedule(d))
    opt = lower(sched.schedule(d))
    optimize(opt)
    return [n for n in (nl, opt) if not n.mems]


def _roots(nl):
    return ([r.next for r in nl.regs] + [t for _, t in nl.wires]
            + [t for _, t in nl.outputs])


def _simulate(nl, rng, cycles):
    """Cycle by cycle from the reset values, random inputs (reset low):
    {term: value} for every register, input and wire, each cycle."""
    state = {T.var(r.name, r.w): r.init for r in nl.regs}
    rst = nl.reset
    for _ in range(cycles):
        env = dict(state)
        for n, w in nl.inputs:
            env[T.var(n, w)] = 0 if n == rst else rng.getrandbits(w)
        todo = list(nl.wires)
        while todo:                        # wires may read wires
            left = []
            for n, t in todo:
                r = T.substitute(t, {v: T.const(x, v.w) for v, x in env.items()})
                if r.op == "const":
                    env[T.var(n, t.w)] = r.val
                else:
                    left.append((n, t))
            if len(left) == len(todo):
                break
            todo = left
        yield env
        state = {T.var(r.name, r.w): _eval(r.next, env) for r in nl.regs}


def test_sound_on_random_netlists():
    """Every value a lowered (and an optimized) random process computes in
    simulation agrees with the analyses seeded from its facts."""
    n_checked = 0
    for seed in range(PROC_SEEDS):
        for des in (False, True):
            for nl in _netlists(seed, des):
                am = AnalysisManager(nl)
                subs = [x for x in _subterms(_roots(nl)) if x.op not in ("aread", "awrite")]
                rng = random.Random(seed * 7 + des)
                for env in _simulate(nl, rng, 24):
                    sub = {v: T.const(x, v.w) for v, x in env.items()}
                    for x in subs:
                        r = T.substitute(x, sub)
                        if r.op != "const":
                            continue
                        _check((seed, des), x, r.val, (am.union.get(x),))
                        n_checked += 1
    assert n_checked > 1000


def test_incremental_facts_match_fresh(monkeypatch):
    """After every optimizer pass on random processes, the facts the pass
    manager's AnalysisManager gives (caches kept, or invalidated) equal a
    fresh one's, for every term of the netlist."""
    from gen.procs import gen_proc
    from zuspec.synth.proc import sched
    from zuspec.synth.proc.lower import lower, optimize
    orig = PassManager._pass
    probes = []

    def probe(nl, ctx):
        am, fresh = ctx.analyses, AnalysisManager(nl)
        for x in _subterms(_roots(nl)):
            assert am.union.get(x) == fresh.union.get(x), x
            assert am.known_bits.get(x) == fresh.known_bits.get(x), x
            assert am.intervals.get(x) == fresh.intervals.get(x), x
            assert am.bit_count.get(x) == fresh.bit_count.get(x), x
        probes.append(nl.name)

    def checked(self, nl, p, ctx):
        if ctx.analyses is not None:
            probe(nl, ctx)                      # warm every cache first
        out = orig(self, nl, p, ctx)
        probe(nl, ctx)
        return out

    monkeypatch.setattr(PassManager, "_pass", checked)
    for seed in range(PROC_SEEDS):
        for des in (False, True):
            optimize(lower(sched.schedule(gen_proc(random.Random(seed), des=des).design)))
    assert len(probes) > 4 * PROC_SEEDS
