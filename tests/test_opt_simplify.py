"""Word-level simplification (opt/simplify.py, A2): one case per rule,
checked equal by the solver, random terms, and the pass in the pipeline
under ``verify_passes``.

Seed count for random terms: ``ZS_SIMPLIFY_SEEDS`` (default 200).
"""
import os
import random

import pytest

from zuspec.synth.opt.simplify import RULES, rules_for, simplify_term
from zuspec.synth.proc import term as T
from zuspec.synth.proc.equiv import check_terms

SEEDS = int(os.environ.get("ZS_SIMPLIFY_SEEDS", "200"))

A, B, C = (T.var(n, 1) for n in "abc")
X8, Y8, Z8 = (T.var(n, 8) for n in "xyz")


def equal(a, b):
    r = check_terms(a, b, ())
    assert r.status == "equal", (r, a, b)


def simp(t, *names):
    rules = [RULES[n] for n in names] if names else rules_for({"simplify_rules": "all"})
    u = simplify_term(t, rules, {})
    equal(t, u)
    return u


def count(t, op):
    seen, stack, n = set(), [t], 0
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        n += u.op == op
        stack.extend(u.args)
    return n


@pytest.mark.parametrize("t", [
    T.ite(A, X8, T.ite(B, X8, Y8)),
    T.ite(A, X8, T.ite(B, Y8, X8)),
    T.ite(A, T.ite(B, X8, Y8), Y8),
    T.ite(A, T.ite(B, Y8, X8), Y8),
    T.ite(A, X8, T.ite(B, Y8, T.ite(C, X8, Y8))),
])
def test_ite_chain(t):
    assert count(simp(t, "ite_chain"), "ite") < count(t, "ite")


@pytest.mark.parametrize("op", ["add", "sub", "mul", "shl", "lshr", "and", "xor"])
def test_ite_lift(op):
    f = {"add": T.add, "sub": T.sub, "mul": T.mul, "shl": T.shl, "lshr": T.lshr,
         "and": T.and_, "xor": T.xor}[op]
    t = T.ite(A, f(Z8, X8), f(Z8, Y8))
    u = simp(t, "ite_lift")
    assert u.op == op and count(u, op) == 1


def test_ite_lift_commuted():
    t = T.ite(A, T.add(X8, Z8), T.add(Z8, Y8))
    u = simp(t, "ite_lift")
    assert u.op == "add" and count(u, "add") == 1


@pytest.mark.parametrize("t", [
    T.eq(T.not_(X8), T.not_(Y8)),
    T.eq(T.not_(X8), T.const(0x5a, 8)),
    T.eq(T.xor(X8, T.const(0x0f, 8)), T.const(0x33, 8)),
    T.eq(T.add(X8, T.const(3, 8)), T.const(1, 8)),
    T.eq(T.sub(X8, T.const(3, 8)), T.const(250, 8)),
    T.eq(T.concat(T.slice_(X8, 4, 4), T.slice_(Y8, 0, 4)),
         T.concat(T.slice_(Z8, 0, 4), T.slice_(Y8, 4, 4))),
    T.eq(T.ite(A, T.const(7, 8), X8), T.const(7, 8)),
    T.eq(T.ite(A, X8, T.const(2, 8)), T.const(7, 8)),
])
def test_eq_fold(t):
    u = simp(t, "eq_fold")
    assert u is not t


@pytest.mark.parametrize("t", [
    T.ult(X8, T.const(16, 8)),
    T.ult(T.const(15, 8), X8),
    T.ult(T.const(0, 8), X8),
    T.ult(T.zext(T.slice_(X8, 0, 4), 8), T.const(9, 8)),
    T.ult(T.zext(T.slice_(X8, 0, 4), 8), T.zext(T.slice_(Y8, 0, 5), 8)),
])
def test_ult_const(t):
    u = simp(t, "ult_const")
    assert u is not t


@pytest.mark.parametrize("t", [
    T.ite(A, X8, T.const(0, 8)),
    T.ite(A, T.const(0, 8), X8),
    T.ite(A, T.ones(8), X8),
    T.ite(A, X8, T.ones(8)),
])
def test_sel_bits(t):
    u = simp(t, "sel_bits")
    assert count(u, "ite") == 0


def test_default_rules(monkeypatch):
    monkeypatch.delenv("ZSP_SIMPLIFY_RULES", raising=False)
    from zuspec.synth.opt.simplify import DEFAULT
    assert rules_for({}) == [RULES[n] for n in DEFAULT] == [RULES["ite_chain"]]
    assert rules_for({"simplify_rules": "all"}) == list(RULES.values())
    monkeypatch.setenv("ZSP_SIMPLIFY_RULES", "all")
    assert rules_for({}) == list(RULES.values())


def test_unknown_rule_rejected():
    with pytest.raises(ValueError):
        rules_for({"simplify_rules": ["nope"]})


def _rand(rng, w, depth):
    if depth == 0 or rng.random() < 0.2:
        k = rng.random()
        if k < 0.3:
            return T.const(rng.choice([0, 1, (1 << w) - 1, rng.randrange(1 << w)]), w)
        if w == 1:
            return rng.choice([A, B, C])
        return T.slice_(rng.choice([X8, Y8, Z8]), 0, w) if w <= 8 else \
            T.zext(rng.choice([X8, Y8, Z8]), w)
    op = rng.choice(["ite", "ite", "ite", "add", "sub", "and", "xor", "not", "eq",
                     "ult", "concat"])
    if w == 1 and op in ("eq", "ult"):
        ww = rng.choice([4, 8])
        a, b = _rand(rng, ww, depth - 1), _rand(rng, ww, depth - 1)
        return T.eq(a, b) if op == "eq" else T.ult(a, b)
    if op == "ite" or op in ("eq", "ult"):
        c = _rand(rng, 1, depth - 1)
        a = _rand(rng, w, depth - 1)
        b = a if rng.random() < 0.2 else _rand(rng, w, depth - 1)
        if rng.random() < 0.3:          # repeated arm: chain shape
            b = T.ite(_rand(rng, 1, 1), a, b)
        return T.ite(c, a, b)
    if op == "not":
        return T.not_(_rand(rng, w, depth - 1))
    if op == "concat" and w > 1:
        lo = rng.randrange(1, w)
        return T.concat(_rand(rng, w - lo, depth - 1), _rand(rng, lo, depth - 1))
    f = {"add": T.add, "sub": T.sub, "and": T.and_, "xor": T.xor, "concat": T.xor}[op]
    return f(_rand(rng, w, depth - 1), _rand(rng, w, depth - 1))


def test_random_terms():
    rng = random.Random(1)
    for _ in range(SEEDS):
        w = rng.choice([1, 4, 8])
        t = _rand(rng, w, 5)
        simp(t)


def test_pipeline_runs_simplify_checked():
    """In the default pipeline, checked equivalent as it runs (raises
    otherwise); the chain on the register's next value collapses (default
    rules: ite_chain only, so the two adds stay)."""
    from zuspec.synth.opt.pipeline import default_manager, optimize
    from zuspec.synth.proc.lower import LowerOptions, Netlist, Reg
    assert "simplify" in default_manager().passes
    q = T.var("r", 8)
    nxt = T.ite(A, T.add(q, X8), T.ite(B, T.add(q, X8), T.add(q, Y8)))
    nl = Netlist("n", [("a", 1), ("b", 1), ("x", 8), ("y", 8)], [("o", q)],
                 [Reg("r", 8, 0, nxt)], [], [], "clk", None)
    optimize(nl, LowerOptions(verify_passes=True))
    assert count(nl.regs[0].next, "ite") == 1
