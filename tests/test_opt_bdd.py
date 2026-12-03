"""Bounded BDDs on 1-bit logic (opt/bdd.py, A4): constants, leaves and equal
functions are found, a term over budget is left alone, every replacement is
equal to the term, and the pass runs in the pipeline under ``verify_passes``.
"""
import random

from zuspec.synth.opt import bdd as D
from zuspec.synth.opt.specialize import _nodes
from zuspec.synth.proc import term as T
from zuspec.synth.proc.equiv import check_terms
from zuspec.synth.proc.lower import LowerOptions, Netlist, Reg

A, B, C = T.var("a", 1), T.var("b", 1), T.var("c", 1)
X8 = T.var("x", 8)


def equal(a, b):
    r = check_terms(a, b, ())
    assert r.status == "equal", (r, a, b)


def apply(t):
    m = D.bdd_map([t])
    return T.substitute(t, m)


def test_manager_canonical():
    g = D.Bdd()
    a, b = g.var(0), g.var(1)
    assert g.or_(g.and_(a, b), g.and_(a, g.not_(b))) == a
    assert g.xor(a, a) == 0
    assert g.and_(a, b) == g.not_(g.or_(g.not_(a), g.not_(b)))


def test_cofactor_merge_to_leaf():
    t = T.or_(T.and_(A, B), T.and_(A, T.not_(B)))
    assert apply(t) is A


def test_constant():
    t = T.xor(T.or_(A, B), T.or_(B, A), T.and_(A, T.not_(A)))
    t = T.or_(T.and_(A, B), T.and_(T.not_(A), B), T.not_(B))
    assert apply(t) is T.ONE


def test_compare_is_a_leaf():
    e = T.eq(X8, T.const(3, 8))
    t = T.or_(T.and_(e, A), T.and_(e, T.not_(A)))
    assert apply(t) is e


def test_equal_functions_shared():
    """a^b built two ways: the second becomes the first (or its negation)."""
    f1 = T.xor(A, B)
    f2 = T.or_(T.and_(A, T.not_(B)), T.and_(T.not_(A), B))
    g = T.and_(C, T.not_(f2))
    root = T.concat(f1, g)
    m = D.bdd_map([root])
    assert m.get(f2) is f1
    u = T.substitute(root, m)
    equal(root, u)
    assert len(_nodes([u])) < len(_nodes([root]))


def test_budget_leaves_term_alone(monkeypatch):
    monkeypatch.setattr(D, "NODE_BUDGET", 2)
    t = T.or_(T.and_(A, B), T.and_(A, T.not_(B)), T.and_(C, A))
    assert D.bdd_map([t]) == {}
    monkeypatch.setattr(D, "NODE_BUDGET", 2000)
    monkeypatch.setattr(D, "MAX_SUPPORT", 2)
    assert t not in D.bdd_map([t])


def test_enabled(monkeypatch):
    class Ctx:
        opts = {}
    monkeypatch.delenv("ZSP_BDD", raising=False)
    assert not D.enabled(None, Ctx())
    Ctx.opts = {"bdd": True}
    assert D.enabled(None, Ctx())
    monkeypatch.setenv("ZSP_BDD", "0")
    assert not D.enabled(None, Ctx())
    monkeypatch.setenv("ZSP_BDD", "1")
    Ctx.opts = {}
    assert D.enabled(None, Ctx())


LEAVES = [A, B, C, T.var("d", 1), T.eq(X8, T.const(5, 8)), T.slice_(X8, 2, 1)]


def _rand(rng, depth):
    if depth == 0 or rng.random() < 0.15:
        return rng.choice(LEAVES + [T.ONE, T.ZERO])
    op = rng.choice(["and", "or", "xor", "not", "ite"])
    if op == "not":
        return T.not_(_rand(rng, depth - 1))
    if op == "ite":
        return T.ite(_rand(rng, depth - 1), _rand(rng, depth - 1), _rand(rng, depth - 1))
    f = {"and": T.and_, "or": T.or_, "xor": T.xor}[op]
    return f(_rand(rng, depth - 1), _rand(rng, depth - 1))


def test_random_terms():
    rng = random.Random(7)
    changed = 0
    for _ in range(150):
        t = _rand(rng, 5)
        u = apply(t)
        equal(t, u)
        assert len(_nodes([u])) <= len(_nodes([t]))
        changed += u is not t
    assert changed > 10


def test_pass_and_pipeline_checked(monkeypatch):
    from zuspec.synth.opt.pipeline import default_manager, optimize
    assert "bdd" in default_manager().passes
    f2 = T.or_(T.and_(A, T.not_(B)), T.and_(T.not_(A), B))
    out = T.concat(T.xor(A, B), T.and_(C, f2), T.or_(T.and_(A, B), T.and_(A, T.not_(B))))
    r = T.var("r", 1)
    nl = Netlist("n", [("a", 1), ("b", 1), ("c", 1)], [("o", out)],
                 [Reg("r", 1, 0, T.ite(A, f2, r))], [], [], "clk", None)
    assert D.bdd(nl, None)
    o = nl.outputs[0][1]
    equal(out, o)
    assert len(_nodes([o])) < len(_nodes([out]))
    monkeypatch.setenv("ZSP_BDD", "1")
    nl = Netlist("n", [("a", 1), ("b", 1), ("c", 1)], [("o", out)],
                 [Reg("r", 1, 0, T.ite(A, f2, r))], [], [], "clk", None)
    optimize(nl, LowerOptions(verify_passes=True))
