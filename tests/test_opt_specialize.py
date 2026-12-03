"""Specialization on FSM state (opt/specialize.py, A4): the expansion is
equal to the term, candidates are small state registers, the pass keeps an
expansion only if it makes the netlist smaller, and it runs in the pipeline
under ``verify_passes`` when asked.
"""
import random

import pytest

from zuspec.synth.opt import specialize as S
from zuspec.synth.opt.simplify import rules_for
from zuspec.synth.proc import term as T
from zuspec.synth.proc.equiv import check_terms
from zuspec.synth.proc.lower import LowerOptions, Netlist, Reg

A, B = T.var("a", 1), T.var("b", 1)
X8, Y8 = T.var("x", 8), T.var("y", 8)
Q = T.var("s", 2)


def equal(a, b):
    r = check_terms(a, b, ())
    assert r.status == "equal", (r, a, b)


def k(v):
    return T.const(v, 2)


def fsm(nxt, out):
    """A netlist with state register ``s`` (2 bits) and an 8-bit register r."""
    r = T.var("r", 8)
    return Netlist("n", [("a", 1), ("b", 1), ("x", 8), ("y", 8)], [("o", out)],
                   [Reg("s", 2, 0, nxt), Reg("r", 8, 0, T.ite(T.eq(Q, k(1)), X8, r))],
                   [], [], "clk", None)


@pytest.mark.parametrize("t", [
    T.ite(T.eq(Q, k(1)), X8, Y8),
    T.ite(T.eq(Q, k(1)), T.ite(T.eq(Q, k(2)), X8, Y8), T.add(X8, T.concat(Q, T.const(0, 6)))),
    T.add(T.ite(T.eq(Q, k(0)), X8, Y8), T.ite(T.eq(Q, k(3)), Y8, X8)),
    T.concat(T.slice_(Q, 1, 1), A),
])
def test_expand_equal(t):
    u = S.expand(t, Q, rules_for(None))
    equal(t, u)


def test_expand_folds_dead_compare():
    """In state 1, ``s == 2`` is false: the inner select is gone."""
    t = T.ite(T.eq(Q, k(1)), T.ite(T.eq(Q, k(2)), X8, Y8), X8)
    u = S.expand(t, Q, rules_for(None))
    assert X8 in S._nodes([u]) and Y8 in S._nodes([u])
    assert sum(n.op == "eq" for n in S._nodes([u])) <= 3


def test_candidates():
    nl = fsm(T.ite(T.eq(Q, k(3)), k(0), T.add(Q, k(1))), T.var("r", 8))
    names = [c.name for c in S.candidates(nl, S._nodes(r.next for r in nl.regs))]
    assert names == ["s"]                   # r is 8 bits: not a candidate


def test_pass_keeps_only_smaller(monkeypatch):
    """Two reads of ``s`` that cancel per state shrink; a plain counter that
    only steps on ``s`` does not change."""
    # in state 1 the inner ``s == 2`` is dead: out = s==1 ? x+x : x
    out = T.ite(T.eq(Q, k(1)), T.add(X8, T.ite(T.eq(Q, k(2)), Y8, X8)), X8)
    nl = fsm(T.add(Q, k(1)), out)
    assert S.specialize(nl, None)           # ctx None: no enable check here
    o = nl.outputs[0][1]
    equal(out, o)
    assert len(S._nodes([o])) < len(S._nodes([out]))
    assert Y8 not in S._nodes([o])
    assert nl.regs[0].next is T.add(Q, k(1))   # expanding s+1 would grow it
    nl2 = fsm(T.add(Q, k(1)), T.var("r", 8))
    before = [r.next for r in nl2.regs]
    assert not S.specialize(nl2, None)
    assert [r.next for r in nl2.regs] == before


def test_enabled(monkeypatch):
    class C:
        opts = {}
    monkeypatch.delenv("ZSP_SPECIALIZE", raising=False)
    assert not S.enabled(None, C())
    C.opts = {"specialize": True}
    assert S.enabled(None, C())
    monkeypatch.setenv("ZSP_SPECIALIZE", "0")
    assert not S.enabled(None, C())
    monkeypatch.setenv("ZSP_SPECIALIZE", "1")
    C.opts = {}
    assert S.enabled(None, C())


def _rand(rng, w, depth):
    if depth == 0 or rng.random() < 0.2:
        return rng.choice([T.var("x", 8), T.var("y", 8), T.const(rng.randrange(256), 8),
                           T.concat(Q, T.const(rng.randrange(64), 6))])
    c = rng.choice([T.eq(Q, k(rng.randrange(4))), A, T.slice_(Q, rng.randrange(2), 1)])
    op = rng.choice(["ite", "ite", "add", "xor"])
    if op == "ite":
        return T.ite(c, _rand(rng, w, depth - 1), _rand(rng, w, depth - 1))
    f = {"add": T.add, "xor": T.xor}[op]
    return f(_rand(rng, w, depth - 1), _rand(rng, w, depth - 1))


def test_random_expansions():
    rng = random.Random(4)
    for _ in range(60):
        t = _rand(rng, 8, 4)
        equal(t, S.expand(t, Q, rules_for(None)))


def test_pipeline_runs_specialize_checked(monkeypatch):
    """On when asked; checked equivalent as it runs (raises otherwise)."""
    from zuspec.synth.opt.pipeline import default_manager, optimize
    assert "specialize" in default_manager().passes
    monkeypatch.setenv("ZSP_SPECIALIZE", "1")
    out = T.ite(T.eq(Q, k(1)), T.ite(T.eq(Q, k(1)), X8, Y8),
                T.ite(T.eq(Q, k(2)), Y8, X8))
    nl = fsm(T.ite(A, T.add(Q, k(1)), Q), out)
    optimize(nl, LowerOptions(verify_passes=True))
