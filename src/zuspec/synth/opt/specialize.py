"""Specialization on FSM state (A4): inside state *s* the state register is a
constant, so each term that reads it is rebuilt per value and merged back:

    t  ->  ite(q == 0, t[q:=0], ite(q == 1, t[q:=1], ... t[q:=last]))

The expansion is exact (every value has an arm, the last without a compare),
so it needs no reachability. Each cofactor is rebuilt by the smart
constructors of ``proc/term.py`` and the ``simplify`` rules, which fold what
the constant makes dead. A register is specialized only if the netlist's terms
get smaller: each term is expanded only if its own cone shrinks, and the set
only if the netlist's DAG (shared nodes counted once) does.

Candidates: registers of at most ``MAX_W`` bits that some term compares with
a constant or slices (the state of an FSM), and 1-bit registers.

Off by default (on DES the FSM state has two or three reads left after Q3 and
A5a): on with opts ``specialize=True`` or ``$ZSP_SPECIALIZE=1``;
``$ZSP_SPECIALIZE=0`` forces it off.
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Set

from ..proc import term as T

MAX_W = 3                              # at most 8 cofactors per register


def enabled(nl, ctx) -> bool:
    env = os.environ.get("ZSP_SPECIALIZE")
    if env is not None:
        return env != "0"
    return bool(ctx is not None and ctx.opts.get("specialize", False))


def _nodes(roots: Iterable[T.Term]) -> Set[T.Term]:
    seen: Set[T.Term] = set()
    stack = list(roots)
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        stack.extend(u.args)
    return seen


def _subst(t: T.Term, q: T.Term, v: T.Term, memo: Dict[T.Term, T.Term]) -> T.Term:
    """*t* with leaf *q* replaced by *v* (iterative: deep terms)."""
    stack = [(t, False)]
    while stack:
        u, done = stack.pop()
        if u in memo:
            continue
        if u is q:
            memo[u] = v
        elif not u.args:
            memo[u] = u
        elif not done:
            stack.append((u, True))
            stack.extend((a, False) for a in u.args if a not in memo)
        else:
            args = [memo[a] for a in u.args]
            memo[u] = (T.rebuild(u, args)
                       if any(x is not y for x, y in zip(args, u.args)) else u)
    return memo[t]


def candidates(nl, nodes: Set[T.Term]) -> List[T.Term]:
    """State-register vars of *nl* worth expanding, in register order."""
    regs = {r.name: r for r in nl.regs if r.w <= MAX_W}
    hits: Set[str] = {n for n, r in regs.items() if r.w == 1}
    for u in nodes:
        if u.op == "eq" and any(a.op == "const" for a in u.args):
            hits.update(a.name for a in u.args if a.op == "var" and a.name in regs)
        elif u.op == "slice" and u.args[0].op == "var" and u.args[0].name in regs:
            hits.add(u.args[0].name)
    return [T.var(n, regs[n].w) for n in regs if n in hits]


def expand(t: T.Term, q: T.Term, rules) -> T.Term:
    """Shannon expansion of *t* on all values of var *q*."""
    from .simplify import simplify_term
    smemo: Dict[T.Term, T.Term] = {}
    n = 1 << q.w
    arms = [simplify_term(_subst(t, q, T.const(v, q.w), {}), rules, smemo)
            for v in range(n)]
    # states with the same cofactor share one arm; the most common one is the
    # default, so a term that differs in one state is one compare
    vals: Dict[T.Term, List[int]] = {}
    for v, a in enumerate(arms):
        vals.setdefault(a, []).append(v)
    order = sorted(vals, key=lambda a: (len(vals[a]), -vals[a][0]))
    r = order[-1]
    for a in order[:-1]:
        c = T.ZERO
        for v in vals[a]:
            c = T.or_(c, T.eq(q, T.const(v, q.w)))
        r = T.ite(c, a, r)
    return r


def specialize(nl, ctx) -> bool:
    """Expand the netlist's terms on each candidate register where that makes
    them smaller; True if any changed."""
    from . import passes as P
    from .narrow import _terms
    from .simplify import rules_for
    rules = rules_for(ctx.opts if ctx is not None else None)
    changed = False
    roots = _terms(nl)
    for q in candidates(nl, _nodes(roots)):
        roots = _terms(nl)
        before = len(_nodes(roots))
        m: Dict[T.Term, T.Term] = {}
        for t in roots:
            if t in m or q not in _nodes([t]):
                continue
            u = expand(t, q, rules)
            if u is not t and len(_nodes([u])) < len(_nodes([t])):
                m[t] = u
        if not m:
            continue
        after = len(_nodes([m.get(t, t) for t in roots]))
        if after < before:
            P._subst_all(nl, m)
            changed = True
    return changed
