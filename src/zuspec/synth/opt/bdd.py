"""Bounded BDDs on one-bit logic (A4): each 1-bit term built from ``and``,
``or``, ``xor``, ``not`` and ``ite`` gets a reduced ordered BDD over its
leaves (1-bit vars, slices, compares and any other non-boolean 1-bit
subterm). Two terms with the same BDD compute the same function, so

- a term whose BDD is a constant becomes the constant,
- a term whose BDD is one leaf (or its negation) becomes that leaf,
- a term whose BDD equals an earlier, smaller term's becomes that term (or
  its negation): the netlist computes the function once.

BDDs are bounded: a term over ``MAX_SUPPORT`` leaves, or one whose build adds
more than ``NODE_BUDGET`` nodes, is left alone (and so are the terms above
it); the whole pass stops adding nodes at ``TOTAL_BUDGET``. The variable order
is the order leaves are first met, bottom-up over the netlist.

Off by default: on with opts ``bdd=True`` or ``$ZSP_BDD=1``; ``$ZSP_BDD=0``
forces it off.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from ..proc import term as T

MAX_SUPPORT = 16
NODE_BUDGET = 2000
TOTAL_BUDGET = 200000

BOOL_OPS = ("and", "or", "xor", "not", "ite")


def enabled(nl, ctx) -> bool:
    env = os.environ.get("ZSP_BDD")
    if env is not None:
        return env != "0"
    return bool(ctx is not None and ctx.opts.get("bdd", False))


class Over(Exception):
    """A build went over its node budget."""


class Bdd:
    """A reduced ordered BDD manager without complement edges: node 0 is
    false, 1 is true, others are ``(level, lo, hi)``."""

    def __init__(self, limit: int = TOTAL_BUDGET):
        self.nodes: List[Tuple[int, int, int]] = [(1 << 30, 0, 0), (1 << 30, 1, 1)]
        self.unique: Dict[Tuple[int, int, int], int] = {}
        self.cache: Dict[Tuple[int, int, int], int] = {}
        self.limit = limit
        self.stop = limit

    def var(self, level: int) -> int:
        return self.mk(level, 0, 1)

    def mk(self, level: int, lo: int, hi: int) -> int:
        if lo == hi:
            return lo
        key = (level, lo, hi)
        n = self.unique.get(key)
        if n is None:
            if len(self.nodes) >= self.stop:
                raise Over()
            n = len(self.nodes)
            self.nodes.append(key)
            self.unique[key] = n
        return n

    def ite(self, f: int, g: int, h: int) -> int:
        if f == 1:
            return g
        if f == 0:
            return h
        if g == h:
            return g
        if g == 1 and h == 0:
            return f
        key = (f, g, h)
        r = self.cache.get(key)
        if r is not None:
            return r
        lv = min(self.nodes[f][0], self.nodes[g][0], self.nodes[h][0])
        f0, f1 = self._cof(f, lv)
        g0, g1 = self._cof(g, lv)
        h0, h1 = self._cof(h, lv)
        r = self.mk(lv, self.ite(f0, g0, h0), self.ite(f1, g1, h1))
        self.cache[key] = r
        return r

    def _cof(self, f: int, lv: int) -> Tuple[int, int]:
        n = self.nodes[f]
        return (n[1], n[2]) if n[0] == lv else (f, f)

    def not_(self, f: int) -> int:
        return self.ite(f, 0, 1)

    def and_(self, f: int, g: int) -> int:
        return self.ite(f, g, 0)

    def or_(self, f: int, g: int) -> int:
        return self.ite(f, 1, g)

    def xor(self, f: int, g: int) -> int:
        return self.ite(f, self.not_(g), g)


def _is_bool(u: T.Term) -> bool:
    return u.w == 1 and u.op in BOOL_OPS


def _post(roots) -> List[T.Term]:
    """Nodes under *roots*, children first (iterative: deep terms)."""
    out: List[T.Term] = []
    seen = set()
    stack = [(t, False) for t in roots]
    while stack:
        u, done = stack.pop()
        if done:
            out.append(u)
            continue
        if u in seen:
            continue
        seen.add(u)
        stack.append((u, True))
        stack.extend((a, False) for a in u.args if a not in seen)
    return out


def _size(t: T.Term, memo: Dict[T.Term, int]) -> int:
    n = memo.get(t)
    if n is None:
        from .specialize import _nodes
        n = memo[t] = len(_nodes([t]))
    return n


def bdd_map(roots) -> Dict[T.Term, T.Term]:
    """Replacements for the 1-bit boolean terms under *roots* (see module)."""
    mgr = Bdd()
    level: Dict[T.Term, int] = {}            # leaf -> BDD level
    f: Dict[T.Term, Optional[int]] = {}      # term -> BDD (None: over budget)
    sup: Dict[T.Term, Optional[frozenset]] = {}
    rep: Dict[int, T.Term] = {}              # BDD -> smallest term (or leaf)
    sizes: Dict[T.Term, int] = {}
    m: Dict[T.Term, T.Term] = {}
    built: List[T.Term] = []                 # boolean terms with a BDD
    neg: Dict[int, Optional[int]] = {}       # BDD -> its complement

    def leaf(u: T.Term) -> int:
        lv = level.get(u)
        if lv is None:
            lv = level[u] = len(level)
        sup[u] = frozenset((u,))
        b = mgr.var(lv)
        rep.setdefault(b, u)
        return b

    for u in _post(roots):
        if u.w != 1 or u in f:
            continue
        if u.op == "const":
            f[u] = u.val & 1
            sup[u] = frozenset()
            continue
        if not _is_bool(u):
            try:
                f[u] = leaf(u)
            except Over:
                f[u] = None
            continue
        args = u.args
        if any(f.get(a) is None for a in args):
            f[u] = None
            continue
        s = frozenset().union(*(sup[a] for a in args))
        if len(s) > MAX_SUPPORT:
            f[u] = None
            continue
        sup[u] = s
        mgr.stop = min(mgr.limit, len(mgr.nodes) + NODE_BUDGET)
        try:
            b = [f[a] for a in args]
            if u.op == "not":
                r = mgr.not_(b[0])
            elif u.op == "ite":
                r = mgr.ite(b[0], b[1], b[2])
            else:
                op = {"and": mgr.and_, "or": mgr.or_, "xor": mgr.xor}[u.op]
                r = b[0]
                for x in b[1:]:
                    r = op(r, x)
        except Over:
            f[u] = None
            continue
        f[u] = r
        if r in (0, 1):
            m[u] = T.ONE if r else T.ZERO
            continue
        built.append(u)
        if r not in neg:
            try:
                neg[r] = mgr.not_(r)
            except Over:
                neg[r] = None
        e = rep.get(r)
        if e is None or _size(u, sizes) < _size(e, sizes):
            rep[r] = u
    # each term becomes the smallest term (or leaf) of its function, or the
    # negation of the smallest of the complement
    for u in built:
        r = f[u]
        e = rep[r]
        if e is not u and _size(e, sizes) < _size(u, sizes):
            m[u] = e
            continue
        ne = rep.get(neg[r]) if neg[r] is not None else None
        if (ne is not None and u.op != "not"
                and _size(ne, sizes) + 1 < _size(u, sizes)):
            m[u] = T.not_(ne)
    return m


def bdd(nl, ctx) -> bool:
    """Replace the netlist's 1-bit terms per ``bdd_map`` if that makes the
    netlist smaller; True if it changed."""
    from . import passes as P
    from .narrow import _terms
    from .specialize import _nodes
    roots = _terms(nl)
    m = bdd_map(roots)
    if not m:
        return False
    # a negated term, or a function whose own cone is shared anyway, can add
    # nodes: keep the map only if the netlist's DAG shrinks
    memo: Dict[T.Term, T.Term] = {}
    if len(_nodes([T.substitute(t, m, memo) for t in roots])) >= len(_nodes(roots)):
        return False
    P._subst_all(nl, m)
    return True
