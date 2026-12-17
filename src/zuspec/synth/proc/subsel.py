"""Subtract before select: ``a - sel(x, y, a)`` -> ``sel(a - x, a - y, 0)``.

A ``sub(a, b)`` whose subtrahend ``b`` is a selection (an ``ite`` tree,
possibly split by the term builder into a ``concat`` of ``ite`` trees over
slices of the same leaves, e.g. ``{t11, t8}`` where an arm was itself a
concat) with ``a`` among its leaves becomes the same selection over the
differences ``a - leaf`` (``a - a = 0``). The conditions are kept as they
are (not cofactored: that would add compares); only the arms are chosen.
The subtract then runs in parallel with the compares that pick ``b``
instead of after them: on axi_dma's ``left <= left - burst_of(addr, left)``
the path compare -> mux -> compare -> mux -> subtract loses its subtract.
It costs one subtractor per leaf other than ``a`` (minus the one shared).

Opt-in: LowerOptions.sub_select (from_core fix 10s, fw-hdl-gpform 10.2).

Add before select (LowerOptions.add_select, from_core fix 11a, fw-hdl-gpform
11.1): ``a + sel(x, y)`` -> ``sel(a + x, a + y)`` for any small selection
(``a`` need not be an arm); on axi_dma's ``addr <= addr + burst_of(..)`` the
add runs beside the compares. One adder per arm.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional

from . import term as T

MAX_CONDS = 3       # distinct selecting conditions (2**3 arms at most)
MAX_LEAVES = 4      # distinct full-width arms after the expansion


def _conds(b: T.Term, acc: List[T.Term], seen: set) -> bool:
    """The ``ite`` conditions of the selection *b* (through concat/slice),
    in first-seen order; False when there are too many."""
    if b in seen:
        return True
    seen.add(b)
    if b.op == "ite":
        c = b.args[0]
        if c not in acc:
            acc.append(c)
            if len(acc) > MAX_CONDS:
                return False
        return _conds(b.args[1], acc, seen) and _conds(b.args[2], acc, seen)
    if b.op in ("concat", "slice"):
        return all(_conds(a, acc, seen) for a in b.args)
    return True


def _pick(b: T.Term, c: T.Term, v: bool, memo: Dict[T.Term, T.Term]) -> T.Term:
    """*b* with every ``ite`` on *c* replaced by its *v* arm (only the
    selection's own structure: concat, slice, ite; leaves are untouched)."""
    r = memo.get(b)
    if r is not None:
        return r
    if b.op == "ite":
        if b.args[0] is c:
            r = _pick(b.args[1] if v else b.args[2], c, v, memo)
        else:
            r = T.ite(b.args[0], _pick(b.args[1], c, v, memo), _pick(b.args[2], c, v, memo))
    elif b.op == "concat":
        r = T.concat(*[_pick(a, c, v, memo) for a in b.args])
    elif b.op == "slice":
        r = T.slice_(_pick(b.args[0], c, v, memo), b.val, b.w)
    else:
        r = b
    memo[b] = r
    return r


def _expand(b: T.Term, conds: List[T.Term], leaves: List[T.Term]):
    """The selection *b* as a tree on *conds* (in order) over its arms:
    ("leaf", term) or ("ite", cond, then, else); arms go into *leaves*."""
    for i, c in enumerate(conds):
        t = _pick(b, c, True, {})
        e = _pick(b, c, False, {})
        if t is e:
            continue
        return ("ite", c, _expand(t, conds[i + 1:], leaves), _expand(e, conds[i + 1:], leaves))
    if b not in leaves:
        leaves.append(b)
    return ("leaf", b)


def _build(tree, a: T.Term, fn=T.sub) -> T.Term:
    if tree[0] == "leaf":
        return fn(a, tree[1])
    return T.ite(tree[1], _build(tree[2], a, fn), _build(tree[3], a, fn))


def _selection(b: T.Term):
    """(tree, arms) of the small selection *b*, or None."""
    if b.op not in ("ite", "concat"):
        return None
    conds: List[T.Term] = []
    if not _conds(b, conds, set()) or not conds:
        return None
    leaves: List[T.Term] = []
    tree = _expand(b, conds, leaves)
    if tree[0] == "leaf" or len(leaves) > MAX_LEAVES:
        return None
    # every arm must be a whole term again (a slice-split arm that did not
    # merge back would leave the subtract split too)
    if any(x.op in ("ite", "concat") for x in leaves):
        return None
    return tree, leaves


def sub_select(a: T.Term, b: T.Term) -> Optional[T.Term]:
    """``a - b`` as a selection of differences, or None when *b* is not a
    small selection with *a* among its arms."""
    s = _selection(b)
    if s is None or a not in s[1]:
        return None
    return _build(s[0], a)


def add_select(a: T.Term, b: T.Term) -> Optional[T.Term]:
    """``a + b`` (either order) as a selection of sums, or None when neither
    operand is a small selection (or both are)."""
    for x, y in ((a, b), (b, a)):
        if x.op in ("ite", "concat") or x.op == "const":
            continue
        s = _selection(y)
        if s is not None:
            return _build(s[0], x, T.add)
    return None


def rewrite(t: T.Term, memo: Dict[T.Term, T.Term], count: List[int],
            sub: bool = True, add: bool = False) -> T.Term:
    r = memo.get(t)
    if r is not None:
        return r
    if not t.args:
        r = t
    else:
        args = [rewrite(x, memo, count, sub, add) for x in t.args]
        r = T.rebuild(t, args) if any(x is not y for x, y in zip(args, t.args)) else t
        s = None
        if sub and r.op == "sub":
            s = sub_select(r.args[0], r.args[1])
        elif add and r.op == "add":
            s = add_select(r.args[0], r.args[1])
        if s is not None:
            count[0 if r.op == "sub" else 1] += 1
            r = s
    memo[t] = r
    return r


def sub_over_select(nl, report: Optional[List[str]] = None, sub: bool = True,
                    add: bool = False):
    """Rewrite *nl*'s register next values, wires and outputs in place
    (*sub*: LowerOptions.sub_select; *add*: LowerOptions.add_select)."""
    memo: Dict[T.Term, T.Term] = {}
    count = [0, 0]
    f = lambda t: rewrite(t, memo, count, sub, add)   # noqa: E731
    nl.regs[:] = [dc.replace(r, next=f(r.next)) for r in nl.regs]
    nl.wires[:] = [(n, f(t)) for n, t in nl.wires]
    nl.outputs[:] = [(n, f(t)) for n, t in nl.outputs]
    if count[0] and report is not None:
        report.append(f"sub over select: {count[0]} subtracts of a selection "
                      "made selections of differences")
    if count[1] and report is not None:
        report.append(f"add over select: {count[1]} adds of a selection "
                      "made selections of sums")
    return nl
