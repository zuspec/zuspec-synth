"""Permutation chains folded to their source (synthesis-algorithms-plan "### C3", C3.3).

In straight-line code (a pipelined loop's ops, loops unrolled) a variable
updated by a chain of permutations under a few 1-bit selects::

    cd = PC1(key)
    cd = dir ? rotl(cd, 1) : rotr(cd, 1)        # round 1
    k1 = ... cd ...
    cd = dir ? rotl(cd, 1) : rotr(cd, 1)        # round 2
    ...

is rewritten so that every value of it is a permutation of one snapshot::

    cd = PC1(key)
    cd__src = cd
    cd = dir ? rotl(cd__src, 1) : rotr(cd__src, 1)
    k1 = ... (dir ? cd__src[a] : cd__src[b]) ...
    cd = dir ? rotl(cd__src, 2) : rotr(cd__src, 2)
    ...

Each value is wiring and one select per bit, and the reads of it read the
snapshot, so a pipeline (:mod:`.pipeline`) carries ``cd__src`` from stage
to stage, a plain copy, in place of each stage's rotated ``cd`` (a mux per
bit). The writes of ``cd`` itself are then dead unless read later.

A *permutation term* is built from vars, consts, slices, concats and ites
whose conditions are 1-bit; its data leaves (not under an ite's condition)
must all be snapshots. A value is replaced by its folded form only while
no leaf of that form has been written since; the folded form must stay
small (:data:`MAX_NODES_PER_BIT` nodes per bit).
"""
from __future__ import annotations

import dataclasses as dc
from typing import Callable, Dict, List, Optional, Set, Tuple

from . import ir as P
from . import term as T

MAX_NODES_PER_BIT = 4

_PERM_OPS = ("var", "const", "slice", "concat", "ite")


def _perm_leaves(t: T.Term) -> Optional[Tuple[Set[str], Set[str], int]]:
    """(data leaves, select leaves, node count) of a permutation term, or
    None if *t* is not one."""
    data: Set[str] = set()
    sel: Set[str] = set()
    seen: Set[T.Term] = set()
    stack = [t]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        if x.op not in _PERM_OPS:
            return None
        if x.op == "var":
            data.add(x.name)
        elif x.op == "ite":
            c = x.args[0]
            if c.w != 1:
                return None
            sel |= {v.name for v in T.leaves(c)}
            stack.extend(x.args[1:])
        else:
            stack.extend(x.args)
    return data, sel, len(seen)


def _cofactor(t: T.Term, memo: Dict[T.Term, T.Term]) -> T.Term:
    """*t* with each ite's arms simplified under its condition (``c ? x :
    (y & ~c)`` is ``c ? x : y``), through concats and slices."""
    r = memo.get(t)
    if r is not None:
        return r
    if t.op == "ite":
        c = t.args[0]
        a = T.substitute(t.args[1], {c: T.const(1, 1)})
        b = T.substitute(t.args[2], {c: T.const(0, 1)})
        r = T.ite(c, _cofactor(a, memo), _cofactor(b, memo))
    elif t.op in ("concat", "slice"):
        r = T.rebuild(t, [_cofactor(x, memo) for x in t.args])
    else:
        r = t
    memo[t] = r
    return r


def fold_permutations(ops: List[P.Assign],
                      new_var: Callable[[str, int], P.Var]) -> Tuple[List[P.Assign], List[int]]:
    """*ops* with permutation chains read from snapshots (module doc), and
    for each new op the index of the op it came from (a snapshot: the op it
    was inserted before). *new_var* (name, width) makes a snapshot var."""
    out: List[P.Assign] = []
    origin: List[int] = []
    src: Dict[str, P.Var] = {}               # var -> its snapshot var
    snaps: Set[str] = set()
    perm: Dict[str, Tuple[T.Term, Set[str]]] = {}   # var -> (folded value, its leaves)

    def small(n: int, w: int) -> bool:
        return n <= MAX_NODES_PER_BIT * w + 8

    for j, a in enumerate(ops):
        v, w = a.var.name, a.var.w
        m = {T.var(x, f.w): f for x, (f, _) in perm.items()}
        val = T.substitute(a.value, m) if m else a.value
        pl = _perm_leaves(val) if val.op != "const" else None
        if pl is None and val.op in ("ite", "concat"):
            cf = _cofactor(val, {})
            pl = _perm_leaves(cf)
            if pl is not None:
                val = cf
        if pl is not None and pl[0] - snaps == {v} and v not in pl[1] and small(pl[2], w):
            # a self-update from v's current value: snapshot it first
            s = src.get(v)
            if s is None:
                s = src[v] = new_var(f"{v}__src", w)
                snaps.add(s.name)
            out.append(P.Assign(s, T.var(v, w), loc=a.loc))
            origin.append(j)
            perm = {x: e for x, e in perm.items() if s.name not in e[1]}
            val = T.substitute(val, {T.var(v, w): T.var(s.name, w)})
            pl = _perm_leaves(val)
        out.append(dc.replace(a, value=val))
        origin.append(j)
        perm = {x: e for x, e in perm.items() if x != v and v not in e[1]}
        if pl is not None and not pl[0] - snaps and small(pl[2], w) and v not in pl[1]:
            perm[v] = (val, pl[0] | pl[1])
    return out, origin
