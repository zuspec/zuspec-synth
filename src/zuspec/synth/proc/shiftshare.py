"""One shifter for the exclusive shifts of a selection.

A selection is an ``If`` tree whose arms are either one nested ``If`` or a
list of assignments (no assignment comes before a condition, so every
condition and every assigned value reads the vars as they are on entry). Its
leaves are exclusive: one runs per pass. The shifts of one width ``w`` at the
leaves (an assigned value, or an arm of a ``?:`` tree in it) become one
``w+1``-bit arithmetic right shift:

  - ``a >>> n`` shifts ``{a[w-1], a}``, ``a >> n`` shifts ``{1'b0, a}``;
  - ``a << n`` shifts ``{1'b0, reverse(a)}`` and reverses the result.

The operand and the amount are selected by a copy of the tree pruned to the
paths that reach a shift. Each leaf reads its result from the low ``w`` bits
of that one term (terms are hash-consed: one node; written out at each leaf,
it is one cell after a netlist's common-subexpression merge). The statements
stay as they were: a schedule still sees each arm on its own. (Computing it
in a var before the tree measured worse on fw_picorv32 under the delay
engine: an edge before that statement delays every arm, the ones without a
shift too.)
The values are the same for every amount (an amount of ``w`` or more gives 0,
or the sign for ``>>>``).

A shifter by a ``k``-bit amount is ``k`` levels of ``w`` muxes; sharing ``m``
of them costs one more mux level on the operand (and the amount's few bits):
it pays for ``m >= 2`` and any ``k >= 2``. Adds and compares are carry chains,
cheaper than the operand mux they would need: not shared here.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from . import ir as P
from . import term as T

SHIFTS = ("shl", "lshr", "ashr")


def share_shifts(d: P.Design, report: Optional[List[str]] = None) -> P.Design:
    """Rewrite ``d`` in place (each process's code) and return it."""
    report = report if report is not None else []
    for p in d.procs:
        _stmts(p, p.body, report)
    return d


def _stmts(p: P.Proc, ss: List[P.Stmt], report: List[str]) -> None:
    for s in ss:
        if isinstance(s, P.If):
            if not (_is_selection([s]) and _selection(p, s, report)):
                _stmts(p, s.then, report)
                _stmts(p, s.orelse, report)
        elif isinstance(s, (P.Loop, P.Region)):
            _stmts(p, s.body, report)
        elif isinstance(s, P.Par):
            for b in s.branches:
                _stmts(p, b, report)


def _selection(p: P.Proc, s: P.If, report: List[str]) -> bool:
    """Share the shifts of selection ``s`` (in place); whether any were."""
    widths: Dict[int, int] = {}
    for a in _leaf_assigns([s]):
        for t in _spine_leaves(a.value):
            if t.op in SHIFTS:
                widths[t.w] = widths.get(t.w, 0) + 1
    shared = False
    for w in sorted(widths):
        if widths[w] < 2 or not _one_per_path([s], w):
            continue
        # the shared shifter's operand and amount, selected by the tree
        x = _select([s], lambda t: _operand(t, w))
        nw = max(t.args[1].w for a in _leaf_assigns([s]) for t in _spine_leaves(a.value)
                 if t.op in SHIFTS and t.w == w)
        n = _select([s], lambda t: T.zext(t.args[1], nw) if _is_shift(t, w) else None)
        rt = T.ashr(x, n)
        # each shift leaf now reads every leaf's operand and condition: none
        # of them may be a var the tree assigns (an arm's earlier assignment)
        written = {a.var.name for a in _leaf_assigns([s])}
        if any(v.name in written for v in T.leaves(rt)):
            continue
        kinds = set()
        for a in _leaf_assigns([s]):
            a.value = _rewrite(a.value, w, rt, kinds)
        note = (f"{p.name}: {s.loc or 'a selection'}: {widths[w]} shifts of {w} bits "
                f"({', '.join(sorted(kinds))}) share one {w + 1}-bit shifter")
        if note not in report:
            report.append(note)
        shared = True
    return shared


# ------------------------------------------------------------------ tree
def _is_selection(ss: List[P.Stmt]) -> bool:
    if len(ss) == 1 and isinstance(ss[0], P.If):
        return _is_selection(ss[0].then) and _is_selection(ss[0].orelse)
    if not all(isinstance(s, P.Assign) for s in ss):
        return False
    # a value must not read what an earlier assignment of the arm wrote
    written = set()
    for a in ss:
        if any(v.name in written for v in T.leaves(a.value)):
            return False
        written.add(a.var.name)
    return True


def _leaf_assigns(ss: List[P.Stmt]):
    if len(ss) == 1 and isinstance(ss[0], P.If):
        yield from _leaf_assigns(ss[0].then)
        yield from _leaf_assigns(ss[0].orelse)
        return
    yield from ss


def _spine_leaves(t: T.Term):
    if t.op == "ite":
        yield from _spine_leaves(t.args[1])
        yield from _spine_leaves(t.args[2])
    else:
        yield t


def _is_shift(t: T.Term, w: int) -> bool:
    return t.op in SHIFTS and t.w == w


def _one_per_path(ss: List[P.Stmt], w: int) -> bool:
    """At most one assignment in each arm list holds a shift of width ``w``
    (the leaves of one ``?:`` tree are exclusive already)."""
    if len(ss) == 1 and isinstance(ss[0], P.If):
        return _one_per_path(ss[0].then, w) and _one_per_path(ss[0].orelse, w)
    return sum(any(_is_shift(t, w) for t in _spine_leaves(a.value)) for a in ss) <= 1


def _select(ss: List[P.Stmt], pick) -> Optional[T.Term]:
    """The tree pruned to the leaves ``pick`` gives a term for, as one term."""
    if len(ss) == 1 and isinstance(ss[0], P.If):
        a, b = _select(ss[0].then, pick), _select(ss[0].orelse, pick)
        if a is None or b is None:
            return a if b is None else b
        return T.ite(ss[0].cond, a, b)
    for a in ss:
        t = _select_term(a.value, pick)
        if t is not None:
            return t
    return None


def _select_term(t: T.Term, pick) -> Optional[T.Term]:
    if t.op == "ite":
        a, b = _select_term(t.args[1], pick), _select_term(t.args[2], pick)
        if a is None or b is None:
            return a if b is None else b
        return T.ite(t.args[0], a, b)
    return pick(t)


def _rev(t: T.Term) -> T.Term:
    return T.concat(*[T.slice_(t, i, 1) for i in range(t.w)])


def _operand(t: T.Term, w: int) -> Optional[T.Term]:
    if not _is_shift(t, w):
        return None
    a = t.args[0]
    if t.op == "shl":
        return T.concat(T.ZERO, _rev(a))
    if t.op == "lshr":
        return T.concat(T.ZERO, a)
    return T.concat(T.slice_(a, w - 1, 1), a)


def _rewrite(t: T.Term, w: int, r: T.Term, kinds: set) -> T.Term:
    if t.op == "ite":
        return T.ite(t.args[0], _rewrite(t.args[1], w, r, kinds), _rewrite(t.args[2], w, r, kinds))
    if not _is_shift(t, w):
        return t
    kinds.add({"shl": "<<", "lshr": ">>", "ashr": ">>>"}[t.op])
    low = T.slice_(r, 0, w)
    return _rev(low) if t.op == "shl" else low
