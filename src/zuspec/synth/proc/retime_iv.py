"""Retiming of induction variables on the proc IR (fw-des synthesis plan B4a).

A loop over cycles whose body ends ``...; await; tail; i = i + k`` keeps
the index's adder in front of everything the next pass reads the index for:
the register holds ``i`` and each read sees the flop. When the tail (the
wait, the updates after its edge and the statements up to the step) neither
reads nor writes ``i``, the step moves ahead of the wait. The register then
holds the next index across the edge and the adder moves off the path that
starts at the index (the Q3 hand fix 1a, ``from_core._step_ahead``, in
general form). Assignments that follow the step and read only the moved
values (a narrow shadow of the index, fix 3b) move with it, in order.

Legal because ``i`` is private to the process: no port, continuous
assignment or observed term reads it, so its value during the wait is not
seen; no statement up to the step's old place sees it; and there is no
``break``/``continue`` after the wait (an exit there would see it stepped).
The loop's test reads ``i`` after the body, where both forms agree.

A loop index's constant start (``...; wait-loop; tail; i = 0; loop
{... i = i + 1}``) moves ahead of the waiting loop before it when the loop
and the tail don't touch ``i`` (the Q3 hand fix 3a, ``from_core._hoist_inits``,
in general form): the register then holds the start in the cycle the index's
loop begins, and the first pass reads the flop, as every other pass does,
rather than a mux of the constant and the flop. Only past one waiting loop,
and only for vars the next waiting loop updates (its index, a shadow of
it); assignments right after one that read only moved values move with it. Legal for the same
reasons: ``i`` is private and nothing up to its old place reads it.
"""
from __future__ import annotations

import dataclasses as dc
from typing import List, Optional, Set

from . import ir as P
from . import term as T


def retime_iv(d: P.Design) -> int:
    """Moves induction steps ahead of the trailing wait in every waiting loop
    of ``d``'s processes, in place. Returns the number of assignments moved."""
    public = _public(d)
    n = 0
    for p in d.procs:
        if not p.comb:
            n += _walk(p.body, public)
    return n


# -- what the outside can see --------------------------------------------------
def _public(d: P.Design) -> Set[str]:
    """Names of vars whose value the outside sees in some cycle: ports, vars
    read by continuous assignments, terms observed at awaits, and anything
    an instance connects to (conservative)."""
    out = {pt.var.name for pt in d.ports}
    out |= {v.name for v in d.vars if v.kind in ("in", "out", "net")}
    for a in d.assigns:
        out |= _names(a.value)
    for p in d.procs:
        for s in _stmts(p.body):
            if isinstance(s, P.Await):
                for t in s.observe:
                    out |= _names(t)
    for inst in d.instances:
        out |= _reads(inst) | _writes(inst)
    return out


# -- the rewrite ---------------------------------------------------------------
def _walk(body: List[P.Stmt], public: Set[str]) -> int:
    n = 0
    for s in body:
        for sub in _sublists(s):
            n += _walk(sub, public)
        if isinstance(s, P.Loop) and s.trip is None and _waits(s.body):
            n += _retime(s.body, public)
    n += _hoist_starts(body, public)
    return n


def _retime(body: List[P.Stmt], public: Set[str]) -> int:
    j = next((k for k in range(len(body) - 1, -1, -1) if _waits([body[k]])), None)
    if j is None or j == len(body) - 1:
        return 0
    if any(_exits(s) for s in body[j:]):
        return 0
    moved: List[P.Assign] = []
    mnames: Set[str] = set()
    k = j + 1
    while k < len(body):
        s = body[k]
        if not _movable(s, body[j:k], moved, mnames, public):
            k += 1
            continue
        del body[k]
        moved.append(s)
        mnames.add(s.var.name)
    if moved:
        body[j:j] = moved
    return len(moved)


def _hoist_starts(body: List[P.Stmt], public: Set[str]) -> int:
    """Moves each index's constant start ahead of the waiting loop before it."""
    n = 0
    k = 0
    while k < len(body):
        s = body[k]
        if not _start(s, body[k + 1:], public):
            k += 1
            continue
        x = s.var.name
        j = k
        while j > 0 and not _touches(body[j - 1], x) and not _exits(body[j - 1]):
            j -= 1
            if _wait_loop(body[j]):
                break
        if j == k or not _wait_loop(body[j]):
            k += 1
            continue
        # the start and the assignments right after it that read only moved values
        moved = [s]
        mnames = {x}
        e = k + 1
        while e < len(body) and _follows(body[e], body[j:k], mnames, public):
            moved.append(body[e])
            mnames.add(body[e].var.name)
            e += 1
        del body[k:e]
        body[j:j] = moved
        n += len(moved)
        k = e
    return n


def _start(s, rest, public) -> bool:
    """``s`` is a private register's constant assignment and the next waiting
    loop in ``rest`` updates that register (its index, or a value kept with
    the index such as a narrow shadow of it, fix 3b)."""
    if not isinstance(s, P.Assign) or s.nb or s.var.kind != "reg":
        return False
    x = s.var.name
    if x in public or _names(s.value):
        return False
    nxt = next((t for t in rest if _wait_loop(t)), None)
    return nxt is not None and any(isinstance(a, P.Assign) and a.var.name == x
                                   for a in _stmts(nxt.body))


def _follows(s, between, mnames, public) -> bool:
    if not isinstance(s, P.Assign) or s.nb or s.var.kind != "reg":
        return False
    x, rd = s.var.name, _names(s.value)
    if x in public or x in mnames or not rd or not rd <= mnames:
        return False
    return not any(_touches(t, x) or _exits(t) for t in between)


def _wait_loop(s) -> bool:
    return isinstance(s, P.Loop) and s.trip is None and _waits(s.body)


def _touches(s, x: str) -> bool:
    return x in _reads(s) or x in _writes(s)


def _movable(s, between, moved, mnames, public) -> bool:
    """Whether ``s`` (after the wait) can go ahead of it, given the
    statements left between (the wait and what stays after it)."""
    if not isinstance(s, P.Assign) or s.nb:
        return False
    x = s.var.name
    if x in public or s.var.kind != "reg":
        return False
    rd = _names(s.value)
    # an induction step (reads its own var) or a value of what moved
    if x not in rd and not (rd and rd <= mnames):
        return False
    if any(m.var.name == x for m in moved):
        return False
    for t in between:
        if x in _reads(t) or x in _writes(t) or rd & _writes(t):
            return False
    return True


# -- statement helpers ---------------------------------------------------------
def _sublists(s) -> List[List[P.Stmt]]:
    if isinstance(s, P.If):
        return [s.then, s.orelse]
    if isinstance(s, (P.Loop, P.Region)):
        return [s.body]
    if isinstance(s, P.Par):
        return list(s.branches)
    return []


def _stmts(body):
    for s in body:
        yield s
        for sub in _sublists(s):
            yield from _stmts(sub)


def _waits(body) -> bool:
    return any(isinstance(s, (P.Await, P.Lock)) or isinstance(s, P.Par)
               or (isinstance(s, P.Region) and s.timed and s.call)
               for s in _stmts(body))


def _exits(s) -> bool:
    """A break or continue of the enclosing loop in ``s``."""
    if isinstance(s, (P.Break, P.Continue)):
        return True
    if isinstance(s, P.Loop):
        return False                     # its own loop's
    return any(_exits(x) for sub in _sublists(s) for x in sub)


def _names(t) -> Set[str]:
    return {v.name for v in T.leaves(t)} if isinstance(t, T.Term) else set()


def _reads(x, out: Optional[Set[str]] = None) -> Set[str]:
    """Names of vars any term in ``x`` reads (a statement, recursively)."""
    out = set() if out is None else out
    if isinstance(x, T.Term):
        out |= _names(x)
    elif isinstance(x, (list, tuple)):
        for y in x:
            _reads(y, out)
    elif dc.is_dataclass(x) and not isinstance(x, (type, P.Var)):
        for f in dc.fields(x):
            _reads(getattr(x, f.name), out)
    return out


def _writes(x, out: Optional[Set[str]] = None) -> Set[str]:
    """Names of vars ``x`` may write: any var it names outside a term (an
    assignment's target, a call's result or output; conservative)."""
    out = set() if out is None else out
    if isinstance(x, P.Var):
        out.add(x.name)
    elif isinstance(x, (list, tuple)):
        for y in x:
            _writes(y, out)
    elif dc.is_dataclass(x) and not isinstance(x, type):
        for f in dc.fields(x):
            _writes(getattr(x, f.name), out)
    return out
