"""Split an assignment into one operator per assignment (three-address form).

``split_assign(a, fresh)`` turns ``v = <term>`` into one assignment per
operator of the term that costs delay (:data:`.delay.FREE_OPS` cost nothing
and stay inside the operator that reads them), each into a fresh temporary,
then ``v = <the last operator>``. An engine can then put a clock edge between
any two of them. A subterm used twice gets one temporary.

``fresh(w)`` makes the temporaries: a :class:`~.ir.Var` of width ``w``. The
caller adds them to the design's vars.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Callable, Dict, List

from . import ir as P
from . import term as T
from .delay import FREE_OPS


def ops(t: T.Term) -> int:
    """The number of operators in ``t`` that cost delay (each counted once)."""
    seen = set()

    def walk(x: T.Term) -> None:
        if x in seen:
            return
        seen.add(x)
        for a in x.args:
            walk(a)
    walk(t)
    return sum(1 for x in seen if x.op not in FREE_OPS)


def split_assign(a: P.Assign, fresh: Callable[[int], P.Var]) -> List[P.Stmt]:
    """``a`` as one assignment per costly operator (the module docstring);
    ``[a]`` when it has at most one."""
    if ops(a.value) <= 1:
        return [a]
    out: List[P.Stmt] = []
    done: Dict[T.Term, T.Term] = {}

    def walk(x: T.Term) -> T.Term:
        if x in done:
            return done[x]
        y = T.rebuild(x, [walk(c) for c in x.args]) if x.args else x
        if x.op not in FREE_OPS and x is not a.value:
            v = fresh(x.w)
            out.append(P.Assign(v, y, loc=a.loc))
            y = T.var(v.name, v.w)
        done[x] = y
        return y
    top = walk(a.value)
    out.append(dc.replace(a, value=top))
    return out
