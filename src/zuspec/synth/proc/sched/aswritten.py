"""The as-written engine: untimed code runs as written, one cycle per edge
the source has, and nothing overlaps.

Its passes, in order (this is the one place the order is defined):

  1. ``check_locks``, then ``erase_locks``: with no overlap a lock never
     waits (proc.lockcheck);
  2. ``unroll_loops``: every kept loop, unrolled with constants folded
     (proc.unroll);
  3. drop the ``Region`` markers, except call regions (``Region.site``). A
     region's body is already the code to run: a call from untimed code into
     timed code (an opaque, tagged call, such as ``fw_component.tick``) runs
     its timed body inline, edges and all.

``Par`` stays, as the source wrote it. ``sched.finish`` (in the lowering)
then expands it (proc.par) and drops the call regions. The netlist is what
the flow produced before engines existed.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional

from .. import ir as P
from ..lockcheck import check_locks, erase_locks
from ..unroll import unroll_loops
from . import Scheduler


class AsWritten(Scheduler):
    name = "as-written"

    def schedule(self, d: P.Design, opts: Optional[Dict[str, object]] = None) -> P.Design:
        if opts:
            raise ValueError(f"as-written: no options ({', '.join(sorted(opts))})")
        check_locks(d)
        s = erase_locks(d)
        s = unroll_loops(s)
        s = drop_regions(s, keep_calls=True)
        return d if s is d else dc.replace(s, scheduled=self.name)


def drop_regions(d: P.Design, keep_calls: bool = False) -> P.Design:
    """A copy of ``d`` with every ``Region`` replaced by its body (``d``
    itself when there are none); with ``keep_calls``, call regions stay."""
    if not any(_has_region(p.body, keep_calls) for p in d.procs):
        return d
    return dc.replace(d, procs=[dc.replace(p, body=_splice(p.body, keep_calls))
                                if _has_region(p.body, keep_calls) else p for p in d.procs])


def _has_region(stmts, keep_calls: bool = False) -> bool:
    for s in stmts:
        if isinstance(s, P.Region) and not (keep_calls and s.site is not None):
            return True
        if isinstance(s, P.Region):
            if _has_region(s.body, keep_calls):
                return True
        if isinstance(s, P.If) and (_has_region(s.then, keep_calls) or
                                    _has_region(s.orelse, keep_calls)):
            return True
        if isinstance(s, P.Loop) and _has_region(s.body, keep_calls):
            return True
        if isinstance(s, P.Par) and any(_has_region(b, keep_calls) for b in s.branches):
            return True
    return False


def _splice(stmts: List[P.Stmt], keep_calls: bool = False) -> List[P.Stmt]:
    out: List[P.Stmt] = []
    for s in stmts:
        if isinstance(s, P.Region) and keep_calls and s.site is not None:
            out.append(dc.replace(s, body=_splice(s.body, keep_calls)))
        elif isinstance(s, P.Region):
            out.extend(_splice(s.body, keep_calls))
        elif isinstance(s, P.If):
            out.append(dc.replace(s, then=_splice(s.then, keep_calls),
                                  orelse=_splice(s.orelse, keep_calls)))
        elif isinstance(s, P.Loop):
            out.append(dc.replace(s, body=_splice(s.body, keep_calls)))
        elif isinstance(s, P.Par):
            out.append(dc.replace(s, branches=[_splice(b, keep_calls) for b in s.branches]))
        else:
            out.append(s)
    return out
