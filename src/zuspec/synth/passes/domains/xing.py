"""Crossing ports (fw-hdl-spec semantics/processes.md, "Crossings" and
"Register or wire"; fw-hdl sync-task-domains X1).

A signal that a component's task code (``ProcKind.TASK`` blocks: ``run()``
and what it calls) reads or writes is a crossing port; nothing declares it.
Per component instance, :func:`check_xing` derives its crossing ports
(``zuspec.ir.core.XingPort``) and checks:

- ``FW-E-RUN-SYNC-ACCESS``: task code may touch its own ports, bundles and
  local signals, and its direct children's ports (and their bundles'
  members). A child's local signal, or anything in a grandchild or deeper,
  is the error, on the signal;
- ``FW-E-WRITE-MULTI``: a signal written by a comb block and by task code
  of the same component, on the signal. A step block and task code of the
  same component is not an error: the block's write is the port's default
  (C5), named in the port's ``default``.

A crossing port's ``clock``/``reset`` is a ``DomainRef`` to its interface,
written in the component (it resolves as ``Resolution.ref`` does), set when
the interface resolves to a domain of that kind.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Tuple

import zuspec.ir.core as ir

from .crossing import DomainDiag
from .resolve import Inst, Resolution, path_names


@dc.dataclass
class XingResult:
    """What :func:`check_xing` found: each instance's crossing ports, by
    instance path, in the order the task blocks name them; and the
    diagnostics."""
    ports: Dict[str, List[ir.XingPort]] = dc.field(default_factory=dict)
    diags: List[DomainDiag] = dc.field(default_factory=list)


def _field(t: ir.DataTypeComponent, name: str) -> Optional[ir.Field]:
    for f in t.fields:
        if f.name == name:
            return f
    return None


def _is_port(f: ir.Field) -> bool:
    """A port or a bundle in a role, not a local signal."""
    return isinstance(f, ir.FieldInOut) or getattr(f, "role", None) is not None


def _scope(res: Resolution, i: Inst, p: Tuple[str, ...]) -> Tuple[Optional[Inst], bool]:
    """Where ``p`` (from ``i``) lives, and whether task code of ``i`` may
    touch it: ``(i, True)`` for its own signal, ``(child, ok)`` for a
    child's, ``(None, True)`` when the path doesn't resolve (not checked)."""
    head = i.children.get(p[0])
    if head is None:
        return (i, True) if _field(i.t, p[0]) is not None else (None, True)
    if len(p) < 2:
        return None, True
    if p[1] in head.children:
        return head, False                       # a grandchild or deeper
    f = _field(head.t, p[1])
    if f is None:
        return None, True
    return head, _is_port(f)


def _dom(res: Resolution, i: Inst, p: Tuple[str, ...], kind: str) -> Optional[ir.DomainRef]:
    if kind not in res.kinds:
        return None
    r = ir.DomainRef(kind=kind, target=list(p))
    return r if res.ref(i, r) is not None else None


def check_xing(res: Resolution, clock_kind: str = "fw_clock_kind",
               reset_kind: str = "fw_reset_kind") -> XingResult:
    """The crossing ports and their diagnostics, over every instance of
    ``res`` (see the module)."""
    out = XingResult()
    for i in res.insts:
        blocks = getattr(i.t, "proc_blocks", None) or []
        task = [b for b in blocks if b.kind == ir.ProcKind.TASK]
        if not task:
            continue
        step_w: Dict[Tuple[str, ...], str] = {}
        comb_w = set()
        for b in blocks:
            for w in b.writes:
                if b.kind == ir.ProcKind.STEP:
                    step_w.setdefault(path_names(w), b.name)
                elif b.kind == ir.ProcKind.COMB:
                    comb_w.add(path_names(w))
        seen: Dict[Tuple[str, ...], ir.XingPort] = {}
        order: List[Tuple[str, ...]] = []
        for b in task:
            for paths, attr in ((b.reads, "read"), (b.writes, "written")):
                for raw in paths:
                    p = path_names(raw)
                    if p not in seen:
                        seen[p] = ir.XingPort(path=list(raw))
                        order.append(p)
                    setattr(seen[p], attr, True)
        ports: List[ir.XingPort] = []
        for p in order:
            x = seen[p]
            full = ".".join((i.path,) + p)
            where, ok = _scope(res, i, p)
            if not ok:
                out.diags.append(DomainDiag(
                    "FW-E-RUN-SYNC-ACCESS", full,
                    "task code touches a signal that is not its component's own "
                    "or a direct child's port"))
                continue
            if x.written and p in comb_w:
                out.diags.append(DomainDiag(
                    "FW-E-WRITE-MULTI", full,
                    "written by a comb block and by task code"))
            x.default = step_w.get(p, "")
            if where is not None:
                x.clock = _dom(res, i, p, clock_kind)
                x.reset = _dom(res, i, p, reset_kind)
            ports.append(x)
        out.ports[i.path] = ports
    return out
