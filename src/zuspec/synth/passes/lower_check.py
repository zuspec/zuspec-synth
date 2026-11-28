"""Checks that apply only when a design is lowered to RTL (fw-hdl-spec
semantics/domains.md, "Lookup"; semantics/protocols.md, "Endpoints and
sockets", Resolution). Simulation keeps both cases legal.

- **Reset domain.** Every lowered component has a reset domain, at least
  inherited: a top whose default reset domain resolves to null is
  ``FW-E-DOM-NONE``, on the top, when the design has process code (a
  step, comb or task block). A structural design (signals, connections,
  externs) needs none.
- **Hand-off target ports.** A port that resolves to no export is legal at
  a lowering top when its owner's ``run()`` is hand-off only (a
  ``ProcKind.TASK`` block named ``run``; a front end reports a ``run()``
  that does more as ``FW-E-EMIT-RUN``) and no step or comb block calls
  through it: lowering drops the task code, the only user of the port, and
  the port's boundary is the crossings' ports. Any other port that
  resolves to no export is ``FW-E-SOCK-UNBOUND``, on the port.

:func:`check_lowering` runs over a concrete instance tree
(:class:`~zuspec.synth.passes.domains.Resolution`) and returns the
diagnostics; the front end reports them when it lowers.
"""
from __future__ import annotations

from typing import List

import zuspec.ir.core as ir

from .domains.crossing import DomainDiag
from .domains.resolve import Inst, Resolution, path_names
from .task_signal import _Endpoints

RESET_KIND = "fw_reset_kind"


def _sync_calls(i: Inst) -> set:
    """The endpoint paths (in ``i``) its step and comb blocks call through."""
    out = set()
    for b in getattr(i.t, "proc_blocks", None) or []:
        if b.kind != ir.ProcKind.TASK:
            for pc in b.port_calls:
                out.add(path_names(pc.path))
    return out


def _has_run(i: Inst) -> bool:
    return any(b.kind == ir.ProcKind.TASK and b.func == "run"
               for b in getattr(i.t, "proc_blocks", None) or [])


def handoff_port(res: Resolution, i: Inst, port) -> bool:
    """Whether port ``port`` (its path in ``i``) of instance ``i`` may stay
    unbound at a lowering top (see the module)."""
    return _has_run(i) and tuple(path_names(port)) not in _sync_calls(i)


def _reaches_export(eps: _Endpoints, p: str) -> bool:
    n = len(eps.ep) + 1
    while eps.kind(p) == "port" and p in eps.up and n:
        p, n = eps.up[p], n - 1
    return eps.kind(p) == "export"


def check_lowering(res: Resolution, reset_kind: str = RESET_KIND) -> List[DomainDiag]:
    """The lowering-only diagnostics of ``res`` (see the module)."""
    out: List[DomainDiag] = []
    code = any(getattr(i.t, "proc_blocks", None) for i in res.insts)
    if code and res.default(res.top, reset_kind) is None:
        out.append(DomainDiag(
            "FW-E-DOM-NONE", res.top.path,
            f"the lowered top has no reset domain ({reset_kind} default resolves to "
            f"null); every lowered component needs one, at least inherited"))
    eps = _Endpoints(res)
    for p, (i, e) in eps.ep.items():
        if e.kind != "port" or _reaches_export(eps, p):
            continue
        if not handoff_port(res, i, [e.name]):
            out.append(DomainDiag("FW-E-SOCK-UNBOUND", p, "resolves to no export"))
    return out
