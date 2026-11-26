"""Task-sync crossing sides (fw-hdl-spec semantics/processes.md, "Task-sync
crossings", X1 and X2).

A task-to-sync crossing is a component field of type
``zuspec.ir.core.DataTypeSyncXing``; each process block lists the crossing
methods it calls in ``ProcBlock.xing_uses``. Per component instance,
:func:`check_sync_xing` checks each use against the crossing's sides:

=========== ======================= ======================================
Direction   Process side (task)     Sync side (the owner's step and comb)
=========== ======================= ======================================
TO_SYNC     ``put``, ``try_put``    ``valid``, ``peek``; ``take`` (step)
FROM_SYNC   ``get``, ``try_get``    ``ready``, ``waiting``; ``give`` (step)
=========== ======================= ======================================

- ``FW-E-XING-SIDE``: the sync side used from task code, or by the sync
  code of a component that is not the owner; the process side used from
  sync code;
- ``FW-E-XING-COMB``: ``take`` or ``give`` in a comb block.

Each is on the crossing (its instance path), once per crossing and code.
A use whose path does not name a crossing field is not checked.
"""
from __future__ import annotations

from typing import List, Optional, Set, Tuple

import zuspec.ir.core as ir

from .crossing import DomainDiag
from .resolve import Inst, Resolution, path_names

#: The process-side and sync-side methods of each direction.
PROC_SIDE = {ir.SyncXingDir.TO_SYNC: ("put", "try_put"),
             ir.SyncXingDir.FROM_SYNC: ("get", "try_get")}
SYNC_SIDE = {ir.SyncXingDir.TO_SYNC: ("valid", "peek", "take"),
             ir.SyncXingDir.FROM_SYNC: ("ready", "waiting", "give")}
#: The sync-side methods that change the crossing (step blocks only).
SYNC_CHANGE = ("take", "give")


def _xing(i: Inst, p: Tuple[str, ...]) -> Tuple[Optional[Inst], Optional[ir.DataTypeSyncXing]]:
    """The instance that owns crossing ``p`` (from ``i``) and its type, or
    ``(None, None)``."""
    o = i
    for n in p[:-1]:
        o = o.children.get(n)
        if o is None:
            return None, None
    for f in o.t.fields:
        if f.name == p[-1] and isinstance(f.datatype, ir.DataTypeSyncXing):
            return o, f.datatype
    return None, None


def check_sync_xing(res: Resolution) -> List[DomainDiag]:
    """The crossing-side diagnostics over every instance of ``res`` (see
    the module)."""
    out: List[DomainDiag] = []
    seen: Set[Tuple[str, str]] = set()

    def diag(code: str, path: str, msg: str) -> None:
        if (code, path) not in seen:
            seen.add((code, path))
            out.append(DomainDiag(code, path, msg))

    for i in res.insts:
        for b in getattr(i.t, "proc_blocks", None) or []:
            for u in b.xing_uses:
                p = path_names(u.path)
                if not p:
                    continue
                owner, t = _xing(i, p)
                if t is None:
                    continue
                full = ".".join((owner.path, p[-1]))
                m = u.method
                sync = m in SYNC_SIDE[t.direction]
                if not sync and m not in PROC_SIDE[t.direction]:
                    continue
                if b.kind == ir.ProcKind.TASK:
                    if sync:
                        diag("FW-E-XING-SIDE", full,
                             f"{m}: the sync side, used from task code ({b.name})")
                elif not sync:
                    diag("FW-E-XING-SIDE", full,
                         f"{m}: the process side, used from sync code ({b.name})")
                elif owner is not i:
                    diag("FW-E-XING-SIDE", full,
                         f"{m}: used by sync code of {i.path}, not the owner")
                elif m in SYNC_CHANGE and b.kind == ir.ProcKind.COMB:
                    diag("FW-E-XING-COMB", full, f"{m} in a comb block ({b.name})")
    return out
