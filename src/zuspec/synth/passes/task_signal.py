"""Task code touches no signal (fw-hdl-spec semantics/processes.md, "Task
code"; diagnostics.md ``FW-E-TASK-SIGNAL``).

**Task code** is a component's ``ProcKind.TASK`` blocks (``run()`` and
what it calls, an export's API task) and what they reach through API
ports: a call ``p.m(...)`` (``ProcBlock.port_calls``) resolves, through
the design's API connections, to the component that implements the API,
and its ``m`` (``DataTypeComponent.api_impls``) runs on the caller's
thread, so it is task code too, a *function* as well as a task; what that
implementation calls through its own ports is followed in turn. An API
function called only from ``step``/``comb`` code is not task code.

:func:`check_task_signal` reports ``FW-E-TASK-SIGNAL`` on the component
whose code makes the access, once per signal, naming the task code that
does (a block, or an API implementation and its caller). Task code hands
off through task-sync crossings (``fw_to_sync``/``fw_from_sync``) and API
calls; ``reads``/``writes`` list signals only, not component fields.

The pass needs only the concrete instance tree (:class:`Resolution`), not
domains: it runs on a design with no domain kinds.

Port resolution (protocols.md, "Endpoints and sockets", Resolution): a
port goes out along ``connect``/``connect_up`` to an export, a socket
along ``connect_up`` to its peer; an export or the peer socket goes in
along the ``connect_up`` that provide it, to the innermost one, whose
implementation is its ``imp`` (``[]``: its owner). A call that does not
resolve to a component's ``api_impls`` entry is not followed.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import zuspec.ir.core as ir

from .domains.crossing import DomainDiag
from .domains.resolve import Inst, Resolution, path_names

_SOCK = ("socket", "target_socket")


class _Endpoints:
    """The design's API endpoints and connections, by absolute path."""

    def __init__(self, res: Resolution):
        self.ep: Dict[str, Tuple[Inst, ir.ApiEndpoint]] = {}
        self.up: Dict[str, str] = {}        # port/socket/export -> what it binds to
        self.peer: Dict[str, str] = {}      # socket <-> peer socket (connect)
        self.inner: Dict[str, str] = {}     # export/socket -> the one providing it
        for i in res.insts:
            for e in getattr(i.t, "api_endpoints", None) or []:
                self.ep[f"{i.path}.{e.name}"] = (i, e)
        for i in res.insts:
            for c in getattr(i.t, "api_connections", None) or []:
                a = ".".join((i.path,) + path_names(c.src))
                b = ".".join((i.path,) + path_names(c.dst))
                ka = self.kind(a)
                if ka in _SOCK and c.kind == "connect":
                    self.peer[a], self.peer[b] = b, a
                elif ka == "port" or c.kind == "connect_up" and ka in _SOCK:
                    self.up[a] = b
                if c.kind == "connect_up" and ka != "port":
                    self.inner[b] = a

    def kind(self, p: str) -> Optional[str]:
        e = self.ep.get(p)
        return e[1].kind if e is not None else None

    def resolve(self, p: str) -> Optional[Inst]:
        """The component instance that implements calls through endpoint
        ``p`` (an absolute path), or None."""
        n = len(self.ep) + 1
        k = self.kind(p)
        if k in _SOCK:
            while p not in self.peer and p in self.up and n:
                p, n = self.up[p], n - 1
            if p not in self.peer:
                return None
            p = self.peer[p]
        else:
            while self.kind(p) == "port" and p in self.up and n:
                p, n = self.up[p], n - 1
            if self.kind(p) != "export":
                return None
        while p in self.inner and n:
            p, n = self.inner[p], n - 1
        i, e = self.ep[p]
        for name in path_names(e.imp):
            i = i.children.get(name)
            if i is None:
                return None
        return i


class _Found:
    """FW-E-TASK-SIGNAL per (instance, signal): who touches it, and how."""

    def __init__(self):
        self.order: List[Tuple[str, Tuple[str, ...]]] = []
        self.by: Dict[Tuple[str, Tuple[str, ...]], List[str]] = {}
        self.how: Dict[Tuple[str, Tuple[str, ...]], set] = {}

    def add(self, i: Inst, who: str, reads, writes) -> None:
        for paths, how in ((reads, "reads"), (writes, "writes")):
            for raw in paths:
                k = (i.path, path_names(raw))
                if k not in self.by:
                    self.order.append(k)
                    self.by[k], self.how[k] = [], set()
                if who not in self.by[k]:
                    self.by[k].append(who)
                self.how[k].add(how)

    def diags(self) -> List[DomainDiag]:
        out = []
        for k in self.order:
            how = " and ".join(h for h in ("reads", "writes") if h in self.how[k])
            out.append(DomainDiag(
                "FW-E-TASK-SIGNAL", k[0],
                f"task code ({', '.join(self.by[k])}) {how} signal '{'.'.join(k[1])}'; "
                f"task code hands off through task-sync crossings "
                f"(fw_to_sync/fw_from_sync) and API calls"))
        return out


def check_task_signal(res: Resolution) -> List[DomainDiag]:
    """``FW-E-TASK-SIGNAL`` over every instance of ``res`` (see the
    module)."""
    eps = _Endpoints(res)
    found = _Found()
    work: List[Tuple[Inst, str, List[ir.PortCall]]] = []
    for i in res.insts:
        for b in getattr(i.t, "proc_blocks", None) or []:
            if b.kind != ir.ProcKind.TASK:
                continue
            found.add(i, b.name + "()", b.reads, b.writes)
            if b.port_calls:
                work.append((i, f"{i.path} {b.name}()", b.port_calls))
    seen = set()
    while work:
        i, caller, calls = work.pop(0)
        for pc in calls:
            p = ".".join((i.path,) + path_names(pc.path))
            impl = eps.resolve(p)
            if impl is None or (impl.path, pc.method) in seen:
                continue
            seen.add((impl.path, pc.method))
            m = next((a for a in getattr(impl.t, "api_impls", None) or []
                      if a.name == pc.method), None)
            if m is None:
                continue
            own = any(b.kind == ir.ProcKind.TASK and b.func == m.name
                      for b in getattr(impl.t, "proc_blocks", None) or [])
            if not own:     # a task with its own block is reported there
                found.add(impl, f"{m.name}(), called from {caller} through "
                          f"{'.'.join(path_names(pc.path))}", m.reads, m.writes)
            if m.port_calls:
                work.append((impl, f"{impl.path} {m.name}()", m.port_calls))
    return found.diags()
