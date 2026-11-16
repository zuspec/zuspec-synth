"""Realization (fw-hdl-spec semantics/domains.md, "Drivers and
realization" and "Emission"; core-domains-plan §3.6, §3.8, §6.3).

A domain of a physical kind is **realized** when an extern pin is mapped to
it (an input pin is a *sink*, an output pin a driver) or a component drives
it from a signal. That is per instance: a realized domain with no driver
is ``FW-E-DOM-NODRIVER``, on the domain.

The ports each class gets are per class (:mod:`.ports`, the same analysis
emission uses). A generated port name that collides with a port of the
class or another generated port is ``FW-E-DOM-PORTNAME``, on the class's
first instance (least path). The result's ``ports`` is what emission adds
to each class's module.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Tuple

import zuspec.ir.core as ir

from ..struct_flatten import flat_ports
from .crossing import DomainDiag
from .ports import DomainPort, DomainPorts
from .resolve import DomainInst, Inst, Resolution


@dc.dataclass
class _Site:
    """Where a domain is realized: the instance, and how."""
    inst: str
    how: str                          # "sink", "pin_out" or "drive"
    attr: Dict[str, ir.Expr]


@dc.dataclass
class Realization:
    realized: Dict[str, DomainInst] = dc.field(default_factory=dict)
    sites: Dict[str, List[_Site]] = dc.field(default_factory=dict)
    ports: Dict[str, List[DomainPort]] = dc.field(default_factory=dict)
    diags: List[DomainDiag] = dc.field(default_factory=list)

    def drivers(self, d: DomainInst) -> List[_Site]:
        return [s for s in self.sites.get(d.path, []) if s.how != "sink"]


def realize(res: Resolution) -> Realization:
    r = Realization()

    def site(d: Optional[DomainInst], s: _Site):
        if d is None or not res.kinds[d.kind].physical:
            return
        r.realized.setdefault(d.path, d)
        r.sites.setdefault(d.path, []).append(s)

    for i in res.insts:
        if i.is_extern:
            for p in i.t.pins:
                if p.domain_kind is None:
                    continue
                d = res.ref(i, p.domain) if p.domain is not None else res.default(i, p.domain_kind)
                site(d, _Site(i.path, "pin_out" if p.output else "sink", dict(p.domain_attr)))
        for drv in i.t.domain_drivers:
            site(res.ref(i, drv.domain), _Site(i.path, "drive", dict(drv.attr)))

    for path in sorted(r.realized):
        if not r.drivers(r.realized[path]):
            r.diags.append(DomainDiag("FW-E-DOM-NODRIVER", path,
                                      "realized, but nothing drives it"))

    by_type: Dict[str, List[Inst]] = {}
    for i in res.insts:
        if not i.is_extern:
            by_type.setdefault(i.t.name, []).append(i)
    dp = DomainPorts(res.ctxt)
    for tname, insts in by_type.items():
        t = insts[0].t
        ports = dp.ports(t)
        if not ports:
            continue
        r.ports[tname] = ports
        first = min(i.path for i in insts)
        taken = {p.name for p in flat_ports(t, res.type_m)}
        for p in ports:
            if p.name in taken:
                r.diags.append(DomainDiag(
                    "FW-E-DOM-PORTNAME", first,
                    f"the generated {p.kind} port {p.name!r} of association "
                    f"{p.assoc or '(default)'} collides with a port of {tname}"))
            taken.add(p.name)
    return r
