"""The crossing check (fw-hdl-spec semantics/domains.md, "Crossings";
core-domains-plan §6.3).

For every component instance, its connections (``bind_map``) form nets over
the leaf ports of its own interfaces and its children's, and its local
signals; local signals are transparent. On each net, every source endpoint
is paired with every other port endpoint. A pair whose interfaces (a port,
or its outermost bundle) resolve to different domains of a kind is a
crossing; the kind's severity for the two domains' relation selects the
diagnostic, reported once per pair of interfaces and kind, on the lesser
interface path. A waiver made by the connecting component, of that kind and
that pair, silences it; a waiver that matches no crossing is a warning.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Tuple

import zuspec.ir.core as ir

from ..struct_flatten import IN, INOUT, OUT, flat_ports
from .resolve import Inst, Resolution, child_type, path_names

SEVERITY_ID = {"error": "FW-E-DOM-CROSS", "warning": "FW-W-DOM-CROSS", "info": "FW-I-DOM-CROSS"}
SEVERITIES = ("none", "info", "warning", "error")
RELATIONS = ("same", "related", "unrelated")


def severity_option(opt) -> Dict[str, Dict[str, str]]:
    """The crossing-severity option, checked: a map ``{kind: {relation:
    severity}}`` (``{"fw_reset_kind": {"unrelated": "warning"}}``), or its
    text form ``kind.relation=severity``, comma-separated
    (``fw_reset_kind.unrelated=warning``). Raises ``ValueError``."""
    if not opt:
        return {}
    if isinstance(opt, str):
        m: Dict[str, Dict[str, str]] = {}
        for item in filter(None, (x.strip() for x in opt.split(","))):
            key, eq, sev = item.partition("=")
            kind, dot, rel = key.strip().rpartition(".")
            if not eq or not dot or not kind:
                raise ValueError(f"domain severity '{item}': expected kind.relation=severity")
            m.setdefault(kind, {})[rel] = sev.strip()
        opt = m
    out: Dict[str, Dict[str, str]] = {}
    for kind, rels in opt.items():
        if not isinstance(rels, dict):
            raise ValueError(f"domain severity of {kind}: expected a map of relation to severity")
        for rel, sev in rels.items():
            if rel not in RELATIONS:
                raise ValueError(f"domain severity {kind}.{rel}: the relation is one of "
                                 + ", ".join(RELATIONS))
            if sev not in SEVERITIES:
                raise ValueError(f"domain severity {kind}.{rel}={sev}: the severity is one of "
                                 + ", ".join(SEVERITIES))
            out.setdefault(kind, {})[rel] = sev
    return out


@dc.dataclass
class DomainDiag:
    """A diagnostic of a domain pass, on the object at ``path``."""
    id: str
    path: str
    msg: str
    severity: str = "error"           # "error", "warning" or "info"


@dc.dataclass
class _End:
    owner: Inst                       # the instance whose port it is (the scope, for own)
    port: Tuple[str, ...]             # the port's path in its owner
    own: bool
    dir: Optional[str]                # IN / OUT / INOUT from the owner; None: a local signal

    @property
    def is_source(self) -> bool:
        return self.dir == (IN if self.own else OUT)

    @property
    def iface(self) -> str:
        return f"{self.owner.path}.{self.port[0]}"


def _ends(res: Resolution, s: Inst) -> Dict[Tuple[str, ...], _End]:
    """The endpoints of scope ``s``, by path from ``s``."""
    ends: Dict[Tuple[str, ...], _End] = {}
    for p in flat_ports(s.t, res.type_m):
        ends[tuple(p.path)] = _End(s, tuple(p.path), True, p.dir)
    for f in s.t.fields:
        if isinstance(f, ir.FieldInOut) or getattr(f, "role", None) is not None \
                or child_type(f, res.type_m) is not None \
                or isinstance(f.datatype, ir.DataTypeDomain):
            continue
        ends[(f.name,)] = _End(s, (f.name,), True, None)
    for name, ch in s.children.items():
        for p in flat_ports(ch.t, res.type_m):
            ends[(name,) + tuple(p.path)] = _End(ch, tuple(p.path), False, p.dir)
    return ends


def _leaves(ends, path: Tuple[str, ...]) -> Dict[Tuple[str, ...], Tuple[str, ...]]:
    if path in ends:
        return {(): path}
    n = len(path)
    return {k[n:]: k for k in ends if k[:n] == path}


def nets(res: Resolution, s: Inst) -> List[List[_End]]:
    """The nets of scope ``s``: its connected endpoints, grouped. Ties and
    endpoints connected to nothing are left out."""
    ends = _ends(res, s)
    par: Dict[tuple, tuple] = {}

    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for b in s.t.bind_map:
        if not (isinstance(b.lhs, ir.ExprHierarchical) and isinstance(b.rhs, ir.ExprHierarchical)):
            continue
        lv = _leaves(ends, path_names(b.lhs.elements))
        rv = _leaves(ends, path_names(b.rhs.elements))
        for rel in lv:
            if rel in rv:
                ra, rb = find(lv[rel]), find(rv[rel])
                if ra != rb:
                    par[rb] = ra
    groups: Dict[tuple, List[_End]] = {}
    for k in sorted(par):
        groups.setdefault(find(k), []).append(ends[k])
    return list(groups.values())


def _severity(kind: ir.DataTypeDomainKind, rel: str,
              option: Optional[Dict[str, Dict[str, str]]]) -> str:
    if option and rel in option.get(kind.name, {}):
        return option[kind.name][rel]
    s = kind.severities.get(rel)
    return s.name.lower() if s is not None else "none"


def check_crossings(res: Resolution,
                    severity: Optional[Dict[str, Dict[str, str]]] = None) -> List[DomainDiag]:
    """The crossing diagnostics of the design, and those of waivers that
    match no crossing. ``severity`` overrides a kind's severities
    (``{"fw_reset_kind": {"unrelated": "warning"}}``; ``"none"`` silences)."""
    out: List[DomainDiag] = []
    crossed: set = set()
    matched: set = set()
    waivers: List[Tuple[Inst, int, ir.DomainWaiver, str, str]] = []
    for s in res.insts:
        for n, w in enumerate(s.t.domain_waivers):
            a = ".".join((s.path,) + path_names(w.a))
            b = ".".join((s.path,) + path_names(w.b))
            waivers.append((s, n, w, a, b))
    for s in res.insts:
        if s.is_extern:
            continue
        mine = [x for x in waivers if x[0] is s]
        for net in nets(res, s):
            ports = [e for e in net if e.dir is not None]
            for e1 in (e for e in ports if e.is_source):
                for e2 in ports:
                    ia, ib = e1.iface, e2.iface
                    if ia == ib:
                        continue
                    for kn in sorted(res.kinds):
                        da = res.get_iface(e1.owner, e1.port, kn)
                        db = res.get_iface(e2.owner, e2.port, kn)
                        lo, hi = min(ia, ib), max(ia, ib)
                        pk = (kn, lo, hi)
                        if da is None or db is None or da is db or pk in crossed:
                            continue
                        rel = res.relate(da, db)
                        sev = _severity(res.kinds[kn], rel.name.lower(), severity)
                        if sev == "none":
                            continue
                        crossed.add(pk)
                        hit = [x for x in mine if x[2].kind == kn and {x[3], x[4]} == {lo, hi}]
                        for x in hit:
                            matched.add((x[0].path, x[1]))
                        if hit:
                            continue
                        out.append(DomainDiag(SEVERITY_ID[sev], lo,
                                              f"{kn} crossing from {da.path} to {db.path} "
                                              f"({hi})", sev))
    for s, n, w, a, _b in waivers:
        if (s.path, n) not in matched:
            out.append(DomainDiag("FW-W-DOM-WAIVE", a, "the waiver matches no crossing",
                                  "warning"))
    return out
