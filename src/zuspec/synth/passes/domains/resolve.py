"""Resolution of domains over an instance tree (fw-hdl-spec
semantics/domains.md, "Association and lookup"; core-domains-plan §6.3).

:class:`Resolution` walks a concrete structural IR (one type per
specialization, as a front end writes it without parameterization) from its
top type, and answers, per instance:

- the domain objects each instance creates (:class:`DomainInst`);
- what a component's default and named associations resolve to, and an
  interface's;
- what a ``DomainRef`` written in a component resolves to at an instance.

It is the ``DomainGraph`` of the relation (:func:`relate`): a domain's
sources are its declaration's ``sources``, resolved where it was declared.

A parameterized type (template parameters, generate blocks) is refused:
resolving it per instance needs its parameters evaluated, which the
emission step (D6) adds.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, Hashable, Iterator, List, Optional, Sequence, Tuple

import zuspec.ir.core as ir
from zuspec.ir.core.domain import DomainRel

from .relation import relate as _relate


@dc.dataclass(eq=False)
class DomainInst:
    """A domain object of one instance: ``path`` is its full path
    (``top.clk``)."""
    path: str
    kind: str
    decl: ir.DomainDecl
    inst: "Inst"


@dc.dataclass(eq=False)
class Inst:
    """A component instance."""
    path: str
    name: str
    t: ir.DataTypeComponent
    parent: Optional["Inst"] = None
    children: Dict[str, "Inst"] = dc.field(default_factory=dict)
    doms: Dict[str, DomainInst] = dc.field(default_factory=dict)
    # (kind, name) -> (the instance the DomainRef is written in, the ref)
    assoc: Dict[Tuple[str, str], Tuple["Inst", ir.DomainRef]] = dc.field(default_factory=dict)
    # (interface path, kind) -> the ref, written in this instance
    iface_assoc: Dict[Tuple[Tuple[str, ...], str], ir.DomainRef] = \
        dc.field(default_factory=dict)

    @property
    def is_extern(self) -> bool:
        return isinstance(self.t, ir.DataTypeExtern)

    def within(self, path: str) -> bool:
        """True when ``path`` is this instance or below it."""
        return path == self.path or path.startswith(self.path + ".")


def elem_name(e) -> str:
    """A path element as a name: ``"ch"``, or ``"ch[2]"`` for an element
    with a constant subscript."""
    if isinstance(e, str):
        return e
    if isinstance(e, ir.ExprHierarchicalElem):
        if e.subscript is None:
            return e.name
        if isinstance(e.subscript, ir.ExprConstant):
            return f"{e.name}[{e.subscript.value}]"
    raise NotImplementedError(f"a domain path element that is not constant: {e!r}")


def path_names(p: Sequence) -> Tuple[str, ...]:
    return tuple(elem_name(e) for e in p)


def child_type(f: ir.Field, type_m) -> Optional[ir.DataTypeComponent]:
    """The component type of a child field, or None."""
    if isinstance(f, ir.FieldInOut) or getattr(f, "role", None) is not None:
        return None
    dt = f.datatype
    if isinstance(dt, ir.DataTypeRef):
        dt = type_m.get(dt.ref_name)
    return dt if isinstance(dt, ir.DataTypeComponent) else None


class Resolution:
    """The domains of a concrete instance tree. ``top`` is the top type's
    name in ``ctxt.type_m``; ``top_name`` is the top instance's name."""

    def __init__(self, ctxt: ir.Context, top: str, top_name: str = "top"):
        self.ctxt = ctxt
        self.type_m = ctxt.type_m
        self.kinds: Dict[str, ir.DataTypeDomainKind] = {
            k: t for k, t in self.type_m.items() if isinstance(t, ir.DataTypeDomainKind)}
        self.insts: List[Inst] = []
        self.by_path: Dict[str, Inst] = {}
        self.top = self._build(top_name, top_name, self.type_m[top], None)
        self._memo: Dict[tuple, Optional[DomainInst]] = {}
        self._busy: set = set()

    # -- the tree -----------------------------------------------------------
    def _build(self, path: str, name: str, t, parent: Optional[Inst]) -> Inst:
        if t.template_params or t.generates:
            raise NotImplementedError(
                f"domain resolution of {path}: type {t.name} is parameterized; "
                f"resolve over a concrete IR (one type per specialization)")
        i = Inst(path, name, t, parent)
        self.insts.append(i)
        self.by_path[path] = i
        for d in t.domains:
            i.doms[d.name] = DomainInst(f"{path}.{d.name}", d.kind, d, i)
        for f in t.fields:
            ct = child_type(f, self.type_m)
            if ct is not None:
                i.children[f.name] = self._build(f"{path}.{f.name}", f.name, ct, i)
        for a in t.domain_assocs:
            tgt = path_names(a.target)
            if not tgt:
                i.assoc[(a.kind, a.assoc)] = (i, a.domain)
            elif len(tgt) == 1 and tgt[0] in i.children:
                i.children[tgt[0]].assoc[(a.kind, a.assoc)] = (i, a.domain)
            else:
                i.iface_assoc[(tgt, a.kind)] = a.domain
        return i

    def subtree(self, i: Inst) -> Iterator[Inst]:
        yield i
        for c in i.children.values():
            yield from self.subtree(c)

    # -- lookup -------------------------------------------------------------
    def default(self, i: Optional[Inst], kind: str) -> Optional[DomainInst]:
        """A component's default of ``kind``: its own, else its parent's."""
        while i is not None:
            a = i.assoc.get((kind, ""))
            if a is not None:
                return self.ref(a[0], a[1])
            i = i.parent
        return None

    def get(self, i: Inst, kind: str, name: str = "") -> Optional[DomainInst]:
        """``get(comp, name)``: a named association, else the default."""
        if name and (kind, name) in i.assoc:
            s, r = i.assoc[(kind, name)]
            return self.ref(s, r)
        return self.default(i, kind)

    def get_iface(self, i: Inst, path: Sequence[str], kind: str) -> Optional[DomainInst]:
        """``get(intf)``, for the interface at ``path`` in ``i``: its own
        association, else an enclosing bundle's, else ``i``'s default."""
        p = tuple(path)
        for n in range(len(p), 0, -1):
            r = i.iface_assoc.get((p[:n], kind))
            if r is not None:
                return self.ref(i, r)
        return self.default(i, kind)

    def ref(self, i: Inst, r: Optional[ir.DomainRef]) -> Optional[DomainInst]:
        """What ``r``, written in ``i``'s type, resolves to at ``i``."""
        if r is None:
            return None
        if r.decl is not None:
            return i.doms.get(r.decl)
        key = (i.path, r.kind, r.assoc, path_names(r.target))
        if key in self._memo:
            return self._memo[key]
        if key in self._busy:
            raise ValueError(f"at {i.path}: domain {r.kind} {r.assoc!r} of "
                             f"{'.'.join(key[3]) or 'this'} resolves through itself")
        self._busy.add(key)
        try:
            tgt = key[3]
            if not tgt:
                d = self.get(i, r.kind, r.assoc)
            elif tgt[0] in i.children:
                ch = i.children[tgt[0]]
                d = self.get(ch, r.kind, r.assoc) if len(tgt) == 1 \
                    else self.get_iface(ch, tgt[1:], r.kind)
            else:
                d = self.get_iface(i, tgt, r.kind)
        finally:
            self._busy.discard(key)
        self._memo[key] = d
        return d

    # -- DomainGraph --------------------------------------------------------
    def sources(self, d: DomainInst) -> List[DomainInst]:
        out = [self.ref(d.inst, s) for s in d.decl.sources]
        return [s for s in out if s is not None]

    @staticmethod
    def key(d: DomainInst) -> Hashable:
        return d.path

    def relate(self, a: DomainInst, b: DomainInst) -> DomainRel:
        return _relate(self, a, b)
