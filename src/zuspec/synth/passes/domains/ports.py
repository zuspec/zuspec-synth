"""The domain ports and nets of each class (fw-hdl-spec
semantics/domains.md, "Emission"; core-domains-plan §3.8, §6.4).

Emission is per class: one module per IR type, whatever its instances
are. So this pass works on the types alone, not an instance tree, and
reads a parameterized IR (template parameters, generate blocks, instance
arrays) as well as a concrete one: a child in any generate arm or
iteration counts, and an association of a child declared in a generate
arm may be in that arm (a ``DomainAssoc`` among its items).

Within a class, every domain reference resolves to a *symbol*:

- ``("decl", name)``: a domain the class creates;
- ``("ext", kind, assoc)``: the class's association ``assoc`` of
  ``kind``, as its parent gives it (``""``: the default). A named
  association the parent does not set falls back to the class's default
  there, at the parent;
- ``("inner", child, ...)``: a domain a child creates and its parent
  reaches through the child's association: never a net of the parent
  (emission refuses it);
- ``None``: nothing (a top's association nobody set).

A class's **uses** are what realizes a symbol in its subtree: its extern
pins (an extern), its drivers, and each child's domain ports and an
extern child's domain pins, resolved through the child's associations.
Each ``ext`` symbol used is a **port** (:class:`DomainPort`): an output
when something in the subtree drives it, else an input; a ``decl`` used is
a local net. An association nothing in the subtree reaches is not a port,
even when it resolves to the same domain as one that is.

An input port's attributes are those its sinks agree on, compared by the
port name the kind gives them; else the kind's ``pin_default``. Its name
is the class's ``DomainPortName``, else ``K::port_name(assoc, attr)``
from the kind's ``port_names``.

:meth:`DomainPorts.wiring` is what ``struct_flatten`` emits for a class:
its ports, its local and inverted nets, the assigns of its drivers, and
the net each child's domain port or pin connects to. Where a sink's
polarity (the kind's ``polarity`` attribute) differs from its net's, it
connects to the net's inverted net, ``<net>_inv``, one per net.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, Iterator, List, Optional, Tuple

import zuspec.ir.core as ir

from .resolve import elem_name

Sym = Optional[tuple]


@dc.dataclass
class DomainPort:
    """A generated domain port of a class."""
    kind: str
    assoc: str
    name: str
    output: bool
    attr: Dict[str, ir.Expr] = dc.field(default_factory=dict)


@dc.dataclass
class Use:
    """Something in a class's subtree that realizes a symbol: a sink (an
    input pin, a child's input port) or a driver (``pin_out``, a child's
    output port, ``drive``)."""
    kind: str
    drive: bool
    attr: Dict[str, ir.Expr]
    child: Optional[str] = None       # the child field, for a child's port or pin
    port: Optional[str] = None        # the child's port or pin name
    signal: Optional[List[str]] = None  # a drive's signal
    ctype: Optional[ir.DataTypeComponent] = None


@dc.dataclass
class Conn:
    """A child's domain port or pin and what it connects to: a net name,
    or None (an output nothing reads)."""
    port: str
    net: Optional[str]
    output: bool


@dc.dataclass
class Wiring:
    """What emission adds to one class's module."""
    ports: List[DomainPort] = dc.field(default_factory=list)
    nets: List[str] = dc.field(default_factory=list)       # local domain nets
    inverted: Dict[str, str] = dc.field(default_factory=dict)   # net -> its inverted net
    drives: List[Tuple[str, List[str]]] = dc.field(default_factory=list)  # (net, signal path)
    # (child field, child type name) -> the child's connections, in pin or
    # port order
    conns: Dict[Tuple[str, str], List[Conn]] = dc.field(default_factory=dict)
    # id of a process block's clock/reset or an ``ExprInReset``'s DomainRef
    # -> (net, active low, async reset)
    procs: Dict[int, Tuple[str, bool, bool]] = dc.field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not (self.ports or self.nets or self.drives or self.conns or self.procs)


class DomainError(Exception):
    """A domain structure emission cannot express."""


def _names(path) -> Tuple[str, ...]:
    return tuple(elem_name(e) for e in path)


def _value(e) -> object:
    return getattr(e, "value", e)


def _in_resets(x) -> Iterator[ir.ExprInReset]:
    """Every ``ExprInReset`` in ``x`` (statements, expressions, lists)."""
    if isinstance(x, ir.ExprInReset):
        yield x
    elif isinstance(x, (list, tuple)):
        for e in x:
            yield from _in_resets(e)
    elif dc.is_dataclass(x) and not isinstance(x, (type, ir.DataType)):
        for f in dc.fields(x):
            v = getattr(x, f.name)
            if isinstance(v, (list, tuple)) or (dc.is_dataclass(v) and not isinstance(v, type)):
                yield from _in_resets(v)


def proc_refs(t) -> Iterator[ir.DomainRef]:
    """The domains ``t``'s process blocks realize: a step block's clock, its
    reset where it has a reset branch or reads ``in_reset``, and the reset
    of every ``in_reset``."""
    for b in getattr(t, "proc_blocks", ()):
        ins = list(_in_resets(b.body)) + list(_in_resets(b.reset_body))
        if b.kind == ir.ProcKind.STEP:
            if b.clock is not None:
                yield b.clock
            if b.reset is not None and (b.reset_body or ins):
                yield b.reset
        for e in ins:
            yield e.reset


class DomainPorts:
    """The per-class domain analysis of ``ctxt.type_m``."""

    def __init__(self, ctxt: ir.Context):
        self.type_m = ctxt.type_m
        self.kinds: Dict[str, ir.DataTypeDomainKind] = {
            k: t for k, t in self.type_m.items() if isinstance(t, ir.DataTypeDomainKind)}
        self._uses: Dict[int, Dict[Sym, List[Use]]] = {}
        self._ports: Dict[int, List[DomainPort]] = {}
        self._busy: set = set()

    # -- the type graph -----------------------------------------------------
    def child_type(self, f: ir.Field) -> Optional[ir.DataTypeComponent]:
        if isinstance(f, ir.FieldInOut) or getattr(f, "role", None) is not None:
            return None
        dt = f.datatype
        if isinstance(dt, ir.DataTypeArray):
            dt = dt.element_type
        if isinstance(dt, ir.DataTypeRef):
            dt = self.type_m.get(dt.ref_name)
        return dt if isinstance(dt, ir.DataTypeComponent) else None

    def children(self, t: ir.DataTypeComponent) \
            -> Iterator[Tuple[ir.Field, ir.DataTypeComponent, list]]:
        """Every child field of ``t``, in its fields and in every generate
        block, with the items of the block that declares it (where the
        associations made of it under a branch on parameters are)."""
        def walk(items):
            for it in items:
                if isinstance(it, ir.Field):
                    ct = self.child_type(it)
                    if ct is not None:
                        yield it, ct, items
                elif isinstance(it, ir.GenerateFor):
                    yield from walk(it.items)
                elif isinstance(it, ir.GenerateIf):
                    yield from walk(it.items)
                    yield from walk(it.orelse)
        yield from walk(t.fields)
        yield from walk(t.generates)

    def _child(self, t, name: str) -> List[Tuple[ir.DataTypeComponent, list]]:
        return [(ct, blk) for f, ct, blk in self.children(t) if f.name == name]

    @staticmethod
    def _set(t, target: Tuple[str, ...], kind: str, assoc: str,
             blk: Optional[list] = None) -> Optional[ir.DomainRef]:
        """The association ``t`` makes of ``target``: in ``blk`` (a generate
        arm that declares the target), else at the top of ``t``."""
        for a in list(x for x in (blk or ()) if isinstance(x, ir.DomainAssoc)) + \
                list(t.domain_assocs):
            if a.kind == kind and a.assoc == assoc and _names(a.target) == target:
                return a.domain
        return None

    # -- static resolution --------------------------------------------------
    def ref(self, t, r: Optional[ir.DomainRef]) -> Sym:
        """What ``r``, written in ``t``, resolves to in ``t``'s terms."""
        if r is None:
            return None
        if r.decl is not None:
            return ("decl", r.decl)
        tgt = _names(r.target)
        if not tgt:
            return self.get(t, r.kind, r.assoc)
        cts = self._child(t, tgt[0])
        if cts:
            out = {self.get_child(t, tgt[0], ct, r.kind, r.assoc, blk) if len(tgt) == 1 else
                   self.lift(t, tgt[0], ct, self.get_iface(ct, tgt[1:], r.kind), blk)
                   for ct, blk in cts}
            if len(out) != 1:
                raise DomainError(f"in '{t.name}': {'.'.join(tgt)} resolves differently in "
                                  f"the generate arms that declare {tgt[0]}")
            return out.pop()
        if "[" in tgt[0] and self._child(t, tgt[0].split("[")[0]):
            raise DomainError(f"in '{t.name}': a domain of one element of instance array "
                              f"{tgt[0].split('[')[0]}")
        return self.get_iface(t, tgt, r.kind)

    def get(self, t, kind: str, assoc: str) -> Sym:
        """``get(this, assoc)`` in ``t``: its own association when ``t`` sets
        it itself, else what its parent gives."""
        key = (id(t), kind, assoc)
        if key in self._busy:
            raise DomainError(f"in '{t.name}': domain {kind} {assoc!r} resolves through itself")
        own = self._set(t, (), kind, assoc)
        if own is not None:
            self._busy.add(key)
            try:
                return self.ref(t, own)
            finally:
                self._busy.discard(key)
        if assoc and self._set(t, (), kind, "") is not None:
            # The named association falls back to an own default, unless a
            # parent sets it: two outcomes a class's module cannot hold.
            raise DomainError(f"in '{t.name}': named association {assoc!r} of {kind} falls "
                              f"back to a default the class sets itself")
        return ("ext", kind, assoc)

    def get_iface(self, t, path: Tuple[str, ...], kind: str) -> Sym:
        for n in range(len(path), 0, -1):
            r = self._set(t, tuple(path[:n]), kind, "")
            if r is not None:
                return self.ref(t, r)
        return self.get(t, kind, "")

    def get_child(self, t, name: str, ct, kind: str, assoc: str,
                  blk: Optional[list] = None) -> Sym:
        """Child ``name``'s association ``assoc`` of ``kind``, in ``t``'s
        terms; ``blk`` is the generate arm that declares the child."""
        r = self._set(t, (name,), kind, assoc, blk)
        if r is not None:
            return self.ref(t, r)
        if self._set(ct, (), kind, assoc) is not None:
            return self.lift(t, name, ct, self.get(ct, kind, assoc), blk)
        if assoc:
            return self.get_child(t, name, ct, kind, "", blk)
        return self.get(t, kind, "")

    def lift(self, t, name: str, ct, s: Sym, blk: Optional[list] = None) -> Sym:
        """Symbol ``s`` of child ``name`` (of type ``ct``) in ``t``'s terms."""
        if s is None:
            return None
        if s[0] == "ext":
            return self.get_child(t, name, ct, s[1], s[2], blk)
        return ("inner", name) + s[1:]

    # -- the domain's own parameters -----------------------------------------
    def parents(self, t) -> List[Tuple[ir.DataTypeComponent, ir.Field, list]]:
        """The classes that instantiate ``t``: (parent, child field, the
        generate arm that declares it)."""
        out = []
        for p in self.type_m.values():
            if isinstance(p, ir.DataTypeComponent) and not isinstance(p, ir.DataTypeExtern):
                for f, ct, blk in self.children(p):
                    if ct is t:
                        out.append((p, f, blk))
        return out

    def domain_style(self, t, s: Sym) -> Optional[object]:
        """The ``style`` parameter of the domain symbol ``s`` of ``t`` resolves
        to (a reset's: ``fw_reset_kind::style_e``), when it is the same in
        every instance of ``t``; else None (unknown, or they differ)."""
        vals = self._styles(t, s, frozenset())
        return vals.pop() if len(vals) == 1 and None not in vals else None

    def _styles(self, t, s: Sym, seen: frozenset) -> set:
        if s is None:
            return {None}
        if s[0] == "decl":
            d = next((d for d in t.domains if d.name == s[1]), None)
            if d is None or "style" not in d.params:
                return {None}
            return {_value(d.params["style"])}
        if s[0] == "inner":
            out = set()
            for ct, _blk in self._child(t, s[1]):
                out |= self._styles(ct, tuple(s[2:]), seen)
            return out or {None}
        key = (id(t), s)
        ps = self.parents(t)
        if key in seen or not ps:
            return {None}                   # a top's association nobody sets
        out = set()
        for p, f, blk in ps:
            out |= self._styles(p, self.get_child(p, f.name, t, s[1], s[2], blk),
                                seen | {key})
        return out

    # -- uses and ports -----------------------------------------------------
    def _physical(self, kind: Optional[str]) -> bool:
        k = self.kinds.get(kind) if kind is not None else None
        return k is not None and k.physical

    def uses(self, t) -> Dict[Sym, List[Use]]:
        """What realizes each symbol of ``t`` in its subtree."""
        if id(t) in self._uses:
            return self._uses[id(t)]
        if ("uses", id(t)) in self._busy:
            raise DomainError(f"type '{t.name}' contains itself")
        self._busy.add(("uses", id(t)))
        out: Dict[Sym, List[Use]] = {}
        try:
            if isinstance(t, ir.DataTypeExtern):
                for p in t.pins:
                    if not self._physical(p.domain_kind):
                        continue
                    s = self.ref(t, p.domain) if p.domain is not None \
                        else self.get(t, p.domain_kind, "")
                    out.setdefault(s, []).append(Use(p.domain_kind, p.output,
                                                     dict(p.domain_attr), port=p.name))
            for d in t.domain_drivers:
                s = self.ref(t, d.domain)
                kind = s[1] if s is not None and s[0] == "ext" else self._decl_kind(t, d.domain)
                if not self._physical(kind):
                    continue
                out.setdefault(s, []).append(Use(kind, True, dict(d.attr),
                                                 signal=list(_names(d.signal))))
            for r in proc_refs(t):
                kind = self._decl_kind(t, r)
                if not self._physical(kind):
                    continue
                out.setdefault(self.ref(t, r), []).append(
                    Use(kind, False, dict(self.kinds[kind].pin_default)))
            for f, ct, blk in self.children(t):
                for s, u in self.child_uses(t, f.name, ct, blk):
                    out.setdefault(s, []).append(u)
        finally:
            self._busy.discard(("uses", id(t)))
        self._uses[id(t)] = out
        return out

    def _decl_kind(self, t, r: Optional[ir.DomainRef]) -> Optional[str]:
        if r is None:
            return None
        if r.decl is not None:
            for d in t.domains:
                if d.name == r.decl:
                    return d.kind
            return None
        return r.kind

    def child_uses(self, t, name: str, ct, blk: Optional[list] = None) -> List[Tuple[Sym, Use]]:
        """Child ``name``'s domain pins (an extern) or ports, each with the
        symbol of ``t`` it connects to."""
        out = []
        if isinstance(ct, ir.DataTypeExtern):
            for p in ct.pins:
                if not self._physical(p.domain_kind):
                    continue
                s = self.ref(ct, p.domain) if p.domain is not None \
                    else self.get(ct, p.domain_kind, "")
                out.append((self.lift(t, name, ct, s, blk),
                            Use(p.domain_kind, p.output, dict(p.domain_attr), child=name,
                                port=p.name, ctype=ct)))
        else:
            for dp in self.ports(ct):
                out.append((self.get_child(t, name, ct, dp.kind, dp.assoc, blk),
                            Use(dp.kind, dp.output, dict(dp.attr), child=name, port=dp.name,
                                ctype=ct)))
        return out

    def ports(self, t) -> List[DomainPort]:
        """The generated domain ports of class ``t`` (none for an extern:
        its pins are its module's)."""
        if id(t) in self._ports:
            return self._ports[id(t)]
        out: List[DomainPort] = []
        if not isinstance(t, ir.DataTypeExtern):
            ext = [s for s in self.uses(t) if s is not None and s[0] == "ext"]
            for s in sorted(ext, key=lambda s: (s[1], s[2])):
                _, kind, assoc = s
                us = self.uses(t)[s]
                drv = [u for u in us if u.drive]
                if drv:
                    attr = drv[0].attr
                else:
                    by_name = {self.kind_port_name(kind, assoc, u.attr): u.attr for u in us}
                    attr = next(iter(by_name.values())) if len(by_name) == 1 \
                        else dict(self.kinds[kind].pin_default)
                out.append(DomainPort(kind, assoc, self.port_name(t, kind, assoc, attr),
                                      bool(drv), attr))
        self._ports[id(t)] = out
        return out

    def kind_port_name(self, kind: str, assoc: str, attr) -> str:
        names = self.kinds[kind].port_names
        k = ir.port_name_key(assoc, attr)
        if k not in names:
            raise KeyError(f"kind {kind} has no port name for {k!r}; the front end lists "
                           f"K::port_name for every association and attribute it saw")
        return names[k]

    def port_name(self, t, kind: str, assoc: str, attr) -> str:
        for pn in t.domain_port_names:
            if pn.kind == kind and pn.assoc == assoc:
                return pn.port
        return self.kind_port_name(kind, assoc, attr)

    def polarity(self, kind: str, attr) -> object:
        k = self.kinds[kind]
        if not k.polarity:
            return None
        v = attr.get(k.polarity, k.pin_default.get(k.polarity))
        return _value(v)

    # -- emission -----------------------------------------------------------
    def wiring(self, t, top: bool = False) -> Wiring:
        """What emission adds to class ``t``'s module. In the ``top``, a
        domain the class creates that nothing in it drives is an input
        port, not an undriven net: the environment drives it."""
        w = Wiring(ports=list(self.ports(t)))
        uses = self.uses(t)
        port_of = {("ext", p.kind, p.assoc): p for p in w.ports}
        net: Dict[Sym, str] = {}
        pol: Dict[Sym, object] = {}
        attr: Dict[Sym, Dict[str, ir.Expr]] = {}
        for s, us in uses.items():
            if s is None or s[0] == "inner":
                continue
            kind = us[0].kind
            drv = [u for u in us if u.drive]
            if s[0] == "ext":
                p = port_of[s]
                net[s] = p.name
                attr[s] = p.attr
            else:
                net[s] = s[1]
                attr[s] = drv[0].attr if drv else self.kinds[kind].pin_default
                if top and not drv and all(u.signal is None for u in us):
                    w.ports.append(DomainPort(kind, s[1], s[1], False, attr[s]))
                else:
                    w.nets.append(s[1])
            pol[s] = self.polarity(kind, attr[s])

        for r in proc_refs(t):
            if not self._physical(self._decl_kind(t, r)):
                continue
            s = self.ref(t, r)
            if s is None or s[0] == "inner":
                what = "nothing" if s is None else f"a domain {s[1]} creates"
                raise DomainError(f"in '{t.name}': a process block's domain resolves to "
                                  f"{what}, which is not a net of {t.name}")
            # fw_reset_kind::style_e: ASYNC=0, SYNC=1, ANY=2. The style is
            # the domain's (its params' ``style``) where every instance of
            # the class agrees, else the net's attributes'.
            st = self.domain_style(t, s)
            if st is None:
                st = _value(attr[s].get("style", 0))
            w.procs[id(r)] = (net[s], bool(pol[s]), st != 1)

        def sink_net(s: Sym, u: Use) -> str:
            if s is None or s[0] == "inner":
                what = "nothing" if s is None else f"a domain {s[1]} creates"
                raise DomainError(f"in '{t.name}': {u.child}.{u.port} ({u.kind}) resolves to "
                                  f"{what}, which is not a net of {t.name}")
            n = net[s]
            p = self.polarity(u.kind, u.attr)
            if p is not None and p != pol[s]:
                return w.inverted.setdefault(n, f"{n}_inv")
            return n

        for s, us in uses.items():
            for u in us:
                if u.signal is not None:
                    if s is None or s[0] == "inner":
                        raise DomainError(f"in '{t.name}': a drive of a domain that is not "
                                          f"a net of {t.name}")
                    w.drives.append((net[s], u.signal))
        for f, ct, blk in self.children(t):
            conns = []
            for s, u in self.child_uses(t, f.name, ct, blk):
                if u.drive:
                    n = net.get(s) if s is not None and s[0] != "inner" else None
                    conns.append(Conn(u.port, n, True))
                else:
                    conns.append(Conn(u.port, sink_net(s, u), False))
            if conns:
                w.conns[(f.name, ct.name)] = conns
        return w
