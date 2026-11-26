# Copyright 2019-2026 Matthew Ballance and contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural flattening (Z3): structural component IR to the flat form.

The *structural* form (what a front end such as zuspec-fe-sv builds) has
ports (``FieldInOut``), local signals (``Field``), bundles in a role
(``Field`` with ``role``, its datatype a ``DataTypeRef`` to a
``DataTypeBundle``), children (``Field`` whose datatype refers to a
``DataTypeComponent`` or ``DataTypeExtern``) and connections (``Bind`` in
``bind_map``, each side an ``ExprHierarchical`` path of field names; a tie
is a ``Bind`` to an ``ExprConstant``).

:func:`flatten_structure` rewrites, in place, every structural
``DataTypeComponent`` that is not a ``DataTypeExtern`` to the *flat* form:

- ports: ``FieldInOut`` only. A bundle becomes one port per member, named by
  joining the path with ``_`` (``out_valid``, ``axi_aw_addr``); an element
  name ``u[0]`` becomes ``u_0``. Direction is the member's declared
  (initiator) direction, flipped once per ``MIRROR`` on the path; every
  member below a ``MONITOR`` is an input; ``inout`` stays ``inout``;
- nets: plain ``Field``\\ s, the local signals and one per net of connected
  endpoints that is not already a port or a local signal;
- children: ``module_instances``;
- port-to-port and constant drives of ports and signals: ``net_assigns``;
- ``bind_map`` is empty.

Net naming. Connected endpoints form one net (union-find). A net that holds
one of the scope's own ports is named after it: the own input if there is
one, else the first own port in port order; any other own port on the net
is driven by a ``NetAssign`` from the net's source. A net with no own port
but a local signal is the local signal. Otherwise it is named after its
source, a child output, flattened with the child's prefix
(``u_0_out_valid``). A net that only carries a tie to child inputs needs no
net: each instance pin gets the constant. Instance names are the child
field names flattened the same way (``u_0``).

Outputs nothing reads. A child output on no net, and an extern pin mapped
``open`` whose ``ExternPin.datatype`` is known, is connected to a net of
its own named ``<pin's flat name>_unused`` (``x_m_axis_tlast_unused``), so
every pin of every instance is connected and the intent is in the name
(lint tools treat ``*unused*`` nets as unread on purpose). Only an open
extern pin of unknown type is left empty (``PortConnection.signal`` None).

Port and net types are ``DataTypeInt``\\ s, type parameters, or
``DataTypeRef``\\ s to packed structs and enums in ``type_m`` (value types,
:func:`is_value_type`), kept as they are.

Front-end checks (one driver per net, equivalent types, no open inputs) are
assumed done; this pass only asserts the net shape it relies on.

Parameterized structure (Z5, core-layer1.md §6.6). A component may have
``template_params``; a port or member typed ``DataTypeRef(T)`` names one.
A child or bundle field's ``inst_params`` give the values of its type's
template parameters in the enclosing component's terms: they are
substituted into the child's port types, become the ``#(...)`` of a
generated child's instance, and are substituted into an extern's
``extern_params`` (``$bits(T)`` folds to a constant once ``T`` is one).
The flat form keeps the component's ``template_params``.

A component with an *instance array* (a child field whose datatype is a
``DataTypeArray`` of a component, ``index_var`` naming the element index
in its ``inst_params``), with ``generates`` (connections in
``GenerateFor``/``GenerateIf`` blocks) or with a connection whose path has
a non-constant subscript is flattened differently, because its nets
cannot be merged statically: every child pin gets a net of its own (an
array net, ``u_in_data[n]``, for an instance array), and every connection
becomes an ``assign`` from its source to its sink, in the same generate
blocks. An instance array becomes a ``GenerateFor`` labelled with the
field's name around one ``ModuleInstance`` of that name. Each connection
must have a source on one side (an own input, a child output) and a sink
on the other; a child output nothing reads gets an ``_unused`` net.

Domains (fw-hdl core-domains-plan §3.8, §6.4). When ``type_m`` holds
domain kinds, each class's domain wiring comes from
:class:`~zuspec.synth.passes.domains.ports.DomainPorts`, computed on the
structural form before any rewrite, and is added to its module:

- its generated domain ports, 1 bit, before its other ports; one that
  collides with another port is ``FW-E-DOM-PORTNAME``;
- a net per domain the class creates and realizes, named after it, and an
  inverted net (``<net>_inv``, ``assign rst_inv = ~rst``) per net that
  feeds a sink of the other polarity;
- ``assign <domain net> = <signal>`` per driver (``drive``); a child
  output read only by a driver gets a net named after it;
- each child's domain ports, and an extern child's domain pins, connected
  to the net they resolve to; an output domain port nothing reads gets an
  ``_unused`` net;
- in the parameterized form, a domain port or net that only children in
  some arms of a generate if read also drives a ``<name>_unused`` net, so
  it is read on purpose at values that take the other arm.

A class that only drives or passes domains (no child, no connection) is
rewritten too.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Callable, Dict, List, Optional, Tuple

import zuspec.ir.core as ir

from .synth_pass import SynthPass

__all__ = [
    "StructFlattenError",
    "StructFlattenPass",
    "flatten_structure",
    "flat_name",
    "flat_ports",
    "is_structural",
]

Path = Tuple[str, ...]

IN, OUT, INOUT = "in", "out", "inout"


class StructFlattenError(Exception):
    """An error found while flattening; ``code`` is its diagnostic code
    (``FW-E-NAME-FLAT``)."""

    def __init__(self, code: str, msg: str):
        super().__init__(f"{code}: {msg}")
        self.code = code


def _default_module_name(name: str) -> str:
    # The generated module's name is be-sv's: one rule for both sides.
    from zuspec.be.sv.structural import sv_module_name
    return sv_module_name(name)


def flat_name(path: Path) -> str:
    """``("u[0]", "out", "valid")`` -> ``u_0_out_valid``."""
    parts = []
    for p in path:
        parts.append(p.replace("][", "_").replace("[", "_").replace("]", ""))
    return "_".join(parts)


@dc.dataclass
class _Port:
    path: Path        # field names from the component down
    name: str         # flattened name
    dir: str          # IN / OUT / INOUT, effective, from the component's side
    dtype: ir.DataType


# ------------------------------------------------------------ substitution

def subst_type(dt, env: Optional[Dict[str, object]], type_m=None):
    """``dt`` with template parameters replaced by their values in ``env``
    (``{name: DataType | Expr}``). ``type_m`` resolves the widths of named
    types (``bits(T)`` with ``T`` a packed struct)."""
    if not env or dt is None:
        return dt
    if isinstance(dt, ir.DataTypeRef):
        v = env.get(dt.ref_name)
        return v if isinstance(v, ir.DataType) else dt
    if isinstance(dt, ir.DataTypeArray):
        return ir.DataTypeArray(element_type=subst_type(dt.element_type, env, type_m),
                                size=dt.size, size_expr=subst_expr(dt.size_expr, env, type_m))
    if isinstance(dt, ir.DataTypeInt) and dt.width_expr is not None:
        return ir.DataTypeInt(bits=dt.bits, signed=dt.signed, four_state=dt.four_state,
                              width_expr=subst_expr(dt.width_expr, env, type_m))
    return dt


def type_width(dt, type_m=None) -> Optional[int]:
    """The width in bits of a concrete integral type: a ``DataTypeInt``, or
    a ``DataTypeRef`` to a packed struct or an enum in ``type_m``; None if
    it is not known (a type parameter, a width over parameters)."""
    if isinstance(dt, ir.DataTypeRef):
        dt = (type_m or {}).get(dt.ref_name)
    if isinstance(dt, ir.DataTypeInt):
        return abs(dt.bits) if dt.width_expr is None else None
    if isinstance(dt, ir.DataTypeEnum):
        if dt.base_type is not None:
            return type_width(dt.base_type, type_m)
        return dt.width or max(1, (len(dt.items) - 1).bit_length())
    if is_value_type(dt):
        ws = [type_width(f.datatype, type_m) for f in dt.fields]
        return None if any(w is None for w in ws) else sum(ws)
    return None


def is_value_type(dt, type_m=None) -> bool:
    """A packed struct or an enum (or a ``DataTypeRef`` to one in
    ``type_m``): a type a port or net may have, not a component or
    bundle."""
    if isinstance(dt, ir.DataTypeRef) and type_m is not None:
        dt = type_m.get(dt.ref_name)
    if isinstance(dt, ir.DataTypeEnum):
        return True
    return isinstance(dt, ir.DataTypeStruct) and not isinstance(
        dt, (ir.DataTypeClass, ir.DataTypeBundle)) and dt.packed


def subst_expr(e, env: Optional[Dict[str, object]], type_m=None):
    """``e`` with template parameters (``ExprRefParam``) replaced by their
    values in ``env``; ``bits(T)`` of a concrete type folds to a constant
    (a named one through ``type_m``)."""
    if not env or e is None:
        return e
    if isinstance(e, ir.ExprRefParam):
        v = env.get(e.name)
        if v is None:
            return e
        if isinstance(v, ir.DataTypeRef):
            return ir.ExprRefParam(name=v.ref_name)
        if isinstance(v, ir.DataType):
            raise TypeError(f"type parameter '{e.name}' used as a value")
        return v
    if isinstance(e, ir.ExprCall):
        fn = getattr(e.func, "name", None)
        if fn in ("bits", "$bits") and len(e.args) == 1 \
                and isinstance(e.args[0], ir.ExprRefParam):
            v = env.get(e.args[0].name)
            w = type_width(v, type_m) if isinstance(v, ir.DataType) else None
            if w is not None:
                return ir.ExprConstant(value=w)
            if isinstance(v, ir.DataTypeRef):
                return ir.ExprCall(func=e.func, args=[ir.ExprRefParam(name=v.ref_name)])
        return ir.ExprCall(func=e.func, args=[subst_expr(a, env, type_m) for a in e.args])
    if isinstance(e, ir.ExprBin):
        return ir.ExprBin(lhs=subst_expr(e.lhs, env, type_m), op=e.op,
                          rhs=subst_expr(e.rhs, env, type_m))
    if isinstance(e, ir.ExprCompare):
        return ir.ExprCompare(left=subst_expr(e.left, env, type_m), ops=list(e.ops),
                              comparators=[subst_expr(x, env, type_m) for x in e.comparators])
    if isinstance(e, ir.ExprBool):
        return ir.ExprBool(op=e.op, values=[subst_expr(x, env, type_m) for x in e.values])
    if isinstance(e, ir.ExprUnary):
        return ir.ExprUnary(op=e.op, operand=subst_expr(e.operand, env, type_m))
    if isinstance(e, ir.ExprIfExp):
        return ir.ExprIfExp(test=subst_expr(e.test, env, type_m),
                            body=subst_expr(e.body, env, type_m),
                            orelse=subst_expr(e.orelse, env, type_m))
    return e


def _subst_param(v, env, type_m=None):
    return subst_type(v, env, type_m) if isinstance(v, ir.DataType) \
        else subst_expr(v, env, type_m)


def _resolve(dt: ir.DataType, type_m: Dict[str, ir.DataType]) -> ir.DataType:
    if isinstance(dt, ir.DataTypeRef):
        t = type_m.get(dt.ref_name)
        if t is None:
            raise KeyError(f"unknown type '{dt.ref_name}'")
        return t
    return dt


def _is_bundle_field(f: ir.Field) -> bool:
    return getattr(f, "role", None) is not None and not isinstance(f, ir.FieldInOut)


def _child_type(f: ir.Field, type_m):
    """The component type of a child field (an instance array's element
    type), or None for a field that is not a child."""
    if isinstance(f, ir.FieldInOut) or _is_bundle_field(f):
        return None
    dt = f.datatype
    if isinstance(dt, ir.DataTypeArray):
        dt = dt.element_type
    if isinstance(dt, ir.DataTypeRef):
        dt = type_m.get(dt.ref_name)
    return dt if isinstance(dt, ir.DataTypeComponent) else None


def _is_child_field(f: ir.Field, type_m) -> bool:
    return _child_type(f, type_m) is not None


def _is_array_child(f: ir.Field, type_m) -> bool:
    return isinstance(f.datatype, ir.DataTypeArray) and _is_child_field(f, type_m)


def flat_ports(comp: ir.DataTypeStruct, type_m: Dict[str, ir.DataType],
               env: Optional[Dict[str, object]] = None) -> List[_Port]:
    """The flattened ports of a structural component (or extern), in field
    order, with effective directions. ``env`` gives values of the type's
    template parameters (a child's ``inst_params``) to substitute into the
    port types."""
    out: List[_Port] = []

    def walk(fields, prefix: Path, flip: bool, monitor: bool, env, arr):
        for f in fields:
            path = prefix + (f.name,)
            dt = f.datatype
            a = arr
            if isinstance(dt, ir.DataTypeArray) and (isinstance(f, ir.FieldInOut)
                                                     or _is_bundle_field(f)):
                # A port array, or an array of bundles: every member port
                # is an (unpacked) array of the same size.
                if a is not None:
                    raise NotImplementedError(
                        f"port '{flat_name(path)}': an array of arrays of ports")
                a = ir.DataTypeArray(element_type=None, size=dt.size,
                                     size_expr=subst_expr(dt.size_expr, env, type_m))
                dt = dt.element_type
            if isinstance(f, ir.FieldInOut):
                if f.is_inout:
                    d = INOUT
                elif monitor:
                    d = IN
                else:
                    d = OUT if (f.is_out != flip) else IN
                pt = subst_type(dt, env, type_m)
                if a is not None:
                    pt = ir.DataTypeArray(element_type=pt, size=a.size, size_expr=a.size_expr)
                out.append(_Port(path, flat_name(path), d, pt))
            elif _is_bundle_field(f):
                bt = _resolve(dt, type_m)
                if not isinstance(bt, ir.DataTypeBundle):
                    raise TypeError(f"field '{flat_name(path)}' has a role but is not a bundle")
                benv = {k: _subst_param(v, env, type_m) for k, v in f.inst_params.items()} \
                    if f.inst_params else None
                walk(bt.fields, path,
                     flip != (f.role is ir.BundleRole.MIRROR),
                     monitor or f.role is ir.BundleRole.MONITOR, benv, a)

    walk(comp.fields, (), False, False, env, None)
    return out


def is_structural(comp: ir.DataType, type_m: Dict[str, ir.DataType]) -> bool:
    """True for a component this pass rewrites: not an extern, and with a
    bundle, a child or a connection."""
    if not isinstance(comp, ir.DataTypeComponent) or isinstance(comp, ir.DataTypeExtern):
        return False
    return bool(comp.bind_map) or bool(comp.generates) or any(
        _is_bundle_field(f) or _is_child_field(f, type_m) for f in comp.fields)


def _has_behavior(comp: ir.DataTypeComponent) -> bool:
    return bool(comp.sync_processes or comp.comb_processes or comp.wire_processes
                or comp.proc_processes or comp.functions)


class _UF:
    def __init__(self):
        self.p: Dict[Path, Path] = {}

    def add(self, x: Path):
        self.p.setdefault(x, x)

    def find(self, x: Path) -> Path:
        self.add(x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: Path, b: Path):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


@dc.dataclass
class _End:
    """An endpoint in the connecting scope."""
    key: Path
    kind: str                 # "own", "local" or "child"
    dir: Optional[str]        # own/child: the port's direction from its owner
    dtype: ir.DataType
    child: Optional[str] = None
    port: Optional[_Port] = None
    order: int = 0

    @property
    def is_source(self) -> bool:
        if self.kind == "own":
            return self.dir == IN
        if self.kind == "child":
            return self.dir == OUT
        return False


def _path_of(e: ir.Expr) -> Path:
    if isinstance(e, ir.ExprHierarchical):
        parts = []
        for el in e.elements:
            name = el.name
            if el.subscript is not None:
                if not isinstance(el.subscript, ir.ExprConstant):
                    raise NotImplementedError("non-constant subscript in a connection")
                name = f"{name}[{el.subscript.value}]"
            parts.append(name)
        return tuple(parts)
    raise TypeError(f"connection side is not a hierarchical path: {type(e).__name__}")


# ------------------------------------------------------------ domains
# What the domain analysis (.domains.ports, core-domains-plan §6.4) adds to
# a class's module: its domain ports (first), its local and inverted domain
# nets, the assigns of its drivers and inversions, and the connections of
# its children's domain ports and pins.

def _bit() -> ir.DataType:
    return ir.DataTypeInt(bits=1, signed=False)


def _take_domain_ports(comp, w, taken_by, take) -> None:
    if w is None:
        return
    for dp in w.ports:
        what = f"the {dp.kind} port of association {dp.assoc or '(default)'}"
        other = taken_by(dp.name)
        if other is not None:
            raise StructFlattenError(
                "FW-E-DOM-PORTNAME",
                f"in '{comp.name}': {what}, '{dp.name}', collides with '{other}'")
        take(dp.name, what)


def _take_domain_nets(w, take) -> None:
    if w is None:
        return
    for n in w.nets:
        take(n, f"domain {n}")
    for n, inv in w.inverted.items():
        take(inv, f"the inverted net of {n}")


def _domain_assigns(w, signal) -> List[ir.NetAssign]:
    out = [ir.NetAssign(lhs=n, rhs=signal(sig)) for n, sig in w.drives]
    out += [ir.NetAssign(lhs=inv, rhs=ir.ExprUnary(op=ir.UnaryOp.Invert,
                                                   operand=ir.ExprRefLocal(name=n)))
            for n, inv in w.inverted.items()]
    return out


def _domain_conns(w, f: ir.Field, ct, unused) -> Dict[str, ir.PortConnection]:
    """Child ``f``'s domain ports or pins, by name; ``unused(port)`` names
    the net of an output nothing reads."""
    out: Dict[str, ir.PortConnection] = {}
    if w is None:
        return out
    for c in w.conns.get((f.name, ct.name), []):
        sig = c.net
        if sig is None:
            assert c.output, f"domain pin {f.name}.{c.port} connects to nothing"
            sig = unused(c.port)
        out[c.port] = ir.PortConnection(port=c.port, signal=sig)
    return out


def _domain_port_fields(w) -> List[ir.Field]:
    if w is None:
        return []
    return [ir.FieldInOut(name=dp.name, datatype=_bit(), is_out=dp.output) for dp in w.ports]


def _domain_net_fields(w) -> List[ir.Field]:
    if w is None:
        return []
    return [ir.Field(name=n, datatype=_bit()) for n in list(w.nets) + list(w.inverted.values())]


def _flatten_comp(comp: ir.DataTypeComponent, type_m, ports_m: Dict[str, List[_Port]],
                  module_name: Callable[[str], str], w=None) -> None:
    own_ports = ports_m[comp.name]
    tnames = {tp.name for tp in comp.template_params}
    ends: Dict[Path, _End] = {}
    taken: Dict[str, str] = {}   # flat name -> what took it

    def take(name: str, what: str):
        if name in taken:
            raise StructFlattenError(
                "FW-E-NAME-FLAT",
                f"in '{comp.name}': '{what}' and '{taken[name]}' both flatten to '{name}'")
        taken[name] = what

    def add(end: _End):
        end.order = len(ends)
        ends[end.key] = end

    for p in own_ports:
        take(p.name, ".".join(p.path))
        add(_End(p.path, "own", p.dir, p.dtype, port=p))
    _take_domain_ports(comp, w, taken.get, take)

    locals_: List[ir.Field] = []
    children: List[Tuple[ir.Field, ir.DataTypeComponent]] = []
    for f in comp.fields:
        if isinstance(f, ir.FieldInOut) or _is_bundle_field(f):
            continue
        if _is_child_field(f, type_m):
            children.append((f, _resolve(f.datatype, type_m)))
            continue
        if isinstance(f.datatype, ir.DataTypeRef) and f.datatype.ref_name not in tnames \
                and not is_value_type(f.datatype, type_m):
            raise TypeError(f"in '{comp.name}': field '{f.name}' refers to "
                            f"'{f.datatype.ref_name}', not a component or bundle")
        locals_.append(f)
        take(flat_name((f.name,)), f.name)
        add(_End((f.name,), "local", None, f.datatype))

    for f, ct in children:
        take(flat_name((f.name,)), f.name)
        for p in _child_ports(ports_m, ct, f, type_m):
            add(_End((f.name,) + p.path, "child", p.dir, p.dtype, child=f.name, port=p))
    _take_domain_nets(w, take)
    # Child outputs a domain driver reads: a net of their own, not _unused.
    drive_keys = {tuple(sig) for _, sig in w.drives} if w is not None else set()

    def leaves(path: Path) -> Dict[Path, Path]:
        """Endpoints at or below ``path``, by path relative to it."""
        if path in ends:
            return {(): path}
        n = len(path)
        out = {k[n:]: k for k in ends if k[:n] == path}
        if not out:
            raise KeyError(f"in '{comp.name}': no port or signal '{'.'.join(path)}'")
        return out

    uf = _UF()
    ties: Dict[Path, ir.Expr] = {}
    for b in comp.bind_map:
        lhs, rhs = b.lhs, b.rhs
        if not isinstance(lhs, ir.ExprHierarchical):
            lhs, rhs = rhs, lhs
        if not isinstance(rhs, ir.ExprHierarchical):
            lv = leaves(_path_of(lhs))
            assert len(lv) == 1 and () in lv, \
                f"in '{comp.name}': a tie must drive one signal, not a bundle"
            k = lv[()]
            assert k not in ties, f"in '{comp.name}': '{'.'.join(k)}' tied twice"
            ties[k] = rhs
            uf.add(k)
            continue
        lv, rv = leaves(_path_of(lhs)), leaves(_path_of(rhs))
        assert set(lv) == set(rv), \
            f"in '{comp.name}': bundle members differ in {_path_of(lhs)} <-> {_path_of(rhs)}"
        for rel in lv:
            uf.union(lv[rel], rv[rel])

    for k in ends:
        uf.add(k)
    groups: Dict[Path, List[_End]] = {}
    for k, e in ends.items():
        groups.setdefault(uf.find(k), []).append(e)

    net_of: Dict[Path, object] = {}   # endpoint -> net name | Expr (a tie)
    new_nets: List[ir.Field] = []
    assigns: List[ir.NetAssign] = []
    lone_outs: List[_End] = []        # child outputs nothing reads
    for members in sorted(groups.values(), key=lambda m: m[0].order):
        tie = None
        for m in members:
            if m.key in ties:
                assert tie is None, f"in '{comp.name}': a net tied twice"
                tie = ties[m.key]
        sources = [m for m in members if m.is_source]
        assert len(sources) + (tie is not None) <= 1, (
            f"in '{comp.name}': FW-E-NET-MULTI on "
            f"{[('.'.join(m.key)) for m in sources]}")
        own = [m for m in members if m.kind == "own"]
        local = [m for m in members if m.kind == "local"]
        if len(members) == 1 and tie is None:
            m = members[0]
            if m.kind != "child":
                continue
            assert m.dir != IN, \
                f"in '{comp.name}': FW-E-IN-OPEN on '{'.'.join(m.key)}'"
            if m.key not in drive_keys:
                lone_outs.append(m)
                continue
        if own:
            if len(own) > 1 and any(m.dir == INOUT for m in own):
                raise NotImplementedError(
                    f"in '{comp.name}': an inout port connected to another own port")
            ins = [m for m in own if m.dir == IN]
            head = ins[0] if ins else own[0]
            name = head.port.name
            src = tie if tie is not None else name
            if tie is not None and head.dir != IN:
                assigns.append(ir.NetAssign(lhs=name, rhs=tie))
            for m in own:
                if m is not head:
                    assigns.append(ir.NetAssign(lhs=m.port.name, rhs=src))
            for m in local:
                assigns.append(ir.NetAssign(lhs=m.key[0], rhs=src))
        elif local:
            name = local[0].key[0]
            if tie is not None:
                assigns.append(ir.NetAssign(lhs=name, rhs=tie))
            for m in local[1:]:
                assigns.append(ir.NetAssign(lhs=m.key[0], rhs=name))
        elif sources:
            name = flat_name(sources[0].key)
        elif tie is not None:
            # Only child inputs (sinks): the constant goes on each pin.
            for m in members:
                assert m.dir != OUT, f"in '{comp.name}': a tie meets an output"
                net_of[m.key] = tie
            continue
        else:
            assert all(m.dir == INOUT for m in members), (
                f"in '{comp.name}': FW-E-NET-UNDRIVEN on "
                f"{[('.'.join(m.key)) for m in members]}")
            name = flat_name(members[0].key)
        if not own and not local:
            take(name, ".".join(members[0].key))
            src_dt = (sources[0] if sources else members[0]).dtype
            new_nets.append(ir.Field(name=name, datatype=src_dt))
        for m in members:
            net_of[m.key] = name

    def unused_net(path: Path, dtype) -> str:
        name = _unused_name(flat_name(path), taken)
        take(name, ".".join(path))
        new_nets.append(ir.Field(name=name, datatype=dtype))
        return name

    # Named after every other net, so they cannot take another's name.
    for m in lone_outs:
        net_of[m.key] = unused_net(m.key, m.dtype)

    def signal(path) -> object:
        """The flat net of a domain driver's signal."""
        k = tuple(path)
        if k in net_of:
            return net_of[k]
        e = ends.get(k)
        if e is None:
            raise KeyError(f"in '{comp.name}': no port or signal '{'.'.join(k)}' to drive a "
                           "domain from")
        return e.port.name if e.kind == "own" else k[0]

    if w is not None:
        assigns.extend(_domain_assigns(w, signal))

    instances: List[ir.ModuleInstance] = []
    for f, ct in children:
        prefix = (f.name,)
        env = f.inst_params or None
        dconns = _domain_conns(w, f, ct, lambda port, prefix=prefix: unused_net(
            prefix + (port,), _bit()))
        if isinstance(ct, ir.DataTypeExtern):
            mod = ct.extern_name or module_name(ct.name)
            params = {k: _subst_param(v, env, type_m) for k, v in ct.extern_params.items()}
            if ct.pins:
                conns = []
                for pin in ct.pins:
                    if pin.path is not None:
                        k = prefix + tuple(pin.path)
                        # A field pin: the path goes on past a packed-struct
                        # port into its fields (``aw.data.addr``).
                        n = len(k)
                        while n > len(prefix) and k[:n] not in ends:
                            n -= 1
                        if n == len(prefix):
                            raise KeyError(f"extern '{ct.name}' pin '{pin.name}': "
                                           f"no port '{'.'.join(pin.path)}'")
                        sig = net_of.get(k[:n])
                        if n < len(k):
                            if not isinstance(sig, str):
                                raise KeyError(f"extern '{ct.name}' pin '{pin.name}': port "
                                               f"'{'.'.join(k[len(prefix):n])}' has no net")
                            sig = ir.ExprHierarchical(elements=[
                                ir.ExprHierarchicalElem(name=x) for x in (sig,) + k[n:]])
                        conns.append(ir.PortConnection(port=pin.name, signal=sig))
                    elif pin.tie is not None:
                        conns.append(ir.PortConnection(port=pin.name,
                                                       signal=subst_expr(pin.tie, env, type_m)))
                    elif pin.domain_kind is not None:
                        conns.append(dconns.get(pin.name, ir.PortConnection(pin.name, None)))
                    else:
                        assert pin.open, f"extern '{ct.name}' pin '{pin.name}' maps nothing"
                        sig = None
                        if pin.datatype is not None:
                            sig = unused_net(prefix + (pin.name,),
                                             subst_type(pin.datatype, env, type_m))
                        conns.append(ir.PortConnection(port=pin.name, signal=sig))
            else:
                conns = [ir.PortConnection(port=p.name, signal=net_of.get(prefix + p.path))
                         for p in ports_m[ct.name]]
        else:
            mod = module_name(ct.name)
            params = dict(f.inst_params) if ct.template_params else {}
            conns = list(dconns.values()) + [
                ir.PortConnection(port=p.name, signal=net_of.get(prefix + p.path))
                for p in ports_m[ct.name]]
        instances.append(ir.ModuleInstance(module=mod, name=flat_name(prefix),
                                           connections=conns, parameters=params))

    fields: List[ir.Field] = _domain_port_fields(w)
    for p in own_ports:
        is_inout = p.dir == INOUT
        fields.append(ir.FieldInOut(name=p.name, datatype=p.dtype,
                                    is_out=p.dir == OUT, is_inout=is_inout))
    fields.extend(locals_)
    fields.extend(new_nets)
    fields.extend(_domain_net_fields(w))
    _remap_procs(comp, fields, w)
    comp.fields = fields
    comp.bind_map = []
    comp.module_instances = list(comp.module_instances) + instances
    comp.net_assigns = list(comp.net_assigns) + assigns
    comp.flat_structural = True


def _remap_procs(comp: ir.DataTypeComponent, fields: List[ir.Field], w) -> None:
    """Point ``comp``'s process blocks at its flat ``fields``: each
    ``ExprRefField`` index of an old field moves to the flat field of the
    same name, a member path of a bundle field (``in.valid``) becomes its
    flat field (``in_valid``), and the clock/reset nets (with polarity and
    style) come from the class's domain wiring ``w``."""
    if not comp.proc_blocks:
        return
    new_ix = {f.name: i for i, f in enumerate(fields)}

    def path(x) -> Optional[List[str]]:
        if isinstance(x, ir.ExprAttribute):
            p = path(x.value)
            return None if p is None else p + [x.attr]
        if isinstance(x, ir.ExprRefField) and isinstance(x.base, ir.TypeExprRefSelf):
            return [comp.fields[x.index].name]
        return None

    def remap(x):
        """``x`` with its field references remapped (in place where it can)."""
        p = path(x)
        if p is not None:
            name = flat_name(p)
            if name not in new_ix:
                raise StructFlattenError(
                    "FW-E-PROC-FIELD",
                    f"in '{comp.name}': a process block reads '{'.'.join(p)}', "
                    "which has no flat field")
            if isinstance(x, ir.ExprRefField):
                x.index = new_ix[name]
                return x
            return ir.ExprRefField(base=ir.TypeExprRefSelf(), index=new_ix[name])
        if isinstance(x, list):
            x[:] = [remap(e) for e in x]
        elif dc.is_dataclass(x) and not isinstance(x, (type, ir.DataType)):
            for f in dc.fields(x):
                v = getattr(x, f.name)
                if isinstance(v, list) or (dc.is_dataclass(v) and not isinstance(v, type)):
                    setattr(x, f.name, remap(v))
        return x

    from .domains.ports import _in_resets
    procs = w.procs if w is not None else {}
    for b in comp.proc_blocks:
        remap(b.body)
        remap(b.reset_body)
        if b.clock is not None and id(b.clock) in procs:
            b.clock_net = procs[id(b.clock)][0]
        if b.reset is not None and id(b.reset) in procs:
            b.reset_net, b.reset_active_low, b.reset_async = procs[id(b.reset)]
        for e in list(_in_resets(b.body)) + list(_in_resets(b.reset_body)):
            if id(e.reset) in procs:
                e.net, e.active_low = procs[id(e.reset)][:2]


def _unused_name(base: str, taken) -> str:
    """A net name for an output nothing reads: ``<base>_unused`` (``_1``,
    ... if taken). Lint tools treat a net named so as unread on purpose
    (Verilator's default ``--unused-regexp`` is ``*unused*``), so the
    output is connected, not left empty, and nothing is waived."""
    name, n = f"{base}_unused", 0
    while name in taken:
        n += 1
        name = f"{base}_unused_{n}"
    return name


def _child_ports(ports_m, ct, f: ir.Field, type_m=None) -> List[_Port]:
    """A child's ports (from the structural form, before any rewrite), its
    ``inst_params`` substituted into their types."""
    env = f.inst_params or None
    return [_Port(p.path, p.name, p.dir, subst_type(p.dtype, env, type_m))
            for p in ports_m[ct.name]]


def _needs_param_form(comp: ir.DataTypeComponent, type_m) -> bool:
    """An instance array, an array of ports or bundles, generate blocks, or
    a connection with a subscript."""
    if comp.generates or any(_is_array_child(f, type_m) for f in comp.fields):
        return True
    if any(isinstance(f.datatype, ir.DataTypeArray) and
           (isinstance(f, ir.FieldInOut) or _is_bundle_field(f)) for f in comp.fields):
        return True
    for b in comp.bind_map:
        for side in (b.lhs, b.rhs):
            if isinstance(side, ir.ExprHierarchical) and any(
                    el.subscript is not None for el in side.elements):
                return True
    return False


@dc.dataclass
class _Child:
    field: ir.Field
    ctype: ir.DataTypeComponent
    ports: List[_Port]
    array: Optional[ir.DataTypeArray]
    block: int = 0                    # the generate block declaring it (0: the module)

    @property
    def name(self) -> str:
        return self.field.name


def _flatten_param(comp: ir.DataTypeComponent, type_m, ports_m,
                   module_name: Callable[[str], str], w=None) -> None:
    """The flat form of a component with instance arrays, port arrays or
    generate blocks (see the module docstring): a net per child pin, an
    ``assign`` per connection. A child declared in a generate block gets
    its nets and its instance in that block's flat counterpart; a
    connection to it must be made in that block (or one inside it). Arms
    of a generate if exclude each other: a name may be used in each."""
    tnames = {tp.name for tp in comp.template_params}
    own = ports_m[comp.name]
    taken: Dict[str, List[Tuple[str, int]]] = {}
    # Each generate block's arms, from the module down: ((if id, arm), ...).
    arms_of: Dict[int, tuple] = {0: ()}

    def exclusive(b1: int, b2: int) -> bool:
        d = dict(arms_of[b1])
        return any(g in d and d[g] != a for g, a in arms_of[b2])

    def take(name: str, what: str, block: int = 0):
        for other, ob in taken.get(name, []):
            if not exclusive(block, ob):
                raise StructFlattenError(
                    "FW-E-NAME-FLAT",
                    f"in '{comp.name}': '{what}' and '{other}' both flatten to '{name}'")
        taken.setdefault(name, []).append((what, block))

    for p in own:
        take(p.name, ".".join(p.path))
    _take_domain_ports(comp, w, lambda n: taken[n][0][0] if n in taken else None, take)
    locals_: Dict[str, ir.Field] = {}
    children: Dict[str, List[_Child]] = {}
    # Generate blocks (structural, by id) -> the block that holds them (0:
    # the module), for the scope check of connections.
    block_parent: Dict[int, int] = {0: -1}

    def add_child(f: ir.Field, ct, block: int):
        arr = f.datatype if isinstance(f.datatype, ir.DataTypeArray) else None
        take(f.name, f.name, block)
        ch = _Child(f, ct, _child_ports(ports_m, ct, f, type_m), arr, block)
        if arr is not None and any(isinstance(p.dtype, ir.DataTypeArray) for p in ch.ports):
            raise NotImplementedError(f"in '{comp.name}': instance array '{f.name}' of a "
                                      "component with port arrays")
        children.setdefault(f.name, []).append(ch)

    for f in comp.fields:
        if isinstance(f, ir.FieldInOut) or _is_bundle_field(f):
            continue
        ct = _child_type(f, type_m)
        if ct is None:
            if isinstance(f.datatype, ir.DataTypeRef) and f.datatype.ref_name not in tnames \
                    and not is_value_type(f.datatype, type_m):
                raise TypeError(f"in '{comp.name}': field '{f.name}' refers to "
                                f"'{f.datatype.ref_name}', not a component or bundle")
            take(f.name, f.name)
            locals_[f.name] = f
            continue
        add_child(f, ct, 0)

    def scan_children(items, block: int):
        for it in items:
            if isinstance(it, ir.Field):
                ct = _child_type(it, type_m)
                if ct is None:
                    raise NotImplementedError(f"in '{comp.name}': field '{it.name}' in a "
                                              "generate block is not a child")
                add_child(it, ct, block)
            elif isinstance(it, ir.GenerateFor):
                block_parent[id(it.items)] = block
                arms_of[id(it.items)] = arms_of[block]
                scan_children(it.items, id(it.items))
            elif isinstance(it, ir.GenerateIf):
                block_parent[id(it.items)] = block
                block_parent[id(it.orelse)] = block
                arms_of[id(it.items)] = arms_of[block] + ((id(it), 0),)
                arms_of[id(it.orelse)] = arms_of[block] + ((id(it), 1),)
                scan_children(it.items, id(it.items))
                scan_children(it.orelse, id(it.orelse))
    scan_children(comp.generates, 0)
    _take_domain_nets(w, take)

    def net_name(ch: _Child, p: _Port) -> str:
        return flat_name((ch.name,) + p.path)

    def has_pin(ch: _Child, p: _Port) -> bool:
        """False for an extern's port that no pin names (an unused port: the
        module does not have it), which then gets no net."""
        ct = ch.ctype
        if not isinstance(ct, ir.DataTypeExtern) or not ct.pins:
            return True
        return any(pin.path is not None and tuple(pin.path)[:len(p.path)] == p.path
                   for pin in ct.pins)

    def pinless_sink(ep) -> bool:
        return ep[0] == "child" and not has_pin(ep[1], ep[3])

    used: set = set()                 # (id(child), pin path) whose net is read
    scope: List[int] = [0]            # the generate blocks being walked, innermost last

    def in_scope(block: int) -> bool:
        b = scope[-1]
        while b != -1:
            if b == block:
                return True
            b = block_parent.get(b, -1)
        return False

    def endpoints(e) -> Dict[Path, tuple]:
        """Endpoints at or below path ``e``, by path relative to it:
        ``("own", port, index)``, ``("local", name)`` or ``("child", child,
        instance index, port, port index)``."""
        if not isinstance(e, ir.ExprHierarchical):
            raise TypeError(f"in '{comp.name}': a connection side is not a path")
        els = e.elements
        first = els[0]
        rest = tuple(el.name for el in els[1:])
        chs = children.get(first.name)
        if chs is not None:
            vis = [x for x in chs if in_scope(x.block)]
            if len(vis) != 1:
                raise NotImplementedError(f"in '{comp.name}': a connection to '{first.name}' "
                                          "outside the generate block that declares it")
            ch = vis[0]
            if (ch.array is None) != (first.subscript is None):
                raise TypeError(f"in '{comp.name}': '{first.name}' "
                                + ("needs an index" if ch.array else "is not an array"))
            psub = None
            for j, el in enumerate(els[1:]):
                if el.subscript is not None:
                    if j != 0 or ch.array is not None:
                        raise NotImplementedError(f"in '{comp.name}': a subscript below "
                                                  f"child '{first.name}'")
                    psub = el.subscript
            n = len(rest)
            out = {p.path[n:]: ("child", ch, first.subscript, p, psub)
                   for p in ch.ports if p.path[:n] == rest}
            if psub is not None and not all(isinstance(x[3].dtype, ir.DataTypeArray)
                                            for x in out.values()):
                raise TypeError(f"in '{comp.name}': '{first.name}.{rest[0]}' is not an array")
        elif first.name in locals_:
            if first.subscript is not None or rest:
                raise NotImplementedError(f"in '{comp.name}': a select of '{first.name}'")
            out = {(): ("local", first.name)}
        else:
            if any(el.subscript is not None for el in els[1:]):
                raise NotImplementedError(f"in '{comp.name}': a subscript below own "
                                          f"'{first.name}'")
            path = (first.name,) + rest
            n = len(path)
            out = {p.path[n:]: ("own", p, first.subscript) for p in own if p.path[:n] == path}
            if first.subscript is not None and not all(
                    isinstance(x[1].dtype, ir.DataTypeArray) for x in out.values()):
                raise TypeError(f"in '{comp.name}': own '{first.name}' is not an array")
        if not out:
            raise KeyError(f"in '{comp.name}': no port or signal "
                           f"'{'.'.join(el.name for el in els)}'")
        return out

    def elem(name: str, idx):
        if idx is None:
            return name
        return ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=name, subscript=idx)])

    def ref(ep):
        if ep[0] == "own":
            return elem(ep[1].name, ep[2])
        if ep[0] == "local":
            return ep[1]
        _, ch, idx, p, psub = ep
        return elem(net_name(ch, p), idx if idx is not None else psub)

    def role(ep) -> str:
        if ep[0] == "local":
            return "local"
        d = ep[1].dir if ep[0] == "own" else ep[3].dir
        if d == INOUT:
            raise NotImplementedError(f"in '{comp.name}': an inout in parameterized structure")
        if ep[0] == "own":
            return "src" if d == IN else "sink"
        return "src" if d == OUT else "sink"

    def assign(sink, src) -> ir.NetAssign:
        if src[0] == "child":
            used.add((id(src[1]), src[3].path))
        return ir.NetAssign(lhs=ref(sink), rhs=ref(src))

    def pairs(b: ir.Bind):
        """The leaf pairs of a connection: ``(a, c)`` endpoints, or
        ``(sink, None, expr)`` for a tie."""
        lhs, rhs = b.lhs, b.rhs
        if not isinstance(lhs, ir.ExprHierarchical):
            lhs, rhs = rhs, lhs
        if not isinstance(rhs, ir.ExprHierarchical):      # a tie
            lv = endpoints(lhs)
            assert len(lv) == 1 and () in lv, \
                f"in '{comp.name}': a tie must drive one signal, not a bundle"
            return [(lv[()], None, rhs)]
        lv, rv = endpoints(lhs), endpoints(rhs)
        assert set(lv) == set(rv), \
            f"in '{comp.name}': bundle members differ in a connection"
        return [(lv[rel], rv[rel], None) for rel in lv]

    def base(ep):
        """An endpoint without its index: what ``driven`` records."""
        if ep[0] == "child":
            return ("child", id(ep[1]), ep[3].path)
        if ep[0] == "own":
            return ("own", ep[1].name)
        return ep

    # Sinks with a driver (a source or a tie) somewhere, any index: a
    # connection of two sinks (a tap) reads the one that has one.
    driven: set = set()

    def scan(items, block: int):
        scope.append(block)
        try:
            for it in items:
                if isinstance(it, ir.Bind):
                    for a, c, tie in pairs(it):
                        if tie is not None:
                            driven.add(base(a))
                        elif role(a) == "src" and role(c) != "src":
                            driven.add(base(c))
                        elif role(c) == "src" and role(a) != "src":
                            driven.add(base(a))
                elif isinstance(it, ir.GenerateFor):
                    scan(it.items, id(it.items))
                elif isinstance(it, ir.GenerateIf):
                    scan(it.items, id(it.items))
                    scan(it.orelse, id(it.orelse))
        finally:
            scope.pop()
    scan(comp.bind_map, 0)
    scan(comp.generates, 0)

    def bind_items(b: ir.Bind) -> List[ir.NetAssign]:
        out = []
        for a, c, tie in pairs(b):
            # A value for an extern port with no pin goes nowhere.
            if (tie is not None and pinless_sink(a)) or \
                    (tie is None and (pinless_sink(a) and role(a) == "sink"
                                      or pinless_sink(c) and role(c) == "sink")):
                continue
            if tie is not None:
                if role(a) == "src":
                    raise TypeError(f"in '{comp.name}': a tie drives a source")
                out.append(ir.NetAssign(lhs=ref(a), rhs=tie))
                continue
            ra, rc = role(a), role(c)
            if ra == "src" and rc != "src":
                out.append(assign(c, a))
            elif rc == "src" and ra != "src":
                out.append(assign(a, c))
            elif ra == rc == "src":
                raise StructFlattenError("FW-E-NET-MULTI",
                                         f"in '{comp.name}': two sources connected")
            elif base(a) in driven and base(c) not in driven:
                out.append(assign(c, a))
            elif base(c) in driven and base(a) not in driven:
                out.append(assign(a, c))
            elif ra == "local" or rc == "local":
                out.append(assign(a, c))
            else:
                raise NotImplementedError(
                    f"in '{comp.name}': a connection of two sinks where it is not clear "
                    "which one is driven")
        return out

    # The flat items list of each block, by its structural block id.
    flat_of: Dict[int, list] = {}

    def conv(items, block: int) -> list:
        out: list = []
        flat_of[block] = out
        scope.append(block)
        try:
            for it in items:
                if isinstance(it, ir.Bind):
                    out.extend(bind_items(it))
                elif isinstance(it, (ir.Field, ir.DomainAssoc)):
                    continue                      # a child: added below; domains: wiring
                elif isinstance(it, ir.GenerateFor):
                    if it.label:
                        take(it.label, f"generate block {it.label}", block)
                    out.append(ir.GenerateFor(var=it.var, start=it.start, cond=it.cond,
                                              label=it.label,
                                              items=conv(it.items, id(it.items))))
                elif isinstance(it, ir.GenerateIf):
                    if it.label:
                        take(it.label, f"generate block {it.label}", block)
                    out.append(ir.GenerateIf(cond=it.cond, items=conv(it.items, id(it.items)),
                                             orelse=conv(it.orelse, id(it.orelse)),
                                             label=it.label))
                else:
                    raise TypeError(f"in '{comp.name}': {type(it).__name__} in a generate "
                                    "block")
        finally:
            scope.pop()
        return out

    assigns = conv(comp.bind_map, 0)
    gens = conv(comp.generates, 0)

    def signal(path) -> object:
        """A domain driver's signal: an own port, a local signal, or a port
        of a child declared in the module (its net is then read)."""
        if any("[" in n for n in path):
            raise NotImplementedError(f"in '{comp.name}': a domain driven from an element "
                                      f"'{'.'.join(path)}'")
        e = ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=n) for n in path])
        ep = endpoints(e)[()]
        if ep[0] == "child":
            if ep[1].array is not None or ep[3].dir == IN:
                raise NotImplementedError(f"in '{comp.name}': a domain driven from "
                                          f"'{'.'.join(path)}'")
            used.add((id(ep[1]), ep[3].path))
        return ref(ep)

    if w is not None:
        assigns.extend(_domain_assigns(w, signal))

    # Nets: one per child input pin, and per output pin something reads;
    # declared where the child is.
    nets: Dict[int, List[ir.Field]] = {}
    has_net: set = set()
    all_children = [ch for chs in children.values() for ch in chs]
    for ch in all_children:
        for p in ch.ports:
            if (p.dir == IN and has_pin(ch, p)) or (id(ch), p.path) in used:
                n = net_name(ch, p)
                take(n, f"{ch.name}.{'.'.join(p.path)}", ch.block)
                dt = p.dtype
                if ch.array is not None:
                    dt = ir.DataTypeArray(element_type=dt, size=ch.array.size,
                                          size_expr=ch.array.size_expr)
                nets.setdefault(ch.block, []).append(ir.Field(name=n, datatype=dt))
                has_net.add((id(ch), p.path))

    def unused_net(ch: _Child, path: Path, dtype) -> str:
        """A net, where ``ch`` is declared, for an output of ``ch`` nothing
        reads (an array net for an instance array)."""
        n = _unused_name(flat_name((ch.name,) + path), taken)
        take(n, f"{ch.name}.{'.'.join(path)}", ch.block)
        if ch.array is not None:
            dtype = ir.DataTypeArray(element_type=dtype, size=ch.array.size,
                                     size_expr=ch.array.size_expr)
        nets.setdefault(ch.block, []).append(ir.Field(name=n, datatype=dtype))
        return n

    # Named after every other net, so they cannot take another's name.
    unused: Dict[tuple, str] = {}
    for ch in all_children:
        for p in ch.ports:
            if p.dir != IN and (id(ch), p.path) not in has_net and has_pin(ch, p):
                unused[(id(ch), p.path)] = unused_net(ch, p.path, p.dtype)

    instances: Dict[int, list] = {}
    dreads: Dict[str, set] = {}       # domain net -> the blocks whose instances read it
    for ch in all_children:
        ct, f = ch.ctype, ch.field
        env = f.inst_params or None
        idx = None
        if ch.array is not None:
            idx = ir.ExprRefLocal(name=f.index_var or "i")

        def sig(path, ch=ch, idx=idx):
            p = next(x for x in ch.ports if x.path == tuple(path))
            if (id(ch), p.path) in unused:
                return elem(unused[(id(ch), p.path)], idx)
            if (id(ch), p.path) not in has_net:
                return None
            return ref(("child", ch, idx, p, None))

        def dunused(port, ch=ch, idx=idx):
            if ch.array is not None:
                raise NotImplementedError(f"in '{comp.name}': instance array '{ch.name}' "
                                          f"drives a domain ({port})")
            return unused_net(ch, (port,), _bit())
        dconns = _domain_conns(w, f, ct, dunused)
        for pc in dconns.values():
            if isinstance(pc.signal, str):
                dreads.setdefault(pc.signal, set()).add(ch.block)
        if ch.array is not None and any(
                c.output for c in (w.conns.get((f.name, ct.name), []) if w else [])):
            raise NotImplementedError(f"in '{comp.name}': instance array '{ch.name}' drives "
                                      "a domain")
        if isinstance(ct, ir.DataTypeExtern):
            mod = ct.extern_name or module_name(ct.name)
            params = {k: _subst_param(v, env, type_m) for k, v in ct.extern_params.items()}
            if ct.pins:
                conns = []
                for pin in ct.pins:
                    if pin.path is not None:
                        conns.append(ir.PortConnection(port=pin.name, signal=sig(pin.path)))
                    elif pin.tie is not None:
                        conns.append(ir.PortConnection(port=pin.name,
                                                       signal=subst_expr(pin.tie, env, type_m)))
                    elif pin.domain_kind is not None:
                        conns.append(dconns.get(pin.name, ir.PortConnection(pin.name, None)))
                    else:
                        sig_ = None
                        if pin.datatype is not None:
                            sig_ = elem(unused_net(ch, (pin.name,),
                                                   subst_type(pin.datatype, env, type_m)), idx)
                        conns.append(ir.PortConnection(port=pin.name, signal=sig_))
            else:
                conns = [ir.PortConnection(port=p.name, signal=sig(p.path)) for p in ch.ports]
        else:
            mod = module_name(ct.name)
            params = dict(f.inst_params) if ct.template_params else {}
            conns = list(dconns.values()) + [
                ir.PortConnection(port=p.name, signal=sig(p.path)) for p in ch.ports]
        if ch.array is None:
            item = ir.ModuleInstance(module=mod, name=flat_name((f.name,)),
                                     connections=conns, parameters=params)
        else:
            size = ch.array.size_expr if ch.array.size_expr is not None \
                else ir.ExprConstant(value=ch.array.size)
            item = ir.GenerateFor(
                var=idx.name, start=ir.ExprConstant(value=0),
                cond=ir.ExprCompare(left=idx, ops=[ir.CmpOp.Lt], comparators=[size]),
                label=f.name,
                items=[ir.ModuleInstance(module=mod, name=f.name, connections=conns,
                                         parameters=params)])
        instances.setdefault(ch.block, []).append(item)

    # A domain port or net read only inside generate blocks is unread at
    # values that take no such block: it also feeds an _unused net, as an
    # output nothing reads does, so lint sees it read on purpose.
    if w is not None:
        dnames = [p.name for p in w.ports if not p.output] + list(w.nets) + \
            list(w.inverted.values())
        read0 = {a.rhs.operand.name for a in assigns if isinstance(a.rhs, ir.ExprUnary)}
        # The arms of the module's own generate ifs: (if id, arm) by block.
        arm_of = {b: a[0] for b, a in arms_of.items() if len(a) == 1 and block_parent.get(b) == 0}

        def always_read(blocks) -> bool:
            arms = {arm_of[b] for b in blocks if b in arm_of}
            return 0 in blocks or any((g, 1 - a) in arms for g, a in arms)
        for n in dnames:
            if n in dreads and not always_read(dreads[n]) and n not in read0:
                u = _unused_name(n, taken)
                take(u, f"the read of {n}")
                nets.setdefault(0, []).append(ir.Field(name=u, datatype=_bit()))
                assigns.append(ir.NetAssign(lhs=u, rhs=n))

    # Children in generate blocks: nets, then instances, then the block's
    # assigns.
    for block, lst in flat_of.items():
        if block == 0:
            continue
        lst[:0] = nets.get(block, []) + instances.get(block, [])

    fields: List[ir.Field] = _domain_port_fields(w)
    for p in own:
        fields.append(ir.FieldInOut(name=p.name, datatype=p.dtype, is_out=p.dir == OUT,
                                    is_inout=p.dir == INOUT))
    fields.extend(locals_.values())
    fields.extend(nets.get(0, []))
    fields.extend(_domain_net_fields(w))
    _remap_procs(comp, fields, w)
    top = instances.get(0, [])
    comp.fields = fields
    comp.bind_map = []
    comp.module_instances = list(comp.module_instances) + \
        [x for x in top if isinstance(x, ir.ModuleInstance)]
    comp.net_assigns = list(comp.net_assigns) + assigns
    comp.generates = [x for x in top if isinstance(x, ir.GenerateFor)] + gens
    comp.flat_structural = True


def _domain_wiring(ctxt: ir.Context, top: Optional[str] = None) -> Dict[int, object]:
    """Each class's domain wiring (``domains.ports.Wiring``), by ``id`` of
    its type, from the structural form before any rewrite; ``top`` names
    the top class (its undriven domains are input ports)."""
    if not any(isinstance(t, ir.DataTypeDomainKind) for t in ctxt.type_m.values()):
        return {}
    from .domains.ports import DomainPorts
    dp = DomainPorts(ctxt)
    out: Dict[int, object] = {}
    for t in ctxt.type_m.values():
        if isinstance(t, ir.DataTypeComponent) and not isinstance(t, ir.DataTypeExtern) \
                and id(t) not in out:
            w = dp.wiring(t, top=t.name == top)
            if not w.empty:
                out[id(t)] = w
    return out


def flatten_structure(ctxt: ir.Context,
                      module_name: Optional[Callable[[str], str]] = None,
                      top: Optional[str] = None) -> None:
    """Rewrite every structural component in ``ctxt.type_m`` to the flat
    form, in place (see the module docstring). ``module_name`` maps a
    component type's name to its generated module's name; by default it is
    zuspec-be-sv's :func:`~zuspec.be.sv.structural.sv_module_name`.
    ``top`` names the top class: a domain it creates and nothing drives
    becomes its input port."""
    module_name = module_name or _default_module_name
    type_m = ctxt.type_m
    # Port tables of every component, from the structural form, before any
    # rewrite: a parent's binds name its children's structural paths.
    ports_m = {t.name: flat_ports(t, type_m) for t in type_m.values()
               if isinstance(t, ir.DataTypeComponent)}
    param_form = {t.name for t in type_m.values()
                  if is_structural(t, type_m) and _needs_param_form(t, type_m)}
    for key, t in type_m.items():
        if isinstance(t, ir.DataTypeComponent) and t.name != key:
            ports_m.setdefault(key, ports_m[t.name])
    wiring = _domain_wiring(ctxt, top)
    for t in list(type_m.values()):
        w = wiring.get(id(t))
        if not is_structural(t, type_m) and w is None:
            continue
        if _has_behavior(t):
            raise NotImplementedError(
                f"'{t.name}': structure and behavior in one component is not "
                "flattened yet (field indices of processes would move)")
        if t.name in param_form:
            _flatten_param(t, type_m, ports_m, module_name, w)
        else:
            _flatten_comp(t, type_m, ports_m, module_name, w)
    for t in type_m.values():
        if isinstance(t, ir.DataTypeComponent) and not isinstance(t, ir.DataTypeExtern):
            assert not t.bind_map or _has_behavior(t)
            assert not any(_is_bundle_field(f) for f in t.fields) or _has_behavior(t)


class StructFlattenPass(SynthPass):
    """:func:`flatten_structure` over ``ir.model_context``."""

    @property
    def name(self) -> str:
        return "struct_flatten"

    def run(self, ir_):
        if ir_.model_context is not None:
            flatten_structure(ir_.model_context)
        return ir_
