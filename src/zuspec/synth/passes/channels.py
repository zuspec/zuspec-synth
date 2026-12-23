"""Edits of a component's engine-to-engine channels, on the IR before
:func:`~.sync_xing_lower.lower_sync_xings` joins them.

A channel is an ``ApiConnection`` of kind ``channel`` from one instance's
``fw_put_if`` port to another's ``fw_get_if`` port.

- :func:`cut_pass_through`: a named pass-through stage is removed and its
  producer feeds its consumer directly. The stage must be one: its ``run()``
  (as ``guarded_to_task`` leaves it) does nothing each cycle but move the item
  of its get port, unchanged, to its put port when there is an item and
  room. Anything else is refused with the reason.
- :func:`share_channels`: ``port_depth`` entries that give a channel one
  buffer in place of one at each end.
"""
import dataclasses as dc
from typing import Dict, List, Optional, Sequence, Tuple

import zuspec.ir.core as ir

from .sync_xing_lower import _channel_ends, _component, _same_type

End = Tuple[str, str]           # (instance, port)


class ChannelError(ValueError):
    """A cut or a shared buffer that was asked for cannot be made."""


class _No(Exception):
    """Why a component is not a pass-through."""


_NOTES = {"name", "loc", "doc", "doc_trailing", "provenance", "py_type", "super"}


def _only(x, allowed: set, what: str) -> None:
    """``x`` sets no attribute but ``allowed``: whatever else it holds (state,
    another process, an export) is behaviour a cut would lose."""
    for f in dc.fields(x):
        if f.name in _NOTES or f.name in allowed:
            continue
        v = getattr(x, f.name)
        if v is None or v is False or (isinstance(v, (list, tuple, dict, str)) and not v):
            continue
        names = [n for n in (getattr(e, "name", None) for e in v) if n] \
            if isinstance(v, (list, tuple)) else []
        raise _No(f"{what} has {f.name}" + (f" ({', '.join(map(str, names))})" if names else ""))


def _local(e) -> Optional[str]:
    return e.name if isinstance(e, ir.ExprRefLocal) else None


def _port_call(e) -> Optional[Tuple[str, str, list]]:
    """``port.method(args)`` as (port, method, args)."""
    if not (isinstance(e, ir.ExprCall) and isinstance(e.func, ir.ExprAttribute)
            and not e.keywords and isinstance(e.func.value, ir.ExprHierarchical)):
        return None
    el = e.func.value.elements
    if len(el) != 1 or el[0].subscript is not None or el[0].params:
        return None
    return el[0].name, e.func.attr, list(e.args)


def _is_tick(s) -> bool:
    e = s.expr if isinstance(s, ir.StmtExpr) else None
    return (isinstance(e, ir.ExprCall) and _local(e.func) == "tick" and not e.keywords
            and [_local(a) for a in e.args] == ["this"])


def _pass_ports(t: ir.DataTypeComponent) -> Tuple[str, str]:
    """(get port, put port) of the pass-through ``t``; :class:`_No` if it is
    not one."""
    _only(t, {"api_endpoints", "proc_blocks"}, "it")
    eps = {e.api: e.name for e in t.api_endpoints if e.kind == "port"}
    if len(t.api_endpoints) != 2 or set(eps) != {"fw_get_if", "fw_put_if"}:
        raise _No("its ports are not one get port and one put port (it has "
                  + ", ".join(f"{e.name}: {e.api or e.kind}" for e in t.api_endpoints) + ")")
    get, put = eps["fw_get_if"], eps["fw_put_if"]
    item = {e.name: (e.api_params or {}).get("T") for e in t.api_endpoints}
    if not _same_type(item[get], item[put]):    # a cut would lose the conversion
        raise _No(f"'{get}' and '{put}' carry different item types")
    if len(t.proc_blocks) != 1 or t.proc_blocks[0].kind != ir.ProcKind.TASK:
        raise _No("it has processes other than one run()")
    b = t.proc_blocks[0]
    _only(b, {"kind", "func", "body", "reset_async", "port_calls", "lower"}, "its run()")
    decls = [s for s in b.body if isinstance(s, ir.StmtAnnAssign)]
    if len(b.body) != len(decls) + 1 or b.body[-1] in decls or any(
            s.value is not None for s in decls):
        raise _No("its run() does something before its loop")
    loop = b.body[-1]
    if not (isinstance(loop, ir.StmtWhile) and isinstance(loop.test, ir.ExprConstant)
            and loop.test.value and not loop.orelse and loop.body and _is_tick(loop.body[-1])):
        raise _No("its run() is not one endless loop with a clock at its end")
    # The loop: the ports' status, one action's guard, the action.
    want = {(get, "has"): "has", (get, "item"): "item", (put, "room"): "room"}
    val: Dict[str, str] = {}            # local -> has, item, room or go
    acted = False
    for s in loop.body[:-1]:
        if isinstance(s, ir.StmtAssign) and len(s.targets) == 1 and not acted:
            n, c = _local(s.targets[0]), _port_call(s.value)
            if n is None:
                raise _No("it assigns something other than a local")
            if n in val:
                raise _No(f"it assigns '{n}' twice")
            if c is not None and not c[2] and c[:2] in want:
                val[n] = want[c[:2]]
                continue
            terms = [val.get(_local(v)) for v in s.value.values] \
                if isinstance(s.value, ir.ExprBool) and s.value.op == ir.BoolOp.And else []
            if sorted(map(str, terms)) != ["has", "room"]:
                raise _No(f"'{n}' is not the plain condition '{get}.has && {put}.room'")
            val[n] = "go"
        elif isinstance(s, ir.StmtIf) and not acted:
            if val.get(_local(s.test)) != "go" or s.orelse:
                raise _No(f"its action is not guarded by just '{get}.has && {put}.room'")
            _action(s, get, put, val)
            acted = True
        else:
            raise _No("it does more than one action in a cycle")
    if not acted:
        raise _No("it has no action")
    return get, put


def _action(s: ir.StmtIf, get: str, put: str, val: Dict[str, str]) -> None:
    name = s.pragmas.get("fw_action", "")
    ops = []
    for x in s.body:
        c = _port_call(x.expr) if isinstance(x, ir.StmtExpr) else None
        if c is None:
            raise _No(f"action '{name}' does something other than load and pop "
                      f"({type(x).__name__})")
        if c[:2] == (put, "load") and (len(c[2]) != 1 or val.get(_local(c[2][0])) != "item"):
            raise _No(f"action '{name}' loads '{put}' with something other than the "
                      f"unchanged item of '{get}'")
        if c[:2] == (get, "pop") and c[2]:
            raise _No(f"action '{name}' pops '{get}' with arguments")
        ops.append(c[:2])
    if sorted(ops) != sorted([(put, "load"), (get, "pop")]):
        raise _No(f"action '{name}' is not one '{put}.load' and one '{get}.pop' (it calls "
                  + ", ".join(".".join(o) for o in ops) + ")")


def cut_pass_through(ctxt: ir.Context, top: str, names: Sequence[str]) -> None:
    """Remove the pass-through instances ``names`` of component ``top`` from
    their channels: ``p -> m.i`` and ``m.o -> q`` become ``p -> q``, and the
    instance goes, with its component when nothing else uses it. The order and
    values of the items stay; the latency and storage of the stage go. An
    instance that is not a pass-through is a :class:`ChannelError`; ``ctxt``
    is then unchanged by the cut of that instance."""
    t = ctxt.type_m[top]
    for name in names:
        def refuse(why):
            return ChannelError(f"cannot cut out '{name}': {why}")
        f = next((f for f in t.fields if f.name == name), None)
        ck = _component(ctxt.type_m, f.datatype) if f is not None else None
        if ck is None:
            raise refuse("no such instance")
        ends = _channel_ends(t)
        ins = [c for c in ends if c[1][0] == name]
        outs = [c for c in ends if c[0][0] == name]
        if len(ins) != 1 or len(outs) != 1:
            raise refuse(f"it needs one channel in and one out, and has {len(ins)} in and "
                         f"{len(outs)} out")
        try:
            get, put = _pass_ports(ctxt.type_m[ck])
        except _No as e:
            raise refuse(f"'{ck}' is not a pass-through: {e}") from None
        (p, i), (o, q) = ins[0], outs[0]
        if (i[1], o[1]) != (get, put):
            raise refuse(f"its channels are not on '{get}' and '{put}'")
        if p[0] == q[0]:
            raise refuse(f"'{p[0]}' would feed itself")
        # Anything in the parent that could name the instance, or a field by index
        if t.bind_map or t.proc_blocks or t.module_instances or any(
                a.target and getattr(a.target[0], "name", a.target[0]) == name
                for a in t.domain_assocs):
            raise refuse(f"'{t.name}' has more than instances and channels")
        conns = []
        for c in t.api_connections:
            es = [[getattr(x, "name", x) for x in e] for e in (c.src, c.dst)]
            if c.kind == "channel" and tuple(es[1]) == i:
                conns.append(dc.replace(c, dst=list(q)))
            elif c.kind == "channel" and tuple(es[0]) == o:
                continue
            elif name in (es[0][:1] + es[1][:1]):
                raise refuse("it has another connection")
            else:
                conns.append(c)
        t.api_connections = conns
        t.fields = [x for x in t.fields if x is not f]
        if not any(_uses(x.datatype, ck) for c in ctxt.type_m.values()
                   if isinstance(c, ir.DataTypeComponent) for x in c.fields):
            del ctxt.type_m[ck]


def _uses(dt, key: str) -> bool:
    if isinstance(dt, ir.DataTypeArray):
        return _uses(dt.element_type, key)
    return isinstance(dt, ir.DataTypeRef) and dt.ref_name == key


def share_channels(ctxt: ir.Context, top: str, shared: Sequence[str]) -> str:
    """``RunLowerOptions.port_depth`` entries giving each channel of ``top``
    picked by ``shared`` (its consumer end as ``<component>.<port>``, or
    ``all``) one 2-entry buffer: depth 2 at the producer's put port (room is
    registered), depth 0 at the consumer's get port. One item per clock, one
    cycle from load to has. Depths are per component, so they hold for each of
    its instances. Call it after :func:`cut_pass_through`."""
    t = ctxt.type_m[top]
    comp = {f.name: _component(ctxt.type_m, f.datatype) for f in t.fields}
    ends = [tuple(f"{comp[i]}.{p}" for i, p in e) for e in _channel_ends(t)]
    bad = sorted(set(shared) - {q for _, q in ends} - {"all"})
    if bad:
        raise ChannelError(f"shared {bad}: not the consumer end of a channel of '{t.name}' "
                           f"(have {sorted({q for _, q in ends})})")
    out: List[str] = []
    for p, q in ends:
        if "all" in shared or q in shared:
            out += [x for x in (f"{p}=2", f"{q}=0") if x not in out]
    return ";".join(out)
