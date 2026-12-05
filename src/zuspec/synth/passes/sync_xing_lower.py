"""Lowering of task-to-sync crossings to ready/valid ports (fw-hdl-spec
semantics/processes.md, "Task-sync crossings" and "Lowering"; fw-hdl
xing-lowering-plan.md §2).

A component's crossing field ``x`` (``DataTypeSyncXing``) becomes ports;
the queue is not part of the module, it is whatever drives the ports:

=========== =============================================================
TO_SYNC     input ``x_valid``, input ``x_data`` (T), output ``x_ready``
FROM_SYNC   output ``x_valid``, output ``x_data`` (T), input ``x_ready``;
            input ``x_wait`` when a block calls ``waiting()``
NOTIFY      output ``x_valid``, output ``x_data`` (T): no ready, the
            subscribers are not in the module ("Notify crossings")
=========== =============================================================

The sync-side calls in step and comb blocks are rewritten:

- ``valid()``/``ready()``/``waiting()``: the port (``x_wait`` for
  ``waiting()``);
- ``peek()``: ``x_valid ? x_data : T'(0)`` (the default when empty);
- ``take(t)``: its value is ``x_valid``; ``t = x_valid ? x_data : T'(0)``
  (an output argument gets the default when nothing is taken) is
  assigned just before the statement holding the call, under the
  short-circuit conditions that reach the call; ``x_ready`` is 1 when a
  step reaches the call;
- ``give(v)``: its value is ``x_ready``; ``x_valid`` is 1 and ``x_data``
  is ``v`` when a step reaches the call, else 0 and ``T'(0)``. ``x_valid``
  does not depend on ``x_ready`` (a give without room gives nothing: the
  transfer is ``x_valid && x_ready`` at the edge), so code that discards
  give's result leaves ``x_ready`` unread (a lint ``UNUSED`` warning).

``x_ready`` (to_sync) and ``x_valid``/``x_data`` (from_sync) are
combinational: a step block decides them before its edge. For each step
block with ``take``/``give`` calls a comb block ``<step>_xing`` is added:
the step body with every write of a field or signal dropped (a step left
with only local writes is dropped itself) (a plain
state variable the step writes, ``ProcBlock.state``, is a local copy, so
later statements see the write as the step does), defaults at the top,
and the handshake outputs set at each call; under ``!in_reset`` when the
step has a reset branch. Reads in a step see values from before the edge,
so the comb block computes the condition the step will see.
The step itself loses the locals it no longer reads (a take's target or
a give's value used only by the hand-off, which the comb block now does).

Task blocks (``run()``, export tasks) are simulation only: they move
from ``proc_blocks`` to ``task_blocks``, which no RTL back end reads, for
the back end that builds the task side (the bridge). In them a crossing
``x`` (its field is gone) and an API port field are named by path,
``ExprHierarchical([x])``, as the SV front end names an API endpoint; a
crossing's path is its ``sync_xings`` record's. Other field references
take the lowered indices. A task block marked ``lower`` (``run()`` under a
front end's lowering option) is then lowered into the component
(``passes.run_lower``): it is the far side of its crossings' ports, which
become nets of the module, not ports, and have no record.

A crossing's ports go up to the top: a component whose child (a child
field) has crossing ports, its own or lifted from below, gets a port of
the same direction and type for each, named ``<child>_<port>``, bound to
it. The task side (in simulation) drives the top's.

Each component with crossing ports records them in ``sync_xings``
(``SyncXingRecord``: path, direction, item type, depth, and the port
name of each role), its own as ``[x]`` and lifted ones as
``[child, ...]``, so that a back end builds the task side from the IR.

Limits (``SyncXingLowerError``): ``take``'s argument must be a block
local; ``take``/``give`` only under ``if`` statements (not in loops or
cases); all of a crossing's ``take``/``give`` calls in one step block. A
step that takes or gives twice on one crossing in one edge moves two
items in the class model and one here: the lowering assumes at most one
handshake per crossing per edge.
"""
from __future__ import annotations

import copy
import dataclasses as dc
from typing import Dict, List, Optional, Tuple

import zuspec.ir.core as ir


class SyncXingLowerError(Exception):
    def __init__(self, code: str, msg: str):
        super().__init__(f"{code}: {msg}")
        self.code = code
        self.msg = msg


@dc.dataclass
class _X:
    name: str
    dir: ir.SyncXingDir
    dtype: ir.DataType
    depth: int = 1
    ports: Dict[str, int] = dc.field(default_factory=dict)     # role -> new index


@dc.dataclass
class _Site:
    x: _X
    method: str
    guard: List[ir.Expr]
    args: List[ir.Expr]


def _bit() -> ir.DataType:
    return ir.DataTypeInt(bits=1, signed=False)


def _and(es: List[ir.Expr]) -> Optional[ir.Expr]:
    es = [copy.deepcopy(e) for e in es]
    if not es:
        return None
    return es[0] if len(es) == 1 else ir.ExprBool(op=ir.BoolOp.And, values=es)


def _not(e: ir.Expr) -> ir.Expr:
    return ir.ExprUnary(op=ir.UnaryOp.Not, operand=copy.deepcopy(e))


def _guarded(guard: List[ir.Expr], body: List[ir.Stmt]) -> List[ir.Stmt]:
    g = _and(guard)
    return body if g is None else [ir.StmtIf(test=g, body=body, orelse=[])]


def _assign(t: ir.Expr, v: ir.Expr) -> ir.StmtAssign:
    return ir.StmtAssign(targets=[t], value=v)


def _root(t) -> Optional[str]:
    while isinstance(t, (ir.ExprAttribute, ir.ExprSubscript)):
        t = t.value
    return t.name if isinstance(t, ir.ExprRefLocal) else None


def _reads(x, out: set) -> None:
    """The locals ``x`` reads (an assignment target's own local is not
    read; its subscripts are)."""
    if isinstance(x, list):
        for y in x:
            _reads(y, out)
    elif isinstance(x, ir.StmtAssign):
        for t in x.targets:
            while isinstance(t, (ir.ExprAttribute, ir.ExprSubscript)):
                if isinstance(t, ir.ExprSubscript):
                    _reads(t.slice, out)
                t = t.value
            if not isinstance(t, ir.ExprRefLocal):
                _reads(t, out)
        _reads(x.value, out)
    elif isinstance(x, ir.StmtAnnAssign):
        _reads(x.value, out)
    elif isinstance(x, ir.ExprRefLocal):
        out.add(x.name)
    elif dc.is_dataclass(x) and not isinstance(x, (type, ir.DataType, ir.DomainRef)):
        for f in dc.fields(x):
            v = getattr(x, f.name)
            if isinstance(v, list) or (dc.is_dataclass(v) and not isinstance(v, type)):
                _reads(v, out)


_LOOPS = (ir.StmtFor, ir.StmtWhile, ir.StmtRepeat, ir.StmtForeach)


def _dse(xs: List[ir.Stmt], live: set) -> Tuple[List[ir.Stmt], set]:
    """``xs`` without the writes to locals that nothing after them reads,
    and the ``if``s and loops left empty; ``live``: the locals read after
    ``xs``. Returns the new list and the locals read before it. No write
    kills a local, so a partial or conditional write is safe."""
    out: List[ir.Stmt] = []
    live = set(live)
    for s in reversed(xs):
        if isinstance(s, (ir.StmtAssign, ir.StmtAnnAssign)):
            ts = s.targets if isinstance(s, ir.StmtAssign) else [s.target]
            rs = [_root(t) for t in ts]
            if all(r is not None and r not in live for r in rs):
                continue
            _reads(s, live)
        elif isinstance(s, ir.StmtIf):
            b, lb = _dse(s.body, live)
            o, lo = _dse(s.orelse, live)
            if not b and not o:
                continue
            s = ir.StmtIf(test=s.test, body=b, orelse=o)
            live |= lb | lo
            _reads(s.test, live)
        elif isinstance(s, _LOOPS):
            lp = set(live)
            while True:
                b, lb = _dse(s.body, lp)
                if lb <= lp:
                    break
                lp |= lb
            if not b:
                continue
            s = dc.replace(s, body=b)
            live = lp
            _reads(dc.replace(s, body=[]), live)
        else:
            _reads(s, live)
        out.append(s)
    out.reverse()
    return out, live


def _drop_dead(body: List[ir.Stmt]) -> List[ir.Stmt]:
    """``body`` without the locals nothing reads (their declarations and
    assignments) and the ``if``s left empty, to a fixed point."""
    def strip(xs, dead):
        out = []
        for s in xs:
            if isinstance(s, (ir.StmtAssign, ir.StmtAnnAssign)):
                ts = s.targets if isinstance(s, ir.StmtAssign) else [s.target]
                if all(_root(t) in dead for t in ts):
                    continue
            elif isinstance(s, ir.StmtIf):
                s = ir.StmtIf(test=s.test, body=strip(s.body, dead),
                              orelse=strip(s.orelse, dead))
                if not s.body and not s.orelse:
                    continue
            elif isinstance(s, _LOOPS):
                s = dc.replace(s, body=strip(s.body, dead))
                if not s.body:
                    continue
            out.append(s)
        return out

    while True:
        assigned: set = set()

        def walk(xs):
            for s in xs:
                if isinstance(s, ir.StmtAssign):
                    assigned.update(_root(t) for t in s.targets)
                elif isinstance(s, ir.StmtAnnAssign):
                    assigned.add(_root(s.target))
                elif isinstance(s, ir.StmtIf):
                    walk(s.body)
                    walk(s.orelse)
                elif isinstance(s, _LOOPS):
                    walk(s.body)
        body = _dse(body, set())[0]
        walk(body)
        reads: set = set()
        _reads(body, reads)
        dead = {n for n in assigned if n is not None} - reads
        new = strip(body, dead)
        if not dead and len(new) == len(body):
            return new
        body = new


class _Lower:
    """Lowers the crossings of one component."""

    def __init__(self, t: ir.DataTypeComponent):
        self.t = t
        self.xs: Dict[int, _X] = {}         # old index -> crossing
        self.remap: Dict[int, int] = {}     # old index -> new index (other fields)
        uses_wait = {tuple(u.path) for b in t.proc_blocks for u in b.xing_uses
                     if u.method == "waiting"}
        names = {f.name for f in t.fields}
        fields: List[ir.Field] = []
        for i, f in enumerate(t.fields):
            if not isinstance(f.datatype, ir.DataTypeSyncXing):
                self.remap[i] = len(fields)
                fields.append(f)
                continue
            x = _X(f.name, f.datatype.direction, f.datatype.element_type, f.datatype.depth)
            to = x.dir == ir.SyncXingDir.TO_SYNC
            roles = [("valid", _bit(), not to), ("ready", _bit(), to),
                     ("data", x.dtype, not to)]
            if x.dir == ir.SyncXingDir.NOTIFY:
                roles = [r for r in roles if r[0] != "ready"]
            if not to and (f.name,) in uses_wait:
                roles.append(("wait", _bit(), False))
            for role, dt, out in roles:
                n = f"{f.name}_{role}"
                if n in names:
                    raise SyncXingLowerError(
                        "FW-E-XING-LOWER", f"in '{t.name}': crossing '{f.name}' needs a port "
                        f"'{n}', which is taken")
                names.add(n)
                x.ports[role] = len(fields)
                fields.append(ir.FieldInOut(
                    name=n, datatype=copy.deepcopy(dt), is_out=out,
                    direction=ir.SignalDirection.OUTPUT if out else ir.SignalDirection.INPUT))
            self.xs[i] = x
        self.fields = fields
        # per block (slice mode): state field (old index) -> local name
        self.state: Dict[int, str] = {}
        self.slice = False

    # -- expressions ---------------------------------------------------------

    def port(self, x: _X, role: str) -> ir.Expr:
        return ir.ExprRefField(base=ir.TypeExprRefSelf(), index=x.ports[role])

    def peek(self, x: _X) -> ir.Expr:
        return ir.ExprIfExp(test=self.port(x, "valid"), body=self.port(x, "data"),
                            orelse=ir.ExprCast(target_type=copy.deepcopy(x.dtype),
                                               value=ir.ExprConstant(value=0)))

    def _xcall(self, e) -> Optional[Tuple[_X, str]]:
        if isinstance(e, ir.ExprCall) and isinstance(e.func, ir.ExprAttribute) \
                and isinstance(e.func.value, ir.ExprRefField) \
                and isinstance(e.func.value.base, ir.TypeExprRefSelf) \
                and e.func.value.index in self.xs:
            return self.xs[e.func.value.index], e.func.attr
        return None

    def expr(self, e, guard: List[ir.Expr], sites: List[_Site]):
        """``e`` rewritten (a new tree); each take/give call it holds goes
        to ``sites``, with the conditions that reach it."""
        xc = self._xcall(e)
        if xc is not None:
            x, m = xc
            args = [self.expr(a, guard, sites) for a in e.args]
            if m == "valid":
                return self.port(x, "valid")
            if m == "ready":
                return self.port(x, "ready")
            if m == "waiting":
                return self.port(x, "wait")
            if m == "peek":
                return self.peek(x)
            if m in ("take", "give"):
                sites.append(_Site(x, m, list(guard), args))
                if x.dir == ir.SyncXingDir.NOTIFY:
                    return ir.ExprConstant(value=1)     # give has no value
                return self.port(x, "valid" if m == "take" else "ready")
            raise SyncXingLowerError(
                "FW-E-XING-LOWER", f"in '{self.t.name}': {x.name}.{m}() is not a sync-side "
                f"method")
        if isinstance(e, ir.ExprRefField) and isinstance(e.base, ir.TypeExprRefSelf):
            if self.slice and e.index in self.state:
                return ir.ExprRefLocal(name=self.state[e.index])
            if e.index in self.xs:
                raise SyncXingLowerError(
                    "FW-E-XING-LOWER", f"in '{self.t.name}': crossing "
                    f"'{self.xs[e.index].name}' used other than by a method call")
            return ir.ExprRefField(base=ir.TypeExprRefSelf(), index=self.remap[e.index])
        if isinstance(e, ir.ExprBool):
            vals: List[ir.Expr] = []
            for v in e.values:
                g = guard + (vals if e.op == ir.BoolOp.And else [_not(n) for n in vals])
                vals.append(self.expr(v, g, sites))
            return ir.ExprBool(op=e.op, values=vals)
        if isinstance(e, ir.ExprIfExp):
            t = self.expr(e.test, guard, sites)
            return ir.ExprIfExp(test=t, body=self.expr(e.body, guard + [t], sites),
                                orelse=self.expr(e.orelse, guard + [_not(t)], sites))
        if isinstance(e, list):
            return [self.expr(v, guard, sites) for v in e]
        if dc.is_dataclass(e) and not isinstance(e, (type, ir.DataType, ir.DomainRef)):
            kw = {}
            for f in dc.fields(e):
                if not f.init:
                    continue
                v = getattr(e, f.name)
                if isinstance(v, list) or (dc.is_dataclass(v) and not isinstance(v, type)):
                    v = self.expr(v, guard, sites)
                kw[f.name] = v
            return type(e)(**kw)
        return e

    # -- statements ----------------------------------------------------------

    def _is_local(self, t) -> bool:
        while isinstance(t, (ir.ExprAttribute, ir.ExprSubscript)):
            t = t.value
        return isinstance(t, ir.ExprRefLocal)

    def pre(self, sites: List[_Site]) -> List[ir.Stmt]:
        """What a statement's take/give calls do before it: assign take's
        output, and, in the comb slice, set the handshake outputs."""
        out: List[ir.Stmt] = []
        for s in sites:
            x = s.x
            if s.method == "take":
                tgt = s.args[0] if s.args else None
                if tgt is None or not self._is_local(tgt):
                    raise SyncXingLowerError(
                        "FW-E-XING-LOWER", f"in '{self.t.name}': {x.name}.take()'s argument "
                        "must be a local of the block")
                body = [_assign(tgt, self.peek(x))]
                if self.slice:
                    body.append(_assign(self.port(x, "ready"), ir.ExprConstant(value=1)))
                out.extend(_guarded(s.guard, body))
            elif self.slice:
                out.extend(_guarded(s.guard, [
                    _assign(self.port(x, "valid"), ir.ExprConstant(value=1)),
                    _assign(self.port(x, "data"), s.args[0])]))
        return out

    def stmts(self, body: List[ir.Stmt], comb: bool = False) -> List[ir.Stmt]:
        out: List[ir.Stmt] = []
        for s in body:
            sites: List[_Site] = []
            if isinstance(s, ir.StmtIf):
                test = self.expr(s.test, [], sites)
                n = ir.StmtIf(test=test, body=self.stmts(s.body, comb),
                              orelse=self.stmts(s.orelse, comb))
                if not n.body and not n.orelse:
                    n = None                # a give's: nothing left to do
            elif isinstance(s, ir.StmtExpr):
                self.expr(s.expr, [], sites)
                n = None                    # no effect left once lowered
            elif isinstance(s, ir.StmtAssign):
                n = self.expr(s, [], sites)
                if self.slice and not all(self._is_local(t) for t in n.targets):
                    n = None                # the step's write: not the slice's
            elif isinstance(s, (ir.StmtAnnAssign, ir.StmtPass)):
                n = self.expr(s, [], sites)
            elif self.slice and isinstance(s, _LOOPS):
                # a loop: its local writes stay, as they do outside it
                kw = {}
                for f in dc.fields(s):
                    if not f.init:
                        continue
                    v = getattr(s, f.name)
                    if f.name in ("body", "orelse"):
                        v = self.stmts(v, comb)
                    elif isinstance(v, list) or (dc.is_dataclass(v) and not isinstance(v, type)):
                        v = self.expr(v, [], sites)
                    kw[f.name] = v
                n = type(s)(**kw)
                if sites:
                    raise SyncXingLowerError(
                        "FW-E-XING-LOWER", f"in '{self.t.name}': take/give in a "
                        f"{type(s).__name__} is not lowered (only under if)")
                if not n.body:
                    n = None
            else:
                n = self.expr(s, [], sites)
                if sites:
                    raise SyncXingLowerError(
                        "FW-E-XING-LOWER", f"in '{self.t.name}': take/give in a "
                        f"{type(s).__name__} is not lowered (only under if)")
                if self.slice:
                    n = None
            if sites and comb:
                raise SyncXingLowerError(
                    "FW-E-XING-COMB", f"in '{self.t.name}': take/give in a comb block")
            out.extend(self.pre(sites))
            if n is not None:
                out.append(n)
        return out

    def _writes(self, body) -> bool:
        """True if ``body`` assigns anything but a block local."""
        for s in body:
            if isinstance(s, ir.StmtAssign) and not all(self._is_local(t) for t in s.targets):
                return True
            if isinstance(s, (ir.StmtAssign, ir.StmtAnnAssign, ir.StmtPass)):
                continue
            if not isinstance(s, ir.StmtIf):
                return True                 # not looked into: kept
            if self._writes(s.body) or self._writes(s.orelse):
                return True
        return False

    def sites_of(self, body) -> List[_Site]:
        sites: List[_Site] = []
        self.expr(copy.deepcopy(body), [], sites)
        return sites

    # -- blocks --------------------------------------------------------------

    def run(self) -> None:
        t = self.t
        blocks: List[ir.ProcBlock] = []
        owner: Dict[str, str] = {}          # crossing -> the step block that hands off
        for b in t.proc_blocks:
            if b.kind == ir.ProcKind.TASK:
                continue                    # moved to task_blocks by the caller
            if b.kind == ir.ProcKind.COMB:
                b.body = self.stmts(b.body, comb=True)
                blocks.append(b)
                continue
            orig = copy.deepcopy(b.body)
            sites = self.sites_of(b.body) + self.sites_of(b.reset_body)
            if self.sites_of(b.reset_body):
                raise SyncXingLowerError(
                    "FW-E-XING-LOWER", f"in '{t.name}': take/give in reset_state()")
            b.body = self.stmts(b.body)
            if sites:                       # take's target, give's value: may be dead now
                b.body = _drop_dead(b.body)
            b.reset_body = self.stmts(b.reset_body)
            if self._writes(b.body) or self._writes(b.reset_body):
                blocks.append(b)            # else it only handed off: its comb block does
            if sites:
                for s in sites:
                    o = owner.setdefault(s.x.name, b.name)
                    if o != b.name:
                        raise SyncXingLowerError(
                            "FW-E-XING-LOWER", f"in '{t.name}': crossing '{s.x.name}' is "
                            f"handed off in step blocks '{o}' and '{b.name}'")
                blocks.append(self.slice_block(b, orig, sites))
        t.proc_blocks = blocks
        t.fields = self.fields

    def ports(self) -> List[ir.FieldInOut]:
        return [self.fields[i] for x in self.xs.values() for i in x.ports.values()]

    def records(self) -> List[ir.SyncXingRecord]:
        return [ir.SyncXingRecord(path=[x.name], direction=x.dir,
                                  element_type=copy.deepcopy(x.dtype), depth=x.depth,
                                  ports={r: self.fields[i].name for r, i in x.ports.items()})
                for x in self.xs.values()]

    def slice_block(self, b: ir.ProcBlock, orig, sites: List[_Site]) -> ir.ProcBlock:
        """The comb block that drives the handshake outputs of step ``b``."""
        names = {f.name for f in self.t.fields}
        old_ix = {f.name: i for i, f in enumerate(self.t.fields)}
        body: List[ir.Stmt] = []
        writes: List[List[str]] = []
        done = set()
        for s in sites:
            if (s.x.name, s.method) in done:
                continue
            done.add((s.x.name, s.method))
            if s.method == "take":
                roles = [("ready", ir.ExprConstant(value=0))]
            else:
                roles = [("valid", ir.ExprConstant(value=0)),
                         ("data", ir.ExprCast(target_type=copy.deepcopy(s.x.dtype),
                                              value=ir.ExprConstant(value=0)))]
            for role, v in roles:
                body.append(_assign(self.port(s.x, role), v))
                writes.append([f"{s.x.name}_{role}"])
        self.slice, self.state = True, {}
        for n in b.state:
            v = f"{n}__xs"
            while v in names:
                v += "_"
            i = old_ix[n]
            self.state[i] = v
            body.append(ir.StmtAnnAssign(
                target=ir.ExprRefLocal(name=v), annotation=ir.ExprRefUnresolved(name=""),
                value=ir.ExprRefField(base=ir.TypeExprRefSelf(), index=self.remap[i]),
                ir_type=copy.deepcopy(self.t.fields[i].datatype)))
        try:
            sl = self.stmts(orig)
        finally:
            self.slice, self.state = False, {}
        if b.reset_body:
            sl = [ir.StmtIf(test=_not(ir.ExprInReset(reset=b.reset)), body=sl, orelse=[])]
        return ir.ProcBlock(name=f"{b.name}_xing", kind=ir.ProcKind.COMB,
                            func=b.func, body=_drop_dead(body + sl), writes=writes)


_PORTS = (ir.FieldKind.Port, ir.FieldKind.CallablePort, ir.FieldKind.ProtocolPort,
          ir.FieldKind.Export, ir.FieldKind.CallableExport, ir.FieldKind.ProtocolExport)


def _path(name: str) -> ir.Expr:
    return ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=name)])


def _task_blocks(blocks: List[ir.ProcBlock], fields: List[ir.Field],
                 xs: Dict[int, str], remap: Dict[int, int]) -> List[ir.ProcBlock]:
    """``blocks`` (task blocks of a component with fields ``fields``, before
    lowering) with field references rewritten (see the module): ``xs`` the
    crossings (old index -> name), ``remap`` the other fields."""
    def ref(e: ir.ExprRefField) -> ir.Expr:
        i = e.index
        if i in xs:
            return _path(xs[i])
        if fields[i].kind in _PORTS:
            return _path(fields[i].name)
        return dc.replace(e, index=remap[i])

    def walk(x):
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, ir.ExprRefField) and isinstance(x.base, ir.TypeExprRefSelf):
            return ref(x)
        if isinstance(x, ir.Base) and dc.is_dataclass(x) and not isinstance(x, ir.DataType):
            for f in dc.fields(x):
                setattr(x, f.name, walk(getattr(x, f.name)))
        return x

    return [walk(b) for b in blocks]


def _component(type_m, dt) -> Optional[str]:
    if isinstance(dt, ir.DataTypeRef) and isinstance(type_m.get(dt.ref_name),
                                                     ir.DataTypeComponent):
        return dt.ref_name
    return None


def _lower_runs(t: ir.DataTypeComponent, lw: Optional[_Lower], type_m,
                pins: List[ir.FieldInOut], opts=None) -> set:
    """Lowers ``t``'s task blocks marked ``lower`` (passes.run_lower): the
    names of the crossings that went internal. The pins of the API ports
    it lowers (P5) are added to ``pins``."""
    from ..proc.from_core import FromCoreError, Types, Xing
    from .run_lower import lower_runs
    xs = {}
    ty = Types(type_m)
    for x in (lw.xs.values() if lw is not None else []):
        try:
            w = ty.bits(x.dtype, f"crossing '{x.name}'")[0]
        except FromCoreError:
            w = -1
        xs[x.name] = Xing(x.name, x.dir, w, x.depth, dict(x.ports))
    return lower_runs(t, xs, opts, type_m=type_m, pins=pins)


def lower_sync_xings(ctxt: ir.Context, run_opts=None) -> None:
    """Lower every component's crossings in ``ctxt`` in place, lift their
    ports to the top, and move task blocks to ``task_blocks`` (see the module): run this
    before structural flattening. ``run_opts``: the
    :class:`~zuspec.synth.passes.run_lower.RunLowerOptions` for the task
    blocks marked ``lower``."""
    from .struct_flatten import subst_type
    type_m = ctxt.type_m
    xports: Dict[str, List[ir.FieldInOut]] = {}
    xrecs: Dict[str, List[ir.SyncXingRecord]] = {}
    pinned: Dict[str, set] = {}      # type -> the API ports its run() lowered to pins

    def visit(key: str) -> List[ir.FieldInOut]:
        if key in xports:
            return xports[key]
        xports[key] = []
        xrecs[key] = []
        t = type_m[key]
        if not isinstance(t, ir.DataTypeComponent) or isinstance(t, ir.DataTypeExtern):
            return []
        own: List[ir.FieldInOut] = []
        recs: List[ir.SyncXingRecord] = []
        if any(isinstance(f.datatype, ir.DataTypeSyncXing) for f in t.fields):
            lw = _Lower(t)
            old, tasks = list(t.fields), [b for b in t.proc_blocks
                                          if b.kind == ir.ProcKind.TASK]
            lw.run()
            t.task_blocks = _task_blocks(tasks, old, {i: x.name for i, x in lw.xs.items()},
                                         lw.remap)
            own = lw.ports()
            recs = lw.records()
            if any(b.lower for b in t.task_blocks):
                pins: List[ir.FieldInOut] = []
                eps = {e.name for e in t.api_endpoints}
                gone = _lower_runs(t, lw, type_m, pins, run_opts)
                pinned[key] = eps - {e.name for e in t.api_endpoints}
                # the internal crossings' port fields are nets now
                own = [p for p in own if any(f is p for f in t.fields)] + pins
                recs = [r for r in recs if r.path[0] not in gone]
        elif any(b.kind == ir.ProcKind.TASK for b in t.proc_blocks):
            t.task_blocks = _task_blocks(
                [b for b in t.proc_blocks if b.kind == ir.ProcKind.TASK], t.fields, {},
                {i: i for i in range(len(t.fields))})
            t.proc_blocks = [b for b in t.proc_blocks if b.kind != ir.ProcKind.TASK]
            if any(b.lower for b in t.task_blocks):
                pins = []
                eps = {e.name for e in t.api_endpoints}
                _lower_runs(t, None, type_m, pins, run_opts)
                pinned[key] = eps - {e.name for e in t.api_endpoints}
                own = pins
        names = {f.name for f in t.fields}
        for f in list(t.fields):
            et = f.datatype.element_type if isinstance(f.datatype, ir.DataTypeArray) else None
            if et is not None and _component(type_m, et) and visit(_component(type_m, et)):
                raise SyncXingLowerError(
                    "FW-E-XING-LOWER", f"in '{t.name}': child array '{f.name}' has crossings")
            ck = _component(type_m, f.datatype)
            if ck is None or isinstance(f, ir.FieldInOut):
                continue
            visit(ck)
            for c in t.api_connections:
                src = [getattr(x, "name", x) for x in c.src]
                if len(src) == 2 and src[0] == f.name and src[1] in pinned.get(ck, ()):
                    raise SyncXingLowerError(
                        "FW-E-EMIT-RUN", f"in '{t.name}': port '{f.name}.{src[1]}' is bound, "
                        f"but {ck}'s lowered run() calls through it: only an unbound std "
                        f"get/put port lowers (to pins); a call into the bound export is "
                        f"not lowered yet (run-lowering-plan.md P6)")
            for r in (xrecs[ck] if visit(ck) else []):
                recs.append(ir.SyncXingRecord(
                    path=[f.name] + list(r.path), direction=r.direction,
                    element_type=subst_type(copy.deepcopy(r.element_type),
                                            f.inst_params or None, type_m),
                    depth=r.depth, ports={k: f"{f.name}_{v}" for k, v in r.ports.items()}))
            for p in visit(ck):
                n = f"{f.name}_{p.name}"
                if n in names:
                    raise SyncXingLowerError(
                        "FW-E-XING-LOWER", f"in '{t.name}': the crossing port '{n}' of child "
                        f"'{f.name}' has the name of another field")
                names.add(n)
                q = ir.FieldInOut(name=n, datatype=subst_type(copy.deepcopy(p.datatype),
                                                              f.inst_params or None, type_m),
                                  is_out=p.is_out, direction=p.direction)
                t.fields.append(q)
                t.bind_map.append(ir.Bind(
                    lhs=ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=f.name),
                                                      ir.ExprHierarchicalElem(name=p.name)]),
                    rhs=ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=n)])))
                own.append(q)
        xports[key] = own
        xrecs[key] = recs
        t.sync_xings = recs
        return own

    for key in list(type_m):
        visit(key)
