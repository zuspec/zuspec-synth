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

Two children's API ports joined by a channel (an ``ApiConnection`` of kind
``channel``, put port to get port) are not lifted: their valid, ready and
data pins meet on nets ``<producer>_<port>_{valid,ready,data}`` of the parent.
Each port keeps its own buffering. :mod:`.channels` edits channels before
this pass.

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
    held: bool = False      # fw_from_sync_held: data held while busy (task-driven)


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


def _local_defaults(body: List[ir.Stmt]) -> List[ir.Stmt]:
    """A ``local = 0`` for each local that ``body`` declares (fix 4d)."""
    seen: Dict[str, object] = {}

    def walk(xs):
        for s in xs:
            if isinstance(s, ir.StmtAnnAssign) and isinstance(s.target, ir.ExprRefLocal) \
                    and s.ir_type is not None:
                seen.setdefault(s.target.name, s.ir_type)
            elif isinstance(s, ir.StmtIf):
                walk(s.body)
                walk(s.orelse)
            elif isinstance(s, _LOOPS):
                walk(s.body)
    walk(body)
    return [ir.StmtAnnAssign(target=ir.ExprRefLocal(name=n),
                             annotation=ir.ExprRefUnresolved(name=""),
                             value=ir.ExprCast(target_type=copy.deepcopy(t),
                                               value=ir.ExprConstant(value=0)),
                             ir_type=copy.deepcopy(t))
            for n, t in seen.items()]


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

    def __init__(self, t: ir.DataTypeComponent, fixes: frozenset = frozenset()):
        self.t = t
        self.fixes = frozenset(fixes)       # proc.from_core fix ids that are on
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
            x = _X(f.name, f.datatype.direction, f.datatype.element_type, f.datatype.depth,
                   held=getattr(f.datatype, "held", False))
            if x.held and x.dir != ir.SyncXingDir.FROM_SYNC:
                raise SyncXingLowerError(
                    "FW-E-XING-LOWER", f"in '{t.name}': crossing '{f.name}': only a "
                    "fw_from_sync is held")
            to = x.dir == ir.SyncXingDir.TO_SYNC
            roles = [("valid", _bit(), not to), ("ready", _bit(), to),
                     ("data", x.dtype, not to)]
            if x.dir == ir.SyncXingDir.NOTIFY:
                roles = [r for r in roles if r[0] != "ready"]
            if not to and (f.name,) in uses_wait:
                roles.append(("wait", _bit(), False))
            if x.held:
                roles.append(("busy", _bit(), False))   # window open (the task drives it)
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
        self.held_data: Dict[str, ir.Expr] = {}     # held crossing -> its give's value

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
            if m == "busy" and x.held:
                return self.port(x, "busy")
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
            elif self.slice and x.held:
                # held: data is the giver's value at all times (slice_block
                # drives it ahead of every if), so it holds while the task's
                # window is open (busy); only valid is guarded
                self._held_arg(x, s.args[0])
                prev = self.held_data.setdefault(x.name, s.args[0])
                if prev is not s.args[0] and prev != s.args[0]:
                    raise SyncXingLowerError(
                        "FW-E-HELD-GIVE", f"in '{self.t.name}': held crossing '{x.name}' "
                        "is given different values")
                out.extend(_guarded(s.guard, [
                    _assign(self.port(x, "valid"), ir.ExprConstant(value=1))]))
            elif self.slice:
                out.extend(_guarded(s.guard, [
                    _assign(self.port(x, "valid"), ir.ExprConstant(value=1)),
                    _assign(self.port(x, "data"), s.args[0])]))
        return out

    def _held_arg(self, x: _X, e) -> None:
        """A held give's value may read only fields (registers, ports): a
        local of the step need not hold from one cycle to the next."""
        state = set(self.state.values())
        def walk(v):
            if isinstance(v, ir.ExprRefLocal) and v.name not in state:
                raise SyncXingLowerError(
                    "FW-E-HELD-GIVE", f"in '{self.t.name}': held crossing '{x.name}': "
                    f"give()'s value reads local '{v.name}'; it must read only fields, "
                    "which hold while the task reads it")
            if isinstance(v, list):
                for u in v:
                    walk(u)
            elif dc.is_dataclass(v) and not isinstance(v, (type, ir.DataType, ir.DomainRef)):
                for f in dc.fields(v):
                    walk(getattr(v, f.name))
        walk(e)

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
                                  ports={r: self.fields[i].name for r, i in x.ports.items()},
                                  held=x.held)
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
        self.held_data = {}
        try:
            sl = self.stmts(orig)
        finally:
            self.slice, self.state = False, {}
        for x in self.xs.values():
            if x.name in self.held_data:        # held: data unguarded (see pre)
                body.append(_assign(self.port(x, "data"), self.held_data[x.name]))
        if b.reset_body:
            sl = [ir.StmtIf(test=_not(ir.ExprInReset(reset=b.reset)), body=sl, orelse=[])]
            if "4d" in self.fixes:
                # fix 4d: a local the step sets only under !reset holds its
                # value in reset, a latch (comb loop) in synthesis; give it 0 first
                body += _local_defaults(sl)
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
        xs[x.name] = Xing(x.name, x.dir, w, x.depth, dict(x.ports), held=x.held)
    return lower_runs(t, xs, opts, type_m=type_m, pins=pins)


def _await_call(s) -> Optional[Tuple[str, str, list]]:
    """``(port, method, args)`` of a statement ``await port.method(args)``
    through an API port (``ExprHierarchical([port])``), else None."""
    e = s.expr if isinstance(s, ir.StmtExpr) else None
    c = e.value if isinstance(e, ir.ExprAwait) else None
    f = c.func if isinstance(c, ir.ExprCall) else None
    if isinstance(f, ir.ExprAttribute) and isinstance(f.value, ir.ExprHierarchical) \
            and len(f.value.elements) == 1:
        return f.value.elements[0].name, f.attr, list(c.args)
    return None


def _walk_stmts(body: List[ir.Stmt], fn) -> List[ir.Stmt]:
    """``body`` with each statement ``s`` replaced by the list ``fn(s)``
    (None: kept, its nested statement lists walked)."""
    out: List[ir.Stmt] = []
    for s in body:
        r = fn(s)
        if r is not None:
            out.extend(r)
            continue
        if isinstance(s, ir.Base) and dc.is_dataclass(s):
            for f in dc.fields(s):
                v = getattr(s, f.name)
                if isinstance(v, list) and v and all(isinstance(x, ir.Stmt) for x in v):
                    setattr(s, f.name, _walk_stmts(v, fn))
                elif isinstance(v, list) and any(isinstance(x, ir.Base) and not isinstance(
                        x, ir.Stmt) and hasattr(x, "body") for x in v):
                    for x in v:   # if/case arms
                        if isinstance(getattr(x, "body", None), list):
                            x.body = _walk_stmts(x.body, fn)
        out.append(s)
    return out


def _map_expr(x, fn):
    """``x`` (an IR node or list, in place) with each expression ``e``
    replaced by ``fn(e)`` where that is not None."""
    if isinstance(x, list):
        return [_map_expr(v, fn) for v in x]
    if isinstance(x, ir.Expr):
        r = fn(x)
        if r is not None:
            return r
    if isinstance(x, ir.Base) and dc.is_dataclass(x) and not isinstance(x, ir.DataType):
        for f in dc.fields(x):
            setattr(x, f.name, _map_expr(getattr(x, f.name), fn))
    return x


def _inline_api_calls(type_m) -> Dict[str, Dict[Tuple[str, str], Tuple[str, List[str]]]]:
    """P6 (run-lowering-plan.md): in each component's ``api_connections``,
    a port ``[f, p]`` of a child whose ``lower`` task block calls ``p.m(...)``,
    bound to export ``[g, e]`` of a child that implements ``m`` as a task
    block: the call is replaced by ``m``'s body (arguments substituted,
    locals renamed ``<p>__<m>__<local>``), and each of ``m``'s crossings
    ``x`` by a new std put (to_sync) or get (from_sync) port ``<p>__<x>`` of
    ``f``'s type (lowered to pins, P5). A body that touches another field of
    ``g``, returns, or writes an input argument is ``FW-E-RUN-INLINE``.
    Returns, per parent type, ``{(f, p): (g, [crossings x])}``: the parent
    joins ``f``'s ``<p>__<x>_*`` pins to ``g``'s crossing ports ``<x>_*``."""
    from .struct_flatten import subst_type
    done: Dict[Tuple[str, str], str] = {}     # (caller type, port) -> callee type
    xnames: Dict[Tuple[str, str], List[str]] = {}   # (caller type, port) -> crossings
    joins: Dict[str, Dict[Tuple[str, str], Tuple[str, List[str]]]] = {}
    for pk, t in list(type_m.items()):
        if not isinstance(t, ir.DataTypeComponent) or not getattr(t, "api_connections", None):
            continue
        fields = {f.name: f for f in t.fields}
        for c in t.api_connections:
            src = [getattr(x, "name", x) for x in c.src]
            dst = [getattr(x, "name", x) for x in c.dst]
            if len(src) != 2 or len(dst) != 2 or src[0] not in fields or dst[0] not in fields:
                continue
            fk = _component(type_m, fields[src[0]].datatype)
            gk = _component(type_m, fields[dst[0]].datatype)
            if fk is None or gk is None:
                continue
            ft, gt = type_m[fk], type_m[gk]
            port = src[1]
            runs = [b for b in ft.proc_blocks if b.kind == ir.ProcKind.TASK and b.lower]
            ep = next((e for e in gt.api_endpoints or [] if e.name == dst[1]), None)
            if not runs or ep is None or ep.kind != "export" or list(ep.imp or []):
                continue
            calls = {m for b in runs for pc in b.port_calls
                     if list(pc.path) == [port] for m in [pc.method]}
            if not calls:
                continue
            if done.get((fk, port), gk) != gk:
                raise SyncXingLowerError(
                    "FW-E-RUN-INLINE", f"in '{t.name}': '{fk}' port '{port}' is bound to "
                    f"'{gk}' here and to '{done[(fk, port)]}' elsewhere: one type cannot "
                    f"inline both")
            if (fk, port) in done:
                joins.setdefault(pk, {})[(src[0], port)] = (dst[0], xnames[(fk, port)])
                continue
            done[(fk, port)] = gk
            tasks = {b.name: b for b in gt.proc_blocks if b.kind == ir.ProcKind.TASK}
            for m in calls:
                if m not in tasks:
                    raise SyncXingLowerError(
                        "FW-E-RUN-INLINE", f"in '{t.name}': '{fk}'s run() calls '{port}.{m}()', "
                        f"bound to '{gk}', which has no task code for '{m}' to inline")
            new_eps: Dict[str, ir.ApiEndpoint] = {}
            new_calls: List[ir.PortCall] = []

            def xing_port(i: int, where: str) -> ir.Expr:
                f = gt.fields[i]
                if not isinstance(f.datatype, ir.DataTypeSyncXing) \
                        or f.datatype.direction == ir.SyncXingDir.NOTIFY:
                    raise SyncXingLowerError(
                        "FW-E-RUN-INLINE", f"in '{t.name}': {where} touches field '{f.name}' of "
                        f"'{gk}' (only its to_sync/from_sync crossings are inlined)")
                n = f"{port}__{f.name}"
                if n not in new_eps:
                    put = f.datatype.direction == ir.SyncXingDir.TO_SYNC
                    # "slot": the callee's from_sync has a depth-1 slot, and
                    # its sync code reads ready() as "the slot is empty"
                    # (wb_initiator starts a cycle on it), not "a get waits"
                    ps = {"T": subst_type(copy.deepcopy(f.datatype.element_type),
                                          fields[dst[0]].inst_params or None, type_m)}
                    if not put:
                        ps["slot"] = 1
                    new_eps[n] = ir.ApiEndpoint(
                        name=n, kind="port", api="fw_put_if" if put else "fw_get_if",
                        api_params=ps, api_scope="fw_hdl_std_pkg", imp=[])
                    new_calls.append(ir.PortCall(path=[n], method="put" if put else "get"))
                return _path(n)

            def inline(s):
                a = _await_call(s)
                if a is None or a[0] != port:
                    return None
                _, m, args = a
                cb = tasks[m]
                where = f"'{gk}.{m}' (inlined for '{fk}.{port}')"
                if len(args) != len(cb.args):
                    raise SyncXingLowerError(
                        "FW-E-RUN-INLINE", f"in '{t.name}': {where}: {len(args)} arguments "
                        f"for {len(cb.args)}")
                sub = {fa.arg: v for fa, v in zip(cb.args, args)}
                ins = {fa.arg for fa in cb.args
                       if fa.direction != ir.SignalDirection.OUTPUT}
                body = copy.deepcopy(cb.body)

                def check(s2):
                    if isinstance(s2, ir.StmtReturn):
                        raise SyncXingLowerError(
                            "FW-E-RUN-INLINE", f"in '{t.name}': {where} returns early")
                    for tg in (getattr(s2, "targets", None) or [getattr(s2, "target", None)]):
                        if isinstance(tg, ir.ExprRefLocal) and tg.name in ins:
                            raise SyncXingLowerError(
                                "FW-E-RUN-INLINE", f"in '{t.name}': {where} writes its "
                                f"input '{tg.name}'")
                    return None
                body = _walk_stmts(body, check)

                def rewrite(e):
                    if isinstance(e, ir.ExprRefLocal):
                        if e.name in sub:
                            return copy.deepcopy(sub[e.name])
                        return dc.replace(e, name=f"{port}__{m}__{e.name}")
                    if isinstance(e, ir.ExprRefField) and isinstance(e.base, ir.TypeExprRefSelf):
                        return xing_port(e.index, where)
                    return None
                return _map_expr(body, rewrite)

            for b in runs:
                b.body = _walk_stmts(b.body, inline)
                b.port_calls = [pc for pc in b.port_calls
                                if list(pc.path) != [port]] + new_calls
            ft.api_endpoints = list(ft.api_endpoints or []) + list(new_eps.values())
            xnames[(fk, port)] = [n[len(port) + 2:] for n in new_eps]
            joins.setdefault(pk, {})[(src[0], port)] = (dst[0], xnames[(fk, port)])
    return joins


def _channel_ends(t: ir.DataTypeComponent) -> List[Tuple[Tuple[str, str], Tuple[str, str]]]:
    """The engine-to-engine channels ``t`` states (``ApiConnection`` of kind
    ``channel``): ((instance, put port), (instance, get port)) of each. An
    unknown instance and a port in two channels are errors."""
    insts = {f.name for f in t.fields if not isinstance(f, ir.FieldInOut)}
    out, seen = [], set()
    for c in t.api_connections:
        if c.kind != "channel":
            continue
        ends = [tuple(getattr(x, "name", x) for x in e) for e in (c.src, c.dst)]
        for e in ends:
            if len(e) != 2 or e[0] not in insts:
                raise SyncXingLowerError(
                    "FW-E-EMIT-CHANNEL", f"in '{t.name}': channel end '{'.'.join(e)}' is not "
                    f"a port of an instance")
            if e in seen:
                raise SyncXingLowerError(
                    "FW-E-EMIT-CHANNEL", f"in '{t.name}': port '{'.'.join(e)}' is in two "
                    f"channels, or twice in one")
            seen.add(e)
        out.append((ends[0], ends[1]))
    return out


def _same_type(a, b) -> bool:
    """Equal data types, source locations and documentation aside."""
    if type(a) is not type(b):
        return False
    if dc.is_dataclass(a):
        return all(_same_type(getattr(a, f.name), getattr(b, f.name)) for f in dc.fields(a)
                   if f.name not in ("loc", "doc", "doc_trailing", "provenance", "py_type"))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same_type, a, b))
    return a == b


def _check_channel(t: ir.DataTypeComponent, src, dst, meet) -> None:
    """Both ends of a channel became pins that fit: valid and data driven by
    ``src``, ready by ``dst``, one data type. ``meet``: (instance, pin) ->
    the child's port, for the pins on channel nets."""
    what = f"in '{t.name}': channel '{'.'.join(src)}' to '{'.'.join(dst)}'"
    for role in ("valid", "ready", "data"):
        ps = []
        for (inst, port), drives in ((src, role != "ready"), (dst, role == "ready")):
            p = meet.get((inst, f"{port}_{role}"))
            if p is None:
                raise SyncXingLowerError(
                    "FW-E-EMIT-CHANNEL", f"{what}: '{inst}.{port}' has no {role} pin: only a "
                    f"std get/put port that a lowered run() uses becomes pins")
            if bool(p.is_out) != drives:
                raise SyncXingLowerError(
                    "FW-E-EMIT-CHANNEL", f"{what}: '{inst}.{port}' is the wrong way round: a "
                    f"channel goes from a put port to a get port")
            ps.append(p)
        if not _same_type(ps[0].datatype, ps[1].datatype):
            raise SyncXingLowerError(
                "FW-E-EMIT-CHANNEL", f"{what}: the two ports carry different item types")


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
    joins = _inline_api_calls(type_m)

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
            lw = _Lower(t, run_opts.q3_fix if run_opts is not None else frozenset())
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
        # P6: an inlined port's pins and its export's crossing ports meet on
        # nets here (not lifted): child -> {its port name: net name}
        nets: Dict[str, Dict[str, str]] = {}
        dropped: set = set()                 # (child, crossing): record not lifted
        for (fn, port), (gn, xs) in joins.get(key, {}).items():
            for x in xs:
                dropped.add((gn, x))
                for role in ("valid", "ready", "data", "wait"):
                    n = f"{fn}_{port}__{x}_{role}"
                    if role != "wait":
                        nets.setdefault(fn, {})[f"{port}__{x}_{role}"] = n
                    nets.setdefault(gn, {})[f"{x}_{role}"] = n
        # an engine-to-engine channel: both ends' pins meet on one net here
        chans = _channel_ends(t)
        chan_pins: set = set()
        meet: Dict[Tuple[str, str], ir.FieldInOut] = {}
        for src, dst in chans:
            for role in ("valid", "ready", "data"):
                for inst, port in (src, dst):
                    nets.setdefault(inst, {})[f"{port}_{role}"] = f"{src[0]}_{src[1]}_{role}"
                    chan_pins.add((inst, f"{port}_{role}"))
        made: Dict[str, ir.Field] = {}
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
                if c.kind == "channel":      # port to port: both ends are pins
                    continue
                src = [getattr(x, "name", x) for x in c.src]
                if len(src) == 2 and src[0] == f.name and src[1] in pinned.get(ck, ()):
                    raise SyncXingLowerError(
                        "FW-E-EMIT-RUN", f"in '{t.name}': port '{f.name}.{src[1]}' is bound, "
                        f"but {ck}'s lowered run() calls through it: only an unbound std "
                        f"get/put port lowers (to pins); a call into the bound export is "
                        f"not lowered yet (run-lowering-plan.md P6)")
            for r in (xrecs[ck] if visit(ck) else []):
                if (f.name, r.path[0]) in dropped and len(r.path) == 1:
                    continue
                recs.append(ir.SyncXingRecord(
                    path=[f.name] + list(r.path), direction=r.direction,
                    element_type=subst_type(copy.deepcopy(r.element_type),
                                            f.inst_params or None, type_m),
                    depth=r.depth, ports={k: f"{f.name}_{v}" for k, v in r.ports.items()}))
            for p in visit(ck):
                n = nets.get(f.name, {}).get(p.name)
                if n is not None:
                    if (f.name, p.name) in chan_pins:
                        meet[f.name, p.name] = ir.FieldInOut(
                            name=p.name, is_out=p.is_out, datatype=subst_type(
                                copy.deepcopy(p.datatype), f.inst_params or None, type_m))
                    if n not in made:
                        if n in names:
                            raise SyncXingLowerError(
                                "FW-E-XING-LOWER", f"in '{t.name}': the net '{n}' joining two "
                                f"API ports has the name of another field")
                        names.add(n)
                        made[n] = ir.Field(name=n, datatype=subst_type(
                            copy.deepcopy(p.datatype), f.inst_params or None, type_m))
                        t.fields.append(made[n])
                    t.bind_map.append(ir.Bind(
                        lhs=ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=f.name),
                                                          ir.ExprHierarchicalElem(name=p.name)]),
                        rhs=ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=n)])))
                    continue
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
        for src, dst in chans:
            _check_channel(t, src, dst, meet)
        xports[key] = own
        xrecs[key] = recs
        t.sync_xings = recs
        return own

    for key in list(type_m):
        visit(key)
