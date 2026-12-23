"""Zuspec core IR task code -> process IR: a component's ``run()`` as a
:class:`~zuspec.synth.proc.ir.Design` that the as-written engine and
:func:`~zuspec.synth.proc.lower.lower` turn into a netlist (fw-hdl
``docs/design/run-lowering-plan.md`` P2; the reverse of :mod:`.to_core`).

The input is a ``ProcKind.TASK`` block after the crossing lowering
(``passes.sync_xing_lower``): a crossing ``x`` is named by its path
(``ExprHierarchical([x])``) and lowered to ready/valid port fields of the
component, whose step side the component's own ``step``/``comb`` blocks
drive. The task is the far side of those ports, so the design holds what
std's ``fw_to_sync_ep``/``fw_from_sync_ep`` would: the crossing's queue.

Timing (the one mapping that makes the netlist the class model edge for
edge, processes.md T1-T3, X3-X6, R1): the cycle that ends at edge *k* runs
the task code that the class model runs *at* edge *k* (after its release).
That code sees the crossings after edge *k*'s update, so a cycle reads the
step side's handshake outputs, which the step decides before its edge
(combinational: ``x_valid``/``x_data`` of a give, ``x_ready`` of a take),
and applies them to the queue first; what it writes is registered at edge
*k*, as task code's writes are seen from edge *k* on (X3). Every edge in the
design is an ``Await(None)`` followed by that update (``_edge``), so the
update runs once per cycle; a wait for a condition is a loop over edges.

- **Vars.** A component field the task reads and no other block writes is
  an input (``kind="in"``) named after the field; one the task writes is a
  register named after the field (``fields``). Locals, the queues and the
  wait flags are registers named ``<task>_<name>`` (``internal``). The
  crossing ports the step side drives are inputs named after their fields;
  the ones the task side drives are nets in ``Design.assigns``
  (``drives``).
- **A ``fw_from_sync`` x (depth 1)**: queue ``qv``/``qd``, flag ``w`` (a
  ``get`` waits). Update: ``if (x_valid && !qv) {qv = 1; qd = x_data}``.
  ``x_ready = !qv`` (room), ``x_wait = w && !qv``. ``x.get(t)``:
  ``while (!qv) {w = 1; edge}  t = qd; qv = 0; w = 0`` - an item queued or
  given at this edge is taken in the same cycle, so the code after a
  ``get`` shares its cycle.
- **A ``fw_to_sync`` y (depth 1)**: queue ``qv``/``qd``. Update: ``if
  (y_ready && qv) qv = 0``. ``y_valid = qv``, ``y_data = qd``. ``y.put(v)``:
  ``qv = 1; qd = v; do edge while (qv)`` - it returns at the edge where its
  item is taken, so a ``put`` costs at least one edge. (No wait for room
  first: the task is the only putter, so the queue is empty at a put.)
- **An API port on pins** (std's ``fw_get_if``/``fw_put_if``, P5): the same
  timing with std's pin endpoint as the step side. A get port has no queue
  (``ready`` = ``w``; the item is taken from the pins at the first edge with
  ``valid`` after the get is reached: the queue form's queue is empty at
  every edge). A put port with one put whose item, traced back through the
  assignments before it, reads only registers that hold while it waits has
  no item register: ``data`` is that term (``_forward_puts``), observed only
  at the wait's await (``Await.observe``).
- ``fw_clock_domain::tick(this, n)``: *n* edges (a constant), or a counted
  loop of edges. ``wait_reset_done(this)``: nothing (a lowered ``run()``
  starts after reset, R1).
- ``for`` over ``range(a, b, k)`` (zuspec-fe-sv's form of a counted SV
  ``for``): a loop whose body doesn't wait is kept with its trip count
  (``Loop.trip``) for the engine (as written: unrolled into one cycle); one
  that waits is a loop over cycles, its index a register (narrowed to the
  bits its values need). One whose last statement waits only for some
  index values, every *n* passes but the last (``if (i != 15) tick``),
  is a loop over cycles of *n* copies of the body (``_segmented``): the
  lowering needs a wait on every way round a loop. ``while`` loops must
  wait. In a loop over cycles the index's step goes ahead of the body's
  trailing wait (``_step_ahead``) and a constant start ahead of a wait
  before the loop (``_hoist_inits``), and values computed from the index
  alone, narrower than it, are registers set with it (``_shadow_indices``):
  a cycle reads them from flops (fw-des ppa-plan Q3).
- Expressions follow SV's sizing (context-determined widths and
  signedness, IEEE 1800 §11.6-11.8): the front end drops implicit
  conversions, so they are recomputed here. A package function
  (``DataTypeComponent.proc_funcs``) is inlined, evaluated symbolically
  (its loops unrolled); a table (``proc_consts``) is a constant, read
  through a mux at a run-time index (a table on the index's bits when the
  index is computed from at most ``_NARROW_INDEX`` bits).

What is outside the subset raises :class:`FromCoreError` naming the
construct (``FW-E-EMIT-RUN``): a read of a field that a step or comb block
writes (D1: the class model's task code would see it after the edge), a
field both write, a crossing of depth > 1, ``try_get``/``try_put``, a call
through an API port, ``fork``, ``return``, a ``while`` loop that doesn't
wait, ``/`` or ``%`` by something other than a constant power of two, a type
that isn't an integral vector.
"""
from __future__ import annotations

import dataclasses as dc
import re
from typing import Callable, Dict, List, Optional, Set, Tuple

import zuspec.ir.core as ir

from . import ir as P
from . import term as T
from zuspec.ir.core import expr as _expr

# ?: comes as either IR class of that name (zuspec-fe-sv expr_mapper builds
# zuspec.ir.core.expr.ExprIfExp; the package root exports expr_phase2's).
_IFEXP = (ir.ExprIfExp, _expr.ExprIfExp)


class FromCoreError(Exception):
    def __init__(self, msg: str, code: str = "FW-E-EMIT-RUN"):
        super().__init__(f"{code}: {msg}")
        self.code = code
        self.msg = msg


@dc.dataclass
class Xing:
    """A crossing the task uses, as the crossing lowering left it: its
    ports, by role, as indices of the component's fields."""
    name: str
    dir: ir.SyncXingDir
    w: int
    depth: int = 1
    ports: Dict[str, int] = dc.field(default_factory=dict)
    # an API port lowered to pins (P5): no ports yet, the item's type
    pins: bool = False
    dtype: Optional[ir.DataType] = None
    # a get port that stands for an inlined callee's from_sync (P6): it keeps
    # the crossing's depth-1 slot, ready = the slot is empty
    slot: bool = False
    # a fw_from_sync_held (held-crossing.md): no queue and no local copy;
    # the get's local reads the data port in place while the window is
    # open (get to done(), or to the next get), shown on port ``busy``
    held: bool = False


@dc.dataclass
class Pin:
    """A pin of the component that a lowered API port adds (P5): the design
    var of the same name drives it (``out``) or reads it."""
    name: str
    port: str                       # the API port it lowers
    role: str                       # valid, ready, data
    w: int
    out: bool
    dtype: Optional[ir.DataType] = None   # the data pin's item type (else a bit)


@dc.dataclass
class TaskDesign:
    design: P.Design
    # var name -> component field index, for every field var
    fields: Dict[str, int] = dc.field(default_factory=dict)
    # component field indices the task writes (registers)
    written: Set[int] = dc.field(default_factory=set)
    # crossing port field index -> the net (an assign) that drives it
    drives: Dict[int, str] = dc.field(default_factory=dict)
    # the task's own registers (locals, queues, flags): reset at reset, as
    # the process restarts (D2); fields are not
    internal: Set[str] = dc.field(default_factory=set)
    # pins of the API ports lowered (P5), for the component's ports
    pins: List[Pin] = dc.field(default_factory=list)


def _cint(t: T.Term, signed: bool) -> Optional[int]:
    """Constant term ``t``'s value as an int (None: not constant)."""
    if not t.is_const:
        return None
    return t.val - (1 << t.w) if signed and (t.val >> (t.w - 1)) & 1 else t.val


def _int_type(dt, what: str) -> Tuple[int, bool]:
    if isinstance(dt, ir.DataTypeInt) and dt.bits > 0:
        return dt.bits, bool(dt.signed)
    raise FromCoreError(f"{what}: type {type(dt).__name__} is not lowered yet "
                        "(only integral vectors and packed structs)")


class Types:
    """Type lookup for the task: integral vectors and packed structs (by
    ``DataTypeRef`` into ``type_m``; a struct is an unsigned vector of its
    packed width, its first field the most significant)."""

    def __init__(self, type_m: Optional[Dict[str, ir.DataType]] = None):
        self.m = dict(type_m or {})

    def resolve(self, dt):
        if isinstance(dt, ir.DataTypeRef):
            t = self.m.get(dt.ref_name)
            if t is None:
                # an unqualified name (an API's T): the one type of that name
                cs = [v for k, v in self.m.items() if k.split("::")[-1] == dt.ref_name]
                t = cs[0] if len(cs) == 1 else None
            return t
        return dt

    def name(self, dt) -> Optional[str]:
        """The ``type_m`` key of a struct ``dt`` refers to."""
        t = self.resolve(dt)
        for k, v in self.m.items():
            if v is t:
                return k
        return None

    def struct(self, dt) -> Optional[ir.DataTypeStruct]:
        t = self.resolve(dt)
        if isinstance(t, ir.DataTypeStruct) and not isinstance(t, ir.DataTypeComponent):
            return t
        return None

    def bits(self, dt, what: str) -> Tuple[int, bool]:
        st = self.struct(dt)
        if st is None:
            t = self.resolve(dt)
            return _int_type(t if t is not None else dt, what)
        if not st.packed:
            raise FromCoreError(f"{what}: an unpacked struct is not lowered to RTL")
        return sum(self.bits(f.datatype, f"{what}.{f.name}")[0] for f in st.fields), False

    def field(self, dt, attr: str, what: str):
        """Field ``attr`` of struct ``dt``: (lsb, width, signed, its type)."""
        st = self.struct(dt)
        if st is None:
            raise FromCoreError(f"{what}: '.{attr}' of a value that is not a struct")
        lo = 0
        for f in reversed(st.fields):
            w, sg = self.bits(f.datatype, f"{what}.{f.name}")
            if f.name == attr:
                return lo, w, sg, f.datatype
            lo += w
        raise FromCoreError(f"{what}: the struct has no field '{attr}'")


# ===================================================================== exprs
@dc.dataclass
class Val:
    """A value: its term (self-determined width) and signedness."""
    t: T.Term
    s: bool

    @property
    def w(self) -> int:
        return self.t.w


# fw-des ppa-plan Q3's point fixes (fw-des syn/results-q3.md), each on by
# default; task_design(fixes=) turns them off one at a time:
#   1a  the loop index's step ahead of the trailing wait (_step_ahead)
#   1b  a table read on a few bits' arithmetic folded into a table (_table_read)
#   2   no queue on a pin get port; a put's item forwarded (_forward_puts)
#   3a  a loop index's constant start ahead of a wait (_hoist_inits)
#   3b  narrow values of a loop index in registers (_shadow_indices)
#   3c  hold where unread (proc.lower's hold_free; run_lower passes it)
Q3_FIXES = frozenset({"1a", "1b", "2", "3a", "3b", "3c"})
# the fixes run_lower turns on by default (fw-des plan G1): 1a, 1b and 3a
# are retired, done by general passes instead (1a/3a: proc.retime_iv; 1b:
# opt narrow_tables); 2 and 3b stay. 3c is back on (fw-des D1.5.2): opt
# hold_unread + merge_arms give its area but not its Fmax on rpc1
Q3_FIXES_DEFAULT = frozenset({"2", "3b", "3c"})
# fixes of fw-wb-dma batch 4 (ppa-closure-plan S2), off unless asked for:
#   4a  a from_sync get's target local is the queue item register (_held):
#       the queue loads only while a get waits, so the item holds between
#       gets; no copy of it in the task
#   4b  fix 2 on a pin put port with several put sites (_forward_puts): a
#       site register picks the forwarded item; no item register
#   4c  a get port's queue (from_sync, slot) loads at the edge (nonblocking):
#       the code after a get reads the registered item, no same-cycle path
#       from the producer's pins into the task; a get costs one more cycle
#       when it waits for its item
#   4d  a step's crossing block (sync_xing_lower) sets its locals to 0 ahead
#       of its !reset guard, so they are not latches (comb loops)
#   4e  a register whose reset value is never read has no reset (proc.lower's
#       noreset_unread; run_lower passes it): a plain flop with an enable
#   4f  an inlined request/response pair (reqs.put(q); rsps.get(r), as in
#       wb_initiator's access(); _fused) is one wait: the put raises rsps'
#       ready and does not wait itself, the get waits for the response and
#       takes it from the pins; rsps has no slot (qv/qd). The request is
#       taken at or before the response's edge (the initiator answers a
#       request it has taken)
#   4g  a put on a pin port after, past only assignments, a get on a pin
#       port, or an ``if`` (no else) whose arm is a get and assignments
#       (_join_sites), is one wait on both: per site a flag j; the get's
#       ready is j & guard & the put's ready, the put's valid j & (!guard |
#       the get's valid), its data the item traced back to the get's data
#       pin. The item goes through in the cycle it is taken (zero latency
#       between the calls; fw-verilog-axi docs/run-comb-handshake.md).
#       Other gets and puts on those ports are lowered as before
B4_FIXES = frozenset({"4a", "4b", "4c", "4d", "4e", "4f", "4g"})
# fixes of fw-verilog-axi batch 7 (LI-lowering T7, low area), off unless asked:
#   5a  fix 2 on a get port with a slot (a callee's fw_from_sync inlined
#       through a port, sync_xing_lower: an in-core channel's get): no queue
#       (qv/qd), ready = w (a get waits), not "the slot is empty". The
#       channel's own slot is then the link's only register. Only for a
#       callee whose sync side hands over at valid && ready and does not
#       start work on ready alone (k4_chan yes; wb_initiator no)
B7_FIXES = frozenset({"5a"})
# moves of fw-hdl-gpform batch 9 (refinement loop), off unless asked:
#   9a  the first cycle out of reset is the loop's cycle (LowerOptions.
#       reset_prefix): assignments right after the initial await that give a
#       register its reset value (a G-form's state decls and reset branch
#       before its forever) are dropped, and the initial state's registers
#       are not read as their reset constants. Else the start is a state of
#       its own and every loop-carried read is ``state ? r : init``, a mux
#       on each such path (the axi_dma wr_eng worst path, 9.1b)
B9_FIXES = frozenset({"9a"})
# moves of fw-hdl-gpform batch 10 (area), off unless asked:
#   10c FIFO data slots (``<port>_m<i>``, origin "FIFO entry") have no reset
#       (LowerOptions.noreset_slots; Reg.noreset): a slot is read only while
#       its FIFO's valid/pointers, which keep theirs, say it is full. A
#       reset in the slot's always_ff stops yosys mapping it to enable flops
#       (sky130 edfxtp); 10.1 measured 34 of 34 rd_data r_m0 bits mapped
#       without it, 0 with it
#   10s ``a - b`` with ``b`` a selection that has ``a`` as an arm becomes a
#       selection of differences (LowerOptions.sub_select; proc.subsel): the
#       axi_dma ``left - burst_of(addr, left)`` subtract leaves the worst path
B10_FIXES = frozenset({"10c", "10s"})
# batch 11 (period), off unless asked:
#   11a ``a + b`` with ``b`` a small selection becomes a selection of sums
#       (LowerOptions.add_select; proc.subsel): axi_dma ``addr + burst_of(..)``
B11_FIXES = frozenset({"11a"})
# batch 13 (fmax), off unless asked:
#   13c a down counter compared with zero gets one ``chunk == 0`` flag
#       register per 4-bit chunk (LowerOptions.chunk_counters; proc.chunkcnt):
#       the decrement borrows and ``== 0`` read the flags, not a carry chain
#   13a ``x + y`` / ``x - y`` / ``x < y`` with ``y`` bounded by a range
#       analysis below 2^k: k-bit operation plus a +-1 / zero test on the
#       high part (LowerOptions.range_split; proc.rangesplit): axi_dma
#       ``left - bq``, ``addr + bq``, ``left < b`` (burst size <= MAXB)
#   13s after 13a: ``r == 0`` of a register whose split high part is
#       decremented reads flag registers (low part, 4-bit high chunks)
#       (LowerOptions.chunk_split; proc.chunkcnt): axi_dma ``left - q_b``
B13_FIXES = frozenset({"13c", "13a", "13s"})
# batch 16 (datapath), off unless asked:
#   16c a counter compared with zero gets one registered ``r != 0`` flag
#       (LowerOptions.nz_flag; proc.chunkcnt.nz_flags): the AND of 13s chunk
#       flags leaves the axi_dma issue enable (hand design's ``left_nz``)
B16_FIXES = frozenset({"16c"})
#   17a counts with a declared relation to the other counts of their stream
#       are dropped, each only if proved (LowerOptions.count_rel;
#       proc.countrel_decl.DECLS, proc.countrel; fw-hdl-gpform 17.2b)
#   17b a precomputed action's ``(b + c - 1) >> S`` of a local ``b`` set by a
#       min-returning function becomes the min of the shifted terms, each
#       rewrite proved (LowerOptions.beat_len; passes.beatlen): axi_dma AR/AW
#       length in beats (fw-hdl-gpform 17.4b; hand form glib17 ``len_of``)
B17_FIXES = frozenset({"17a", "17b"})
KNOWN_FIXES = Q3_FIXES | B4_FIXES | B7_FIXES | B9_FIXES | B10_FIXES | B11_FIXES | B13_FIXES | B16_FIXES \
    | B17_FIXES

_ARITH = {ir.BinOp.Add, ir.BinOp.Sub, ir.BinOp.Mult, ir.BinOp.BitAnd, ir.BinOp.BitOr,
          ir.BinOp.BitXor}
_DIV = {ir.BinOp.Div, ir.BinOp.Mod, ir.BinOp.FloorDiv}
_SHIFT = {ir.BinOp.LShift, ir.BinOp.RShift, ir.BinOp.ARShift}
_CMPB = {ir.BinOp.Eq: "eq", ir.BinOp.NotEq: "ne", ir.BinOp.Lt: "lt", ir.BinOp.LtE: "le",
         ir.BinOp.Gt: "gt", ir.BinOp.GtE: "ge", ir.BinOp.CaseEq: "eq",
         ir.BinOp.CaseNotEq: "ne"}
_CMPC = {ir.CmpOp.Eq: "eq", ir.CmpOp.NotEq: "ne", ir.CmpOp.Lt: "lt", ir.CmpOp.LtE: "le",
         ir.CmpOp.Gt: "gt", ir.CmpOp.GtE: "ge", ir.CmpOp.CaseEq: "eq",
         ir.CmpOp.CaseNotEq: "ne"}
_AUG = {ir.AugOp.Add: ir.BinOp.Add, ir.AugOp.Sub: ir.BinOp.Sub, ir.AugOp.Mult: ir.BinOp.Mult,
        ir.AugOp.LShift: ir.BinOp.LShift, ir.AugOp.RShift: ir.BinOp.RShift,
        ir.AugOp.BitAnd: ir.BinOp.BitAnd, ir.AugOp.BitOr: ir.BinOp.BitOr,
        ir.AugOp.BitXor: ir.BinOp.BitXor}


def _cmp(op: str, a: T.Term, b: T.Term, s: bool) -> T.Term:
    if op == "eq":
        return T.eq(a, b)
    if op == "ne":
        return T.ne(a, b)
    lt, le = (T.slt, T.sle) if s else (T.ult, T.ule)
    return {"lt": lambda: lt(a, b), "le": lambda: le(a, b), "gt": lambda: lt(b, a),
            "ge": lambda: le(b, a)}[op]()


class Exprs:
    """Core expressions -> terms, with SV sizing. ``lookup(name)`` gives a
    local's (or a function argument's) current value; ``field(i)`` a
    component field's."""

    def __init__(self, comp: ir.DataTypeComponent, lookup: Callable[[str], Optional[Val]],
                 field: Callable[[int], Val], where: str, types: Optional[Types] = None,
                 ltype: Optional[Callable[[str], object]] = None):
        self.comp = comp
        self.lookup = lookup
        self.field = field
        self.where = where
        self.ty = types or Types()
        self.ltype = ltype or (lambda n: None)     # a local's declared type
        self.funcs = {f.name: f for f in getattr(comp, "proc_funcs", None) or []}
        self.consts = {c.name: c for c in getattr(comp, "proc_consts", None) or []}
        self.depth = 0
        self.fold_tables = True                    # Q3 fix 1b
        # a channel status call (has/item/room of a G-form action) -> its
        # value, else None (_Task._nb_val)
        self.port_call: Optional[Callable[[ir.ExprCall], Optional[Val]]] = None

    def err(self, what: str):
        return FromCoreError(f"{self.where}: {what} is not lowered to RTL")

    def dtype(self, e):
        """The declared type of a local, a field or a struct member (for
        ``.field`` access), else None."""
        if isinstance(e, ir.ExprRefLocal):
            return self.ltype(e.name)
        if isinstance(e, ir.ExprRefField) and isinstance(e.base, ir.TypeExprRefSelf):
            return self.comp.fields[e.index].datatype
        if isinstance(e, ir.ExprAttribute):
            bt = self.dtype(e.value)
            if bt is None:
                return None
            return self.ty.field(bt, e.attr, self.where)[3]
        return None

    def member(self, e: ir.ExprAttribute) -> Tuple[int, int, bool]:
        """``x.f`` of a struct: (lsb, width, signed) in ``x``."""
        bt = self.dtype(e.value)
        if bt is None:
            raise self.err(f"'.{e.attr}' of a value whose type is not known")
        lo, w, sg, _ = self.ty.field(bt, e.attr, self.where)
        return lo, w, sg

    # -- sizes -------------------------------------------------------------
    def size(self, e) -> Tuple[int, bool]:
        """The self-determined width and signedness of ``e``."""
        if isinstance(e, ir.ExprConstant):
            v = e.value
            if isinstance(v, bool):
                return (e.width or 1), False
            if not isinstance(v, int):
                raise self.err(f"constant {v!r}")
            if e.width:
                return e.width, bool(e.signed)
            return 32, True if e.signed is None else bool(e.signed)
        if isinstance(e, ir.ExprBin):
            if e.op in _ARITH or e.op in _DIV:
                wl, sl = self.size(e.lhs)
                wr, sr = self.size(e.rhs)
                return max(wl, wr), sl and sr
            if e.op in _SHIFT:
                return self.size(e.lhs)
            if e.op in _CMPB or e.op in (ir.BinOp.And, ir.BinOp.Or):
                return 1, False
            raise self.err(f"operator {e.op.name}")
        if isinstance(e, ir.ExprUnary):
            if e.op in (ir.UnaryOp.Invert, ir.UnaryOp.USub, ir.UnaryOp.UAdd):
                return self.size(e.operand)
            return 1, False
        if isinstance(e, (ir.ExprBool, ir.ExprCompare)):
            return 1, False
        if isinstance(e, _IFEXP):
            wa, sa = self.size(e.body)
            wb, sb = self.size(e.orelse)
            return max(wa, wb), sa and sb
        if isinstance(e, ir.ExprConcat):
            return sum(self.size(v)[0] for v in e.values), False
        if isinstance(e, ir.ExprReplicate):
            return e.count * self.size(e.value)[0], False
        if isinstance(e, ir.ExprPartSelect):
            return e.width, False
        if isinstance(e, ir.ExprAttribute):
            _, w, sg = self.member(e)
            return w, sg
        if isinstance(e, ir.ExprSubscript):
            if isinstance(e.value, ir.ExprRefParam):
                c = self._table(e.value.name)
                return self.ty.bits(c.datatype, f"table {c.name}")
            if isinstance(e.slice, ir.ExprSlice):
                lo, hi = self._slice_bounds(e.slice)
                return hi - lo + 1, False
            return 1, False
        if isinstance(e, ir.ExprCast):
            tt = e.target_type
            if isinstance(tt, ir.DataTypeInt):
                if tt.bits <= 0:
                    raise self.err("a cast to an unsized type")
                return tt.bits, bool(tt.signed)
            raise self.err(f"a cast to {type(tt).__name__}")
        if isinstance(e, ir.ExprSigned):
            return self.size(e.value)[0], True
        if isinstance(e, (ir.ExprSext, ir.ExprZext)):
            return e.bits, isinstance(e, ir.ExprSext)
        if isinstance(e, ir.ExprCall):
            v = self.port_call(e) if self.port_call is not None else None
            if v is not None:
                return v.t.w, v.s
            f = self._func(e)
            return self.ty.bits(f.returns, f"function {f.name}")
        # leaves
        return (lambda v: (v.w, v.s))(self.leaf(e))

    def _slice_bounds(self, sl) -> Tuple[int, int]:
        lo = self.const_int(sl.lower) if sl.lower is not None else None
        hi = self.const_int(sl.upper) if sl.upper is not None else None
        if lo is None or hi is None:
            raise self.err("a part select with variable bounds")
        return min(lo, hi), max(lo, hi)

    def const_int(self, e) -> Optional[int]:
        """``e``'s value if it is constant here (folded), else None."""
        try:
            v = self.val(e)
        except FromCoreError:
            return None
        if not v.t.is_const:
            return None
        x = v.t.val
        return x - (1 << v.w) if v.s and (x >> (v.w - 1)) & 1 else x

    def _table(self, name: str):
        c = self.consts.get(name)
        if c is None:
            raise self.err(f"parameter '{name}' (not a table of the component)")
        return c

    def _func(self, e: ir.ExprCall):
        if isinstance(e.func, ir.ExprRefLocal) and e.func.name in self.funcs:
            return self.funcs[e.func.name]
        if isinstance(e.func, ir.ExprAttribute) and isinstance(e.func.value, ir.ExprHierarchical):
            p = ".".join(x.name for x in e.func.value.elements)
            raise self.err(f"the call '{p}.{e.func.attr}()' (a crossing or API port, here "
                           "only get/put of a crossing as a statement)")
        name = getattr(e.func, "name", getattr(e.func, "attr", "?"))
        raise self.err(f"the call '{name}()'")

    # -- values --------------------------------------------------------------
    def leaf(self, e) -> Val:
        if isinstance(e, _Expr):
            return Val(e.t, e.s)
        if isinstance(e, ir.ExprRefLocal):
            v = self.lookup(e.name)
            if v is None:
                raise self.err(f"'{e.name}' (not a local, a field or a table)")
            return v
        if isinstance(e, ir.ExprRefField) and isinstance(e.base, ir.TypeExprRefSelf):
            return self.field(e.index)
        if isinstance(e, ir.ExprInReset):
            raise self.err("in_reset() in task code")
        if isinstance(e, ir.ExprHierarchical):
            raise self.err(f"'{'.'.join(x.name for x in e.elements)}' as a value")
        if isinstance(e, ir.ExprRefParam):
            raise self.err(f"table '{e.name}' as a whole")
        raise self.err(f"expression {type(e).__name__}")

    def val(self, e) -> Val:
        w, s = self.size(e)
        return Val(self.ctx(e, w, s), s)

    def cond(self, e) -> T.Term:
        return T.bool_(self.val(e).t)

    def assign_value(self, e, w: int, dt=None) -> T.Term:
        """``e`` assigned to a ``w``-bit target: evaluated at the larger of
        its own width and ``w``, then truncated. ``dt``, the target's type,
        gives a struct literal (``'{a: x, ...}``) its fields."""
        if isinstance(e, ir.ExprStructLiteral):
            return self.struct_lit(e, dt, w)
        sw, ss = self.size(e)
        t = self.ctx(e, max(sw, w), ss)
        return T.slice_(t, 0, w) if t.w > w else t

    def struct_lit(self, e: ir.ExprStructLiteral, dt, w: int) -> T.Term:
        """A struct literal of type ``dt``: each field's value (named, else
        ``default``) assigned at the field's width, packed first field most
        significant."""
        st = self.ty.struct(dt) if dt is not None else None
        if st is None:
            raise self.err("a struct literal whose target is not a known packed struct")
        named = {f.name: f.value for f in e.fields}
        bad = [n for n in named if n not in {f.name for f in st.fields}]
        if bad:
            raise FromCoreError(f"{self.where}: struct literal: the struct has no field '{bad[0]}'")
        parts = []
        for f in st.fields:
            fw, _ = self.ty.bits(f.datatype, f"{self.where}: field {f.name}")
            v = named.get(f.name, e.default)
            if v is None:
                raise FromCoreError(f"{self.where}: struct literal: no value for field '{f.name}'")
            parts.append(self.assign_value(v, fw, f.datatype))
        t = T.concat(*parts) if len(parts) > 1 else parts[0]
        if t.w != w:
            t = T.slice_(t, 0, w) if t.w > w else T.zext(t, w)
        return t

    def _ext(self, v: Val, w: int, s: bool) -> T.Term:
        t = v.t
        if t.w >= w:
            return T.slice_(t, 0, w) if t.w > w else t
        return T.sext(t, w) if (s and v.s) else T.zext(t, w)

    def ctx(self, e, w: int, s: bool) -> T.Term:
        """``e`` as an operand of a ``w``-bit context of signedness ``s``."""
        if isinstance(e, ir.ExprBin) and e.op in _ARITH:
            a, b = self.ctx(e.lhs, w, s), self.ctx(e.rhs, w, s)
            return {ir.BinOp.Add: T.add, ir.BinOp.Sub: T.sub, ir.BinOp.Mult: T.mul,
                    ir.BinOp.BitAnd: T.and_, ir.BinOp.BitOr: T.or_,
                    ir.BinOp.BitXor: T.xor}[e.op](a, b)
        if isinstance(e, ir.ExprBin) and e.op in _DIV:
            return self._div(e, w, s)
        if isinstance(e, ir.ExprBin) and e.op in _SHIFT:
            a = self.ctx(e.lhs, w, s)
            n = self.val(e.rhs).t
            if e.op == ir.BinOp.LShift:
                return T.shl(a, n)
            if e.op == ir.BinOp.ARShift and s:
                return T.ashr(a, n)
            return T.lshr(a, n)
        if isinstance(e, ir.ExprUnary) and e.op in (ir.UnaryOp.Invert, ir.UnaryOp.USub,
                                                    ir.UnaryOp.UAdd):
            a = self.ctx(e.operand, w, s)
            return T.not_(a) if e.op == ir.UnaryOp.Invert else \
                T.neg(a) if e.op == ir.UnaryOp.USub else a
        if isinstance(e, _IFEXP):
            return T.ite(self.cond(e.test), self.ctx(e.body, w, s), self.ctx(e.orelse, w, s))
        return self._ext(self._self(e), w, s)

    def _div(self, e, w: int, s: bool) -> T.Term:
        """``/`` and ``%`` (SV: truncating toward zero): folded when both
        operands are constant, else only by a constant power of two."""
        a, b = self.ctx(e.lhs, w, s), self.ctx(e.rhs, w, s)
        mod = e.op == ir.BinOp.Mod

        def sv(t):
            return t.val - (1 << w) if s and (t.val >> (w - 1)) & 1 else t.val
        if a.is_const and b.is_const:
            x, y = sv(a), sv(b)
            if y == 0:
                return T.const(0, w)            # SV: x (4-state); 0 here
            q = abs(x) // abs(y) * (1 if (x < 0) == (y < 0) else -1)
            return T.const((x - q * y) if mod else q, w)
        y = sv(b) if b.is_const else 0
        if y <= 0 or y & (y - 1):
            raise self.err(f"operator {'%' if mod else '/'} by a value that is not a "
                           "constant power of two")
        k = y.bit_length() - 1

        def pos(x):
            return T.and_(x, T.const(y - 1, w)) if mod else T.lshr(x, T.const(k, w))
        if not s:
            return pos(a)
        neg = T.slice_(a, w - 1, 1)
        return T.ite(neg, T.neg(pos(T.neg(a))), pos(a))

    def _self(self, e) -> Val:
        """A self-determined operand (or a leaf)."""
        if isinstance(e, ir.ExprConstant):
            w, s = self.size(e)
            return Val(T.const(int(e.value), w), s)
        if isinstance(e, ir.ExprBin) and (e.op in _CMPB):
            return Val(self._compare(e.lhs, _CMPB[e.op], e.rhs), False)
        if isinstance(e, ir.ExprBin) and e.op in (ir.BinOp.And, ir.BinOp.Or):
            f = T.land if e.op == ir.BinOp.And else T.lor
            return Val(f(self.cond(e.lhs), self.cond(e.rhs)), False)
        if isinstance(e, ir.ExprBool):
            f = T.land if e.op == ir.BoolOp.And else T.lor
            return Val(f(*[self.cond(v) for v in e.values]), False)
        if isinstance(e, ir.ExprCompare):
            if len(e.ops) != 1:
                raise self.err("a chained comparison")
            if e.ops[0] not in _CMPC:
                raise self.err(f"comparison {e.ops[0].name}")
            return Val(self._compare(e.left, _CMPC[e.ops[0]], e.comparators[0]), False)
        if isinstance(e, ir.ExprUnary):
            if e.op == ir.UnaryOp.Not:
                return Val(T.lnot(self.val(e.operand).t), False)
            x = self.val(e.operand).t
            return Val({ir.UnaryOp.AndReduce: T.redand, ir.UnaryOp.OrReduce: T.redor,
                        ir.UnaryOp.XorReduce: T.redxor}[e.op](x), False)
        if isinstance(e, ir.ExprConcat):
            return Val(T.concat(*[self.val(v).t for v in e.values]), False)
        if isinstance(e, ir.ExprReplicate):
            x = self.val(e.value).t
            return Val(T.concat(*([x] * e.count)), False)
        if isinstance(e, ir.ExprPartSelect):
            x = self.val(e.value).t
            return Val(self._select(x, e.base, e.width), False)
        if isinstance(e, ir.ExprAttribute):
            lo, w, sg = self.member(e)
            return Val(T.slice_(self.val(e.value).t, lo, w), sg)
        if isinstance(e, ir.ExprSubscript):
            if isinstance(e.value, ir.ExprRefParam):
                return self._table_read(e.value.name, e.slice)
            x = self.val(e.value).t
            if isinstance(e.slice, ir.ExprSlice):
                lo, hi = self._slice_bounds(e.slice)
                return Val(T.slice_(x, lo, hi - lo + 1), False)
            return Val(self._select(x, e.slice, 1), False)
        if isinstance(e, ir.ExprCast):
            w, s = self.size(e)
            vw, vs = self.size(e.value)
            t = self.ctx(e.value, max(w, vw), vs)
            return Val(T.slice_(t, 0, w) if t.w > w else t, s)
        if isinstance(e, ir.ExprSigned):
            return Val(self.val(e.value).t, True)
        if isinstance(e, (ir.ExprSext, ir.ExprZext)):
            x = self.val(e.value).t
            return Val(T.sext(x, e.bits) if isinstance(e, ir.ExprSext) else
                       T.resize(x, e.bits), isinstance(e, ir.ExprSext))
        if isinstance(e, ir.ExprCall):
            return self.call(e)
        if isinstance(e, ir.ExprBin):
            raise self.err(f"operator {e.op.name}")
        return self.leaf(e)

    def _compare(self, l, op: str, r) -> T.Term:
        wl, sl = self.size(l)
        wr, sr = self.size(r)
        w, s = max(wl, wr), sl and sr
        return _cmp(op, self.ctx(l, w, s), self.ctx(r, w, s), s)

    def _select(self, x: T.Term, base, w: int) -> T.Term:
        lo = self.const_int(base)
        if lo is not None:
            if lo < 0 or lo + w > x.w:
                # out of range: SV reads X (here 0) for the bits outside
                bits = [T.slice_(x, b, 1) if 0 <= b < x.w else T.ZERO
                        for b in range(lo, lo + w)]
                return T.concat(*reversed(bits))
            return T.slice_(x, lo, w)
        n = self.val(base).t
        return T.slice_(T.lshr(x, n), 0, w)

    def _table_read(self, name: str, idx) -> Val:
        c = self._table(name)
        ew, es = self.ty.bits(c.datatype, f"table {name}")
        step = 1 if c.right >= c.left else -1
        vals = list(c.values)
        k = self.const_int(idx)
        if k is not None:
            off = (k - c.left) * step
            v = vals[off] if 0 <= off < len(vals) else 0
            return Val(T.const(v, ew), es)
        iv = self.val(idx)
        i = iv.t
        lv = sorted(T.leaves(i), key=lambda x: x.name)
        nb = sum(x.w for x in lv)
        if self.fold_tables and i.op != "var" and lv and nb <= _NARROW_INDEX:
            # the index is computed from a few bits (fw_des's SHIFT_T[16 - i]
            # on a 5-bit loop index): a table on those bits, the index
            # arithmetic folded into it, so no adder sits before the read
            out = []
            for code in range(1 << nb):
                m, at = {}, 0
                for x in lv:
                    m[x] = T.const((code >> at) & ((1 << x.w) - 1), x.w)
                    at += x.w
                k = T.substitute(i, m)
                if not k.is_const:
                    break
                kv = k.val - (1 << k.w) if iv.s and k.val >> (k.w - 1) else k.val
                off = (kv - c.left) * step
                out.append(T.const(vals[off] if 0 <= off < len(vals) else 0, ew))
            else:
                return Val(_mux(T.concat(*reversed(lv)), out, ew), es)
        lo = min(c.left, c.right)
        if lo:
            i = T.sub(T.zext(i, max(i.w, lo.bit_length() + 1)),
                      T.const(lo, max(i.w, lo.bit_length() + 1)))
        if step < 0:
            vals = list(reversed(vals))
        return Val(_mux(i, [T.const(v, ew) for v in vals], ew), es)

    def call(self, e: ir.ExprCall) -> Val:
        v = self.port_call(e) if self.port_call is not None else None
        if v is not None:
            return v
        f = self._func(e)
        if self.depth > 32:
            raise self.err(f"function '{f.name}' (recursion)")
        args = f.args.args if f.args is not None else []
        if len(e.args) != len(args):
            raise self.err(f"the call of '{f.name}' with {len(e.args)} arguments")
        env: Dict[str, Val] = {}
        for a, x in zip(args, e.args):
            w, s = self.ty.bits(a.datatype, f"argument '{a.arg}' of {f.name}")
            env[a.arg] = Val(self.assign_value(x, w), s)
        rw, rs = self.ty.bits(f.returns, f"function {f.name}")
        self.depth += 1
        try:
            ret = FuncEval(self, f, env, rw, rs).run()
        finally:
            self.depth -= 1
        return Val(ret, rs)


# a table read whose run-time index is computed from at most this many bits
# of vars is folded into a table on those bits (Exprs._table_read)
_NARROW_INDEX = 6


def _mux(i: T.Term, vals: List[T.Term], w: int) -> T.Term:
    """``vals[i]`` (0 past the end): a balanced tree on the bits of ``i``."""
    n = max(1, (len(vals) - 1).bit_length())
    if i.w > n:
        hi = T.redor(T.slice_(i, n, i.w - n))
        return T.ite(hi, T.const(0, w), _mux(T.slice_(i, 0, n), vals, w))
    vals = vals + [T.const(0, w)] * ((1 << i.w) - len(vals))

    def tree(lo: int, bit: int) -> T.Term:
        if bit < 0:
            return vals[lo]
        a = tree(lo, bit - 1)
        b = tree(lo + (1 << bit), bit - 1)
        return a if a is b else T.ite(T.slice_(i, bit, 1), b, a)
    return tree(0, i.w - 1)


class FuncEval:
    """A package function evaluated symbolically: every assignment guarded
    by the path condition (and by not having returned), so both arms of an
    ``if`` are evaluated in turn on the same environment; ``for`` loops
    with constant bounds are unrolled."""

    def __init__(self, ex: Exprs, f, env: Dict[str, Val], rw: int, rs: bool):
        self.f = f
        self.env = env
        self.rw, self.rs = rw, rs
        self.ret = T.const(0, rw)
        self.done = T.ZERO
        self.brk: List[T.Term] = []
        self.ex = Exprs(ex.comp, self._lookup, ex.field, f"function {f.name}", ex.ty)
        self.ex.depth = ex.depth
        self.ex.fold_tables = ex.fold_tables

    def _lookup(self, name: str) -> Optional[Val]:
        if name == self.f.name:
            return Val(self.ret, self.rs)
        return self.env.get(name)

    def run(self) -> T.Term:
        self.stmts(self.f.body, T.ONE)
        return self.ret

    def _live(self, pc: T.Term) -> T.Term:
        g = T.and_(pc, T.not_(self.done))
        for b in self.brk:
            g = T.and_(g, T.not_(b))
        return g

    def _set(self, name: str, t: T.Term, pc: T.Term) -> None:
        g = self._live(pc)
        if name == self.f.name:
            self.ret = T.ite(g, t, self.ret)
            return
        old = self.env[name]
        self.env[name] = Val(T.ite(g, t, old.t), old.s)

    def stmts(self, ss, pc: T.Term) -> None:
        for s in ss:
            self.stmt(s, pc)

    def stmt(self, s, pc: T.Term) -> None:
        ex = self.ex
        if isinstance(s, ir.StmtAnnAssign):
            n = s.target.name
            w, sg = ex.ty.bits(s.ir_type, f"local '{n}' of {self.f.name}")
            v = ex.assign_value(s.value, w) if s.value is not None else T.const(0, w)
            if n not in self.env:
                self.env[n] = Val(T.const(0, w), sg)
            self._set(n, v, pc)
            return
        if isinstance(s, (ir.StmtAssign, ir.StmtAugAssign)):
            tgt, val = _assign_parts(s)
            root, upd = _target(ex, tgt, self._lookup)
            if root not in self.env and root != self.f.name:
                raise ex.err(f"a write of '{root}' (only locals)")
            cur = self._lookup(root)
            self._set(root, upd(cur.t, val), pc)
            return
        if isinstance(s, ir.StmtIf):
            c = ex.cond(s.test)
            self.stmts(s.body, T.and_(pc, c))
            self.stmts(s.orelse, T.and_(pc, T.not_(c)))
            return
        if isinstance(s, ir.StmtIfChain):
            rest = pc
            for cl in s.clauses:
                c = ex.cond(cl.test)
                self.stmts(cl.body, T.and_(rest, c))
                rest = T.and_(rest, T.not_(c))
            self.stmts(s.orelse, rest)
            return
        if isinstance(s, ir.StmtReturn):
            if s.value is not None:
                self.ret = T.ite(self._live(pc), ex.assign_value(s.value, self.rw), self.ret)
            self.done = T.or_(self.done, self._live(pc))
            return
        if isinstance(s, ir.StmtFor):
            var, a, b, k = _range(ex, s)
            if var not in self.env:
                raise ex.err(f"loop variable '{var}' (not declared)")
            vw, vs = self.env[var].w, self.env[var].s
            if _writes(s.body, var):
                raise ex.err(f"a write of loop variable '{var}' in its loop")
            self.brk.append(T.ZERO)
            i = a
            n = 0
            while (i < b) if k > 0 else (i > b):
                self.env[var] = Val(T.const(i, vw), vs)
                self.stmts(s.body, pc)
                i += k
                n += 1
                if n > 1 << 16:
                    raise ex.err(f"a loop of more than {1 << 16} iterations")
            self.brk.pop()
            self.env[var] = Val(T.ite(self._live(pc), T.const(i, vw), self.env[var].t), vs)
            return
        if isinstance(s, ir.StmtBreak):
            if not self.brk:
                raise ex.err("break outside a loop")
            self.brk[-1] = T.or_(self.brk[-1], self._live(pc))
            return
        if isinstance(s, ir.StmtPass):
            return
        raise ex.err(f"statement {type(s).__name__} in a function")


def _assign_parts(s):
    if isinstance(s, ir.StmtAugAssign):
        op = _AUG.get(s.op)
        if op is None:
            raise FromCoreError(f"augmented assignment {s.op.name} is not lowered to RTL")
        return s.target, ir.ExprBin(lhs=s.target, op=op, rhs=s.value)
    if len(s.targets) != 1:
        raise FromCoreError("an assignment to several targets is not lowered to RTL")
    return s.targets[0], s.value


def _target(ex: Exprs, t, lookup) -> Tuple[str, Callable[[T.Term, object], T.Term]]:
    """An assignment target: the name of the whole variable written (a local,
    or ``#<field index>`` for a field) and a function (current value, the
    value expression) -> the new value of the whole variable."""
    if isinstance(t, ir.ExprRefLocal):
        return t.name, lambda cur, v: ex.assign_value(v, cur.w)
    if isinstance(t, ir.ExprRefField) and isinstance(t.base, ir.TypeExprRefSelf):
        return f"#{t.index}", lambda cur, v: ex.assign_value(v, cur.w)
    if isinstance(t, (ir.ExprPartSelect, ir.ExprAttribute)) or (
            isinstance(t, ir.ExprSubscript) and not isinstance(t.value, ir.ExprRefParam)):
        root, inner = _target(ex, t.value, lookup)
        if isinstance(t, ir.ExprAttribute):         # a struct member
            lo, w, _ = ex.member(t)
            base = ir.ExprConstant(value=lo)
        elif isinstance(t, ir.ExprPartSelect):
            base, w = t.base, t.width
        elif isinstance(t.slice, ir.ExprSlice):
            lo, hi = ex._slice_bounds(t.slice)
            base, w = ir.ExprConstant(value=lo), hi - lo + 1
        else:
            base, w = t.slice, 1
        if not isinstance(t.value, (ir.ExprRefLocal, ir.ExprRefField)):
            raise ex.err("a write of a select of a select")

        def upd(cur: T.Term, v, base=base, w=w) -> T.Term:
            x = ex.assign_value(v, w)
            lo = ex.const_int(base)
            if lo is not None:
                if lo < 0 or lo + w > cur.w:
                    raise ex.err("a write out of range")
                parts = []
                if lo + w < cur.w:
                    parts.append(T.slice_(cur, lo + w, cur.w - lo - w))
                parts.append(x)
                if lo:
                    parts.append(T.slice_(cur, 0, lo))
                return T.concat(*parts)
            n = ex.val(base).t
            m = T.shl(T.zext(T.ones(w), cur.w), n)
            xv = T.shl(T.zext(x, cur.w), n)
            return T.or_(T.and_(cur, T.not_(m)), T.and_(xv, m))
        return root, upd
    raise ex.err(f"an assignment to {type(t).__name__}")


def _range(ex: Exprs, s: ir.StmtFor) -> Tuple[str, int, int, int]:
    """A ``for`` over ``range(a, b, k)`` with constant bounds: (variable, a,
    b, k)."""
    var, a, b, k = _range_exprs(ex, s)
    av, bv, kv = ex.const_int(a), ex.const_int(b), ex.const_int(k)
    if av is None or bv is None or kv is None or kv == 0:
        raise ex.err("a for loop whose bounds are not constant")
    return var, av, bv, kv


def _range_exprs(ex: Exprs, s: ir.StmtFor):
    it = s.iter
    if not (isinstance(it, ir.ExprCall) and getattr(it.func, "name", "") == "range"
            and isinstance(s.target, ir.ExprRefLocal) and 1 <= len(it.args) <= 3):
        raise ex.err("a for loop that is not over range(a, b, k)")
    args = list(it.args)
    if len(args) == 1:
        args = [ir.ExprConstant(value=0)] + args
    if len(args) == 2:
        args.append(ir.ExprConstant(value=1))
    return s.target.name, args[0], args[1], args[2]


def _writes(body, name: str) -> bool:
    for s in body:
        if isinstance(s, ir.StmtAnnAssign) and getattr(s.target, "name", None) == name:
            return True
        if isinstance(s, (ir.StmtAssign, ir.StmtAugAssign)):
            ts = s.targets if isinstance(s, ir.StmtAssign) else [s.target]
            for t in ts:
                while isinstance(t, (ir.ExprSubscript, ir.ExprPartSelect, ir.ExprAttribute)):
                    t = t.value
                if isinstance(t, ir.ExprRefLocal) and t.name == name:
                    return True
        for k in ("body", "orelse"):
            if _writes(getattr(s, k, None) or [], name):
                return True
        for cl in getattr(s, "clauses", None) or []:
            if _writes(cl.body, name):
                return True
    return False


def _count_writes(body, out: Dict[str, int], put_reads: bool = False) -> None:
    """Counts the writes of each local (declarations with a value too).
    An awaited call's local argument counts as a write; with
    ``put_reads``, only a get's does (a put's argument is a read)."""
    for s in body:
        if isinstance(s, ir.StmtAnnAssign) and isinstance(s.target, ir.ExprRefLocal):
            out[s.target.name] = out.get(s.target.name, 0) + 1
        if isinstance(s, (ir.StmtAssign, ir.StmtAugAssign)):
            for t in (s.targets if isinstance(s, ir.StmtAssign) else [s.target]):
                while isinstance(t, (ir.ExprSubscript, ir.ExprPartSelect, ir.ExprAttribute)):
                    t = t.value
                if isinstance(t, ir.ExprRefLocal):
                    out[t.name] = out.get(t.name, 0) + 1
        if isinstance(s, ir.StmtFor) and isinstance(s.target, ir.ExprRefLocal):
            out[s.target.name] = out.get(s.target.name, 0) + 1
        if isinstance(s, ir.StmtExpr) and isinstance(s.expr, ir.ExprAwait):
            # a get's output argument
            f = getattr(s.expr.value, "func", None)
            if not put_reads or (isinstance(f, ir.ExprAttribute) and f.attr == "get"):
                for a in getattr(s.expr.value, "args", []):
                    if isinstance(a, ir.ExprRefLocal):
                        out[a.name] = out.get(a.name, 0) + 1
        for k in ("body", "orelse"):
            _count_writes(getattr(s, k, None) or [], out, put_reads)
        for cl in getattr(s, "clauses", None) or []:
            _count_writes(cl.body, out, put_reads)


def _held(body, put_reads: bool = False) -> Dict[str, object]:
    """Fix 4a: the locals whose only write is one from_sync get (a
    declaration without a value aside), each with the get's crossing
    expression. Read before the first get, such a local reads the queue
    item register's reset value. ``put_reads``: see _count_writes (held
    crossings; 4a keeps its count)."""
    writes: Dict[str, int] = {}
    _count_writes(body, writes, put_reads)
    gets: Dict[str, List[object]] = {}
    bare: Dict[str, int] = {}

    def walk(ss):
        for s in ss:
            if isinstance(s, ir.StmtAnnAssign) and isinstance(s.target, ir.ExprRefLocal) \
                    and s.value is None:
                bare[s.target.name] = bare.get(s.target.name, 0) + 1
            if isinstance(s, ir.StmtExpr) and isinstance(s.expr, ir.ExprAwait) \
                    and isinstance(s.expr.value, ir.ExprCall) \
                    and isinstance(s.expr.value.func, ir.ExprAttribute) \
                    and s.expr.value.func.attr == "get" and len(s.expr.value.args) == 1 \
                    and isinstance(s.expr.value.args[0], ir.ExprRefLocal):
                gets.setdefault(s.expr.value.args[0].name, []).append(s.expr.value.func.value)
            for k in ("body", "orelse"):
                walk(getattr(s, k, None) or [])
            for cl in getattr(s, "clauses", None) or []:
                walk(cl.body)
    walk(body)
    return {n: g[0] for n, g in gets.items()
            if len(g) == 1 and writes.get(n, 0) - bare.get(n, 0) == 1}


def _port_call(s) -> Optional[Tuple[str, str]]:
    """``await p.get(x)`` / ``await p.put(x)`` on a named port: (method, p)."""
    if not (isinstance(s, ir.StmtExpr) and isinstance(s.expr, ir.ExprAwait)
            and isinstance(s.expr.value, ir.ExprCall)):
        return None
    f = s.expr.value.func
    if isinstance(f, ir.ExprAttribute) and f.attr in ("get", "put") \
            and isinstance(f.value, ir.ExprHierarchical) and len(f.value.elements) == 1 \
            and len(s.expr.value.args) == 1:
        return f.attr, f.value.elements[0].name
    return None


def _fused(body) -> Dict[str, str]:
    """Fix 4f: get port -> put port, where each get on the get port comes
    just after a put on the put port (same block), and each put on that
    put port comes just before a get on the get port: an inlined
    ``access()`` (``reqs.put(q); rsps.get(r)``)."""
    after: Dict[str, Set[Optional[str]]] = {}
    before: Dict[str, Set[Optional[str]]] = {}

    def walk(ss):
        for i, s in enumerate(ss):
            c = _port_call(s)
            if c is not None and c[0] == "put":
                n = _port_call(ss[i + 1]) if i + 1 < len(ss) else None
                after.setdefault(c[1], set()).add(n[1] if n and n[0] == "get" else None)
            elif c is not None:
                p = _port_call(ss[i - 1]) if i > 0 else None
                before.setdefault(c[1], set()).add(p[1] if p and p[0] == "put" else None)
            for k in ("body", "orelse"):
                walk(getattr(s, k, None) or [])
            for cl in getattr(s, "clauses", None) or []:
                walk(cl.body)
    walk(body)
    out = {}
    for g, ps in before.items():
        if len(ps) == 1 and None not in ps:
            p = next(iter(ps))
            if after.get(p) == {g}:
                out[g] = p
    return out


_PLAIN = (ir.StmtAssign, ir.StmtAnnAssign, ir.StmtAugAssign)


def _join_sites(body) -> Tuple[Dict[int, str], Set[int]]:
    """Fix 4g: the join sites. A put on port P after, past only assignments
    in the same block, a get, or an ``if`` with no else whose arm is a get
    then assignments: id(that get or if) -> P, and the ids of those puts."""
    at: Dict[int, str] = {}
    puts: Set[int] = set()

    def walk(ss):
        for i, s in enumerate(ss):
            c = _port_call(s)
            if c is not None and c[0] == "put":
                j = i - 1
                while j >= 0 and isinstance(ss[j], _PLAIN):
                    j -= 1
                g = ss[j] if j >= 0 else None
                gc = _port_call(g) if g is not None else None
                if gc is None and isinstance(g, ir.StmtIf) and not g.orelse and g.body \
                        and all(isinstance(b, _PLAIN) for b in g.body[1:]):
                    gc = _port_call(g.body[0])
                if gc is not None and gc[0] == "get":
                    at[id(g)] = c[1]
                    puts.add(id(s))
            for k in ("body", "orelse"):
                walk(getattr(s, k, None) or [])
            for cl in getattr(s, "clauses", None) or []:
                walk(cl.body)
    walk(body)
    return at, puts


def _backsub(t: T.Term, stmts: List[P.Stmt]) -> Optional[T.Term]:
    """Term ``t``, read after ``stmts`` (assignments and ifs of them), in
    terms of the values before them; None for anything else."""
    for s in reversed(stmts):
        if isinstance(s, P.Assign) and not s.nb:
            t = T.substitute(t, {T.var(s.var.name, s.var.w): s.value})
        elif isinstance(s, P.If):
            a, b = _backsub(t, s.then), _backsub(t, s.orelse)
            if a is None or b is None:
                return None
            t = a if a == b else T.ite(s.cond, a, b)
        else:
            return None
    return t


def _loc_str(loc) -> str:
    """A core IR ``Loc`` as 'file:line' (file name only), or ''."""
    if loc is None or not getattr(loc, "line", 0):
        return ""
    import os
    f = os.path.basename(loc.file) if getattr(loc, "file", None) else "?"
    return f"{f}:{loc.line}"


def _loop_attrs(ps, s) -> None:
    """Copy a source loop's ``fw_*`` annotations (``(* fw_ii = 1 *) forever``)
    into the ``attrs`` of the loop made from it."""
    if not isinstance(s, (ir.StmtWhile, ir.StmtFor)):
        return
    at = {a.type_qname: a.values.get("value", 1)
          for a in getattr(s, "annotations", None) or ()
          if a.type_qname.startswith("fw_")}
    if at:
        for p in ps:
            if isinstance(p, P.Loop):
                p.attrs.update(at)


def _fill_loc(ps, loc: str) -> None:
    """Give *loc* to the statements made from one source statement (and those
    nested in them) that have none of their own yet: inner source statements
    were filled first, with their own lines."""
    if not loc:
        return
    for p in ps:
        if hasattr(p, "loc") and not p.loc:
            p.loc = loc
        for sub in ("then", "orelse", "body"):
            b = getattr(p, sub, None)
            if isinstance(b, list):
                _fill_loc(b, loc)


def _waits(body) -> bool:
    """Whether core statements ``body`` wait (a blocking call, a tick)."""
    for s in body:
        if isinstance(s, ir.StmtExpr) and (isinstance(s.expr, ir.ExprAwait)
                                           or _is_domain_op(s.expr)):
            return True
        for k in ("body", "orelse"):
            if _waits(getattr(s, k, None) or []):
                return True
        for cl in getattr(s, "clauses", None) or []:
            if _waits(cl.body):
                return True
    return False


def _has_break(body) -> bool:
    for s in body:
        if isinstance(s, ir.StmtBreak):
            return True
        if isinstance(s, ir.StmtFor) or isinstance(s, ir.StmtWhile):
            continue                     # its own loop's
        for k in ("body", "orelse"):
            if _has_break(getattr(s, k, None) or []):
                return True
        for cl in getattr(s, "clauses", None) or []:
            if _has_break(cl.body):
                return True
    return False


def _step_ahead(body, var: str) -> Optional[int]:
    """Where a counted loop's step can go ahead of its body's trailing wait:
    the index of the body's last top-level statement that waits, when that
    statement and the ones after it neither read the index nor leave the
    loop (so the step's value is the same either side of the edge). None
    otherwise."""
    j = next((k for k in range(len(body) - 1, -1, -1) if _waits(body[k:k + 1])), None)
    if j is None:
        return None
    tail = list(body[j:])
    refs: Dict[str, int] = {}
    _refs(tail, refs)
    if refs.get(var) or _has_break(tail):
        return None
    return j


def _is_domain_op(e) -> bool:
    return isinstance(e, ir.ExprCall) and isinstance(e.func, ir.ExprRefLocal) \
        and e.func.name in ("tick", "wait_reset_done", "wait_assert")


# G-form channel ops (non-blocking, rv_if's G API): status reads and the
# statements that move an item, by the side of the channel they need
NB_GET = ("has", "item", "pop")
NB_PUT = ("room", "load")


def _nb_op(e) -> Optional[Tuple[str, str]]:
    """(port, method) of ``ch.has()``/``item()``/``room()``/``load(v)``/``pop()``."""
    if isinstance(e, ir.ExprCall) and isinstance(e.func, ir.ExprAttribute) \
            and e.func.attr in NB_GET + NB_PUT \
            and isinstance(e.func.value, ir.ExprHierarchical) and len(e.func.value.elements) == 1:
        return e.func.value.elements[0].name, e.func.attr
    return None


def _nb_ports(x, out: Dict[str, Set[str]]) -> None:
    """The ports with G-form ops in ``x``, and the ops used on each."""
    if isinstance(x, list):
        for y in x:
            _nb_ports(y, out)
        return
    op = _nb_op(x)
    if op is not None:
        out.setdefault(op[0], set()).add(op[1])
    if dc.is_dataclass(x) and not isinstance(x, (type, ir.DataType)):
        for f in dc.fields(x):
            v = getattr(x, f.name)
            if isinstance(v, list) or (dc.is_dataclass(v) and not isinstance(v, type)):
                _nb_ports(v, out)


def _refs(x, out: Dict[str, int]) -> None:
    """Counts the references to each local name in ``x``."""
    if isinstance(x, list):
        for y in x:
            _refs(y, out)
    elif isinstance(x, ir.ExprRefLocal):
        out[x.name] = out.get(x.name, 0) + 1
    elif dc.is_dataclass(x) and not isinstance(x, (type, ir.DataType)):
        for f in dc.fields(x):
            v = getattr(x, f.name)
            if isinstance(v, list) or (dc.is_dataclass(v) and not isinstance(v, type)):
                _refs(v, out)


# ===================================================================== task

_VEC = re.compile(r"\s*(bit|logic|reg)\s*(?:\[\s*(\d+)\s*:\s*0\s*\])?\s*")


def _vector(spelling: str) -> Optional[ir.DataType]:
    """An unsigned vector type spelled ``bit``/``logic [N:0]`` (an API
    parameter's spelling, as the front end gives it), else None."""
    m = _VEC.fullmatch(spelling or "")
    if m is None:
        return None
    return ir.DataTypeInt(bits=int(m.group(2)) + 1 if m.group(2) else 1, signed=False)

class _Task:
    def __init__(self, comp: ir.DataTypeComponent, block: ir.ProcBlock,
                 xings: Dict[str, Xing], prefix: str, types: Optional[Types] = None,
                 fixes: frozenset = Q3_FIXES, depths: Optional[Dict[str, int]] = None,
                 pipes: frozenset = frozenset(), states: frozenset = frozenset(),
                 halves: Optional[Dict[str, Tuple[str, ...]]] = None):
        self.comp = comp
        # 16.2a: depth-0 get ports with a half slot (task_design ``halves``):
        # {port: fields kept in registers}
        self.halves = dict(halves or {})
        # 14.3b: depth-0 put ports driven from state (task_design ``states``)
        # {port: "0s" | "0t" | "0c"} (a plain set means "0s"; "0t" differs only in
        # run_lower, which does not split the action: passes.putsplit)
        self.states = dict(states) if isinstance(states, dict) else {n: "0s" for n in states}
        # 14.3: depth-1 put ports in the 1-slot full-rate form (task_design ``pipes``)
        self.pipes = frozenset(pipes)
        self.fixes = frozenset(fixes)
        # buffer depth per std pin port (task_design ``depths``): 0 as written
        self.depths = dict(depths or {})
        self.fifo: Dict[str, int] = {}               # get port -> its FIFO's depth
        # handshake sequences no engine may put an edge inside: (first, last
        # statement, label); wrapped as call regions at the end (_atomic)
        self.atomic: List[Tuple[P.Stmt, Optional[P.Stmt], str]] = []
        self.ty = types or Types()
        self.ltypes: Dict[str, object] = {}
        self.block = block
        self.xings = xings
        self.where = f"{comp.name}.{block.name}()"
        self.prefix = prefix
        self.vars: List[P.Var] = []
        self.names = {f.name for f in comp.fields}
        self.locals: Dict[str, Tuple[P.Var, bool, Optional[Callable]]] = {}
        self.fvars: Dict[int, P.Var] = {}
        self.out = TaskDesign(design=None)
        self.sync_writes = {p[0] for b in comp.proc_blocks
                            if b.kind != ir.ProcKind.TASK for p in b.writes if p}
        self.task_writes = self._task_writes(block.body)
        self.ex = Exprs(comp, self._lookup, self._field, self.where, self.ty,
                        self.ltypes.get)
        self.ex.fold_tables = "1b" in self.fixes
        # G-form (guarded_to_task): ports used through has/item/room/load/pop.
        # Each has rv_if's buffer on the module's side: the FIFO form, of
        # depth BUF (1 unless task_design ``depths`` says), on a put port too
        self.nb: Dict[str, Set[str]] = {}
        _nb_ports(block.body, self.nb)
        for n in self.nb:
            self.depths.setdefault(n, 1)
        # P-form module: rv_if's put returns once its item is buffered, so the
        # code after it runs while the item waits (guarded_to_task.note_buffered_puts)
        for n in getattr(block, "fw_buffered_puts", ()):
            self.depths.setdefault(n, 1)
        # depth 0 on a get port: no buffer (the producer's is the channel's):
        # has/item read the valid/data pins, ready = a pop's path condition
        self.nb0: Set[str] = {n for n in self.nb if self.depths[n] == 0 and n not in self.states}
        bad = sorted(n for n in self.states if n not in self.nb or self.depths[n] != 0)
        if bad:
            raise FromCoreError(f"{self.where}: put from state on {', '.join(bad)}: only a "
                                "depth-0 put port used through room()/load()", code="FW-E-EMIT-DEPTH")
        verdict = getattr(block, "fw_from_state", None) or {}
        verdict_c = getattr(block, "fw_from_state_c", None) or {}
        for n in sorted(self.states):
            mode = self.states[n]
            why = (verdict_c if mode == "0c" else verdict).get(n, f"{n}: no G-form hold check (not a G-form put)")
            if why:
                raise FromCoreError(f"{self.where}: put from state refused: {why}",
                                    code="FW-E-EMIT-DEPTH")
        self.put0: Dict[str, List[Tuple[T.Term, T.Term]]] = {}   # 0s port -> (cond, item)
        bad = sorted(n for n in self.pipes if n not in self.nb or self.depths[n] != 1)
        if bad:
            raise FromCoreError(f"{self.where}: 1-slot full-rate on {', '.join(bad)}: only a "
                                "depth-1 put port used through room()/load()", code="FW-E-EMIT-DEPTH")
        bad = sorted(n for n in self.halves if n not in self.nb0)
        if bad:
            raise FromCoreError(f"{self.where}: half slot on {', '.join(bad)}: only a "
                                "depth-0 get port used through has()/item()/pop()",
                                code="FW-E-EMIT-DEPTH")
        self.pop0: Dict[str, List[T.Term]] = {}       # depth-0 port -> pop conditions
        self.pc: List[T.Term] = []                     # if conditions around the stmt
        self.body: List[P.Stmt] = []
        self.ex.port_call = self._nb_val
        self.q: Dict[str, Dict[str, P.Var]] = {}      # crossing -> its vars
        self.ports: Dict[str, Xing] = {}              # API ports lowered to pins
        self.uses: Dict[str, Set[str]] = {}
        refs: Dict[str, int] = {}
        _refs(block.body, refs)
        self.refs = refs
        self.nwrites: Dict[str, int] = {}
        _count_writes(block.body, self.nwrites)
        # per put port: the item assignments of its puts; the data pins of
        # the ports whose item is forwarded from registers (_forward_puts)
        self.put_sites: Dict[str, List[P.Assign]] = {}
        # the constant initial assignments of loop indices whose loops wait
        # (registers): moved ahead of a wait before them (_hoist_inits)
        self.inits: List[P.Assign] = []
        # the index vars of loops that wait (registers): _shadow_indices
        self.indices: List[P.Var] = []
        self.fwd: Dict[str, T.Term] = {}
        # fix 4a: local -> the crossing whose get is its only write; the
        # crossings whose queue is read in place (loaded only while a get
        # waits)
        # (a held crossing's local is always read in place: held_x)
        self.held: Dict[str, object] = _held(block.body) if "4a" in self.fixes else {}
        self.held_x: Dict[str, object] = _held(block.body, put_reads=True)
        self.held_q: Set[str] = set()
        # fix 4f: slot get port -> the put port whose put it always follows
        # (one wait for both); the get port the last put raised ready for
        self.fused: Dict[str, str] = _fused(block.body) if "4f" in self.fixes else {}
        self.fuse_next: Optional[str] = None
        # fix 4g: id(get or if) -> the put port of its join site; the put
        # port the next get joins (set by stmts); the site whose put is due;
        # every site: get port g, put port p, flag j, its raise (the
        # statement just ahead of the wait, which is copied when the update
        # is filled in), guard, item
        self.join_at, _ = _join_sites(block.body) if "4g" in self.fixes else ({}, set())
        self.join_arm: Optional[str] = None
        self.join_cur: Optional[Dict[str, object]] = None
        self.join_sites: List[Dict[str, object]] = []
        self.join_gets: Set[str] = set()       # get ports with a joined get
        self.plain_gets: Set[str] = set()      # ... with a get that is not

    # -- vars ----------------------------------------------------------------
    def new_var(self, name: str, w: int, kind: str = "reg", origin: str = "") -> P.Var:
        n = f"{self.prefix}{name}"
        while n in self.names:
            n += "_"
        self.names.add(n)
        v = P.Var(n, w, kind, origin=origin or self.where)
        self.vars.append(v)
        if kind == "reg":
            self.out.internal.add(n)
        return v

    def _task_writes(self, body) -> Set[int]:
        out: Set[int] = set()

        def walk(xs):
            for s in xs:
                if isinstance(s, (ir.StmtAssign, ir.StmtAugAssign)):
                    for t in (s.targets if isinstance(s, ir.StmtAssign) else [s.target]):
                        while isinstance(t, (ir.ExprSubscript, ir.ExprPartSelect, ir.ExprAttribute)):
                            t = t.value
                        if isinstance(t, ir.ExprRefField):
                            out.add(t.index)
                for k in ("body", "orelse"):
                    walk(getattr(s, k, None) or [])
                for cl in getattr(s, "clauses", None) or []:
                    walk(cl.body)
        walk(body)
        return out

    def field_var(self, i: int) -> P.Var:
        v = self.fvars.get(i)
        if v is not None:
            return v
        f = self.comp.fields[i]
        if isinstance(f, ir.FieldInOut) or f.kind != ir.FieldKind.Field:
            raise FromCoreError(f"{self.where}: '{f.name}' (a port or signal) in task code "
                                "is not lowered to RTL")
        w, _ = self.ty.bits(f.datatype, f"field '{f.name}'")
        writes = i in self.task_writes
        if f.name in self.sync_writes:
            if writes:
                raise FromCoreError(f"{self.where}: field '{f.name}' is written by task code "
                                    "and by a step or comb block")
            raise FromCoreError(f"{self.where}: reads field '{f.name}', which a step or comb "
                                "block writes; a lowered run() reads only crossings, its "
                                "locals and its own fields (run-lowering-plan.md D1)")
        init = f.initial_value.value if isinstance(f.initial_value, ir.ExprConstant) \
            and isinstance(f.initial_value.value, int) else 0
        v = P.Var(f.name, w, "reg" if writes else "in", init=init,
                  origin=f"{self.comp.name}.{f.name}")
        self.vars.append(v)
        self.fvars[i] = v
        self.out.fields[v.name] = i
        if writes:
            self.out.written.add(i)
        return v

    def _field(self, i: int) -> Val:
        f = self.comp.fields[i]
        v = self.field_var(i)
        return Val(T.var(v.name, v.w), self.ty.bits(f.datatype, f.name)[1])

    def _lookup(self, name: str) -> Optional[Val]:
        e = self.locals.get(name)
        if e is None:
            return None
        v, s, rd = e
        t = T.var(v.name, v.w)
        return Val(rd(t) if rd is not None else t, s)

    # -- crossings -----------------------------------------------------------
    def xing(self, e) -> Xing:
        if isinstance(e, ir.ExprHierarchical) and len(e.elements) == 1:
            x = self.xings.get(e.elements[0].name)
            if x is not None:
                return x
            n = e.elements[0].name
            x = self.ports.get(n) or self.api_port(n)
            if x is not None:
                return x
            ep = next((a for a in getattr(self.comp, "api_endpoints", None) or []
                       if a.name == n), None)
            if ep is not None and ep.kind == "port":
                # a bound port with task code to inline was inlined (P6) before this
                raise FromCoreError(
                    f"{self.where}: a call through API port '{n}' ({ep.api}): the port is "
                    "not bound to an export whose task can be inlined, and only std's "
                    "fw_get_if/fw_put_if ports lower to pins; bind it in the parent, or "
                    "use a std get/put port", code="FW-E-RUN-UNBOUND-API")
            raise FromCoreError(f"{self.where}: a call through '{n}' (not a crossing or a "
                                "port of std's fw_get_if or fw_put_if) is not lowered yet")
        raise FromCoreError(f"{self.where}: a call on {type(e).__name__} is not lowered")

    def api_port(self, n: str) -> Optional[Xing]:
        """Port ``n`` of std's ``fw_get_if``/``fw_put_if``, lowered to pins
        (P5): as a crossing of depth 1 whose step side is std's pin
        endpoint (``fw_rv_get_ep``, ``fw_rv_initiator``), in the design."""
        ep = next((a for a in getattr(self.comp, "api_endpoints", None) or []
                   if a.name == n), None)
        if ep is None or ep.kind != "port" or ep.api not in ("fw_get_if", "fw_put_if") \
                or (ep.api_scope or "fw_hdl_std_pkg") != "fw_hdl_std_pkg":
            return None
        dt = (ep.api_params or {}).get("T")
        if dt is None:
            raise FromCoreError(f"{self.where}: port '{n}': its item type is not known")
        if isinstance(dt, ir.DataTypeRef) and self.ty.name(dt):
            dt = ir.DataTypeRef(ref_name=self.ty.name(dt))
        elif isinstance(dt, ir.DataTypeRef):
            dt = _vector(dt.ref_name) or dt
        w, _ = self.ty.bits(dt, f"the item of port '{n}'")
        d = ir.SyncXingDir.FROM_SYNC if ep.api == "fw_get_if" else ir.SyncXingDir.TO_SYNC
        x = Xing(n, d, w, 1, {}, pins=True, dtype=dt,
                 slot=bool((ep.api_params or {}).get("slot")))
        self.ports[n] = x
        return x

    def qvars(self, x: Xing) -> Dict[str, P.Var]:
        q = self.q.get(x.name)
        if q is not None:
            return q
        if x.depth != 1:
            raise FromCoreError(f"{self.where}: crossing '{x.name}' has depth {x.depth}; "
                                "only depth 1 is lowered yet")
        if x.held:
            if x.dir != ir.SyncXingDir.FROM_SYNC or x.pins:
                raise FromCoreError(f"{self.where}: held crossing '{x.name}': only a "
                                    "fw_from_sync is held")
            # no queue: the window flag, set at a get and cleared at done()
            q = {"busy": self.new_var(f"{x.name}_busy", 1, origin=f"{x.name}: window open")}
        elif x.name in self.states:
            if not x.pins or x.dir != ir.SyncXingDir.TO_SYNC or x.slot:
                raise FromCoreError(f"{self.where}: put from state on '{x.name}': not a put "
                                    "std pin port", code="FW-E-EMIT-DEPTH")
            q = {}                           # the pins only; valid/data from the loads
        elif x.name in self.nb0:
            if not x.pins or x.dir != ir.SyncXingDir.FROM_SYNC or x.slot:
                raise FromCoreError(f"{self.where}: depth 0 on port '{x.name}': only a get "
                                    "std pin port has no buffer", code="FW-E-EMIT-DEPTH")
            q = {}                           # the pins only; ready from the pops
            if x.name in self.halves:
                # 16.2a half slot: a valid flag and the named fields in
                # registers, loaded from the pins while the item waits; the
                # pins stay held until the pop (ready as depth 0), so the
                # other fields are read there
                q["hv"] = self.new_var(f"{x.name}_hv", 1, origin=f"{x.name}: half slot valid")
                for f in self.halves[x.name]:
                    lo, w, _, _ = self.ty.field(x.dtype, f, f"{self.where}: half slot on {x.name}")
                    v = self.new_var(f"{x.name}_h_{f}", w, origin=f"{x.name}: half slot .{f}")
                    v.attrs["fw_half_lo"] = lo
                    q[f"h_{f}"] = v
        elif x.pins and self.depths.get(x.name, 0) and (
                x.dir == ir.SyncXingDir.FROM_SYNC or self.depths[x.name] > 1
                or x.name in self.nb):
            # a depth-n FIFO ahead of a get (after a put): n entries, write
            # and read pointers of log2(n) + 1 bits (full: they differ in
            # the top bit only). A get's is loaded at the edge, ready = not
            # full; a put's is taken from at the edge, valid = not empty,
            # data = its head: registers only
            n = self.depths[x.name]
            if n & (n - 1) or x.slot or x.name in self.xings:
                raise FromCoreError(f"{self.where}: depth {n} on port '{x.name}': a "
                                    "power of 2 on a std pin port", code="FW-E-EMIT-DEPTH")
            pw = n.bit_length()
            q = {"wp": self.new_var(f"{x.name}_wp", pw, origin=f"{x.name}: FIFO write pointer"),
                 "rp": self.new_var(f"{x.name}_rp", pw, origin=f"{x.name}: FIFO read pointer")}
            for i in range(n):
                q[f"m{i}"] = self.new_var(f"{x.name}_m{i}", x.w, origin=f"{x.name}: FIFO entry {i}")
            self.fifo[x.name] = n
        elif x.pins and x.dir == ir.SyncXingDir.FROM_SYNC and "2" in self.fixes \
                and (not x.slot or self._fuses(x.name) or "5a" in self.fixes):
            # a get port on pins has no queue: ready only while a get waits,
            # so the item is taken in the cycle it is given (see get); 5a:
            # also one with a slot (an in-core channel's get, inlined)
            q = {}
        else:
            q = {"qv": self.new_var(f"{x.name}_qv", 1, origin=f"{x.name}: queue valid"),
                 "qd": self.new_var(f"{x.name}_qd", x.w, origin=f"{x.name}: queue item")}
        port = {r: self.comp.fields[i].name for r, i in x.ports.items()}
        if x.pins:
            for role in ("valid", "ready", "data"):
                pn = f"{x.name}_{role}"
                if pn in {f.name for f in self.comp.fields}:
                    raise FromCoreError(f"{self.where}: port '{x.name}' needs a pin '{pn}', "
                                        "which is taken")
                port[role] = pn
        if x.dir == ir.SyncXingDir.FROM_SYNC:
            if x.name not in self.fifo and x.name not in self.nb0:
                q["w"] = self.new_var(f"{x.name}_w", 1, origin=f"{x.name}: a get waits")
            q["valid"] = P.Var(port["valid"], 1, "in")
            q["data"] = P.Var(port["data"], x.w, "in")
        elif x.dir == ir.SyncXingDir.TO_SYNC:
            q["ready"] = P.Var(port["ready"], 1, "in")
        else:
            raise FromCoreError(f"{self.where}: crossing '{x.name}' ({x.dir.name}) in task code")
        for k in ("valid", "data", "ready"):
            if k in q and q[k].kind == "in":
                self.vars.append(q[k])
        # fact for the optimization IR (Netlist.ports): the endpoint each var
        # serves; the pins the task drives are tagged in _pins
        ep = (x.name, "get" if x.dir == ir.SyncXingDir.FROM_SYNC else "put",
              "pin" if x.pins else "queue")
        for k, qv in q.items():
            qv.attrs["fw_fact_endpoint"] = ep + (k,)
        self.q[x.name] = q
        return q

    def update(self) -> List[P.Stmt]:
        """The crossings' change at the edge that starts a cycle: the step
        side's give or take (see the module)."""
        out: List[P.Stmt] = []
        for name, q in self.q.items():
            if name in self.halves:
                out.append(self._half_update(name))
                continue
            if name in self.fifo and "ready" in q:
                # a put's FIFO gives its head when not empty; at the edge
                empty, _, _, _, rp = self._fifo_terms(name)
                out.append(P.If(T.and_(T.var(q["ready"].name, 1), T.not_(empty)),
                                [P.Assign(q["rp"], T.add(rp, T.const(1, rp.w)), nb=True)]))
                continue
            if name in self.fifo:
                # the FIFO takes a beat when not full; lands at the edge
                n, (_, full, _, wp, _) = self.fifo[name], self._fifo_terms(name)
                lo = n.bit_length() - 1
                d = T.var(q["data"].name, q["data"].w)
                load: List[P.Stmt] = [P.Assign(q["wp"], T.add(wp, T.const(1, wp.w)), nb=True)]
                for i in range(n):
                    a = P.Assign(q[f"m{i}"], d, nb=True)
                    load.append(a if n == 1 else
                                P.If(T.eq(T.slice_(wp, 0, lo), T.const(i, lo)), [a]))
                out.append(P.If(T.and_(T.var(q["valid"].name, 1), T.not_(full)), load))
                continue
            if "qv" not in q:
                continue                     # a pin get port: no queue
            qv = T.var(q["qv"].name, 1)
            if "w" in q:
                c = T.and_(T.var(q["valid"].name, 1), T.not_(qv))
                if (self._is_pins(name) and not self.ports[name].slot) \
                        or name in self.held_q:
                    # the pin endpoint gives at the handshake: valid && ready,
                    # ready = a get waits
                    c = T.and_(c, T.var(q["w"].name, 1))
                # 4c: the load lands at the edge, so a get sees the item
                # one cycle later, from the register (no "item or pins" mux)
                nb = "4c" in self.fixes
                out.append(P.If(c,
                                [P.Assign(q["qv"], T.ONE, nb=nb),
                                 P.Assign(q["qd"], T.var(q["data"].name, q["data"].w),
                                          nb=nb)]))
            else:
                out.append(P.If(T.and_(T.var(q["ready"].name, 1), qv),
                                [P.Assign(q["qv"], T.ZERO)]))
        return out

    def _fuses(self, get: str) -> bool:
        """Fix 4f: get port ``get`` (an API port with a slot) is fused with
        the put before each of its gets, itself a pin put port."""
        p = self.fused.get(get)
        if p is None or p in self.xings or get in self.xings:
            return False
        x = self.ports.get(get) or self.api_port(get)
        return x is not None and x.slot

    def _fifo_terms(self, name: str):
        """(empty, full, head, wp, rp) of get port ``name``'s FIFO."""
        n, q = self.fifo[name], self.q[name]
        pw, lo = n.bit_length(), n.bit_length() - 1
        wp, rp = T.var(q["wp"].name, pw), T.var(q["rp"].name, pw)
        head = T.var(q["m0"].name, q["m0"].w)
        for i in range(1, n):
            head = T.ite(T.eq(T.slice_(rp, 0, lo), T.const(i, lo)),
                         T.var(q[f"m{i}"].name, q[f"m{i}"].w), head)
        return T.eq(wp, rp), T.eq(T.xor(wp, rp), T.const(n, pw)), head, wp, rp

    def _gvalid(self, name: str) -> T.Term:
        """A get port has a beat: its FIFO is not empty, else its valid pin."""
        if name in self.fifo:
            return T.not_(self._fifo_terms(name)[0])
        return T.var(self.q[name]["valid"].name, 1)

    def _fifo_take(self, x: Xing, tgt) -> List[P.Stmt]:
        """The FIFO's head into ``tgt``; the read pointer moves on."""
        _, _, head, _, rp = self._fifo_terms(x.name)
        return self.assign(tgt, _Expr(head, False)) \
            + [P.Assign(self.q[x.name]["rp"], T.add(rp, T.const(1, rp.w)))]

    def _joinable(self, get: Xing, put: str) -> bool:
        """Fix 4g: get port ``get`` and put port ``put`` are std pin ports,
        the get port with no slot (fix 2); the put port as written or with a
        FIFO (depth >= 2: the join waits for its room, not its ready pin)."""
        if "2" not in self.fixes or put in self.xings or get.name in self.xings \
                or not get.pins or get.slot:
            return False
        x = self.ports.get(put) or self.api_port(put)
        return x is not None and x.dir == ir.SyncXingDir.TO_SYNC \
            and self.depths.get(put, 0) != 1

    def _join_wrap(self, s, ps: List[P.Stmt]) -> List[P.Stmt]:
        """Fix 4g: the wait of the site the get in ``ps`` opened, ahead of
        it: on the beat (when the guard holds) and the put's ready."""
        site = self.join_cur
        g = site["g"]
        if isinstance(s, ir.StmtIf):
            if len(ps) != 1 or not isinstance(ps[0], P.If):
                raise FromCoreError(f"{self.where}: joined get: an if that lowers to "
                                    "more than one if")
            guard = ps[0].cond
        else:
            guard = T.ONE
        gv = self._gvalid(g)
        pr = self._join_room(site["p"])
        site["guard"] = guard
        site["raise"] = P.Assign(site["j"], T.ONE)
        # fw_join marks the wait for the engines (sdc keeps a join's loop at 1 pass a cycle)
        wait = P.Loop(body=self.edge(), post=T.not_(T.and_(T.or_(T.not_(guard), gv), pr)),
                      attrs={"fw_join": site["j"].name})
        out = [site["raise"], wait] + ps + [P.Assign(site["j"], T.ZERO)]
        self.atomic.append((out[0], out[-1], f"{g}.get -> {site['p']}.put"))
        return out

    def _join_room(self, put: str) -> T.Term:
        """A joined put's room: its FIFO not full, else its ready pin."""
        if put in self.fifo:
            return T.not_(self._fifo_terms(put)[1])
        return T.var(self.q[put]["ready"].name, 1)

    def _is_held(self, e) -> bool:
        """``e`` names a held crossing (an error in it waits for its get)."""
        try:
            return self.xing(e).held
        except FromCoreError:
            return False

    def held_q_vars(self) -> Set[str]:
        return {self.q[n]["qd"].name for n in self.held_q}

    def _is_pins(self, name: str) -> bool:
        return name in self.ports and name not in self.xings

    def edge(self) -> List[P.Stmt]:
        # the update is filled in at the end (_Edge), once every crossing
        # the task uses is known
        return [P.Await(None), _Edge()]

    def edges(self, n) -> List[P.Stmt]:
        k = self.ex.const_int(n)
        if k is not None:
            if k < 0:
                raise FromCoreError(f"{self.where}: tick(this, {k})")
            return [s for _ in range(k) for s in self.edge()]
        nv = self.ex.val(n)
        c = self.new_var(f"tick{len(self.vars)}", nv.w, origin="tick count")
        ct = T.var(c.name, c.w)
        return [P.Assign(c, nv.t),
                P.Loop(body=self.edge() + [P.Assign(c, T.sub(ct, T.const(1, c.w)))],
                       pre=T.redor(ct))]

    # -- statements ----------------------------------------------------------
    def local(self, s: ir.StmtAnnAssign) -> P.Var:
        n = s.target.name
        w, sg = self.ty.bits(s.ir_type, f"local '{n}'")
        self.ltypes[n] = s.ir_type
        e = self.locals.get(n)
        if e is not None and e[0].w == w and e[1] == sg:
            return e[0]
        if n in self.held_x and self._is_held(self.held_x[n]):
            x = self.xing(self.held_x.pop(n))
            self.held.pop(n, None)
            if x.w != w:
                raise FromCoreError(f"{self.where}: local '{n}' ({w} bits) gets from held "
                                    f"crossing '{x.name}' ({x.w} bits)")
            q = self.qvars(x)
            self.locals[n] = (q["data"], sg, None)
            return q["data"]
        if n in self.held:
            x = self.xing(self.held.pop(n))
            if x.w == w and not x.pins:      # API ports keep theirs (B3.2 slot)
                q = self.qvars(x)
                if "qd" in q:
                    self.held_q.add(x.name)
                    self.locals[n] = (q["qd"], sg, None)
                    return q["qd"]
        v = self.new_var(n, w, origin=f"{self.where}: local {n}")
        v.attrs["fw_fact_width"] = (w, bool(sg))     # declared (Netlist.facts)
        self.locals[n] = (v, sg, None)
        return v

    def stmts(self, ss) -> List[P.Stmt]:
        out: List[P.Stmt] = []
        for i, s in enumerate(ss):
            nxt = ss[i + 1] if i + 1 < len(ss) else None
            if isinstance(s, ir.StmtAnnAssign) and isinstance(nxt, ir.StmtFor) \
                    and getattr(nxt.target, "name", None) == s.target.name \
                    and self._narrow(s, nxt):
                continue                     # declared by the loop (_for)
            join = self.join_at.get(id(s)) if self.join_cur is None else None
            if join is not None:
                self.join_arm = join         # the get ahead (in the if's arm) joins
            ps = self.stmt(s)
            if join is not None:
                self.join_arm = None
            if join is not None and self.join_cur is not None and self.join_cur["item"] is None \
                    and "raise" not in self.join_cur:
                ps = self._join_wrap(s, ps)
            _fill_loc(ps, _loc_str(getattr(s, "loc", None)))
            _loop_attrs(ps, s)
            out.extend(ps)
        return out

    def _narrow(self, decl: ir.StmtAnnAssign, s: ir.StmtFor) -> bool:
        """A loop index declared just before its loop, used only in it, with
        constant bounds, not written in the body: its own narrow register
        when the loop waits (a counter of the bits it needs)."""
        n = decl.target.name
        if not _waits(s.body) or n in self.locals or _writes(s.body, n):
            return False
        try:
            _, a, b, k = _range(self.ex, s)
        except FromCoreError:
            return False
        inner: Dict[str, int] = {}
        _refs(s.body, inner)
        # the declaration, the loop's target, its uses in the body
        if self.refs.get(n, 0) != 2 + inner.get(n, 0):
            return False
        w, sg = self.ty.bits(decl.ir_type, f"local '{n}'")
        trip = max(0, -(-(b - a) // k)) if k > 0 else max(0, -(-(a - b) // -k))
        last = a + trip * k
        if min(a, last) < 0:
            return False
        nw = max(1, max(a, last).bit_length())
        if nw >= w:
            return False
        v = self.new_var(n, nw, origin=f"{self.where}: loop index {n}")
        v.attrs["fw_fact_width"] = (w, bool(sg))     # declared, before narrowing
        self.locals[n] = (v, sg, lambda t, w=w: T.zext(t, w))
        return True

    def assign(self, tgt, val) -> List[P.Stmt]:
        if isinstance(tgt, ir.ExprRefField) or (
                isinstance(tgt, (ir.ExprSubscript, ir.ExprPartSelect))
                and _root_field(tgt) is not None):
            i = tgt.index if isinstance(tgt, ir.ExprRefField) else _root_field(tgt)
            v = self.field_var(i)
            root, upd = _target(self.ex, tgt, self._lookup)
            return [P.Assign(v, upd(T.var(v.name, v.w), val))]
        root, upd = _target(self.ex, tgt, self._lookup)
        e = self.locals.get(root)
        if e is None:
            raise FromCoreError(f"{self.where}: a write of '{root}' (not a local or a field) "
                                "is not lowered to RTL")
        v, s, rd = e
        cur = T.var(v.name, v.w)
        if rd is not None:              # a narrowed loop index: not written
            raise FromCoreError(f"{self.where}: a write of loop index '{root}'")
        return [P.Assign(v, upd(cur, val))]

    def stmt(self, s) -> List[P.Stmt]:
        ex = self.ex
        if isinstance(s, ir.StmtAnnAssign):
            n = s.target.name
            if s.value is not None and self.nwrites.get(n) == 1 and n not in self.locals:
                # a local that is only its constant initializer: a constant
                w, sg = self.ty.bits(s.ir_type, f"local '{n}'")
                try:
                    c = ex.assign_value(s.value, w)
                except FromCoreError:
                    c = None
                if c is not None and c.is_const:
                    self.locals[n] = (P.Var(n, w), sg, lambda t, c=c: c)
                    return []
            v = self.local(s)
            if s.value is None and (v.name in self.held_q_vars() or v.kind == "in"):
                return []                    # the queue item register (4a), a held port
            init = ex.assign_value(s.value, v.w) if s.value is not None else T.const(0, v.w)
            return [P.Assign(v, init)]
        if isinstance(s, (ir.StmtAssign, ir.StmtAugAssign)):
            if isinstance(s, ir.StmtAssign) and isinstance(s.value, ir.ExprAwait):
                raise FromCoreError(f"{self.where}: a blocking call's result is not "
                                    "lowered (an API port call, P5)")
            return self.assign(*_assign_parts(s))
        if isinstance(s, ir.StmtIf):
            c = ex.cond(s.test)
            self.pc.append(c)
            body = self.stmts(s.body)
            self.pc[-1] = T.not_(c)
            orelse = self.stmts(s.orelse)
            self.pc.pop()
            return [P.If(c, body, orelse)]
        if isinstance(s, ir.StmtIfChain):
            cs = [ex.cond(cl.test) for cl in s.clauses]
            bodies = []
            for i, cl in enumerate(s.clauses):
                self.pc.extend([T.not_(c) for c in cs[:i]] + [cs[i]])
                bodies.append(self.stmts(cl.body))
                del self.pc[len(self.pc) - i - 1:]
            self.pc.extend(T.not_(c) for c in cs)
            orelse = self.stmts(s.orelse)
            del self.pc[len(self.pc) - len(cs):]
            for c, b in reversed(list(zip(cs, bodies))):
                orelse = [P.If(c, b, orelse)]
            return orelse
        if isinstance(s, ir.StmtWhile):
            if not _waits(s.body):
                raise FromCoreError(f"{self.where}: a while loop that doesn't wait (a loop "
                                    "in one cycle needs a constant trip count: a for loop)")
            c = ex.cond(s.test)
            return [P.Loop(body=self.stmts(s.body), pre=None if c is T.ONE else c)]
        if isinstance(s, ir.StmtFor):
            return self._for(s)
        if isinstance(s, ir.StmtBreak):
            return [P.Break()]
        if isinstance(s, ir.StmtContinue):
            return [P.Continue()]
        if isinstance(s, ir.StmtPass):
            return []
        if isinstance(s, ir.StmtExpr):
            return self.expr_stmt(s.expr)
        if isinstance(s, ir.StmtFork):
            raise FromCoreError(f"{self.where}: fork/join is not lowered yet")
        if isinstance(s, ir.StmtReturn):
            raise FromCoreError(f"{self.where}: return from run() is not lowered yet")
        raise FromCoreError(f"{self.where}: statement {type(s).__name__} is not lowered to RTL")

    def _for(self, s: ir.StmtFor) -> List[P.Stmt]:
        ex = self.ex
        var, a, b, k = _range_exprs(ex, s)
        e = self.locals.get(var)
        if e is None:
            raise FromCoreError(f"{self.where}: loop variable '{var}' is not a local")
        v, sg, rd = e
        kv = ex.const_int(k)
        if kv is None or kv == 0:
            raise FromCoreError(f"{self.where}: a for loop with a variable step")
        if _writes(s.body, var):
            raise FromCoreError(f"{self.where}: a write of loop variable '{var}' in its loop")
        if _has_continue(s.body):
            raise FromCoreError(f"{self.where}: continue in a for loop is not lowered yet")
        vt = T.var(v.name, v.w)
        cur = Val(rd(vt) if rd else vt, sg)
        w = max(cur.w, ex.size(b)[0])
        sgn = sg and ex.size(b)[1]
        bt = ex.ctx(b, w, sgn)
        ct = ex._ext(cur, w, sgn)
        test = (T.slt if sgn else T.ult)(ct, bt) if kv > 0 else (T.slt if sgn else T.ult)(bt, ct)
        init = ex.assign_value(a, v.w)
        step = T.add(vt, T.const(kv, v.w)) if kv > 0 else T.sub(vt, T.const(-kv, v.w))
        # from the terms built here: evaluating the bounds again would add
        # terms to the table, which renumbers the emitted temporaries
        self._note_range(v, _cint(init, sg), _cint(bt, sgn), kv)
        if _waits(s.body):
            seg = self._segmented(s, var, v, sg, rd, a, b, kv, init, step, test)
            if seg is not None:
                return seg
        j = _step_ahead(s.body, var) if "1a" in self.fixes and _waits(s.body) else None
        if j is not None:
            # the step ahead of the trailing wait: the register holds the
            # next index across the edge, so a cycle starts on it (no adder
            # in front of what the body reads the index for)
            body = self.stmts(s.body[:j]) + [P.Assign(v, step)] + self.stmts(s.body[j:])
        else:
            body = self.stmts(s.body) + [P.Assign(v, step)]
        trip = None
        if not _waits(s.body):
            av, bv = ex.const_int(a), ex.const_int(b)
            if av is None or bv is None:
                raise FromCoreError(f"{self.where}: a for loop that doesn't wait must have "
                                    "constant bounds (it runs in one cycle)")
            trip = max(0, -(-(bv - av) // kv)) if kv > 0 else max(0, -(-(av - bv) // -kv))
        a0 = P.Assign(v, init)
        if trip is None:
            self.indices.append(v)
            if init.is_const:
                self.inits.append(a0)
        return [a0, P.Loop(body=body, pre=test, trip=trip)]

    def _note_range(self, v: P.Var, av: Optional[int], bv: Optional[int], kv: int) -> None:
        """Fact for the optimization IR (``Netlist.facts``): the values loop
        index ``v`` takes in a loop over constant bounds, the exit value
        included, as ``(lo, hi, step)``; one entry per loop, the lowering
        joins them."""
        if av is None or bv is None:
            return
        trip = max(0, -(-(bv - av) // kv)) if kv > 0 else max(0, -(-(av - bv) // -kv))
        last = av + trip * kv
        v.attrs.setdefault("fw_fact_range", []).append((min(av, last), max(av, last), abs(kv)))

    def _segmented(self, s, var, v, sg, rd, a, b, kv, init, step, test):
        """A ``for`` loop over constant bounds whose last statement waits
        only for some values of the index (``if (i != 15) tick(this)``, or
        every N passes): as a loop over cycles of N passes each, N copies of
        the body, the wait at the end of the last; the last cycle leaves the
        loop before its wait. None when the loop is not of that form (it is
        then a plain loop over cycles)."""
        ex = self.ex
        av, bv = ex.const_int(a), ex.const_int(b)
        if av is None or bv is None:
            return None
        body = list(s.body)
        if not body or _waits(body[:-1]):
            return None
        last = body[-1]
        if not isinstance(last, ir.StmtIf):
            return None
        if _waits(last.orelse) or not _waits(last.body):
            return None
        vals = list(range(av, bv, kv))
        if not vals or len(vals) > 1 << 16:
            return None
        w0 = Exprs(self.comp, None, self._field, self.where, self.ty, self.ltypes.get)
        taken = []
        for x in vals:
            def look(n, x=x):
                if n == var:
                    return Val(T.const(x, v.w if rd is None else 32), sg)
                return self._lookup(n)
            w0.lookup = look
            try:
                c = w0.cond(last.test)
            except FromCoreError:
                return None
            if not c.is_const:
                return None
            taken.append(bool(c.val))
        if all(taken):
            return None                  # every pass waits: a plain loop
        ends = [k for k, t in enumerate(taken) if t]
        if not ends:
            # no pass waits (the condition folds to false for every index,
            # as fw_des's with rounds_per_cycle 0): a loop that doesn't wait
            trip = max(0, -(-(bv - av) // kv)) if kv > 0 else max(0, -(-(av - bv) // -kv))
            return [P.Assign(v, init),
                    P.Loop(body=self.stmts(body[:-1] + list(last.orelse)) + [P.Assign(v, step)],
                           pre=test, trip=trip)]
        n = ends[0] + 1
        if len(vals) % n or ends != list(range(n - 1, len(vals) - 1, n)):
            return None
        # the passes of one cycle: n copies, the wait after the last, which
        # the last cycle skips (it leaves the loop at its last pass)
        lastv = T.const(vals[-1] & ((1 << v.w) - 1), v.w)
        vt = T.var(v.name, v.w)
        out: List[P.Stmt] = []
        for k in range(n):
            out += self.stmts(body[:-1])
            if k < n - 1:
                out += self.stmts(last.orelse) + [P.Assign(v, step)]
        out += [P.If(T.eq(vt, lastv), self.stmts(last.orelse) + [P.Assign(v, step), P.Break()],
                     [])]
        refs: Dict[str, int] = {}
        _refs(last.body, refs)
        if not refs.get(var) and not _has_break(last.body):
            # the step ahead of the wait (see _for): the index register
            # holds the next pass's index across the edge
            out += [P.Assign(v, step), *self.stmts(last.body)]
        else:
            out += [*self.stmts(last.body), P.Assign(v, step)]
        a0 = P.Assign(v, init)
        self.indices.append(v)
        if init.is_const:
            self.inits.append(a0)
        return [a0, P.Loop(body=out)]

    def expr_stmt(self, e) -> List[P.Stmt]:
        if isinstance(e, ir.ExprAwait) and isinstance(e.value, ir.ExprCall) \
                and isinstance(e.value.func, ir.ExprAttribute):
            c = e.value
            x = self.xing(c.func.value)
            m = c.func.attr
            if m == "get" and x.dir == ir.SyncXingDir.FROM_SYNC and len(c.args) == 1:
                return self.get(x, c.args[0])
            if m == "put" and x.dir == ir.SyncXingDir.TO_SYNC and len(c.args) == 1:
                return self.put(x, c.args[0])
            if m == "done" and x.held and not c.args:
                return self.release(x)
            raise FromCoreError(f"{self.where}: '{x.name}.{m}()' is not lowered yet "
                                "(get on a fw_from_sync, put on a fw_to_sync)")
        if _is_domain_op(e):
            name = e.func.name
            if not e.args or not (isinstance(e.args[0], ir.ExprRefLocal)
                                  and e.args[0].name == "this"):
                raise FromCoreError(f"{self.where}: {name}() of another object than this "
                                    "is not lowered")
            if name == "wait_reset_done":
                return []                    # run() starts after reset (R1)
            if name == "wait_assert":
                raise FromCoreError(f"{self.where}: wait_assert() is not lowered to RTL")
            n = e.args[1] if len(e.args) > 1 else ir.ExprConstant(value=1)
            return self.edges(n)
        if isinstance(e, ir.ExprAwait):
            raise FromCoreError(f"{self.where}: a blocking call is not lowered yet (an API "
                                "port call: run-lowering-plan.md P5)")
        if isinstance(e, ir.ExprCall) and isinstance(e.func, ir.ExprAttribute) \
                and e.func.attr == "done" and not e.args \
                and isinstance(e.func.value, ir.ExprHierarchical):
            x = self.xing(e.func.value)
            if x.held:
                return self.release(x)
        op = _nb_op(e)
        if op is not None and op[1] in ("load", "pop"):
            return self._nb_move(e, op[1])
        if isinstance(e, ir.ExprCall):
            self.ex.val(e)                   # a function call's value, discarded
            return []
        raise FromCoreError(f"{self.where}: expression statement {type(e).__name__}")

    # -- G-form channel ops (scoping §4 item 3) ---------------------------
    def _nb_port(self, e: ir.ExprCall, m: str) -> Xing:
        """The FIFO-form pin port of G-form op ``m``, its side checked."""
        x = self.xing(e.func.value)
        want = ir.SyncXingDir.FROM_SYNC if m in NB_GET else ir.SyncXingDir.TO_SYNC
        if not x.pins or x.dir != want:
            side = "a get (cons)" if m in NB_GET else "a put (prod)"
            raise FromCoreError(f"{self.where}: '{x.name}.{m}()' needs {side} std pin port",
                                code="FW-E-NB-PORT")
        self.qvars(x)
        if x.name not in self.fifo and x.name not in self.nb0 and x.name not in self.states:
            raise FromCoreError(f"{self.where}: '{x.name}.{m}()' on a port with no buffer",
                                code="FW-E-NB-PORT")
        return x

    def _nb_val(self, e: ir.ExprCall) -> Optional[Val]:
        """``ch.has()`` (FIFO not empty), ``ch.item()`` (its head),
        ``ch.room()`` (not full); None for any other call."""
        op = _nb_op(e)
        if op is None or op[1] in ("load", "pop"):
            return None
        if e.args:
            raise FromCoreError(f"{self.where}: '{op[0]}.{op[1]}()' with arguments")
        x = self._nb_port(e, op[1])
        if x.name in self.states:
            # 14.3b: no slot: room is the consumer's ready
            return Val(T.var(self.q[x.name]["ready"].name, 1), False)
        if x.name in self.nb0:
            # no buffer: the channel's own pins (a get port has no room)
            q = self.q[x.name]
            if x.name in self.halves:
                return Val(self._half_val(x.name, op[1]), False)
            if op[1] == "has":
                return Val(T.var(q["valid"].name, 1), False)
            return Val(T.var(q["data"].name, x.w), False)
        empty, full, head, _, _ = self._fifo_terms(x.name)
        room = T.not_(full)
        if x.name in self.pipes:
            # 14.3: 1-slot full-rate: the slot also has room when the consumer
            # takes its item at this edge (ready pin; update() moves rp on)
            room = T.or_(room, T.var(self.q[x.name]["ready"].name, 1))
        return Val({"has": T.not_(empty), "room": room, "item": head}[op[1]], False)

    def _half_val(self, name: str, op: str) -> T.Term:
        """16.2a: has()/item() of half-slot port ``name``: the valid flag;
        the data pins with the kept fields' bits from their registers."""
        q = self.q[name]
        if op == "has":
            return T.var(q["hv"].name, 1)
        d = T.var(q["data"].name, q["data"].w)
        regs = sorted((v.attrs["fw_half_lo"], v) for k, v in q.items() if k.startswith("h_"))
        parts, at = [], 0
        for lo, v in regs:
            if lo > at:
                parts.append(T.slice_(d, at, lo - at))
            parts.append(T.var(v.name, v.w))
            at = lo + v.w
        if at < d.w:
            parts.append(T.slice_(d, at, d.w - at))
        return T.concat(*reversed(parts))

    def _half_update(self, name: str) -> P.Stmt:
        """16.2a: the half slot's change at the edge: emptied by a pop (the
        ready net, which only a pop under has() drives), else loaded while
        the pins give an item."""
        q = self.q[name]
        d = T.var(q["data"].name, q["data"].w)
        hv = q["hv"]
        load = [P.Assign(hv, T.ONE, nb=True)]
        for k, v in q.items():
            if k.startswith("h_"):
                load.append(P.Assign(v, T.slice_(d, v.attrs["fw_half_lo"], v.w), nb=True))
        return P.If(T.var(f"{name}_ready", 1), [P.Assign(hv, T.ZERO, nb=True)],
                    [P.If(T.and_(T.var(q["valid"].name, 1), T.not_(T.var(hv.name, 1))), load)])

    def _nb_move(self, e: ir.ExprCall, m: str) -> List[P.Stmt]:
        """``ch.pop()``: the read pointer moves on; ``ch.load(v)``: ``v``
        into the entry at the write pointer, which moves on. No wait: the
        action's guard checked has/room. One atomic region each, as a
        get's or put's handshake."""
        x = self._nb_port(e, m)
        q = self.qvars(x)
        if x.name in self.states:
            # 14.3b: nothing stored; valid/data are built from each load's
            # path condition and item at its marker (_put0_pins)
            if len(e.args) != 1:
                raise FromCoreError(f"{self.where}: '{x.name}.load()' takes one item")
            loads = self.put0.setdefault(x.name, [])
            item = self.ex.assign_value(e.args[0], x.w, getattr(x, "dtype", None))
            loads.append((T.and_(*self.pc) if self.pc else T.ONE, item))
            return [P.Assign(P.Var(f"{_POP0}{x.name}.{len(loads) - 1}", 1, "net"),
                             T.var(_POP0, 1))]
        if x.name in self.nb0:
            # no buffer: ready in this cycle, when the pop's path holds
            # (_pop0_ready); nothing to change. A marker (stripped once the
            # ready is built) keeps the pop's place in the cycle, where its
            # path condition's locals have their values (11.4)
            if e.args:
                raise FromCoreError(f"{self.where}: '{x.name}.pop()' with arguments")
            conds = self.pop0.setdefault(x.name, [])
            conds.append(T.and_(*self.pc) if self.pc else T.ONE)
            return [P.Assign(P.Var(f"{_POP0}{x.name}.{len(conds) - 1}", 1, "net"),
                             T.var(_POP0, 1))]
        n, (_, _, _, wp, rp) = self.fifo[x.name], self._fifo_terms(x.name)
        if m == "pop":
            if e.args:
                raise FromCoreError(f"{self.where}: '{x.name}.pop()' with arguments")
            out: List[P.Stmt] = [P.Assign(q["rp"], T.add(rp, T.const(1, rp.w)))]
        else:
            if len(e.args) != 1:
                raise FromCoreError(f"{self.where}: '{x.name}.load()' takes one item")
            lo = n.bit_length() - 1
            v = self.new_var(f"{x.name}_li{len(self.vars)}", x.w, origin=f"{x.name}: loaded item")
            out = [P.Assign(v, self.ex.assign_value(e.args[0], x.w, getattr(x, "dtype", None)))]
            for i in range(n):
                a = P.Assign(q[f"m{i}"], T.var(v.name, x.w))
                out.append(a if n == 1 else P.If(T.eq(T.slice_(wp, 0, lo), T.const(i, lo)), [a]))
            out.append(P.Assign(q["wp"], T.add(wp, T.const(1, wp.w))))
        self.atomic.append((out[0], out[-1], f"{x.name}.{m}"))
        return out

    def get(self, x: Xing, tgt) -> List[P.Stmt]:
        q = self.qvars(x)
        if x.held:
            # the next get closes an open window; the item is taken at the
            # edge after valid is seen (ready = a get waits), where the
            # window opens: busy rises at that edge
            if not (isinstance(tgt, ir.ExprRefLocal) and tgt.name in self.locals
                    and self.locals[tgt.name][0] is q["data"]):
                raise FromCoreError(
                    f"{self.where}: the local a held crossing '{x.name}' gets into is "
                    "read-only (written elsewhere, or not a local)", code="FW-E-HELD-WRITE")
            return [P.Assign(q["busy"], T.ZERO), P.Assign(q["w"], T.ONE),
                    P.Loop(body=self.edge(), post=T.not_(T.var(q["valid"].name, 1))),
                    P.Assign(q["w"], T.ZERO), P.Assign(q["busy"], T.ONE)]
        if self.fuse_next is not None:
            if self.fuse_next != x.name:
                raise FromCoreError(f"{self.where}: fused put waits for '{self.fuse_next}', "
                                    f"not '{x.name}'")
            # 4f: the put before raised ready; one wait for the response
            self.fuse_next = None
            return [P.Loop(body=self.edge(), post=T.not_(T.var(q["valid"].name, 1)))] \
                + self.assign(tgt, _Expr(T.var(q["data"].name, q["data"].w), False)) \
                + [P.Assign(q["w"], T.ZERO)]
        p, self.join_arm = self.join_arm, None
        if p is not None and "qv" not in q and self._joinable(x, p):
            # 4g: the wait is ahead of this get (_join_wrap), on the beat
            # and the put's room; the get only takes the beat
            self.qvars(self.ports[p])
            self.join_cur = {"g": x.name, "p": p, "item": None,
                             "j": self.new_var(f"{x.name}_j{len(self.join_sites)}", 1,
                                               origin=f"{x.name}: joined get -> {p} waits")}
            self.join_sites.append(self.join_cur)
            self.join_gets.add(x.name)
            if x.name in self.fifo:
                return self._fifo_take(x, tgt)
            return self.assign(tgt, _Expr(T.var(q["data"].name, q["data"].w), False))
        self.plain_gets.add(x.name)
        if x.name in self.fifo:
            # an edge (one beat a port a cycle), then on until the FIFO has one
            return [P.Loop(body=self.edge(), post=self._fifo_terms(x.name)[0])] \
                + self._fifo_take(x, tgt)
        if "qv" not in q:
            # a pin get port (fw_rv_get_ep's timing, no queue): ready (= w)
            # rises at the edge after the get is reached, and the item is
            # taken from the pins at the first edge after that with valid.
            # The same as the queue's form, whose queue is empty at every
            # edge: it is loaded only while a get waits, and taken at once
            out = [P.Assign(q["w"], T.ONE),
                   P.Loop(body=self.edge(), post=T.not_(T.var(q["valid"].name, 1)))] \
                + self.assign(tgt, _Expr(T.var(q["data"].name, q["data"].w), False)) \
                + [P.Assign(q["w"], T.ZERO)]
            self.atomic.append((out[0], out[-1], f"{x.name}.get"))
            return out
        qv = T.var(q["qv"].name, 1)
        wait = P.Loop(body=[P.Assign(q["w"], T.ONE)] + self.edge(), pre=T.not_(qv))
        data = _Expr(T.var(q["qd"].name, q["qd"].w), False)
        if isinstance(tgt, ir.ExprRefLocal) and tgt.name in self.locals \
                and self.locals[tgt.name][0] is q["qd"]:
            return [wait, P.Assign(q["qv"], T.ZERO), P.Assign(q["w"], T.ZERO)]
        return [wait] + self.assign(tgt, data) + [P.Assign(q["qv"], T.ZERO),
                                                  P.Assign(q["w"], T.ZERO)]

    def release(self, x: Xing) -> List[P.Stmt]:
        """A held crossing's window closes: busy falls at the next edge."""
        return [P.Assign(self.qvars(x)["busy"], T.ZERO)]

    def put(self, x: Xing, val) -> List[P.Stmt]:
        # No wait for room first: the task is the crossing's only putter
        # and a depth-1 put returns once its item is taken, so the queue is
        # empty at every put.
        q = self.qvars(x)
        site = self.join_cur
        if site is not None and site["p"] == x.name and site["item"] is None \
                and x.name in self.fifo:
            # 4g with a FIFO put: the wait ahead of the get waited for room;
            # the item goes in at the write pointer at the beat
            n, (_, _, _, wp, _) = self.fifo[x.name], self._fifo_terms(x.name)
            lo = n.bit_length() - 1
            v = self.new_var(f"{x.name}_fi{len(self.vars)}", x.w, origin=f"{x.name}: FIFO item")
            site["item"] = item = P.Assign(v, self.ex.assign_value(val, x.w, getattr(x, "dtype", None)))
            site["fifo"] = True
            self.join_cur = None
            out: List[P.Stmt] = [item]
            for i in range(n):
                out.append(P.If(T.eq(T.slice_(wp, 0, lo), T.const(i, lo)),
                                [P.Assign(q[f"m{i}"], T.var(v.name, x.w))]))
            return out + [P.Assign(q["wp"], T.add(wp, T.const(1, wp.w)))]
        if site is not None and site["p"] == x.name and site["item"] is None:
            # 4g: the wait ahead of the get waited for this put's ready;
            # the item is forwarded to the data pin (_forward_joins)
            v = self.new_var(f"{x.name}_ji{len(self.vars)}", x.w, origin=f"{x.name}: joined item")
            site["item"] = item = P.Assign(v, self.ex.assign_value(val, x.w, getattr(x, "dtype", None)))
            self.join_cur = None
            return [item]
        if x.name in self.fifo:
            # an edge (one beat a port a cycle), then on until the FIFO has
            # room; the item goes in at the write pointer
            n, (_, full, _, wp, _) = self.fifo[x.name], self._fifo_terms(x.name)
            lo = n.bit_length() - 1
            v = self.new_var(f"{x.name}_fi{len(self.vars)}", x.w, origin=f"{x.name}: FIFO item")
            out: List[P.Stmt] = [P.Loop(body=self.edge(), post=full),
                                 P.Assign(v, self.ex.assign_value(val, x.w, getattr(x, "dtype", None)))]
            for i in range(n):
                out.append(P.If(T.eq(T.slice_(wp, 0, lo), T.const(i, lo)),
                                [P.Assign(q[f"m{i}"], T.var(v.name, x.w))]))
            return out + [P.Assign(q["wp"], T.add(wp, T.const(1, wp.w)))]
        qv = T.var(q["qv"].name, 1)
        item = P.Assign(q["qd"], self.ex.assign_value(val, x.w, getattr(x, "dtype", None)))
        self.put_sites.setdefault(x.name, []).append(item)
        g = next((g for g, p in self.fused.items() if p == x.name and self._fuses(g)), None)
        if g is not None:
            # 4f: the get just after waits for both; the request is taken
            # (the update clears qv) at or before the response's edge. The
            # item stays last, ahead of that wait (_forward_puts)
            gq = self.qvars(self.ports.get(g) or self.api_port(g))
            self.fuse_next = g
            return [P.Assign(gq["w"], T.ONE), P.Assign(q["qv"], T.ONE), item]
        if self._posted(x):
            # depth 1: an edge (one beat a port a cycle), then on until the
            # slot is free (the update frees it at the edge its item is
            # taken); load it and go on while the item waits
            out = [P.Loop(body=self.edge(), post=qv), P.Assign(q["qv"], T.ONE), item]
            self.atomic.append((out[1], item, f"{x.name}.put"))
            return out
        out = [P.Assign(q["qv"], T.ONE), item, P.Loop(body=self.edge(), post=qv)]
        # through the wait: a forwarded item's data pin is defined only there
        self.atomic.append((out[0], None, f"{x.name}.put"))
        return out

    def _posted(self, x: Xing) -> bool:
        """``x`` is a put port given depth 1 (task_design ``depths``)."""
        n = self.depths.get(x.name, 0)
        if not n:
            return False
        if not x.pins or x.dir != ir.SyncXingDir.TO_SYNC or x.name in self.xings:
            raise FromCoreError(f"{self.where}: depth {n} on '{x.name}': only on a std pin "
                                "port", code="FW-E-EMIT-DEPTH")
        return n == 1

    def _pop0_ready(self, name: str) -> T.Term:
        """Ready of depth-0 get port ``name``: some pop's path condition,
        a net of the cycle's start state. Each pop's condition is evaluated
        at its marker (_nb_move): the loop body's blocking assigns before it
        (through ifs, as muxes) are replaced by their terms (11.4: run
        lowering's in-cycle locals, e.g. run_last, run_beat_f). What remains
        may read a local only as the loop carries it: read before any write in
        the iteration, it holds the previous iteration's value, a register,
        and before the first iteration its initial value (checked)."""
        conds = self.pop0.get(name)
        if not conds:
            return T.ZERO
        return T.or_(*self._at_markers(name, conds, "pop"))

    def _put0_pins(self, x) -> list:
        """14.3b: valid and data of put-from-state port ``x``: each load's
        path condition (ready taken as 1: AXI's valid must not wait for
        ready) and item, as terms of the cycle's start state. That they hold
        until ready is the G-form loan check's (loans.put_from_state)."""
        loads = self.put0.get(x.name) or []
        if not loads:
            return [("valid", T.ZERO), ("data", T.const(0, x.w))]
        rdy = {T.var(self.q[x.name]["ready"].name, 1): T.ONE}
        terms = self._at_markers(x.name, [c for c, _ in loads], "load")
        items = self._at_markers(x.name, [i for _, i in loads], "load")
        conds = [T.substitute(c, rdy) for c in terms]
        data = items[-1]
        for c, i in zip(conds[-2::-1], items[-2::-1]):
            data = T.ite(c, i, data)
        # 15.2: an input ready may drop before its handshake (AXI); valid or
        # data that read one (a depth-0 or 1p put's room) would not hold
        rin = {q["ready"].name: n for n, q in self.q.items()
               if n != x.name and "ready" in q and q["ready"].kind == "in"}
        hit = sorted({rin[v.name] for t in conds + [data] for v in T.leaves(t) if v.name in rin})
        if hit:
            raise FromCoreError(f"{self.where}: put from state on {x.name}: valid or data "
                                f"reads {hit[0]}'s ready (its room may drop before the "
                                "handshake)", code="FW-E-EMIT-DEPTH")
        return [("valid", T.or_(*conds)), ("data", data)]

    def _at_markers(self, name: str, conds: list, what: str) -> list:
        """Terms ``conds[k]`` as of marker k of port ``name`` (see
        _pop0_ready), checked to read no value computed in the cycle."""
        loop = next((s for s in self.body if isinstance(s, P.Loop)), None)
        pre = self.body[:self.body.index(loop)] if loop is not None else []
        found: Dict[int, Dict[T.Term, T.Term]] = {}
        _pop0_walk(loop.body if loop is not None else [], {}, f"{_POP0}{name}.", found, [False])
        rdy = []
        for k, c in enumerate(conds):
            env = found.get(k)
            if env is None:
                raise FromCoreError(f"{self.where}: '{name}.{what}()' (depth 0) not in the "
                                    "loop's first cycle", code="FW-E-NB-PORT")
            rdy.append(T.substitute(c, env) if env else c)
        local = {v.name: v for v, _, _ in self.locals.values()}
        init = _pop0_init(pre)
        bad = sorted({v.name[len(_POP0_DIRTY):] if v.name.startswith(_POP0_DIRTY) else v.name
                      for r in rdy for v in T.leaves(r) if v.name.startswith(_POP0_DIRTY)
                      or (v.name in local
                          and not (v.name in init and init[v.name] == local[v.name].init))})
        if bad:
            raise FromCoreError(f"{self.where}: '{name}.{what}()' (depth 0) under a condition "
                                f"on a value computed in the cycle ({', '.join(bad)})",
                                code="FW-E-NB-PORT")
        return rdy

    def _pins(self, d: P.Design, x: Xing, q: Dict[str, P.Var]) -> None:
        """The pins of API port ``x``: std's pin endpoint on the queue
        (``fw_rv_get_ep``: ``ready`` while a get waits, the beat given at
        ``valid && ready``; ``fw_rv_initiator``: ``valid``/``data`` while a
        put waits, taken at ``valid && ready``)."""
        if x.dir == ir.SyncXingDir.FROM_SYNC and x.slot and "qv" in q:
            nets = [("ready", T.not_(T.var(q["qv"].name, 1)))]
            ins = [("valid", 1, None), ("data", x.w, x.dtype)]
        elif x.name in self.fifo and x.dir != ir.SyncXingDir.FROM_SYNC:
            empty, _, head, _, _ = self._fifo_terms(x.name)
            nets = [("valid", T.not_(empty)), ("data", head)]
            ins = [("ready", 1, None)]
        elif x.name in self.states:
            nets = self._put0_pins(x)
            ins = [("ready", 1, None)]
        elif x.name in self.nb0:
            nets = [("ready", self._pop0_ready(x.name))]
            ins = [("valid", 1, None), ("data", x.w, x.dtype)]
        elif x.dir == ir.SyncXingDir.FROM_SYNC and x.name in self.fifo:
            nets = [("ready", T.not_(self._fifo_terms(x.name)[1]))]
            ins = [("valid", 1, None), ("data", x.w, x.dtype)]
        elif x.dir == ir.SyncXingDir.FROM_SYNC:
            rdy = T.var(q["w"].name, 1) if "w" in q else T.ZERO
            for st in self.join_sites:
                if st["g"] == x.name:
                    # 4g: a site's wait, the guard, and the put has room
                    rdy = T.or_(rdy, T.and_(T.var(st["j"].name, 1), st["guard"],
                                            self._join_room(st["p"])))
            nets = [("ready", rdy)]
            ins = [("valid", 1, None), ("data", x.w, x.dtype)]
        elif any(st["p"] == x.name for st in self.join_sites):
            # 4g: a site's wait, and the get has a beat (or the guard is
            # off); data the site's item, else the plain puts' item
            sites = [st for st in self.join_sites if st["p"] == x.name]
            valid = T.var(q["qv"].name, 1) if "qv" in q else T.ZERO
            data = self.fwd.get(x.name) or (T.var(q["qd"].name, x.w) if "qd" in q
                                            else sites[-1]["t"])
            for st in reversed(sites):
                j = T.var(st["j"].name, 1)
                gv = self._gvalid(st["g"])
                valid = T.or_(valid, T.and_(j, T.or_(T.not_(st["guard"]), gv)))
                data = T.ite(j, st["t"], data) if data is not st["t"] else data
            nets = [("valid", valid), ("data", data)]
            ins = [("ready", 1, None)]
        else:
            qv = T.var(q["qv"].name, 1)
            nets = [("valid", qv), ("data", self.fwd.get(x.name)
                                    or T.var(q["qd"].name, x.w))]
            ins = [("ready", 1, None)]
        for role, t in nets:
            nv = P.Var(f"{x.name}_{role}", t.w, "net")
            if role == "data" and x.name in self.fwd \
                    and not any(st["p"] == x.name for st in self.join_sites):
                nv.attrs["fw_observed_at_awaits"] = True
            nv.attrs["fw_fact_endpoint"] = (x.name, "get" if x.dir == ir.SyncXingDir.FROM_SYNC
                                            else "put", "pin", role)
            d.vars.append(nv)
            d.assigns.append(P.Assign(nv, t))
            self.out.pins.append(Pin(nv.name, x.name, role, t.w, True,
                                     x.dtype if role == "data" else None))
        for role, w, dt in ins:
            self.out.pins.append(Pin(f"{x.name}_{role}", x.name, role, w, False, dt))
        self.out.pins.sort(key=lambda p: (p.port, ("valid", "ready", "data").index(p.role)))

    def _forward_puts(self, body: List[P.Stmt]) -> None:
        """A put port on pins whose put's item is, at the put, a function
        of registers that hold until the put returns: its data pin is that
        function, combinational, and the item needs no register.

        The item's term is taken back through the assignments just before
        the put in the same block (``y = des_fp(lr)``: ``fp(lr)``) where
        that keeps it exact (``_forward``). It qualifies when it reads only
        registers that nothing in the put's wait writes (the wait runs only
        the crossings' update), so its value at every edge of the wait is
        the item's. ``valid`` is the queue's, as before; ``data`` differs
        only while ``valid`` is low (fw_rv_initiator's data is not defined
        there): the data net is observed only at the wait's await
        (``Await.observe``), so the registers it reads are free elsewhere.

        Several put sites (fix 4b), each qualifying: a site register, set
        where the item was, says which put waits, and the data net is the
        sites' terms by it; each wait observes its own term and the site
        register. Sites with the same term share one value of it."""
        queues = {v.name for q in self.q.values() for v in q.values()}
        # a held queue's item (4a) loads only while its get waits (the
        # update's load is gated by that), so it holds through a put's wait
        held = self.held_q_vars() if "4b" in self.fixes else set()
        queues -= held
        kinds = {v.name: v.kind for v in self.vars}
        for name, items in self.put_sites.items():
            x = self.ports.get(name)
            if x is None or not self._is_pins(name) or not items \
                    or (len(items) != 1 and "4b" not in self.fixes) \
                    or self.depths.get(name, 0):
                # a posted put's (depth) item is a register: the code after
                # the put runs while it waits
                continue
            terms: List[T.Term] = []
            for item in items:
                site = _find(body, item)
                if site is None:
                    break
                lst, k = site
                if k + 1 >= len(lst) or not isinstance(lst[k + 1], P.Loop):
                    break
                j = k
                while j > 0 and isinstance(lst[j - 1], P.Assign):
                    j -= 1
                wait: Set[str] = set()
                _assigned(lst[k + 1].body, wait)
                wait -= held
                cands = [_forward_all(item.value, lst, j, k)] if "4b" in self.fixes else []
                cands.append(_forward(item.value, lst, j, k))
                t = next((c for c in cands if c is not None and not any(
                    kinds.get(v.name) != "reg" or v.name in wait or v.name in queues
                    for v in T.leaves(c))), None)
                if t is None:
                    break
                terms.append(t)
            else:
                self._forward_port(name, body, items, terms)

    def _atomic(self, body: List[P.Stmt]) -> None:
        """Each handshake sequence (``self.atomic``) as a call region: an
        engine adds edges before or after it, never inside (an edge there
        would hold ready, valid or a join flag up a cycle longer than the
        code takes the beat, or show valid before the data). A last
        statement gone (a forwarded item) leaves the first alone."""
        for first, last, label in self.atomic:
            site = _find(body, first)
            if site is None:
                continue
            lst, i = site
            # last None: through the next loop (a put's wait)
            j = next((k for k in range(i, len(lst)) if lst[k] is last
                      or (last is None and isinstance(lst[k], P.Loop))), i)
            lst[i:j + 1] = [P.Region(timed=True, body=lst[i:j + 1], call=label,
                                     origin=f"{self.where}: {label}")]

    def _forward_joins(self, body: List[P.Stmt]) -> None:
        """Fix 4g: a site's item, taken back through what lies between its
        wait and its put (assignments, the guarded get's if), is a function
        of the get's data pin and of registers the wait does not write: the
        put's data pin at that wait (observed there). Its item register
        goes."""
        kinds = {v.name: v.kind for v in self.vars}
        drop: Set[str] = set()
        for st in self.join_sites:
            name, item = st["p"], st["item"]
            if item is None or "raise" not in st:
                raise FromCoreError(f"{self.where}: joined get on '{st['g']}' without its put")
            if st.get("fifo"):
                # a FIFO put's item is written at the beat (put): only the
                # guard, on the get's ready pin, must hold at the wait
                site = _find(body, st["raise"])
                lst, i = site if site is not None else (None, -1)
                if lst is None or i + 1 >= len(lst) or not isinstance(lst[i + 1], P.Loop):
                    raise FromCoreError(f"{self.where}: joined get on '{st['g']}': no wait")
                wr: Set[str] = set()
                _assigned(lst[i + 1].body, wr, nb=False)
                gdata = self.q[st["g"]]["data"].name if "data" in self.q[st["g"]] else None
                bad = [v.name for v in T.leaves(st["guard"]) if v.name != gdata
                       and (kinds.get(v.name) != "reg" or v.name in wr)]
                if bad:
                    raise FromCoreError(f"{self.where}: joined put on '{name}': its guard "
                                        f"reads {', '.join(sorted(set(bad)))}, which do not "
                                        "hold at the wait")
                continue
            site = _find(body, item)
            lst, k = site if site is not None else (None, -1)
            i = next((n for n, x in enumerate(lst or []) if x is st["raise"]), None)
            t = _backsub(item.value, lst[i + 2:k]) if i is not None and i + 2 <= k \
                and isinstance(lst[i + 1], P.Loop) else None
            if t is None:
                raise FromCoreError(f"{self.where}: joined put on '{name}': only "
                                    "assignments may come between its get and it")
            wait = lst[i + 1]
            gdata = self.q[st["g"]]["data"].name
            wr: Set[str] = set()
            _assigned(wait.body, wr, nb=False)    # a load at the edge (nb) is seen after it
            bad = [v.name for v in set(T.leaves(t)) | set(T.leaves(st["guard"])) if v.name != gdata
                   and (kinds.get(v.name) != "reg" or v.name in wr)]
            if bad:
                raise FromCoreError(f"{self.where}: joined put on '{name}': its item or "
                                    f"guard reads {', '.join(sorted(set(bad)))}, which do not "
                                    "hold at the wait (not the get's beat or a register)")
            del lst[k]
            for a in wait.body:
                if isinstance(a, P.Await):
                    a.observe.append(t)
            st["t"] = t
            drop.add(item.var.name)
        self.vars = [v for v in self.vars if v.name not in drop]
        self.out.internal -= drop

    def _forward_port(self, name: str, body: List[P.Stmt], items: List[P.Assign],
                      terms: List[T.Term]) -> None:
        uniq: List[T.Term] = []
        for t in terms:
            if t not in uniq:
                uniq.append(t)
        sel = None
        if len(uniq) > 1:
            sel = self.new_var(f"{name}_site", (len(uniq) - 1).bit_length())
        for item, t in zip(items, terms):
            lst, k = _find(body, item)
            if sel is None:
                del lst[k]
                obs = [t]
            else:
                lst[k] = P.Assign(sel, T.const(uniq.index(t), sel.w))
                k += 1
                obs = [T.var(sel.name, sel.w), t]
            # observed (data pin) only while the put waits: the registers
            # it reads are free elsewhere (proc.lower's hold_free)
            for st in lst[k].body:
                if isinstance(st, P.Await):
                    st.observe.extend(obs)
        data = uniq[-1]
        for i in range(len(uniq) - 2, -1, -1):
            data = T.ite(T.eq(T.var(sel.name, sel.w), T.const(i, sel.w)), uniq[i], data)
        qd = self.q[name]["qd"]
        self.vars = [v for v in self.vars if v is not qd]
        self.out.internal.discard(qd.name)
        self.fwd[name] = data

    def _hoist_inits(self, body: List[P.Stmt]) -> None:
        """A waiting loop's index (a register) set to a constant after a wait
        that does not touch it (``get(r); ...; for (i = 0; ...)``): the
        assignment moves ahead of that wait, so the register already holds
        the constant in the cycle the loop starts. The first pass then reads
        the register, as every other pass does, rather than a mux between
        the constant and the register where the two paths join."""
        for a in self.inits:
            site = _find(body, a)
            if site is None:
                continue
            lst, k = site
            j = k
            while j > 0:
                s = lst[j - 1]
                if _touches(s, a.var.name):
                    break
                j -= 1
                if isinstance(s, P.Loop) and _has_await(s.body):
                    break                    # moved ahead of one wait: enough
            else:
                continue
            if j < k and isinstance(lst[j], P.Loop) and _has_await(lst[j].body):
                del lst[k]
                lst.insert(j, a)

    def _shadow_indices(self, body: List[P.Stmt]) -> None:
        """Values a waiting loop's code computes from its index alone and
        narrower than it (a table read at ``16 - i``, a test ``i == 0``):
        each is a register of its own, set wherever the index is set, from
        the index's new value. A cycle then reads it from a flop, not
        through logic after the index's flop (the key schedule's shift
        amount in fw_des: the logic moves to the index's update, off the
        round's path). Exact: the index is written only by these
        assignments, so the shadow equals its function of the index at
        every read, and its reset value is that of the index's."""
        done: Set[str] = set()
        for v in self.indices:
            if v.name in done or v.kind != "reg":
                continue
            done.add(v.name)
            vt = T.var(v.name, v.w)
            shadows: Dict[T.Term, P.Var] = {}
            only_m: Dict[T.Term, bool] = {}
            memo: Dict[T.Term, T.Term] = {}

            def only(t: T.Term) -> bool:
                r = only_m.get(t)
                if r is None:
                    r = t == vt if t.op == "var" else all(only(a) for a in t.args)
                    only_m[t] = r
                return r

            def sub(t: T.Term) -> T.Term:
                r = memo.get(t)
                if r is not None:
                    return r
                if not t.args:
                    r = t
                elif only(t) and t.w < v.w and t.op != "slice":
                    sh = shadows.get(t)
                    if sh is None:
                        k = T.substitute(t, {vt: T.const(v.init, v.w)})
                        sh = self.new_var(f"{v.name[len(self.prefix):]}_sh{len(shadows)}",
                                          t.w, origin=f"from loop index {v.name}")
                        sh.init = k.val if k.is_const else 0
                        shadows[t] = sh
                    r = T.var(sh.name, sh.w)
                else:
                    args = [sub(a) for a in t.args]
                    r = T.rebuild(t, args) if any(x is not y for x, y in
                                                  zip(args, t.args)) else t
                memo[t] = r
                return r

            def walk(ss: List[P.Stmt]) -> None:
                for st in ss:
                    if isinstance(st, P.Assign):
                        if st.var is not v:
                            st.value = sub(st.value)
                    elif isinstance(st, P.If):
                        st.cond = sub(st.cond)
                        walk(st.then)
                        walk(st.orelse)
                    elif isinstance(st, P.Loop):
                        st.pre = sub(st.pre) if st.pre is not None else None
                        st.post = sub(st.post) if st.post is not None else None
                        walk(st.body)
                    elif isinstance(st, P.Await) and st.cond is not None:
                        st.cond = sub(st.cond)
                    elif isinstance(st, P.Region):
                        walk(st.body)
            walk(body)
            if not shadows:
                continue

            def upd(ss: List[P.Stmt]) -> None:
                i = 0
                while i < len(ss):
                    st = ss[i]
                    if isinstance(st, P.Assign) and st.var is v:
                        # before the index's write: both from its old value
                        new = [P.Assign(sh, T.substitute(f, {vt: st.value}))
                               for f, sh in shadows.items()]
                        ss[i:i] = new
                        i += len(new)
                    elif isinstance(st, P.If):
                        upd(st.then)
                        upd(st.orelse)
                    elif isinstance(st, (P.Loop, P.Region)):
                        upd(st.body)
                    i += 1
            upd(body)

    # -- the design ----------------------------------------------------------
    def design(self, clock: str, reset: str) -> TaskDesign:
        body = [P.Await(None, initial=True), _Edge()] + self.stmts(self.block.body)
        for p in {st["p"] for st in self.join_sites} - set(self.put_sites) - set(self.fifo):
            # 4g: a put port with only joined puts has no slot
            q = self.q[p]
            gone = {q.pop("qv").name, q.pop("qd").name}
            self.vars = [v for v in self.vars if v.name not in gone]
            self.out.internal -= gone
        for g in self.join_gets - self.plain_gets - set(self.fifo):
            # 4g: a get port with only joined gets has no wait flag of its own
            gone = {self.q[g].pop("w").name}
            self.vars = [v for v in self.vars if v.name not in gone]
            self.out.internal -= gone
        upd = self.update()
        for u in upd:
            if isinstance(u, P.If):
                u.update = True
        body = _fill(body, upd)
        if "2" in self.fixes:
            self._forward_puts(body)
        if self.join_sites:
            self._forward_joins(body)
        if "3a" in self.fixes:
            self._hoist_inits(body)
        if "3b" in self.fixes:
            self._shadow_indices(body)
        self._atomic(body)
        self.body = body
        clk, rst = P.Var(clock, 1, "in"), P.Var(reset, 1, "in")
        d = P.Design(f"{self.comp.name}_{self.block.name}", clk, rst,
                     vars=[clk, rst] + self.vars)
        for name, q in self.q.items():
            if self._is_pins(name):
                self._pins(d, self.ports[name], q)
                continue
            x = self.xings[name]
            nets = []
            if x.held:
                nets.append(("ready", T.var(q["w"].name, 1)))
                if "wait" in x.ports:
                    nets.append(("wait", T.var(q["w"].name, 1)))
                if "busy" in x.ports:
                    nets.append(("busy", T.var(q["busy"].name, 1)))
            elif x.dir == ir.SyncXingDir.FROM_SYNC:
                qv = T.var(q["qv"].name, 1)
                rdy = T.not_(qv)
                if name in self.held_q:      # loads only while a get waits (4a)
                    rdy = T.and_(T.var(q["w"].name, 1), rdy)
                nets.append(("ready", rdy))
                if "wait" in x.ports:
                    nets.append(("wait", T.and_(T.var(q["w"].name, 1), T.not_(qv))))
            else:
                qv = T.var(q["qv"].name, 1)
                nets += [("valid", qv), ("data", T.var(q["qd"].name, x.w))]
            for role, t in nets:
                i = x.ports[role]
                nv = P.Var(self.comp.fields[i].name, t.w, "net")
                d.vars.append(nv)
                d.assigns.append(P.Assign(nv, t))
                self.out.drives[i] = nv.name
        # the fields the task writes are observed by the component's other
        # blocks: ports of the design, so the lowering keeps them
        for n, i in self.out.fields.items():
            if i in self.out.written:
                v = d.var(n)
                d.ports.append(P.Port(n, v.w, "out", v))
        _pop0_strip(body)
        d.procs = [P.Proc(self.block.name, body, origin=self.where, timed=True,
                          edge_update=upd)]
        self.out.design = d
        return self.out


class _Expr:
    """A term standing as an expression (a get's item, assigned to its
    target with the target's sizing)."""

    def __init__(self, t: T.Term, s: bool):
        self.t, self.s = t, s


_POP0 = "__fw_pop0__"


def _pop0_walk(ss, env, mark, found, waited) -> Dict[T.Term, T.Term]:
    """Blocking assigns of ``ss`` as terms (env: var term -> term at this
    point; ifs merged as muxes) up to the pop markers ``mark<k>``, whose env
    goes to ``found[k]``. A marker after an await is left out (not in the
    cycle the ready is for)."""
    for s in ss:
        if isinstance(s, P.Assign):
            if s.var.name.startswith(mark):
                if not waited[0]:
                    found[int(s.var.name[len(mark):])] = dict(env)
            elif not s.nb and not s.var.name.startswith(_POP0):
                env[T.var(s.var.name, s.var.w)] = T.substitute(s.value, env) if env else s.value
        elif isinstance(s, P.If):
            c = T.substitute(s.cond, env) if env else s.cond
            a = _pop0_walk(s.then, dict(env), mark, found, waited)
            b = _pop0_walk(s.orelse, dict(env), mark, found, waited)
            for k in set(a) | set(b):
                ta, tb = a.get(k, env.get(k, k)), b.get(k, env.get(k, k))
                env[k] = ta if ta is tb else T.ite(c, ta, tb)
        elif isinstance(s, P.Region):
            env = _pop0_walk(s.body, env, mark, found, waited)
        elif isinstance(s, P.Loop) and s.trip is not None and not _pop0_waits(s.body, mark):
            # 19.0a: a loop that doesn't wait, with a static trip count, runs
            # in this cycle; what it assigns is left as a value computed in
            # the cycle (_POP0_DIRTY), so a condition reading it is refused
            for v in _pop0_assigned(s.body):
                env[T.var(v.name, v.w)] = T.var(f"{_POP0_DIRTY}{v.name}", v.w)
        elif isinstance(s, (P.Await, P.Loop)):
            waited[0] = True
    return env


_POP0_DIRTY = "__fw_pop0_dirty__"


def _pop0_waits(ss, mark) -> bool:
    """Whether ``ss`` waits, holds a nested loop, or holds a pop marker."""
    for s in ss:
        if isinstance(s, (P.Await, P.Loop)):
            return True
        if isinstance(s, P.Assign) and s.var.name.startswith(mark):
            return True
        if isinstance(s, P.If) and (_pop0_waits(s.then, mark) or _pop0_waits(s.orelse, mark)):
            return True
        if isinstance(s, P.Region) and _pop0_waits(s.body, mark):
            return True
    return False


def _pop0_assigned(ss) -> list:
    """Vars blocking-assigned in ``ss`` (markers left out)."""
    out = []
    for s in ss:
        if isinstance(s, P.Assign):
            if not s.nb and not s.var.name.startswith(_POP0):
                out.append(s.var)
        elif isinstance(s, P.If):
            out += _pop0_assigned(s.then) + _pop0_assigned(s.orelse)
        elif isinstance(s, P.Region):
            out += _pop0_assigned(s.body)
    return out


def _pop0_init(pre) -> Dict[str, int]:
    """Constant values the statements before the loop give vars (the
    blocking assigns at top level after the initial await)."""
    out: Dict[str, int] = {}
    for s in pre:
        if isinstance(s, P.Assign) and not s.nb:
            if s.value.op == "const":
                out[s.var.name] = s.value.val
            else:
                out.pop(s.var.name, None)
        elif not isinstance(s, P.Await) and not (isinstance(s, P.If) and s.update):
            out.clear()
    return out


def _pop0_strip(ss) -> None:
    """Remove the depth-0 pop markers (and regions left empty by them)."""
    keep = []
    for s in ss:
        if isinstance(s, P.Assign) and s.var.name.startswith(_POP0):
            continue
        if isinstance(s, P.If):
            _pop0_strip(s.then); _pop0_strip(s.orelse)
        elif isinstance(s, (P.Region, P.Loop)):
            had = bool(s.body)
            _pop0_strip(s.body)
            if isinstance(s, P.Region) and had and not s.body:
                continue
        keep.append(s)
    ss[:] = keep


class _Edge:
    """Placeholder for the crossings' update after an edge (``_fill``)."""


def _fill(stmts: List[P.Stmt], upd: List[P.Stmt]) -> List[P.Stmt]:
    out: List[P.Stmt] = []
    for s in stmts:
        if isinstance(s, _Edge):
            out.extend(P.copy_update(upd))
        elif isinstance(s, P.If):
            out.append(dc.replace(s, then=_fill(s.then, upd), orelse=_fill(s.orelse, upd)))
        elif isinstance(s, P.Loop):
            out.append(dc.replace(s, body=_fill(s.body, upd)))
        else:
            out.append(s)
    return out


def _forward(t: T.Term, lst: List[P.Stmt], j: int, k: int) -> T.Term:
    """Term ``t``, read at ``lst[k]``, taken back through the assignments
    ``lst[j:k]``: the value at ``lst[k]`` in terms of vars whose values there
    are the ones it reads. A var's assignment is substituted only when what
    it reads is not written from there up to ``k`` (else the term reads the
    var itself, whose value at ``k`` is its last assignment's)."""
    def writes(name: str, lo: int) -> bool:
        return any(lst[q].var.name == name for q in range(lo, k))
    live = {x for x in T.leaves(t)}
    kept: Set[T.Term] = set()
    for q in range(k - 1, j - 1, -1):
        a = lst[q]
        x = T.var(a.var.name, a.var.w)
        if x not in live or x in kept:
            continue
        new = T.leaves(a.value)
        if any(writes(z.name, q) for z in new):
            kept.add(x)                  # read as itself: its last value
            continue
        t = T.substitute(t, {x: a.value})
        live = set(T.leaves(t))
    return t


def _forward_all(t: T.Term, lst: List[P.Stmt], j: int, k: int) -> Optional[T.Term]:
    """Term ``t``, read at ``lst[k]``, taken back through every assignment of
    ``lst[j:k]`` (fix 4b: an inlined call's struct built field by field,
    ``q.adr = a; q.dat = d; put(q)``, each a write of ``q`` that reads it).
    Taken back one assignment at a time; the first term, other than ``t``,
    that reads nothing the assignments passed write is exact (its leaves hold the same values
    at ``k``); None when there is none (``_forward`` then)."""
    written: Set[str] = set()
    t0 = t
    for q in range(k - 1, j - 1, -1):
        a = lst[q]
        if a.nb:
            return None
        t = T.substitute(t, {T.var(a.var.name, a.var.w): a.value})
        written.add(a.var.name)
        if t != t0 and not any(x.name in written for x in T.leaves(t)):
            return t
    return None


def _find(stmts: List[P.Stmt], target) -> Optional[Tuple[List[P.Stmt], int]]:
    """The statement list holding ``target`` (by identity) and its index."""
    for i, s in enumerate(stmts):
        if s is target:
            return stmts, i
        for sub in ((s.then, s.orelse) if isinstance(s, P.If)
                    else (s.body,) if isinstance(s, (P.Loop, P.Region)) else ()):
            r = _find(sub, target)
            if r is not None:
                return r
    return None


def _has_await(stmts: List[P.Stmt]) -> bool:
    for s in stmts:
        if isinstance(s, P.Await):
            return True
        if isinstance(s, P.If) and (_has_await(s.then) or _has_await(s.orelse)):
            return True
        if isinstance(s, (P.Loop, P.Region)) and _has_await(s.body):
            return True
    return False


def _touches(s, name: str) -> bool:
    """Whether proc statement ``s`` reads or writes var ``name``."""
    def rd(t) -> bool:
        return t is not None and any(x.name == name for x in T.leaves(t))
    if isinstance(s, P.Assign):
        return s.var.name == name or rd(s.value)
    if isinstance(s, P.If):
        return rd(s.cond) or any(_touches(x, name) for x in s.then + s.orelse)
    if isinstance(s, P.Loop):
        return rd(s.pre) or rd(s.post) or any(_touches(x, name) for x in s.body)
    if isinstance(s, P.Await):
        return rd(s.cond)
    if isinstance(s, P.Region):
        return any(_touches(x, name) for x in s.body)
    return False


def _assigned(stmts: List[P.Stmt], out: Set[str], nb: bool = True) -> None:
    """The vars ``stmts`` assign (*nb*: also nonblocking writes)."""
    for s in stmts:
        if isinstance(s, P.Assign):
            if nb or not s.nb:
                out.add(s.var.name)
        elif isinstance(s, P.If):
            _assigned(s.then, out, nb)
            _assigned(s.orelse, out, nb)
        elif isinstance(s, (P.Loop, P.Region)):
            _assigned(s.body, out, nb)


def _root_field(t) -> Optional[int]:
    while isinstance(t, (ir.ExprSubscript, ir.ExprPartSelect, ir.ExprAttribute)):
        t = t.value
    if isinstance(t, ir.ExprRefField) and isinstance(t.base, ir.TypeExprRefSelf):
        return t.index
    return None


def _has_continue(body) -> bool:
    for s in body:
        if isinstance(s, ir.StmtContinue):
            return True
        if isinstance(s, (ir.StmtIf,)) and (_has_continue(s.body) or _has_continue(s.orelse)):
            return True
        if isinstance(s, ir.StmtIfChain) and (any(_has_continue(c.body) for c in s.clauses)
                                              or _has_continue(s.orelse)):
            return True
    return False


def task_design(comp: ir.DataTypeComponent, block: ir.ProcBlock, xings: Dict[str, Xing],
                clock: str = "__clk", reset: str = "__rst",
                type_m: Optional[Dict[str, ir.DataType]] = None,
                fixes: frozenset = Q3_FIXES,
                depths: Optional[Dict[str, int]] = None,
                pipes: frozenset = frozenset(), states: frozenset = frozenset(),
                halves: Optional[Dict[str, Tuple[str, ...]]] = None) -> TaskDesign:
    """``block`` (a task block of ``comp``, after the crossing lowering) as a
    process design (see the module). ``xings``: the component's crossings by
    name. The design's clock and reset are inputs named ``clock`` and
    ``reset`` (placeholders: a pass that projects the netlist back takes
    the component's own). ``fixes``: the Q3 point fixes that are on
    (``Q3_FIXES``). ``depths``: buffer depth per std pin port of ``comp``
    (a sweep knob; 0 or absent = as written; absent = 1 on a G-form task's
    ports and on the put ports of a P-form module, whose rv_if has a one-entry
    buffer: there 0 makes a P-form put wait until its item is taken, which
    hangs if the consumer waits for a later put first). A put port of depth 1 is
    posted: the put waits for its slot to be free, loads it and returns, so
    the code after it runs while the item waits to be taken. A get port of
    depth n (a power of 2) has an n-entry FIFO ahead of it: ready is "not
    full", from registers, and a joined get -> put (4g) reads its head.
    ``pipes`` (14.3): depth-1 put ports used through room()/load() whose
    room is "not full or ready": one slot at one item a clock, ready
    combinational from the consumer. ``halves`` (16.2a): depth-0 get ports
    with a half slot, {port: fields}: a registered valid and those fields,
    loaded while the item waits at the pins (held until the pop, as depth
    0); has() is the flag, item() reads the fields from their registers and
    the rest from the pins. A cycle later than depth 0 to start, and the
    pin-to-register path carries no arithmetic."""
    if block.kind != ir.ProcKind.TASK:
        raise FromCoreError(f"{comp.name}.{block.name}: not a task block")
    if not block.body:
        raise FromCoreError(f"{comp.name}.{block.name}(): its code did not map to IR "
                            "(FW-W-TASK-MAP)")
    eps = {e.name for e in getattr(comp, "api_endpoints", None) or []}
    bad = sorted(set(depths or {}) - eps)
    if bad:
        raise FromCoreError(f"{comp.name}: depth for {', '.join(bad)}: not a port of it",
                            code="FW-E-EMIT-DEPTH")
    return _Task(comp, block, xings, f"{block.name}_", Types(type_m),
                 fixes, depths, pipes, states, halves).design(clock, reset)
