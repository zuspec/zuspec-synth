"""A design shape and its cost estimated without place-and-route (plan D1.1).

A :class:`Shape` is one way to build the same ``run()``: the source's own
parameters (e.g. fw-des ``rounds_per_cycle``), loop directives set from
outside (``RunLowerOptions.loop_attrs``: fw_ii, fw_latency, stall policy),
the period the pipeliner cuts at, and whether stages are retimed.
:meth:`Shape.options` gives the :class:`~..passes.run_lower.RunLowerOptions`
that build it; the front end elaborates ``params``.

:func:`estimate` costs a lowered :class:`~.lower.Netlist` under a
:class:`~.delay.DelayModel`:

- ``ff``: register bits (:func:`ff_bits`: of a register the optimizer
  replaced, only the bits it kept).
- ``lut4``: logic area. Under an FPGA model, LUT4 equivalents: bitwise
  logic (and, or, xor, not, ite) is grouped into fan-out-free trees per
  bit; a tree with ``L`` distinct leaves costs ``ceil((L - 1) / 3)`` LUT4s per bit (a LUT4 tree). Every
  other operator costs its model area (``DelayModel.op``) at its size, as
  the characterization measured it (``charact``: carry chains by width,
  reductions by operand width, tables by inputs and ``TABLE_W`` outputs).
  A read of a constant array is a table of the index's width.
  Under an ASIC model (``area_units`` not ``lut4``, e.g. nand2) nothing
  packs: each and/or/xor of k operands is k - 1 two-input gates per bit
  (the model's 2-input area over ``FANIN_W`` bits), each ``ite`` a 2:1
  mux of its width (a register's hold mux too, as ``hold``), and ``lut4``
  is that sum in the model's unit.
- ``area``: ``lut4 + ff * reg.area``, in ``area_units`` (an FPGA model's
  registers are free: ``area == lut4``). Compare areas within one model.
- ``period_ns``: the worst endpoint of :func:`~.timing.analyze` (wire,
  setup and margin included). ``input_delay`` is the inputs' arrival:
  ``None`` is the model's clk-to-q (inputs registered outside), ``-inf``
  leaves the pin paths out (what nextpnr reports without an input
  constraint).
- ``rate``: items per cycle, ``1 / shape.cycles`` when the shape says
  (the lowering does not report it yet).
"""
import dataclasses as dc
import math
from typing import Dict, Optional

from . import term as T
from .delay import FREE_OPS, DelayModel
from .timing import analyze

# bitwise operators that pack into LUT4 trees bit by bit
_BITWISE = frozenset(("and", "or", "xor", "not", "ite"))
# the characterization's data widths (charact.FANIN_W, TABLE_W)
_TABLE_W = 8
_FANIN_W = 8


@dc.dataclass(frozen=True)
class Shape:
    name: str = ""
    params: tuple = ()                     # source parameters: ((name, value), ...)
    loop_attrs: Optional[str] = None       # RunLowerOptions.loop_attrs
    period_ns: Optional[float] = None      # the pipeliner's cut period
    retime: bool = False
    optimize: bool = True
    optimize_budget_s: Optional[float] = 180.0
    cycles: Optional[float] = None         # cycles per item, when known

    def options(self, model: str = "ecp5-s6"):
        """The RunLowerOptions that build this shape (params aside) for
        target *model* (a delay model name or path)."""
        from ..passes.run_lower import RunLowerOptions
        kw = dict(optimize=self.optimize, optimize_budget_s=self.optimize_budget_s,
                  loop_attrs=self.loop_attrs, retime=self.retime, target=model)
        if self.period_ns is not None:
            kw.update(timing_model=model, timing_period=self.period_ns * 1000.0)
        return RunLowerOptions(**kw)


@dc.dataclass
class Estimate:
    lut4: float
    ff: int
    period_ns: float
    rate: Optional[float] = None           # items per cycle
    worst: str = ""                        # the worst endpoint's name
    by_op: Dict[str, float] = dc.field(default_factory=dict)   # lut4 by operator
    area: float = 0.0                      # lut4 + ff * the model's reg area
    area_units: str = "lut4"

    @property
    def fmax_mhz(self) -> float:
        return 1000.0 / self.period_ns if self.period_ns > 0 else math.inf

    @property
    def throughput(self) -> Optional[float]:
        """Items per microsecond at the estimated period."""
        return None if self.rate is None else self.rate * self.fmax_mhz


def _roots(nl):
    out = [r.next for r in nl.regs]
    out += [t for _, t in nl.outputs]
    out += [t for _, t in nl.wires]
    return out


def _fanout(roots) -> Dict[T.Term, int]:
    n: Dict[T.Term, int] = {}
    stack = list(roots)
    for t in roots:
        n[t] = n.get(t, 0) + 1
    seen = set()
    while stack:
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        for a in t.args:
            n[a] = n.get(a, 0) + 1
            stack.append(a)
    return n


def _x(t: T.Term, m: DelayModel) -> float:
    by = m.by(t.op)
    if by == "fanin":
        return float(t.args[0].w if t.op.startswith("red") else len(t.args))
    if t.op in ("eq", "ult", "slt"):
        return float(max(a.w for a in t.args))
    return float(t.w)


def _is_self(t: T.Term, name: str) -> bool:
    if t.op == "slice":
        t = t.args[0]
    return t.op == "var" and t.name == name


def _hold_ites(nl) -> set:
    """The ``ite`` at the top of each register's next value (or of a part of
    its concat) with one arm the register itself: a clock enable."""
    out = set()
    for r in nl.regs:
        parts = r.next.args if r.next.op == "concat" else (r.next,)
        for p in parts:
            if p.op == "ite" and any(_is_self(a, r.name) for a in p.args[1:]):
                out.add(p)
    return out


def _cell_area(nl, model: DelayModel) -> Dict[str, float]:
    """Logic area of *nl* under an ASIC *model* (``area_units`` not lut4), by
    operator: every node is cells, none pack (see the module doc)."""
    hold = _hold_ites(nl)
    by_op: Dict[str, float] = {}
    for t in _fanout(_roots(nl)):
        op = t.op
        if op in FREE_OPS:
            continue
        if op in ("and", "or", "xor"):
            # (k - 1) two-input gates per bit; constants fold away
            k = sum(1 for a in t.args if a.op != "const")
            a = model.op(op, 2.0)[1] / _FANIN_W * t.w * max(k - 1, 0)
        elif op == "ite":
            # a 2:1 mux per bit; a register's hold mux is its enable
            op = "hold" if t in hold else op
            a = model.op("ite", 2.0, float(t.w))[1]
        elif op == "mul" and any(x.op == "const" and x.val & (x.val - 1) == 0
                                 for x in t.args):
            continue
        elif op == "aread" and t.args[0].op == "const":
            op, a = "table", model.op("table", float(t.args[1].w))[1] * t.w / _TABLE_W
        else:
            a = model.op(op, _x(t, model))[1]
        if a:
            by_op[op] = by_op.get(op, 0.0) + a
    return by_op


def lut_area(nl, model: DelayModel) -> Dict[str, float]:
    """Logic area of *nl* under *model*, by operator (see the module doc):
    LUT4 equivalents, or cells in the model's ``area_units`` for an ASIC."""
    if model.area_units != "lut4":
        return _cell_area(nl, model)
    roots = _roots(nl)
    fan = _fanout(roots)
    by_op: Dict[str, float] = {}

    def add(op, a):
        if a:
            by_op[op] = by_op.get(op, 0.0) + a

    # a register's hold mux ite(en, d, self) is the flop's clock enable: no LUT
    hold = _hold_ites(nl)
    # bitwise nodes read once, by a bitwise node: inside a tree, not its root
    inside = {a for t in fan if t.op in _BITWISE and t not in hold for a in t.args
              if a.op in _BITWISE and fan[a] <= 1}

    def leaves(t: T.Term, acc: set) -> None:
        # the distinct leaves of the bitwise tree at t (consts cost nothing)
        for a in t.args:
            if a in inside:
                leaves(a, acc)
            elif a.op != "const":
                acc.add(a)

    for t in fan:
        op = t.op
        if op in FREE_OPS:
            continue
        if op in _BITWISE:
            # a tree's root: read twice, or read by something not bitwise
            if t in inside or t in hold:
                continue
            acc: set = set()
            leaves(t, acc)
            n = len(acc)
            if n > 1:
                add("logic", t.w * math.ceil((n - 1) / 3))
            continue
        if op == "mul":
            c = next((a for a in t.args if a.op == "const"), None)
            if c is not None and c.val & (c.val - 1) == 0:
                continue
        if op == "aread" and t.args[0].op == "const":
            k = t.args[1].w
            add("table", model.op("table", float(k))[1] * t.w / _TABLE_W)
            continue
        add(op, model.op(op, _x(t, model))[1])
    return by_op


def ff_bits(nl) -> int:
    """Register bits with a flop: a register the optimizer replaced
    (``Netlist.subst``) keeps only the bits its value still reads of it."""
    n = 0
    for r in nl.regs:
        v = nl.subst.get(r.name)
        if v is None:
            n += r.w
            continue
        kept, stack, seen = set(), [v], set()
        while stack:
            t = stack.pop()
            if t in seen:
                continue
            seen.add(t)
            if t.op == "slice" and t.args[0].op == "var" and t.args[0].name == r.name:
                kept.update(range(t.val, t.val + t.w))
            elif t.op == "var" and t.name == r.name:
                kept.update(range(r.w))
            else:
                stack.extend(t.args)
        n += len(kept)
    return n


def estimate(nl, model: DelayModel, shape: Optional[Shape] = None,
             input_delay: Optional[float] = None) -> Estimate:
    """LUT4, register bits, period and rate of *nl* (built as *shape*)."""
    if isinstance(model, str):
        model = DelayModel.load(model)
    by_op = lut_area(nl, model)
    rep = analyze(nl, model, input_delay=input_delay)
    w = rep.worst
    scale = 1e-3 if model.units == "ps" else 1.0
    period = (w.arrival * scale) if w is not None else 0.0
    rate = None
    if shape is not None and shape.cycles:
        rate = 1.0 / shape.cycles
    logic, ff = sum(by_op.values()), ff_bits(nl)
    return Estimate(lut4=round(logic, 1),
                    ff=ff, period_ns=round(period, 3),
                    rate=rate, worst=w.name if w is not None else "", by_op=by_op,
                    area=round(logic + ff * model.reg_area, 1),
                    area_units=model.area_units)
