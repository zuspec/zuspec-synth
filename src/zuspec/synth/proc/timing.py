"""Static timing over a lowered netlist's terms, per state (report only).

:func:`analyze` takes a :class:`~.lower.Netlist` and a
:class:`~.delay.DelayModel` and computes arrival times over the next-state
terms of every register and over the outputs. Sources are registers
(clk-to-q), inputs and instance nets (taken as registered elsewhere: clk-to-q)
and constants (never critical). Every operator costs ``wire`` + its op delay;
an endpoint register adds ``wire`` + setup; every path adds ``margin``.

A tree of ``ite`` of any shape (balanced, or a priority chain) is costed as
one select over its n data leaves, from its latest leaf or condition, as
synthesis restructures it; not as 2:1 selects in series. A tree with more than
``ITE_MAX`` leaves is cut at the node's operands.

**LUT mapping** (when the model has ``lut_k``). One LUT costs ``wire`` +
``lut_delay``.

- 1-bit logic (and, or, xor, not, ite; eq and reductions over at most
  ``CONE_MAX`` bits; ult/slt over at most 2 * ``lut_k`` bits, wider ones use
  the carry chain of the op table) is costed by its *support*, counted in
  bits, not by the shape of its term:
  synthesis restructures it (abc balances and maps for depth). Each node keeps
  its cone's inputs with their arrival times (the non-boolean terms it reads),
  and its arrival is that of the best tree of ``lut_k``-input LUTs over them:
  repeatedly join the ``lut_k`` earliest. A cone with more than ``MERGE_MAX``
  (16) inputs is cut at the node's operands: synthesis only restructures
  about two LUT levels (lut_k ** 2 inputs) deep. Back-tested against nextpnr
  on the DES corpus (fw-des syn/b1_backtest.py): 128 read 18-68 % fast,
  8 read 16-32 % slow, 16 is within 12 %.
- Wider bitwise logic (and, or, xor; not is free) packs per output bit: a node
  whose cone still has at most ``lut_k`` inputs per bit joins its operands'
  LUT, else it starts a new one.

**Carry chains.** A multi-bit term keeps two arrivals: its LSB's and its
MSB's (``arr``). An add/sub (and a wide ult/slt) ripples from its operands'
LSBs, so two adds in series overlap as they do bit by bit; a slice of a ripple
arrives in proportion to its bit position (``ea[1:0]`` arrives early).

**Per state.** For a process with a state register, each state's logic is the
next-state terms with the state register replaced by that state's code (the
terms simplify, so only that state's logic is left). The worst path per state
names where the time goes in the source: the state's await (label and
location) and the operators on the path, with the registers and wires they
read. Terms carry no source location of their own, so operators are named by
kind and width.

The analysis is on the flat next-state terms after optimization. A structured
emission (:mod:`.structured`) and the synthesis tool restructure the logic;
the error against place-and-route is measured, not assumed (fw-picorv32
``sched-plan.md`` step 2).
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Tuple

from . import ir as P
from . import term as T
from .delay import FREE_OPS, DelayModel

NEG = float("-inf")
CONE_MAX = 128
MERGE_MAX = 16
ITE_MAX = 256


@dc.dataclass
class Step:
    """One operator on a path (or its source)."""
    op: str              # term op, 'ite*' for a select tree, 'reg'/'in'/'wire' for a source
    w: int
    x: float             # the size the model was asked for
    delay: float         # wire + op delay (0 for a source: its arrival is the start)
    arrival: float
    name: str = ""       # a source's or wire's name
    term: object = None  # the term the step computes (for mapping a path back)
    src: str = ""        # the source variable it computes (Netlist.trace), or a source's name
    loc: str = ""        # the source 'file:line' of that assignment or branch

    def text(self, scale: float) -> str:
        if self.op in ("reg", "in", "net"):
            return f"{self.op} {self.name}[{self.w}] @{self.arrival * scale:.2f}"
        if self.op == "wire":
            return f"= {self.name}[{self.w}]"
        what = (f"ite x{int(self.x)}" if self.op == "ite*" else
                f"lut{int(self.x)}" if self.op == "lut" else
                f"cone of {int(self.x)}" if self.op == "cone" else f"{self.op}/{int(self.x)}")
        return (f"{what} w{self.w} +{self.delay * scale:.2f} @{self.arrival * scale:.2f}"
                + (f"  {self.src}" if self.src else "") + (f"  ({self.loc})" if self.loc else ""))


@dc.dataclass
class Endpoint:
    name: str
    kind: str            # 'reg' | 'out'
    arrival: float       # at the endpoint pin: with wire, setup and margin
    path: List[Step]

    @property
    def start(self) -> str:
        return self.path[0].name if self.path else ""

    def source_path(self) -> str:
        """The source variables along the path, e.g. 'run_i -> cd -> sbox'
        (untraced steps skipped, repeats in a row merged)."""
        names: List[str] = []
        for s in self.path:
            if s.src and (not names or names[-1] != s.src):
                names.append(s.src)
        return " -> ".join(names)


@dc.dataclass
class StateTiming:
    proc: str
    index: int
    label: str
    loc: str
    endpoints: List[Endpoint]          # worst first

    @property
    def worst(self) -> Optional[Endpoint]:
        return self.endpoints[0] if self.endpoints else None


@dc.dataclass
class TimingReport:
    model: DelayModel
    period: Optional[float]            # in the model's units
    states: List[StateTiming]
    registers: List[Endpoint]          # every endpoint, all states merged, worst first
    notes: List[str] = dc.field(default_factory=list)

    @property
    def scale(self) -> float:
        return 1e-3 if self.model.units == "ps" else 1.0

    @property
    def unit(self) -> str:
        return "ns" if self.model.units == "ps" else self.model.units

    @property
    def worst(self) -> Optional[Endpoint]:
        return self.registers[0] if self.registers else None

    def worst_state(self) -> Optional[StateTiming]:
        ss = [s for s in self.states if s.worst]
        return max(ss, key=lambda s: s.worst.arrival) if ss else None

    def lines(self, top: int = 10) -> List[str]:
        sc, u = self.scale, self.unit
        m = self.model
        out = [f"timing: model {m.name} (clk-to-q {m.clk_to_q * sc:g}, wire {m.wire * sc:g}, "
               f"setup {m.setup * sc:g}, margin {m.margin * sc:g} {u})"
               + (f", period {self.period * sc:g} {u}" if self.period else "")]
        w = self.worst
        if w is None:
            return out + ["timing: no endpoints"]
        ws = self.worst_state()

        def slack(a):
            return f", slack {(self.period - a) * sc:+.2f}" if self.period else ""
        out.append(f"timing: worst {w.arrival * sc:.2f} {u} into {w.kind} {w.name} "
                   f"from {w.start}{slack(w.arrival)}"
                   + (f"; state {ws.index} of {ws.proc} ({ws.label or '-'} {ws.loc})"
                      if ws and ws.worst.arrival == w.arrival else ""))
        for st in self.states:
            e = st.worst
            if e is None:
                out.append(f"timing: {st.proc} state {st.index} ({st.label or '-'} {st.loc}): "
                           f"no endpoints")
                continue
            out.append(f"timing: {st.proc} state {st.index} ({st.label or '-'} {st.loc}): "
                       f"{e.arrival * sc:.2f} {u} into {e.name} from {e.start}"
                       f"{slack(e.arrival)}"
                       + (f" via {e.source_path()}" if e.source_path() else ""))
        out += [f"timing: note: {n}" for n in self.notes]
        return out

    def detail(self, top: int = 10) -> List[str]:
        """The summary, then per state its worst endpoints with their paths,
        then the worst registers over all states."""
        sc, u = self.scale, self.unit
        out = self.lines(top)
        for st in self.states:
            out += ["", f"== {st.proc} state {st.index}: {st.label or '-'} {st.loc}"]
            for e in st.endpoints[:top]:
                out.append(f"  {e.arrival * sc:7.2f} {u}  {e.kind} {e.name}")
            if st.worst:
                out += ["  critical path:"] + [f"    {s.text(sc)}" for s in st.worst.path]
        out += ["", "== all states: worst endpoints"]
        for e in self.registers[:top]:
            out.append(f"  {e.arrival * sc:7.2f} {u}  {e.kind} {e.name}  from {e.start}"
                       + (f"  via {e.source_path()}" if e.source_path() else ""))
        if self.registers:
            out += ["  critical path:"] + [f"    {s.text(sc)}" for s in self.registers[0].path]
        return out

    def to_json(self) -> dict:
        def ep(e: Endpoint) -> dict:
            return {"name": e.name, "kind": e.kind, "arrival": e.arrival,
                    "source_path": e.source_path(),
                    "path": [{k: v for k, v in dc.asdict(s).items() if k != "term"}
                             for s in e.path]}
        return {
            "model": self.model.name, "units": self.model.units,
            "clk_to_q": self.model.clk_to_q, "setup": self.model.setup,
            "wire": self.model.wire, "margin": self.model.margin, "period": self.period,
            "worst": ep(self.worst) if self.worst else None,
            "states": [{"proc": s.proc, "index": s.index, "label": s.label, "loc": s.loc,
                        "endpoints": [ep(e) for e in s.endpoints]} for s in self.states],
            "registers": [{"name": e.name, "kind": e.kind, "arrival": e.arrival,
                           "start": e.start, "source_path": e.source_path()}
                          for e in self.registers],
            "notes": self.notes,
        }


# ------------------------------------------------------------------ analysis
class _Arrival:
    """Arrival times over hash-consed terms (shared by every state: a term's
    arrival doesn't depend on which state it came from)."""

    def __init__(self, model: DelayModel, regs: set, wires: Dict[str, T.Term],
                 input_delay: float):
        self.m = model
        self.regs = regs
        self.wires = wires
        self.input_delay = input_delay
        self.arr: Dict[T.Term, float] = {}
        # how the arrival was reached: (step kind, x, delay, predecessor term)
        self.how: Dict[T.Term, tuple] = {}
        # ite trees: node -> (data leaves, conditions), each term -> arrival
        self.tree: Dict[T.Term, Tuple[Dict[T.Term, float], Dict[T.Term, float]]] = {}
        # LUT packing: a packable node -> the inputs of the LUT cone it ends
        self.cone: Dict[T.Term, frozenset] = {}
        # 1-bit logic: node -> its support (input term -> arrival)
        self.sup: Dict[T.Term, Dict[T.Term, float]] = {}
        # 1-bit logic: node -> support bits that never arrive (input_delay
        # -inf); they still count toward MERGE_MAX, so the cut is the same
        self.dead: Dict[T.Term, frozenset] = {}
        # multi-bit terms whose LSB arrives before their MSB (carry chains):
        # term -> LSB arrival (arr is the MSB's, the latest)
        self.lo: Dict[T.Term, float] = {}

    def lsb(self, t: T.Term) -> float:
        return self.lo.get(t, self.arr[t])

    def _set(self, t: T.Term, hi: float, lo: float) -> None:
        self.arr[t] = hi
        if lo < hi:
            self.lo[t] = lo

    def _x(self, t: T.Term) -> float:
        by = self.m.by(t.op)
        if by == "fanin":
            return float(t.args[0].w if t.op.startswith("red") else len(t.args))
        if t.op in ("eq", "ult", "slt"):
            return float(max(a.w for a in t.args))
        return float(t.w)

    def of(self, root: T.Term) -> float:
        stack = [root]
        arr = self.arr
        while stack:
            t = stack[-1]
            if t in arr:
                stack.pop()
                continue
            deps = list(t.args)
            if t.op == "var" and t.name in self.wires:
                deps = [self.wires[t.name]]
            pend = [a for a in deps if a not in arr]
            if pend:
                stack.extend(pend)
                continue
            stack.pop()
            self._eval(t)
        return arr[root]

    def _eval(self, t: T.Term) -> None:
        m, arr = self.m, self.arr
        if t.op == "const":
            arr[t] = NEG
            return
        if t.op == "var":
            if t.name in self.wires:
                w = self.wires[t.name]
                arr[t] = arr[w]
                self.how[t] = ("wire", 0.0, 0.0, w)
            elif t.name in self.regs:
                arr[t] = m.clk_to_q
                self.how[t] = ("reg", 0.0, 0.0, None)
            else:
                arr[t] = self.input_delay
                self.how[t] = ("in", 0.0, 0.0, None)
            return
        if m.lut_k and self._pack(t):
            return
        if t.op == "ite":
            # the tree of selects ending here: its data leaves and its
            # conditions, each with its arrival (a constant leaf costs nothing
            # but still counts as an input)
            data: Dict[T.Term, float] = {}
            conds: Dict[T.Term, float] = {}
            subs = [t]
            while subs:
                u = subs.pop()
                if u is not t and u in self.tree:
                    d_, c_ = self.tree[u]
                    data.update(d_)
                    conds.update(c_)
                    continue
                conds[u.args[0]] = arr[u.args[0]]
                for a in u.args[1:]:
                    if a.op == "ite" and a.w == t.w:
                        subs.append(a)
                    else:
                        data[a] = arr[a]
            if len(data) > ITE_MAX:
                # cut at the operands
                data = {a: arr[a] for a in t.args[1:]}
                conds = {t.args[0]: arr[t.args[0]]}
            self.tree[t] = (data, conds)
            ins = {**data, **conds}
            live = [i for i in ins if ins[i] != NEG]
            if not live:
                arr[t] = NEG
                self.how[t] = ("free", 0.0, 0.0, None)
                return
            pred = max(live, key=lambda i: ins[i])
            n = max(2, len(data))
            d = m.wire + m.op("ite", float(n), t.w)[0]
            lo = max([self.lsb(i) for i in data] + list(conds.values()))
            self._set(t, ins[pred] + d, lo + d)
            self.how[t] = ("ite*", float(n), d, pred)
            return
        a_in = max((arr[a] for a in t.args), default=NEG)
        pred = max(t.args, key=lambda a: arr[a]) if t.args else None
        if t.op == "slice" and a_in != NEG:
            # bits of a ripple: arrivals ramp from the LSB to the MSB
            a = t.args[0]
            lo, hi = self.lsb(a), arr[a]
            f = (hi - lo) / a.w
            self._set(t, lo + f * (t.val + t.w), lo + f * (t.val + 1))
            self.how[t] = ("free", 0.0, 0.0, a)
            return
        if t.op == "concat" and a_in != NEG:
            live = [a for a in t.args if arr[a] != NEG]
            if m.ripple:
                # constant low bits (a shift left) never arrive: the lowest
                # live part's LSB is the term's (DelayModel.ripple)
                self._set(t, a_in, self.lsb(live[-1]))
            else:
                self._set(t, a_in, self.lsb(t.args[-1]) if arr[t.args[-1]] != NEG else a_in)
            self.how[t] = ("free", 0.0, 0.0, pred)
            return
        if t.op in FREE_OPS or a_in == NEG:
            arr[t] = a_in
            if a_in != NEG and t.op == "not":
                self._set(t, a_in, self.lsb(t.args[0]))
            self.how[t] = ("free", 0.0, 0.0, pred)
            return
        x = self._x(t)
        d = m.wire + m.op(t.op, x)[0]
        if t.op == "mul":
            c = next((a for a in t.args if a.op == "const"), None)
            if c is not None and c.val & (c.val - 1) == 0:
                # by a power of two: wiring
                self._set(t, a_in, max(self.lsb(a) for a in t.args if a is not c)
                          if m.ripple else a_in)
                self.how[t] = ("free", 0.0, 0.0, pred)
                return
        if t.op in ("shl", "lshr", "ashr"):
            # a select over the amount's variable bits (often fewer than
            # log2 of the width: an index times a power of two)
            nb = _var_bits(t.args[1])
            if (1 << nb) < t.w:
                x = float(1 << nb)
                d = m.wire + m.op("ite", max(2.0, x), t.w)[0]
                arr[t] = a_in + d
                self.how[t] = ("ite*", max(2.0, x), d, pred)
                return
        if t.op in self._CARRY and self.m.lut_k:
            # a ripple: the carry starts at the operands' LSBs; an operand bit
            # arriving late only passes the last stage(s)
            lo_in = max(self.lsb(a) for a in t.args)
            step = m.wire + 2 * m.lut_delay
            via_lo = lo_in + d
            via_hi = a_in + step
            if via_lo >= via_hi:
                pred = max(t.args, key=lambda a: self.lsb(a))
            hi = max(via_lo, via_hi)
            self._set(t, hi, lo_in + step if t.op in ("add", "sub") else hi)
            self.how[t] = (t.op, x, hi - (lo_in if via_lo >= via_hi else a_in), pred)
            return
        if m.ripple and t.op in ("add", "sub") and t.w > 1:
            # an ASIC ripple (DelayModel.ripple): d / width per bit from the
            # operands' LSBs; a late operand passes only the stages above it
            lo_in = max(self.lsb(a) for a in t.args)
            step = d / max(1.0, float(t.w))
            via_lo = lo_in + d
            via_hi = a_in + step
            if via_lo >= via_hi:
                pred = max(t.args, key=lambda a: self.lsb(a))
            hi = max(via_lo, via_hi)
            self._set(t, hi, lo_in + step)
            self.how[t] = (t.op, x, hi - (lo_in if via_lo >= via_hi else a_in), pred)
            return
        if m.ripple and t.op in ("and", "or", "xor") and t.w > 1:
            # bitwise per lane: the LSB lane keeps its operands' LSB arrival
            self._set(t, a_in + d, max(self.lsb(a) if a.w == t.w else arr[a]
                                       for a in t.args if arr[a] != NEG) + d)
            self.how[t] = (t.op, x, d, pred)
            return
        arr[t] = a_in + d
        self.how[t] = (t.op, x, d, pred)

    _CARRY = frozenset(("add", "sub", "ult", "slt"))

    _BITWISE = frozenset(("and", "or", "xor", "not", "ite"))
    _SMALL = frozenset(("eq", "redor", "redand", "redxor"))

    def _bits(self, t: T.Term, items) -> int:
        """Inputs per output bit of a cone of *t* over *items*: an item as
        wide as t, or 1 bit wide, is one input; any other is all its bits."""
        return sum(1 if (i.w == t.w or i.w == 1) else i.w for i in items)

    def _pack(self, t: T.Term) -> bool:
        k = self.m.lut_k
        arr = self.arr
        if t.w == 1 and (t.op in self._BITWISE
                         or (t.op in self._SMALL and self._bits(t, t.args) <= CONE_MAX)
                         or (t.op in ("ult", "slt") and self._bits(t, t.args) <= 2 * k)):
            return self._cone1(t)
        if t.op == "not":
            # absorbed into the LUT it inverts; free otherwise
            a = t.args[0]
            if a not in self.cone:
                return False
            arr[t] = arr[a]
            self.cone[t] = self.cone[a]
            self.how[t] = ("free", 0.0, 0.0, a)
            return True
        if t.op not in ("and", "or", "xor"):
            return False                       # wide ite: a select tree (below)
        args = [a for a in t.args if a.op != "const"]
        if not args:
            return False
        own = frozenset(args)
        if self._bits(t, own) > k:
            return False                       # too wide for one LUT: op table
        merged = set()
        for a in args:
            merged |= self.cone.get(a, {a}) if self._same_lane(t, a) else {a}
        merged = frozenset(i for i in merged if i.op != "const")
        d = self.m.wire + self.m.lut_delay
        if merged and self._bits(t, merged) <= k:
            ins = merged                       # joins its operands' LUT
        else:
            ins = own                          # a new LUT on its operands
        live = [i for i in ins if arr[i] != NEG]
        if not live:
            arr[t] = NEG
            self.how[t] = ("free", 0.0, 0.0, None)
            return True
        pred = max(live, key=lambda i: arr[i])
        lo = max(self.lsb(i) if i.w == t.w else arr[i] for i in live)
        self._set(t, arr[pred] + d, lo + d)
        self.cone[t] = ins
        self.how[t] = ("lut", float(len(ins)), d, pred)
        return True

    def _cone1(self, t: T.Term) -> bool:
        arr = self.arr
        args = [a for a in t.args if a.op != "const" and arr[a] != NEG]
        dead = frozenset().union(*(
            self.dead.get(a, {a}) if arr[a] == NEG else self.dead.get(a, ())
            for a in t.args if a.op != "const"))
        if not args:
            arr[t] = NEG
            self.dead[t] = dead
            self.how[t] = ("free", 0.0, 0.0, None)
            return True
        sup: Dict[T.Term, float] = {}
        for a in args:
            for i, ai in (self.sup[a].items() if a in self.sup else ((a, arr[a]),)):
                if sup.get(i, NEG) < ai:
                    sup[i] = ai
        self.dead[t] = dead
        if sum(i.w for i in sup) + sum(i.w for i in dead) > MERGE_MAX:
            sup = {a: arr[a] for a in args}
            self.dead[t] = frozenset(a for a in t.args if a.op != "const" and arr[a] == NEG)
        # a multi-bit input (of eq, a reduction, a compare) is that many inputs
        a_t = self._tree(sorted(v for i, v in sup.items() for _ in range(i.w)))
        self.sup[t] = sup
        pred = max(sup, key=lambda i: sup[i])
        arr[t] = a_t
        self.how[t] = ("cone", float(sum(i.w for i in sup)), a_t - sup[pred], pred)
        return True

    def _tree(self, ts: List[float]) -> float:
        """Arrival of the fastest tree of lut_k-input LUTs over inputs that
        arrive at *ts* (ascending): join the lut_k earliest, repeatedly."""
        if len(ts) == 1:
            return ts[0]
        import heapq
        k, d = self.m.lut_k, self.m.wire + self.m.lut_delay
        h = list(ts)
        heapq.heapify(h)
        while len(h) > 1:
            grp = [heapq.heappop(h) for _ in range(min(k, len(h)))]
            heapq.heappush(h, grp[-1] + d)
        return h[0]

    def _same_lane(self, t: T.Term, a: T.Term) -> bool:
        """Whether *a*'s cone can merge into *t*'s per output bit: same width,
        or a 1-bit select/operand broadcast to every bit."""
        return a in self.cone and (a.w == t.w or a.w == 1)

    def path(self, t: T.Term) -> List[Step]:
        steps: List[Step] = []
        seen = set()
        while t is not None and t not in seen:
            seen.add(t)
            kind, x, d, pred = self.how.get(t, ("free", 0.0, 0.0, None))
            if kind in ("reg", "in"):
                steps.append(Step(kind, t.w, 0.0, 0.0, self.arr[t], t.name, term=t))
            elif kind == "wire":
                steps.append(Step("wire", t.w, 0.0, 0.0, self.arr[t], t.name, term=t))
            elif kind != "free":
                steps.append(Step(kind, t.w, x, d, self.arr[t], term=t))
            t = pred
        steps.reverse()
        return steps


def _var_bits(t: T.Term, depth: int = 0) -> int:
    """Number of bits of *t* not known to be constant (a cheap bit-level look
    through concat, slice, const and shifts/multiplies by constants)."""
    return bin(_var_mask(t, depth)).count("1")


def _var_mask(t: T.Term, depth: int = 0) -> int:
    full = (1 << t.w) - 1
    if depth > 16:
        return full
    if t.op == "const":
        return 0
    if t.op == "concat":
        m, pos = 0, 0
        for a in reversed(t.args):            # LSB part last
            m |= _var_mask(a, depth + 1) << pos
            pos += a.w
        return m & full
    if t.op == "slice":
        return (_var_mask(t.args[0], depth + 1) >> t.val) & full
    if t.op == "mul":
        c = next((a for a in t.args if a.op == "const"), None)
        o = next((a for a in t.args if a.op != "const"), None)
        if c is not None and o is not None and c.val and c.val & (c.val - 1) == 0:
            return (_var_mask(o, depth + 1) << (c.val.bit_length() - 1)) & full
        if c is not None and c.val == 0:
            return 0
    if t.op == "shl" and t.args[1].op == "const":
        return (_var_mask(t.args[0], depth + 1) << t.args[1].val) & full
    if t.op in ("and",):
        m = full
        for a in t.args:
            if a.op == "const":
                m &= a.val
        return m & (_var_mask_or(t, depth))
    return full


def _var_mask_or(t: T.Term, depth: int) -> int:
    m = 0
    for a in t.args:
        m |= _var_mask(a, depth + 1)
    return m


def _subst(t: T.Term, m: Dict[T.Term, T.Term], memo: Dict[T.Term, T.Term]) -> T.Term:
    """T.substitute without recursion (deep next-state terms)."""
    stack = [t]
    while stack:
        u = stack[-1]
        if u in memo:
            stack.pop()
            continue
        if u in m:
            memo[u] = m[u]
            stack.pop()
            continue
        if not u.args:
            memo[u] = u
            stack.pop()
            continue
        pend = [a for a in u.args if a not in memo]
        if pend:
            stack.extend(pend)
            continue
        stack.pop()
        args = [memo[a] for a in u.args]
        memo[u] = T.rebuild(u, args) if any(x is not y for x, y in zip(args, u.args)) else u
    return memo[t]


def analyze(nl, model: DelayModel, period: Optional[float] = None,
            input_delay: Optional[float] = None) -> TimingReport:
    """Arrival times over *nl* (a :class:`~.lower.Netlist`) with *model*.

    *period*, in the model's units, only sets the slack in the report.
    *input_delay*: arrival of the netlist's inputs and instance nets
    (default: the model's clk-to-q, i.e. registered outside)."""
    regs = {r.name: r for r in nl.regs}
    wires = dict(nl.wires)
    an = _Arrival(model, set(regs), wires,
                  model.clk_to_q if input_delay is None else input_delay)
    tail = model.wire + model.setup + model.margin
    notes: List[str] = []

    trace = getattr(nl, "trace", None) or {}

    def named(path: List[Step]) -> List[Step]:
        for s in path:
            if s.op in ("reg", "in", "net", "wire"):
                s.src = s.src or s.name
            ss = trace.get(s.term, []) if trace else []
            asg = [x for x in ss if isinstance(x, P.Assign)]
            # the first assignment computes the term; later ones copy it
            pick = asg[0] if asg else (ss[0] if ss else None)
            if pick is not None:
                if asg and not s.src:
                    s.src = pick.var.name
                s.loc = getattr(pick, "loc", "") or s.loc
        return path

    def endpoint(name, kind, t):
        a = an.of(t)
        if a == NEG:
            return None
        return Endpoint(name, kind, a + (tail if kind == "reg" else model.margin),
                        named(an.path(t)))

    allr = [e for e in (endpoint(r.name, "reg", r.next) for r in regs.values()) if e]
    allr += [e for e in (endpoint(n, "out", t) for n, t in nl.outputs) if e]
    allr.sort(key=lambda e: -e.arrival)
    full = {e.name: e for e in allr if e.kind == "reg"}

    states: List[StateTiming] = []
    for pi in getattr(nl, "procs", []) or []:
        sv = pi.state_var
        if sv is None:
            continue
        if sv not in regs:
            notes.append(f"{pi.proc.name}: state register {sv} was optimized away; "
                         f"no per-state timing")
            continue
        q = T.var(sv, regs[sv].w)
        mine = [n for n, ws in nl.writers.items() if pi.proc.name in ws and n in regs] + [sv]
        for i, node in enumerate(pi.states):
            code = pi.codes[i]
            if code >= (1 << q.w):
                continue
            memo: Dict[T.Term, T.Term] = {}
            sub = {q: T.const(code, q.w)}
            eps = []
            for n in mine:
                e = endpoint(n, "reg", _subst(regs[n].next, sub, memo))
                # the hardware is the whole next-state logic: a state's path is
                # never slower than it (the cone cut can map a cofactor worse)
                if e and n in full and full[n].arrival < e.arrival:
                    e = full[n]
                if e:
                    eps.append(e)
            eps.sort(key=lambda e: -e.arrival)
            states.append(StateTiming(pi.proc.name, i, node.label, node.loc, eps))
    return TimingReport(model, period, states, allr, notes)
