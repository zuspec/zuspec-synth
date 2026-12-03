"""Seeded random small processes in ``proc.ir`` (plan A0b).

``gen_proc(rng)`` builds an untimed :class:`~zuspec.synth.proc.ir.Design`
whose main process ``p`` runs forever from its initial await and does, at
random: assignments of random terms (``gen.terms``), branches, clock ticks,
waits on an input pin, loops with a static trip count (no wait inside),
loops that wait (a counter bounds them; break and continue inside), pin
reads and writes (plain input and output signals), and gets and puts on
ready/valid ports (timed call regions, as a front end gives them).
With ``pins=False`` there are no pin reads or waits: the output streams then
don't depend on timing, so differently scheduled versions can be compared
by stream (with pins, only cycle-exact comparisons hold); each iteration
then ends with a put to ``o`` (and to the queue).

With ``queue`` on, ``p`` also puts into an internal ready/valid queue that a
second process ``c`` gets from and forwards to its own output port: two
processes and a crossing between them.

With ``des`` on, the generator also makes what DES's processes do: a
16-trip loop (a round loop), reads of a constant 64x4 table (an S-box, as
``aread`` of a constant), and a 56-bit key register rotated left by 1 or 2
in each 28-bit half. Off by default, so the seeds' designs stay as they were.

Every loop terminates (its counter is written only by the loop).
"""
import dataclasses as dc
from typing import Dict, List, Optional, Set

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T

from .terms import TermGen

FEATURES = ("assign", "if", "tick", "await_pin", "trip_loop", "wait_loop", "break",
            "continue", "pin_get", "pin_put", "get", "put", "nb", "queue",
            "trip16", "table", "rotate56")
REG_WIDTHS = [1, 3, 4, 8, 13, 16]


def V(v: P.Var) -> T.Term:
    return T.var(v.name, v.w)


def K(k: int, w: int) -> T.Term:
    return T.const(k, w)


def get_region(rdy, valid, data, x, name):
    """A latency-insensitive get: ready, an edge, wait for valid, take data."""
    return P.Region(timed=True, call=f"{name}.get", origin=f"{name}.get", body=[
        P.Assign(rdy, K(1, 1), nb=True), P.Await(None), P.Await(V(valid)),
        P.Assign(x, T.zext(V(data), x.w) if data.w < x.w else T.slice_(V(data), 0, x.w)),
        P.Assign(rdy, K(0, 1), nb=True)])


def put_region(valid, data, value, ready, name):
    return P.Region(timed=True, call=f"{name}.put", origin=f"{name}.put", body=[
        P.Assign(valid, K(1, 1), nb=True), P.Assign(data, value, nb=True), P.Await(None),
        P.Await(V(ready)), P.Assign(valid, K(0, 1), nb=True)])


class _VarTerms(TermGen):
    """``TermGen`` whose leaves are the process's readable vars (sliced or
    extended to the width asked for), never fresh variables; no array ops
    (a reg is a plain vector here)."""

    def __init__(self, rng, readable: List[P.Var]):
        super().__init__(rng, [], p_reuse=0.2)
        self.readable = readable

    def var(self, w: int) -> T.Term:
        v = self.rng.choice(self.readable)
        t = V(v)
        if v.w == w:
            return t
        if v.w > w:
            lo = self.rng.randint(0, v.w - w)
            return T.slice_(t, lo, w)
        return self.rng.choice([T.zext, T.sext])(t, w)

    def _array(self, w, d):
        return self._bitwise(w, d)

    def _store(self, w, d):
        return self._concat(w, d)


@dc.dataclass
class GenProc:
    design: P.Design
    features: Set[str]
    seed: Optional[int] = None


class ProcGen:
    def __init__(self, rng, n_ins: int = 0, queue: Optional[bool] = None,
                 max_depth: int = 3, max_stmts: int = 5, expr_depth: int = 2,
                 pins: bool = True, des: bool = False):
        self.rng = rng
        self.pins = pins
        self.des = des
        self.max_depth, self.max_stmts, self.expr_depth = max_depth, max_stmts, expr_depth
        self.clk, self.rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
        self.vars: List[P.Var] = []
        self.ports: List[P.Port] = []
        n_ins = n_ins or rng.choice([1, 1, 2])
        self.ins = {}                                 # name -> (valid, data, rdy)
        for k in range(n_ins):
            n = "ab"[k]
            self.ins[n] = (self._in(f"{n}_valid", 1), self._in(f"{n}_data", rng.choice([4, 8, 8, 16])),
                           self._out(f"{n}_rdy", 1))
        ow = rng.choice([4, 8, 8, 16])
        self.o = (self._out("o_valid", 1), self._out("o_data", ow), self._in("o_ready", 1))
        self.pins_in = [self._in(f"pi{k}", rng.choice([1, 1, 4, 8])) for k in range(rng.randint(1, 2))]
        self.pins_out = [self._out(f"po{k}", rng.choice([1, 4, 8])) for k in range(rng.randint(1, 2))]
        # data regs: written by assignments; some always nonblocking
        self.regs = [self._reg(f"r{k}", rng.choice(REG_WIDTHS)) for k in range(rng.randint(2, 4))]
        self.nb = {r.name for r in self.regs if rng.random() < 0.3}
        self.counters = 0
        self.queue = rng.random() < 0.4 if queue is None else queue
        if self.queue:
            qw = rng.choice([4, 8])
            self.q = (self._reg("q_valid", 1), self._reg("q_data", qw), self._reg("q_rdy", 1))
        if des:
            # drawn last: with des off the draws above are as they were
            self.key = self._reg("k56", 56)
            self.regs.append(self.key)
            self.rom = K(rng.getrandbits(64 * 4), 64 * 4)

    # -- vars
    def _in(self, name, w):
        v = P.Var(name, w, "in")
        self.vars.append(v)
        return v

    def _reg(self, name, w):
        v = P.Var(name, w)
        self.vars.append(v)
        return v

    def _out(self, name, w):
        v = self._reg(name, w)
        self.ports.append(P.Port(name + "_o", w, "out", v))
        return v

    def readable(self) -> List[P.Var]:
        return self.regs + (self.pins_in if self.pins else [])

    def expr(self, w: int) -> T.Term:
        return _VarTerms(self.rng, self.readable()).term(w, self.rng.randint(0, self.expr_depth))

    def cond(self) -> T.Term:
        return self.expr(1)

    # -- statements
    def block(self, depth: int, loop: bool = False) -> List[P.Stmt]:
        return [s for _ in range(self.rng.randint(1, self.max_stmts))
                for s in self.stmt(depth, loop)]

    def stmt(self, depth: int, loop: bool) -> List[P.Stmt]:
        rng = self.rng
        kinds = ["assign"] * 4 + ["tick", "get", "put"]
        if self.pins:
            kinds += ["await_pin", "pin_get", "pin_put"]
        if depth < self.max_depth:
            kinds += ["if", "if", "trip_loop", "wait_loop"]
        if loop:
            kinds += ["break", "continue"]
        if self.queue:
            kinds += ["queue"]
        if self.des:
            kinds += ["table", "table", "rotate56"]
        k = rng.choice(kinds)
        if k == "assign":
            r = rng.choice(self.regs)
            return [P.Assign(r, self.expr(r.w), nb=r.name in self.nb)]
        if k == "table":
            r = rng.choice(self.regs)
            return [P.Assign(r, _fit(T.aread(self.rom, self.expr(6), 4), r.w),
                             nb=r.name in self.nb)]
        if k == "rotate56":
            n, k56 = rng.choice([1, 2]), V(self.key)
            halves = [T.slice_(k56, lo, 28) for lo in (28, 0)]
            rot = [T.concat(T.slice_(h, 0, 28 - n), T.slice_(h, 28 - n, n)) for h in halves]
            return [P.Assign(self.key, T.concat(*rot))]
        if k == "tick":
            return [P.Await(None)]
        if k == "await_pin":
            p = rng.choice(self.pins_in)
            c = T.redor(V(p)) if p.w > 1 else V(p)
            return [P.Await(T.not_(c) if rng.random() < 0.5 else c)]
        if k == "pin_get":
            r, p = rng.choice(self.regs), rng.choice(self.pins_in)
            return [P.Assign(r, _fit(V(p), r.w), nb=r.name in self.nb)]
        if k == "pin_put":
            p = rng.choice(self.pins_out)
            return [P.Assign(p, self.expr(p.w), nb=rng.random() < 0.5)]
        if k == "get":
            n = rng.choice(sorted(self.ins))
            valid, data, rdy = self.ins[n]
            r = rng.choice([r for r in self.regs if r.name not in self.nb] or self.regs)
            return [get_region(rdy, valid, data, r, n)]
        if k == "put":
            valid, data, ready = self.o
            return [put_region(valid, data, self.expr(data.w), ready, "o")]
        if k == "queue":
            valid, data, ready = self.q
            return [put_region(valid, data, self.expr(data.w), ready, "q")]
        if k == "if":
            then = self.block(depth + 1, loop)
            orelse = self.block(depth + 1, loop) if rng.random() < 0.5 else []
            return [P.If(self.cond(), then, orelse)]
        if k in ("break", "continue"):
            # never unconditional: the rest of the loop body stays reachable
            return [P.If(self.cond(), [P.Break() if k == "break" else P.Continue()])]
        trip = rng.randint(1, 5) if k == "trip_loop" else rng.randint(1, 3)
        if self.des and k == "trip_loop" and rng.random() < 0.5:
            trip = 16                       # DES's round loop
        iw = 5 if trip == 16 else 3
        i = self._reg(f"i{self.counters}", iw)
        self.counters += 1
        pre = T.ult(V(i), K(trip, iw))
        inc = P.Assign(i, T.add(V(i), K(1, iw)))
        if k == "trip_loop":
            # a loop that doesn't wait, with a static trip count
            body = [s for s in self.block(self.max_depth) if _no_wait(s)] or [
                P.Assign(self.regs[0], self.expr(self.regs[0].w))]
            return [P.Assign(i, K(0, iw)), P.Loop(body=body + [inc], pre=pre, trip=trip)]
        # a loop that waits: the counter and an edge first, so no path
        # (a continue, a branch, an await whose condition holds) skips them
        body = [inc, P.Await(None)] + self.block(depth + 1, loop=True)
        return [P.Assign(i, K(0, iw)), P.Loop(body=body, pre=pre)]

    # -- design
    def design(self, name: str = "gp") -> P.Design:
        body = self.block(0)
        if not self.pins:
            # every iteration ends with puts, so the compared streams carry data
            valid, data, ready = self.o
            body.append(put_region(valid, data, self.expr(data.w), ready, "o"))
            if self.queue:
                valid, data, ready = self.q
                body.append(put_region(valid, data, self.expr(data.w), ready, "q"))
        procs = [P.Proc("p", [P.Loop(body=[P.Await(None, initial=True, label="top")] + body)],
                        timed=False)]
        if self.queue:
            # the consumer: take from the queue, forward to its own output
            valid, data, rdy = self.q
            x = self._reg("cx", data.w)
            ov, od, ordy = self._out("o2_valid", 1), self._out("o2_data", data.w), self._in("o2_ready", 1)
            cbody = [get_region(rdy, valid, data, x, "q"),
                     put_region(ov, od, T.xor(V(x), K(self.rng.getrandbits(data.w), data.w)),
                                ordy, "o2")]
            procs.append(P.Proc("c", [P.Loop(body=[P.Await(None, initial=True, label="ctop")]
                                             + cbody)], timed=False))
        return P.Design(name, self.clk, self.rst, ports=self.ports,
                        vars=[self.clk, self.rst] + self.vars, procs=procs)


def _fit(t: T.Term, w: int) -> T.Term:
    return t if t.w == w else (T.zext(t, w) if t.w < w else T.slice_(t, 0, w))


def _no_wait(s: P.Stmt) -> bool:
    if isinstance(s, P.Await):
        return False
    if isinstance(s, P.Region):
        return False
    if isinstance(s, P.If):
        return all(_no_wait(x) for x in s.then + s.orelse)
    if isinstance(s, P.Loop):
        return all(_no_wait(x) for x in s.body)
    return True


def gen_proc(rng, name: str = "gp", **kw) -> GenProc:
    """A random small design (see the module doc); ``kw`` goes to :class:`ProcGen`."""
    d = ProcGen(rng, **kw).design(name)
    return GenProc(d, features_of(d))


def features_of(d: P.Design) -> Set[str]:
    """The FEATURES that *d*'s processes use (from the IR, not the dice)."""
    acc: Set[str] = set()
    if len(d.procs) > 1:
        acc.add("queue")
    pins_in = {v.name for v in d.vars if v.kind == "in" and v.name.startswith("pi")}

    def walk(ss, top):
        for s in ss:
            if isinstance(s, P.Assign):
                acc.add("pin_put" if s.var.name.startswith("po") else "assign")
                if s.nb and s.var.name.startswith("r"):
                    acc.add("nb")
                if _reads(s.value) & pins_in:
                    acc.add("pin_get")
                if _has_op(s.value, "aread"):
                    acc.add("table")
                if s.var.name == "k56" and s.value.op == "concat" and _reads(s.value) == {"k56"}:
                    acc.add("rotate56")
            elif isinstance(s, P.Await):
                if s.cond is not None and _reads(s.cond) & pins_in:
                    acc.add("pin_get")
                if not s.initial:
                    acc.add("tick" if s.cond is None else "await_pin")
            elif isinstance(s, P.Region):
                acc.add("put" if s.call.endswith(".put") else "get")
            elif isinstance(s, P.If):
                acc.add("if")
                walk(s.then, False)
                walk(s.orelse, False)
            elif isinstance(s, P.Loop):
                if not top:
                    acc.add("trip_loop" if s.trip is not None else "wait_loop")
                    if s.trip == 16:
                        acc.add("trip16")
                walk(s.body, False)
            elif isinstance(s, P.Break):
                acc.add("break")
            elif isinstance(s, P.Continue):
                acc.add("continue")
    for pr in d.procs:
        walk(pr.body, True)
    return acc


def _reads(t: T.Term, acc: Optional[Set[str]] = None) -> Set[str]:
    acc = set() if acc is None else acc
    if t.op == "var":
        acc.add(t.name)
    for a in t.args:
        _reads(a, acc)
    return acc


def _has_op(t: T.Term, op: str) -> bool:
    return t.op == op or any(_has_op(a, op) for a in t.args)
