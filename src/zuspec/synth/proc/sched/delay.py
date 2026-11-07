"""The delay engine: clock edges where the logic would break the period.

It schedules as written, then walks each untimed process in program order,
keeping, per path, what each var holds in the current cycle as a term over
the cycle's start (registers, inputs, and nets as the logic that drives them:
continuous assignments and combinational processes). Arrival times come from the timing analysis's own costing
(:class:`.timing._Arrival` with a :class:`~.delay.DelayModel`), so LUT packing,
select trees and carry chains count as they do there.

Where the logic goes over the budget (the period less the endpoint's wire,
setup and margin), the engine adds an edge at the latest legal point
(``random.edge_points``) before it in that cycle, and walks again. An edge
inside one arm of an ``if`` costs cycles on that arm's paths only; an ``if``
whose arms both fit stays one cycle (if-conversion, as the lowering does it).
What is checked against the budget, as it would be written into a register:

  - every assignment's value, selected by the conditions of the path to it;
  - every condition (``if``, loop, ``await``): it selects the next state.

A path the engine can't cut (timed code, a call, a stretch with no legal
point) is left as it is and reported. An assignment that alone is over the
budget is split into one operator per assignment (proc.threeaddr) so an edge
can go inside it; one operator alone over the budget is reported.

Budget loop (``rounds`` > 1): lower the schedule (with Netlist.trace), run
``timing.analyze`` on it, and for each path over the period find, from the
trace, the statement on it to put an edge before (the latest whose cut leaves
the rest within the period); schedule again with those edges. When no path
maps back to a statement, lower the whole budget by the excess instead. At
most ``rounds`` lowerings. A budget that gives
a schedule already lowered is lowered again by the same step first (placing
is cheap, lowering is not). The result is the round that met the period with
the fewest edges, else the one with the best worst path.

Options (``delay:period=<p>,model=<m>,...``):

  - ``period``: the clock period, in ns (in levels for the ``unit`` model);
  - ``model``: a delay model, built-in name or JSON file (default ``unit``);
  - ``wire``, ``margin``: override the model's (its units);
  - ``rounds``: the most lowerings of the budget loop (default 1: none);
  - ``split``: 0 to never split an assignment (default 1);
  - ``check``: what the budget loop holds to the period: ``netlist`` (the
    default), the netlist's worst path, state decode included; ``state``, the
    worst state's own paths (the decode left out);
  - ``lower``: the :class:`~..lower.LowerOptions` the budget loop lowers with
    (from a flow, not a spec string).

``Design.scheduled`` is ``delay:<period>``; ``DelayEngine.last`` is a report
of the last run (``DelayReport``).
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Set, Tuple

from .. import ir as P
from .. import term as T
from ..delay import FREE_OPS, DelayModel
from ..lockcheck import check_locks, erase_locks
from ..threeaddr import ops as _ops, split_assign
from ..timing import _Arrival
from ..unroll import unroll_loops
from . import Scheduler
from .aswritten import drop_regions
from .random import Point, _children, edge_points, insert_edges

MAX_CUTS = 10000


@dc.dataclass
class Violation:
    """A path over the budget the engine could not cut."""
    proc: str
    what: str            # 'assign <var>' | 'condition'
    loc: str
    arrival: float
    start: str           # the label of the await the cycle starts at

    def text(self, scale: float, unit: str) -> str:
        return (f"{self.proc}: {self.what} at {self.loc or '?'} arrives at "
                f"{self.arrival / scale:.2f} {unit} (cycle from {self.start or 'start'})")


@dc.dataclass
class DelayReport:
    period: float                       # the model's units
    budget: float                       # the last round's
    edges: int = 0
    splits: int = 0
    rounds: List[Tuple[float, Optional[float]]] = dc.field(default_factory=list)
    violations: List[Violation] = dc.field(default_factory=list)
    # per edge: what it was cut for (the path over the budget without it)
    cuts: List[Violation] = dc.field(default_factory=list)
    scale: float = 1.0
    unit: str = ""

    def lines(self) -> List[str]:
        s, u = self.scale, self.unit
        out = [f"delay: period {self.period / s:.2f} {u}, budget {self.budget / s:.2f} {u}: "
               f"{self.edges} edges, {self.splits} assignments split"]
        for b, w in self.rounds:
            out.append(f"delay: round budget {b / s:.2f} {u}: worst "
                       + (f"{w / s:.2f} {u}" if w is not None else "not analyzed"))
        out += ["delay: edge for " + v.text(s, u) for v in self.cuts]
        out += ["delay: over budget, not cut: " + v.text(s, u) for v in self.violations]
        return out


class DelayEngine(Scheduler):
    name = "delay"
    last: Optional[DelayReport] = None

    def schedule(self, d: P.Design, opts: Optional[Dict[str, object]] = None) -> P.Design:
        o = dict(opts or {})
        if "period" not in o and "seed" in o:        # delay:<period>
            o["period"] = o.pop("seed")
        if "period" not in o:
            raise ValueError("delay: needs a period (delay:period=<ns>)")
        model = DelayModel.load(str(o.pop("model", "") or "unit"))
        kw = {k: float(o.pop(k)) for k in ("wire", "margin") if o.get(k) not in (None, "", 0)}
        o.pop("wire", None), o.pop("margin", None)
        if kw:
            model = model.with_(**kw)
        scale = 1000.0 if model.units == "ps" else 1.0
        period = float(o.pop("period")) * scale
        rounds = max(1, int(o.pop("rounds", 1)))
        split = str(o.pop("split", 1)) not in ("0", "false", "False")
        lopts = o.pop("lower", None)
        check = str(o.pop("check", "netlist"))
        if check not in ("netlist", "state"):
            raise ValueError(f"delay: check={check}: netlist or state")
        if o:
            raise ValueError(f"delay: unknown options ({', '.join(sorted(o))}); "
                             "have period, model, wire, margin, rounds, split, check, lower")
        check_locks(d)
        base = unroll_loops(erase_locks(d))
        tail = model.wire + model.setup + model.margin
        budget = period - tail
        rep = DelayReport(period, budget, scale=scale,
                          unit="ns" if model.units == "ps" else model.units)
        best = None                     # (key, schedule, report fields)
        lowered = set()                 # the schedules lowered so far (edge points)
        step = 0.0
        forced: Dict[int, Violation] = {}   # statement -> why an edge goes before it
        while True:
            s, edges, splits, viol, cuts, sig = place(base, model, budget, split, forced)
            if sig in lowered:
                # the same schedule as one already measured: tighten further
                # before spending a lowering on it
                if step <= 0 or budget - step <= 0:
                    break
                budget -= step
                continue
            lowered.add(sig)
            out = dc.replace(drop_regions(s, keep_calls=True),
                             scheduled=f"{self.name}:{period / scale:g}")
            worst, nl, trep = _measure(out, model, lopts, check) if rounds > 1 \
                else (None, None, None)
            rep.rounds.append((budget, worst))
            key = (0 if worst is None or worst <= period else 1,
                   edges if worst is None or worst <= period else worst, edges)
            if best is None or key < best[0]:
                best = (key, out, (budget, edges, splits, viol, cuts))
            if worst is None or worst <= period or len(rep.rounds) >= rounds:
                break
            # cut the measured paths where the source allows; when none can
            # be mapped back to a statement, tighten the whole budget
            new = {k: v for k, v in _traced_cuts(trep, nl, period, model).items()
                   if k not in forced}
            step = worst - period
            if new:
                # (if none of them may take an edge, the schedule is the same
                # and the loop above tightens the budget by step instead)
                forced.update(new)
                continue
            budget -= step
        out = best[1]
        rep.budget, rep.edges, rep.splits, rep.violations, rep.cuts = best[2]
        DelayEngine.last = rep
        return out


def _measure(d: P.Design, model: DelayModel, lopts=None, check: str = "netlist"):
    """Lower ``d`` (with the trace, Netlist.trace) and analyse it: (the
    worst arrival ``check`` holds to the period, netlist, timing report)."""
    from ..lower import LowerOptions, lower, optimize
    from ..timing import analyze
    from . import finish
    lo = dc.replace(lopts or LowerOptions(), trace=True)
    nl = optimize(lower(finish(d), lo))
    # the netlist's worst path, state decode included (what place and route
    # sees); a state's own paths leave the decode out
    rep = analyze(nl, model)
    if check == "state":
        w = rep.worst_state()
        if w is not None and w.worst is not None:
            return w.worst.arrival, nl, rep
    return (rep.worst.arrival if rep.worst is not None else None), nl, rep


def _traced_cuts(rep, nl, period: float, model: DelayModel) -> Dict[int, Violation]:
    """For each endpoint over the period, the statements to put an edge
    before: walking back along its path, the latest step an assignment or a
    branch of the source computes (Netlist.trace) where cutting before it
    leaves the rest of the path within the period; and, if possible, the part
    before it too. {id(statement): why}."""
    out: Dict[int, Violation] = {}
    if rep is None or not getattr(nl, "trace", None):
        return out
    reg_tail = model.wire + model.setup + model.margin
    for e in rep.registers:
        if e.arrival <= period or not e.path:
            continue
        tail = e.arrival - e.path[-1].arrival
        good, fair = None, None
        for i in range(len(e.path) - 1, 0, -1):
            ss = [x for x in nl.trace.get(e.path[i].term, [])
                  if isinstance(x, (P.Assign, P.If))]
            if not ss:
                continue
            pred = e.path[i - 1].arrival
            if e.arrival - pred + model.clk_to_q > period:
                break                   # cutting earlier leaves even more after
            fair = fair or ss
            if pred + reg_tail <= period:
                good = ss
                break
        for x in good or fair or []:
            out.setdefault(id(x), Violation("", f"path into {e.name}", x.loc, e.arrival,
                                            "measured"))
    return out


def place(d: P.Design, model: DelayModel, budget: float, split: bool = True,
          forced: Optional[Dict[int, Violation]] = None):
    """``d`` (unrolled, no locks) with edges where the logic breaks
    ``budget``, and before each statement of ``forced`` (by id) where an edge
    may go: (design, edges, assignments split, violations, what each edge was
    cut for, a key that tells two placements apart)."""
    nsplit = 0
    split_done: Set[int] = set()
    while True:
        legal = set(edge_points(d))
        wires = _wires(d)
        an = _Arrival(model, {v.name for v in d.vars if v.name not in wires}, wires,
                      model.clk_to_q)
        edges: Dict[Point, int] = {}
        viol: List[Violation] = []
        why: Dict[Point, Violation] = {}
        bad: List[P.Assign] = []
        if forced:
            for sid, pt in _positions(d).items():
                if sid in forced and pt in legal:
                    edges[pt] = 1
                    why[pt] = forced[sid]
        for pi, proc in enumerate(d.procs):
            if proc.comb or proc.timed:
                continue
            # cut until the walk fits; a path still over the budget after its
            # cuts gets none (they would cost cycles and not meet it): drop
            # them and walk again without cutting for it
            nocut: Set[int] = set()
            while True:
                mine: Dict[int, List[Point]] = {}
                w = _Walk(pi, proc, an, budget, legal, edges, nocut)
                for _ in range(MAX_CUTS):
                    try:
                        w.run()
                        break
                    except _Cut as c:
                        for pt in c.points:
                            edges[pt] = 1
                            why[pt] = c.why
                        mine.setdefault(c.stmt, []).extend(c.points)
                vain = [k for k in w.over if k in mine]
                if not vain:
                    break
                for k in vain:
                    for pt in mine[k]:
                        edges.pop(pt, None)
                    nocut.add(k)
            viol += w.viol
            bad += [a for a in w.unfixable
                    if a.pt_ok and id(a.stmt) not in split_done and _ops(a.stmt.value) > 1]
        if not (split and bad):
            return (insert_edges(d, edges, tag="delay"), len(edges), nsplit, viol,
                    [why[p] for p in sorted(edges, key=lambda p: (p[0], _order(p)))],
                    (nsplit, frozenset(edges)))
        d = _split(d, {id(b.stmt) for b in bad})
        split_done |= {id(b.stmt) for b in bad}
        nsplit += len(bad)


def _positions(d: P.Design) -> Dict[int, Point]:
    """id(statement) -> the point just before it."""
    out: Dict[int, Point] = {}

    def walk(pi, stmts, path):
        for i, s in enumerate(stmts):
            out[id(s)] = (pi, path, i)
            for key, ss in _children(s):
                walk(pi, ss, path + (i, key))
    for pi, p in enumerate(d.procs):
        walk(pi, p.body, ())
    return out


def _wires(d: P.Design) -> Dict[str, T.Term]:
    """Nets as the terms that drive them: continuous assignments, and the
    combinational processes' outputs (a transactor's ready and valid are often
    logic on its state register, not inputs)."""
    from ..lower import LowerError, _lower_comb
    wires = {a.var.name: a.value for a in d.assigns}
    try:
        wires.update(_lower_comb(d, {v: T.var(v.name, v.w) for v in d.vars}, []))
    except LowerError:
        pass                    # the lowering reports it
    return wires


def _split(d: P.Design, which: Set[int]) -> P.Design:
    names = {v.name for v in d.vars}
    new: List[P.Var] = []

    def fresh_for(proc: P.Proc):
        def fresh(w: int) -> P.Var:
            k = len(new)
            while f"{proc.name}_dly{k}" in names:
                k += 1
            v = P.Var(f"{proc.name}_dly{k}", w, origin="temporary")
            names.add(v.name)
            new.append(v)
            return v
        return fresh

    def walk(stmts: List[P.Stmt], fresh) -> List[P.Stmt]:
        out: List[P.Stmt] = []
        for s in stmts:
            if isinstance(s, P.Assign) and id(s) in which:
                out += split_assign(s, fresh)
                continue
            if isinstance(s, P.If):
                s = dc.replace(s, then=walk(s.then, fresh), orelse=walk(s.orelse, fresh))
            elif isinstance(s, (P.Loop, P.Region)):
                s = dc.replace(s, body=walk(s.body, fresh))
            elif isinstance(s, P.Par):
                s = dc.replace(s, branches=[walk(b, fresh) for b in s.branches])
            out.append(s)
        return out
    procs = [dc.replace(p, body=walk(p.body, fresh_for(p))) for p in d.procs]
    return dc.replace(d, procs=procs, vars=list(d.vars) + new)


# ---------------------------------------------------------------- the walk
def _nb_key(q: T.Term) -> T.Term:
    return T.var(q.name + "\0nb", q.w)


def _order(pt: Point):
    return tuple(str(x) if not isinstance(x, int) else f"{x:08d}" for x in pt[1]) + \
        (f"{pt[2]:08d}",)


def _union(a: Tuple[Point, ...], b: Tuple[Point, ...]) -> Tuple[Point, ...]:
    return tuple(dict.fromkeys(a + b))


class _Cut(Exception):
    def __init__(self, points: Tuple[Point, ...], stmt: int, why: Violation):
        self.points, self.stmt, self.why = points, stmt, why


@dc.dataclass
class _Bad:
    stmt: P.Assign
    pt_ok: bool          # an edge may go before it (it is in untimed code)


@dc.dataclass
class _Cyc:
    """Per path: what vars hold in this cycle, the condition of the path
    since the cycle started, the latest legal point after some logic, and
    the await the cycle started at."""
    env: Dict[T.Term, T.Term]
    guard: T.Term = T.ONE
    # the latest legal point after some logic on each path that merged into
    # this one: a cut for what follows goes at all of them
    last: Tuple[Point, ...] = ()
    work: bool = False
    start: str = ""
    crossed: bool = False            # went through an edge

    def copy(self) -> "_Cyc":
        return dc.replace(self, env=dict(self.env))


class _Walk:
    def __init__(self, pi: int, proc: P.Proc, an: _Arrival, budget: float,
                 legal: Set[Point], edges: Dict[Point, int], nocut: Set[int] = frozenset()):
        self.pi, self.proc, self.an, self.budget = pi, proc, an, budget
        self.legal, self.edges, self.nocut = legal, edges, nocut
        self.over: Dict[int, float] = {}     # statements left over the budget
        self.viol: List[Violation] = []
        self.unfixable: List[_Bad] = []
        self._seen: Set[int] = set()

    def run(self) -> None:
        self.viol, self.unfixable, self._seen, self.over = [], [], set(), {}
        self._list(self.proc.body, (), _Cyc({}))

    # -------------------------------------------------------- statements
    def _list(self, stmts: List[P.Stmt], path, c: _Cyc) -> _Cyc:
        for i, s in enumerate(stmts):
            c = self._point((self.pi, path, i), c)
            c = self._stmt(s, path, i, c)
        return self._point((self.pi, path, len(stmts)), c)

    def _point(self, pt: Point, c: _Cyc) -> _Cyc:
        if pt in self.edges:
            return self._edge(c, f"delay at {pt[1]}@{pt[2]}")
        if pt in self.legal and c.work:
            c.last = (pt,)
        return c

    @staticmethod
    def _edge(c: _Cyc, label: str) -> _Cyc:
        return _Cyc({}, start=label, crossed=True)

    def _stmt(self, s: P.Stmt, path, i: int, c: _Cyc) -> _Cyc:
        if isinstance(s, P.Assign):
            val = self._sub(s.value, c)
            q = T.var(s.var.name, s.var.w)
            # what the register gets: this write or, off this path, the
            # cycle's earlier write of the same kind (a pending nonblocking
            # write is kept under its own key, which no source term reads)
            key = _nb_key(q) if s.nb else q
            old = c.env.get(key, c.env.get(q, q) if not s.nb else q)
            sel = T.ite(c.guard, val, old) if c.guard is not T.ONE else val
            self._check(sel, c, s, f"assign {s.var.name}", s.loc,
                        (self.pi, path, i) in self.legal)
            c.env[key] = val if not s.nb else sel
            c.work = c.work or self._arr(val) > self.an.input_delay
            return c
        if isinstance(s, P.Await):
            if s.cond is None:
                return self._edge(c, s.label)
            cond = self._sub(s.cond, c)
            self._check(cond, c, s, "condition", s.loc, False)
            c.guard = T.and_(c.guard, cond)
            c.work = True               # what follows is selected by it
            return c
        if isinstance(s, P.If):
            cond = self._sub(s.cond, c)
            self._check(cond, c, s, "condition", s.loc, False)
            t, e = c.copy(), c.copy()
            t.guard, e.guard = T.and_(c.guard, cond), T.and_(c.guard, T.not_(cond))
            t.crossed = e.crossed = False
            t.work = e.work = True
            t = self._list(s.then, path + (i, "then"), t)
            e = self._list(s.orelse, path + (i, "else"), e)
            return self._merge(c, cond, t, e)
        if isinstance(s, P.Loop):
            # round the loop twice: the second time from where the first ends
            body = path + (i, "body")
            first = self._loop_body(s, body, c.copy())
            again = first.copy()
            again.guard = c.guard if not first.crossed else T.ONE
            again = self._loop_body(s, body, again)
            again.crossed = again.crossed or first.crossed
            # a while loop may run no times: what was before goes on too
            return self._join(c, again) if s.pre is not None else again
        if isinstance(s, P.Region):
            return self._list(s.body, path + (i, "body"), c)
        if isinstance(s, P.Par):
            for k, b in enumerate(s.branches):
                c = self._list(b, path + (i, k), c)
            return c
        return c                      # Break, Continue, Lock

    def _loop_body(self, s: P.Loop, path, c: _Cyc) -> _Cyc:
        if s.pre is not None:
            cond = self._sub(s.pre, c)
            self._check(cond, c, s, "condition", "", False)
            c.guard = T.and_(c.guard, cond)
            c.work = True
        c.crossed = False
        c = self._list(s.body, path, c)
        if s.post is not None:
            self._check(self._sub(s.post, c), c, s, "condition", "", False)
        return c

    def _join(self, before: _Cyc, after: _Cyc) -> _Cyc:
        """Either path goes on: per var, the later of the two."""
        if not after.crossed:
            out = after.copy()
            out.guard = before.guard
            return out
        out = after.copy()
        for k, v in before.env.items():
            if self._arr(v) > self._arr(out.env.get(k, k)):
                out.env[k] = v
        out.crossed = True
        out.last = _union(after.last, before.last)
        return out

    def _merge(self, c: _Cyc, cond: T.Term, t: _Cyc, e: _Cyc) -> _Cyc:
        keys = set(t.env) | set(e.env)
        out = c.copy()
        out.work = c.work or t.work or e.work
        if not (t.crossed or e.crossed):
            for k in keys:
                a, b = t.env.get(k, c.env.get(k, k)), e.env.get(k, c.env.get(k, k))
                out.env[k] = a if a is b else T.ite(cond, a, b)
            # a cut in each arm is later than one before the if
            out.last = _union(t.last, e.last) if t.last and e.last else \
                (c.last or t.last or e.last)
            return out
        # a path went through an edge: what follows runs in different cycles
        # on the two paths; keep the later value of each var
        for k in keys:
            a = t.env.get(k, k if t.crossed else c.env.get(k, k))
            b = e.env.get(k, k if e.crossed else c.env.get(k, k))
            out.env[k] = a if self._arr(a) >= self._arr(b) else b
        out.crossed = True
        out.last = _union(t.last if (t.crossed or t.last) else c.last,
                          e.last if (e.crossed or e.last) else c.last)
        if t.crossed and e.crossed:
            out.guard = T.ONE
            out.work = t.work or e.work
            out.start = t.start or e.start
        return out

    # -------------------------------------------------------- arrival
    def _sub(self, t: T.Term, c: _Cyc) -> T.Term:
        return T.substitute(t, c.env, {}) if c.env else t

    def _arr(self, t: T.Term) -> float:
        a = self.an.of(t)
        return a if a != float("-inf") else 0.0

    def _check(self, t: T.Term, c: _Cyc, s, what: str, loc: str, pt_ok: bool) -> None:
        if id(s) in self._seen:
            return
        a = self._arr(t)
        if a <= self.budget:
            return
        v = Violation(self.proc.name, what, loc, a, c.start)
        if c.last and id(s) not in self.nocut:
            raise _Cut(c.last, id(s), v)
        self._seen.add(id(s))
        self.over[id(s)] = a
        self.viol.append(v)
        if isinstance(s, P.Assign):
            self.unfixable.append(_Bad(s, pt_ok))
