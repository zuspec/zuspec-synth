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
most ``rounds`` lowerings.

With ``tails=1`` the budget loop first looks at what the walk leaves out:
the walk sees one state's code, the netlist merges every state's writes
into each register (a select by state, and the state decode), so a value
the walk times at the budget can arrive well after it. Each round measures,
per register, its arrival with the states merged less its worst single
state's (the conditions: the same for the state register), and the next
placement holds that register's writes to the budget less that (the most
measured so far). Only when that gives a schedule already lowered does the
loop fall back to the traced cuts, then the whole budget. A budget that gives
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
    (from a flow, not a spec string);
  - ``tails``: 1 to hold each register to the period with the states'
    merge into it (above; needs ``rounds`` > 1; default 0);
  - ``hoist``: a fraction; an ``if`` chain with at least that fraction of
    its arms cut at their start gets one edge before it instead (``place``;
    1: only when every arm is, which keeps every path's cycles; default 0,
    off).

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
        how = str(o.pop("place", "late"))
        if how not in ("late", "cost"):
            raise ValueError(f"delay: place={how}: late or cost")
        statecost = float(o.pop("statecost", 32))
        use_tails = str(o.pop("tails", 0)) not in ("0", "false", "False")
        hoist = float(o.pop("hoist", 0) or 0)
        cost = statecost if how == "cost" else None
        if o:
            raise ValueError(f"delay: unknown options ({', '.join(sorted(o))}); "
                             "have period, model, wire, margin, rounds, split, check, lower, "
                             "place, statecost, tails, hoist")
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
        tails: Dict[str, Dict[str, float]] = {}  # proc -> register -> merge (tails=1)
        while True:
            s, edges, splits, viol, cuts, sig = place(base, model, budget, split, forced, cost,
                                                      tails, hoist)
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
            if use_tails and _raise_tails(tails, _merge_tails(trep, nl)):
                continue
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


def _merge_tails(rep, nl) -> Dict[str, Dict[str, float]]:
    """Per process, per register it writes: the register's arrival with all
    states merged less its worst single state's (key ``""``: the state
    register). Registers no state of a process times are left out."""
    svar = {pi.proc.name: pi.state_var for pi in getattr(nl, "procs", []) or []}
    worst: Dict[str, Dict[str, float]] = {}
    for st in rep.states:
        w = worst.setdefault(st.proc, {})
        for e in st.endpoints:
            if e.kind == "reg":
                w[e.name] = max(w.get(e.name, float("-inf")), e.arrival)
    allr = {e.name: e.arrival for e in rep.registers if e.kind == "reg"}
    out: Dict[str, Dict[str, float]] = {}
    for proc, w in worst.items():
        for n, a in w.items():
            if n in allr and allr[n] > a:
                out.setdefault(proc, {})["" if n == svar.get(proc) else n] = allr[n] - a
    return out


def _raise_tails(tails: Dict[str, Dict[str, float]], new: Dict[str, Dict[str, float]]) -> bool:
    """Raise *tails* to *new* where it is higher (by over 1% of it); whether
    any changed."""
    changed = False
    for proc, m in new.items():
        t = tails.setdefault(proc, {})
        for n, x in m.items():
            if x > t.get(n, 0.0) * 1.01 + 1e-9:
                t[n] = x
                changed = True
    return changed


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
          forced: Optional[Dict[int, Violation]] = None, cost: Optional[float] = None,
          tails: Optional[Dict[str, Dict[str, float]]] = None, hoist: float = 0.0):
    """``d`` (unrolled, no locks) with edges where the logic breaks
    ``budget``, and before each statement of ``forced`` (by id) where an edge
    may go: (design, edges, assignments split, violations, what each edge was
    cut for, a key that tells two placements apart).

    *cost* None: an edge for a path goes at the latest legal point before
    where it breaks the budget. A number: at the cheapest of the points on
    the path whose cut leaves the rest within the budget (:class:`_Price`;
    *cost* is what one more state counts, in register bits), else the
    latest.

    *tails*: per process name, per register var, what merging the states
    adds into it (``""``: the state register); that register's writes (the
    conditions, for ``""``) are held to *budget* less it.

    *hoist* > 0: an ``if`` (with the ``else if`` chain under it) whose arms
    start with an edge, at least that fraction of them, takes one edge
    before it instead (:func:`_hoist`), and the walk goes again."""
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
            price = _Price(d, pi, proc, edges, cost) if cost is not None else None
            # cut until the walk fits; a path still over the budget after its
            # cuts gets none (they would cost cycles and not meet it): drop
            # them and walk again without cutting for it
            for _ in range(MAX_CUTS):
                nocut: Set[int] = set()
                while True:
                    mine: Dict[int, List[Point]] = {}
                    w = _Walk(pi, proc, an, budget, legal, edges, nocut, price,
                              (tails or {}).get(proc.name))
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
                if not (hoist and _hoist(pi, proc, edges, legal, why, hoist)):
                    break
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


def _hoist(pi: int, proc: P.Proc, edges: Dict[Point, int], legal: Set[Point],
           why: Dict[Point, Violation], frac: float) -> bool:
    """One edge before an ``if`` for the edges at the start of its arms.

    The arms are the leaves of the ``else if`` chain under the ``if`` (an
    ``else`` that is one ``if`` and has no edge at its start is that if's
    arms). Where at least *frac* of them start with an edge, and the point
    before the ``if`` is legal, those edges go and one goes before the
    ``if``. Every path through a cut arm crosses an edge at the same place
    as before, and the cut arms now continue in one state, not one each, so
    what they write meets in a select by the condition, not by state. An arm
    without an edge gets one more cycle. The arms' start points stop being
    legal (the walk does not cut there again). Whether any moved."""
    moved = False

    def leaves(s: P.If, path) -> List[Tuple[Point, bool]]:
        out = []
        for arm, ss in (("then", s.then), ("else", s.orelse)):
            pt = (pi, path + (arm,), 0)
            if pt not in edges and len(ss) == 1 and isinstance(ss[0], P.If):
                out += leaves(ss[0], path + (arm, 0))
            else:
                out.append((pt, pt in edges))
        return out

    def walk(stmts: List[P.Stmt], path) -> None:
        nonlocal moved
        for i, s in enumerate(stmts):
            here = (pi, path, i)
            if isinstance(s, P.If):
                lv = leaves(s, path + (i,))
                cut = [pt for pt, c in lv if c]
                if len(cut) >= 2 and len(cut) >= frac * len(lv) and here in legal \
                        and here not in edges:
                    edges[here] = 1
                    why[here] = why.get(cut[0]) or Violation(proc.name, "hoisted", s.loc, 0.0, "")
                    for pt, _ in lv:
                        edges.pop(pt, None)
                        why.pop(pt, None)
                        legal.discard(pt)
                    moved = True
                    continue
                walk(s.then, path + (i, "then"))
                walk(s.orelse, path + (i, "else"))
            elif isinstance(s, (P.Loop, P.Region)):
                walk(s.body, path + (i, "body"))
            elif isinstance(s, P.Par):
                for k, b in enumerate(s.branches):
                    walk(b, path + (i, k))

    walk(proc.body, ())
    return moved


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
    # with _Price: every cut set on the path since the cycle started (a
    # point, or the points of the arms that merged), with the latest
    # arrival of any value at it
    cands: Tuple[Tuple[Tuple[Point, ...], float], ...] = ()
    work: bool = False
    start: str = ""
    crossed: bool = False            # went through an edge

    def copy(self) -> "_Cyc":
        return dc.replace(self, env=dict(self.env))


class _Walk:
    def __init__(self, pi: int, proc: P.Proc, an: _Arrival, budget: float,
                 legal: Set[Point], edges: Dict[Point, int], nocut: Set[int] = frozenset(),
                 price: Optional["_Price"] = None, tails: Optional[Dict[str, float]] = None):
        self.pi, self.proc, self.an, self.budget = pi, proc, an, budget
        # what merging the states adds into a register (by var; "" for the
        # state register, which the conditions select): its writes are held
        # to the budget less that
        self.tails = tails or {}
        self.legal, self.edges, self.nocut = legal, edges, nocut
        self.price = price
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
            if self.price is not None:
                c.cands = c.cands + (((pt,), self._now(c)),)
        return c

    def _now(self, c: _Cyc) -> float:
        """The latest arrival of any value the path holds."""
        return max((self._arr(v) for v in c.env.values()), default=0.0)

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
                        (self.pi, path, i) in self.legal, s.var.name)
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
        out.cands = ((out.last, self._now(out)),) if out.last else ()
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
            if self.price is not None and t.last and e.last:
                out.cands = c.cands + ((out.last, self._now(out)),)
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
        out.cands = ((out.last, self._now(out)),) if out.last else ()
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

    def _check(self, t: T.Term, c: _Cyc, s, what: str, loc: str, pt_ok: bool,
               var: str = "") -> None:
        if id(s) in self._seen:
            return
        a = self._arr(t)
        b = self.budget - self.tails.get(var, 0.0)
        if a <= b:
            return
        v = Violation(self.proc.name, what, loc, a, c.start)
        if c.last and id(s) not in self.nocut:
            raise _Cut(self._choose(c, a, b), id(s), v)
        self._seen.add(id(s))
        self.over[id(s)] = a
        self.viol.append(v)
        if isinstance(s, P.Assign):
            self.unfixable.append(_Bad(s, pt_ok))


    def _choose(self, c: _Cyc, a: float, b: float) -> Tuple[Point, ...]:
        """Where the edge for a value arriving at *a* goes: the latest point,
        or with _Price the cheapest point whose cut leaves the rest of the
        path within the budget (the latest of equals)."""
        if self.price is None:
            return c.last
        fits = [(self.price.of(pts), -k, pts) for k, (pts, now) in enumerate(c.cands)
                if a - now + self.an.input_delay <= b]
        return min(fits)[2] if fits else c.last


class _Price:
    """What an edge at a set of points costs: the register bits it adds
    (vars live there that no edge carries yet) plus *state* per point (each
    point is at least one more state).

    Liveness is backward over the process's statements, by var, whole
    width; a var counts when it is a register-kind var (an input is no
    flop)."""

    def __init__(self, d: P.Design, pi: int, proc: P.Proc, edges: Dict[Point, int],
                 state: float):
        self.state = state
        self.w = {v.name: v.w for v in d.vars if v.kind == "reg"}
        self.pi = pi
        self.live: Dict[Point, frozenset] = {}
        self._await: Dict[int, frozenset] = {}
        self._loops: List[Tuple[Set[str], Set[str]]] = []
        self._list(proc.body, (), set())
        # what already crosses an edge: live at a wait or at an edge placed
        carried: Set[str] = set()
        for x in self._await.values():
            carried |= x
        for pt in edges:
            carried |= self.live.get(pt, frozenset())
        self.carried = carried

    def of(self, pts: Tuple[Point, ...]) -> float:
        bits = set()
        for pt in pts:
            bits |= self.live.get(pt, frozenset())
        return sum(self.w.get(n, 0) for n in bits - self.carried) + self.state * len(pts)

    @staticmethod
    def _reads(t: Optional[T.Term]) -> Set[str]:
        return {x.name for x in T.leaves(t)} if t is not None else set()

    def _list(self, stmts: List[P.Stmt], path, out: Set[str]) -> Set[str]:
        live = set(out)
        self.live[(self.pi, path, len(stmts))] = frozenset(live)
        for i in range(len(stmts) - 1, -1, -1):
            live = self._stmt(stmts[i], path, i, live)
            self.live[(self.pi, path, i)] = frozenset(live)
        return live

    def _stmt(self, s: P.Stmt, path, i: int, live: Set[str]) -> Set[str]:
        if isinstance(s, P.Assign):
            if not s.nb:
                live = live - {s.var.name}
            return live | self._reads(s.value)
        if isinstance(s, P.Await):
            live = live | self._reads(s.cond)
            self._await[id(s)] = frozenset(live)
            return live
        if isinstance(s, P.If):
            return (self._reads(s.cond) | self._list(s.then, path + (i, "then"), live)
                    | self._list(s.orelse, path + (i, "else"), live))
        if isinstance(s, P.Region):
            return self._list(s.body, path + (i, "body"), live)
        if isinstance(s, P.Par):
            for k in range(len(s.branches) - 1, -1, -1):
                live = self._list(s.branches[k], path + (i, k), live)
            return live
        if isinstance(s, P.Loop):
            # round the loop to a fixpoint; break goes to what follows it,
            # continue to the head
            cond = self._reads(s.pre) | self._reads(s.post)
            exit_ = set(live)
            head: Set[str] = set()
            while True:
                self._loops.append((exit_, head))
                body_in = self._list(s.body, path + (i, "body"), head | exit_ | cond)
                self._loops.pop()
                new = body_in | cond | (exit_ if s.pre is not None else set())
                if new <= head:
                    return head
                head = head | new
        if isinstance(s, P.Break):
            return set(self._loops[-1][0]) if self._loops else live
        if isinstance(s, P.Continue):
            return set(self._loops[-1][1]) if self._loops else live
        return live
