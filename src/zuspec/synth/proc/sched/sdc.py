"""The sdc engine's constraint graph (synthesis-algorithms-plan "### B3").

A scheduling unit is a *region*: a maximal run of assignments in one
statement list of untimed code, between the statements that stay where they
are (awaits, calls and other regions, ifs, loops). Each assignment (an *op*)
gets an integer cycle ``s`` counted from the region's start; a node ``end``
is the cycle the region's successor (an await's condition, a loop's, the next
statement) runs in. Every constraint is a difference ``s_v - s_u <= c``:

  - causality, per var: a read after a blocking write to it
    (``s_r >= s_w``), a write after a write (``s_w2 >= s_w1``), a write after a
    read (``s_r <= s_w``: the read sees the old value); a nonblocking write's
    value lands after its cycle, so a read after it in the region stays in its
    cycle or before (``s_r <= s_w``);
  - delay against the period: for an op ``j`` downstream of ``i`` (through
    reads of writes in the region), the arrival of ``j``'s value with every op
    on the way from ``i`` chained into it and the rest registered
    (:class:`..timing._Arrival`, as the delay engine costs a cycle) over the
    budget gives ``s_j >= s_i + 1``; an op alone over it can't be scheduled
    (``s_j >= s_j + 1``: a negative cycle);
  - I/O: an op that reads an input or writes an output stays in the region's
    first cycle (``s = 0``), as written;
  - every op at or after the start and at or before ``end``;
  - backedges (``ii`` given, a region that is a whole loop body): a var
    written at ``i`` and read at ``j`` before any write in the body (the last
    iteration's value) gives ``s_i - s_j <= ii - 1``;
  - ``latency``: optionally ``end <= latency``.

Feasibility is Bellman-Ford (:func:`feasible`): the system has a solution
iff the graph (an edge ``u -> v`` of weight ``c`` per constraint) has no
negative cycle; one that does is reported by its constraints. The earliest
solution (:func:`asap`) is the shortest paths of the reversed graph, negated.
The objective (:func:`min_regs`) is register bits, ``width x cycles live``
per op, at the fewest cycles or a given latency: a min-cost flow on the
dual. The period is searched by :func:`min_budget`: bisection over the
chains' arrivals, for a latency. :class:`SdcEngine` (``sdc:period=..``)
places the clock edges: ops reordered by (cycle, program order), an edge
between cycles (B3.4a; kept loops unrolled first, as the delay engine).

A kept loop (``Loop.trip``) is not a region: it runs in one cycle as
written. :func:`pick_unroll` keeps it rolled and chooses how many iterations
one pass of its body does: it unrolls by ``k`` (``unroll.unroll_by``) and
keeps the largest ``k`` whose ``k``-copy body, as a region, fits one cycle at
the period (B3.3b); ``SdcEngine`` with ``keep=1`` emits it, one pass of the
body per cycle (B3.4b).
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Set, Tuple

from .. import ir as P
from .. import term as T
from ..delay import DelayModel
from ..timing import _Arrival
from . import Scheduler
from .delay import _wires
from .random import _children, _where, edge_points

START, END = "start", "end"


@dc.dataclass
class Edge:
    """``s[v] - s[u] <= c``, and why."""
    u: object
    v: object
    c: int
    why: str
    delay: bool = False             # from the period (rebudget replaces it)


@dc.dataclass
class Region:
    """One unit: ``ops`` (assignments, program order) at ``pos..pos+len`` of
    the statement list at ``path`` in process ``pi``."""
    pi: int
    path: Tuple[object, ...]
    pos: int
    ops: List[P.Assign]
    succ: Optional[T.Term] = None   # what reads the region's end (a condition)
    loop: bool = False              # the region is a whole loop body
    edges: List[Edge] = dc.field(default_factory=list)
    # filled by build: (i, j) op j (or END) reads op i's write; and per
    # chain i..j (j may be END) its arrival, whatever the budget
    uses: List[Tuple[int, object]] = dc.field(default_factory=list)
    delays: List[Tuple[int, object, float, str]] = dc.field(default_factory=list)

    @property
    def nodes(self) -> List[object]:
        return [START] + list(range(len(self.ops))) + [END]


class Infeasible(Exception):
    def __init__(self, cycle: List[Edge]):
        self.cycle = cycle
        super().__init__("no schedule: " + "; ".join(e.why for e in cycle))


def regions(d: P.Design, untimed: bool = False, min_ops: int = 1) -> List[Region]:
    """The scheduling units of ``d``: runs of at least ``min_ops`` assignments
    in untimed code whose every inner point may take an edge
    (``random.edge_points``). *untimed*: treat timed processes as untimed
    (a run() whose cycles the source leaves to the engine)."""
    if untimed:
        d = dc.replace(d, procs=[p if p.comb else dc.replace(p, timed=False) for p in d.procs])
    legal = set(edge_points(d))
    out: List[Region] = []

    def walk(pi: int, stmts: List[P.Stmt], path, loop: bool) -> None:
        # a call, timed code and a kept loop are placed as units (edge_points)
        i = 0
        while i < len(stmts):
            if isinstance(stmts[i], P.Assign):
                j = i
                while j < len(stmts) and isinstance(stmts[j], P.Assign):
                    j += 1
                inner = all((pi, path, k) in legal for k in range(i + 1, j))
                if j - i >= min_ops and inner:
                    nxt = stmts[j] if j < len(stmts) else None
                    succ = nxt.cond if isinstance(nxt, (P.Await, P.If)) else None
                    out.append(Region(pi, path, i, list(stmts[i:j]), succ,
                                      loop and i == 0 and j == len(stmts)))
                i = j
                continue
            s = stmts[i]
            fixed = (isinstance(s, P.Region) and (s.timed or s.site is not None or s.call)) \
                or (isinstance(s, P.Loop) and s.trip is not None)
            for key, ss in ([] if fixed else _children(s)):
                walk(pi, ss, path + (i, key), isinstance(stmts[i], P.Loop))
            i += 1

    for pi, proc in enumerate(d.procs):
        if not (proc.comb or proc.timed):
            walk(pi, proc.body, (), False)
    return out


def kept_loops(d: P.Design) -> List[Tuple[int, Tuple[object, ...], P.Loop]]:
    """(process, path, loop) of every outermost kept loop of untimed code
    (timed processes included: a run() whose cycles are the engine's)."""
    out: List[Tuple[int, Tuple[object, ...], P.Loop]] = []

    def walk(pi: int, stmts: List[P.Stmt], path) -> None:
        for i, s in enumerate(stmts):
            if isinstance(s, P.Loop) and s.trip is not None:
                out.append((pi, path + (i,), s))
                continue
            for key, ss in _children(s):
                walk(pi, ss, path + (i, key))

    for pi, proc in enumerate(d.procs):
        if not proc.comb:
            walk(pi, proc.body, ())
    return out


@dc.dataclass
class Unroll:
    """:func:`pick_unroll`'s choice: ``k`` and the loop that replaces the
    kept one in ``design``; per ``k`` tried, the least budget at which its
    body fits one cycle (``inf``: never)."""
    k: int
    fits: bool
    design: P.Design
    loop: P.Loop
    region: Optional[Region]
    tried: Dict[int, float] = dc.field(default_factory=dict)


def pick_unroll(d: P.Design, pi: int, loop: P.Loop, model: DelayModel, budget: float,
                ks: Tuple[int, ...] = (1, 2, 4, 8), latency: int = 0,
                ii: Optional[int] = None) -> Unroll:
    """The largest ``k`` in *ks* dividing ``loop.trip`` whose ``k``-copy body
    fits one cycle at *budget* (module docstring); ``k = 1`` with ``fits``
    false if none does. A body that is not straight-line assignments (a
    dynamic guard, an if) is not a region: it never fits. *latency*, *ii*:
    the body may take ``latency + 1`` cycles, a new pass starting every
    ``ii`` (``build``'s backedges; a pipelined loop, C1)."""
    from ..unroll import unroll_by
    best: Optional[Unroll] = None
    tried: Dict[int, float] = {}
    for k in sorted(k for k in ks if loop.trip % k == 0):
        made: Dict[int, P.Loop] = {}
        dk = unroll_by(d, k, lambda l: l is loop, made) if k > 1 else d
        lk = made.get(id(loop), loop)
        r = None
        if lk.body and all(isinstance(s, P.Assign) for s in lk.body):
            r = Region(pi, (), 0, list(lk.body), lk.pre if lk.pre is not None else lk.post,
                       loop=True)
            build(dk, r, model, budget, ii=ii)
        try:
            tried[k] = min_budget(r, latency) if r is not None else float("inf")
        except Infeasible:
            tried[k] = float("inf")
        end = asap_end(r) if r is not None else None
        fits = end is not None and end <= latency
        if best is None or fits:
            best = Unroll(k, fits, dk, lk, r)
    best.tried = tried
    return best


def asap_end(r: Region) -> Optional[int]:
    """``end`` of the earliest schedule of ``r`` (built), None if infeasible."""
    try:
        return asap(r)[END]
    except Infeasible:
        return None


def _reads(t: Optional[T.Term]) -> Set[str]:
    return {x.name for x in T.leaves(t)} if t is not None else set()


def build(d: P.Design, r: Region, model: DelayModel, budget: float,
          ii: Optional[int] = None, latency: Optional[int] = None,
          an: Optional[_Arrival] = None, load_mux: float = 0.0) -> Region:
    """Fill ``r.edges`` (module docstring). *budget*: the period less the
    model's wire, setup and margin, in the model's units. *load_mux*: added
    to each chain that ends at a register (its load select, which the
    lowering puts after the last op of a cycle)."""
    wires = _wires(d)
    if an is None:
        an = _Arrival(model, {v.name for v in d.vars if v.name not in wires}, wires,
                      model.clk_to_q)
    kinds = {v.name: v.kind for v in d.vars}
    seen = _seen(d)
    ops = r.ops
    n = len(ops)
    E: List[Edge] = []
    reads = [_reads(a.value) for a in ops]
    # per op, per var it reads: the op whose write it sees in the region
    src: List[Dict[str, int]] = []
    last: Dict[str, int] = {}         # var -> last blocking writer
    last_nb: Dict[str, int] = {}      # var -> last nonblocking writer
    readers: Dict[str, List[int]] = {}
    uses: List[Tuple[int, object]] = []
    for j, a in enumerate(ops):
        src.append({v: last[v] for v in reads[j] if v in last})
        uses += [(k, j) for k in set(src[j].values())]
        for v in reads[j]:
            if v in last:
                E.append(Edge(j, last[v], 0, f"{_n(a)} reads {v} from {_n(ops[last[v]])}"))
            if v in last_nb:
                E.append(Edge(last_nb[v], j, 0, f"{_n(a)} reads {v} before "
                              f"{_n(ops[last_nb[v]])} lands"))
            readers.setdefault(v, []).append(j)
        w = a.var.name
        for k in (last.get(w), last_nb.get(w)):
            if k is not None:
                E.append(Edge(j, k, 0, f"{_n(a)} writes {w} after {_n(ops[k])}"))
        for k in readers.get(w, []):
            if k != j:
                E.append(Edge(j, k, 0, f"{_n(ops[k])} reads {w} before {_n(a)} writes it"))
        (last_nb if a.nb else last)[w] = j
        if a.nb:
            last.pop(w, None)
        else:
            last_nb.pop(w, None)
        io = [v for v in reads[j] if kinds.get(v) == "in"] + \
             ([w] if kinds.get(w) == "out" else [])
        if io:
            E.append(Edge(START, j, 0, f"{_n(a)} uses port {io[0]}: first cycle"))
        if w in seen:
            # seen every cycle: its writes keep program order with every op
            E += [Edge(j, k, 0, f"{_n(ops[k])} before {_n(a)} (seen outside)") for k in range(j)]
            E += [Edge(k, j, 0, f"{_n(ops[k])} after {_n(a)} (seen outside)")
                  for k in range(j + 1, n)]
    uses += [(k, END) for k in {last[v] for v in _reads(r.succ) if v in last}]
    for j in range(n):
        E.append(Edge(j, START, 0, f"{_n(ops[j])} after the start"))
        E.append(Edge(END, j, 0, f"{_n(ops[j])} before the end"))
    # downstream sets (op -> ops reading it, transitively; itself included)
    down: List[Set[int]] = [{i} for i in range(n)]
    for j in range(n):
        for k in src[j].values():
            for i in range(n):
                if k in down[i]:
                    down[i].add(j)
    delays: List[Tuple[int, object, float, str]] = []
    for i in range(n):
        env: Dict[T.Term, T.Term] = {}   # var -> its value chained from i
        for j in range(i, n + 1):
            if j < n:
                val, sees = ops[j].value, src[j]
            else:
                val, sees = r.succ, {v: last[v] for v in _reads(r.succ) if v in last}
                if val is None or not any(k in down[i] for k in sees.values()):
                    continue
            if j < n and j not in down[i]:
                continue
            m = {T.var(v, ops[k].var.w): env[v] for v, k in sees.items()
                 if k in down[i] and v in env}
            t = T.substitute(val, m, {}) if m else val
            a = an.of(t)
            if j < n:
                env[ops[j].var.name] = t
                if ops[j].var.name not in wires:
                    a += load_mux
                delays.append((i, j, a, f"{_n(ops[i])}..{_n(ops[j])}"))
            else:
                delays.append((i, END, a, f"condition from {_n(ops[i])} on"))
    if ii is not None and r.loop:
        first_w: Dict[str, int] = {}
        for j, a in enumerate(ops):
            first_w.setdefault(a.var.name, j)
        for j in range(n):
            for v in reads[j]:
                if v in last and first_w[v] >= j:
                    E.append(Edge(j, last[v], ii - 1,
                                  f"{_n(ops[last[v]])} feeds {_n(ops[j])} next iteration (ii {ii})"))
    if latency is not None:
        E.append(Edge(START, END, latency, f"latency {latency}"))
    r.uses, r.delays = uses, delays
    r.edges = E + _over(delays, budget)
    return r


def _over(delays, budget: float) -> List[Edge]:
    return [Edge(j, i, -1, f"{why}: {a:g} over {budget:g}", True)
            for i, j, a, why in delays if v_over(a, budget)]


def rebudget(r: Region, budget: float) -> Region:
    """``r`` (built) with its delay constraints for another *budget*; the
    arrivals are not recomputed."""
    base = [e for e in r.edges if not e.delay]
    return dc.replace(r, edges=base + _over(r.delays, budget))


def min_budget(r: Region, latency: int) -> float:
    """The least budget at which ``r`` (built) fits in *latency* cycles
    (``end <= latency``): one of its chains' arrivals, found by bisection over
    them (fewer delay constraints as the budget grows). Raises
    :class:`Infeasible` if no budget does (a port or a dependence pins it)."""
    cands = sorted({a for _, _, a, _ in r.delays if a != float("-inf")})
    lat = Edge(START, END, latency, f"latency {latency}")

    def ok(b: float) -> bool:
        rr = rebudget(r, b)
        rr.edges.append(lat)
        try:
            feasible(rr)
            return True
        except Infeasible:
            return False

    if not cands:
        cands = [0.0]
    if not ok(cands[-1]):
        rr = rebudget(r, cands[-1])
        rr.edges.append(lat)
        feasible(rr)                      # raises with the cycle
    lo, hi = 0, len(cands) - 1            # ok(cands[hi])
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(cands[mid]):
            hi = mid
        else:
            lo = mid + 1
    return cands[hi]


def lifetimes(r: Region, s: Dict[object, int]) -> int:
    """Register bits of schedule ``s``: per op, its width times the cycles
    from its write to its last read in the region (``end`` for a condition)."""
    last: Dict[int, int] = {}
    for i, j in r.uses:
        last[i] = max(last.get(i, s[i]), s[j])
    return sum(r.ops[i].var.w * (t - s[i]) for i, t in last.items())


def min_regs(r: Region, latency: Optional[int] = None) -> Dict[object, int]:
    """A schedule of ``r`` (built) with the fewest register bits
    (:func:`lifetimes`) among those with at most *latency* cycles (default:
    the fewest, :func:`asap`).

    The LP: minimise ``sum w_i (m_i - s_i)`` with ``m_i >= s_j`` for each
    reader ``j`` of op ``i`` and the difference constraints. Its dual is a
    min-cost flow (``networkx.network_simplex``): a constraint
    ``s_v - s_u <= c`` is an uncapacitated arc ``u -> v`` of cost ``c``, and a
    node's objective coefficient its net outflow. The schedule is the
    shortest-path potentials of the optimal flow's residual graph (which are
    tight on every arc with flow); integral as the constraints are."""
    import networkx as nx
    if latency is None:
        latency = asap(r)[END]
    E = list(r.edges) + [Edge(START, END, latency, f"latency {latency}")]
    coef: Dict[object, int] = {x: 0 for x in r.nodes}
    for i, j in r.uses:
        m = ("m", i)
        if m not in coef:
            w = r.ops[i].var.w
            coef[m] = w
            coef[i] -= w
            E.append(Edge(m, i, 0, f"{_n(r.ops[i])} lives from its write"))
        E.append(Edge(m, j, 0, f"{_n(r.ops[i])} lives to its read"))
    nodes = list(coef)
    _bf(nodes, [(e.u, e.v, e.c, e) for e in E])     # raises if infeasible
    G = nx.MultiDiGraph()
    for x, a in coef.items():
        G.add_node(x, demand=-a)
    for k, e in enumerate(E):
        G.add_edge(e.u, e.v, key=k, weight=e.c)
    _, flow = nx.network_simplex(G)
    res = [(e.u, e.v, e.c, e) for e in E]
    res += [(e.v, e.u, -e.c, e) for k, e in enumerate(E) if flow[e.u][e.v][k] > 0]
    dist = _bf(nodes, res)
    return {x: dist[x] - dist[START] for x in r.nodes}


def _seen(d: P.Design) -> Set[str]:
    """Vars the outside sees in every cycle: on a port or an instance pin, or
    read by a continuous assignment to a net that is not
    ``fw_observed_at_awaits`` (a handshake flag, not a put's data). Reads by
    another process are not counted (guess: none in the designs scheduled so far)."""
    out = {p.var.name for p in d.ports}
    for a in d.assigns:
        if not a.var.attrs.get("fw_observed_at_awaits"):
            out |= {x.name for x in T.leaves(a.value)}
    for inst in d.instances:
        for c in inst.conns:
            if c.var is not None:
                out.add(c.var.name)
            if c.term is not None:
                out |= {x.name for x in T.leaves(c.term)}
    return out


def v_over(a: float, budget: float) -> bool:
    return a != float("-inf") and a > budget + 1e-9


def _n(a: P.Assign) -> str:
    return f"{a.var.name} :=" + (f" ({a.loc})" if a.loc else "")


def _bf(nodes: List[object], edges: List[Tuple[object, object, int, Edge]]
        ) -> Dict[object, int]:
    """Shortest paths from a virtual source (0 to every node); raises
    :class:`Infeasible` with a negative cycle."""
    dist = {x: 0 for x in nodes}
    pred: Dict[object, Tuple[object, Edge]] = {}
    changed = None
    for _ in range(len(nodes) + 1):
        changed = None
        for u, v, c, e in edges:
            if dist[u] + c < dist[v]:
                dist[v] = dist[u] + c
                pred[v] = (u, e)
                changed = v
        if changed is None:
            return dist
    # walk back n steps to land on the cycle, then collect it
    x = changed
    for _ in range(len(nodes)):
        x = pred[x][0]
    cyc, y = [], x
    while True:
        u, e = pred[y]
        cyc.append(e)
        y = u
        if y == x:
            break
    raise Infeasible(list(reversed(cyc)))


def feasible(r: Region) -> Dict[object, int]:
    """A solution (each node's cycle, ``start`` at 0), or :class:`Infeasible`."""
    dist = _bf(r.nodes, [(e.u, e.v, e.c, e) for e in r.edges])
    return {x: dist[x] - dist[START] for x in r.nodes}


def asap(r: Region) -> Dict[object, int]:
    """The earliest solution: each op as early as the constraints allow,
    ``start`` at 0, ``end`` the fewest cycles (edges the region needs)."""
    dist = _bf(r.nodes, [(e.v, e.u, e.c, e) for e in r.edges])
    s = {x: -dist[x] for x in r.nodes}
    return {x: s[x] - s[START] for x in r.nodes}


def check(r: Region, s: Dict[object, int]) -> List[Edge]:
    """The constraints ``s`` breaks."""
    return [e for e in r.edges if s[e.v] - s[e.u] > e.c]


# ---------------------------------------------------------------- the engine
@dc.dataclass
class SdcReport:
    """What :class:`SdcEngine` did last: per region (``pi``, ``path``,
    ``pos``) its cycles, or why it stayed as written."""
    period: float
    budget: float
    placed: List[Tuple[int, Tuple[object, ...], int, int]] = dc.field(default_factory=list)
    kept: List[Tuple[int, Tuple[object, ...], int, str]] = dc.field(default_factory=list)
    # keep=1: per kept loop rolled (pi, path, k, cycles per pass)
    rolled: List[Tuple[int, Tuple[object, ...], int, int]] = dc.field(default_factory=list)
    prep: Optional[object] = None    # prep=1: the prep.PrepReport
    csa: Optional[object] = None     # csa=1: the csa.CsaReport
    csel: Optional[object] = None    # csel=W: the csel.CselReport
    ovl: Optional[object] = None     # ovl=1: the ovl.OvlReport
    cut: Optional[List[str]] = None  # cut=...: where the user's edges went


class SdcEngine(Scheduler):
    """``sdc:period=<p>[,model=<m>,wire=..,margin=..,keep=0|1,untimed=0|1]``: kept loops
    unrolled (as the delay engine), then each region scheduled by
    :func:`min_regs` at its fewest cycles; its ops reordered by (cycle,
    program order) and a clock edge put between cycles (B3.4). A region with
    no schedule (an op alone over the budget) stays as written
    (``last.kept``). ``keep=1``: a kept loop in untimed code stays rolled
    (:func:`_roll`): unrolled by :func:`pick_unroll`'s ``k``, its body
    scheduled the same way and ended by an edge, one pass per ``end + 1``
    cycles (B3.4b); one that can't be stays as above, reported in ``kept``.
    ``untimed=1``: timed processes' own code placed as untimed (B3.5: a DES
    run() with no hand ticks); their ``timed`` flag is restored on output.
    ``joins=keep`` (default): a region in the loop body that holds a joined
    get -> put's wait (from_core fix 4g, ``fw_join``) gets no edge, since one
    would cost that loop a cycle a pass; it stays as written, reported in
    ``kept``. ``joins=split`` places it as any other region. ``prep=1``:
    first :func:`.prep.prep_ahead` (long logic over registers that hold for
    two edges computed ahead, in registers loaded every edge); in
    ``last.prep``. ``regmux=1``: each chain that ends at a register also
    pays a 2-input load select (the lowering's next-state mux), so the
    schedule meets the period by the model's own report (T1b). ``csa=1``: each
    loop accumulator ``s = s + ...`` kept in carry-save form, resolved after
    the loop (:func:`.csa.csa_accumulators`; T2); ``csa=N``: that add in N
    parts over N cycles; in ``last.csa``."""
    name = "sdc"
    last: Optional[SdcReport] = None

    def schedule(self, d: P.Design, opts: Optional[Dict[str, object]] = None) -> P.Design:
        from ..lockcheck import check_locks, erase_locks
        from ..unroll import unroll_loops
        from .aswritten import drop_regions
        from .random import insert_edges
        o = dict(opts or {})
        if "period" not in o and "seed" in o:        # sdc:<period>
            o["period"] = o.pop("seed")
        if "period" not in o:
            raise ValueError("sdc: needs a period (sdc:period=<ns>)")
        model = DelayModel.load(str(o.pop("model", "") or "unit"))
        kw = {k: float(o.pop(k)) for k in ("wire", "margin") if o.get(k) not in (None, "", 0)}
        o.pop("wire", None), o.pop("margin", None)
        if kw:
            model = model.with_(**kw)
        scale = 1000.0 if model.units == "ps" else 1.0
        period = float(o.pop("period")) * scale
        keep = bool(int(o.pop("keep", 0) or 0))
        untimed = bool(int(o.pop("untimed", 0) or 0))
        joins = str(o.pop("joins", "keep") or "keep")
        prep = bool(int(o.pop("prep", 0) or 0))
        regmux = bool(int(o.pop("regmux", 0) or 0))
        csa = int(o.pop("csa", 0) or 0)
        csel = int(o.pop("csel", 0) or 0)
        ovl = bool(int(o.pop("ovl", 0) or 0))
        cut = [c for c in str(o.pop("cut", "") or "").split("+") if c]
        if joins not in ("keep", "split"):
            raise ValueError(f"sdc: joins={joins!r}: have keep, split")
        if o:
            raise ValueError(f"sdc: unknown options ({', '.join(sorted(o))}); "
                             "have period, model, wire, margin, keep, untimed, joins, prep, regmux, csa, csel, ovl, cut")
        budget = period - (model.wire + model.setup + model.margin)
        # regmux=1: a register's load select (2 inputs, the least) after each chain
        lm = (model.wire + model.op("ite", 2.0)[0]) if regmux else 0.0
        check_locks(d)
        rep = SdcReport(period / scale, budget / scale)
        base = erase_locks(d)
        timed = [p.timed for p in base.procs]
        if untimed:
            # the opt-in for a timed process (DES run()) whose cycles are the
            # engine's: its own code placed as untimed code; flags restored
            base = dc.replace(base, procs=[p if p.comb else dc.replace(p, timed=False)
                                           for p in base.procs])
        if csa:
            from .csa import CsaReport, csa_accumulators
            rep.csa = CsaReport()
            base = csa_accumulators(base, rep.csa, chunks=csa)
        if csel:
            # carry-select adds of width >= csel (T2 part 2; .csel)
            from .csel import CselReport, carry_select
            rep.csel = CselReport()
            base = carry_select(base, csel, rep.csel)
        if ovl:
            # the next get's request raised during a loop's last put (T4; .ovl)
            from .ovl import OvlReport, overlap_gets
            rep.ovl = OvlReport()
            base = overlap_gets(base, rep.ovl)
        if keep:
            base = _roll(base, model, budget, rep)
        base = unroll_loops(base, lambda l: ROLLED not in l.attrs)
        legal = set(edge_points(base))
        if prep:
            from .prep import PrepReport, prep_ahead
            rep.prep = PrepReport()
            def cost(r) -> int:
                # the edges this engine would put in the region as it is; one
                # it can't schedule (an op alone over the budget) gains most
                try:
                    build(base, r, model, budget, load_mux=lm)
                    s = min_regs(r)
                except Infeasible:
                    return NEED_PREP + 1
                return s[END] - min(s[i] for i in range(len(r.ops)))
            from .prep import NEED as NEED_PREP
            wires0 = _wires(base)
            an0 = _Arrival(model, {v.name for v in base.vars if v.name not in wires0}, wires0,
                           model.clk_to_q)
            base = prep_ahead(base, regions(base), legal, rep.prep, insert_edges,
                              no_edge=lambda r: _join_loop(base, r.pi, r.path) is not None,
                              cost=cost, fits=lambda t: an0.of(t) <= budget)
            legal = set(edge_points(base))
        if cut:
            # cut=<dst>[/<src>][+...]: an edge before each assignment it names
            # (a register slice the user places; T1 recipe 1.2)
            # (no match is not an error: one directive serves every top emitted)
            pts = _cut_points(base, cut, legal)
            rep.cut = sorted(_where(base, p) for p in pts)
            base = insert_edges(base, {p: 1 for p in pts}, tag="cut")
            legal = set(edge_points(base))
        lists: Dict[Tuple[int, Tuple[object, ...]], Dict[int, List[P.Assign]]] = {}
        edges: Dict[Tuple[int, Tuple[object, ...], int], int] = {}
        for r in regions(base):
            j = _join_loop(base, r.pi, r.path) if joins == "keep" else None
            if j is not None:
                rep.kept.append((r.pi, r.path, r.pos,
                                 f"in the loop of join {j}: an edge would cost a cycle a pass "
                                 "(joins=split places it)"))
                continue
            try:
                build(base, r, model, budget, load_mux=lm)
                s = min_regs(r)
            except Infeasible as e:
                rep.kept.append((r.pi, r.path, r.pos, str(e)))
                continue
            order = sorted(range(len(r.ops)), key=lambda i: (s[i], i))
            # no edge before the region's first op: shift it to cycle 0 (ops
            # pinned to the start, I/O, are at 0 already)
            c0 = s[order[0]]
            cyc = [s[i] - c0 for i in order]
            end = s[END] - c0
            if any(c > 0 for c in cyc):
                lists.setdefault((r.pi, r.path), {})[r.pos] = [r.ops[i] for i in order]
            prev = 0
            for k, c in enumerate(cyc):
                if c > prev:
                    edges[(r.pi, r.path, r.pos + k)] = c - prev
                prev = c
            if end > prev:
                pt = (r.pi, r.path, r.pos + len(r.ops))
                if pt in legal:
                    edges[pt] = end - prev
                else:
                    rep.kept.append((r.pi, r.path, r.pos,
                                     f"{end - prev} edge(s) after the region: not a legal point"))
            rep.placed.append((r.pi, r.path, r.pos, end + 1))
        out = _reorder(base, lists)
        out = insert_edges(out, edges, tag="sdc")
        out = drop_regions(out, keep_calls=True)
        if keep:
            out = _unkeep(out)
        if untimed and len(out.procs) == len(timed):
            out = dc.replace(out, procs=[dc.replace(p, timed=t) for p, t in zip(out.procs, timed)])
        SdcEngine.last = rep
        return dc.replace(out, scheduled=f"{self.name}:{period / scale:g}")


def _reorder(d: P.Design, lists) -> P.Design:
    """``d`` with, per (process, list path), the runs at each position
    replaced by the given ops (same length)."""
    if not lists:
        return d
    from .random import _map_children

    def rebuild(pi, stmts, path):
        at = lists.get((pi, path), {})
        out = []
        i = 0
        while i < len(stmts):
            if i in at:
                out += at[i]
                i += len(at[i])
                continue
            s = stmts[i]
            out.append(_map_children(s, lambda key, ss, i=i: rebuild(pi, ss, path + (i, key))))
            i += 1
        return out

    procs = [dc.replace(p, body=rebuild(pi, p.body, ())) if any(k[0] == pi for k in lists) else p
             for pi, p in enumerate(d.procs)]
    return dc.replace(d, procs=procs)


ROLLED = "sdc_rolled"      # Loop.attrs: k, on a loop _roll keeps rolled


def _join_loop(d: P.Design, pi: int, path: Tuple[object, ...]) -> Optional[str]:
    """The join (``fw_join`` on its wait) whose wait is a statement of the
    innermost loop body around the list at ``path`` (the process body when
    no loop is), or None."""
    stmts = body = d.procs[pi].body
    for i in range(0, len(path), 2):
        s = stmts[path[i]]
        stmts = dict(_children(s))[path[i + 1]]
        if isinstance(s, P.Loop):
            body = stmts
    for s in body:
        for w in (s.body if isinstance(s, P.Region) else [s]):   # a join is a call region
            if isinstance(w, P.Loop) and "fw_join" in w.attrs:
                return str(w.attrs["fw_join"])
    return None


def _at(d: P.Design, pi: int, path: Tuple[object, ...]) -> P.Stmt:
    stmts, s = d.procs[pi].body, None
    for i in range(0, len(path), 2):
        s = stmts[path[i]]
        if i + 1 < len(path):
            stmts = dict(_children(s))[path[i + 1]]
    return s


def _cut_points(d: P.Design, cut: List[str], legal) -> List[Tuple[int, Tuple[object, ...], int]]:
    """The legal edge points just before an assignment that ``cut`` names:
    ``dst`` (an assignment to var ``dst``) or ``dst/src`` (one to ``dst`` that
    reads ``src``); a run() var may be named without its ``run_`` prefix. In a
    run of consecutive matches only the first is cut."""
    def name(v: str, n: str) -> bool:
        return v == n or v == "run_" + n

    def hit(s) -> bool:
        if not isinstance(s, P.Assign):
            return False
        for c in cut:
            dst, _, src = c.partition("/")
            if name(s.var.name, dst) and (not src or any(name(r, src) for r in _reads(s.value))):
                return True
        return False

    out = []
    for pi, path, pos in legal:
        stmts = d.procs[pi].body
        for i in range(0, len(path), 2):
            stmts = dict(_children(stmts[path[i]]))[path[i + 1]]
        if pos < len(stmts) and hit(stmts[pos]) and not (pos > 0 and hit(stmts[pos - 1])):
            out.append((pi, path, pos))
    return out


def _put(d: P.Design, pi: int, path: Tuple[object, ...], new: P.Stmt) -> P.Design:
    from .random import _map_children

    def rebuild(stmts, p):
        out = list(stmts)
        if len(p) == 1:
            out[p[0]] = new
        else:
            out[p[0]] = _map_children(stmts[p[0]], lambda key, ss: rebuild(ss, p[2:])
                                      if key == p[1] else ss)
        return out
    procs = list(d.procs)
    procs[pi] = dc.replace(procs[pi], body=rebuild(procs[pi].body, path))
    return dc.replace(d, procs=procs)


def _untimed_kept(d: P.Design) -> List[Tuple[int, Tuple[object, ...]]]:
    """(process, path) of each outermost kept loop in untimed code (as
    :func:`regions` walks: not in timed or call regions)."""
    out: List[Tuple[int, Tuple[object, ...]]] = []

    def walk(pi, stmts, path):
        for i, s in enumerate(stmts):
            if isinstance(s, P.Loop) and s.trip is not None:
                out.append((pi, path + (i,)))
                continue
            if isinstance(s, P.Region) and (s.timed or s.site is not None or s.call):
                continue
            for key, ss in _children(s):
                walk(pi, ss, path + (i, key))

    for pi, proc in enumerate(d.procs):
        if not (proc.comb or proc.timed):
            walk(pi, proc.body, ())
    return out


def _roll(d: P.Design, model: DelayModel, budget: float, rep: SdcReport) -> P.Design:
    """``d`` with each kept loop of untimed code that can be (below) unrolled
    by :func:`pick_unroll`'s ``k`` and its body, ops reordered by its
    :func:`min_regs` schedule, given an edge between cycles and one at its
    end: one pass per cycle its ops span (the loop's condition, next pass,
    reads registers, so ``end`` past the last op adds none). The loop keeps its trip count
    (marked :data:`ROLLED`) so later steps place it whole; :func:`_unkeep`
    drops it. Refused (fully unrolled by the caller): a body that is not a
    region (an if, a guarded copy), with a nonblocking write, or I/O (each
    pass would be seen outside, or see the last's write); a loop where an
    edge before or after it is not legal (a pending nonblocking write read
    later, or before the process's start)."""
    kinds = {v.name: v.kind for v in d.vars}
    ported = {p.var.name for p in d.ports}
    n = 0
    for pi, path in _untimed_kept(d):
        loop = _at(d, pi, path)
        legal = set(edge_points(d))
        if not all((pi, path[:-1], path[-1] + j) in legal for j in (0, 1)):
            rep.kept.append((pi, path, 0, "rolled loop: no legal edge before or after it"))
            continue
        u = pick_unroll(d, pi, loop, model, budget)
        why = None
        if u.region is None:
            why = "rolled loop: body is not straight-line"
        elif any(a.nb or a.var.name in ported or kinds.get(a.var.name) == "out"
                 or any(kinds.get(v) == "in" for v in _reads(a.value)) for a in u.region.ops):
            why = "rolled loop: body has a nonblocking write or I/O"
        if why is None:
            try:
                s = min_regs(u.region)
            except Infeasible as e:
                why = f"rolled loop: {e}"
        if why is not None:
            rep.kept.append((pi, path, 0, why))
            continue
        r = u.region
        body: List[P.Stmt] = []
        prev = None
        for i in sorted(range(len(r.ops)), key=lambda i: (s[i], i)):
            if prev is not None and s[i] > prev:
                for _ in range(s[i] - prev):
                    body.append(P.Await(None, label=f"sdc_r{n}"))
                    n += 1
            prev = s[i]
            body.append(r.ops[i])
        body.append(P.Await(None, label=f"sdc_r{n}"))
        n += 1
        new = dc.replace(u.loop, body=body, attrs={**u.loop.attrs, ROLLED: u.k})
        # u.design folds constant ifs elsewhere (unroll_by propagates
        # constants), which would move the other loops' paths: put only the loop
        d = _put(d, pi, path, new)
        rep.rolled.append((pi, path, u.k, sum(isinstance(b, P.Await) for b in body)))
    return d


def _unkeep(d: P.Design) -> P.Design:
    """``d`` with each :data:`ROLLED` loop's trip count dropped: a loop
    over cycles."""
    from .random import _map_children

    def rebuild(stmts):
        out = []
        for s in stmts:
            if isinstance(s, P.Loop) and ROLLED in s.attrs:
                s = dc.replace(s, trip=None, body=rebuild(s.body))
            else:
                s = _map_children(s, lambda key, ss: rebuild(ss))
            out.append(s)
        return out
    return dc.replace(d, procs=[dc.replace(p, body=rebuild(p.body)) for p in d.procs])
