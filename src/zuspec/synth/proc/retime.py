"""Minimum-period retiming of pipelined netlists (Leiserson-Saxe).

Only *free* registers move: the stage data registers the pipeliner made
(``free``: register name -> pipeline depth). Everything else -- inputs,
architectural registers, valid bits, buffers, wires (ports) and outputs -- is
pinned: it is the host of the retiming graph and keeps its place (r = 0).

The graph is the word-level term DAG of a :class:`~.lower.Netlist`: a node
is a unique term; reading a free register is an edge of weight 1 from the
register's data input (its next value with the hold enable taken out, see
:func:`split_enable`) to the reader. Slices, concats, nots and constants
cost nothing (``delay.FREE_OPS``).

A retiming ``r`` moves ``r(v)`` registers from the outputs of node ``v``
to its inputs: edge ``u -> v`` of weight ``w`` then carries
``w + r(v) - r(u)`` registers, which must not be negative; pinned nodes
keep ``r = 0`` (so a node read by a pinned sink through ``w`` free
registers has ``r <= w``). Free registers must not feed themselves (the
graph must be a DAG once the host is cut); paths through pinned registers
may loop.

For a period ``c``, :func:`feasible` gives each node, in topological order,
the least ``r`` that is legal (``max r(u) - w`` over its inputs), plus one
if the logic since the last register would exceed ``c``. This is
Leiserson-Saxe's FEAS on a DAG with a host (one pass instead of ``|V|``
relaxation rounds; no W/D matrices, which DES's 10k nodes make 10^8
entries); every node gets its least ``r``, so ``c`` is feasible iff every
sink's bound holds. :func:`min_period` binary-searches ``c``.
:func:`min_area` then picks, at that period, the labeling with the fewest
register bits (an LP between the least and greatest labelings,
:func:`feasible` and :func:`latest`, solved as a min-cost flow).
:func:`apply` moves the registers: shared chains on each node's output,
each register holding on the enable of its pipeline depth.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Callable, Dict, List, Optional, Tuple, Union

from . import term as T
from .delay import FREE_OPS, DelayModel


class RetimeError(Exception):
    pass


def split_enable(nxt: T.Term, name: str) -> Tuple[Optional[T.Term], T.Term]:
    """``nxt`` (register *name*'s next value) as ``ite(en, data, name)``:
    returns ``(en, data)``; ``(None, nxt)`` when it isn't a hold. A concat
    of holds under the same enable (a register the optimizer split per
    field) is one hold of the concat of the data parts."""
    def hold(t: T.Term, lo: int) -> bool:
        if t.op == "var" and t.name == name and lo == 0:
            return True
        return (t.op == "slice" and t.val == lo and t.args[0].op == "var"
                and t.args[0].name == name)

    def one(t: T.Term, lo: int):
        if t.op != "ite":
            return None
        c, a, b = t.args
        if hold(b, lo):
            return c, a
        if hold(a, lo):
            return T.not_(c), b
        return None

    got = one(nxt, 0)
    if got is not None:
        return got
    if nxt.op == "concat":
        en, parts, lo = None, [], nxt.w
        for p in nxt.args:              # MSB first
            lo -= p.w
            g = one(p, lo)
            if g is None or (en is not None and g[0] is not en):
                return None, nxt
            en = g[0]
            parts.append(g[1])
        return en, T.concat(*parts)
    return None, nxt


def node_delay(t: T.Term, m: DelayModel) -> float:
    """Delay of one operator under *m* (wire + op), 0 for free ops. Unlike
    timing.analyze, no ite-tree or LUT-cone packing: each node alone."""
    if t.op in FREE_OPS:
        return 0.0
    if t.op == "mul":
        c = next((a for a in t.args if a.op == "const"), None)
        if c is not None and c.val & (c.val - 1) == 0:
            return 0.0
    by = m.by(t.op)
    if t.op == "ite":
        x = 2.0
    elif by == "fanin":
        x = float(t.args[0].w if t.op.startswith("red") else len(t.args))
    elif t.op in ("eq", "ult", "slt"):
        x = float(max(a.w for a in t.args))
    else:
        x = float(t.w)
    return m.wire + m.op(t.op, x, float(t.w))[0]


@dc.dataclass
class Graph:
    """The retiming graph of a netlist (see the module doc)."""
    order: List[T.Term]                              # topological, sources first
    preds: Dict[T.Term, List[Tuple[T.Term, int]]]    # node -> (pred, weight)
    delay: Dict[T.Term, float]
    sources: set                                     # pinned: inputs, pinned regs
    sinks: List[Tuple[str, T.Term, int]]             # (what, node, free regs before it)
    free: Dict[str, int]
    enables: Dict[str, Optional[T.Term]]             # free reg -> its hold enable
    data: Dict[str, T.Term]                          # free reg -> its data input
    overhead: float                                  # clk-to-q + wire + setup + margin


def build(nl, free: Dict[str, int],
          delay: Union[DelayModel, Callable[[T.Term], float]]) -> Graph:
    """The retiming graph of *nl* with the registers in *free* movable."""
    regs = {r.name: r for r in nl.regs}
    for n in free:
        if n not in regs:
            raise RetimeError(f"free register {n} is not in {nl.name}")
    wires = dict(nl.wires)
    if isinstance(delay, DelayModel):
        m = delay
        dfn = lambda t: node_delay(t, m)
        overhead = m.clk_to_q + m.wire + m.setup + m.margin
    else:
        dfn, overhead = delay, 0.0

    enables: Dict[str, Optional[T.Term]] = {}
    data: Dict[str, T.Term] = {}
    for n in free:
        enables[n], data[n] = split_enable(regs[n].next, n)

    # a term as seen by its reader: (node, free registers in between); None
    # for constants (they fit any depth)
    res_memo: Dict[T.Term, Optional[Tuple[T.Term, int]]] = {}

    def resolve(t: T.Term, seen=()) -> Optional[Tuple[T.Term, int]]:
        if t in res_memo:
            return res_memo[t]
        out: Optional[Tuple[T.Term, int]]
        if t.op == "const":
            out = None
        elif t.op == "var" and t.name in free:
            if t.name in seen:
                raise RetimeError(f"free register {t.name} feeds itself")
            got = resolve(data[t.name], seen + (t.name,))
            out = None if got is None else (got[0], got[1] + 1)
        elif t.op == "var" and t.name in wires:
            out = resolve(wires[t.name], seen)
        else:
            out = (t, 0)
        res_memo[t] = out
        return out

    sinks: List[Tuple[str, T.Term, int]] = []
    roots = [(f"reg {r.name}", r.next) for r in nl.regs if r.name not in free]
    roots += [(f"wire {n}", t) for n, t in nl.wires]
    roots += [(f"out {n}", t) for n, t in nl.outputs]
    roots += [(f"free {n}", data[n]) for n in free]
    preds: Dict[T.Term, List[Tuple[T.Term, int]]] = {}
    sources: set = set()
    order: List[T.Term] = []
    state: Dict[T.Term, int] = {}          # 1 on the stack, 2 done

    def visit(root: T.Term) -> None:
        stack = [root]
        while stack:
            t = stack[-1]
            if state.get(t) == 2:
                stack.pop()
                continue
            if t not in preds:
                state[t] = 1
                if t.op == "var":
                    sources.add(t)
                    preds[t] = []
                else:
                    ps = []
                    for a in t.args:
                        g = resolve(a)
                        if g is not None:
                            ps.append(g)
                    preds[t] = ps
                pend = [u for u, _ in preds[t] if state.get(u) != 2]
                for u in pend:
                    if state.get(u) == 1:
                        raise RetimeError("a cycle without a pinned register (a free register feeding itself)")
                stack.extend(pend)
                continue
            pend = [u for u, _ in preds[t] if state.get(u) != 2]
            if pend:
                for u in pend:
                    if state.get(u) == 1:
                        raise RetimeError("a cycle without a pinned register (a free register feeding itself)")
                stack.extend(pend)
                continue
            stack.pop()
            state[t] = 2
            order.append(t)

    for what, root in roots:
        g = resolve(root)
        if g is None:
            continue
        visit(g[0])
        if not what.startswith("free "):
            sinks.append((what, g[0], g[1]))

    delay_of = {t: (0.0 if t in sources else dfn(t)) for t in order}
    return Graph(order, preds, delay_of, sources, sinks, dict(free),
                 enables, data, overhead)


@dc.dataclass
class Labels:
    r: Dict[T.Term, int]
    arrival: Dict[T.Term, float]       # logic delay since the last register
    ok: bool
    why: str = ""

    def period(self, g: Graph) -> float:
        return max(self.arrival.values(), default=0.0) + g.overhead


def feasible(g: Graph, c: float, floor: Optional[Dict[T.Term, int]] = None) -> Labels:
    """The least retiming with every register-to-register path at most *c*
    (the period, in the model's units, overhead included), and r at least
    *floor* where given."""
    cb = c - g.overhead
    R: Dict[T.Term, int] = {}
    A: Dict[T.Term, float] = {}
    for t in g.order:
        if t in g.sources:
            R[t], A[t] = 0, 0.0
            continue
        d = g.delay[t]
        if d > cb:
            return Labels(R, A, False, f"one operator ({t.op}) is longer than the period")
        ps = g.preds[t]
        r = max((R[u] - w for u, w in ps), default=0)
        if floor is not None:
            r = max(r, floor.get(t, 0))
        arr = d + max((A[u] for u, w in ps if w + r - R[u] == 0), default=0.0)
        if arr > cb:
            r, arr = r + 1, d
        R[t], A[t] = r, arr
    for what, t, w in g.sinks:
        if R[t] > w:
            return Labels(R, A, False, f"{what} needs {R[t]} registers before it, has {w}")
    return Labels(R, A, True)


def current(g: Graph) -> Labels:
    """The netlist as it is (r = 0) and its arrivals."""
    A: Dict[T.Term, float] = {}
    for t in g.order:
        if t in g.sources:
            A[t] = 0.0
            continue
        A[t] = g.delay[t] + max((A[u] for u, w in g.preds[t] if w == 0), default=0.0)
    return Labels({t: 0 for t in g.order}, A, True)


def period_of(g: Graph, r: Dict[T.Term, int]) -> float:
    """The period of *g* retimed by *r*, checking that *r* is legal (no edge
    with fewer than 0 registers, pinned nodes unmoved, sink bounds kept)."""
    A: Dict[T.Term, float] = {}
    for t in g.order:
        if t in g.sources:
            if r.get(t, 0):
                raise RetimeError(f"pinned {t!r:.60} moved")
            A[t] = 0.0
            continue
        arr = 0.0
        for u, w in g.preds[t]:
            k = w + r[t] - r[u]
            if k < 0:
                raise RetimeError(f"edge into {t!r:.60} has {k} registers")
            if k == 0:
                arr = max(arr, A[u])
        A[t] = g.delay[t] + arr
    for what, t, w in g.sinks:
        if r[t] > w:
            raise RetimeError(f"{what}: {w - r[t]} registers before it")
    return max(A.values(), default=0.0) + g.overhead


@dc.dataclass
class Result:
    period: float                      # achieved, overhead included
    before: float                      # the netlist's period as it is
    r: Dict[T.Term, int]               # node -> registers moved from its outputs to its inputs
    labels: Labels
    graph: Graph
    tries: int = 0

    def moved(self) -> int:
        return sum(1 for v in self.r.values() if v)


def min_period(nl, free: Dict[str, int],
               delay: Union[DelayModel, Callable[[T.Term], float]],
               tol: Optional[float] = None) -> Result:
    """The minimum-period retiming of *nl* moving only the *free* registers.
    Binary search on the period down to *tol* (default 1/1000 of the
    period as it is)."""
    g = build(nl, free, delay)
    cur = current(g)
    hi = cur.period(g)
    lo = max(g.delay.values(), default=0.0) + g.overhead
    best = feasible(g, hi)
    if not best.ok:
        raise RetimeError(f"the netlist as it is fails its own period: {best.why}")
    tol = tol if tol is not None else max(hi * 1e-3, 1e-9)
    tries = 1
    if feasible(g, lo).ok:
        best, hi = feasible(g, lo), lo
        tries += 1
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lab = feasible(g, mid)
        tries += 1
        if lab.ok:
            best, hi = lab, mid
        else:
            lo = mid
    return Result(best.period(g), cur.period(g), best.r, best, g, tries)


def area(g: Graph, r: Dict[T.Term, int]) -> int:
    """Register bits of *g* retimed by *r*: per node, its width times its
    longest read (``w + r(v) - r(u)``; ``w - r(u)`` for a pinned sink). What
    :func:`apply` makes, except that a pinned source (or logic of sources
    only) read at several depths gets a chain per depth."""
    M: Dict[T.Term, int] = {}
    for v in g.order:
        for u, w in g.preds[v]:
            k = w + r.get(v, 0) - r.get(u, 0)
            if k > M.get(u, 0):
                M[u] = k
    for _, t, w in g.sinks:
        k = w - r.get(t, 0)
        if k > M.get(t, 0):
            M[t] = k
    return sum(u.w * k for u, k in M.items())


def latest(g: Graph, c: float) -> Optional[Dict[T.Term, Optional[int]]]:
    """The greatest retiming with period at most *c* (the mirror of
    :func:`feasible`: registers as early as they may go): an upper bound on
    every legal r of that period. None where a node has no reader (no
    bound); None as a whole if the pass does not close at the sources."""
    cb = c - g.overhead
    readers: Dict[T.Term, List[Tuple[T.Term, int]]] = {t: [] for t in g.order}
    for v in g.order:
        for u, w in g.preds[v]:
            readers[u].append((v, w))
    sink_w: Dict[T.Term, int] = {}
    for _, t, w in g.sinks:
        sink_w[t] = min(sink_w.get(t, w), w)
    R: Dict[T.Term, Optional[int]] = {}
    Dp: Dict[T.Term, float] = {}
    for t in reversed(g.order):
        cand = [R[v] + w for v, w in readers[t] if R[v] is not None]
        if t in sink_w:
            cand.append(sink_w[t])
        if not cand:
            R[t], Dp[t] = None, g.delay[t]
            continue
        x = min(cand)
        dep = g.delay[t] + max((Dp[v] for v, w in readers[t]
                                if R[v] is not None and w + R[v] - x == 0),
                               default=0.0)
        if dep > cb:
            x, dep = x - 1, g.delay[t]
        if t in g.sources and x < 0:
            return None
        R[t], Dp[t] = (0, 0.0) if t in g.sources else (x, dep)
    return R


def _cuts(g: Graph, r: Dict[T.Term, int], cb: float) -> List[Tuple[T.Term, T.Term, int]]:
    """Paths of *g* retimed by *r* longer than *cb* with no register: (start,
    end, registers on it before retiming), one per end where the path first
    goes over."""
    A: Dict[T.Term, float] = {}
    S: Dict[T.Term, Tuple[T.Term, int]] = {}
    out = []
    for t in g.order:
        if t in g.sources:
            A[t], S[t] = 0.0, (t, 0)
            continue
        best, arr = None, 0.0
        for u, w in g.preds[t]:
            if w + r[t] - r[u] == 0 and (best is None or A[u] > arr):
                best, arr = (u, w), A[u]
        A[t] = g.delay[t] + arr
        if best is None:
            S[t] = (t, 0)
        else:
            s, W = S[best[0]]
            S[t] = (s, W + best[1])
        if A[t] > cb and (best is None or arr <= cb):
            out.append((S[t][0], t, S[t][1]))
    return out


def _potentials(nodes: List[object], arcs: List[Tuple[object, object, int]]) -> Dict[object, int]:
    """Shortest paths from a virtual source (0 to every node) over *arcs*
    (a, b, c): ``x(b) - x(a) <= c``; queue-based Bellman-Ford."""
    from collections import deque
    out: Dict[object, List[Tuple[object, int]]] = {x: [] for x in nodes}
    for a, b, c in arcs:
        out[a].append((b, c))
    dist = {x: 0 for x in nodes}
    q, inq, cnt = deque(nodes), set(nodes), {x: 0 for x in nodes}
    n = len(nodes)
    while q:
        a = q.popleft()
        inq.discard(a)
        da = dist[a]
        for b, c in out[a]:
            if da + c < dist[b]:
                dist[b] = da + c
                if b not in inq:
                    cnt[b] += 1
                    if cnt[b] > n:
                        raise RetimeError("min-area constraints have no solution")
                    q.append(b)
                    inq.add(b)
    return dist


def _min_area_lp(g: Graph, lo: Dict[T.Term, int], hi, cuts) -> Dict[T.Term, int]:
    # minimise sum w(u) (M(u) - r(u)), M(u) >= w + r(v) per reader, subject to
    # legality, bounds and cuts; its dual is a min-cost flow (as
    # sched.sdc.min_regs). An arc (a, b, c) says x(b) - x(a) <= c.
    import networkx as nx
    Z = ("Z",)
    V = lambda t: Z if t in g.sources else t
    arcs: List[Tuple[object, object, int]] = []
    coef: Dict[object, int] = {Z: 0}
    mir: Dict[T.Term, object] = {}

    def mirror(u: T.Term) -> object:
        if u not in mir:
            m = mir[u] = ("m", u)
            coef[m] = coef.get(m, 0) + u.w
            coef[V(u)] = coef.get(V(u), 0) - u.w
            arcs.append((m, V(u), 0))
        return mir[u]

    for v in g.order:
        if v in g.sources:
            continue
        coef.setdefault(v, 0)
        arcs.append((v, Z, -lo[v]))
        if hi is not None and hi.get(v) is not None:
            arcs.append((Z, v, hi[v]))
        for u, w in g.preds[v]:
            arcs.append((v, V(u), w))
            arcs.append((mirror(u), v, -w))
    for _, t, w in g.sinks:
        arcs.append((Z, V(t), w))
        arcs.append((mirror(t), Z, -w))
    for s, t, W in cuts:
        arcs.append((V(t), V(s), W - 1))
    nodes = list(coef)
    _potentials(nodes, arcs)                    # raises if infeasible
    G = nx.MultiDiGraph()
    for x, a in coef.items():
        G.add_node(x, demand=-a)
    for k, (a, b, c) in enumerate(arcs):
        G.add_edge(a, b, key=k, weight=c)
    _, flow = nx.network_simplex(G)
    res = list(arcs) + [(b, a, -c) for k, (a, b, c) in enumerate(arcs) if flow[a][b][k] > 0]
    dist = _potentials(nodes, res)
    return {t: (0 if t in g.sources else dist[t] - dist[Z]) for t in g.order}


def min_area(res: Result, rounds: int = 60, bounds: bool = True,
             budget_s: Optional[float] = 120.0) -> Result:
    """The retiming of *res*'s graph with the fewest register bits
    (:func:`area`) at *res*'s period: an LP over legal labelings between
    :func:`feasible` and :func:`latest` of that period. Paths that come out
    too long are cut and the LP solved again, at most *rounds* times or
    *budget_s* seconds; an LP labeling that is too slow is also repaired
    (:func:`feasible` floored at it) as a candidate. The best legal labeling
    seen (at least *res*'s); ``tries`` is the number of LP rounds."""
    import time
    t0 = time.monotonic()
    g = res.graph
    c = res.period + 1e-9
    cb = c - g.overhead
    lo = feasible(g, c)
    if not lo.ok:
        raise RetimeError(f"period {res.period} not feasible: {lo.why}")
    hi = latest(g, c) if bounds else None
    best_r, best_a = res.r, area(g, res.r)
    if area(g, lo.r) < best_a:
        best_r, best_a = lo.r, area(g, lo.r)
    cuts: List[Tuple[T.Term, T.Term, int]] = []
    n = 0
    for n in range(1, rounds + 1):
        r = _min_area_lp(g, lo.r, hi, cuts)
        new = _cuts(g, r, cb)
        if not new:
            if area(g, r) < best_a:
                best_r, best_a = r, area(g, r)
            break
        fix = feasible(g, c, r)
        if fix.ok and area(g, fix.r) < best_a:
            best_r, best_a = fix.r, area(g, fix.r)
        if budget_s is not None and time.monotonic() - t0 > budget_s:
            break
        cuts += new
    p = period_of(g, best_r)
    return Result(p, res.before, best_r, Labels(best_r, {}, True), g, n)


def depths(g: Graph, seeds: List[Tuple[T.Term, int]],
           wild: Optional[set] = None) -> Dict[T.Term, Optional[int]]:
    """Each node's pipeline depth (the depth of its output): *seeds* fix
    some (a free register of depth k reading node u through w free
    registers: depth(u) = k - 1 - w); an edge u -> v of weight w says
    depth(v) = depth(u) + w. Pinned sources have none (a pinned register
    or input may be read at any depth), nor do the nodes in *wild* (logic
    of pinned sources only, such as stall and valid terms read by several
    stages), nor nodes no seed reaches (None). Raises if two constraints
    disagree."""
    wild = g.sources if wild is None else wild
    D: Dict[T.Term, Optional[int]] = {t: None for t in g.order}

    def put(t: T.Term, d: int, seed: bool = False) -> bool:
        if t in wild and not (seed and t not in g.sources):
            return False
        if D[t] is None:
            D[t] = d
            return True
        if D[t] != d:
            raise RetimeError(f"{t.op} node at depths {D[t]} and {d}")
        return False

    for t, d in seeds:                        # a seed fixes a wild node too
        put(t, d, True)
    changed = True
    while changed:
        changed = False
        for t in g.order:                     # forward
            for u, w in g.preds[t]:
                if D[u] is not None:
                    changed |= put(t, D[u] + w)
        for t in reversed(g.order):           # backward
            if D[t] is not None:
                for u, w in g.preds[t]:
                    changed |= put(u, D[t] - w)
    return D


def apply(nl, res: Result, prefix: str = "rt"):
    """*nl* with its free registers moved as *res* says: a new Netlist.

    Each node ``u`` read through ``k > 0`` registers gets one chain of
    registers on its output, as long as its longest read (``w + r(v) -
    r(u)`` for a reader ``v``; ``w - r(u)`` for a pinned sink); a reader
    takes the k-th. The j-th register after ``u`` sits at depth ``depth(u)
    + r(u) + j`` and holds with the enable of the free registers of that
    depth (``ite(en, x, self)``; none if they have none); it resets to 0,
    which is sound where data at depth d is read only under depth d's
    valid bit (the pipeliner's registers). The old free registers go."""
    from .lower import Reg
    g, r = res.graph, res.r
    period_of(g, r)                       # legal, or raise
    free = g.free
    wires = dict(nl.wires)
    en_at: Dict[int, Optional[T.Term]] = {}
    for n, k in free.items():
        e = g.enables[n]
        if k in en_at and en_at[k] is not e:
            raise RetimeError(f"free registers at depth {k} hold on different enables")
        en_at[k] = e
        if e is not None and any(v.op == "var" and v.name in free for v in T.leaves(e)):
            raise RetimeError(f"free register {n}'s enable reads a free register")
    need_en = any(e is not None for e in en_at.values())

    memo: Dict[T.Term, Optional[Tuple[T.Term, int]]] = {}

    def resolve(t: T.Term) -> Optional[Tuple[T.Term, int]]:
        if t in memo:
            return memo[t]
        if t.op == "const":
            out = None
        elif t.op == "var" and t.name in free:
            got = resolve(g.data[t.name])
            out = None if got is None else (got[0], got[1] + 1)
        elif t.op == "var" and t.name in wires:
            out = resolve(wires[t.name])
        else:
            out = (t, 0)
        memo[t] = out
        return out

    def const_of(t: T.Term) -> T.Term:
        # what a constant-fed read is: the constant behind free regs / wires
        while t.op == "var":
            t = g.data[t.name] if t.name in free else wires[t.name]
        return t

    # logic of pinned sources only, not retimed: read at any depth, as the
    # sources themselves
    wild = set(g.sources)
    for t in g.order:
        if r[t] == 0 and all(w == 0 and u in wild for u, w in g.preds[t]):
            wild.add(t)
    seeds = []
    for n, k in free.items():
        got = resolve(g.data[n])
        if got is not None:
            seeds.append((got[0], k - 1 - got[1]))
    try:
        D = depths(g, seeds, wild)
    except RetimeError:
        if need_en:
            raise
        D = {}

    new: Dict[T.Term, T.Term] = {}
    chains: Dict[Tuple[T.Term, Optional[int]], List[T.Term]] = {}
    regs: List = []
    names = {x.name for x in nl.regs} | {n for n, _ in nl.wires} | {n for n, _ in nl.inputs}
    count = [0]

    def read(u: T.Term, k: int, base: Optional[int]) -> T.Term:
        # k registers after u; the first at depth base + 1. A pinned source
        # may be read at several depths: one chain per base
        if k < 0:
            raise RetimeError(f"edge from {u!r:.60} has {k} registers")
        if k == 0:
            return new[u]
        ch = chains.setdefault((u, base), [new[u]])
        while len(ch) <= k:
            j = len(ch)
            while True:
                nm = f"{prefix}_{count[0]}"
                count[0] += 1
                if nm not in names:
                    break
            x, q = ch[-1], T.var(nm, u.w)
            en, d = None, None
            if base is not None:
                d = base + j
            if need_en:
                if d is None:
                    raise RetimeError(f"no depth for {u!r:.60}")
                if d not in en_at:
                    raise RetimeError(f"no free register at depth {d} to take an enable from")
                en = en_at[d]
            regs.append(Reg(nm, u.w, 0, x if en is None else T.ite(en, x, q),
                            "retime" if d is None else f"retime:{d}"))
            ch.append(q)
        return ch[k]

    def arg(t: T.Term, v: Optional[T.Term]) -> T.Term:
        # t as node v (None: a pinned sink, r = 0, depth unknown) reads it
        got = resolve(t)
        if got is None:
            return const_of(t)
        u, w = got
        rv = r[v] if v is not None else 0
        k = w + rv - r[u]
        if v is not None and D.get(v) is not None and u in wild:
            base = D[v] + rv - k            # v's input depth, less k
        elif D.get(u) is not None:
            base = D[u] + r[u]
        elif v is not None and D.get(v) is not None:
            base = D[v] + rv - k
        else:
            base = None
        return read(u, k, base)

    for t in g.order:
        if t in g.sources:
            new[t] = t
            continue
        new[t] = T.rebuild(t, [arg(a, t) for a in t.args])

    out_regs = []
    for x in nl.regs:
        if x.name in free:
            continue
        out_regs.append(dc.replace(x, next=arg(x.next, None)))
    out_regs += regs
    shapes = {k: v for k, v in nl.reg_shapes.items() if k not in free}
    shapes.update({x.name: (x.w, 0) for x in regs})
    out = dc.replace(
        nl, regs=out_regs,
        wires=[(n, arg(t, None)) for n, t in nl.wires],
        outputs=[(n, arg(t, None)) for n, t in nl.outputs],
        reg_shapes=shapes,
        subst={k: v for k, v in nl.subst.items() if k not in free},
        read_subst={k: v for k, v in nl.read_subst.items() if k not in free},
        var_view=None, trace=None)
    if hasattr(out, "prune_tables"):
        out.prune_tables()
        out.prune_facts()
    return out


def free_of(nl) -> Dict[str, int]:
    """The registers :func:`apply` made, with their depths: the free
    registers of the retimed netlist (to retime it again)."""
    return {x.name: int(x.origin[7:]) for x in nl.regs
            if x.origin.startswith("retime:")}


def reg_bits(nl, names=None) -> int:
    """Register bits of *nl* (of *names* only, if given)."""
    return sum(x.w for x in nl.regs if names is None or x.name in names)
