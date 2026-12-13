"""The random engine: a soundness harness for the untimed rules.

It schedules as written, then adds clock edges at random points in untimed
code. Each such schedule is one an engine may legally produce
(docs/methodology/timing.md in fw-hdl, "Untimed code"): it keeps program order,
so data, control and per-port order hold, and only moves code into later
cycles. A design whose behaviour, port by port, changes under some seed
depends on cycles its source didn't write: a bug in the design (a port that
isn't latency-insensitive), in the front end, or in the lowering.

Where an edge may go (``edge_points``): between two statements, or at the
start or end of a statement list, in untimed code whose callers are all
untimed (a process of untimed class code; an untimed region within one),
inside the process's forever loop. Not:

  - before the loop, or in the loop before the initial await on the way in:
    the process starts at that await, in the state the code before it sets
    up. An edge there would make the schedule start somewhere else (its
    emitted class would first block at the new edge);
  - in timed code, or in untimed code a timed caller entered: its cycles are
    the caller's;
  - inside a call region (``Region.site``) or a timed call (``Region.call``):
    a call is placed as a unit; nor inside a kept loop (``Loop.trip``), which
    the engine unrolls first;
  - where a nonblocking write of this cycle (``v <= x``) is still pending and
    untimed code of the process reads ``v``: an edge there would let the read
    see the new value. Not the process's edge update's writes (a port's
    queue or FIFO state): every added edge runs that update, as a slower
    environment would. A timed call's reads count only up to its first
    await (e.g. a put's data, read in the cycle the call is entered); after
    that the call is latency-insensitive, so it tolerates any delay before it.

Options (``random:<seed>`` or ``random:seed=<s>,n=<n>,max=<k>,untimed=0|1``):
``seed`` (default 1); ``n``, the expected number of points that get edges
(default 8; each point gets them with chance ``n / points``); ``max``, the
most edges at one point (default 2); ``untimed=1``, timed processes (a DES
run()) placed as untimed code, as sdc's.
"""
from __future__ import annotations

import dataclasses as dc
import random as _random
from typing import Dict, Iterator, List, Optional, Set, Tuple

from .. import ir as P
from .. import term as T
from ..lockcheck import check_locks, erase_locks
from ..unroll import unroll_loops
from . import Scheduler
from .aswritten import drop_regions

# a point: (process index, path to a statement list, position in it). The path
# alternates a statement's index and the list in it: 'then', 'else', 'body'
Point = Tuple[int, Tuple[object, ...], int]


class RandomEngine(Scheduler):
    name = "random"

    def schedule(self, d: P.Design, opts: Optional[Dict[str, object]] = None) -> P.Design:
        o = dict(opts or {})
        seed = int(o.pop("seed", 1))
        n = float(o.pop("n", 8))
        most = int(o.pop("max", 2))
        untimed = bool(int(o.pop("untimed", 0) or 0))
        if o:
            raise ValueError(f"random: unknown options ({', '.join(sorted(o))}); "
                             "have seed, n, max, untimed")
        check_locks(d)
        s = unroll_loops(erase_locks(d))
        timed = [p.timed for p in s.procs]
        if untimed:
            # as sdc's untimed=1: a timed process (DES run()) placed as
            # untimed code; its flag restored on output
            s = dc.replace(s, procs=[p if p.comb else dc.replace(p, timed=False)
                                     for p in s.procs])
        rng = _random.Random(seed)
        edges: Dict[Point, int] = {}
        pts = edge_points(s)
        p = n / len(pts) if pts else 0.0
        for pt in pts:
            if rng.random() < p:
                edges[pt] = rng.randint(1, max(1, most))
        s = insert_edges(s, edges, tag=f"random{seed}")
        s = drop_regions(s, keep_calls=True)
        if untimed and len(s.procs) == len(timed):
            s = dc.replace(s, procs=[dc.replace(p, timed=t) for p, t in zip(s.procs, timed)])
        return dc.replace(s, scheduled=f"{self.name}:{seed}")


def edge_points(d: P.Design) -> List[Point]:
    """Every point where an engine may add an edge (the module docstring)."""
    out: List[Point] = []
    for pi, proc in enumerate(d.procs):
        if proc.comb or proc.timed:
            continue
        # what the edge update writes (a port's queue or FIFO state) may be
        # pending at an added edge: that edge runs the update too, as a
        # slower environment would
        reads = _untimed_reads(proc.body, False) - _all_nb(proc.edge_update or [])
        for i, s in enumerate(proc.body):
            # the process runs inside its forever loop, from the initial
            # await; code before the loop sets up the start and takes no cycles
            if isinstance(s, P.Loop) and s.pre is None and s.post is None:
                pin = _flow(s.body, set())
                start = _initial_path(s.body, (i, "body"))
                for path, pos in _points(s.body, (i, "body"), pin, reads):
                    if not _before_start(path, pos, start):
                        out.append((pi, path, pos))
    return out


def _initial_path(stmts: List[P.Stmt], path) -> List[Tuple[Tuple[object, ...], int]]:
    """The chain of (list path, index) from ``stmts`` down to the initial
    await; empty if there is none."""
    for i, s in enumerate(stmts):
        if isinstance(s, P.Await) and s.initial:
            return [(path, i)]
        for key, ss in _children(s):
            sub = _initial_path(ss, path + (i, key))
            if sub:
                return [(path, i)] + sub
    return []


def _before_start(path, pos: int, start) -> bool:
    """Whether a point may run before the initial await when the process
    starts: at or before an ancestor of the await in its list, or inside an
    earlier statement of that list."""
    for lpath, idx in start:
        n = len(lpath)
        if path == lpath and pos <= idx:
            return True
        if len(path) > n and path[:n] == lpath and path[n] < idx:
            return True
    return False


def insert_edges(d: P.Design, edges: Dict[Point, int], tag: str = "edge") -> P.Design:
    """``d`` with ``n`` edges (``Await(None)``) at each point of ``edges``.
    A point that isn't one of ``edge_points(d)`` is an error."""
    if not edges:
        return d
    legal = set(edge_points(d))
    for pt in edges:
        if pt not in legal:
            raise ValueError(f"no edge may go at {_where(d, pt)}: it is not untimed code "
                             "an engine places (timed code, a call, the way in to "
                             "where the process starts, or a pending nonblocking "
                             "write that untimed code reads)")
    by_proc: Dict[int, Dict[Tuple[Tuple[object, ...], int], int]] = {}
    for (pi, path, pos), n in edges.items():
        by_proc.setdefault(pi, {})[(path, pos)] = n
    count = [0]
    upd: List[P.Stmt] = []

    def edges(n: int) -> List[P.Stmt]:
        # each edge runs the process's edge update after it, as a written one
        out: List[P.Stmt] = []
        for _ in range(n):
            count[0] += 1
            out += [P.Await(None, label=f"{tag}_{count[0]}")] + P.copy_update(upd)
        return out

    def rebuild(stmts: List[P.Stmt], path: Tuple[object, ...], at) -> List[P.Stmt]:
        out: List[P.Stmt] = []
        for i, s in enumerate(stmts):
            out += edges(at.get((path, i), 0))
            out.append(_map_children(s, lambda key, ss: rebuild(ss, path + (i, key), at)))
        out += edges(at.get((path, len(stmts)), 0))
        return out

    procs = list(d.procs)
    for pi, at in sorted(by_proc.items()):
        upd = procs[pi].edge_update
        procs[pi] = dc.replace(procs[pi], body=rebuild(procs[pi].body, (), at))
    return dc.replace(d, procs=procs)


# ---------------------------------------------------------------- the walk
def _children(s: P.Stmt) -> Iterator[Tuple[object, List[P.Stmt]]]:
    if isinstance(s, P.If):
        yield "then", s.then
        yield "else", s.orelse
    elif isinstance(s, (P.Loop, P.Region)):
        yield "body", s.body
    elif isinstance(s, P.Par):
        for k, b in enumerate(s.branches):
            yield k, b


def _map_children(s: P.Stmt, f) -> P.Stmt:
    if isinstance(s, P.If):
        return dc.replace(s, then=f("then", s.then), orelse=f("else", s.orelse))
    if isinstance(s, (P.Loop, P.Region)):
        return dc.replace(s, body=f("body", s.body))
    if isinstance(s, P.Par):
        return dc.replace(s, branches=[f(k, b) for k, b in enumerate(s.branches)])
    return s


def _untimed_child(s: P.Stmt) -> bool:
    """Whether code nested in ``s`` is still untimed code an engine places.
    A kept loop (``Loop.trip``) is placed whole: the engine unrolls it first."""
    if isinstance(s, P.Region):
        return not s.timed and s.site is None and not s.call
    if isinstance(s, P.Loop):
        return s.trip is None
    return not isinstance(s, P.Par)


def _points(stmts: List[P.Stmt], path, pending: Set[str], reads: Set[str]):
    """Points in an untimed list, given the vars with a nonblocking write
    pending at its start. Yields (path, pos)."""
    for i, s in enumerate(stmts):
        upd = isinstance(s, P.If) and s.update
        if not (pending & reads) and not upd:
            # not ahead of an edge update statement: it runs at its edge
            yield path, i
        if _untimed_child(s) and not upd:
            for key, ss in _children(s):
                pin = pending if not isinstance(s, P.Loop) else \
                    pending | _flow(s.body, pending)          # entered again round the loop
                yield from _points(ss, path + (i, key), pin, reads)
        pending = _flow([s], pending)
    if not (pending & reads):
        yield path, len(stmts)


def _flow(stmts: List[P.Stmt], pending: Set[str]) -> Set[str]:
    """The vars with a nonblocking write pending after ``stmts``, in the
    cycle they end in (an over-approximation)."""
    p = set(pending)
    for s in stmts:
        if isinstance(s, P.Assign):
            if s.nb:
                p.add(s.var.name)
        elif isinstance(s, P.Await):
            p = set()
        elif isinstance(s, P.If):
            p = _flow(s.then, p) | _flow(s.orelse, p)
        elif isinstance(s, P.Region):
            p = _flow(s.body, p)
        elif isinstance(s, P.Par):
            p = set().union(*(_flow(b, p) for b in s.branches)) if s.branches else p
        elif isinstance(s, P.Loop):
            once = _flow(s.body, p)
            again = _flow(s.body, p | once)
            p = again | once | (p if s.pre is not None else set()) | _all_nb(s.body)
    return p


def _all_nb(stmts: List[P.Stmt]) -> Set[str]:
    out: Set[str] = set()
    for s in stmts:
        if isinstance(s, P.Assign) and s.nb:
            out.add(s.var.name)
        for _, ss in _children(s):
            out |= _all_nb(ss)
    return out


def _untimed_reads(stmts: List[P.Stmt], in_timed: bool) -> Set[str]:
    """The vars untimed code of a process reads (outside timed calls)."""
    out: Set[str] = set()

    def term(t: Optional[T.Term]) -> None:
        if t is not None and not in_timed:
            out.update(x.name for x in T.leaves(t) if x.op == "var")

    for s in stmts:
        if isinstance(s, P.Assign):
            term(s.value)
        elif isinstance(s, P.If):
            term(s.cond)
        elif isinstance(s, P.Loop):
            term(s.pre)
            term(s.post)
        elif isinstance(s, P.Await):
            term(s.cond)
        elif isinstance(s, P.Lock):
            term(s.key)
        if not in_timed and isinstance(s, P.Region) and s.call:
            # the call's first cycle reads its arguments as the caller left them
            head: List[P.Stmt] = []
            for c in s.body:
                if isinstance(c, P.Await):
                    break
                head.append(c)
            out |= _untimed_reads(head, False)
        timed = in_timed or (isinstance(s, P.Region) and (s.timed or bool(s.call)))
        for _, ss in _children(s):
            out |= _untimed_reads(ss, timed)
    return out


def _where(d: P.Design, pt: Point) -> str:
    pi, path, pos = pt
    name = d.procs[pi].name if 0 <= pi < len(d.procs) else f"process {pi}"
    return f"{name} {'/'.join(str(x) for x in path) or '<top>'} @{pos}"
