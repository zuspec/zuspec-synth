"""Prep-ahead for untimed code (sdc option ``prep=1``; docs/run-join-plan.md step 8).

A region's assignment whose value, run through the region from its start, is
real logic (arithmetic, a compare, a select) over registers that no path
writes within two edges before the region, is computed ahead: a register
``<var>_pre`` loaded at every edge with that value (the process's edge update,
so after every edge, written or added), and the assignment reads it. The
logic then runs from registers in a cycle of its own, off the path of the
code around the region (a handshake's decision, the state). Two edges: the
register loaded at edge k holds the value of the registers before k, and the
region runs after edge k + 1 at the earliest, so its inputs must not have
changed at k.

Where a path reaches a region less than two edges after a write of what it
needs, the pass adds the missing edges at the region's start when that is a
legal point (``random.edge_points``), as an engine may: a cycle or two once per
pass of a loop of long logic, in place of the cycles a scheduler would split
the logic over. Otherwise the region is left as it is.

This is the run() form of step/comb's prep_ahead knob (passes/step_knobs.py)
and of what the hand-optimised axi_dma RTL does (next-burst values prepared in
registers a cycle ahead).
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Set, Tuple

from .. import ir as P
from .. import term as T

NEED = 2                         # edges between a write of an input and the region
# operators that make a value worth a register of its own
_COSTLY = frozenset(("add", "sub", "mul", "eq", "ne", "ult", "ule", "slt", "sle", "ite",
                     "shl", "lshr", "ashr"))


@dc.dataclass
class PrepReport:
    prepped: List[Tuple[int, Tuple[object, ...], int, List[str]]] = dc.field(default_factory=list)
    edges: List[Tuple[int, Tuple[object, ...], int, int]] = dc.field(default_factory=list)
    skipped: List[Tuple[int, Tuple[object, ...], int, str]] = dc.field(default_factory=list)


def _costly(t: T.Term) -> bool:
    if t.op in _COSTLY:
        return True
    return any(_costly(a) for a in t.args)


def _writes(stmts: List[P.Stmt], out: Set[str]) -> Set[str]:
    for s in stmts:
        if isinstance(s, P.Assign):
            out.add(s.var.name)
        for _, ss in _kids(s):
            _writes(ss, out)
    return out


def _kids(s: P.Stmt):
    if isinstance(s, P.If):
        return [("then", s.then), ("else", s.orelse)]
    if isinstance(s, (P.Loop, P.Region)):
        return [("body", s.body)]
    if isinstance(s, P.Par):
        return list(enumerate(s.branches))
    return []


def _edges(stmts: List[P.Stmt]) -> int:
    """Edges every run of ``stmts`` takes at least (capped at NEED)."""
    n = 0
    for s in stmts:
        n += _edges1(s)
        if n >= NEED:
            return NEED
    return n


def _edges1(s: P.Stmt) -> int:
    if isinstance(s, P.Await):
        return 1
    if isinstance(s, P.Region):
        return _edges(s.body)
    if isinstance(s, P.If):
        return min(_edges(s.then), _edges(s.orelse))
    if isinstance(s, P.Loop):
        # a do-while runs its body once at least; a while loop maybe not at all
        return _edges(s.body) if s.pre is None and s.post is not None else 0
    return 0


def _back(body: List[P.Stmt], path: Tuple[object, ...], pos: int, w: Set[str],
          have: int = 0) -> int:
    """Edges at least on every path back from the point ``pos`` of the list at
    ``path`` to a write of a var in ``w`` (capped at NEED; the process start
    counts as far)."""
    chain = [(body, None)]                # (list, the statement holding it)
    lst = body
    for i in range(0, len(path), 2):
        s = lst[path[i]]
        lst = dict(_kids(s))[path[i + 1]]
        chain.append((lst, s))
    return _back_in(chain, pos, w, have, set())


def _back_in(chain, pos: int, w: Set[str], have: int, seen) -> int:
    lst, holder = chain[-1]
    for s in reversed(lst[:pos]):
        if _writes([s], set()) & w:
            return have
        have = min(NEED, have + _edges1(s))
        if have >= NEED:
            return have
    if holder is None:
        return NEED                          # the process start: reset values
    parent, hpos = chain[-2][0], chain[-2][0].index(holder)
    up = _back_in(chain[:-1], hpos, w, have, seen)
    if isinstance(holder, P.Loop) and id(holder) not in seen:
        # round the loop: the end of the body is before its start
        seen = seen | {id(holder)}
        up = min(up, _back_in(chain, len(lst), w, have, seen))
    return up


def prep_ahead(d: P.Design, regions, legal, rep: Optional[PrepReport] = None,
               insert=None, no_edge=None, cost=None, fits=None) -> P.Design:
    """``d`` with the regions' long assignments computed ahead (the module).
    ``regions``: sdc.regions(d) (untimed runs of assignments); ``legal``: the
    legal edge points; ``insert``: random.insert_edges; ``no_edge(r)``: a
    region that may get no added edge (a join's loop: a cycle a beat);
    ``cost(r)``: the edges a scheduler would put in ``r`` as it is: the region
    is computed ahead only when that is more than the edges the pass adds
    (a timing fix, not a default; None: always); ``fits(t)``: the value
    ``t`` from registers fits a cycle: one that doesn't is left in the region,
    where it reads the registers computed ahead before it (None: all fit)."""
    rep = rep if rep is not None else PrepReport()
    regs = {v.name: v for v in d.vars if v.kind == "reg"}
    new_vars: List[P.Var] = []
    pre_upd: Dict[int, List[P.Stmt]] = {}             # process -> its pre loads
    swap: Dict[int, P.Assign] = {}                     # id(old op) -> new op
    edges: Dict[Tuple[int, Tuple[object, ...], int], int] = {}
    names = {v.name for v in d.vars}
    for r in regions:
        env: Dict[str, T.Term] = {}
        cands: List[Tuple[P.Assign, T.Term]] = []
        for op in r.ops:
            t = T.substitute(op.value, {T.var(k, v.w): v for k, v in env.items()}) \
                if env else op.value
            env[op.var.name] = t
            if op.nb or not _costly(t):
                continue
            leaves = {x.name for x in T.leaves(t) if x.op == "var"}
            if leaves and leaves <= set(regs) and (fits is None or fits(t)):
                cands.append((op, t))
        if not cands:
            continue
        need = set().union(*({x.name for x in T.leaves(t) if x.op == "var"} for _, t in cands))
        body = d.procs[r.pi].body
        have = _back(body, r.path, r.pos, need)
        add = max(0, NEED - have)
        if cost is not None and cost(r) <= add:
            rep.skipped.append((r.pi, r.path, r.pos, f"not worth it: {cost(r)} edge(s) as "
                                f"it is, {add} to compute it ahead"))
            continue
        if add > 0:
            pt = (r.pi, r.path, r.pos)
            if pt not in legal or (no_edge is not None and no_edge(r)):
                rep.skipped.append((r.pi, r.path, r.pos, "inputs written within "
                                    f"{have} edge(s) and no edge may go at its start"))
                continue
            edges[pt] = add
            rep.edges.append((r.pi, r.path, r.pos, add))
        done = []
        for op, t in cands:
            n = f"{op.var.name}_pre"
            while n in names:
                n += "_"
            names.add(n)
            v = P.Var(n, op.var.w, "reg", origin=f"prep-ahead of {op.var.name}")
            new_vars.append(v)
            pre_upd.setdefault(r.pi, []).append(P.Assign(v, t, nb=True))
            swap[id(op)] = P.Assign(op.var, T.var(n, op.var.w), op.nb, op.loc)
            done.append(op.var.name)
        rep.prepped.append((r.pi, r.path, r.pos, done))
    if not swap:
        return d

    def rebuild(stmts: List[P.Stmt]) -> List[P.Stmt]:
        out = []
        for s in stmts:
            s = swap.get(id(s), s)
            if isinstance(s, P.If):
                s = dc.replace(s, then=rebuild(s.then), orelse=rebuild(s.orelse))
            elif isinstance(s, (P.Loop, P.Region)):
                s = dc.replace(s, body=rebuild(s.body))
            elif isinstance(s, P.Par):
                s = dc.replace(s, branches=[rebuild(b) for b in s.branches])
            out.append(s)
        return out

    d = dc.replace(d, procs=[dc.replace(p, body=rebuild(p.body)) for p in d.procs],
                   vars=list(d.vars) + new_vars)
    if edges and insert is not None:
        d = insert(d, edges, tag="prep")

    def after_awaits(stmts: List[P.Stmt], upd: List[P.Stmt]) -> List[P.Stmt]:
        out = []
        for s in stmts:
            if isinstance(s, P.If):
                s = dc.replace(s, then=after_awaits(s.then, upd),
                               orelse=after_awaits(s.orelse, upd))
            elif isinstance(s, (P.Loop, P.Region)):
                s = dc.replace(s, body=after_awaits(s.body, upd))
            elif isinstance(s, P.Par):
                s = dc.replace(s, branches=[after_awaits(b, upd) for b in s.branches])
            out.append(s)
            if isinstance(s, P.Await):
                # first after the edge: the loads read the registers as they are
                out.append(P.If(T.ONE, [dc.replace(a) for a in upd], update=True))
        return out

    procs = list(d.procs)
    for pi, upd in pre_upd.items():
        p = procs[pi]
        procs[pi] = dc.replace(p, body=after_awaits(p.body, upd),
                               edge_update=[P.If(T.ONE, list(upd), update=True)]
                               + list(p.edge_update or []))
    return dc.replace(d, procs=procs)
