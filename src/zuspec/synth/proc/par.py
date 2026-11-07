"""Parallel blocks (``Par``) in a process, expanded into one process.

``Par(kind="all", branches)`` is timed code's ``fork ... join``: every branch
starts in the cycle the block is reached, and the code after it runs in the
cycle the last branch finishes (no extra edge). The expansion keeps that
timing inside the one process: each branch becomes a step function over its
own state variable (which of its awaits it waits at), and the block becomes

    s_b = START                       (each branch)
    step every branch                 (in the fork cycle)
    while (!all done) {
        await edge
        step every branch that is not DONE
    }

A step runs its branch from where it waits up to its next await (setting
``s_b`` to it) or to its end (``s_b = DONE``), following the branch's control
flow graph; ``Await(cond)`` continues in the same cycle when ``cond`` holds,
as everywhere else. So a branch that finishes without waiting takes no cycle,
and neither does a block whose branches all do.

Branches run one after another within a cycle, so a value written by one
branch must not reach another in the same cycle. The determinism rule
(docs/methodology/timing.md, timed code) is checked conservatively: branches
write disjoint vars, and no branch reads a var another branch writes.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Set, Tuple

from . import ir as P
from . import term as T


def expand_par(d: P.Design) -> P.Design:
    """A copy of ``d`` with every ``Par`` expanded (``d`` itself when none)."""
    if not any(_has_par(p.body) for p in d.procs):
        return d
    new_vars: List[P.Var] = []
    procs = []
    for p in d.procs:
        if _has_par(p.body):
            ex = _Expander(p.name, new_vars)
            procs.append(dc.replace(p, body=ex.stmts(p.body)))
        else:
            procs.append(p)
    return dc.replace(d, procs=procs, vars=list(d.vars) + new_vars)


def _has_par(stmts) -> bool:
    for s in stmts:
        if isinstance(s, P.Par):
            return True
        if isinstance(s, P.If) and (_has_par(s.then) or _has_par(s.orelse)):
            return True
        if isinstance(s, (P.Loop, P.Region)) and _has_par(s.body):
            return True
    return False


def _error(msg: str):
    from .lower import LowerError
    return LowerError(msg)


class _Expander:
    def __init__(self, proc: str, new_vars: List[P.Var]):
        self.proc = proc
        self.new_vars = new_vars
        self.n = 0

    def stmts(self, stmts: List[P.Stmt]) -> List[P.Stmt]:
        out: List[P.Stmt] = []
        for s in stmts:
            if isinstance(s, P.Par):
                out.extend(self.par(s))
            elif isinstance(s, P.If):
                out.append(dc.replace(s, then=self.stmts(s.then), orelse=self.stmts(s.orelse)))
            elif isinstance(s, (P.Loop, P.Region)):
                out.append(dc.replace(s, body=self.stmts(s.body)))
            else:
                out.append(s)
        return out

    def par(self, s: P.Par) -> List[P.Stmt]:
        if s.kind != "all":
            raise _error(f"{self.proc}: fork/join_{s.kind} is not supported yet (only join)")
        k = self.n
        self.n += 1
        branches = [self.stmts(b) for b in s.branches]       # inner blocks first
        _check_determinism(self.proc, branches, s.loc)
        steps, done = [], []
        init: List[P.Stmt] = []
        for bi, body in enumerate(branches):
            sv, step, done_k = self.branch(f"{self.proc}_par{k}_b{bi}", body)
            init.append(P.Assign(sv, T.const(0, sv.w)))
            steps.append(step)
            done.append(T.eq(T.var(sv.name, sv.w), T.const(done_k, sv.w)))
        all_done = T.and_(*done) if done else T.ONE
        step_all = [x for st in steps for x in st]
        # the first step runs in the fork cycle; every later one after an edge
        # (each path round the loop waits, as the lowering requires)
        loop = P.Loop(body=[P.Await(None, label=f"{self.proc}.par{k}", loc=s.loc)] +
                      _copy(step_all),
                      pre=T.not_(all_done))
        return init + step_all + [loop]

    def branch(self, name: str, body: List[P.Stmt]) -> Tuple[P.Var, List[P.Stmt], int]:
        """The step function of one branch: (its state var, the step code,
        the DONE state)."""
        from .lower import CFG
        start = P.Await(None, initial=True, label=f"{name}.start")
        cfg = CFG(P.Proc(name, [start] + body))
        waits = [n for n in cfg.awaits if n.await_ is not start]
        num = {n.id: i + 1 for i, n in enumerate(waits)}      # 0: START
        done_k = len(waits) + 1
        w = max(1, done_k.bit_length())
        sv = P.Var(name + "_s", w, "reg", origin=f"state of fork branch {name}")
        self.new_vars.append(sv)
        sref = T.var(sv.name, w)

        def goto(k):
            return [P.Assign(sv, T.const(k, w))]

        def emit(node, path: Set[int]) -> List[P.Stmt]:
            if node.id in path:
                raise _error(f"{name}: a path round a loop in a fork branch never waits")
            path = path | {node.id}
            if node.kind == "assign":
                return [P.Assign(node.var, node.value, nb=node.nb, loc=node.loc)] + \
                    emit(node.next, path)
            if node.kind == "branch":
                return [P.If(cond=node.cond, then=emit(node.next, path),
                             orelse=emit(node.alt, path), loc=node.loc)]
            if node.kind == "nop":
                return emit(node.next, path)
            if node.kind == "end":
                return goto(done_k)
            if node.kind == "await":
                if node.cond is None:
                    return goto(num[node.id])
                return [P.If(cond=node.cond, then=emit(node.next, path),
                             orelse=goto(num[node.id]))]
            raise _error(f"{name}: unexpected node {node.kind}")

        arms: List[Tuple[int, List[P.Stmt]]] = [(0, emit(cfg.initial.next, set()))]
        for n in waits:
            resume = emit(n.next, set())
            if n.cond is not None:
                resume = [P.If(cond=n.cond, then=resume, orelse=[])]
            arms.append((num[n.id], resume))
        step: List[P.Stmt] = []
        for k, code in reversed(arms):
            step = [P.If(cond=T.eq(sref, T.const(k, w)), then=code, orelse=step)]
        return sv, step, done_k


def _copy(stmts: List[P.Stmt]) -> List[P.Stmt]:
    """Fresh statement objects (the lowering keys some state by statement)."""
    out: List[P.Stmt] = []
    for s in stmts:
        if isinstance(s, P.If):
            out.append(dc.replace(s, then=_copy(s.then), orelse=_copy(s.orelse)))
        elif isinstance(s, P.Assign):
            out.append(dc.replace(s))
        else:
            out.append(s)
    return out


def _rw(stmts) -> Tuple[Set[str], Set[str]]:
    reads: Set[str] = set()
    writes: Set[str] = set()

    def term(t):
        if t is not None:
            reads.update(x.name for x in T.leaves(t) if x.op == "var")

    def walk(ss):
        for s in ss:
            if isinstance(s, P.Assign):
                writes.add(s.var.name)
                term(s.value)
            elif isinstance(s, P.If):
                term(s.cond)
                walk(s.then)
                walk(s.orelse)
            elif isinstance(s, P.Loop):
                term(s.pre)
                term(s.post)
                walk(s.body)
            elif isinstance(s, P.Region):
                walk(s.body)
            elif isinstance(s, P.Await):
                term(s.cond)
    walk(stmts)
    return reads, writes


def _check_determinism(proc: str, branches: List[List[P.Stmt]], loc: str) -> None:
    rw = [_rw(b) for b in branches]
    where = f"{loc}: " if loc else ""
    for i, (_ri, wi) in enumerate(rw):
        for j, (rj, wj) in enumerate(rw):
            if i == j:
                continue
            both = sorted(wi & wj)
            if both and i < j:
                raise _error(f"{where}{proc}: fork branches {i} and {j} both write "
                             f"{', '.join(both)}")
            seen = sorted(wi & rj)
            if seen:
                raise _error(f"{where}{proc}: fork branch {j} reads {', '.join(seen)}, which "
                             f"branch {i} writes; values cross between branches only over "
                             "an edge, and this check doesn't yet tell cycles apart")
