"""Next-value merging (A5a).

:func:`merge_arms` rewrites each register's next value, a tree of ``ite``
whose leaves are the values the register may load, so that each distinct
value is one arm: the tree's paths are disjoint, so the paths to equal
leaves merge into one arm under the OR of their conditions. The register's
own value (a hold) becomes the last arm, the default, so the result reads
``ite(load, v, ite(..., q))``: a clock enable for the hold.

A concatenation is merged part by part (``T.ite`` splits a register into
parts where its arms differ). A tree with more than ``MAX_LEAVES`` leaves is
left alone. Combinational: no solver, and the pass checker proves each
rewrite.

:func:`read_states` is the analysis :func:`hold_unread` (A5a.3) builds on: for
each register, the FSM states in which some other logic reads its value.
"""
from __future__ import annotations

import os

from typing import Dict, List, Optional, Set, Tuple

from ..proc import term as T

MAX_LEAVES = 32
# merge_arms keeps a register's merge only if it adds no logic (dag_size)
GUARD = True
#: before seqcorr has run, merge unguarded with OR-of-paths conditions
#: (``ctx.state['after_seqcorr']`` unset); guarded :func:`_cond` form after it
HYBRID = True
#: inner ites other roots read too are kept whole, a leaf of the merge (A2.3);
#: $ZSP_MERGE_SHARE=0 merges through them
SHARE = os.environ.get("ZSP_MERGE_SHARE", "1") != "0"


def _leaves(t: T.Term, cond: T.Term, out: List[Tuple[T.Term, T.Term]],
            stop: Optional[Set[T.Term]] = None, top: bool = True) -> bool:
    """Append (path condition, leaf) for each path of the ite tree *t*;
    False if there are more than MAX_LEAVES. An inner ite in *stop* is a
    leaf (A2.3: it is shared, so flattening it would build it twice)."""
    if t.op == "ite" and (top or not stop or t not in stop):
        c, a, b = t.args
        return (_leaves(a, T.and_(cond, c), out, stop, False)
                and _leaves(b, T.and_(cond, T.not_(c)), out, stop, False))
    out.append((cond, t))
    return len(out) <= MAX_LEAVES


def _cond(t: T.Term, v: T.Term, memo: Dict[T.Term, T.Term],
          stop: Optional[Set[T.Term]] = None, top: bool = True) -> T.Term:
    """The condition under which the ite tree *t* selects leaf *v*: the
    tree itself with each leaf replaced by 1 if it is *v*, else 0, so it
    shares the tree's condition nodes. Inner ites in *stop* are leaves."""
    r = memo.get(t)
    if r is None:
        if t.op == "ite" and (top or not stop or t not in stop):
            c, a, b = t.args
            r = T.ite(c, _cond(a, v, memo, stop, False), _cond(b, v, memo, stop, False))
        else:
            r = T.ONE if t is v else T.ZERO
        memo[t] = r
    return r


def dag_size(*ts: T.Term, skip: Optional[Set[T.Term]] = None) -> int:
    """The size in bits of the distinct operator nodes (terms with
    arguments) reachable from *ts*: each node counts its width, inversions
    (free in a LUT) and nodes in *skip* (built elsewhere already) nothing."""
    seen = set(skip) if skip else set()
    stack = list(ts)
    n = 0
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        if x.args:
            n += x.w if x.op != "not" else 0
            stack.extend(x.args)
    return n


def _reach(ts) -> Set[T.Term]:
    seen: Set[T.Term] = set()
    stack = list(ts)
    while stack:
        x = stack.pop()
        if x not in seen:
            seen.add(x)
            stack.extend(x.args)
    return seen


def merge_tree(t: T.Term, hold: Optional[T.Term] = None,
               base: Optional[Set[T.Term]] = None,
               guard: bool = True, paths_form: bool = False,
               stop: Optional[Set[T.Term]] = None) -> Tuple[T.Term, int]:
    """*t* with equal leaves merged into one arm, *hold* (if a leaf) last;
    and the number of arms removed (0: *t* unchanged). Each arm's condition
    is the tree with its leaves set to 1 or 0 (:func:`_cond`); the rewrite is
    kept only if it is no larger than *t* (:func:`dag_size`), not counting
    the mux of a last hold arm (it becomes the register's clock enable) nor the nodes in
    *base* (the rest of the netlist). ``guard=False``: kept regardless
    (:func:`merge_next` checks a whole register). ``paths_form``: each
    condition is the OR of the paths reaching that value instead. *stop*:
    shared ites, kept whole (a leaf); *t* itself in *stop* is not merged."""
    if t.op != "ite" or (stop and t in stop):
        return t, 0
    paths: List[Tuple[T.Term, T.Term]] = []
    if _leaves(t, T.ONE, paths, stop):
        order: List[T.Term] = []
        for _, v in paths:
            if v not in order:
                order.append(v)
        if len(order) == len(paths):
            return t, 0
        n_paths = len(paths)
        dag = False
    else:
        # too many paths (the tree shares subtrees): its distinct leaves,
        # found over the DAG, each under its _cond condition
        order = _dag_leaves(t, stop)
        if order is None:
            return t, 0
        paths_form = False
        n_paths = MAX_LEAVES + 1
        dag = True                           # kept only if no larger, always
    if hold is not None and hold in order:
        order.remove(hold)
        order.append(hold)
    r = order[-1]
    for v in reversed(order[:-1]):
        c = (T.or_(*[pc for pc, pv in paths if pv is v or pv == v]) if paths_form
             else _cond(t, v, {}, stop))
        r = T.ite(c, v, r)
    if (guard or dag) and dag_size(r, skip=base) - _ce(r, hold) > dag_size(t, skip=base):
        return t, 0
    if r is t:
        return t, 0
    return r, n_paths - len(order)


def _dag_leaves(t: T.Term, stop: Optional[Set[T.Term]] = None) -> Optional[List[T.Term]]:
    """The distinct leaves of the ite tree *t*, visiting each shared subtree
    once; None if there are more than MAX_LEAVES. Inner ites in *stop* are
    leaves (as in :func:`_leaves`)."""
    order: List[T.Term] = []
    seen: Set[T.Term] = set()
    stack = [(t, True)]
    while stack:
        x, top = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        if x.op == "ite" and (top or not stop or x not in stop):
            stack.append((x.args[2], False))
            stack.append((x.args[1], False))
        elif x not in order:
            order.append(x)
            if len(order) > MAX_LEAVES:
                return None
    return order


def _ce(r: T.Term, hold: Optional[T.Term]) -> int:
    """The width of *r*'s last-arm hold mux (it becomes a clock enable)."""
    return r.w if hold is not None and r.op == "ite" and arms_last(r) is hold else 0


def arms_last(t: T.Term) -> T.Term:
    """The default (last) arm of an ite chain."""
    while t.op == "ite":
        t = t.args[2]
    return t


def merge_next(nxt: T.Term, q: T.Term,
               base: Optional[Set[T.Term]] = None,
               paths_form: bool = False,
               stop: Optional[Set[T.Term]] = None) -> Tuple[T.Term, int]:
    """A register's next value *nxt* merged (see the module); *q* is the
    register's own value. With *base*, kept only if the whole register is
    no larger (see :func:`merge_tree`): its parts share their conditions.
    *stop*: shared ites kept whole (:func:`merge_tree`)."""
    if nxt.op != "concat":
        return merge_tree(nxt, q, base, paths_form=paths_form, stop=stop)
    parts, lo, n, ce = [], 0, 0, 0
    # concat args are high part first
    for p in reversed(nxt.args):
        h = T.slice_(q, lo, p.w)
        u, k = merge_tree(p, h, guard=False, paths_form=paths_form, stop=stop)
        parts.append(u)
        ce += _ce(u, h) if k else 0
        lo += p.w
        n += k
    if not n:
        return nxt, 0
    u = T.concat(*reversed(parts))
    if base is not None and dag_size(u, skip=base) - ce > dag_size(nxt, skip=base):
        return nxt, 0
    return u, n


def _shared_ites(nl) -> Set[T.Term]:
    """The ite nodes reachable from more than one root of *nl*: one register's
    next value, or the outputs and wires together (A2.3)."""
    groups = [[t for _, t in nl.outputs] + [t for _, t in nl.wires]]
    groups += [[r.next] for r in nl.regs]
    once: Set[T.Term] = set()
    shared: Set[T.Term] = set()
    for g in groups:
        for x in _reach(g):
            if x.op != "ite":
                continue
            if x in once:
                shared.add(x)
            else:
                once.add(x)
    return shared


def merge_arms(nl, ctx) -> bool:
    """Merge the equal next-value arms of every register of *nl*; True if
    any changed. The number of arms removed goes to ``ctx.state['merged_arms']``.
    A register is merged only if that adds no nodes to the netlist: nodes the
    rest of it (outputs, wires, other registers) builds are not counted."""
    changed = 0
    early = HYBRID and not (ctx is not None and ctx.state.get("after_seqcorr"))
    stop = _shared_ites(nl) if SHARE else None
    for r in nl.regs:
        q = T.var(r.name, r.w)
        u, k = merge_next(r.next, q, paths_form=early, stop=stop)
        if not k:
            continue
        if not GUARD or early:
            r.next = u
            changed += k
            continue
        base = _reach([t for _, t in nl.outputs] + [t for _, t in nl.wires]
                      + [o.next for o in nl.regs if o is not r])
        u, k = merge_next(r.next, q, base, stop=stop)
        if k and u is not r.next:
            r.next = u
            changed += k
    if ctx is not None:
        ctx.state["merged_arms"] = ctx.state.get("merged_arms", 0) + changed
    return bool(changed)


def _const_leaves(t: T.Term) -> Optional[Set[int]]:
    """The values of an ite tree whose leaves are all constants (None if
    some leaf is not)."""
    if t.op == "ite":
        a, b = _const_leaves(t.args[1]), _const_leaves(t.args[2])
        return None if a is None or b is None else a | b
    return {t.val} if t.op == "const" else None


#: read_states follows each arm of a next value to the states it leads to
#: (D1.5.2): a read only that arm makes counts only if the register is read
#: there. Off by default since fix 3c is back on (D1.5.2: with 3c, rpc1 is
#: smaller and faster without it); $ZSP_ARM_LIVE=1 turns it on
ARM_LIVE = os.environ.get("ZSP_ARM_LIVE", "0") != "0"


def _under(v: T.Term, pc: T.Term) -> T.Term:
    """*v* with the conjuncts of path condition *pc* set true (a negated
    one: its argument false), simplified."""
    m: Dict[T.Term, T.Term] = {}
    stack = [pc]
    while stack:
        c = stack.pop()
        if c.op == "and":
            stack += c.args
        elif c.op == "not":
            m[c.args[0]] = T.ZERO
        elif c.w == 1 and not c.is_const:
            m[c] = T.ONE
    return T.substitute(v, m) if m else v


def _arm_reads(nx: T.Term, reads, srn: T.Term, sw: int, codes,
               ss: Set[int]) -> List[Tuple[str, Set[int]]]:
    """The registers next value *nx* (cofactored on one state) reads, each
    with the successor states in which that read matters: a read in an ite
    condition in all of *ss* (the state's successors); a read in a leaf only
    in the states the leaf's path can lead to (the solver: path and next
    state *srn* equal to that code satisfiable). A tree with more than
    MAX_LEAVES leaves, or one successor, counts every read in *ss*."""
    if not ARM_LIVE or len(ss) < 2:
        return [(r, ss) for r in reads(nx)]
    from ..solve.session import Session
    out: List[Tuple[str, Set[int]]] = []
    for p in (nx.args if nx.op == "concat" else [nx]):
        paths: List[Tuple[T.Term, T.Term]] = []
        if p.op != "ite" or not _leaves(p, T.ONE, paths):
            out += [(r, ss) for r in reads(p)]
            continue
        stack = [p]
        while stack:
            x = stack.pop()
            if x.op == "ite":
                out += [(r, ss) for r in reads(x.args[0])]
                stack += x.args[1:]
        for pc, v in paths:
            rv = reads(_under(v, pc))
            if not rv:
                continue
            to = {i for i in ss
                  if not Session().check([pc, T.eq(srn, T.const(codes[i], sw))]).unsat}
            out += [(r, to) for r in rv]
    return out


def read_states(nl) -> Dict[str, Set[Tuple[str, int]]]:
    """For each register of *nl*, the states ``(proc, state number)`` of the
    netlist's FSMs (``nl.fsms``) in which its value is read (its value at
    the start of the cycle is needed), each FSM on its own:

    - cofactor every root (an output, an instance input, a register's next
      value) on the state: the FSM's state register set to the state's code,
      the term simplified; a wire read is followed into. A wire is a root of
      its own only if observed or a memory write port;
    - an output or wire with an ``observe`` fact naming states of the FSM's
      process counts only in those states;
    - a read by register ``u``'s next value (``u`` itself included) counts
      only if ``u`` is read in some successor state (the state register's
      next value cofactored; any state if it is not a tree of codes):
      liveness, to a fixpoint. Other FSMs' state registers, and registers
      and wires a port endpoint names (``nl.ports``), are read always.

    The FSM's own state register is a constant in each cofactor, so never
    read. An FSM this cannot cofactor (no state register left, or a code
    that no longer fits it) counts as reading every register in all its
    states."""
    regs = {r.name: r for r in nl.regs}
    wires = dict(nl.wires)
    observe: Dict[str, Set[Tuple[str, int]]] = {}
    for f in nl.facts:
        if f.kind == "observe":
            observe.setdefault(f.key, set()).update(tuple(x) for x in f.payload)
    roots: List[Tuple[Optional[str], T.Term]] = []   # (observed name, term)
    roots += [(n, t) for n, t in nl.outputs]
    # a wire is read through its readers; it is a root of its own only when
    # observed, or a memory's write port
    ports = {n for m in nl.mems for n in (m.we, m.wa, m.wd)}
    roots += [(n, t) for n, t in nl.wires if n in observe or n in ports]
    roots += [(None, c.term) for i in nl.instances for c in i.conns
              if c.term is not None and c.direction == "in"]
    # what a port endpoint names drives its pins once emitted: read always
    pvars = {v for e in nl.ports for v in e.vars.values()}
    roots += [(None, t) for n, t in nl.wires if n in pvars]
    sregs = {f.state_reg for f in nl.fsms if f.state_reg is not None}
    out: Dict[str, Set[Tuple[str, int]]] = {r: set() for r in regs}
    for f in nl.fsms:
        n = len(f.codes)
        sr = regs.get(f.state_reg) if f.state_reg is not None else None
        if n < 2:
            continue
        if sr is None or any(c >> sr.w for c in f.codes):
            for r in out:
                out[r].update((f.proc, s) for s in range(n))
            continue
        sq = T.var(sr.name, sr.w)
        live: Dict[str, Set[int]] = {r: set() for r in regs}
        for o in (sregs | (pvars & set(regs))) - {sr.name}:
            live[o] = set(range(n))
        # (state, reader, read, the successors the read matters in)
        by_reg: List[Tuple[int, str, str, Set[int]]] = []
        succ: List[Set[int]] = []
        idx = {c: i for i, c in enumerate(f.codes)}
        for s, code in enumerate(f.codes):
            m = {sq: T.const(code, sr.w)}
            memo: Dict[T.Term, T.Term] = {}
            wreads: Dict[str, Set[str]] = {}

            def reads(t: T.Term) -> Set[str]:
                acc: Set[str] = set()
                for x in T.leaves(T.substitute(t, m, memo)):
                    if x.name in regs:
                        acc.add(x.name)
                    elif x.name in wires:
                        w = wreads.get(x.name)
                        if w is None:
                            wreads[x.name] = set()        # cycle guard
                            w = wreads[x.name] = reads(wires[x.name])
                        acc |= w
                return acc

            for obs, t in roots:
                win = observe.get(obs) if obs is not None else None
                if win and any(p == f.proc for p, _ in win) and (f.proc, s) not in win:
                    continue
                for r in reads(t):
                    live[r].add(s)
            for r in reads(sr.next):
                live[r].add(s)
            srn = T.substitute(sr.next, m, memo)
            vs = _const_leaves(srn)
            succ.append({idx[v] for v in vs} if vs is not None and vs <= set(idx)
                        else set(range(n)))
            for u in nl.regs:
                if u.name != sr.name:
                    for r, ss in _arm_reads(T.substitute(u.next, m, memo), reads, srn,
                                            sr.w, f.codes, succ[s]):
                        by_reg.append((s, u.name, r, ss))
        changed = True
        while changed:
            changed = False
            for s, u, r, ss in by_reg:
                if s not in live[r] and live[u] & ss:
                    live[r].add(s)
                    changed = True
        for r in out:
            if r != sr.name:
                out[r].update((f.proc, s) for s in live[r])
    return out


#: hold_unread turns the arms that only lead to unread states into holds
#: (D1.5.2) rather than wrapping the next value. Off by default, as
#: ARM_LIVE; $ZSP_HOLD_PRUNE=1 turns it on
PRUNE = os.environ.get("ZSP_HOLD_PRUNE", "0") != "0"


def _hold_dead_arms(nx: T.Term, q: T.Term, cond: T.Term) -> Optional[T.Term]:
    """*nx* with each ite leaf whose path implies *cond* (the next state is
    one where the register is unread) replaced by the hold *q* (its part of
    *q* for a concatenation), so merge_arms folds it into the hold arm: the
    register's load enable no longer depends on what it would have loaded
    there. None if no leaf is such (or a tree has too many leaves); *nx*
    itself if no leaf other than the hold can reach *cond* at all (nothing
    to hold: the pass ran before). The implication is proved with the
    solver (unsat of path & ~cond); free wires make it conservative."""
    from ..solve.session import Session
    ncond = T.not_(cond)
    memo: Dict[T.Term, bool] = {}

    def dead(pc: T.Term) -> bool:
        r = memo.get(pc)
        if r is None:
            r = memo[pc] = Session().check([pc, ncond]).unsat
        return r

    meets: Dict[T.Term, bool] = {}
    partial = [False]

    def prune(t: T.Term, h: T.Term, pc: T.Term) -> T.Term:
        if t.op == "ite":
            c, a, b = t.args
            return T.ite(c, prune(a, h, T.and_(pc, c)), prune(b, h, T.and_(pc, T.not_(c))))
        if t == h:
            return t
        if dead(pc):
            return h
        m = meets.get(pc)
        if m is None:
            m = meets[pc] = not Session().check([pc, cond]).unsat
        partial[0] |= m
        return t

    parts = list(reversed(nx.args)) if nx.op == "concat" else [nx]
    out, lo, hit = [], 0, False
    for p in parts:
        h = T.slice_(q, lo, p.w) if len(parts) > 1 else q
        lo += p.w
        paths: List[Tuple[T.Term, T.Term]] = []
        if p.op != "ite" or not _leaves(p, T.ONE, paths):
            partial[0] |= p != h
            out.append(p)
            continue
        u = prune(p, h, T.ONE)
        hit |= u is not p and u != p
        out.append(u)
    if not hit:
        return None if partial[0] else nx
    return T.concat(*reversed(out)) if len(out) > 1 else out[0]


def hold_unread(nl, ctx) -> bool:
    """Hold each register where its next value is not read (A5a.3): for
    each FSM, in a cycle whose next state (the state register's next value)
    is one where the register is not read (:func:`read_states`), the
    register keeps its value: ``next := ite(next state in dead codes, q,
    next)``. The value it would have loaded is never needed there, so the
    outputs in their observe windows, the instance inputs and memory write
    ports are unchanged; only seen within the windows, so the pass is
    checked by a bounded check that compares outputs in their observe
    windows (``bounded="observe"``). FSMs :func:`read_states` cannot
    cofactor are left alone. The number of registers held goes to
    ``ctx.state['held_regs']``. Run once, before the passes that blur the
    state code (reg_corr, seqcorr)."""
    rs = read_states(nl)
    regs = {r.name: r for r in nl.regs}
    sregs = {f.state_reg for f in nl.fsms if f.state_reg is not None}
    changed = 0
    for f in nl.fsms:
        sr = regs.get(f.state_reg) if f.state_reg is not None else None
        if sr is None or len(f.codes) < 2 or any(c >> sr.w for c in f.codes):
            continue
        for r in nl.regs:
            if r.name in sregs:
                continue
            dead = [c for s, c in enumerate(f.codes) if (f.proc, s) not in rs[r.name]]
            if not dead:
                continue
            cond = T.or_(*[T.eq(sr.next, T.const(c, sr.w)) for c in dead])
            q = T.var(r.name, r.w)
            nx = r.next
            if nx == q or (nx.op == "ite" and nx.args[0] == cond and nx.args[1] == q):
                continue
            u = _hold_dead_arms(nx, q, cond) if PRUNE else None
            if u is nx:
                continue
            r.next = u if u is not None else T.ite(cond, q, nx)
            changed += 1
    if ctx is not None:
        ctx.state["held_regs"] = ctx.state.get("held_regs", 0) + changed
    return bool(changed)
