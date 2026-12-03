"""Invariants from port protocols (A5b): proposed from the port and FSM
tables, kept where random simulation from reset never breaks them, and
proved inductive together (Houdini).

A get waits on its port in one state of its process, so its wait flag
``w`` implies that state; one process waits on one port at a time, so two
wait flags are never set together; and a get from pins needs no queue
(``qv`` stays 0). Seqcorr proves equalities only, so it finds the last
(a constant) but not the implications; with them, logic read under a
combination that never happens can be folded (``protocol_fold``).

``candidates(nl)`` proposes; ``prove(nl, cands)`` returns the ones that
hold in every reachable state. The reachable states are those from the
registers' reset values (with or without the reset input), as in
``proc.seqcorr``.
"""
from __future__ import annotations

import dataclasses as dc
import random
from typing import Dict, List, Optional, Sequence, Tuple

from ..proc.seqcorr import Aig, from_netlist

# the endpoint roles that are 1-bit flags of a process's wait / a queue
_FLAG_ROLES = ("w", "qv")


@dc.dataclass(frozen=True)
class Inv:
    """``in_states``: ``a`` -> ``state`` (an FSM state register) holds one of
    ``codes`` (no codes: ``a`` is 0); ``excl``: not ``a`` and ``b``;
    ``zero``: register ``a`` is 0; ``eq`` (A5c): ``a`` -> register ``b``
    equals ``expr``, a term over registers."""
    kind: str
    a: str
    b: Optional[str] = None
    state: Optional[str] = None
    codes: Tuple[int, ...] = ()
    expr: Optional[object] = dc.field(default=None, compare=False)

    def __str__(self) -> str:
        if self.kind == "in_states":
            return f"{self.a} -> {self.state} in {{{', '.join(map(str, self.codes))}}}"
        if self.kind == "excl":
            return f"!({self.a} & {self.b})"
        if self.kind == "eq":
            return f"{self.a} -> {self.b} == <{self.expr.w}-bit term>"
        return f"{self.a} == 0"


def _flags(nl) -> List[str]:
    """The 1-bit endpoint flag registers still in the netlist, in table order."""
    regs = {r.name: r for r in nl.regs if r.name not in nl.subst}
    out: List[str] = []
    for e in nl.ports:
        for role in _FLAG_ROLES:
            n = e.vars.get(role)
            if n in regs and regs[n].w == 1 and n not in out:
                out.append(n)
    return out


def _fsms(nl) -> List[Tuple[str, int, List[int]]]:
    regs = {r.name: r for r in nl.regs if r.name not in nl.subst}
    return [(f.state_reg, f.w, list(f.codes)) for f in nl.fsms
            if f.state_reg in regs and regs[f.state_reg].w == f.w and len(f.codes) > 1]


def _simulate(nl, g: Aig, leaf, cycles: int, width: int, seed: int):
    """Register values per cycle, bit-parallel over ``width`` lanes, from
    reset; the reset input is held off. Yields {flop node: lanes}."""
    mask = (1 << width) - 1
    rng = random.Random(seed)
    rst = set(n for n in leaf.get(nl.reset, ()) if n > 1) if nl.reset else set()
    state = {}
    for r in nl.regs:
        for b, l in enumerate(leaf[r.name]):
            state[l >> 1] = mask if (r.init >> b) & 1 else 0
    ins = [n for _, n in g.inputs]
    for _ in range(cycles):
        yield state
        pis = dict(state)
        for n in ins:
            pis[n] = 0 if 2 * n in rst else rng.getrandbits(width)
        v = g.simulate(pis, mask)
        state = {f.q: Aig.lit_val(v, f.next, mask) for f in g.flops}


def candidates(nl, *, cycles: int = 512, width: int = 64, seed: int = 1) -> List[Inv]:
    """Protocol invariants simulation does not break (see the module doc)."""
    flags = _flags(nl)
    fsms = _fsms(nl)
    if not flags:
        return []
    g, bl = from_netlist(nl)
    leaf = bl.leaf
    fnode = {f: leaf[f][0] >> 1 for f in flags}
    seen: Dict[Tuple[str, str], set] = {(f, s): set() for f in flags for s, _, _ in fsms}
    both: Dict[Tuple[str, str], bool] = {}
    ever = {f: 0 for f in flags}
    for st in _simulate(nl, g, leaf, cycles, width, seed):
        fv = {f: st[fnode[f]] for f in flags}
        for f in flags:
            ever[f] |= fv[f]
        for i, a in enumerate(flags):
            for b in flags[i + 1:]:
                if fv[a] & fv[b]:
                    both[(a, b)] = True
        for s, w, _ in fsms:
            bits = [st[l >> 1] for l in leaf[s]]
            for f in flags:
                x = fv[f]
                while x:
                    lane = (x & -x).bit_length() - 1
                    x &= x - 1
                    seen[(f, s)].add(sum(((bits[b] >> lane) & 1) << b for b in range(w)))
    out: List[Inv] = []
    pin_q = {e.vars["qv"] for e in nl.ports
             if e.dir == "get" and e.protocol == "pin" and "qv" in e.vars}
    for f in flags:
        if f in pin_q or not ever[f]:
            out.append(Inv("zero", f))
    for f in flags:
        if not ever[f]:
            continue
        for s, _, codes in fsms:
            S = seen[(f, s)]
            if S < set(codes):
                out.append(Inv("in_states", f, state=s, codes=tuple(sorted(S))))
    for i, a in enumerate(flags):
        for b in flags[i + 1:]:
            if ever[a] and ever[b] and not both.get((a, b)):
                out.append(Inv("excl", a, b))
    return out


def _lit(g: Aig, leaf, c: Inv, bl=None) -> int:
    """The invariant as a literal over the flop outputs (``eq`` needs the
    blaster ``bl`` for its term)."""
    a = leaf[c.a]
    if c.kind == "eq":
        same = 1
        for q, e in zip(leaf[c.b], bl.bits(c.expr)):
            same = g.and_(same, g.or_(g.and_(q, e), g.and_(q ^ 1, e ^ 1)))
        return g.or_(a[0] ^ 1, same)
    if c.kind == "zero":
        lit = 1
        for l in a:
            lit = g.and_(lit, l ^ 1)
        return lit
    if c.kind == "excl":
        return g.and_(a[0], leaf[c.b][0]) ^ 1
    sb = leaf[c.state]
    any_ = 0
    for code in c.codes:
        eq = 1
        for b, l in enumerate(sb):
            eq = g.and_(eq, l if (code >> b) & 1 else l ^ 1)
        any_ = g.or_(any_, eq)
    return g.or_(a[0] ^ 1, any_)


def prove(nl, cands: Sequence[Inv], *, solver: Optional[str] = None,
          log=None) -> Tuple[List[Inv], List[Inv]]:
    """(proved, dropped): the largest subset of ``cands`` that holds at reset
    and is kept by every step from a state satisfying all of it."""
    from ..solve.cnf import cnf_solver
    if not cands:
        return [], []
    say = log or (lambda s: None)
    g, bl = from_netlist(nl)
    leaf = bl.leaf
    lits = [_lit(g, leaf, c, bl) for c in cands]
    # base: the reset values (reset or not, a reachable run starts there)
    init = {}
    for r in nl.regs:
        for b, l in enumerate(leaf[r.name]):
            init[l >> 1] = (r.init >> b) & 1
    v = g.simulate({**init, **{n: 0 for _, n in g.inputs}}, 1)
    active = [i for i, l in enumerate(lits) if Aig.lit_val(v, l, 1)]
    dropped = [cands[i] for i in range(len(cands)) if i not in set(active)]
    for c in dropped:
        say(f"protocol: {c} fails at reset")
    # step: two frames of the AIG, Tseitin-encoded
    nv = [1]                                    # var 1: true
    clauses: List[List[int]] = [[1]]

    def frame(state: Dict[int, int]) -> List[int]:
        var = [0] * len(g.fanin)
        var[0] = -1
        for n in range(1, len(g.fanin)):
            f = g.fanin[n]
            if f is None:
                if n in state:
                    var[n] = state[n]
                else:
                    nv[0] += 1
                    var[n] = nv[0]
                continue
            a = var[f[0] >> 1] * (-1 if f[0] & 1 else 1)
            b = var[f[1] >> 1] * (-1 if f[1] & 1 else 1)
            nv[0] += 1
            z = var[n] = nv[0]
            clauses.extend(([-z, a], [-z, b], [z, -a, -b]))
        return var

    def sl(var, l: int) -> int:
        return var[l >> 1] * (-1 if l & 1 else 1)
    V0 = frame({})
    V1 = frame({f.q: sl(V0, f.next) for f in g.flops})
    S = cnf_solver(solver, clauses)
    try:
        while active:
            nv[0] += 1
            act = nv[0]
            S.add_clause([-act] + [-sl(V1, lits[i]) for i in active])
            if not S.solve(assumptions=[sl(V0, lits[i]) for i in active] + [act]):
                break
            model = set(l for l in S.get_model() if l > 0)
            keep = []
            for i in active:
                x = sl(V1, lits[i])
                if (abs(x) in model) == (x > 0):
                    keep.append(i)
                else:
                    say(f"protocol: {cands[i]} not inductive")
                    dropped.append(cands[i])
            active = keep
    finally:
        S.delete()
    return [cands[i] for i in active], dropped


# ---------------------------------------------------------------- folding
class _Cnf:
    """The AIG's nodes as CNF variables, encoded on demand into one solver."""

    def __init__(self, g: Aig, solver: Optional[str]):
        from ..solve.cnf import cnf_solver
        self.g = g
        self.var: Dict[int, int] = {0: 1}
        self.n = 1
        self.S = cnf_solver(solver, [[-1]])     # var 1: node 0, false

    def lit(self, l: int) -> int:
        g, var = self.g, self.var
        stack = [l >> 1]
        while stack:
            n = stack[-1]
            if n in var:
                stack.pop()
                continue
            f = g.fanin[n]
            if f is None:
                self.n += 1
                var[n] = self.n
                stack.pop()
                continue
            todo = [x >> 1 for x in f if (x >> 1) not in var]
            if todo:
                stack.extend(todo)
                continue
            stack.pop()
            a = var[f[0] >> 1] * (-1 if f[0] & 1 else 1)
            b = var[f[1] >> 1] * (-1 if f[1] & 1 else 1)
            self.n += 1
            z = var[n] = self.n
            for c in ([-z, a], [-z, b], [z, -a, -b]):
                self.S.add_clause(c)
        return var[l >> 1] * (-1 if l & 1 else 1)


def fold(nl, invs: Sequence[Inv], *, solver: Optional[str] = None,
         max_visits: int = 200000, max_depth: int = 16,
         only: Optional[frozenset] = None, apply: bool = True) -> int:
    """Replace each mux whose select is constant under ``invs`` and the
    selects of the muxes above it (in every state ``invs`` allow) by the arm
    it selects. Only selects reading an invariant's registers are asked.
    Sound only where ``invs`` hold in every reachable state (``prove``).
    Folding is path-sensitive, so a shared term can be copied once per
    path; ``only`` (names) limits the rewrite to terms that read one of
    them. With ``apply`` False the netlist is left as is and the registers
    the fold would leave read only by themselves are returned instead.
    Returns the number of muxes folded (or that set)."""
    from ..proc import term as T
    if not invs:
        return 0
    g, bl = from_netlist(nl)
    enc = _Cnf(g, solver)
    hyp = [enc.lit(_lit(g, bl.leaf, c, bl)) for c in invs]
    inv_regs = {c.a for c in invs} | {c.b for c in invs if c.b} | {
        c.state for c in invs if c.state}
    wires = dict(nl.wires)
    sup_memo: Dict[T.Term, frozenset] = {}

    def support(t0) -> frozenset:
        stack = [t0]
        while stack:
            t = stack[-1]
            if t in sup_memo:
                stack.pop()
                continue
            deps = [wires[t.name]] if t.op == "var" and t.name in wires else list(t.args)
            todo = [a for a in deps if a not in sup_memo]
            if todo:
                stack.extend(todo)
                continue
            stack.pop()
            s = frozenset([t.name]) if t.op == "var" and t.name not in wires else frozenset()
            for a in deps:
                s |= sup_memo[a]
            sup_memo[t] = s
        return sup_memo[t0]
    has_ite: Dict[T.Term, bool] = {}

    def ites(t) -> bool:
        r = has_ite.get(t)
        if r is None:
            r = t.op == "ite" or any(ites(a) for a in t.args)
            has_ite[t] = r
        return r
    sat: Dict[Tuple[int, ...], bool] = {}

    def possible(path: Tuple[int, ...]) -> bool:
        key = tuple(sorted(path))
        r = sat.get(key)
        if r is None:
            r = sat[key] = enc.S.solve(assumptions=hyp + list(path))
        return r
    memo: Dict[Tuple[T.Term, Tuple[int, ...]], T.Term] = {}
    visits = [0]
    folded = [0]

    def walk(t, path: Tuple[int, ...]):
        if not ites(t) or visits[0] > max_visits or (
                only is not None and not (support(t) & only)):
            return t
        k = (t, path)
        r = memo.get(k)
        if r is not None:
            return r
        visits[0] += 1
        if t.op == "ite" and t.args[0].w == 1:
            c, a, b = t.args
            if support(c) & inv_regs:
                lc = enc.lit(bl.bits(c)[0])
                if not possible(path + (lc,)):
                    folded[0] += 1
                    r = memo[k] = walk(b, path)
                    return r
                if not possible(path + (-lc,)):
                    folded[0] += 1
                    r = memo[k] = walk(a, path)
                    return r
                if len(path) < max_depth:
                    args = (walk(c, path), walk(a, path + (lc,)), walk(b, path + (-lc,)))
                    r = memo[k] = (T.ite(*args) if any(x is not y for x, y in zip(args, t.args))
                                   else t)
                    return r
        args = [walk(x, path) for x in t.args]
        r = T.rebuild(t, args) if any(x is not y for x, y in zip(args, t.args)) else t
        memo[k] = r
        return r
    try:
        nxt = [walk(reg.next, ()) for reg in nl.regs]
        wl = [(n, walk(t, ())) for n, t in nl.wires]
        ol = [(n, walk(t, ())) for n, t in nl.outputs]
    finally:
        enc.S.delete()
    if not apply:
        return _self_only(nl.regs, nxt, wl + ol)
    for reg, t in zip(nl.regs, nxt):
        reg.next = t
    nl.wires, nl.outputs = wl, ol
    return folded[0]


def _self_only(regs, nxt, named) -> frozenset:
    """Registers read by no root but their own next value (``nxt``)."""
    roots = [t for _, t in named]
    others: Dict[str, frozenset] = {}
    seen: set = set()
    stack = list(roots)
    names: set = set()

    def scan(stack, seen, names):
        while stack:
            t = stack.pop()
            if t in seen:
                continue
            seen.add(t)
            if t.op == "var":
                names.add(t.name)
            stack.extend(t.args)
    scan(stack, seen, names)
    per = []
    for reg, t in zip(regs, nxt):
        n: set = set()
        scan([t], set(seen), n)
        per.append(n)
    out = set()
    for i, reg in enumerate(regs):
        if reg.name in names:
            continue
        if not any(reg.name in per[j] for j in range(len(regs)) if j != i):
            out.add(reg.name)
    return frozenset(out)


def protocol_fold(nl, ctx) -> bool:
    """The pass (A5b): propose, prove and fold; see the module doc."""
    solver = ctx.opts.get("sat_solver") if ctx else None
    proved, dropped = prove(nl, candidates(nl), solver=solver)
    # Path-sensitive folding copies shared logic, so it only pays where it
    # leaves a register unread: find those first, then fold only their readers.
    dead = fold(nl, proved, solver=solver, apply=False) if proved else frozenset()
    before = _self_only(nl.regs, [r.next for r in nl.regs], nl.wires + nl.outputs)
    dead = frozenset(dead - before)
    n = fold(nl, proved, solver=solver, only=dead) if dead else 0
    if n:
        nl.report.append(f"protocol_fold: {n} muxes folded under "
                         + "; ".join(map(str, proved)))
    return bool(n)
