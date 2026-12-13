"""Carry-save accumulators (sdc option ``csa=1``; batch 7 T2).

A loop that accumulates ``s = s + x1 + ... + xk``, where nothing else in the
loop reads ``s`` (its condition, its calls, its other statements), keeps the
sum in carry-save form: a register ``<s>_csa`` of twice the width holding
``{carry, sum}``, updated by a tree of 3:2 compressors (sum = a ^ b ^ c,
carry = majority(a, b, c) << 1, all mod 2**w as the adds are). The loop's
recurrence is then a few gates deep whatever the width, in place of one
carry chain per addend; one add resolves ``s`` after the loop:

    s_csa = {0, s};  loop { ... s_csa = {C', S'} ... };  @edge;  s = S + C

The loop keeps its cycles per pass. The resolving add goes after an edge (one
cycle per loop exit): the loop exits in its last pass's cycle, so without it
the add would chain onto the compressors, which the engine, timing a region
from registers, would not see. ``csa=N`` (N > 1) resolves in N parts, low
to high, an edge between each (N cycles per exit), for a period below one
full-width add.
"""
from __future__ import annotations

import dataclasses as dc
from typing import List, Optional, Set, Tuple

from .. import ir as P
from .. import term as T


@dc.dataclass
class CsaReport:
    # (process, accumulated var, addends without the var itself)
    done: List[Tuple[str, str, int]] = dc.field(default_factory=list)


def _terms(x, out: List[T.Term], seen: Set[int]) -> None:
    """Every Term reachable from a statement's fields (not into nested stmts'
    writes: an Assign's target is not a read)."""
    if isinstance(x, T.Term):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for y in x:
            _terms(y, out, seen)
    elif dc.is_dataclass(x) and not isinstance(x, (P.Var, type)):
        if id(x) in seen:
            return
        seen.add(id(x))
        for f in dc.fields(x):
            _terms(getattr(x, f.name), out, seen)


def _names(t: T.Term, out: Set[str], memo: Set[int]) -> Set[str]:
    if id(t) in memo:
        return out
    memo.add(id(t))
    if t.op == "var":
        out.add(t.name)
    for a in t.args:
        _names(a, out, memo)
    return out


def _addends(t: T.Term) -> List[T.Term]:
    if t.op == "add":
        return [x for a in t.args for x in _addends(a)]
    return [t]


def _walk(stmts: List[P.Stmt]):
    for s in stmts:
        yield s
        if isinstance(s, P.If):
            yield from _walk(s.then)
            yield from _walk(s.orelse)
        elif isinstance(s, (P.Loop, P.Region)):
            yield from _walk(s.body)
        elif isinstance(s, P.Par):
            for b in s.branches:
                yield from _walk(b)


def _reads_of(s: P.Stmt) -> Set[str]:
    """Names read by ``s`` itself (its own terms; nested statements not)."""
    out: Set[str] = set()
    memo: Set[int] = set()
    for f in dc.fields(s):
        v = getattr(s, f.name)
        if isinstance(v, list) and v and all(
                isinstance(x, (P.Assign, P.If, P.Loop, P.Region, P.Par, P.Await,
                               P.Break, P.Continue, P.Lock)) for x in v):
            continue                                  # nested statements
        if f.name == "var" and isinstance(s, P.Assign):
            continue
        ts: List[T.Term] = []
        _terms(v, ts, set())
        for t in ts:
            _names(t, out, memo)
    return out


def _candidate(loop: P.Loop) -> Optional[Tuple[P.Assign, List[T.Term]]]:
    """The one accumulating assignment of ``loop`` and its other addends."""
    writes = {}
    for s in _walk(loop.body):
        if isinstance(s, P.Assign):
            writes.setdefault(s.var.name, []).append(s)
        if isinstance(s, P.Region) and s.site is not None and s.site.ret is not None:
            writes.setdefault(s.site.ret.name, []).append(s)
    for name, ws in writes.items():
        if len(ws) != 1 or not isinstance(ws[0], P.Assign):
            continue
        a = ws[0]
        if a.var.kind != "reg" or a.nb or a.value.op != "add":
            continue
        adds = _addends(a.value)
        own = [x for x in adds if x.op == "var" and x.name == name]
        rest = [x for x in adds if not (x.op == "var" and x.name == name)]
        if len(own) != 1 or not rest or any(x.w != a.var.w for x in adds):
            continue
        if any(name in _names(x, set(), set()) for x in rest):
            continue
        # nothing else in the loop (nor its condition) reads it
        ls: Set[str] = set()
        for t in (loop.pre, loop.post):
            if t is not None:
                _names(t, ls, set())
        if name in ls:
            continue
        if any(name in _reads_of(s) for s in _walk(loop.body) if s is not a):
            continue
        return a, rest
    return None


def _csa3(a: T.Term, b: T.Term, c: T.Term) -> Tuple[T.Term, T.Term]:
    w = a.w
    s = T.xor(a, b, c)
    m = T.or_(T.and_(a, b), T.and_(a, c), T.and_(b, c))
    cy = T.const(0, w) if w == 1 else T.concat(T.slice_(m, 0, w - 1), T.const(0, 1))
    return s, cy


def _reduce(xs: List[T.Term]) -> Tuple[T.Term, T.Term]:
    xs = list(xs)
    while len(xs) > 2:
        s, c = _csa3(xs[0], xs[1], xs[2])
        xs = xs[3:] + [s, c]
    return xs[0], xs[1]


def _resolve(a: P.Assign, S: T.Term, C: T.Term, chunks: int, edge, fresh) -> List[P.Stmt]:
    """``s = S + C`` after an edge; with ``chunks`` > 1 in that many
    low-to-high parts, an edge between each, the carry in a 1-bit register."""
    w = a.var.w
    out: List[P.Stmt] = edge()
    if chunks <= 1:
        return out + [P.Assign(a.var, T.add(S, C), loc=a.loc)]
    cw = -(-w // chunks)
    cy = fresh(1)
    sv = T.var(a.var.name, w)
    lo = 0
    while lo < w:
        k = min(cw, w - lo)
        t = T.add(T.zext(T.slice_(S, lo, k), k + 1), T.zext(T.slice_(C, lo, k), k + 1))
        if lo:
            t = T.add(t, T.zext(T.var(cy.name, 1), k + 1))
        parts = ([T.slice_(sv, lo + k, w - lo - k)] if lo + k < w else []) + \
            [T.slice_(t, 0, k)] + ([T.slice_(sv, 0, lo)] if lo else [])
        out.append(P.Assign(a.var, parts[0] if len(parts) == 1 else T.concat(*parts), loc=a.loc))
        lo += k
        if lo < w:
            out.append(P.Assign(cy, T.slice_(t, k, 1), loc=a.loc))
            out += edge()
    return out


def csa_accumulators(d: P.Design, rep: Optional[CsaReport] = None,
                     chunks: int = 1) -> P.Design:
    """``d`` with each accumulating loop in carry-save form (module docstring);
    the resolving add in ``chunks`` parts (:func:`_resolve`)."""
    names = {v.name for v in d.vars}
    new_vars: List[P.Var] = []

    def fresh(base: str, w: int) -> P.Var:
        n, i = f"{base}_csa", 0
        while n in names:
            i += 1
            n = f"{base}_csa{i}"
        names.add(n)
        v = P.Var(n, w, "reg", origin=f"carry-save form of {base}")
        new_vars.append(v)
        return v

    nedge = [0]
    eupd: List[List[P.Stmt]] = [[]]

    def rebuild(pname: str, stmts: List[P.Stmt]) -> List[P.Stmt]:
        out: List[P.Stmt] = []
        for s in stmts:
            if isinstance(s, P.If):
                s = dc.replace(s, then=rebuild(pname, s.then), orelse=rebuild(pname, s.orelse))
            elif isinstance(s, P.Region):
                s = dc.replace(s, body=rebuild(pname, s.body))
            elif isinstance(s, P.Par):
                s = dc.replace(s, branches=[rebuild(pname, b) for b in s.branches])
            elif isinstance(s, P.Loop):
                s = dc.replace(s, body=rebuild(pname, s.body))
                c = _candidate(s)
                if c is not None and s.trip is None:
                    a, rest = c
                    w = a.var.w
                    acc = fresh(a.var.name, 2 * w)
                    av = T.var(acc.name, 2 * w)
                    S, C = T.slice_(av, 0, w), T.slice_(av, w, w)
                    ns, nc = _reduce([S, C] + rest)
                    step = P.Assign(acc, T.concat(nc, ns), loc=a.loc)

                    def swap(xs: List[P.Stmt]) -> List[P.Stmt]:
                        r = []
                        for x in xs:
                            if x is a:
                                r.append(step)
                            elif isinstance(x, P.If):
                                r.append(dc.replace(x, then=swap(x.then), orelse=swap(x.orelse)))
                            elif isinstance(x, (P.Loop, P.Region)):
                                r.append(dc.replace(x, body=swap(x.body)))
                            elif isinstance(x, P.Par):
                                r.append(dc.replace(x, branches=[swap(b) for b in x.branches]))
                            else:
                                r.append(x)
                        return r
                    sv = T.var(a.var.name, w)
                    out.append(P.Assign(acc, T.concat(T.const(0, w), sv), loc=a.loc))
                    out.append(dc.replace(s, body=swap(s.body)))
                    # an edge first: the last pass's update arrives late (the
                    # loop exits in its cycle), and a region starts at registers
                    out += _resolve(a, S, C, chunks, edge, lambda w2: fresh(a.var.name + "_cy", w2))
                    if rep is not None:
                        rep.done.append((pname, a.var.name, len(rest)))
                    continue
            out.append(s)
        return out

    def edge() -> List[P.Stmt]:
        # an edge first: the last pass's update arrives late (the loop exits
        # in its cycle), and a region starts at registers
        nedge[0] += 1
        return [P.Await(None, label=f"csa_{nedge[0]}")] + P.copy_update(eupd[0])

    procs = []
    for p in d.procs:
        eupd[0] = p.edge_update
        procs.append(p if p.comb else dc.replace(p, body=rebuild(p.name, p.body)))
    if not new_vars:
        return d
    return dc.replace(d, procs=procs, vars=list(d.vars) + new_vars)
