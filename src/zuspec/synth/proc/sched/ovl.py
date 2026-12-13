"""Overlap the next get with a loop's last put (sdc option ``ovl=1``; batch 7 T4).

A put region P, the last timed code of a loop L's body, waits for its
handshake; after L exits, straight-line assigns lead to a get region G
(after L in the same body, or at the top of the forever loop round L).
As written, G's request goes up only after P's handshake and costs at least
one more cycle. Here G's request goes up during P when this pass of L is its
last (c: L's exit test with the assigns after P substituted), each cycle of
P's wait takes G's transfer if it fires, and G runs only if it did not:

    got = 0; if (c) rdy <= 1          (at P's start)
    ... each cycle P waits: if (rdy & valid) { x = data; got = 1; rdy <= 0 }
    if (!got) G; got = 0

Shapes of P: ``Await(None); Await(ready)`` (made a do-while round the edge)
or a wait loop whose body starts with an edge (a slot put, from_core). Shapes
of G: ``rdy = 1; Await(None); Await(valid) | do {Await} while (~valid);
x = data...; rdy = 0``. Applied only when x and rdy are not touched between
P and G and the exit test does not read what P writes.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Tuple

from .. import ir as P
from .. import term as T


@dc.dataclass
class OvlReport:
    # (process, put call, get call) per overlap made
    done: List[tuple] = dc.field(default_factory=list)


def _V(v: P.Var) -> T.Term:
    return T.var(v.name, v.w)


def _walk(ss, f):
    for s in ss:
        f(s)
        for k in ("then", "orelse", "body"):
            b = getattr(s, k, None)
            if isinstance(b, list):
                _walk(b, f)
        if isinstance(s, P.Par):
            for b in s.branches:
                _walk(b, f)


def _rw(ss) -> Tuple[set, set]:
    """(names read, names written) anywhere in ``ss``."""
    rd, wr = set(), set()

    def f(s):
        ts = []
        if isinstance(s, P.Assign):
            wr.add(s.var.name)
            ts = [s.value]
        elif isinstance(s, P.If):
            ts = [s.cond]
        elif isinstance(s, P.Loop):
            ts = [s.pre, s.post]
        elif isinstance(s, P.Await):
            ts = [s.cond] + [x for o in s.observe for x in (o if isinstance(o, (set, frozenset, list, tuple)) else [o])]
        elif isinstance(s, P.Region) and s.site is not None:
            ts = list(s.site.args)
        for t in ts:
            if isinstance(t, T.Term):
                rd.update(x.name for x in T.leaves(t))
    _walk(ss, f)
    return rd, wr


def _has(ss, cls) -> bool:
    hit = []
    _walk(ss, lambda s: hit.append(s) if isinstance(s, cls) else None)
    return bool(hit)


def _get_parts(g: P.Region):
    """(rdy assign, valid term, data assigns) of a get region, or None."""
    b = g.body
    if not (g.call.endswith(".get") and len(b) >= 3 and isinstance(b[0], P.Assign)
            and b[0].value.op == "const" and b[0].value.val == 1):
        return None
    rdy = b[0]
    i = 1
    if (isinstance(b[1], P.Await) and b[1].cond is None and len(b) > 2
            and isinstance(b[2], P.Await) and b[2].cond is not None):
        valid, i = b[2].cond, 3
    elif (isinstance(b[1], P.Loop) and b[1].pre is None and b[1].post is not None and b[1].body
          and isinstance(b[1].body[0], P.Await) and b[1].body[0].cond is None
          and all(isinstance(s, P.If) and s.update for s in b[1].body[1:])):
        valid, i = T.not_(b[1].post), 2
    else:
        return None
    rest = b[i:]
    if not (rest and all(isinstance(s, P.Assign) for s in rest)
            and rest[-1].var is rdy.var and rest[-1].value.op == "const" and rest[-1].value.val == 0):
        return None
    return rdy, valid, rest[:-1]


def _with_checks(ss: List[P.Stmt], chk) -> Optional[List[P.Stmt]]:
    """``ss`` with ``chk()`` run in every cycle it waits, or None if a wait
    has a shape this pass doesn't know."""
    out: List[P.Stmt] = []
    i = 0
    while i < len(ss):
        s = ss[i]
        if isinstance(s, P.Await):
            if s.cond is not None:
                return None
            if i + 1 < len(ss) and isinstance(ss[i + 1], P.Await) and ss[i + 1].cond is not None:
                out.append(P.Loop(body=[s, *chk()], post=T.not_(ss[i + 1].cond)))
                i += 2
                continue
            out.append(s)
            i += 1
            while i < len(ss) and isinstance(ss[i], P.If) and ss[i].update:
                out.append(ss[i])
                i += 1
            out += chk()
            continue
        if isinstance(s, P.Loop):
            b = _with_checks(s.body, chk)
            if b is None:
                return None
            s = dc.replace(s, body=b)
        elif isinstance(s, P.If) and not s.update:
            t, e = _with_checks(s.then, chk), _with_checks(s.orelse, chk)
            if t is None or e is None:
                return None
            s = dc.replace(s, then=t, orelse=e)
        elif isinstance(s, (P.Region, P.Par)):
            return None
        out.append(s)
        i += 1
    return out


def _entered(L: P.Loop, before: List[P.Stmt]) -> Optional[P.Loop]:
    """L as a do-while if its test holds on entry (the assigns right before
    it make it constant true: ``last = 0; while (!last)``), so the loop
    round G still waits on every path when G is skipped; else None."""
    if L.pre is None:
        return L if L.post is not None else None
    m: Dict[T.Term, T.Term] = {}
    for a in before:
        m[_V(a.var)] = T.substitute(a.value, m) if m else a.value
    t = T.substitute(L.pre, m) if m else L.pre
    if t.op == "const" and t.val == 1:
        return dc.replace(L, pre=None, post=L.pre)
    return None


def _try(L: P.Loop, between: List[P.Stmt], G: P.Region, got: P.Var, before: List[P.Stmt]):
    """(new L, new G stmts, put call) or None. ``before``: the blocking
    assigns right before L."""
    L = _entered(L, before)
    if L is None:
        return None
    parts = _get_parts(G)
    if parts is None or not isinstance(between, list):
        return None
    rdy, valid, xs = parts
    if not all(isinstance(s, P.Assign) and not s.nb for s in between):
        return None
    if (L.pre is None) == (L.post is None) or _has(L.body, P.Break):
        return None
    # P: the last region of L's body; after it, blocking assigns only
    k = max((j for j, s in enumerate(L.body) if isinstance(s, P.Region)), default=-1)
    if k < 0 or not L.body[k].call.endswith(".put"):
        return None
    Pr, trail = L.body[k], L.body[k + 1:]
    if not all(isinstance(s, P.Assign) and not s.nb for s in trail):
        return None
    m: Dict[T.Term, T.Term] = {}
    for a in trail:
        m[_V(a.var)] = T.substitute(a.value, m) if m else a.value
    test = L.pre if L.pre is not None else L.post
    c = T.not_(T.substitute(test, m) if m else test)
    p_rd, p_wr = _rw([Pr])
    t_rd, t_wr = _rw(trail + between)
    c_rd = {x.name for x in T.leaves(c)}
    g_names = {rdy.var.name} | {a.var.name for a in xs}
    if c_rd & p_wr or g_names & (p_rd | p_wr | t_rd | t_wr | c_rd):
        return None
    xs_names = {a.var.name for a in xs}
    if any(x.name in xs_names for a in xs for x in T.leaves(a.value)):
        return None

    def chk():
        return [P.If(T.and_(_V(rdy.var), valid),
                     [*(dc.replace(a) for a in xs), P.Assign(got, T.const(1, 1)),
                      dc.replace(rdy, value=T.const(0, rdy.var.w))])]
    body = _with_checks(Pr.body, chk)
    if body is None:
        return None
    pre = [P.Assign(got, T.const(0, 1)), P.If(c, [dc.replace(rdy)])]
    newP = dc.replace(Pr, body=pre + body)
    newL = dc.replace(L, body=L.body[:k] + [newP] + trail)
    newG = [P.If(T.not_(_V(got)), [G]), P.Assign(got, T.const(0, 1))]
    return newL, newG, Pr.call


def _run_before(ss: List[P.Stmt], j: int) -> List[P.Stmt]:
    i = j
    while i > 0 and isinstance(ss[i - 1], P.Assign) and not ss[i - 1].nb:
        i -= 1
    return ss[i:j]


def overlap_gets(d: P.Design, rep: Optional[OvlReport] = None) -> P.Design:
    """``d`` with each get after a loop's last put overlapped with it."""
    new_vars: List[P.Var] = []

    def fresh() -> P.Var:
        v = P.Var(f"ovl{len(new_vars)}_got", 1, origin="ovl")
        new_vars.append(v)
        return v

    def stmts(ss: List[P.Stmt], pname: str) -> List[P.Stmt]:
        ss = list(ss)
        for j, s in enumerate(ss):
            ss[j] = _rec(s, pname)
        # same body: L, assigns, G
        j = 0
        while j < len(ss):
            s = ss[j]
            if isinstance(s, P.Loop):
                n = j + 1
                while n < len(ss) and isinstance(ss[n], P.Assign):
                    n += 1
                if n < len(ss) and isinstance(ss[n], P.Region):
                    got = fresh()
                    r = _try(s, ss[j + 1:n], ss[n], got, _run_before(ss, j))
                    if r is None:
                        new_vars.pop()
                    else:
                        ss[j] = r[0]
                        ss[n:n + 1] = r[1]
                        if rep is not None:
                            rep.done.append((pname, r[2], ss[n].then[0].call))
            j += 1
        return ss

    def _rec(s: P.Stmt, pname: str) -> P.Stmt:
        if isinstance(s, P.Loop):
            body = stmts(s.body, pname)
            if s.pre is None and s.post is None:
                body = _wrap(body, pname)
            return dc.replace(s, body=body)
        if isinstance(s, P.If) and not s.update:
            return dc.replace(s, then=stmts(s.then, pname), orelse=stmts(s.orelse, pname))
        return s

    def _wrap(body: List[P.Stmt], pname: str) -> List[P.Stmt]:
        """A forever loop: G at its top (after assigns), L at its end (then assigns)."""
        g = 0
        while g < len(body) and isinstance(body[g], P.Assign):
            g += 1
        e = len(body)
        while e > 0 and isinstance(body[e - 1], P.Assign):
            e -= 1
        if not (g < len(body) and isinstance(body[g], P.Region) and e - 1 > g
                and isinstance(body[e - 1], P.Loop)):
            return body
        got = fresh()
        r = _try(body[e - 1], body[e:] + body[:g], body[g], got, _run_before(body, e - 1))
        if r is None:
            new_vars.pop()
            return body
        if rep is not None:
            rep.done.append((pname, r[2], body[g].call))
        return body[:g] + r[1] + body[g + 1:e - 1] + [r[0]] + body[e:]

    procs = []
    for p in d.procs:
        if p.comb:
            procs.append(p)
            continue
        procs.append(dc.replace(p, body=stmts(p.body, p.name)))
    if not new_vars:
        return d
    return dc.replace(d, procs=procs, vars=list(d.vars) + new_vars)
