"""State provenance (A5c): a put's data register that only holds a copy.

A put register ``qd`` loaded as ``ite(L, E, qd)`` (or bit by bit, one
``ite(L, E_i, qd[i])`` per bit with the same ``L``) while its valid flag
``qv`` is set by the same load often copies a function ``E`` of state that
does not change while ``qv`` is high. The invariant ``qv -> qd == E`` is then
proved inductive together with the protocol invariants (``protocol.prove``),
and the put's data wire, which the port protocol shows only while ``qv`` is
high, reads ``E`` instead of ``qd``. ``qd`` is left read only by itself and
dead-register removal drops it.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

from ..proc import term as T
from . import protocol as P


def load_form(name: str, w: int, nxt: T.Term) -> Optional[Tuple[T.Term, T.Term]]:
    """(L, E) when ``nxt`` is ``ite(L, E, Q)``, per word or per concat part."""
    q = T.var(name, w)

    def part(t, lo, pw):
        if t.op != "ite":
            return None
        c, a, b = t.args
        hold = T.slice_(q, lo, pw)
        if b is hold:
            return c, a
        if a is hold:
            return T.not_(c), b
        return None
    if nxt.op != "concat":
        return part(nxt, 0, w)
    L = None
    es: List[T.Term] = []
    pos = w
    for t in nxt.args:                      # MSB first
        pos -= t.w
        r = part(t, pos, t.w)
        if r is None or (L is not None and r[0] is not L):
            return None
        L = r[0]
        es.append(r[1])
    return L, T.concat(*es)


def _facts(cs: List[T.Term]) -> Dict[T.Term, T.Term]:
    """What each 1-bit conjunct says: the term (or the negated term) is 1
    (or 0), and ``v == const`` makes ``v`` that constant."""
    m: Dict[T.Term, T.Term] = {}
    for c in cs:
        if c.op == "not":
            m[c.args[0]] = T.ZERO
            continue
        m[c] = T.ONE
        if c.op == "eq":
            a, b = c.args
            if a.op == "const":
                a, b = b, a
            if a.op == "var" and b.op == "const":
                m[a] = b
    return m


def under(L: T.Term, E: T.Term) -> Tuple[T.Term, List[T.Term]]:
    """``E`` where ``L`` holds: each conjunct of ``L`` is first simplified
    with what the other conjuncts say, then what they all say is put into
    ``E``. Equal to ``E`` whenever ``L`` is 1; a load condition often tests
    inputs and states that ``E`` then no longer reads. Returns that ``E``
    and the simplified conjuncts."""
    for _ in range(4):
        cs, stack = [], [L]
        while stack:
            t = stack.pop()
            if t.op == "and" and t.w == 1:
                stack.extend(t.args)
            elif t.op != "const":
                cs.append(t)
        cs2 = [T.substitute(c, _facts(cs[:i] + cs[i + 1:])) for i, c in enumerate(cs)]
        if all(x is y for x, y in zip(cs, cs2)):
            break
        L = T.and_(*cs2) if cs2 else T.ONE
    return (T.substitute(E, _facts(cs)) if cs else E), cs


def _support(t0: T.Term, wires: Dict[str, T.Term]) -> frozenset:
    out, seen, stack = set(), set(), [t0]
    while stack:
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        if t.op == "var":
            if t.name in wires:
                stack.append(wires[t.name])
                continue
            out.add(t.name)
        stack.extend(t.args)
    return frozenset(out)


def _readers(nl, name: str, skip: set) -> bool:
    """Whether ``name`` is read by any root not in ``skip`` (names)."""
    roots = [(r.name, r.next) for r in nl.regs] + list(nl.wires) + list(nl.outputs)
    seen, stack = set(), [t for n, t in roots if n not in skip]
    while stack:
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        if t.op == "var" and t.name == name:
            return True
        stack.extend(t.args)
    return False


def candidates(nl, *, solver: Optional[str] = None,
               proved: Sequence[P.Inv] = ()) -> Tuple[List[Tuple[P.Inv, str]], List[P.Inv]]:
    """((``eq`` invariant, data wire) for each put whose data register has a
    load form over registers only. ``E`` is taken where the load happens
    (``under``); where a 1-bit register ``g`` of the load condition is
    proved to imply the value of a 1-bit register ``x`` that ``E`` reads,
    ``x`` is that value in ``E`` (``x`` may change once loaded). The
    second list holds those implications: ``eq`` needs them to be proved."""
    regs = {r.name: r for r in nl.regs if r.name not in nl.subst}
    names = {r.name for r in nl.regs}
    wires = dict(nl.wires)
    ins = {n for n, _ in nl.inputs}
    found = []
    for e in nl.ports:
        if e.dir != "put":
            continue
        qv, qd, data = (e.vars.get(k) for k in ("qv", "qd", "data"))
        if qv not in regs or qd not in regs or data not in wires or regs[qv].w != 1:
            continue
        r = regs[qd]
        lf = load_form(r.name, r.w, r.next)
        if lf is None:
            continue
        E, cs = under(*lf)
        sup = _support(E, wires)
        if sup & ins or qd in sup or not sup <= names:
            continue
        gates = [c.name for c in cs if c.op == "var" and c.name in regs and c.w == 1]
        xs = [n for n in sorted(sup) if n in regs and regs[n].w == 1 and n not in gates]
        found.append((qv, qd, data, E, gates, xs))
    if not found:
        return [], []
    imps = [P.Inv("in_states", g, state=x, codes=(v,))
            for _, _, _, _, gates, xs in found for g in gates for x in xs for v in (0, 1)]
    if imps:
        ok, _ = P.prove(nl, list(proved) + imps, solver=solver)
        imps = [c for c in ok if c.kind == "in_states" and c in imps]
    out = []
    for qv, qd, data, E, gates, xs in found:
        m = {T.var(c.state, 1): T.const(c.codes[0], 1) for c in imps
             if c.a in gates and c.state in xs}
        if m:
            E = T.substitute(E, m)
        out.append((P.Inv("eq", qv, qd, expr=E), data))
    return out, imps


def provenance(nl, ctx) -> bool:
    """The pass: prove ``qv -> qd == E`` and let the data wire read ``E``
    where that leaves ``qd`` read only by itself."""
    solver = ctx.opts.get("sat_solver") if ctx else None
    base = P.candidates(nl)
    cands, imps = candidates(nl, solver=solver, proved=base)
    if not cands:
        return False
    proved, _ = P.prove(nl, base + imps + [c for c, _ in cands], solver=solver)
    ok = {(c.a, c.b) for c in proved if c.kind == "eq"}
    done = []
    for c, data in cands:
        if (c.a, c.b) not in ok:
            continue
        # the data wire must be read by nobody (it is the port's pin), and
        # be the only reader of qd besides qd itself
        if _readers(nl, data, set()) or _readers(nl, c.b, {data, c.b}):
            continue
        q = T.var(c.b, c.expr.w)
        nl.wires = [(n, T.substitute(t, {q: c.expr}) if n == data else t)
                    for n, t in nl.wires]
        done.append(c)
    if done:
        nl.report.append("provenance: " + "; ".join(map(str, done)))
    return bool(done)


def enabled(nl, ctx) -> bool:
    # opts "provenance" (default on); $ZSP_PROVENANCE=0 turns it off for a whole run
    if ctx.opts.get("provenance", True) is False:
        return False
    return os.environ.get("ZSP_PROVENANCE", "1") != "0"
