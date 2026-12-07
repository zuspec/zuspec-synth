"""A checker for the facts a netlist carries (``Netlist.facts``; fw-hdl
``docs/design/opt-ir.md`` §5, fw-des synthesis-algorithms-plan Z1b).

:func:`check_facts` turns each register fact into a 1-bit invariant over
the register:

- ``range`` (lo, hi, step): ``lo <= r <= hi`` (signed when lo < 0), and
  ``r`` is ``lo`` plus a multiple of ``step``;
- ``width`` (declared width, signed): the value fits the declared width
  (bits above it are zero, or copies of its sign bit);
- ``codes`` [code, ...]: ``r`` is one of the state codes.

The invariants are proved together by induction (each holds at reset, and
the ones assumed in a cycle hold in the next, whatever the inputs). An
invariant the induction step fails for is dropped from the hypotheses and
the rest retried; what is left unproved is checked for *k* cycles out of
reset (``bounded``) or shown wrong with a trace (``failed``).

``protocol`` facts are only checked for presence: the endpoint and the
netlist names its roles name exist. ``observe`` facts are not checked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import term as T
from .term import Term
from .equiv import _frame_map
from ..solve.session import Session, SAT, UNSAT


@dataclass
class FactResult:
    fact: object                        # lower.Fact
    # proved | bounded | failed | unknown | present | missing | skipped
    status: str
    cycles: Optional[int] = None        # bounded: cycles checked; failed: the cycle
    counterexample: Dict[str, int] = field(default_factory=dict)
    note: str = ""

    def __str__(self) -> str:
        f = self.fact
        s = f"{f.kind} {f.key} {f.payload}: {self.status}"
        if self.cycles is not None:
            s += f" ({self.cycles} cycles)"
        if self.note:
            s += f"; {self.note}"
        if self.counterexample:
            s += "; with " + ", ".join(f"{k}={v:#x}" for k, v in sorted(self.counterexample.items()))
        return s


def fact_term(fact, q: Term) -> Optional[Term]:
    """*fact* as a 1-bit term over the register value *q* (None: not a
    register fact)."""
    if fact.kind == "range":
        lo, hi, step = fact.payload
        signed = lo < 0
        w = max(q.w, lo.bit_length(), hi.bit_length()) + 1
        x = T.resize(q, w, signed)
        cmp = T.sle if signed else T.ule
        c = [cmp(T.const(lo, w), x), cmp(x, T.const(hi, w))]
        if step > 1:
            n = (hi - lo) // step + 1
            if step & (step - 1) == 0:
                k = step.bit_length() - 1
                c.append(T.eq(T.slice_(T.sub(x, T.const(lo, w)), 0, k), T.const(0, k)))
            elif n <= 64:
                c.append(T.lor(*[T.eq(x, T.const(lo + i * step, w)) for i in range(n)]))
        return T.land(*c)
    if fact.kind == "width":
        dw, signed = fact.payload
        if q.w <= dw:
            return T.const(1, 1)
        return T.eq(q, T.resize(T.slice_(q, 0, dw), q.w, signed))
    if fact.kind == "codes":
        return T.lor(*[T.eq(q, T.const(c, q.w)) for c in sorted(set(fact.payload))])
    return None


def _names(nl) -> set:
    return ({n for n, _ in nl.inputs} | {n for n, _ in nl.outputs}
            | {n for n, _ in nl.wires} | {n for n, _ in nl.nets}
            | {r.name for r in nl.regs} | set(nl.reg_shapes) | set(nl.subst))


def _frame(nl, t: int, state: Dict[str, Term], ins: Dict[str, int]):
    """Frame *t*: (map, wire facts, next-state values with reset)."""
    shared = {T.var(n, w): T.var(f"__f{t}.{n}", w) for n, w in ins.items()}
    f, wf = _frame_map(nl, t, "n", state, shared)
    nxt = {}
    for r in nl.regs:
        nx = f(r.next)
        if nl.reset and not r.noreset:
            nx = T.ite(f(T.var(nl.reset, 1)), T.const(r.init, r.w), nx)
        nxt[r.name] = nx
    return f, wf, nxt


def _trace(model, ins, key: str) -> Dict[str, int]:
    """A bounded counterexample as ``<input>@<cycle>`` and ``<key>@<cycle>``."""
    out = {}
    for v, x in (model or {}).items():
        fr, _, n = v.name[3:].partition(".")
        if not v.name.startswith("__f"):
            continue
        if n in ins:
            out[f"{n}@{fr}"] = x
        elif n == f"n.{key}":
            out[f"{key}@{fr}"] = x
    return out


def check_facts(nl, k: int = 8, timeout_s: Optional[float] = None,
                record: bool = True) -> List[FactResult]:
    """Check every fact of *nl* (see the module docstring); one result per
    fact, in ``nl.facts`` order. With *record*, a proved or bounded fact's
    ``status`` is set to ``proved`` / ``bounded``. *timeout_s* is each
    solver check's budget; a check that runs out leaves ``unknown``."""
    regs = {r.name: r for r in nl.regs}
    names = _names(nl)
    eps = {e.name: e for e in nl.ports}
    res: Dict[int, FactResult] = {}
    inv: Dict[int, Term] = {}          # fact index -> invariant over the reg var
    for i, f in enumerate(nl.facts):
        if f.kind == "protocol":
            e = eps.get(f.key)
            miss = ["endpoint"] if e is None else sorted(
                f"{role}={v}" for role, v in e.vars.items() if v not in names)
            res[i] = FactResult(f, "missing" if miss else "present",
                                note=", ".join(miss))
            continue
        r = regs.get(f.key)
        t = fact_term(f, T.var(f.key, r.w)) if r is not None else None
        if t is None:
            res[i] = FactResult(f, "skipped", note="not a register fact"
                                if r is not None or f.kind == "observe" else "no such register")
            continue
        inv[i] = t
    ins = dict(nl.inputs) | dict(nl.nets)
    if nl.reset:
        ins.setdefault(nl.reset, 1)

    # base: each invariant holds of the reset values
    # a register with no reset (Reg.noreset) has no known value at reset
    init = {T.var(r.name, r.w): T.const(r.init, r.w) for r in nl.regs if not r.noreset}
    for i, t in list(inv.items()):
        v = T.substitute(t, init, {})
        if not (v.is_const and v.val == 1):
            res[i] = FactResult(nl.facts[i], "failed", 0,
                                {nl.facts[i].key: regs[nl.facts[i].key].init},
                                "does not hold at reset")
            del inv[i]

    # step: assume all left, prove each; drop failures and retry (Houdini)
    state = {n: T.var(f"__s.{n}", r.w) for n, r in regs.items()}
    _f, wf, nxt = _frame(nl, 0, state, ins)
    cur = {T.var(n, r.w): state[n] for n, r in regs.items()}
    nxm = {T.var(n, r.w): nxt[n] for n, r in regs.items()}
    hyp = dict(inv)
    while hyp:
        s = Session(timeout_s=timeout_s)
        s.add(*wf, *[T.substitute(t, cur, {}) for t in hyp.values()])
        bad = [i for i, t in hyp.items()
               if s.check([T.not_(T.substitute(t, nxm, {}))]).status != UNSAT]
        if not bad:
            break
        for i in bad:
            del hyp[i]
    for i in hyp:
        res[i] = FactResult(nl.facts[i], "proved", note="induction")

    # the rest: bounded, k cycles out of reset
    left = {i: t for i, t in inv.items() if i not in hyp}
    if left:
        s = Session(timeout_s=timeout_s)
        st = {n: T.const(r.init, r.w) for n, r in regs.items()}
        open_ = dict(left)
        for cyc in range(1, k + 1):
            _f, wf, nxt = _frame(nl, cyc - 1, st, ins)
            s.add(*wf)
            st = {}
            for n, r in regs.items():
                v = T.var(f"__f{cyc}.n.{n}", r.w)
                s.add(T.eq(v, nxt[n]))
                st[n] = v
            m = {T.var(n, r.w): st[n] for n, r in regs.items()}
            for i, t in list(open_.items()):
                c = s.check([T.not_(T.substitute(t, m, {}))])
                if c.status == UNSAT:
                    continue
                fct = nl.facts[i]
                if c.status == SAT:
                    cex = _trace(c.model, ins, fct.key)
                    res[i] = FactResult(fct, "failed", cyc, cex,
                                        f"does not hold in cycle {cyc}")
                else:
                    res[i] = FactResult(fct, "unknown", cyc - 1,
                                        note="solver budget ran out")
                del open_[i]
            if not open_:
                break
        for i in open_:
            res[i] = FactResult(nl.facts[i], "bounded", k, note="induction failed")

    out = [res[i] for i in range(len(nl.facts))]
    if record:
        for r in out:
            if r.status in ("proved", "bounded"):
                r.fact.status = r.status
    return out
