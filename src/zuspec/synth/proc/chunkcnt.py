"""Chunked down counters: ``r <= r - 1`` with ``r == 0`` read from flag registers.

A register ``r`` (at least ``MIN_W`` bits, with a reset) whose next value
decrements it (``r - 1`` in any arm) gets one flag register ``z_i`` per
``K``-bit chunk ``c_i = r[K*i +: K]``, holding ``c_i == 0``:

- the decrement becomes ``{.., b_i ? c_i - 1 : c_i, ..}`` with the borrow
  ``b_i = z_0 & .. & z_(i-1)`` read from the flags: K-bit decrements beside
  an AND of flags, no carry chain over ``r``;
- ``r == 0`` (and ``|r``) anywhere becomes ``&z`` (``~&z``);
- ``next(z_i) = (next(r)[chunk i] == 0)``, with the compare pushed through
  the next-value's selections onto its arms, where the arm ``c_i`` is
  ``z_i`` and ``c_i - 1`` is ``c_i == 1``.

The flags hold ``c_i == 0`` at reset (init from r's init) and every cycle
after (their next value is that compare of r's next value), so the rewrite
keeps r's value and every output cycle for cycle. ``r`` stays whole: only
reads that are ``== 0`` move to the flags.

Opt-in: LowerOptions.chunk_counters (from_core fix 13c, fw-hdl-gpform 13.1).
The axi_dma rd_data ``in_left`` (19 bits) decrement and ``in_left != 0``
were its worst paths at 2.5 ns.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional

from . import term as T

K = 4        # chunk width
MIN_W = 8    # narrower counters keep their plain decrement


def _base(x: T.Term, rv: T.Term) -> bool:
    """*x* is ``rv`` or ``rv`` zero-extended."""
    if x is rv:
        return True
    return (x.op == "concat" and len(x.args) == 2 and x.args[1] is rv
            and x.args[0].op == "const" and x.args[0].val == 0)


def _is_dec(t: T.Term, rv: T.Term) -> bool:
    """*t* is ``rv - 1`` (or ``rv + '1``), possibly on rv zero-extended."""
    if t.op == "sub":
        a, b = t.args
        return _base(a, rv) and b.op == "const" and b.val == 1
    if t.op == "add":
        for a, b in (t.args, t.args[::-1]):
            if _base(a, rv) and b.op == "const" and b.val == (1 << t.w) - 1:
                return True
    return False


def _find_decs(t: T.Term, rv: T.Term) -> List[T.Term]:
    out: List[T.Term] = []
    seen = set()
    stack = [t]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        if _is_dec(x, rv):
            out.append(x)
            continue
        stack.extend(x.args)
    return out


class _Counter:
    def __init__(self, reg, taken: set, base: int = 0):
        # base > 0 (split mode): the decrement is of r[base:] (range_split's high
        # part); r[0 +: base] is one more flag chunk, decremented elsewhere
        self.reg = reg
        self.base = base
        self.rv = T.var(reg.name, reg.w)
        self.chunks = ([(0, base)] if base else []) + \
            [(lo, min(K, reg.w - lo)) for lo in range(base, reg.w, K)]
        self.zv = []
        for i in range(len(self.chunks)):
            n = f"{reg.name}_cz{i}"
            while n in taken:
                n += "_"
            taken.add(n)
            self.zv.append(T.var(n, 1))
        self.allz = T.and_(*self.zv)
        hz = self.zv[1:] if base else self.zv
        self.hiz = T.and_(*hz)
        parts = []
        for i, (lo, k) in enumerate(self.chunks[1:] if base else self.chunks):
            c = T.slice_(self.rv, lo, k)
            d = T.sub(c, T.const(1, k))
            parts.append(d if i == 0 else T.ite(T.and_(*hz[:i]), d, c))
        self.dec = T.concat(*reversed(parts))          # MSB first

    def dec_as(self, t: T.Term) -> T.Term:
        """The chunked replacement of the decrement *t* (t.w >= decremented width)."""
        dw = self.reg.w - self.base
        if t.w == dw:
            return self.dec
        hi = t.w - dw                                  # zero-extended: borrow out
        return T.concat(T.ite(self.hiz, T.ones(hi), T.const(0, hi)), self.dec)

    def eq0(self, t: T.Term, memo: Dict[T.Term, T.Term]) -> T.Term:
        """``t == 0`` pushed through t's selections onto its arms."""
        r = memo.get(t)
        if r is not None:
            return r
        if t.op == "ite":
            r = T.ite(t.args[0], self.eq0(t.args[1], memo), self.eq0(t.args[2], memo))
        elif t.op == "concat":
            r = T.and_(*[self.eq0(a, memo) for a in t.args])
        elif t.op == "slice" and t.args[0] is self.rv and (t.val, t.w) in self.chunks:
            r = self.zv[self.chunks.index((t.val, t.w))]
        elif t.op == "sub" and (t.args[1].op == "const" or self.base):
            r = T.eq(t.args[0], t.args[1])             # a - b == 0 <=> a == b
        else:
            r = T.eq(t, T.const(0, t.w))
        memo[t] = r
        return r


def _hi_dec_base(t: T.Term, rv: T.Term) -> int:
    """base when *t* is ``rv[base:] - 1`` (range_split's high-part borrow), else 0."""
    if t.op == "sub" and t.args[1].op == "const" and t.args[1].val == 1:
        a = t.args[0]
        if (a.op == "slice" and a.args[0] is rv and a.val > 0 and a.val + a.w == rv.w):
            return a.val
    return 0


def _find_hi_decs(t: T.Term, rv: T.Term):
    out, seen, stack = [], set(), [t]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        b = _hi_dec_base(x, rv)
        if b:
            out.append((x, b))
            continue
        stack.extend(x.args)
    return out


def chunk_counters(nl, report: Optional[List[str]] = None, split: bool = False):
    """Rewrite *nl*'s down counters in place (LowerOptions.chunk_counters).

    *split* (run after range_split, LowerOptions.chunk_split): counters whose
    next value decrements only their high part ``r[base:] - 1`` (the borrow of
    a split ``r - y``) get flags for ``r[0 +: base] == 0`` and each K-bit chunk
    of the high part; ``r == 0`` / ``r[..] == 0`` reads move to the flags
    (13.3c: axi_dma rd_addr/wr_eng ``left - q_b``)."""
    taken = {r.name for r in nl.regs} | {n for n, _ in nl.wires} | {n for n, _ in nl.outputs}
    cnts: List[_Counter] = []
    m: Dict[T.Term, T.Term] = {}
    for r in nl.regs:
        if r.w < MIN_W or r.noreset:
            continue
        rv = T.var(r.name, r.w)
        if split:
            if any(x.name.startswith(r.name + "_cz") for x in nl.regs):
                continue
            hd = _find_hi_decs(r.next, rv)
            bases = {b for _, b in hd}
            if len(bases) != 1:
                continue
            c = _Counter(r, taken, bases.pop())
            decs = [d for d, _ in hd]
        else:
            decs = _find_decs(r.next, rv)
            if not decs:
                continue
            c = _Counter(r, taken)
        cnts.append(c)
        for d in decs:
            m[d] = c.dec_as(d)
        m[T.eq(rv, T.const(0, r.w))] = c.allz
        m[T.redor(rv)] = T.not_(c.allz)
        if c.base:
            m[T.eq(T.slice_(rv, 0, c.base), T.const(0, c.base))] = c.zv[0]
            m[T.eq(T.slice_(rv, c.base, r.w - c.base), T.const(0, r.w - c.base))] = c.hiz
    if not cnts:
        return nl
    memo: Dict[T.Term, T.Term] = {}
    f = lambda t: T.substitute(t, m, memo)   # noqa: E731
    regs = [dc.replace(r, next=f(r.next)) for r in nl.regs]
    by_name = {r.name: r for r in regs}
    for c in cnts:
        nxt = by_name[c.reg.name].next
        em: Dict[T.Term, T.Term] = {}
        for (lo, k), z in zip(c.chunks, c.zv):
            init = int(((c.reg.init >> lo) & ((1 << k) - 1)) == 0)
            regs.append(type(c.reg)(z.name, 1, init, c.eq0(T.slice_(nxt, lo, k), em),
                                    origin=f"chunk {lo}+:{k} == 0 of {c.reg.name}"))
    nl.regs[:] = regs
    nl.wires[:] = [(n, f(t)) for n, t in nl.wires]
    nl.outputs[:] = [(n, f(t)) for n, t in nl.outputs]
    if report is not None:
        report.append(("split " if split else "") + "chunked counters: " + ", ".join(
            f"{c.reg.name} ({c.reg.w} b, {len(c.zv)} flags)" for c in cnts))
    return nl


def _eq0(t: T.Term, rv: T.Term, nz: T.Term, memo: Dict[T.Term, T.Term]) -> T.Term:
    """``t == 0`` pushed through t's selections; ``rv`` itself reads ``~nz``."""
    r = memo.get(t)
    if r is not None:
        return r
    if t is rv:
        r = T.not_(nz)
    elif t.op == "ite":
        r = T.ite(t.args[0], _eq0(t.args[1], rv, nz, memo), _eq0(t.args[2], rv, nz, memo))
    elif t.op == "concat":
        r = T.and_(*[_eq0(a, rv, nz, memo) for a in t.args])
    elif t.op == "sub" and t.args[0].w == t.args[1].w:
        r = T.eq(t.args[0], t.args[1])                 # a - b == 0 <=> a == b
    else:
        r = T.eq(t, T.const(0, t.w))
    memo[t] = r
    return r


def nz_flags(nl, report: Optional[List[str]] = None):
    """``r == 0`` / ``|r`` reads of a register become one registered flag.

    LowerOptions.nz_flag (from_core fix 16c, fw-hdl-gpform 16.2c). Each
    register ``r`` (at least MIN_W bits, with a reset, its next value
    reading ``r`` itself, i.e. a counter) that is compared with zero gets a
    1-bit register ``r_nz`` holding ``r != 0``: its next value is
    ``next(r) != 0`` with the compare pushed through next(r)'s selections
    (the hold arm ``r`` reads ``r_nz``, ``r - y`` is ``r != y``). Every
    ``r == 0`` / ``|r`` then reads the flag, so the AND of 13s chunk flags
    (or a wide OR) leaves the enable logic and moves to the flag's input.
    Runs before range_split (which would split ``r == 0``); r's own value is unchanged.
    """
    taken = {r.name for r in nl.regs} | {n for n, _ in nl.wires} | {n for n, _ in nl.outputs}
    m: Dict[T.Term, T.Term] = {}
    cand = []
    for r in nl.regs:
        if r.w < MIN_W or r.noreset:
            continue
        rv = T.var(r.name, r.w)
        if rv not in T.leaves(r.next):
            continue
        n = f"{r.name}_nz"
        while n in taken:
            n += "_"
        nz = T.var(n, 1)
        cand.append((r, rv, nz))
        m[T.eq(rv, T.const(0, r.w))] = T.not_(nz)
        m[T.redor(rv)] = nz
    if not cand:
        return nl
    memo: Dict[T.Term, T.Term] = {}
    f = lambda t: T.substitute(t, m, memo)   # noqa: E731
    regs = [dc.replace(r, next=f(r.next)) for r in nl.regs]
    wires = [(n, f(t)) for n, t in nl.wires]
    outputs = [(n, f(t)) for n, t in nl.outputs]
    used = set()
    for t in [r.next for r in regs] + [t for _, t in wires] + [t for _, t in outputs]:
        used |= {x.name for x in T.leaves(t) if x.op == "var"}
    by_name = {r.name: r for r in regs}
    done = []
    for r, rv, nz in cand:
        if nz.name not in used:
            continue
        nxt = by_name[r.name].next
        regs.append(type(r)(nz.name, 1, int(r.init != 0), T.not_(_eq0(nxt, rv, nz, {})),
                            origin=f"{r.name} != 0"))
        done.append(r.name)
    if not done:
        return nl
    nl.regs[:] = regs
    nl.wires[:] = wires
    nl.outputs[:] = outputs
    if report is not None:
        report.append("nz flags: " + ", ".join(done))
    return nl
