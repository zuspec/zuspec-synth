"""Range-split adders: ``x + y`` / ``x - y`` / ``x < y`` with ``y`` known small.

A value-range analysis (upper bounds only) over the netlist's terms finds
operands bounded below ``2^k``; for those, a ``w``-bit add, subtract or
compare with ``w - k >= MIN_HI`` becomes a ``k``-bit operation on the low
bits plus a narrow test on the high part:

- ``x + y``  -> ``{c ? x_hi + 1 : x_hi, lo[k-1:0]}``, ``lo = x_lo + y_lo``
  on ``k+1`` bits, ``c = lo[k]``: the high increment depends on ``x`` only
  (carry-select), so the carry chain is ``k`` bits long;
- ``x - y``  -> the same with a borrow and ``x_hi - 1``;
- ``x < y``  -> ``x_hi == 0 & x_lo < y_lo``; ``y < x`` -> ``x_hi != 0 | y_lo < x_lo``.

Bounds: constants; registers by a fixpoint over their next values (init
included unless the register has no reset: LowerOptions.noreset_unread
gives that only to registers whose reset value is never read, so the
values that matter are the loaded ones); wires through their terms; inputs
unbounded. ``ite(x < y, x, y)`` (min) is bounded by the smaller bound,
``a & b`` by the smaller, ``C - x`` by ``C`` when ``x <= C``, slices and
zero extensions keep the bound, ``+``/``*``/``>>`` follow arithmetic.

Opt-in: LowerOptions.range_split (from_core fix 13a, fw-hdl-gpform 13.2).
axi_dma: ``bq``/``b`` (the burst size, ``<= MAXB``) in ``left - bq``,
``addr + bq`` and ``left < b`` were the worst paths at 2.5 ns after 13c.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional

from . import term as T

MIN_HI = 4      # split only when the high part has at least this many bits
ITER = 6        # register fixpoint rounds before a still-growing bound is dropped
# 13.2 eval: narrowing selections (ite) too put the burst-size chain at 4.20 ns
# (g132b) vs 3.61 (g132a, no narrowing); keep it to register/wire reads
NARROW_OPS = ("var",)


def _cheap_hi(x: T.Term) -> bool:
    """x's high bits are register/input bits (a read, a slice, a zero-extension),
    not the end of a carry chain: ``x < y`` only splits then (13.2: splitting
    ``(0x1000 - a) < b`` needs the subtract's full borrow chain for x_hi)."""
    while x.op == "slice":
        x = x.args[0]
    if x.op == "concat":
        return all(_cheap_hi(p) or p.op == "const" for p in x.args)
    return x.op in ("var", "const")


def _full(w: int) -> int:
    return (1 << w) - 1


class Ranges:
    """Upper bounds of terms over the netlist's registers and wires."""

    def __init__(self, nl):
        self.wires = {n: t for n, t in nl.wires}
        self.env: Dict[str, int] = {}
        regs = list(nl.regs)
        for r in regs:
            self.env[r.name] = 0 if r.noreset else r.init
        rounds = 0
        while True:
            self._memo: Dict[T.Term, int] = {}
            self._wmemo: Dict[str, int] = {}
            moved = []
            new = {}
            for r in regs:
                v = max(self.env[r.name], min(self.ub(r.next), _full(r.w)))
                new[r.name] = v
                if v != self.env[r.name]:
                    moved.append(r)
            if not moved:
                break
            rounds += 1
            self.env.update(new)
            if rounds >= ITER:          # still growing: widen what moved (terminates)
                for r in moved:
                    self.env[r.name] = _full(r.w)
        self._memo = {}
        self._wmemo = {}

    def ub(self, t: T.Term) -> int:
        r = self._memo.get(t)
        if r is None:
            r = min(self._ub(t), _full(t.w))
            self._memo[t] = r
        return r

    def _ub(self, t: T.Term) -> int:
        op, a = t.op, t.args
        if op == "const":
            return t.val
        if op == "var":
            if t.name in self.env:
                return self.env[t.name]
            if t.name in self.wires:
                v = self._wmemo.get(t.name)
                if v is None:
                    self._wmemo[t.name] = _full(t.w)          # cycle guard
                    v = self.ub(self.wires[t.name])
                    self._wmemo[t.name] = v
                return v
            return _full(t.w)
        if op == "slice":
            u = self.ub(a[0])
            return u if t.val == 0 else u >> t.val
        if op == "concat":
            u = 0
            for x in a:                                       # MSB first
                u = (u << x.w) + self.ub(x)
            return u
        if op == "and":
            return min(self.ub(x) for x in a)
        if op in ("or", "xor"):
            return _full(max(self.ub(x) for x in a).bit_length())
        if op == "add":
            return sum(self.ub(x) for x in a)
        if op == "mul":
            return self.ub(a[0]) * self.ub(a[1])
        if op == "sub":
            if a[0].op == "const" and self.ub(a[1]) <= a[0].val:
                return a[0].val
            return _full(t.w)
        if op == "lshr" and a[1].op == "const":
            return self.ub(a[0]) >> a[1].val
        if op == "ite":
            # min/max: ite(p < q, p, q); ite pushes through concats, so the
            # arms are often slices: under p < q, p[lo +: k] <= ub(q) >> lo;
            # under q <= p, q[lo +: k] <= ub(p) >> lo
            c, x, y = a
            ux, uy = self.ub(x), self.ub(y)
            if c.op == "ult":
                p, q = c.args
                lo = _slice_at(x, p)
                if lo is not None:
                    ux = min(ux, self.ub(q) >> lo)
                lo = _slice_at(y, q)
                if lo is not None:
                    uy = min(uy, self.ub(p) >> lo)
            return max(ux, uy)
        return _full(t.w)


def _slice_at(arm: T.Term, p: T.Term) -> Optional[int]:
    """lo when *arm* is ``p[lo +: arm.w]`` (p itself: 0), else None."""
    if arm is p:
        return 0
    if arm.w > p.w:
        return None
    if arm.op == "slice" and arm.args[0] is p:
        return arm.val
    for lo in range(p.w - arm.w + 1):
        if T.slice_(p, lo, arm.w) is arm:
            return lo
    return None


def _lo(t: T.Term, k: int) -> T.Term:
    return T.slice_(t, 0, k)


def _hi(t: T.Term, k: int) -> T.Term:
    return T.slice_(t, k, t.w - k)


class _Split:
    def __init__(self, rg: Ranges):
        self.rg = rg
        self.memo: Dict[T.Term, T.Term] = {}
        self.count = {"add": 0, "sub": 0, "ult": 0, "narrow": 0}
        self.zsplit: Dict[T.Term, int] = {}   # x -> k of an x_hi == 0 test made by a ult split

    def _small(self, y: T.Term, w: int) -> int:
        """k when *y* (not a constant) is below 2^k with w - k >= MIN_HI, else 0."""
        if y.op == "const":
            return 0
        k = max(1, self.rg.ub(y).bit_length())
        return k if w - k >= MIN_HI else 0

    def rw(self, t: T.Term) -> T.Term:
        r = self.memo.get(t)
        if r is not None:
            return r
        if not t.args:
            r = t
        else:
            args = [self.rw(x) for x in t.args]
            r = self._split(t, args)
            if r is None:
                r = T.rebuild(t, args) if any(x is not y for x, y in zip(args, t.args)) else t
        if t.op in NARROW_OPS and t.w > 1:
            # narrow: a selection / register bounded below 2^k reads as its
            # low k bits zero-extended, so the high bits are constants
            k = self.rg.ub(t).bit_length()
            if k < t.w:
                r = T.zext(T.slice_(r, 0, k), t.w) if k else T.const(0, t.w)
                self.count["narrow"] += 1
        self.memo[t] = r
        return r

    def _split(self, t: T.Term, args: List[T.Term]) -> Optional[T.Term]:
        op, w = t.op, (t.args[0].w if t.args else t.w)
        if op == "add":
            for i in (1, 0):
                k = self._small(t.args[i], w)
                if k and self.rg.ub(t.args[1 - i]).bit_length() > k:
                    x, y = args[1 - i], args[i]
                    lo = T.add(T.zext(_lo(x, k), k + 1), T.zext(_lo(y, k), k + 1))
                    xh = _hi(x, k)
                    hi = T.ite(T.slice_(lo, k, 1), T.add(xh, T.const(1, xh.w)), xh)
                    self.count["add"] += 1
                    return T.concat(hi, _lo(lo, k))
            return None
        if op == "sub":
            k = self._small(t.args[1], w)
            if k:
                x, y = args
                lo = T.sub(T.zext(_lo(x, k), k + 1), T.zext(_lo(y, k), k + 1))
                xh = _hi(x, k)
                hi = T.ite(T.slice_(lo, k, 1), T.sub(xh, T.const(1, xh.w)), xh)
                self.count["sub"] += 1
                return T.concat(hi, _lo(lo, k))
            return None
        if op == "ult":
            x, y = args
            d = _unzext(x)
            if (y.op == "const" and d.op == "sub" and d.args[0].op == "const"
                    and self.rg.ub(d.args[1]) <= d.args[0].val):
                # C - v < K  <=>  v > C - K  (v <= C: no wrap): drops the subtract
                c0 = d.args[0].val
                self.count["csub"] = self.count.get("csub", 0) + 1
                if y.val > c0:
                    return T.ONE
                return T.ult(T.const(c0 - y.val, d.w), d.args[1])
            k = self._small(t.args[1], w)
            if k and _cheap_hi(t.args[0]):                    # x < y, y small
                self.count["ult"] += 1
                self.zsplit.setdefault(x, k)
                return T.and_(T.eq(_hi(x, k), T.const(0, w - k)), T.ult(_lo(x, k), _lo(y, k)))
            k = self._small(t.args[0], w)
            if k and _cheap_hi(t.args[1]):                    # x < y, x small
                self.count["ult"] += 1
                self.zsplit.setdefault(y, k)
                return T.or_(T.ne(_hi(y, k), T.const(0, w - k)), T.ult(_lo(x, k), _lo(y, k)))
        return None


def _walk(roots, seen=None):
    """Every subterm of *roots* once (iterative)."""
    seen = set() if seen is None else seen
    st = list(roots)
    while st:
        t = st.pop()
        if t in seen:
            continue
        seen.add(t)
        st.extend(t.args)
    return seen


def _min_chains(terms):
    """``z < min(l, K)`` compares: ``ult(z, ite(ult(l, K), l, K))``."""
    out = []
    for t in terms:
        if t.op != "ult":
            continue
        z, m = t.args
        if m.op == "ite" and m.args[0].op == "ult":
            l, k = m.args[0].args
            if m.args[1] is l and m.args[2] is k and z is not l:
                out.append((t, z, m, l, k))
    return out


def _unzext(t: T.Term) -> T.Term:
    while t.op == "concat" and len(t.args) == 2 and t.args[0].op == "const" and t.args[0].val == 0:
        t = t.args[1]
    return t


def reassoc_min(nl, rg: "Ranges", count: Dict[str, int]):
    """``min(min(l, K), z)`` -> ``min(l, min(K, z))`` (values equal): ``l`` then
    meets one compare against a value of ``z``/``K`` only, and everything
    computed from the result is Shannon-expanded on that compare (``(b - 1) >> s``
    -> ``s ? f(l) : f(min(K, z))``), so ``l`` reaches a register through one
    compare and one mux.  13.2: axi_dma burst size ``min(min(left, MAXB), to4k)``."""
    roots = [r.next for r in nl.regs] + [t for _, t in nl.wires] + [t for _, t in nl.outputs]
    every = _walk(roots)
    m: Dict[T.Term, T.Term] = {}
    late = []
    for c10, z, mn, l, k in _min_chains(every):
        if rg.ub(k).bit_length() + MIN_HI > l.w:
            continue                                   # K not small: nothing gained
        old = T.ite(c10, z, mn)
        cz = T.ult(z, k)
        s = T.ult(l, T.ite(cz, z, k))
        new = T.ite(s, l, T.ite(cz, z, k))
        hit = 0
        for lo in range(old.w):
            for w in range(1, old.w - lo + 1):
                o = T.slice_(old, lo, w)
                if o.op != "const" and o in every and c10 in _walk([o]):
                    m[o] = T.slice_(new, lo, w)
                    hit += 1
        if hit:
            late.append(s)
            count["min"] = count.get("min", 0) + 1
    if not m:
        return
    sub = lambda t: T.substitute(t, m)               # noqa: E731
    nl.regs[:] = [dc.replace(r, next=sub(r.next)) for r in nl.regs]
    nl.wires[:] = [(n, sub(t)) for n, t in nl.wires]
    nl.outputs[:] = [(n, sub(t)) for n, t in nl.outputs]

    def shannon(t):
        for s in late:
            if t is not s and t.w > 0 and s in _walk([t]):
                hi = T.substitute(t, {s: T.ONE})
                lo = T.substitute(t, {s: T.ZERO})
                if hi is not lo:
                    count["shannon"] = count.get("shannon", 0) + 1
                    t = T.ite(s, hi, lo)
        return t
    nl.regs[:] = [dc.replace(r, next=shannon(r.next)) for r in nl.regs]
    nl.outputs[:] = [(n, shannon(t)) for n, t in nl.outputs]


def range_split(nl, report: Optional[List[str]] = None):
    """Rewrite *nl*'s adds/subtracts/compares with a small operand in place
    (LowerOptions.range_split)."""
    rg = Ranges(nl)
    pre: Dict[str, int] = {}
    reassoc_min(nl, rg, pre)
    sp = _Split(rg)         # register bounds of the unchanged values (reassoc keeps values)
    sp.count.update(pre)
    nl.regs[:] = [dc.replace(r, next=sp.rw(r.next)) for r in nl.regs]
    nl.wires[:] = [(n, sp.rw(t)) for n, t in nl.wires]
    nl.outputs[:] = [(n, sp.rw(t)) for n, t in nl.outputs]
    # x == 0 next to a split x < y: share its x_hi == 0 (13.2e: wr_eng's left != 0
    # guard and left_hi == 0 became one serial OR chain)
    zm = {T.eq(x, T.const(0, x.w)): T.and_(T.eq(_hi(x, k), T.const(0, x.w - k)),
                                            T.eq(_lo(x, k), T.const(0, k)))
          for x, k in sp.zsplit.items()}
    used = _walk([r.next for r in nl.regs] + [t for _, t in nl.wires] + [t for _, t in nl.outputs])
    zm = {a: b for a, b in zm.items() if a in used and a is not b}
    if zm:
        sp.count["zero"] = len(zm)
        nl.regs[:] = [dc.replace(r, next=T.substitute(r.next, zm)) for r in nl.regs]
        nl.wires[:] = [(n, T.substitute(t, zm)) for n, t in nl.wires]
        nl.outputs[:] = [(n, T.substitute(t, zm)) for n, t in nl.outputs]
    if report is not None and any(sp.count.values()):
        small = sorted(f"{n}<={v}" for n, v in sp.rg.env.items()
                       if 0 < v.bit_length() and v.bit_length() + MIN_HI <=
                       next(r.w for r in nl.regs if r.name == n))
        report.append("range split: " + ", ".join(f"{v} {k}" for k, v in sp.count.items() if v)
                      + (" (bounded regs: " + ", ".join(small) + ")" if small else ""))
    return nl
