"""Shared analyses over hash-consed terms, for the optimizer's passes.

Each analysis maps a :class:`~zuspec.synth.proc.term.Term` to a fact about
every value it can take, computed bottom-up and cached per term (terms are
hash-consed, so the term object is its id). A term's fact depends only on
the term and on what is known about its ``var`` leaves; those *seeds* come
from the netlist's Z1b facts (``range`` and ``codes`` on registers), so the
cache stays valid until the facts change.

- :class:`KnownBits`: ternary bits, ``(k, v)``: bit ``i`` is known when
  ``k`` has it set, and is then ``v``'s bit ``i`` (``v & ~k == 0``).
- :class:`Intervals`: an unsigned range ``(lo, hi)``.
- :class:`Union`: both at once, each refining the other at every node.
- :class:`BitCount`: the number of significant (unsigned) bits, from
  :class:`Union`.

The :class:`AnalysisManager` (``Context.analyses``) holds one of each,
built on first use. After a pass that changed the netlist the pass manager
invalidates every analysis the pass does not list in ``Pass.preserves``.

All of this is local rules in Python: no solver.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, Optional, Sequence, Tuple

from ..proc import term as T

KB = Tuple[int, int]          # (known mask, values)
IV = Tuple[int, int]          # (lo, hi), unsigned

TRUST = ("assumed", "proved")


def _m(w: int) -> int:
    return (1 << w) - 1


# ---------------------------------------------------------------- known bits
def kb_top(w: int) -> KB:
    return (0, 0)


def kb_const(v: int, w: int) -> KB:
    return (_m(w), v & _m(w))


def kb_min(x: KB) -> int:
    return x[1]


def kb_max(x: KB, w: int) -> int:
    return x[1] | (~x[0] & _m(w))


def kb_meet(a: KB, b: KB) -> KB:
    """What two possibilities have in common (the join of the lattice)."""
    k = a[0] & b[0] & ~(a[1] ^ b[1])
    return (k, a[1] & k)


def _kb_add(a: KB, b: KB, w: int, carry: int) -> KB:
    m = _m(w)
    # LLVM's KnownBits::computeForAddCarry
    sum_zero = (kb_max(a, w) + kb_max(b, w) + carry)
    sum_one = a[1] + b[1] + carry
    a0, b0 = a[0] & ~a[1], b[0] & ~b[1]
    a1, b1 = a[1], b[1]
    carry_zero = ~(sum_zero ^ a0 ^ b0)
    carry_one = sum_one ^ a1 ^ b1
    known = a[0] & b[0] & (carry_zero | carry_one) & m
    return (known, sum_one & known)


def _kb_shift(op: str, a: KB, n: KB, w: int, nw: int) -> KB:
    """Meet of the shift over every amount consistent with ``n``."""
    out = None
    nmax = kb_max(n, nw)
    for k in range(0, min(w, nmax) + 1):
        if (k & n[0]) != n[1]:
            continue
        if k == w:
            break
        out = _meet_opt(out, _kb_shift_k(op, a, k, w))
    if nmax >= w:                        # some amount >= w is possible
        out = _meet_opt(out, _kb_shift_k(op, a, w, w))
    return out if out is not None else kb_top(w)


def _meet_opt(o: Optional[KB], x: KB) -> KB:
    return x if o is None else kb_meet(o, x)


def _kb_shift_k(op: str, a: KB, k: int, w: int) -> KB:
    m = _m(w)
    if op == "shl":
        if k >= w:
            return (m, 0)
        return (((a[0] << k) | _m(k)) & m, (a[1] << k) & m)
    if op == "lshr":
        if k >= w:
            return (m, 0)
        return ((a[0] >> k) | (m & ~(m >> k)), a[1] >> k)
    # ashr
    k = min(k, w - 1)
    sb = 1 << (w - 1)
    hi = m & ~(m >> k)
    if a[0] & sb:
        return ((a[0] >> k) | hi, (a[1] >> k) | (hi if a[1] & sb else 0))
    return ((a[0] >> k) & ~hi, (a[1] >> k) & ~hi)


def _smin_max_kb(x: KB, w: int) -> Tuple[int, int]:
    sb = 1 << (w - 1)
    lo, hi = kb_min(x), kb_max(x, w)
    if not (x[0] & sb):                  # sign unknown
        return ((lo | sb) - (1 << w), hi & ~sb)
    return (_sx(lo, w), _sx(hi, w))


def _sx(v: int, w: int) -> int:
    return v - (1 << w) if v >> (w - 1) & 1 else v


def kb_transfer(t: T.Term, a: Sequence[KB], seed: Callable[[T.Term], Optional[KB]]) -> KB:
    op, w, m = t.op, t.w, _m(t.w)
    if op == "const":
        return kb_const(t.val, w)
    if op == "var":
        return seed(t) or kb_top(w)
    if op == "slice":
        lo = t.val
        return ((a[0][0] >> lo) & m, (a[0][1] >> lo) & m)
    if op == "concat":
        k = v = 0
        for x, s in zip(a, t.args):
            k, v = (k << s.w) | x[0], (v << s.w) | x[1]
        return (k, v)
    if op == "not":
        return (a[0][0], ~a[0][1] & a[0][0])
    if op == "and":
        z = 0
        one = m
        for x in a:
            z |= x[0] & ~x[1]
            one &= x[1]
        return ((z | one) & m, one)
    if op == "or":
        z = m
        one = 0
        for x in a:
            z &= x[0] & ~x[1]
            one |= x[1]
        return ((z | one) & m, one)
    if op == "xor":
        k, v = m, 0
        for x in a:
            k &= x[0]
            v ^= x[1]
        return (k, v & k)
    if op == "add":
        r = a[0]
        for x in a[1:]:
            r = _kb_add(r, x, w, 0)
        return r
    if op == "sub":
        nb = (a[1][0], ~a[1][1] & a[1][0])
        return _kb_add(a[0], nb, w, 1)
    if op == "mul":
        tz = 0
        for x in a:
            tz += _known_tz(x, w)
        tz = min(tz, w)
        if all(x[0] == m for x in a):
            v = 1
            for x in a:
                v *= x[1]
            return kb_const(v, w)
        return (_m(tz), 0)
    if op == "eq":
        x, y = a
        both = x[0] & y[0]
        if both & (x[1] ^ y[1]):
            return (1, 0)
        sw = t.args[0].w
        if both == _m(sw):
            return (1, 1)
        return (0, 0)
    if op in ("ult", "slt"):
        x, y = a
        sw = t.args[0].w
        if op == "ult":
            xl, xh, yl, yh = kb_min(x), kb_max(x, sw), kb_min(y), kb_max(y, sw)
        else:
            xl, xh = _smin_max_kb(x, sw)
            yl, yh = _smin_max_kb(y, sw)
        if xh < yl:
            return (1, 1)
        if xl >= yh:
            return (1, 0)
        return (0, 0)
    if op == "ite":
        c, x, y = a
        if c[0] & 1:
            return x if c[1] & 1 else y
        return kb_meet(x, y)
    if op in ("shl", "lshr", "ashr"):
        return _kb_shift(op, a[0], a[1], w, t.args[1].w)
    if op == "redor":
        x, sw = a[0], t.args[0].w
        if x[1]:
            return (1, 1)
        return (1, 0) if x[0] == _m(sw) else (0, 0)
    if op == "redand":
        x, sw = a[0], t.args[0].w
        if x[0] & ~x[1] & _m(sw):
            return (1, 0)
        return (1, 1) if x[1] == _m(sw) else (0, 0)
    if op == "redxor":
        x, sw = a[0], t.args[0].w
        if x[0] == _m(sw):
            return (1, bin(x[1]).count("1") & 1)
        return (0, 0)
    return kb_top(w)                     # aread, awrite


def _known_tz(x: KB, w: int) -> int:
    z = x[0] & ~x[1]
    n = 0
    while n < w and z >> n & 1:
        n += 1
    return n


# ---------------------------------------------------------------- intervals
def iv_top(w: int) -> IV:
    return (0, _m(w))


def iv_hull(a: IV, b: IV) -> IV:
    return (min(a[0], b[0]), max(a[1], b[1]))


def _wrap(lo: int, hi: int, w: int) -> IV:
    """``[lo, hi]`` (exact integers) taken mod 2**w: exact if no wrap
    point falls inside, else everything."""
    if (lo >> w) == (hi >> w):
        return (lo & _m(w), hi & _m(w))
    return iv_top(w)


def _signed_iv(x: IV, w: int) -> IV:
    half = 1 << (w - 1)
    if x[1] < half:
        return x
    if x[0] >= half:
        return (x[0] - (1 << w), x[1] - (1 << w))
    return (-half, half - 1)


def iv_transfer(t: T.Term, a: Sequence[IV], seed: Callable[[T.Term], Optional[IV]]) -> IV:
    op, w, m = t.op, t.w, _m(t.w)
    if op == "const":
        return (t.val, t.val)
    if op == "var":
        return seed(t) or iv_top(w)
    if op == "slice":
        lo = t.val
        x, y = a[0][0] >> lo, a[0][1] >> lo
        if y - x <= m and (x & m) <= (y & m):
            return (x & m, y & m)
        return iv_top(w)
    if op == "concat":
        lo = hi = 0
        for x, s in zip(a, t.args):
            lo, hi = (lo << s.w) | x[0], (hi << s.w) | x[1]
        return (lo, hi)
    if op == "not":
        return (m - a[0][1], m - a[0][0])
    if op == "and":
        return (0, min(x[1] for x in a))
    if op == "or":
        bl = max(x[1].bit_length() for x in a)
        return (max(x[0] for x in a), min(m, _m(bl)))
    if op == "xor":
        bl = max(x[1].bit_length() for x in a)
        return (0, min(m, _m(bl)))
    if op == "add":
        return _wrap(sum(x[0] for x in a), sum(x[1] for x in a), w)
    if op == "sub":
        return _wrap(a[0][0] - a[1][1], a[0][1] - a[1][0], w)
    if op == "mul":
        lo = hi = 1
        for x in a:
            lo, hi = lo * x[0], hi * x[1]
        return _wrap(lo, hi, w)
    if op == "eq":
        x, y = a
        if x[1] < y[0] or y[1] < x[0]:
            return (0, 0)
        if x[0] == x[1] == y[0] == y[1]:
            return (1, 1)
        return (0, 1)
    if op in ("ult", "slt"):
        x, y = a
        if op == "slt":
            sw = t.args[0].w
            x, y = _signed_iv(x, sw), _signed_iv(y, sw)
        if x[1] < y[0]:
            return (1, 1)
        if x[0] >= y[1]:
            return (0, 0)
        return (0, 1)
    if op == "ite":
        c, x, y = a
        if c[0] == 1:
            return x
        if c[1] == 0:
            return y
        return iv_hull(x, y)
    if op == "lshr":
        x, n = a
        return (x[0] >> n[1] if n[1] < w else 0, x[1] >> n[0] if n[0] < w else 0)
    if op == "shl":
        x, n = a
        if n[1] < w and (x[1] << n[1]) <= m:
            return (x[0] << n[0], x[1] << n[1])
        return iv_top(w)
    if op == "ashr":
        x, n = a
        if x[1] < (1 << (w - 1)):
            return (x[0] >> n[1] if n[1] < w else 0, x[1] >> n[0] if n[0] < w else 0)
        return iv_top(w)
    if op == "redor":
        if a[0][0] > 0:
            return (1, 1)
        return (0, 0) if a[0][1] == 0 else (0, 1)
    if op == "redand":
        sm = _m(t.args[0].w)
        if a[0][0] == sm:
            return (1, 1)
        return (0, 0) if a[0][1] < sm else (0, 1)
    return iv_top(w)                     # redxor, aread, awrite


# ---------------------------------------------------------- reduced product
def refine(kb: KB, iv: IV, w: int) -> Tuple[KB, IV]:
    """Tighten each by the other: the bits above where ``lo`` and ``hi``
    first differ are known; the range lies within the known bits' min/max.
    If the two contradict (no value fits) both are returned unchanged."""
    lo, hi = max(iv[0], kb_min(kb)), min(iv[1], kb_max(kb, w))
    if lo > hi:
        return kb, iv
    d = (lo ^ hi).bit_length()
    pk = _m(w) & ~_m(d)
    k = kb[0] | pk
    v = kb[1] | (lo & pk)
    return (k, v), (lo, hi)


# ---------------------------------------------------------------- analyses
class Analysis:
    """A fact per term, computed bottom-up and cached per term.
    Subclasses give ``transfer(t, arg_facts)``; ``var`` leaves read
    ``seed(t)`` (None: nothing known)."""
    name = "analysis"

    def __init__(self, seeds: Optional[Dict[str, object]] = None):
        self.seeds: Dict[str, object] = dict(seeds or {})
        self.cache: Dict[T.Term, object] = {}

    def seed(self, t: T.Term):
        return self.seeds.get(t.name)

    def transfer(self, t: T.Term, a: Sequence[object]):
        raise NotImplementedError

    def invalidate(self, seeds: Optional[Dict[str, object]] = None) -> None:
        self.cache.clear()
        if seeds is not None:
            self.seeds = dict(seeds)

    def get(self, t: T.Term):
        c = self.cache
        r = c.get(t)
        if r is not None:
            return r
        stack = [(t, False)]             # iterative: deep terms
        while stack:
            u, done = stack.pop()
            if u in c:
                continue
            if done:
                c[u] = self.transfer(u, [c[x] for x in u.args])
                continue
            stack.append((u, True))
            for x in u.args:
                if x not in c:
                    stack.append((x, False))
        return c[t]


class KnownBits(Analysis):
    name = "known_bits"

    def transfer(self, t, a):
        return kb_transfer(t, a, self.seed)


class Intervals(Analysis):
    name = "intervals"

    def transfer(self, t, a):
        return iv_transfer(t, a, self.seed)


class Union(Analysis):
    """``(KB, IV)`` per term, each refined by the other at every node.
    Seeds are ``(KB or None, IV or None)``."""
    name = "union"

    def transfer(self, t, a):
        s = self.seeds.get(t.name) if t.op == "var" else None
        kb = kb_transfer(t, [x[0] for x in a], lambda _v: s and s[0])
        iv = iv_transfer(t, [x[1] for x in a], lambda _v: s and s[1])
        return refine(kb, iv, t.w)

    def known_bits(self, t: T.Term) -> KB:
        return self.get(t)[0]

    def interval(self, t: T.Term) -> IV:
        return self.get(t)[1]


class BitCount:
    """Significant bits of a term's unsigned value: every value fits in
    this many low bits (the rest are zero). From :class:`Union`."""
    name = "bit_count"

    def __init__(self, union: Union):
        self.union = union

    def get(self, t: T.Term) -> int:
        kb, iv = self.union.get(t)
        return min(iv[1], kb_max(kb, t.w)).bit_length()

    def invalidate(self, seeds=None) -> None:
        pass                              # derived; the union is invalidated


# ---------------------------------------------------------------- seeds
def seeds_from_facts(nl, trust: Iterable[str] = TRUST) -> Dict[str, Tuple[Optional[KB], Optional[IV]]]:
    """Per register var name, ``(KB, IV)`` from the netlist's ``range``
    and ``codes`` facts whose status is in *trust*."""
    widths = {r.name: _reg_width(r) for r in getattr(nl, "regs", ())}
    widths.update({n: w for n, (w, _r) in getattr(nl, "reg_shapes", {}).items()})
    out: Dict[str, Tuple[Optional[KB], Optional[IV]]] = {}
    trust = set(trust)
    for f in getattr(nl, "facts", ()):
        if f.status not in trust or f.key not in widths:
            continue
        w = widths[f.key]
        s = fact_seed(f.kind, f.payload, w)
        if s is None:
            continue
        if f.key in out:                 # two facts: both hold
            (k0, i0), (k1, i1) = out[f.key], s
            k = (k0[0] | k1[0], k0[1] | k1[1])
            i = (max(i0[0], i1[0]), min(i0[1], i1[1]))
            s = refine(k, i, w) if i[0] <= i[1] else out[f.key]
        out[f.key] = s
    return out


def _reg_width(r) -> int:
    for a in ("w", "width"):
        if hasattr(r, a):
            return getattr(r, a)
    return r.q.w


def fact_seed(kind: str, payload, w: int) -> Optional[Tuple[KB, IV]]:
    m = _m(w)
    if kind == "range":
        lo, hi, step = payload
        lo, hi = max(0, min(lo, hi)), min(m, max(lo, hi))
        if lo > hi or max(payload[0], payload[1]) > m or min(payload[0], payload[1]) < 0:
            return None
        kb = kb_top(w)
        st = abs(step) if step else 0
        if st and st & (st - 1) == 0:     # power of two: low bits fixed
            s = st.bit_length() - 1
            first = payload[0]
            kb = (_m(s), first & _m(s))
        return refine(kb, (lo, hi), w)
    if kind == "codes":
        codes = [c & m for c in payload if isinstance(c, int)]
        if not codes or len(codes) != len(payload):
            return None
        k, v = m, codes[0]
        for c in codes[1:]:
            k &= ~(c ^ v)
        return refine((k, v & k), (min(codes), max(codes)), w)
    return None


# ---------------------------------------------------------------- manager
class AnalysisManager:
    """One of each analysis for a netlist, built on first use and seeded
    from its facts. ``invalidate(keep)`` drops every cache not named in
    *keep* and re-reads the facts."""

    def __init__(self, nl=None, trust: Iterable[str] = TRUST):
        self.nl = nl
        self.trust = tuple(trust)
        self._seeds: Optional[Dict[str, Tuple]] = None
        self._a: Dict[str, object] = {}
        self.invalidations = 0

    def seeds(self) -> Dict[str, Tuple]:
        if self._seeds is None:
            self._seeds = seeds_from_facts(self.nl, self.trust) if self.nl is not None else {}
        return self._seeds

    def _make(self, name: str):
        s = self.seeds()
        if name == KnownBits.name:
            return KnownBits({k: v[0] for k, v in s.items()})
        if name == Intervals.name:
            return Intervals({k: v[1] for k, v in s.items()})
        if name == Union.name:
            return Union(s)
        if name == BitCount.name:
            return BitCount(self.get(Union.name))
        raise KeyError(name)

    def get(self, name: str):
        a = self._a.get(name)
        if a is None:
            a = self._a[name] = self._make(name)
        return a

    @property
    def known_bits(self) -> KnownBits:
        return self.get(KnownBits.name)

    @property
    def intervals(self) -> Intervals:
        return self.get(Intervals.name)

    @property
    def union(self) -> Union:
        return self.get(Union.name)

    @property
    def bit_count(self) -> BitCount:
        return self.get(BitCount.name)

    def invalidate(self, keep: Iterable[str] = ()) -> None:
        keep = set(keep)
        self.invalidations += 1
        self._seeds = None
        for n in list(self._a):
            if n not in keep:
                del self._a[n]
        if BitCount.name in self._a and Union.name not in self._a:
            del self._a[BitCount.name]
