"""Seeded random ``Term`` DAGs over every op and width (plan A0b).

``gen_term(rng, width, depth, inputs)`` builds a term of *width* bits whose
leaves are variables from *inputs* (a list it extends with new ``var``s as
needed) and constants. Subterms are shared through a per-call pool, so the
result is a DAG, not a tree. All construction goes through the Term
library's builders (``T.add``, ``T.slice_``, ...), so their local
simplifications are exercised too.
"""
from typing import Dict, List, Optional

from zuspec.synth.proc import term as T

# every core op the Term library builds (``T._mk`` op names)
CORE_OPS = frozenset([
    "const", "var", "slice", "concat", "not", "and", "or", "xor", "ite",
    "redor", "redand", "redxor", "eq", "ult", "slt", "add", "sub", "mul",
    "shl", "lshr", "ashr", "aread", "awrite",
])

WIDTHS = [1, 2, 3, 7, 8, 16, 33, 56, 64, 65]
MAX_W = 130         # cap on intermediate widths (slice sources, arrays)


def rand_value(rng, w: int) -> int:
    """A value of *w* bits, biased toward edge values."""
    return rng.choice([0, 1, (1 << w) - 1, 1 << (w - 1), rng.getrandbits(w)])


class TermGen:
    """One generator state: the inputs and the pool of built subterms."""

    def __init__(self, rng, inputs: Optional[List[T.Term]] = None, p_reuse: float = 0.25):
        self.rng = rng
        self.inputs = inputs if inputs is not None else []
        self.pool: Dict[int, List[T.Term]] = {}
        self.p_reuse = p_reuse

    # -- leaves
    def var(self, w: int) -> T.Term:
        same = [v for v in self.inputs if v.w == w]
        if same and self.rng.random() < 0.7:
            return self.rng.choice(same)
        v = T.var(f"i{len(self.inputs)}", w)
        self.inputs.append(v)
        return v

    def leaf(self, w: int) -> T.Term:
        if self.rng.random() < 0.25:
            return T.const(rand_value(self.rng, w), w)
        return self.var(w)

    # -- interior
    def term(self, w: int, depth: int) -> T.Term:
        rng = self.rng
        if depth <= 0:
            return self.leaf(w)
        if self.pool.get(w) and rng.random() < self.p_reuse:
            return rng.choice(self.pool[w])
        kinds = ["bitwise", "not", "arith", "neg", "shift", "ite", "leaf"]
        if w < MAX_W:
            kinds.append("slice")
        if w >= 2:
            kinds += ["concat", "ext"]
        if w * 2 <= MAX_W:
            kinds.append("array")
        if w >= 2:
            kinds.append("store")
        if w == 1:
            kinds += ["cmp", "cmp", "red", "red", "logic"]
        t = getattr(self, "_" + rng.choice(kinds))(w, depth - 1)
        assert t.w == w, f"{t.op}: {t.w} != {w}"
        self.pool.setdefault(w, []).append(t)
        return t

    def _leaf(self, w, d):
        return self.leaf(w)

    def _bitwise(self, w, d):
        f = self.rng.choice([T.and_, T.or_, T.xor])
        return f(*[self.term(w, d) for _ in range(self.rng.choice([2, 2, 3]))])

    def _not(self, w, d):
        return T.not_(self.term(w, d))

    def _arith(self, w, d):
        f = self.rng.choice([T.add, T.sub, T.mul])
        return f(self.term(w, d), self.term(w, d))

    def _neg(self, w, d):
        return T.neg(self.term(w, d))

    def _shift(self, w, d):
        f = self.rng.choice([T.shl, T.lshr, T.ashr])
        nw = self.rng.randint(1, 7)
        n = self.term(nw, d) if self.rng.random() < 0.7 else T.const(
            self.rng.randrange(min(1 << nw, w + 2)), nw)
        return f(self.term(w, d), n)

    def _ite(self, w, d):
        return T.ite(self.term(1, d), self.term(w, d), self.term(w, d))

    def _slice(self, w, d):
        sw = self.rng.randint(w + 1, min(MAX_W, w + 40))
        lo = self.rng.randint(0, sw - w)
        return T.slice_(self.term(sw, d), lo, w)

    def _concat(self, w, d):
        k = self.rng.randint(1, w - 1)
        return T.concat(self.term(w - k, d), self.term(k, d))

    def _ext(self, w, d):
        sw = self.rng.randint(1, w - 1)
        f = self.rng.choice([T.zext, T.sext])
        return f(self.term(sw, d), w)

    def _array(self, w, d):
        rng = self.rng
        n = rng.randint(2, max(2, min(5, MAX_W // w)))
        iw = rng.randint(1, 3)
        a = self.leaf(w * n)        # arrays are typed: no foreign awrite as base
        for _ in range(rng.choice([0, 1, 1, 2])):
            a = T.awrite(a, self.term(iw, d), self.term(w, d))
        return T.aread(a, self.term(iw, d), w)

    def _store(self, w, d):
        # a whole array as a value (a read of a write folds to an ite, so
        # this is where awrite survives)
        ew = self.rng.choice([e for e in (1, 2, 4, 8) if e < w] or [1])
        a = self.leaf(w)
        for _ in range(self.rng.choice([1, 1, 2])):
            a = T.awrite(a, self.term(self.rng.randint(1, 4), d), self.term(ew, d))
        return a

    def _cmp(self, w, d):
        f = self.rng.choice([T.eq, T.ne, T.ult, T.ule, T.slt, T.sle])
        aw = self.rng.choice(WIDTHS)
        return f(self.term(aw, d), self.term(aw, d))

    def _red(self, w, d):
        f = self.rng.choice([T.redor, T.redand, T.redxor, T.bool_])
        return f(self.term(self.rng.choice(WIDTHS), d))

    def _logic(self, w, d):
        rng = self.rng
        k = rng.choice([1, 2, 3])
        args = [self.term(rng.choice(WIDTHS), d) for _ in range(k)]
        if k == 1:
            return T.lnot(args[0])
        return rng.choice([T.land, T.lor])(*args)


def gen_term(rng, width: int, depth: int, inputs: Optional[List[T.Term]] = None) -> T.Term:
    """A random term of *width* bits, at most *depth* levels of builders deep."""
    return TermGen(rng, inputs).term(width, depth)


def ops_of(t: T.Term, acc: Optional[set] = None) -> set:
    """The core op names reachable from *t*."""
    acc = set() if acc is None else acc
    seen, stack = set(), [t]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        acc.add(n.op)
        stack.extend(n.args)
    return acc
