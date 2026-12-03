"""Encode ``Term`` DAGs as dv-solve bit-vector problems.

A ``Term`` is an unsigned bit vector of width ``t.w``. dv-solve's expressions
follow SystemVerilog sizing rules (operands widen to the context), so every
node is encoded at exactly its Term width: each operation's result is cut back
with an explicit cast, and signed operations cast their operands to signed and
the result back to unsigned. Comparisons give dv-solve Booleans; they are
turned into 1-bit values so they can be used as Term values.
"""
from typing import Dict, List, Optional, Tuple

from dv_solve import problem as P
from dv_solve.builder import SolveProblemBuilder
from dv_solve.bvsat import BVSatCtx, BVSAT_SAT, BVSAT_UNSAT

from ..proc import term as T
from ..proc.term import Term

SAT = "sat"
UNSAT = "unsat"
UNKNOWN = "unknown"


class UnsupportedTermOp(Exception):
    """A Term operation the encoder has no translation for."""

    def __init__(self, op: str):
        super().__init__(f"no dv-solve encoding for Term op {op!r}")
        self.op = op


_BITWISE = {"and": P.BIN_BAND, "or": P.BIN_BOR, "xor": P.BIN_BXOR}
_ARITH = {"add": P.BIN_ADD, "sub": P.BIN_SUB, "mul": P.BIN_MUL}


class BVEncoder:
    """One dv-solve problem built from Terms.

    Each ``var`` leaf becomes a dv-solve variable (ids from 0, in order of first
    use); shared sub-terms are encoded once. ``assert_`` adds a 1-bit Term as a
    hard constraint; ``check`` solves the problem once.
    """

    def __init__(self):
        self.b = SolveProblemBuilder()
        self.vars: Dict[Term, int] = {}       # var leaf -> dv-solve var id
        self._memo: Dict[Term, int] = {}      # term -> expr ref (value, t.w bits)
        self._one = self.b.expr_const_wide(1, 1)
        self._zero = self.b.expr_const_wide(0, 1)

    # ------------------------------------------------------------ variables
    def var_id(self, v: Term) -> int:
        """The dv-solve id of var leaf *v* (declared on first use)."""
        vid = self.vars.get(v)
        if vid is None:
            vid = len(self.vars)
            # lo/hi are int64 (checked against dv-solve 0.5.0): a 64-bit
            # unsigned var needs hi = -1 (all ones), the signed range
            # [-2^63, 2^63) excludes values; over 64 bits lo/hi are not
            # ignored as documented: hi = -1 makes the var empty, 2^63-1 works
            hi = (1 << v.w) - 1 if v.w < 64 else -1 if v.w == 64 else (1 << 63) - 1
            self.b.add_var(vid, v.w, False, 0, hi)
            self.vars[v] = vid
        return vid

    # ------------------------------------------------------------ encoding
    def _fit(self, ref: int, w: int) -> int:
        return self.b.expr_cast(ref, w, False)

    def _bit(self, cond: int) -> int:
        """A dv-solve Boolean as a 1-bit value."""
        return self.b.expr_ite(cond, self._one, self._zero)

    def cond(self, t: Term) -> int:
        """1-bit Term *t* as a dv-solve Boolean."""
        assert t.w == 1, f"condition of width {t.w}"
        return self.b.expr_binary(P.BIN_EQ, self.encode(t), self._one)

    def encode(self, t: Term) -> int:
        """The expression ref of *t*'s value (``t.w`` bits, unsigned)."""
        if T.has_arrays(t):
            t = T.expand_arrays(t)
        # post-order walk without recursion (cones can be deep)
        stack = [t]
        while stack:
            n = stack[-1]
            if n in self._memo:
                stack.pop()
                continue
            todo = [a for a in n.args if a not in self._memo]
            if todo:
                stack.extend(todo)
                continue
            stack.pop()
            self._memo[n] = self._node(n)
        return self._memo[t]

    def _node(self, t: Term) -> int:
        b = self.b
        op, w = t.op, t.w
        a = [self._memo[x] for x in t.args]
        if op == "const":
            return b.expr_const_wide(t.val, w)
        if op == "var":
            return b.expr_var(self.var_id(t))
        if op == "slice":
            return b.expr_extract(a[0], t.val + w - 1, t.val)
        if op == "concat":
            acc = a[0]
            for x, ref in zip(t.args[1:], a[1:]):
                acc = b.expr_concat(acc, ref, x.w)
            return acc
        if op == "not":
            return self._fit(b.expr_unary(P.UN_INVERT, a[0]), w)
        if op in _BITWISE:
            acc = a[0]
            for ref in a[1:]:
                acc = self._fit(b.expr_binary(_BITWISE[op], acc, ref), w)
            return acc
        if op == "ite":
            return b.expr_ite(self.cond(t.args[0]), a[1], a[2])
        if op == "redor":
            return self._bit(b.expr_binary(P.BIN_NEQ, a[0], b.expr_const_wide(0, t.args[0].w)))
        if op == "redand":
            aw = t.args[0].w
            return self._bit(b.expr_binary(P.BIN_EQ, a[0], b.expr_const_wide((1 << aw) - 1, aw)))
        if op == "redxor":
            acc = b.expr_extract(a[0], 0, 0)
            for i in range(1, t.args[0].w):
                acc = self._fit(b.expr_binary(P.BIN_BXOR, acc, b.expr_extract(a[0], i, i)), 1)
            return acc
        if op == "eq":
            return self._bit(b.expr_binary(P.BIN_EQ, a[0], a[1]))
        if op == "ult":
            return self._bit(b.expr_binary(P.BIN_LT, a[0], a[1]))
        if op == "slt":
            aw = t.args[0].w
            return self._bit(b.expr_binary(
                P.BIN_LT, b.expr_cast(a[0], aw, True), b.expr_cast(a[1], aw, True)))
        if op in _ARITH:
            return self._fit(b.expr_binary(_ARITH[op], a[0], a[1]), w)
        if op in ("shl", "lshr", "ashr"):
            # dv-solve 0.5.0 drops a narrowing cast on a shift amount (it
            # shifts by the unwrapped value, e.g. 3'h7 + 1 shifts by 8):
            # mask the amount to its width explicitly
            nw = t.args[1].w
            n = b.expr_binary(P.BIN_BAND, a[1], b.expr_const_wide((1 << nw) - 1, nw))
        if op in ("shl", "lshr"):
            sop = P.BIN_LSHIFT if op == "shl" else P.BIN_RSHIFT
            return self._fit(b.expr_binary(sop, a[0], n), w)
        if op == "ashr":
            s = b.expr_binary(P.BIN_ASHR, b.expr_cast(a[0], w, True), n)
            return self._fit(s, w)
        raise UnsupportedTermOp(op)

    # ------------------------------------------------------------ problems
    def assert_(self, t: Term) -> None:
        """Require 1-bit Term *t* to be 1."""
        self.b.add_constraint(self.cond(t))

    def check(self, seed: int = 0) -> Tuple[str, Optional[Dict[Term, int]]]:
        """Solve the problem built so far: (SAT|UNSAT|UNKNOWN, model).

        The model maps each var leaf to its value (only when SAT).
        """
        st, values = solve_problem(self.finalize(), self.widths(), seed)
        return st, self.model(values)

    def finalize(self):
        """The problem buffer (no more terms may be added afterwards)."""
        if not self.vars:
            # dv-solve needs at least one variable
            self.var_id(T.var("__solve_dummy", 1))
        buf, _ = self.b.finalize()
        return buf

    def widths(self) -> List[int]:
        """Var widths in id order."""
        return [v.w for v in self.vars]

    def model(self, values: Optional[List[int]]) -> Optional[Dict[Term, int]]:
        """Values in id order (from ``solve_problem``) as {var leaf: value}."""
        if values is None:
            return None
        return dict(zip(self.vars, values))


def solve_problem(buf, widths: List[int], seed: int = 0) -> Tuple[str, Optional[List[int]]]:
    """Solve a finalized problem: (SAT|UNSAT|UNKNOWN, var values in id order)."""
    with BVSatCtx(buf) as ctx:
        rc = ctx.check(seed)
        if rc == BVSAT_UNSAT:
            return UNSAT, None
        if rc != BVSAT_SAT:
            return UNKNOWN, None
        return SAT, [ctx.value_wide(i, w) & ((1 << w) - 1) for i, w in enumerate(widths)]
