"""Clause-level SAT for the AIG passes (``proc.seqcorr``, ``proc.obsmerge``).

``cnf_solver(backend, clauses)`` returns an object with the part of pysat's
``Solver`` interface those passes use: ``add_clause(lits)``,
``solve(assumptions=[...]) -> bool`` and ``get_model()`` (DIMACS literals,
variables 1..n). ``LowerOptions.sat_solver`` or ``$ZS_SAT_SOLVER`` picks
the backend for a lowering. Backends:

- ``"pysat"`` (default when python-sat is installed): CaDiCaL 1.5.3 through
  python-sat (extra ``[pysat]``); incremental.
- ``"dv-solve"`` (default otherwise): each ``solve`` builds a fresh dv-solve problem from the
  clauses so far, one 1-bit variable per CNF variable, assumptions as unit
  constraints (dv-solve 0.5.0 has no assumption-based incremental check).
  Clauses satisfied by a unit clause are dropped when the problem is built,
  so retired activation-literal clauses (``[-act]``) cost nothing.

No new code should import pysat directly; ask for a solver here.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

BACKENDS = ("pysat", "dv-solve")


def _default_backend() -> str:
    # pysat solves incrementally; dv-solve 0.5.0 rebuilds per query and is
    # several times slower on large sweeps (fw-des syn/results-algo.md A6b.2)
    try:
        import pysat.solvers  # noqa: F401
        return "pysat"
    except ImportError:
        return "dv-solve"


DEFAULT_BACKEND = _default_backend()


def cnf_solver(backend: Optional[str] = None, clauses: Iterable[Sequence[int]] = ()):
    """A clause solver of *backend* (default ``DEFAULT_BACKEND``) holding *clauses*."""
    backend = backend or DEFAULT_BACKEND
    if backend == "pysat":
        from pysat.solvers import Solver
        return Solver(name="cadical153", bootstrap_with=[list(c) for c in clauses])
    if backend == "dv-solve":
        return DvCnfSolver(clauses)
    raise ValueError(f"unknown SAT backend {backend!r} (expected one of {BACKENDS})")


class DvCnfSolver:
    """pysat-like clause solver on dv-solve; rebuilds the problem per solve."""

    def __init__(self, clauses: Iterable[Sequence[int]] = ()):
        self.clauses: List[List[int]] = []
        self.units = set()               # literals fixed true by unit clauses
        self.nvars = 0
        self.model: Optional[List[int]] = None
        self.n_solves = 0
        for c in clauses:
            self.add_clause(c)

    def add_clause(self, lits: Sequence[int]) -> None:
        c = list(lits)
        for l in c:
            if abs(l) > self.nvars:
                self.nvars = abs(l)
        if len(c) == 1:
            self.units.add(c[0])
        self.clauses.append(c)

    def append_formula(self, clauses: Iterable[Sequence[int]]) -> None:
        for c in clauses:
            self.add_clause(c)

    def solve(self, assumptions: Sequence[int] = ()) -> bool:
        from dv_solve import problem as P
        from dv_solve.builder import SolveProblemBuilder
        from dv_solve.bvsat import BVSatCtx, BVSAT_SAT, BVSAT_UNSAT
        from ..proc import budget

        self.n_solves += 1
        n = max([self.nvars] + [abs(l) for l in assumptions])
        b = SolveProblemBuilder()
        one, zero = b.expr_const_wide(1, 1), b.expr_const_wide(0, 1)
        refs = [None] * (n + 1)
        for v in range(1, n + 1):
            b.add_var(v - 1, 1, False, 0, 1)
            refs[v] = b.expr_var(v - 1)
        lit_memo = {}

        def lit(l: int) -> int:
            r = lit_memo.get(l)
            if r is None:
                r = lit_memo[l] = b.expr_binary(P.BIN_EQ, refs[abs(l)], one if l > 0 else zero)
            return r

        units = self.units
        for c in self.clauses:
            if len(c) > 1 and any(l in units for l in c):
                continue
            if not c:
                self.model = None
                return False
            acc = lit(c[0])
            for l in c[1:]:
                acc = b.expr_binary(P.BIN_OR, acc, lit(l))
            b.add_constraint(acc)
        for l in assumptions:
            b.add_constraint(lit(l))
        buf, _ = b.finalize()
        left = budget.remaining()
        if left is not None:
            # Under the optimizer's budget: solve in a child that is killed
            # when the budget runs out (the native call cannot be stopped).
            from .session import _solve_in_child
            from .bv import SAT, UNSAT
            st, values, timed_out = _solve_in_child(buf, [1] * n, 0, max(left, 0.0))
            if timed_out:
                raise budget.OptBudget("sat")
            if st == UNSAT:
                self.model = None
                return False
            if st != SAT:
                raise RuntimeError(f"dv-solve returned {st} on a CNF problem")
            self.model = [v if values[v - 1] & 1 else -v for v in range(1, n + 1)]
            return True
        with BVSatCtx(buf) as ctx:
            rc = ctx.check(0)
            if rc == BVSAT_UNSAT:
                self.model = None
                return False
            if rc != BVSAT_SAT:
                raise RuntimeError(f"dv-solve returned {rc} on a CNF problem")
            self.model = [v if ctx.value(v - 1) & 1 else -v for v in range(1, n + 1)]
        return True

    def get_model(self) -> Optional[List[int]]:
        return self.model

    def delete(self) -> None:
        self.clauses = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.delete()
