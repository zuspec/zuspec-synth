"""A solver session: facts, checks under assumptions, models and budgets.

dv-solve 0.5.0's ``BVSatCtx.check`` takes no assumptions and no budget, so
each ``check`` builds a fresh problem from the session's facts plus the
assumptions (correct, not incremental), and a check with a time budget runs
in a forked child that is killed when the budget runs out (the solver is a
ctypes call, which cannot be interrupted in-process). A check that runs out
of budget, or whose solver fails, answers ``unknown``: callers must treat
``unknown`` as "no information", never as ``unsat``.
"""
import os
import pickle
import select
import signal
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from ..proc.term import Term
from .bv import BVEncoder, solve_problem, SAT, UNSAT, UNKNOWN


@dataclass
class CheckResult:
    status: str                                   # SAT | UNSAT | UNKNOWN
    model: Optional[Dict[Term, int]] = None       # var leaf -> value, when SAT
    seconds: float = 0.0
    timed_out: bool = False

    @property
    def sat(self) -> bool:
        return self.status == SAT

    @property
    def unsat(self) -> bool:
        return self.status == UNSAT


@dataclass
class Session:
    """Facts (1-bit Terms that must hold) and checks against them.

    ``timeout_s`` is the default budget of each check (None: no budget).
    """
    timeout_s: Optional[float] = None
    facts: List[Term] = field(default_factory=list)
    checks: int = 0
    seconds: float = 0.0

    def add(self, *facts: Term) -> None:
        self.facts.extend(facts)

    def check(self, assumptions: Iterable[Term] = (), timeout_s: Optional[float] = -1.0,
              seed: int = 0) -> CheckResult:
        """Are the facts and *assumptions* satisfiable together?

        *timeout_s* overrides the session's budget (None: no budget).
        """
        if timeout_s is not None and timeout_s < 0:
            timeout_s = self.timeout_s
        t0 = time.monotonic()
        enc = BVEncoder()
        for t in self.facts:
            enc.assert_(t)
        for t in assumptions:
            enc.assert_(t)
        buf = enc.finalize()
        widths = enc.widths()
        timed_out = False
        if timeout_s is None:
            st, values = solve_problem(buf, widths, seed)
        else:
            st, values, timed_out = _solve_in_child(buf, widths, seed, timeout_s)
        dt = time.monotonic() - t0
        self.checks += 1
        self.seconds += dt
        return CheckResult(st, enc.model(values), dt, timed_out)

    def prove(self, t: Term, **kw) -> CheckResult:
        """Check that 1-bit *t* holds under the facts: ``unsat`` of ``t == 0``
        means proved; ``sat`` gives a counterexample."""
        from ..proc import term as T
        return self.check([T.not_(t)], **kw)


def _solve_in_child(buf, widths, seed, timeout_s):
    """``solve_problem`` in a forked child, killed after *timeout_s*."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                  # child
        try:
            os.close(r)
            data = pickle.dumps(solve_problem(buf, widths, seed))
            with os.fdopen(w, "wb") as f:
                f.write(data)
        finally:
            os._exit(0)
    os.close(w)
    deadline = time.monotonic() + timeout_s
    chunks = []
    timed_out = False
    with os.fdopen(r, "rb") as f:
        fd = f.fileno()
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                timed_out = True
                break
            ready, _, _ = select.select([fd], [], [], left)
            if not ready:
                continue
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                break
            chunks.append(chunk)
    if timed_out:
        os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    if timed_out or not chunks:
        return UNKNOWN, None, timed_out
    st, values = pickle.loads(b"".join(chunks))
    return st, values, False
