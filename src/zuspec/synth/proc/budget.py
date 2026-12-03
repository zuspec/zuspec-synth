"""A time budget for the netlist optimizer (``lower.optimize``).

``optimize`` sets a deadline for its run; its passes call :func:`check`
between their own steps (the fixpoint's passes, each SAT call of seqcorr
and obsmerge), which raises :class:`OptBudget` once the deadline has
passed. Every pass rewrites the netlist only once it has its whole result,
so the netlist at the stop is the last pass's output: correct, less
optimized. A dv-solve SAT call (``solve.cnf``) made under a deadline runs
in a forked child that is killed at the deadline (raising
:class:`OptBudget`); a pysat call is not interrupted: the stop comes at
the next check.

A pass limit (:class:`pass_limit`, ``LowerOptions.pass_limit`` or
``$ZSP_PASS_LIMIT=N``) stops ``optimize`` the same way, before its pass
application N+1 (counted by ``equiv.run_checked``): for bisecting a bad
pass, the netlist after N applications is what lowering goes on with.
"""
from __future__ import annotations

import time
from typing import Optional

_DEADLINE: list = [None]                 # time.monotonic() value, or None


class OptBudget(Exception):
    """The optimizer's time budget ran out (at ``where``)."""

    def __init__(self, where: str):
        super().__init__(f"optimizer budget reached in {where}")
        self.where = where


class PassLimit(OptBudget):
    """The optimizer's pass limit was reached (before pass ``name``)."""

    def __init__(self, limit: int, name: str):
        super().__init__(f"pass limit {limit}, before {name}")
        self.limit = limit
        self.name = name


# [limit (None: none), pass applications counted so far]
_LIMIT: list = [None, 0]


class pass_limit:
    """Context manager: run at most ``n`` (None: any number of) pass
    applications from now; the count starts at 0."""

    def __init__(self, n: Optional[int]):
        self.n = n

    def __enter__(self):
        self.saved = list(_LIMIT)
        _LIMIT[0], _LIMIT[1] = self.n, 0
        return self

    def __exit__(self, *exc):
        _LIMIT[:] = self.saved
        return False


def count_pass(name: str) -> int:
    """Count one application of pass ``name`` and return its number (from 1);
    raise :class:`PassLimit` instead when it is past the limit."""
    if _LIMIT[0] is not None and _LIMIT[1] >= _LIMIT[0]:
        raise PassLimit(_LIMIT[0], name)
    _LIMIT[1] += 1
    return _LIMIT[1]


def passes_run() -> int:
    """Pass applications counted since the last :class:`pass_limit` entry."""
    return _LIMIT[1]


class deadline:
    """Context manager: a budget of ``seconds`` (None: none) from now."""

    def __init__(self, seconds: Optional[float]):
        self.seconds = seconds

    def __enter__(self):
        self.saved = _DEADLINE[0]
        if self.seconds is not None:
            _DEADLINE[0] = time.monotonic() + self.seconds
        return self

    def __exit__(self, *exc):
        _DEADLINE[0] = self.saved
        return False


def check(where: str) -> None:
    """Raise :class:`OptBudget` when the deadline has passed."""
    if _DEADLINE[0] is not None and time.monotonic() >= _DEADLINE[0]:
        raise OptBudget(where)


def remaining() -> Optional[float]:
    """Seconds left before the deadline (may be <= 0), or None without one."""
    if _DEADLINE[0] is None:
        return None
    return _DEADLINE[0] - time.monotonic()
