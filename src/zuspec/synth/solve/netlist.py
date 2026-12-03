"""A netlist's combinational cones as dv-solve problems.

Registers are cut: a register's output is a free input of every cone that
reads it, and its next-state value (reset included: ``reset ? init : next``,
as :func:`zuspec.synth.proc.seqcorr.from_netlist` models it) is the cone's
root. Inputs and nets driven by instances are free too. A wire is not
inlined: a cone that reads wire ``n`` gets the fact ``n == <n's term>``, so
logic shared through wires is encoded once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..proc import term as T
from ..proc.term import Term
from .session import CheckResult, Session


@dataclass
class Cone:
    name: str                      # the register
    root: Term                     # its next-state value, reset included
    wires: List[Tuple[str, Term]]  # the wires it reads, transitively


def _support_wires(root: Term, wires: Dict[str, Term]) -> List[str]:
    """The wires *root* reads, directly or through other wires."""
    seen_t = set()
    out: List[str] = []
    stack = [root]
    while stack:
        t = stack.pop()
        if t in seen_t:
            continue
        seen_t.add(t)
        if t.op == "var" and t.name in wires:
            out.append(t.name)
            stack.append(wires[t.name])
        stack.extend(t.args)
    return out


def next_state_cones(nl) -> List[Cone]:
    """One :class:`Cone` per register of *nl* (a
    :class:`~zuspec.synth.proc.lower.Netlist`)."""
    wires = dict(nl.wires)
    rst = T.var(nl.reset, 1) if nl.reset else None
    cones = []
    for r in nl.regs:
        root = r.next if rst is None else T.ite(rst, T.const(r.init, r.w), r.next)
        names = _support_wires(root, wires)
        cones.append(Cone(r.name, root, [(n, wires[n]) for n in names]))
    return cones


def cone_session(c: Cone, timeout_s: Optional[float] = None) -> Tuple[Session, Term]:
    """A session holding *c*'s wire definitions, and a fresh var naming the
    cone's value (``__ns_<register>``)."""
    s = Session(timeout_s=timeout_s)
    for n, t in c.wires:
        s.add(T.eq(T.var(n, t.w), t))
    return s, T.var(f"__ns_{c.name}", c.root.w)


def check_cone(c: Cone, timeout_s: Optional[float] = None) -> CheckResult:
    """Is *c* satisfiable (some value of its free inputs gives it a value)?
    Always ``sat`` for a well-formed cone; the point is the encoding and the
    time it takes."""
    s, ns = cone_session(c, timeout_s)
    return s.check([T.eq(ns, c.root)])


def check_netlist(nl, timeout_s: Optional[float] = None, log=None) -> List[Tuple[Cone, CheckResult]]:
    """Check every next-state cone of *nl*; *log(cone, result)* after each."""
    out = []
    for c in next_state_cones(nl):
        r = check_cone(c, timeout_s)
        out.append((c, r))
        if log is not None:
            log(c, r)
    return out
