"""Combinational equivalence of a pass's input and output (a miter through
:mod:`zuspec.synth.solve`).

:func:`check_equiv` compares two ``Term`` DAGs, or two netlists whose
registers match by name. For netlists, inputs, nets and register outputs are
free variables shared by both sides; each side's wires are renamed apart and
given as facts (``__b.<n> == <term>``, ``__a.<n> == <term>``). The compared
points are:

- outputs, by name;
- instance connection terms, by position;
- wires present on both sides, by name;
- every register of *after*: its next-state value with reset
  (``rst ? init : next``), on the bits *after*'s observable roots need
  (bits the cone-of-influence pass dropped hold their reset value there).

A pass may replace registers by values over the remaining signals (the
optimizer records them in ``Netlist.subst``). The entries *after* adds are
applied to *before* before comparing, so the check is "equal, given the
substitution". With ``induct`` (the default), the substitution itself is
proved: assuming ``q == v`` for every new entry now, it holds after the next
clock edge, reset included. That makes the check sound for register
correspondence and sequential constants. It is still a per-step check:
rewrites justified by reachable-state invariants (seqcorr, obsmerge) can fail
it without being wrong: :func:`check_bounded` checks those for a number of
cycles out of reset instead.

:func:`run_checked` wraps one pass of ``lower.optimize``: when verification is
on (:class:`verify_passes`, ``LowerOptions.verify_passes``,
``$ZSP_VERIFY_PASSES=1``) the pass's output is checked against its input and
:class:`PassCheckError` raised when they differ.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import term as T
from .term import Term
from ..solve.session import Session, SAT, UNSAT, UNKNOWN


@dataclass
class EquivResult:
    status: str                         # "equal" | "differ" | "unknown"
    # when "differ": what differs ("output o", "reg r", "subst q", ...)
    # and the free inputs (name -> value) that show it
    points: List[str] = field(default_factory=list)
    counterexample: Dict[str, int] = field(default_factory=dict)
    compared: int = 0
    seconds: float = 0.0
    notes: List[str] = field(default_factory=list)
    # check_bounded: cycles from reset proven equal (may be < k on "unknown")
    cycles: Optional[int] = None

    @property
    def equal(self) -> bool:
        return self.status == "equal"

    def __str__(self) -> str:
        return self.describe()

    def describe(self, seconds: bool = True) -> str:
        """One line; without the time with *seconds* False (deterministic)."""
        s = f"{self.status} ({self.compared} points" + (f", {self.seconds:.2f} s)" if seconds else ")")
        if self.points:
            s += ": " + ", ".join(self.points[:8])
            if len(self.points) > 8:
                s += f", ... ({len(self.points)})"
        if self.counterexample:
            s += "; with " + ", ".join(f"{k}={v:#x}" for k, v in sorted(self.counterexample.items()))
        return s


class _Miter:
    """Pairs of terms that must be equal, under facts; one solver check."""

    def __init__(self, timeout_s: Optional[float]):
        self.s = Session(timeout_s=timeout_s)
        self.pairs: List[Tuple[str, Term, Term]] = []

    def pair(self, what: str, a: Term, b: Term) -> None:
        assert a.w == b.w, (what, a.w, b.w)
        if a is not b:
            self.pairs.append((what, a, b))

    def run(self, compared: int, timeout_s: Optional[float] = -1.0) -> EquivResult:
        """Check all pairs at once (*timeout_s*: override the budget)."""
        t0 = time.monotonic()
        if not self.pairs:
            return EquivResult("equal", compared=compared, seconds=time.monotonic() - t0)
        miter = T.lor(*[T.ne(a, b) for _w, a, b in self.pairs])
        r = self.s.check([miter], timeout_s=timeout_s)
        dt = time.monotonic() - t0
        if r.status == UNSAT:
            return EquivResult("equal", compared=compared, seconds=dt)
        if r.status != SAT:
            return EquivResult("unknown", compared=compared, seconds=dt,
                               notes=["solver budget ran out" if r.timed_out else "solver: unknown"])
        env = {v: T.const(x, v.w) for v, x in r.model.items()}
        memo: Dict[Term, Term] = {}
        points = []
        for what, a, b in self.pairs:
            va, vb = T.substitute(a, env, memo), T.substitute(b, env, memo)
            if not (va.is_const and vb.is_const) or va.val != vb.val:
                points.append(what)
        # free inputs; check_bounded's are per frame ("__f<t>.<input>")
        cex = {v.name: x for v, x in r.model.items()
               if not v.name.startswith("__") or (v.name.startswith("__f") and v.name.count(".") == 1)}
        return EquivResult("differ", points or ["(miter)"], cex, compared, dt)


def check_terms(before: Term, after: Term, facts=(), timeout_s: Optional[float] = None) -> EquivResult:
    """Are *before* and *after* equal for every value of their free vars
    (under the 1-bit *facts*)?"""
    if before.w != after.w:
        return EquivResult("differ", [f"width {before.w} != {after.w}"])
    m = _Miter(timeout_s)
    m.s.add(*facts)
    m.pair("term", before, after)
    return m.run(1)


def _rename_wires(nl, tag: str, pre: Dict[Term, Term]):
    """*nl*'s wires as fresh vars ``__<tag>.<n>``; returns (renaming applied
    after *pre*, facts defining the renamed wires)."""
    ren = {T.var(n, t.w): T.var(f"__{tag}.{n}", t.w) for n, t in nl.wires}
    memo: Dict[Term, Term] = {}

    def f(t: Term) -> Term:
        if pre:
            t = T.substitute(t, pre, memo)
        return T.substitute(t, ren, {}) if ren else t
    facts = [T.eq(ren[T.var(n, t.w)], f(t)) for n, t in nl.wires]
    return f, facts


def _next(nl, r, f) -> Term:
    nx = f(r.next)
    if nl.reset and not r.noreset:
        nx = T.ite(T.var(nl.reset, 1), T.const(r.init, r.w), nx)
    return nx


def _mask_bits(mask: int) -> List[Tuple[int, int]]:
    """Runs of set bits of *mask*: (lo, width)."""
    out, i = [], 0
    while mask >> i:
        if (mask >> i) & 1:
            j = i
            while (mask >> j) & 1:
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def check_netlists(before, after, induct: bool = True,
                   timeout_s: Optional[float] = None) -> EquivResult:
    """*after* (a pass's output) against *before* (its input); see the
    module docstring."""
    from ..opt.passes import _needed, _roots
    t0 = time.monotonic()
    notes: List[str] = []
    # entries the pass added or refined (a later round can make more bits
    # of an already substituted register constant)
    m_new = {T.var(n, v.w): v for n, v in after.subst.items() if before.subst.get(n) is not v}
    out_vars = {t.name for _n, t in after.outputs if t.op == "var"}

    # the substitution, proved by one induction step on before
    if induct and m_new:
        regs_b = {r.name: r for r in before.regs}
        fb, wfacts = _rename_wires(before, "b", {})
        mi = _Miter(timeout_s)
        mi.s.add(*wfacts)
        mi.s.add(*[T.eq(fb(q), fb(v)) for q, v in m_new.items()])
        nexts = {T.var(n, r.w): _next(before, r, fb) for n, r in regs_b.items()}
        for q, v in m_new.items():
            r = regs_b.get(q.name)
            if r is None:
                notes.append(f"subst {q.name}: no such register before")
                continue
            mi.pair(f"subst {q.name}", nexts[q], T.substitute(fb(v), nexts, {}))
        res = mi.run(len(m_new))
        if not res.equal:
            res.seconds = time.monotonic() - t0
            res.notes = notes + res.notes
            return res

    # before with the new substitution applied (a register output stays itself)
    fb, fb_facts = _rename_wires(before, "b", m_new)
    fa, fa_facts = _rename_wires(after, "a", {})
    mi = _Miter(timeout_s)
    mi.s.add(*fb_facts, *fa_facts)
    n = 0
    regs_b = {r.name: r for r in before.regs}
    outs_b = dict(before.outputs)
    for name, ta in after.outputs:
        tb = outs_b.get(name)
        if tb is None:
            notes.append(f"output {name}: not in before")
            continue
        n += 1
        keep = tb.op == "var" and tb.name in regs_b
        mi.pair(f"output {name}", tb if keep else fb(tb), fa(ta))
    if len(before.instances) != len(after.instances):
        notes.append("instance count differs")
    for ib, ia in zip(before.instances, after.instances):
        for k, (cb, ca) in enumerate(zip(ib.conns, ia.conns)):
            if cb.term is not None and ca.term is not None:
                n += 1
                mi.pair(f"instance {getattr(ia, 'name', '?')}.{k}", fb(cb.term), fa(ca.term))
    wb = {w for w, _ in before.wires}
    for w, t in after.wires:
        if w in wb:
            n += 1
            mi.pair(f"wire {w}", T.var(f"__b.{w}", t.w), T.var(f"__a.{w}", t.w))
    regs_b = {r.name: r for r in before.regs}
    need = _needed({r.name: r.next for r in after.regs}, _roots(after))
    for ra in after.regs:
        rb = regs_b.get(ra.name)
        if rb is None:
            notes.append(f"reg {ra.name}: not in before")
            continue
        mask = need.get(ra.name, 0)
        if ra.name in out_vars:
            mask = (1 << ra.w) - 1
        if not mask:
            continue
        n += 1
        nb, na = _next(before, rb, fb), _next(after, ra, fa)
        if mask == (1 << ra.w) - 1:
            mi.pair(f"reg {ra.name}", nb, na)
        else:
            for lo, w in _mask_bits(mask):
                mi.pair(f"reg {ra.name}[{lo + w - 1}:{lo}]", T.slice_(nb, lo, w), T.slice_(na, lo, w))
    res = mi.run(n)
    res.seconds = time.monotonic() - t0
    res.notes = notes + res.notes
    return res


def check_equiv(before, after, **kw) -> EquivResult:
    """:func:`check_terms` for two Terms, :func:`check_netlists` for two
    netlists."""
    if isinstance(before, Term):
        return check_terms(before, after, **kw)
    return check_netlists(before, after, **kw)


def _frame_map(nl, t: int, tag: str, state: Dict[str, Term], shared: Dict[Term, Term]):
    """*nl* in frame *t*: register vars -> *state*, inputs and nets ->
    *shared* (both sides), wires -> fresh vars ``__f<t>.<tag>.<n>``; a
    register the optimizer replaced reads its substitution. Returns (map
    function, facts defining the wires)."""
    env: Dict[Term, Term] = dict(shared)
    for r in nl.regs:
        env[T.var(r.name, r.w)] = state[r.name]
    wren = {T.var(n, w.w): T.var(f"__f{t}.{tag}.{n}", w.w) for n, w in nl.wires}
    env.update(wren)
    memo: Dict[Term, Term] = {}
    regs = {r.name for r in nl.regs}
    for q, v in nl.subst.items():
        if q not in regs:
            env[T.var(q, v.w)] = T.substitute(v, env, memo)
    memo.clear()

    def f(x: Term) -> Term:
        return T.substitute(x, env, memo)
    return f, [T.eq(wren[T.var(n, w.w)], f(w)) for n, w in nl.wires]


def _cvar(c) -> Optional[Term]:
    return T.var(c.var.name, c.var.w) if c.var is not None else None


def _windows(nl) -> Dict[str, Term]:
    """Observe windows of *nl* as conditions on its state registers: a name
    with an ``observe`` fact -> AND over the fact's processes that have an
    FSM with a state register of (state code in the process's window states);
    a pin put endpoint's data -> its ``qv`` register is 1."""
    fsms = {f.proc: f for f in nl.fsms if f.state_reg is not None}
    ws = {r.name: r.w for r in nl.regs}
    acc: Dict[str, Dict[str, set]] = {}
    for f in nl.facts:
        if f.kind == "observe":
            d = acc.setdefault(f.key, {})
            for p, st in f.payload:
                d.setdefault(p, set()).add(st)
    out: Dict[str, Term] = {}
    for name, d in acc.items():
        conds = []
        for p, sts in d.items():
            f = fsms.get(p)
            if f is None or f.state_reg not in ws:
                continue
            q = T.var(f.state_reg, ws[f.state_reg])
            conds.append(T.or_(*[T.eq(q, T.const(f.codes[s], q.w))
                                 for s in sorted(sts) if s < len(f.codes)]))
        if conds:
            out[name] = T.and_(*conds)
    # a pin put's data is defined only while its valid register is high
    # (ready/valid protocol): data -> (qv == 1), ANDed with an observe window
    for e in nl.ports:
        d, qv = e.vars.get("data"), e.vars.get("qv")
        if e.dir != "put" or e.protocol != "pin" or d is None or ws.get(qv) != 1:
            continue
        c = T.eq(T.var(qv, 1), T.const(1, 1))
        out[d] = T.and_(out[d], c) if d in out else c
    return out


def check_bounded(before, after, k: int = 8, timeout_s: Optional[float] = None,
                  observe: bool = False) -> EquivResult:
    """*before* and *after* produce the same outputs, continuous assignments
    (wires present on both sides) and instance connections for the first *k* cycles out of reset, whatever the inputs (a
    bounded check of the product machine: frame 0 is the reset state, frame
    t+1's register vars are facts equal to frame t's next values). For passes
    whose rewrites hold only on reachable states (seqcorr, obsmerge); status
    "equal" means "equal for *k* cycles", noted in ``notes``. With *observe*
    (hold_unread's check): an output or wire with an ``observe`` fact is
    compared only in its window (*before*'s state, :func:`_windows`), and
    other wires only if they are memory write ports or named by a port
    endpoint; registers a port endpoint names are compared too."""
    t0 = time.monotonic()
    notes: List[str] = [f"bounded: {k} cycles from reset"]
    win = _windows(before) if observe else {}
    if observe:
        notes.append("outputs compared in their observe windows")
        ports = {n for m in before.mems for n in (m.we, m.wa, m.wd)}
        pvars = {v for e in before.ports for v in e.vars.values()}
        ports |= pvars
        # registers a port endpoint names (on both sides): compared too
        pregs = sorted(pvars & {r.name for r in before.regs} & {r.name for r in after.regs})
    mi = _Miter(timeout_s)
    sb = {r.name: T.const(r.init, r.w) for r in before.regs}
    sa = {r.name: T.const(r.init, r.w) for r in after.regs}
    ins = dict(before.inputs) | dict(after.inputs) | dict(before.nets) | dict(after.nets)
    if before.reset:
        ins.setdefault(before.reset, 1)
    outs_b = dict(before.outputs)
    wires_b = {w for w, _ in before.wires}
    n = 0
    for name, _ in after.outputs:
        if name not in outs_b:
            notes.append(f"output {name}: not in before")
    if len(before.instances) != len(after.instances):
        notes.append("instance count differs")
    for t in range(k):
        shared = {T.var(nm, w): T.var(f"__f{t}.{nm}", w) for nm, w in ins.items()}
        fb, wb = _frame_map(before, t, "b", sb, shared)
        fa, wa = _frame_map(after, t, "a", sa, shared)
        mi.s.add(*wb, *wa)
        def gate(name, xb, xa):
            if name not in win:
                return xb, xa
            c, z = fb(win[name]), T.const(0, xb.w)
            return T.ite(c, xb, z), T.ite(c, xa, z)
        for name, ta in after.outputs:
            if name in outs_b:
                n += 1
                mi.pair(f"cycle {t} output {name}", *gate(name, fb(outs_b[name]), fa(ta)))
        for w, tw in after.wires:
            if w in wires_b:
                if observe and w not in win and w not in ports:
                    continue
                n += 1
                mi.pair(f"cycle {t} wire {w}",
                        *gate(w, fb(T.var(w, tw.w)), fa(T.var(w, tw.w))))
        for nm in (pregs if observe else ()):
            n += 1
            mi.pair(f"cycle {t} port register {nm}", sb[nm], sa[nm])
        for ib, ia in zip(before.instances, after.instances):
            for j, (cb, ca) in enumerate(zip(ib.conns, ia.conns)):
                for xb, xa in ((cb.term, ca.term), (_cvar(cb), _cvar(ca))):
                    if xb is not None and xa is not None:
                        n += 1
                        mi.pair(f"cycle {t} instance {getattr(ia, 'name', '?')}.{j}", fb(xb), fa(xa))
        # check this cycle alone; once proven, its pairs are facts for later cycles
        left = None
        if timeout_s is not None:
            left = timeout_s - (time.monotonic() - t0)
            if left <= 0:
                return _bounded_partial(t, k, n, t0, notes)
        r = mi.run(n, timeout_s=left)
        if r.status == "differ":
            r.seconds, r.notes, r.cycles = time.monotonic() - t0, notes + r.notes, t
            return r
        if r.status != "equal":
            return _bounded_partial(t, k, n, t0, notes + r.notes)
        mi.s.add(*[T.eq(a, b) for _w, a, b in mi.pairs])
        mi.pairs = []
        if t + 1 < k:
            nb, na = {}, {}
            for side, nl, f, st, nxt in (("b", before, fb, sb, nb), ("a", after, fa, sa, na)):
                for r in nl.regs:
                    v = T.var(f"__f{t + 1}.{side}.{r.name}", r.w)
                    nx = f(r.next)
                    if nl.reset and not r.noreset:
                        nx = T.ite(f(T.var(nl.reset, 1)), T.const(r.init, r.w), nx)
                    mi.s.add(T.eq(v, nx))
                    nxt[r.name] = v
            sb, sa = nb, na
    return EquivResult("equal", compared=n, seconds=time.monotonic() - t0,
                       notes=notes, cycles=k)


def _bounded_partial(t: int, k: int, n: int, t0: float, notes: List[str]) -> EquivResult:
    """check_bounded ran out of budget in cycle *t*: cycles 0..t-1 are equal."""
    return EquivResult("unknown", compared=n, seconds=time.monotonic() - t0,
                       notes=notes + [f"equal for {t} of {k} cycles; budget spent in cycle {t}"],
                       cycles=t)


class PassCheckError(Exception):
    """An optimizer pass's output is not equivalent to its input."""

    def __init__(self, pass_name: str, result: EquivResult):
        super().__init__(f"pass {pass_name} changed behaviour: {result}")
        self.pass_name = pass_name
        self.result = result


class TableCheckError(Exception):
    """An optimizer pass left the FSM, endpoint or fact tables naming
    signals the netlist no longer has."""

    def __init__(self, pass_name: str, bad: List[str]):
        super().__init__(f"pass {pass_name} left stale tables: {', '.join(bad)}")
        self.pass_name = pass_name
        self.bad = bad


# set by verify_passes
_VERIFY = [False]


def verify_on(opts: Optional[dict] = None) -> bool:
    """Are optimizer passes checked as they run (``verify_passes()``,
    ``LowerOptions.verify_passes`` in the run's *opts* (``Context.opts``)
    or ``$ZSP_VERIFY_PASSES=1``)?"""
    import os
    return (_VERIFY[0] or bool((opts or {}).get("verify_passes"))
            or os.environ.get("ZSP_VERIFY_PASSES", "") not in ("", "0"))


class verify_passes:
    """Context manager: check each optimizer pass while it is active."""

    def __init__(self, on: bool = True):
        self.on = on

    def __enter__(self):
        self.saved = _VERIFY[0]
        _VERIFY[0] = self.on
        return self

    def __exit__(self, *exc):
        _VERIFY[0] = self.saved
        return False


# bounded depth and solver budget of the checks run_checked makes
VERIFY_K = 8
VERIFY_TIMEOUT_S: Optional[float] = 300.0
# (pass name, EquivResult) of every check run_checked made, with its time
CHECK_LOG: List[Tuple[str, EquivResult]] = []


# one record per pass application while the pass log is on (pass_log_on):
# dicts of n (its number in the optimize() call), design, pass, seconds,
# changed, nodes/reg_bits before and after (netlist_size)
PASS_LOG: List[dict] = []
# set by log_passes
_LOG_PASSES = [False]


def pass_log_path(opts: Optional[dict] = None) -> Optional[str]:
    """The file the pass log is appended to as JSON lines
    (``LowerOptions.pass_log`` in the run's *opts*, else ``$ZSP_PASS_LOG``),
    or None."""
    import os
    return (opts or {}).get("pass_log") or os.environ.get("ZSP_PASS_LOG") or None


def pass_log_on(opts: Optional[dict] = None) -> bool:
    """Is each pass application recorded in PASS_LOG (``log_passes()`` or a
    pass log file)?"""
    return _LOG_PASSES[0] or pass_log_path(opts) is not None


class log_passes:
    """Context manager: record each pass application in PASS_LOG."""

    def __init__(self, on: bool = True):
        self.on = on

    def __enter__(self):
        self.saved = _LOG_PASSES[0]
        _LOG_PASSES[0] = self.on
        return self

    def __exit__(self, *exc):
        _LOG_PASSES[0] = self.saved
        return False


def netlist_size(nl) -> Tuple[int, int]:
    """(operator nodes, register bits) of *nl*: the distinct terms with
    arguments reachable from its register next-states, outputs and wires."""
    seen = set()
    stack = [r.next for r in nl.regs] + [t for _, t in nl.outputs] \
        + [t for _, t in nl.wires]
    nodes = 0
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        if x.args:
            nodes += 1
            stack.extend(x.args)
    return nodes, sum(r.w for r in nl.regs)


def _log_pass(nl, n: int, name: str, size0, seconds: float, out,
              path: Optional[str]) -> None:
    size1 = netlist_size(nl)
    rec = dict(n=n, design=nl.name, name=name, seconds=round(seconds, 6),
               changed=out is not False and (bool(out) or size1 != size0),
               nodes_before=size0[0], nodes_after=size1[0],
               reg_bits_before=size0[1], reg_bits_after=size1[1])
    PASS_LOG.append(rec)
    if path:
        import json
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def run_checked(nl, name: str, fn, bounded: bool = False, opts: Optional[dict] = None):
    """Run the pass *fn()* (it rewrites *nl* in place), checking *nl* after
    it against a copy taken before when verification is on. A pass returning
    False changed nothing and is not checked. The result is reported as
    ``verify <name>: ...`` in ``nl.report``; :class:`PassCheckError` when
    they differ. Returns what *fn* returns. Each call counts as one pass
    application (``budget.count_pass``): past the pass limit it raises
    ``budget.PassLimit`` before running *fn*. While the pass log is on
    (:func:`pass_log_on`) each application is recorded in PASS_LOG (and its
    file): number, name, time, netlist sizes before and after. *opts* are
    the run's switches (``Context.opts``: ``verify_passes``, ``pass_log``).
    After a pass that changed *nl* its tables are pruned
    (``Netlist.prune_tables``, ``prune_facts``); with verification on they
    are then checked (:class:`TableCheckError` when stale)."""
    from . import budget
    n = budget.count_pass(name)
    if pass_log_on(opts):
        size0 = netlist_size(nl)
        t0 = time.perf_counter()
        try:
            return _run_checked(nl, name, fn, bounded, opts)
        finally:
            _log_pass(nl, n, name, size0, time.perf_counter() - t0, _LAST_OUT[0],
                      pass_log_path(opts))
    return _run_checked(nl, name, fn, bounded, opts)


# what the last pass run_checked ran returned (for _log_pass)
_LAST_OUT = [None]


def _prune_tables(nl) -> None:
    # a pass may remove what the FSM, endpoint and fact tables name
    if hasattr(nl, "prune_tables"):
        nl.prune_tables()
        nl.prune_facts()


def _run_checked(nl, name: str, fn, bounded: bool, opts: Optional[dict] = None):
    _LAST_OUT[0] = None
    if not verify_on(opts):
        out = _LAST_OUT[0] = fn()
        if out is not False:
            _prune_tables(nl)
        return out
    import copy
    before = copy.deepcopy(nl)
    out = _LAST_OUT[0] = fn()
    if out is False:
        return out
    _prune_tables(nl)
    bad = nl.check_tables() if hasattr(nl, "check_tables") else []
    if bad:
        raise TableCheckError(name, bad)
    if bounded:
        r = check_bounded(before, nl, VERIFY_K, timeout_s=VERIFY_TIMEOUT_S,
                          observe=bounded == "observe")
    else:
        r = check_netlists(before, nl, timeout_s=VERIFY_TIMEOUT_S)
    CHECK_LOG.append((name, r))
    # no time in the report: it ends up in the emitted text
    nl.report.append(f"verify {name}: {r.describe(seconds=False)}"
                     + (f" [{r.cycles}/{VERIFY_K} cycles from reset]" if bounded else ""))
    if r.status == "differ":
        raise PassCheckError(name, r)
    return out


@dataclass
class BadPass:
    """The first pass application that breaks a design (first_bad_pass):
    its record in the pass log (n, name, sizes, ...), and the check of the
    netlist optimized up to and including it against the lowered one."""
    n: int
    name: str
    record: dict
    result: EquivResult
    # (pass limit, check status) of every optimize() run the search made
    tried: List[Tuple[int, str]] = field(default_factory=list)

    def describe(self) -> str:
        return f"pass {self.n} ({self.name}) breaks the design: {self.result.describe(seconds=False)}"


def first_bad_pass(make, opts=None, k: int = VERIFY_K,
                   timeout_s: Optional[float] = None) -> Optional[BadPass]:
    """The first pass application of ``optimize(make(), opts)`` after which
    the netlist differs from the lowered one, or None when the fully
    optimized netlist is equal (or the check is unknown). *make()* returns a
    fresh lowered netlist each call (optimize rewrites it in place). Binary
    search over the pass limit (``LowerOptions.pass_limit``): each run is
    checked against ``make()`` with :func:`check_bounded` for *k* cycles from
    reset, so passes that hold only on reachable states are not blamed. The
    pass is named from the pass log of the full run. Passes are not checked
    as they run (``verify_passes`` off); ``$ZSP_PASS_LIMIT`` is overridden."""
    import dataclasses
    from .lower import LowerOptions, optimize
    opts = dataclasses.replace(opts or LowerOptions(), verify_passes=False,
                               pass_limit=None)
    tried: List[Tuple[int, str]] = []

    def run(limit):
        o = dataclasses.replace(opts, pass_limit=limit)
        r = check_bounded(make(), optimize(make(), o), k, timeout_s=timeout_s)
        tried.append((limit, r.status))
        return r

    start = len(PASS_LOG)
    with log_passes():
        full = make()
        size = len(PASS_LOG)
        optimize(full, opts)
    log = PASS_LOG[size:]
    del PASS_LOG[start:]
    r = check_bounded(make(), full, k, timeout_s=timeout_s)
    tried.append((len(log), r.status))
    if r.status != "differ":
        return None
    # with no pass run, what optimize() does around the passes is to blame
    r0 = run(0) if log else r
    if r0.status == "differ":
        return BadPass(0, "(outside the passes)", {}, r0, tried)
    # passes 1..lo are good, 1..hi are bad
    lo, hi, bad = 0, len(log), r
    while hi - lo > 1:
        mid = (lo + hi) // 2
        r = run(mid)
        if r.status == "differ":
            hi, bad = mid, r
        else:
            lo = mid
    rec = log[hi - 1]
    return BadPass(rec["n"], rec["name"], rec, bad, tried)
