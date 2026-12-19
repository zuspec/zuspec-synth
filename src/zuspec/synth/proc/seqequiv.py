"""Unbounded sequential equivalence of two netlists (synthesis-algorithms
plan E4).

:func:`prove` puts *before* (a netlist before optimization) and *after* (the
same design after it) side by side in a :func:`~.miter.miter` on shared
inputs, keeps only the ``eq_<port>`` checks (and ``eq_wire_<n>`` for each
wire both keep: run netlists drive their ports through wires), and runs signal correspondence
(:func:`~.seqcorr.correspond`) on the product machine. Correspondence finds
an inductive invariant: classes of signals equal in every state reachable
from reset. When every check bit falls in the constant-1 class, the two
netlists drive every output the same in every reachable state, whatever the
inputs: equivalence, unbounded (van Eijk's method). The equalities between
the two sides' registers and internal signals are the strengthening that
makes the checks inductive; nothing has to be given by hand.

Correspondence is sound but incomplete: a check it cannot prove is left
"unknown". :func:`prove` then runs :func:`~.equiv.check_bounded` from reset
to look for a real difference ("differ", with the inputs that show it).
"""
from __future__ import annotations

import os
import time
from typing import Optional

from .equiv import EquivResult, check_bounded
from . import term as T
from .miter import miter
from .seqcorr import correspond, from_netlist


def build_miter(before, after, invariants=None):
    """(miter Netlist, number of checks): the ``eq_`` checks (outputs, then
    ``eq_wire_<n>`` for each wire both sides keep) come first, then the
    ``inv_`` candidates. *invariants*: as for :func:`prove`. The checks are
    what must hold; to hand the miter to another prover (SymbiYosys), keep
    only the first *n* outputs."""
    if invariants is None:
        w = {r.name: r.w for r in before.regs}
        invariants = [(f"{g.reg}[{g.bit}]", g.invariant(w.__getitem__))
                      for g in getattr(after, "merges", ())]
    m = miter(before, after, invariants)
    # the invariants are candidates (correspondence proves or drops them);
    # the eq_ checks are what must hold
    # ports a front end drives through named wires (run netlists): compare
    # the wires both sides keep
    wa = dict(before.wires)
    weq = [(f"eq_wire_{n}", T.eq(T.var("a__" + n, wa[n].w), T.var("b__" + n, t.w)))
           for n, t in after.wires if n in wa and wa[n].w == t.w]
    m.outputs = [(n, t) for n, t in m.outputs if n.startswith("eq_")] + weq + \
        [(n, t) for n, t in m.outputs if n.startswith("inv_")]
    n_eq = sum(1 for n, _ in m.outputs if n.startswith("eq_"))
    return m, n_eq


def prove(before, after, *, invariants=None, bmc_k: int = 8,
          timeout_s: Optional[float] = None, log=None, **corr_kw) -> EquivResult:
    """*after* against *before*: "equal" (every output, unbounded), "differ"
    (a bounded counterexample from reset), or "unknown" (the checks left
    unproved in ``points``). *invariants*: (label, 1-bit term over
    *before*'s signals) added as candidates; by default obsmerge's
    (``after.merges``), which hold only while the merged bit is live, so no
    equivalence class can express them. *corr_kw* go to
    :func:`~.seqcorr.correspond`."""
    t0 = time.monotonic()
    names = {n for n, _ in after.outputs}
    missing = [n for n, _ in before.outputs if n not in names]
    if missing:
        return EquivResult("differ", points=[f"output {n} missing" for n in missing],
                           seconds=time.monotonic() - t0)
    m, n_eq = build_miter(before, after, invariants)
    g, _bl = from_netlist(m)
    # from_netlist also lists wires and instance pins; the checks come first
    checks = g.outputs[:n_eq]
    # a proof needs every candidate decided: a query limit only splits
    # batches and drops true pairs (rpc4: batch 1, no end in 560 s; without
    # the limit 535 s, nothing refuted). $ZS_SEQCORR_PAIR_CONF/_QUERY_S win.
    if not os.environ.get("ZS_SEQCORR_PAIR_CONF"):
        corr_kw.setdefault("pair_conf", 0)
    if not os.environ.get("ZS_SEQCORR_QUERY_S"):
        corr_kw.setdefault("query_s", 0)
    res = correspond(g, [m.reset] if m.reset else [], log=log, **corr_kw)
    rm = res.rep_map()
    open_ = []
    for n, lit in checks:
        node = lit >> 1
        v = rm[node] ^ (lit & 1) if node in rm else lit
        if v != 1:
            open_.append(n)
    notes = [f"signal correspondence: {len(res.classes)} classes, "
             f"{len(g.flops)} register bits, {len(checks)} checks"]
    if not open_:
        return EquivResult("equal", compared=len(checks), notes=notes + ["unbounded"],
                           seconds=time.monotonic() - t0)
    left = None if timeout_s is None else max(1.0, timeout_s - (time.monotonic() - t0))
    b = check_bounded(before, after, k=bmc_k, timeout_s=left)
    if b.status == "differ":
        b.notes = notes + b.notes
        b.seconds = time.monotonic() - t0
        return b
    return EquivResult("unknown", points=open_, compared=len(checks),
                       notes=notes + [f"not inductive; {b.describe(False)}"],
                       cycles=b.cycles, seconds=time.monotonic() - t0)


def prove_sby(before, after, workdir, *, engine: str = "abc pdr",
              timeout_s: Optional[float] = None, invariants=None,
              aigsmt: str = "boolector", depth: int = 20, strengthen=None,
              keep_equal: bool = False):
    """The same question as :func:`prove`, asked of SymbiYosys (an independent
    check): the miter's checks (only; the ``inv_`` candidates are dropped)
    are asserted after reset, unbounded with ``abc pdr``. Writes the miter,
    wrapper and ``eq.sby`` in *workdir*, runs ``sby -f eq.sby`` there.
    Returns (status, seconds): status "PASS", "FAIL", or sby's last line
    (timeout, error).

    For k-induction (``engine="smtbmc boolector"``, small ``depth``): the
    checks rarely are inductive alone, so they can be strengthened by more
    asserts (proved with them, by the same induction): ``keep_equal`` asserts
    every register both sides keep (same name and width) equal;
    ``strengthen``: (name, 1-bit term) pairs over *before*'s registers and the
    registers only *after* has (count relations: the new flag). A PASS
    proves the checks and the strengthening together (fw-hdl-gpform 17.2c)."""
    import os
    import subprocess
    from .emit import emit_verilog
    from .miter import sby

    t0 = time.monotonic()
    m, n_eq = build_miter(before, after, invariants)
    m.outputs = m.outputs[:n_eq]
    if keep_equal or strengthen:
        from . import term as T
        bw = {r.name: r.w for r in before.regs}
        aw = {r.name: r.w for r in after.regs}
        if keep_equal:
            m.outputs += [(f"inv_req_{n}", T.eq(T.var("a__" + n, w), T.var("b__" + n, w)))
                          for n, w in bw.items() if aw.get(n) == w]
        sub = {T.var(n, w): T.var("a__" + n, w) for n, w in bw.items()}
        sub.update({T.var(n, w): T.var("b__" + n, w) for n, w in aw.items() if n not in bw})
        memo: dict = {}
        m.outputs += [(f"inv_s_{name}", T.substitute(t, sub, memo)) for name, t in (strengthen or ())]
    os.makedirs(workdir, exist_ok=True)
    with open(os.path.join(workdir, "miter.v"), "w") as f:
        f.write(emit_verilog(m))
    top, text = sby(m, ["miter.v"], engine=engine, depth=depth)
    # abc's counterexample is replayed through an SMT solver; sby's default
    # (yices) is not always installed
    text = text.replace("[options]\n", f"[options]\naigsmt {aigsmt}\n", 1)
    with open(os.path.join(workdir, "miter_top.sv"), "w") as f:
        f.write(top)
    with open(os.path.join(workdir, "eq.sby"), "w") as f:
        f.write(text)
    try:
        r = subprocess.run(["sby", "-f", "eq.sby"], cwd=workdir, capture_output=True,
                           text=True, timeout=timeout_s)
        out = r.stdout
    except subprocess.TimeoutExpired:
        return "timeout", time.monotonic() - t0
    for st in ("PASS", "FAIL"):
        if f"DONE ({st}" in out:
            return st, time.monotonic() - t0
    last = [ln for ln in out.splitlines() if ln.strip()]
    return (last[-1] if last else f"sby exit {r.returncode}"), time.monotonic() - t0
