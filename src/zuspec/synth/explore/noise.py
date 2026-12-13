"""Noise driver for phase-0 of the implementation-option exploration.

For one design, rung and PDK, run k replicates: replicate 0 is the design
itself (seed 0), replicates 1..k-1 are perturbed copies made by
:func:`zuspec.synth.explore.perturb.perturb` (renamed, reordered, IO
constraint jittered; existing copies are reused). For each replicate:

* F2/F3 (timing): find the minimum met clock period by bisection
  (met = wns >= 0), and record cell area at that met period.
* F1 (no timing): one run at the given period; record cells and depth.

The per-copy ``period_factor`` in perturb.json is *not* applied in the
bisection: the swept period replaces a fixed constraint, so jittering it
would only move the bisection's start point. It is applied only with
``--fixed`` (one run per replicate at period*factor).

Prints a Markdown table per (design, rung, pdk): median, min, max and
spread (max-min)/median of the min met period, area and runtime.

Usage::

    python -m zuspec.synth.explore.noise --db explore/db/explore.sqlite \\
        --flow examples/explore/rungs --design add32_ripple --rung F2 \\
        --pdk sky130hd -k 3 --period 1500
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from typing import Any, Callable, Dict, List, Optional

from .db import ExploreDB
from . import evaluate as _ev
from . import perturb as _pt


def replicate_names(flow_dir: str, design: str, k: int) -> List[Dict[str, Any]]:
    """Return [{name, seed, period_factor}] for k replicates (0 = original)."""
    out = [{"name": design, "seed": 0, "period_factor": 1.0}]
    for seed in range(1, k):
        name = "%s__p%d" % (design, seed)
        d = os.path.join(flow_dir, "designs", name)
        if not os.path.isdir(d):
            _pt.perturb(flow_dir, design, seed)
        pf = 1.0
        pj = os.path.join(d, "perturb.json")
        if os.path.isfile(pj):
            with open(pj) as f:
                pf = float(json.load(f).get("period_factor", 1.0))
        out.append({"name": name, "seed": seed, "period_factor": pf})
    return out


def _met(e: Dict[str, Any]) -> bool:
    w = e.get("wns_ps")
    return e.get("status") == "ok" and w is not None and w >= 0


def min_period(run: Callable[[int], Dict[str, Any]], start: int,
               tol: float = 0.02, max_evals: int = 6) -> Dict[str, Any]:
    """Bisect for the minimum met period.

    ``run(period)`` returns an evaluation dict (wns_ps, cell_area_um2,
    runtime_s, status). Starts at ``start``, probes ``ceil(start - wns)``,
    brackets, probes tol below the met end, then bisects until
    hi-lo <= tol*hi+1 or max_evals runs.
    Returns {min_period_ps, area_um2, cells, evals, runtime_s, met_eval}.
    """
    evals: List[tuple] = []

    def go(p: int) -> Dict[str, Any]:
        p = max(1, int(round(p)))
        for q, e in evals:
            if q == p:
                return e
        e = run(p)
        evals.append((p, e))
        return e

    lo: Optional[int] = None   # highest known failing period
    hi: Optional[int] = None   # lowest known met period
    e = go(start)
    if _met(e):
        hi = start
    else:
        lo = start
    w = e.get("wns_ps")
    # Probe the period the first run says it achieves (ceil: met by STA).
    p = int(math.ceil(start - w)) if w is not None else start
    if p != start and p > 0:
        e = go(p)
        if _met(e):
            hi = p if hi is None else min(hi, p)
        else:
            lo = p if lo is None else max(lo, p)
    # Expand by steps of 5 %, 10 %, 20 % ... until both ends are known.
    step = 0.05
    while (lo is None or hi is None) and len(evals) < max_evals:
        if hi is None:
            p = int(math.ceil(lo * (1 + step)))
        else:
            p = int(math.floor(hi * (1 - step)))
        e = go(p)
        if _met(e):
            hi = p if hi is None else min(hi, p)
        else:
            lo = p if lo is None else max(lo, p)
        step *= 2

    def wide():
        return (lo is not None and hi is not None and hi - lo > tol * hi + 1)

    # One probe at tol below the met period: without timing-driven
    # synthesis (slack linear in the period) it fails and closes the bracket.
    if wide() and len(evals) < max_evals:
        p = int(math.floor(hi * (1 - tol)))
        e = go(p)
        if _met(e):
            hi = p
        else:
            lo = max(lo, p)
    while wide() and len(evals) < max_evals:
        p = (lo + hi) // 2
        e = go(p)
        if _met(e):
            hi = p
        else:
            lo = p
    met_e = next((e for q, e in evals if q == hi), None) if hi is not None else None
    return {"min_period_ps": hi, "lo_fail_ps": lo,
            "area_um2": met_e.get("cell_area_um2") if met_e else None,
            "cells": met_e.get("cell_count") if met_e else None,
            "evals": len(evals),
            "runtime_s": sum((e.get("runtime_s") or 0.0) for _, e in evals),
            "met_eval": met_e}


def noise(db: ExploreDB, flow_dir: str, design: str, rung: str, pdk: str,
          k: int, period: int, fixed: bool = False, tol: float = 0.02,
          max_evals: int = 6, log=None) -> List[Dict[str, Any]]:
    """Run k replicates; return one result dict per replicate."""
    flow_dir = os.path.abspath(flow_dir)
    rows = []
    for r in replicate_names(flow_dir, design, k):
        def run(p, r=r):
            e, _hit = _ev.evaluate(db, flow_dir, r["name"], rung, pdk, p, seed=r["seed"])
            if log:
                log("  %s %s %s p=%d wns=%s area=%s status=%s" % (
                    r["name"], rung, pdk, p, e.get("wns_ps"),
                    e.get("cell_area_um2"), e.get("status")))
            return e
        if rung == "F1" or fixed:
            p = int(round(period * r["period_factor"])) if fixed else period
            e = run(p)
            res = {"min_period_ps": None, "area_um2": e.get("cell_area_um2"),
                   "cells": e.get("cell_count"), "depth": e.get("logic_depth"),
                   "wns_ps": e.get("wns_ps"), "period_ps": p, "evals": 1,
                   "runtime_s": e.get("runtime_s") or 0.0}
        else:
            res = min_period(run, period, tol, max_evals)
            res.pop("met_eval", None)
        res.update(name=r["name"], seed=r["seed"])
        rows.append(res)
    return rows


def _stats(vals: List[float]) -> Optional[Dict[str, float]]:
    v = [x for x in vals if x is not None]
    if not v:
        return None
    med = statistics.median(v)
    return {"median": med, "min": min(v), "max": max(v), "n": len(v),
            "spread_pct": 100.0 * (max(v) - min(v)) / med if med else 0.0}


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = ("min_period_ps", "area_um2", "cells", "runtime_s")
    if any("depth" in r for r in rows):
        keys += ("depth",)
    return {kk: _stats([r.get(kk) for r in rows]) for kk in keys}


def table(results: List[tuple]) -> str:
    """results: [(design, rung, pdk, k, summary)] -> Markdown table."""
    def f(s, nd=0):
        if s is None:
            return "-"
        fmt = "%%.%df" % nd
        return "%s [%s, %s] %.1f%%" % (fmt % s["median"], fmt % s["min"],
                                       fmt % s["max"], s["spread_pct"])
    lines = ["| design | rung | pdk | k | min met period ps | area um2 | cells | depth | runtime s/replicate |",
             "|---|---|---|---|---|---|---|---|---|"]
    for d, rung, pdk, k, s in results:
        rt = s.get("runtime_s")
        lines.append("| %s | %s | %s | %d | %s | %s | %s | %s | %s |" % (
            d, rung, pdk, k, f(s.get("min_period_ps")), f(s.get("area_um2"), 1),
            f(s.get("cells")), f(s.get("depth")),
            ("%.1f" % rt["median"]) if rt else "-"))
    lines.append("")
    lines.append("Cells: median [min, max] spread, spread = (max-min)/median.")
    return "\n".join(lines)


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m zuspec.synth.explore.noise")
    ap.add_argument("--db", required=True)
    ap.add_argument("--flow", required=True)
    ap.add_argument("--design", required=True, nargs="+")
    ap.add_argument("--rung", required=True, nargs="+", choices=sorted(_ev.RUNG_TASK))
    ap.add_argument("--pdk", default="sky130hd", choices=sorted(_ev.PDK_TASK))
    ap.add_argument("-k", type=int, default=10, help="replicates (incl. original)")
    ap.add_argument("--period", type=int, default=1500, help="start period, ps")
    ap.add_argument("--fixed", action="store_true",
                    help="one run per replicate at period*period_factor (no bisection)")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--max-evals", type=int, default=6)
    ap.add_argument("--json", help="write per-replicate rows here")
    ap.add_argument("-v", action="store_true", help="log each evaluation to stderr")
    a = ap.parse_args(argv)
    log = (lambda m: print(m, file=sys.stderr, flush=True)) if a.v else None
    results, dump = [], []
    with ExploreDB(a.db) as db:
        for d in a.design:
            for rung in a.rung:
                rows = noise(db, a.flow, d, rung, a.pdk, a.k, a.period,
                             a.fixed, a.tol, a.max_evals, log)
                results.append((d, rung, a.pdk, a.k, summarize(rows)))
                dump.append({"design": d, "rung": rung, "pdk": a.pdk, "rows": rows})
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dump, f, indent=1)
    print(table(results))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
