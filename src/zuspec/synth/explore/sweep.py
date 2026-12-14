"""Sweep driver for phase 1 of the implementation-option exploration.

For one design with an option space (``designs/<d>/space.json``) and one
PDK, evaluate every legal configuration:

1. emit the variant copy ``designs/<d>__v<h>/`` (reused if present) and
   elaborate it once with iverilog; failures go to the DB ``illegal`` table
   and are skipped on later runs;
2. F2 with k replicates (the variant and its perturbed copies
   ``<variant>__p<seed>``), each a bisection for the minimum met period
   (:func:`zuspec.synth.explore.noise.min_period`); the point's figures are
   the replicate medians of min met period and area at that period;
3. F3 with k3 replicates only for points *near the F2 front*: a point is
   dropped when another point beats it on both period and area by more
   than the design's F2 band, among points with the same functional
   parameters (e.g. WIDTH; each group has its own front), on (period / bits_per_cycle, area), with
   bits_per_cycle from the variant's derived figures (default 1) (median over points of the replicate spread,
   per axis, at least ``--min-band`` percent).

Resumable: every evaluation is cached in the DB by key, so a rerun only
runs the tools for work not yet done. Stop rule: ``--budget-h`` hours of
tool time (cache misses only) per call; points are visited in a fixed
shuffled order, so a stopped sweep is a random sample, and the output
says how many points were covered.

Usage::

    python -m zuspec.synth.explore.sweep --db explore/db/explore.sqlite \\
        --flow examples/explore/rungs --design crcN --pdk sky130hd \\
        --period 1500 [--json out.json] [-v]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
from typing import Any, Dict, List, Optional

from .db import ExploreDB, canonical_json
from . import evaluate as _ev
from . import noise as _nz
from . import space as _sp


class Budget:
    """Tool time spent on cache misses, in seconds."""

    def __init__(self, limit_s: Optional[float]):
        self.limit_s = limit_s
        self.used_s = 0.0

    def over(self) -> bool:
        return self.limit_s is not None and self.used_s >= self.limit_s


# F3/F4 core utilization (percent); --util. Pin-limited designs (many I/O,
# little logic) need it low or IO placement fails (PPL-0024).
UTIL = 40


def replicates(db, flow_dir: str, name: str, rung: str, pdk: str, k: int,
               period: int, max_evals: int, budget: Budget, log=None
               ) -> List[Dict[str, Any]]:
    """k replicate bisections of one variant; one row per replicate."""
    rows = []
    for r in _nz.replicate_names(flow_dir, name, k):
        def run(p, r=r):
            e, hit = _ev.evaluate(db, flow_dir, r["name"], rung, pdk, p,
                                  core_utilization=UTIL, seed=r["seed"])
            if not hit:
                budget.used_s += e.get("runtime_s") or 0.0
            if log:
                log("  %s %s %s p=%d wns=%s area=%s%s" % (
                    r["name"], rung, pdk, p, e.get("wns_ps"),
                    e.get("cell_area_um2"), "" if hit else " (ran)"))
            return e
        res = _nz.min_period(run, period, max_evals=max_evals)
        res.pop("met_eval", None)
        res.update(name=r["name"], seed=r["seed"])
        rows.append(res)
    return rows


def at_period_rows(db, flow_dir: str, name: str, rung: str, pdk: str, k: int,
                   period: int, budget: Budget, log=None) -> List[Dict[str, Any]]:
    """k replicates, one run each at the fixed target period (no bisection)."""
    rows = []
    for r in _nz.replicate_names(flow_dir, name, k):
        e, hit = _ev.evaluate(db, flow_dir, r["name"], rung, pdk, period,
                              core_utilization=UTIL, seed=r["seed"])
        if not hit:
            budget.used_s += e.get("runtime_s") or 0.0
        if log:
            log("  %s %s %s p=%d %s wns=%s area=%s%s" % (
                r["name"], rung, pdk, period, e.get("status"), e.get("wns_ps"),
                e.get("cell_area_um2"), "" if hit else " (ran)"))
        rows.append({"name": r["name"], "seed": r["seed"], "status": e.get("status"),
                     "met": _nz._met(e), "wns_ps": e.get("wns_ps"),
                     "area_um2": e.get("cell_area_um2"), "cells": e.get("cell_count"),
                     "runtime_s": e.get("runtime_s")})
    return rows


def at_period_summary(rows: List[Dict[str, Any]], period: int,
                      bpc: float = 1.0) -> Dict[str, Any]:
    """Medians at a fixed period. A point is feasible when most replicates
    meet it; only feasible points get ``time`` (so only they enter fronts)."""
    met = [r for r in rows if r["met"]]
    area = [r["area_um2"] for r in rows if r["area_um2"] is not None]
    wns = [r["wns_ps"] for r in rows if r["wns_ps"] is not None]
    feas = 2 * len(met) > len(rows)
    out: Dict[str, Any] = {"k": len(rows), "met": len(met), "feasible": feas,
                           "timeouts": sum(r["status"] == "timeout" for r in rows),
                           "period": period,
                           "wns": statistics.median(wns) if wns else None,
                           "area": statistics.median(area) if area else None,
                           "area_spread_pct": (100.0 * (max(area) - min(area)) / statistics.median(area)
                                               if len(area) > 1 and statistics.median(area) else None),
                           "period_spread_pct": 0.0, "time_spread_pct": 0.0}
    out["time"] = period / bpc if feas else None
    return out


def load_prior(paths: List[str]) -> Dict[str, float]:
    """Variant name -> F2 min met period from earlier (bisection) sweep JSONs."""
    out: Dict[str, float] = {}
    for pth in paths:
        with open(pth) as f:
            for p in json.load(f).get("points", []):
                v = (p.get("F2") or {}).get("period")
                if v:
                    out[p["name"]] = v
    return out


def point_summary(rows: List[Dict[str, Any]], bpc: float = 1.0) -> Dict[str, Any]:
    """Replicate medians. ``time`` = period / bits_per_cycle (the front's axis)."""
    s = _nz.summarize(rows)
    out: Dict[str, Any] = {"k": len(rows)}
    for key, short in (("min_period_ps", "period"), ("area_um2", "area")):
        st = s.get(key)
        out[short] = st["median"] if st else None
        out[short + "_spread_pct"] = st["spread_pct"] if st else None
    out["time"] = out["period"] / bpc if out["period"] is not None else None
    out["time_spread_pct"] = out["period_spread_pct"]
    return out


def bits_per_cycle(flow_dir: str, name: str) -> float:
    vj = _sp.read_variant(flow_dir, name) or {}
    return float((vj.get("derived") or {}).get("bits_per_cycle", 1) or 1)


def band(points: List[Dict[str, Any]], fid: str, min_band: float) -> Dict[str, float]:
    """Per-axis band (percent): median replicate spread over points."""
    b = {}
    for ax in ("time", "area"):
        v = [p[fid][ax + "_spread_pct"] for p in points
             if p.get(fid) and p[fid].get(ax + "_spread_pct") is not None]
        b[ax] = max(min_band, statistics.median(v) if v else 0.0)
    return b


def near_front(points: List[Dict[str, Any]], fid: str, b: Dict[str, float]) -> List[bool]:
    """True where no other point of the same group (same functional
    parameters) beats this one on both axes by more than the band."""
    def ok(p):
        s = p.get(fid)
        return s is not None and s["time"] is not None and s["area"] is not None
    out = []
    for p in points:
        if not ok(p):
            out.append(False)
            continue
        sp = p[fid]
        dom = False
        for q in points:
            if q is p or not ok(q) or q.get("group") != p.get("group"):
                continue
            sq = q[fid]
            if (sq["time"] * (1 + b["time"] / 100.0) < sp["time"]
                    and sq["area"] * (1 + b["area"] / 100.0) < sp["area"]):
                dom = True
                break
        out.append(not dom)
    return out


def pareto(points: List[Dict[str, Any]], fid: str) -> List[bool]:
    """Strict Pareto front (no band) on median time and area."""
    return near_front(points, fid, {"time": 0.0, "area": 0.0})


def sweep(db: ExploreDB, flow_dir: str, design: str, pdk: str, period: int,
          k2: int = 3, k3: int = 5, max_evals2: int = 6, max_evals3: int = 10,
          budget_h: Optional[float] = 2.0, min_band: float = 1.0,
          fixed: Optional[Dict[str, Any]] = None, f3: bool = True,
          order_seed: int = 1, log=None, at_period: bool = False,
          prior: Optional[Dict[str, float]] = None, prior_slack: float = 1.25
          ) -> Dict[str, Any]:
    """With ``at_period`` every run is at ``period`` (area at a target
    period) instead of a min-period bisection; configs whose ``prior`` min
    period exceeds ``prior_slack`` * period are skipped (listed in
    ``skipped``) as known infeasible."""
    flow_dir = os.path.abspath(flow_dir)
    sp = _sp.Space.load(flow_dir, design)
    db.add_space(design, sp.sha256, sp.doc)
    bad = {canonical_json(i["choices"]) for i in db.illegal(sp.sha256)}
    pts = list(sp.points(fixed))
    random.Random(order_seed).shuffle(pts)
    budget = Budget(budget_h * 3600.0 if budget_h else None)
    points: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    n_illegal = 0
    for ch in pts:
        if canonical_json(ch) in bad:
            n_illegal += 1
            continue
        name = _sp.variant_name(design, ch)
        is_new = not os.path.isdir(os.path.join(flow_dir, "designs", name))
        name = _sp.emit_variant(flow_dir, design, ch, sp)
        if is_new:
            ok, msg = _sp.elaborate(flow_dir, name)
            if not ok:
                db.add_illegal(sp.sha256, ch, "elaborate", msg)
                n_illegal += 1
                continue
        if budget.over():
            break
        if at_period and prior and prior.get(name, 0) > prior_slack * period:
            skipped.append({"name": name, "prior_period": prior[name]})
            continue
        if log:
            log("%s %s F2" % (name, canonical_json(ch)))
        bpc = bits_per_cycle(flow_dir, name)
        if at_period:
            rows = at_period_rows(db, flow_dir, name, "F2", pdk, k2, period, budget, log)
            summ = at_period_summary(rows, period, bpc)
        else:
            rows = replicates(db, flow_dir, name, "F2", pdk, k2, period,
                              max_evals2, budget, log)
            summ = point_summary(rows, bpc)
        grp = canonical_json({n: ch[n] for n in sp.names("functional") if n in ch})
        points.append({"name": name, "choices": ch, "group": grp, "bits_per_cycle": bpc,
                       "F2": summ, "F2_rows": rows})
    b2 = band(points, "F2", min_band)
    near = near_front(points, "F2", b2)
    front2 = pareto(points, "F2")
    for p, n, f in zip(points, near, front2):
        p["near_front_F2"], p["front_F2"] = n, f
    if f3:
        for p in points:
            if not p["near_front_F2"] or budget.over():
                continue
            if log:
                log("%s F3" % p["name"])
            if at_period:
                rows = at_period_rows(db, flow_dir, p["name"], "F3", pdk, k3, period,
                                      budget, log)
                p["F3"], p["F3_rows"] = at_period_summary(rows, period, p["bits_per_cycle"]), rows
                continue
            start = int(round(p["F2"]["period"])) if p["F2"]["period"] else period
            rows = replicates(db, flow_dir, p["name"], "F3", pdk, k3, start,
                              max_evals3, budget, log)
            p["F3"], p["F3_rows"] = point_summary(rows, p["bits_per_cycle"]), rows
    f3pts = [p for p in points if p.get("F3")]
    b3 = band(f3pts, "F3", min_band) if f3pts else None
    if f3pts:
        for p, f in zip(f3pts, pareto(f3pts, "F3")):
            p["front_F3"] = f
    n_legal = len(pts) - n_illegal
    return {"design": design, "pdk": pdk, "period_ps": period, "k2": k2, "k3": k3,
            "space_sha256": sp.sha256, "points_total": len(pts),
            "illegal": n_illegal, "evaluated": len(points),
            "mode": "at_period" if at_period else "min_period", "skipped": skipped,
            "sampled": len(points) + len(skipped) < n_legal, "tool_time_s": budget.used_s,
            "band_F2_pct": b2, "band_F3_pct": b3, "points": points}


def table(res: Dict[str, Any]) -> str:
    def f(s, ax, nd=0):
        if not s or s.get(ax) is None:
            return "-"
        return ("%%.%df (%%.1f%%%%)" % nd) % (s[ax], s[ax + "_spread_pct"] or 0.0)
    lines = ["| config | F2 period ps | F2 ps/bit | F2 area um2 | front | F3 period ps | F3 ps/bit | F3 area um2 | F3 front |",
             "|---|---|---|---|---|---|---|---|---|"]
    pts = sorted(res["points"], key=lambda p: canonical_json(p["choices"]))
    for p in pts:
        fr = "yes" if p["front_F2"] else ("near" if p["near_front_F2"] else "")
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            " ".join("%s=%s" % kv for kv in sorted(p["choices"].items())),
            f(p["F2"], "period"), f(p["F2"], "time", 1), f(p["F2"], "area", 1), fr,
            f(p.get("F3"), "period"), f(p.get("F3"), "time", 1), f(p.get("F3"), "area", 1),
            "yes" if p.get("front_F3") else ""))
    lines.append("")
    b3 = res["band_F3_pct"]
    lines.append("%s %s @%d ps: %d/%d legal points evaluated%s, %d illegal; tool time %.0f s. "
                 "Medians of k2=%d (F2), k3=%d (F3) replicates, (spread). "
                 "Front on (period/bits_per_cycle, area). F2 band time %.1f%% area %.1f%%%s." % (
                     res["design"], res["pdk"], res["period_ps"], res["evaluated"],
                     res["points_total"] - res["illegal"],
                     " (SAMPLED: budget hit)" if res["sampled"] else "",
                     res["illegal"], res["tool_time_s"], res["k2"], res["k3"],
                     res["band_F2_pct"]["time"], res["band_F2_pct"]["area"],
                     ("; F3 band time %.1f%% area %.1f%%" % (b3["time"], b3["area"]))
                     if b3 else ""))
    if res.get("mode") == "at_period":
        lines.append("Mode at_period: every run at %d ps; F2 period column = target; "
                     "ps/bit shown only where most replicates meet it. Met (F2): %s. "
                     "Skipped as infeasible from prior: %s." % (
                         res["period_ps"],
                         ", ".join("%s %d/%d" % (p["name"].split("__")[-1], p["F2"]["met"], p["F2"]["k"])
                                   for p in pts) or "none",
                         ", ".join(q["name"].split("__")[-1] for q in res.get("skipped", [])) or "none"))
    return "\n".join(lines)


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m zuspec.synth.explore.sweep")
    ap.add_argument("--db", required=True)
    ap.add_argument("--flow", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--pdk", default="sky130hd", choices=sorted(_ev.PDK_TASK))
    ap.add_argument("--period", type=int, default=1500, help="start period, ps")
    ap.add_argument("--k2", type=int, default=3)
    ap.add_argument("--k3", type=int, default=5)
    ap.add_argument("--max-evals2", type=int, default=6)
    ap.add_argument("--max-evals3", type=int, default=10)
    ap.add_argument("--budget-h", type=float, default=2.0,
                    help="tool-time budget (cache misses) per call; 0 = none")
    ap.add_argument("--min-band", type=float, default=1.0, help="percent")
    ap.add_argument("--no-f3", action="store_true")
    ap.add_argument("--fix", nargs="*", default=[], metavar="NAME=VALUE")
    ap.add_argument("--json", help="write the full result here")
    ap.add_argument("--util", type=int, default=40,
                    help="F3 core utilization, percent (lower for pin-limited designs)")
    ap.add_argument("--timeout-s", type=float, default=900,
                    help="wall-clock limit per tool run (0: none); stored as timeout")
    ap.add_argument("--at-period", action="store_true",
                    help="run every config once per replicate at --period (no bisection)")
    ap.add_argument("--prior", nargs="*", default=[], metavar="SWEEP_JSON",
                    help="with --at-period: skip configs whose min period here > 1.25*period")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args(argv)
    global UTIL
    UTIL = a.util
    _ev.TIMEOUT_S = a.timeout_s or None
    fixed = {}
    for kv in a.fix:
        kk, v = kv.split("=", 1)
        try:
            fixed[kk] = json.loads(v)
        except ValueError:
            fixed[kk] = v
    log = (lambda m: print(m, file=sys.stderr, flush=True)) if a.v else None
    with ExploreDB(a.db) as db:
        res = sweep(db, a.flow, a.design, a.pdk, a.period, a.k2, a.k3,
                    a.max_evals2, a.max_evals3, a.budget_h or None, a.min_band,
                    fixed, not a.no_f3, log=log, at_period=a.at_period,
                    prior=load_prior(a.prior) if a.prior else None)
    res["util"] = UTIL
    res["timeout_s"] = _ev.TIMEOUT_S
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    print(table(res))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
