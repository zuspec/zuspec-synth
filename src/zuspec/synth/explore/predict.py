"""18.4: predict a move set's area, cycles and period from measured points, with error bands.

Points are loop records ({opts, target, area, period, cyc_p70, check, paths}); "paths" (18.3) is the
top-20 endpoint groups [[group, arrival_ns, slack_ns, n, start group], ...] of the scored netlist.

- Area and cycles: per-move additive table. A move's effect is the median % change it caused over all
  measured (base, base+move) pairs at equal synthesis target ("contexts").
- Period (default, 18.4b): per-move median % change, combined "overlap"-wise (both better -> the better,
  both worse -> the worse, else the sum). Bands come from this model.
- period_paths (explanation only; worse in LOO): per-move, per-path-group slack delta (ns, median over contexts). A set's slack on a group is the
  base slack plus the moves' deltas, combined "overlap"-wise (two moves that both shorten a group give the
  larger shortening, not the sum); the predicted period moves with the worst group: max over groups.
  Groups below the top 20 are bounded by the 20th group's slack.
- Overrides: two moves that realize the same channel end (``cstate:wr_sts.sts`` + ``rate:wr_sts.b>sts``) do
  not add; :func:`overrides` lists them from the move names alone, and predictions flag them.
- Error bands: leave-one-out over contexts, p90 |error| in percentage points per move class and metric.

``python -m zuspec.synth.explore.predict <points.jsonl>`` prints the LOO and pair evaluations.
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import re
import statistics as st
import sys
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

METRICS = ("area", "cyc_p70", "period", "t70")
Key = Tuple[FrozenSet[str], float]


# ---------------------------------------------------------------------------- data
def load(path: str) -> Dict[Key, Dict[str, Any]]:
    """Distinct passing points keyed by (frozenset(opts), target); later records win."""
    pts: Dict[Key, Dict[str, Any]] = {}
    for line in open(path):
        try:
            p = json.loads(line)
        except ValueError:
            continue
        if p.get("check") != "pass" or p.get("target") is None:
            continue
        if any(p.get(m) is None for m in ("area", "period", "cyc_p70")):
            continue
        p = dict(p)
        p.setdefault("t70", p["period"] * p["cyc_p70"])
        pts[(frozenset(p["opts"]), p["target"])] = p
    return pts


def pct(a: float, b: float) -> float:
    return 100.0 * (b - a) / a


def cls(move: str) -> str:
    return move.split(":")[0]


def q(xs: Sequence[float], f: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * f
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ---------------------------------------------------------------------------- overrides
def ends(move: str) -> FrozenSet[Tuple[str, str]]:
    """Channel ends a move realizes: (module, channel); ('<m>', '*') for a whole-module move."""
    c, _, body = move.partition(":")
    if c in ("cstate", "state", "slot1", "depth"):
        m, _, ch = body.split("=")[0].partition(".")
        return frozenset({(m, ch)}) if ch else frozenset()
    if c == "rate" and "." in body:
        m, _, rest = body.partition(".")
        a, _, b = rest.partition(">")
        return frozenset((m, x) for x in (a, b) if x)
    if c == "norate":
        return frozenset({(body, "*")})
    return frozenset()


def overrides(moves: Iterable[str]) -> List[Tuple[str, str]]:
    """Pairs of moves that realize the same channel end (their effects do not add)."""
    ms = sorted(set(moves))
    out = []
    for a, b in itertools.combinations(ms, 2):
        ea, eb = ends(a), ends(b)
        if ea & eb or any(ch == "*" and any(m == m2 for m2, _ in eb) for m, ch in ea) \
                or any(ch == "*" and any(m == m2 for m2, _ in ea) for m, ch in eb):
            if cls(a) != "norate" or cls(b) == "rate":
                out.append((a, b))
    return out


# ---------------------------------------------------------------------------- path deltas
def _key_reg(g: str) -> str:
    """Register-level key that survives renames: drop pipeline copies (``_cz3``), split-register
    suffixes (``issue_aw_q_len`` -> ``issue_aw``), slot indices and port fields."""
    g = re.sub(r"_cz\d+$", "", g)
    g = re.sub(r"_q_\w+$", "", g)
    g = re.sub(r" slot \d+ \.\w+$", "", g)
    return g


def _key_block(g: str) -> str:
    """Block-level key: the engine's state / port logic, or "io" for top-level ports."""
    m = re.match(r"^(\S+ \S+)\.run (state|port)", g)
    return f"{m.group(1)} {m.group(2)}" if m else "io"


GROUPINGS = {"exact": lambda g: g, "reg": _key_reg, "block": _key_block}
GROUPING = "block"     # 18.4b: best of exact/reg/block for the paths model (still worse than overlap%)


def _slacks(p: Dict[str, Any]) -> Tuple[Dict[str, float], float]:
    """{group: slack} and the floor (the 20th group's slack: unlisted groups are at least this).
    Groups are merged by ``GROUPINGS[GROUPING]`` (worst slack per merged key)."""
    rows = p.get("paths") or []
    kf = GROUPINGS[GROUPING]
    g: Dict[str, float] = {}
    for r in rows:
        k = kf(r[0])
        g[k] = min(g[k], float(r[2])) if k in g else float(r[2])
    floor = max(float(r[2]) for r in rows) if rows else 0.0
    return g, floor


def path_delta(base: Dict[str, Any], after: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """Per-group slack change (ns) from base to after; None when either lacks paths. A group the move
    creates (absent from base: often a renamed register) is keyed "+<group>"; its delta is vs base's floor."""
    if not base.get("paths") or not after.get("paths"):
        return None
    gb, fb = _slacks(base)
    ga, fa = _slacks(after)
    d = {}
    for g in set(gb) | set(ga):
        d[g if g in gb else "+" + g] = ga.get(g, max(fa, gb.get(g, fb))) - gb.get(g, fb)
    return d


def overlap(a: float, b: float) -> float:
    """Combine two moves' effects on one quantity: both better -> the better; both worse -> the worse."""
    if a < 0 and b < 0:
        return min(a, b)
    if a > 0 and b > 0:
        return max(a, b)
    return a + b


def combine_paths(ds: Sequence[Dict[str, float]], worst: Optional[str] = None) -> Dict[str, float]:
    """Overlap-combine per-group deltas. A group one move creates ("+g") also gets the other moves'
    shift of the base's worst group ``worst``: it usually replaces that logic under a new name."""
    out: Dict[str, float] = {}
    for d in ds:
        for g, v in d.items():
            out[g] = overlap(out[g], v) if g in out else v
    for i, d in enumerate(ds):
        sh = 0.0
        for j, o in enumerate(ds):
            if j != i and worst in o:
                sh = overlap(sh, o[worst]) if sh else o[worst]
        for g in d:
            if g.startswith("+") and sh:
                out[g] = out[g] + sh
    res: Dict[str, float] = {}
    for g, v in sorted(out.items()):     # "g" and "+g" (new in some contexts): keep the worse
        k = g.lstrip("+")
        res[k] = min(res[k], v) if k in res else v
    return res


def period_from_paths(base: Dict[str, Any], dpath: Dict[str, float]) -> float:
    """Base period moved by the change in worst slack after applying per-group slack deltas."""
    gb, fb = _slacks(base)
    w0 = min(gb.values())
    w1 = min([gb.get(g, fb) + v for g, v in dpath.items()] + [s for g, s in gb.items() if g not in dpath])
    return base["period"] - (w1 - w0)


# ---------------------------------------------------------------------------- model
class Context(collections.namedtuple("Context", "move target base after")):
    """One measured (base, base+move) pair at equal target; base/after are point keys."""


def contexts(pts: Dict[Key, Dict[str, Any]]) -> List[Context]:
    out = []
    for (s, t) in pts:
        for m in s:
            b = (s - {m}, t)
            if b in pts:
                out.append(Context(m, t, b, (s, t)))
    return out


class Model:
    """Per-move tables from contexts; ``predict`` combines them for a set of added moves."""

    def __init__(self, pts: Dict[Key, Dict[str, Any]]):
        self.pts = pts
        self.ctx = contexts(pts)
        self.by_move: Dict[str, List[Context]] = collections.defaultdict(list)
        for c in self.ctx:
            self.by_move[c.move].append(c)
        self.bands: Dict[str, Dict[str, float]] = {}

    def effect(self, move: str, exclude: Iterable[Key] = ()) -> Optional[Dict[str, Any]]:
        """{area, cyc_p70: median %, paths: {group: median slack delta}, n} or None if unseen."""
        ex = set(exclude)
        cs = [c for c in self.by_move.get(move, []) if c.after not in ex and c.base not in ex]
        if not cs:
            return None
        e: Dict[str, Any] = {"n": len(cs)}
        for k in ("area", "cyc_p70", "period"):
            e[k] = st.median(pct(self.pts[c.base][k], self.pts[c.after][k]) for c in cs)
        pd = [d for d in (path_delta(self.pts[c.base], self.pts[c.after]) for c in cs) if d is not None]
        if pd:
            gs = set().union(*pd)
            # a group absent from a context's delta did not move there: count it as 0
            e["paths"] = {g: st.median(d.get(g, 0.0) for d in pd) for g in gs}
        return e

    def predict(self, base: Dict[str, Any], moves: Iterable[str], exclude: Iterable[Key] = (),
                effects: Optional[Dict[str, Dict[str, Any]]] = None, shift: bool = False,
                hybrid: bool = False) -> Dict[str, Any]:
        """Predict base + moves (same target). ``effects`` overrides the learned per-move effects
        (e.g. measured singles). Returns metrics, missing moves, overrides and bands.
        Period is the whole-period overlap model ("overlap%"); the per-path-group estimate is kept as
        ``period_paths`` for explanation. ``hybrid=True`` restores the 18.4a choice (paths unless renamed)."""
        moves = sorted(set(moves))
        es, missing = {}, []
        for m in moves:
            e = (effects or {}).get(m) or self.effect(m, exclude)
            (es.__setitem__(m, e) if e else missing.append(m))
        r: Dict[str, Any] = {"missing": missing, "overrides": overrides(list(base["opts"]) + moves)}
        r["overrides"] = [o for o in r["overrides"] if o[0] in moves or o[1] in moves]
        for k in ("area", "cyc_p70"):
            r[k] = base[k] * (1 + sum(e[k] for e in es.values()) / 100.0)
        dp = 0.0
        for e in es.values():
            dp = overlap(dp, e["period"]) if dp else e["period"]
        r["period"] = r["period_pct"] = base["period"] * (1 + dp / 100.0)
        r["period_model"] = "overlap%"
        pds = [e["paths"] for e in es.values() if e.get("paths") is not None]
        if base.get("paths") and pds and len(pds) == len(es):
            gb, fb = _slacks(base)
            w0 = min(gb.values())
            r["period_paths"] = period_from_paths(base, combine_paths(pds, min(gb, key=gb.get) if shift else None))
            # a move whose worst path lands on a group the base does not have (a renamed or new register)
            # cannot be lined up with the other moves' groups: keep the whole-period overlap model then
            r["renamed"] = sorted(g[1:] for d in pds for g, v in d.items() if g.startswith("+") and fb + v <= w0 + 0.05)
            if hybrid and (not r["renamed"] or len(pds) == 1):
                r["period"], r["period_model"] = r["period_paths"], "paths"
        r["t70"] = r["period"] * r["cyc_p70"]
        if self.bands:
            r["band"] = {k: max(self.bands.get(cls(m), {}).get(k, float("nan")) for m in moves) if moves else 0.0
                         for k in METRICS}
        return r

    # ------------------------------------------------------------------ evaluation
    def loo(self, min_ctx: int = 3) -> Dict[str, Dict[str, List[float]]]:
        """Leave-one-out over contexts of moves seen >= min_ctx times: |error| pp per class and metric.
        Sets self.bands to the per-class p90."""
        errs: Dict[str, Dict[str, List[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
        for m, cs in self.by_move.items():
            if len(cs) < min_ctx:
                continue
            for c in cs:
                b, a = self.pts[c.base], self.pts[c.after]
                r = self.predict(b, [m], exclude=[c.after])
                if r["missing"]:
                    continue
                for k in METRICS:
                    errs[cls(m)][k].append(abs(pct(b[k], a[k]) - pct(b[k], r[k])))
                if "period_paths" in r:
                    errs[cls(m)]["period_paths"].append(abs(pct(b["period"], a["period"]) - pct(b["period"], r["period_paths"])))
        self.bands = {c: {k: q(v, 0.9) for k, v in d.items()} for c, d in errs.items()}
        return errs

    def quads(self) -> List[Tuple[str, str, Key, Key, Key, Key]]:
        """(a, b, base, base+a, base+b, base+a+b) keys, all measured at one target."""
        out = []
        for (s, t) in self.pts:
            for a, b in itertools.combinations(sorted(s), 2):
                k0, ka, kb = (s - {a, b}, t), (s - {b}, t), (s - {a}, t)
                if k0 in self.pts and ka in self.pts and kb in self.pts:
                    out.append((a, b, k0, ka, kb, (s, t)))
        return out

    def pair_eval(self) -> Dict[str, Any]:
        """Pair prediction errors (pp of base), excluding structural overrides:
        measured singles combined by paths / by overlap %, and table (LOO: the pair point excluded)."""
        res: Dict[str, List[float]] = collections.defaultdict(list)
        rows = []
        for a, b, k0, ka, kb, kab in self.quads():
            P0, Pa, Pb, Pab = (self.pts[k] for k in (k0, ka, kb, kab))
            if overrides([a, b]):
                continue
            meas = {}
            for m, Pm in ((a, Pa), (b, Pb)):
                meas[m] = {k: pct(P0[k], Pm[k]) for k in ("area", "cyc_p70", "period")}
                meas[m]["paths"] = path_delta(P0, Pm)
            actual = {k: pct(P0[k], Pab[k]) for k in METRICS}
            r = self.predict(P0, [a, b], effects=meas)
            rh = self.predict(P0, [a, b], effects=meas, hybrid=True)
            res["meas_hybrid_period"].append(abs(actual["period"] - pct(P0["period"], rh["period"])))
            for k in METRICS:
                res[f"meas_{k}"].append(abs(actual[k] - pct(P0[k], r[k])))
            if "period_paths" in r:
                res["meas_paths_only_period"].append(abs(actual["period"] - pct(P0["period"], r["period_paths"])))
                rs = self.predict(P0, [a, b], effects=meas, shift=True)
                res["meas_paths_shift_period"].append(abs(actual["period"] - pct(P0["period"], rs["period_paths"])))
            t = self.predict(P0, [a, b], exclude=[kab])
            if not t["missing"]:
                for k in METRICS:
                    res[f"table_{k}"].append(abs(actual[k] - pct(P0[k], t[k])))
            rows.append((a, b, k0[1], actual["period"], meas[a]["period"], meas[b]["period"],
                         pct(P0["period"], r["period"]), r["period_model"]))
        return {"errors": dict(res), "rows": rows}


def _summ(xs: Sequence[float]) -> str:
    return f"n={len(xs):4d} median {q(xs, .5):6.2f}  p90 {q(xs, .9):6.2f}  max {max(xs) if xs else float('nan'):6.2f}"


def report(path: str) -> str:
    pts = load(path)
    m = Model(pts)
    out = [f"points {len(pts)} (with paths {sum(1 for p in pts.values() if p.get('paths'))}), "
           f"contexts {len(m.ctx)}, moves {len(m.by_move)}"]
    errs = m.loo()
    out.append("\n## Leave-one-out, single moves (|error| pp; moves with >= 3 contexts)")
    for k in METRICS + ("period_paths",):
        out.append(f"{k:10s} {_summ([e for d in errs.values() for e in d[k]])}")
    out.append(f"\n{'class':8s} {'n':>4s} " + " ".join(f"{k + ' p90':>12s}" for k in METRICS))
    for c in sorted(errs, key=lambda c: -len(errs[c]['area'])):
        out.append(f"{c:8s} {len(errs[c]['area']):4d} " + " ".join(f"{m.bands[c][k]:12.2f}" for k in METRICS))
    pe = m.pair_eval()
    out.append("\n## Pairs (excluding structural overrides), |error| pp of base")
    for k in sorted(pe["errors"]):
        out.append(f"{k:40s} {_summ(pe['errors'][k])}")
    out.append("\nLargest period misses (measured singles, combined):")
    for a, b, t, act, da, db, pr, mod in sorted(pe["rows"], key=lambda r: -abs(r[3] - r[6]))[:10]:
        out.append(f"  t={t:<5} {a:26s} {b:26s} d(a)={da:+6.2f} d(b)={db:+6.2f} d(ab)={act:+6.2f} pred={pr:+6.2f} [{mod}]")
    out.append("\n## Period model choice (18.4b): |error| pp; default = overlap%, bands from it")
    global GROUPING
    keep = GROUPING
    try:
        out.append(f"{'overlap% single LOO':32s} {_summ([e for d in errs.values() for e in d['period']])}")
        out.append(f"{'overlap% pairs':32s} {_summ(pe['errors']['meas_period'])}")
        for g in GROUPINGS:
            GROUPING = g
            mg = Model(pts)
            eg = mg.loo()
            out.append(f"{'paths[' + g + '] single LOO':32s} {_summ([e for d in eg.values() for e in d['period_paths']])}")
            out.append(f"{'paths[' + g + '] pairs':32s} {_summ(mg.pair_eval()['errors']['meas_paths_only_period'])}")
    finally:
        GROUPING = keep
    return "\n".join(out)


if __name__ == "__main__":
    print(report(sys.argv[1]))
