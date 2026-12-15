"""Studies: resumable searches over an option space (exploration.md §5, §7 2.1).

A *study* is one search for the best variant of a design at a target
period (objective: smallest F2 area among feasible points). Each proposal
the algorithm makes is a *trial*; trials point at the variant and at the
evaluations they used (by replicate name, seed, rung, PDK and period: the
``evaluation`` rows of those replicates in the same database).

The search calls an *oracle* for (choices, period) -> result:

- :class:`ReplayOracle` answers from cached at-period sweep JSONs
  (``explore/results/sweep/<d>_<pdk>_at<P>.json``); configs the sweep
  skipped as known infeasible (prior min period > 1.25 P) are infeasible.
- :class:`LiveOracle` runs the tools through ``evaluate`` (cache first),
  k replicates at the period, like ``sweep --at-period``.

Result dict: ``status`` (ok | skipped | illegal | missing | error),
``feasible`` (bool), ``area`` (median F2 um^2 or None), ``wns``, ``cost_s``
(tool seconds this answer costs when not cached), ``evals`` (list).

Resume: algorithms are deterministic given their seed and what they were
told, so a restarted study rebuilds the algorithm by replaying its stored
trials (ask must return the stored choices) and goes on from there. A trial
left ``running`` by a kill is evaluated again (the oracle's own cache makes
that cheap for a live oracle).

CLI::

    python -m zuspec.synth.explore.study --db explore/db/explore.sqlite \\
        run --name NAME --design addN --pdk sky130hd --period 4000 \\
        --fix WIDTH=16 --replay explore/results/sweep/addN_sky130hd_at4000.json \\
        [--algorithm random] [--seed 1] [--max-trials 8]
    python -m zuspec.synth.explore.study --db ... list
"""
from __future__ import annotations

import argparse
import datetime as _dt
import itertools
import json
import os
import random
import socket
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional

from .db import ExploreDB, canonical_json

INF = float("inf")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _alive(pid: Optional[int], host: str) -> Optional[bool]:
    """Is process ``pid`` on ``host`` still running? None when unknown
    (no pid recorded, or another host)."""
    if not pid or host != socket.gethostname():
        return None
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def study_state(row) -> str:
    """The study's state as listed: ``running`` turns ``stale`` when the
    recorded process is gone (killed without a chance to update the row)."""
    keys = row.keys()
    if row["state"] == "running" and "pid" in keys and \
            _alive(row["pid"], row["host"]) is False:
        return "stale"
    return row["state"]


def _name(design: str, choices: Dict[str, Any]) -> str:
    from .space import variant_name
    return variant_name(design, choices)


def score(result: Dict[str, Any]) -> float:
    """Objective to minimise: F2 area of a feasible point, else inf."""
    if result.get("feasible") and result.get("area") is not None:
        return float(result["area"])
    return INF


# -- oracles ---------------------------------------------------------------
class Oracle:
    def __call__(self, design: str, choices: Dict[str, Any],
                 period: int) -> Dict[str, Any]:
        raise NotImplementedError


class ReplayOracle(Oracle):
    """Answers from at-period sweep JSONs (any number, any designs/periods)."""

    def __init__(self, paths: Iterable[str], pdk: Optional[str] = None):
        self.pdk = pdk
        self.points: Dict[tuple, Dict[str, Any]] = {}
        for p in paths:
            with open(p) as f:
                d = json.load(f)
            if d.get("mode") != "at_period" or (pdk and d["pdk"] != pdk):
                continue
            per = int(d["period_ps"])
            for pt in d.get("points", []):
                self.points[(pt["name"], per)] = self._from_point(pt, d)
            for s in d.get("skipped", []):
                self.points[(s["name"], per)] = {
                    "status": "skipped", "feasible": False, "area": None,
                    "wns": None, "cost_s": 0.0, "evals": [],
                    "prior_period": s.get("prior_period")}

    @staticmethod
    def _from_point(pt: Dict[str, Any], d: Dict[str, Any]) -> Dict[str, Any]:
        f2 = pt.get("F2") or {}
        rows = pt.get("F2_rows") or []
        return {"status": "ok", "feasible": bool(f2.get("feasible")),
                "area": f2.get("area"), "wns": f2.get("wns"),
                "cost_s": sum(r.get("runtime_s") or 0.0 for r in rows),
                "evals": [{"name": r["name"], "seed": r["seed"], "rung": "F2",
                           "pdk": d["pdk"], "period": int(d["period_ps"])}
                          for r in rows]}

    def __call__(self, design, choices, period):
        r = self.points.get((_name(design, choices), int(period)))
        if r is None:
            return {"status": "missing", "feasible": False, "area": None,
                    "wns": None, "cost_s": 0.0, "evals": []}
        return dict(r)


class LiveOracle(Oracle):
    """Runs (or reuses) F2 evaluations: k replicates at the period."""

    def __init__(self, db: ExploreDB, flow_dir: str, pdk: str, k: int = 3,
                 timeout_s: Optional[float] = 600.0, log=None):
        self.db, self.flow_dir, self.pdk, self.k = db, os.path.abspath(flow_dir), pdk, k
        self.timeout_s, self.log = timeout_s, log

    def __call__(self, design, choices, period):
        from . import space as _sp
        from . import sweep as _sw
        sp = _sp.Space.load(self.flow_dir, design)
        if canonical_json(choices) in {canonical_json(i["choices"])
                                       for i in self.db.illegal(sp.sha256)}:
            return {"status": "illegal", "feasible": False, "area": None,
                    "wns": None, "cost_s": 0.0, "evals": []}
        name = _sp.variant_name(design, choices)
        is_new = not os.path.isdir(os.path.join(self.flow_dir, "designs", name))
        name = _sp.emit_variant(self.flow_dir, design, choices, sp)
        if is_new:
            ok, msg = _sp.elaborate(self.flow_dir, name)
            if not ok:
                self.db.add_illegal(sp.sha256, choices, "elaborate", msg)
                return {"status": "illegal", "feasible": False, "area": None,
                        "wns": None, "cost_s": 0.0, "evals": []}
        budget = _sw.Budget(None)
        rows = _sw.at_period_rows(self.db, self.flow_dir, name, "F2", self.pdk,
                                  self.k, int(period), budget, self.log)
        summ = _sw.at_period_summary(rows, int(period))
        return {"status": "ok", "feasible": bool(summ["feasible"]),
                "area": summ["area"], "wns": summ["wns"], "cost_s": budget.used_s,
                "evals": [{"name": r["name"], "seed": r["seed"], "rung": "F2",
                           "pdk": self.pdk, "period": int(period)} for r in rows]}


# -- algorithms ------------------------------------------------------------
class Algorithm:
    """ask() -> choices or None (space exhausted); tell(choices, result).
    Must be deterministic given (params, seed) and the sequence of tells."""

    def __init__(self, params: Dict[str, List[Any]], seed: int = 0):
        self.params = params
        self.seed = seed

    def all_points(self) -> List[Dict[str, Any]]:
        names = sorted(self.params)
        return [dict(zip(names, vs))
                for vs in itertools.product(*(self.params[n] for n in names))]

    def ask(self) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def tell(self, choices: Dict[str, Any], result: Dict[str, Any]) -> None:
        pass


class Exhaustive(Algorithm):
    def __init__(self, params, seed=0):
        super().__init__(params, seed)
        self._todo = self.all_points()

    def ask(self):
        return self._todo.pop(0) if self._todo else None


class RandomSearch(Exhaustive):
    """Uniform sampling without replacement."""

    def __init__(self, params, seed=0):
        super().__init__(params, seed)
        random.Random(seed).shuffle(self._todo)


def rank(result: Dict[str, Any]) -> tuple:
    """Total order on results for searches that need one: feasible points
    by area, then infeasible ones by how far they miss (wns), then the rest."""
    if score(result) < INF:
        return (0, float(result["area"]))
    w = result.get("wns")
    return (1, -float(w)) if w is not None else (2, 0.0)


def _key(choices: Dict[str, Any]) -> str:
    return canonical_json(choices)


class _Tracked(Algorithm):
    """Base for adaptive searches: remembers what was told, never proposes a
    point twice, and draws from one seeded RNG."""

    def __init__(self, params, seed=0):
        super().__init__(params, seed)
        self.names = sorted(params)
        self.points = self.all_points()
        self.rng = random.Random(seed)
        self.seen: Dict[str, tuple] = {}       # key -> rank
        self.results: Dict[str, Dict[str, Any]] = {}

    def untried(self) -> List[Dict[str, Any]]:
        return [p for p in self.points if _key(p) not in self.seen]

    def random_untried(self) -> Optional[Dict[str, Any]]:
        u = self.untried()
        return self.rng.choice(u) if u else None

    def tell(self, choices, result):
        self.seen[_key(choices)] = rank(result)
        self.results[_key(choices)] = result

    def best_seen(self) -> List[Dict[str, Any]]:
        pts = [p for p in self.points if _key(p) in self.seen]
        return sorted(pts, key=lambda p: self.seen[_key(p)])


class CoordinateDescent(_Tracked):
    """One parameter at a time from a seeded random start: evaluate every
    untried value of the parameter with the others held at the incumbent,
    move to the best, go on to the next parameter (seeded order). When a
    whole round of parameters brings no improvement, restart from a random
    untried point, so the search ends having seen the whole space.

    WNS-guided: while the incumbent misses timing, the next parameter is the
    one expected to improve WNS most: first a parameter with a timing hint
    (``hints``: values from worst to best expected WNS, see
    :func:`timing_hints`) and a faster value untried, then the one whose
    single-parameter moves improved WNS most so far, then seeded order.
    A hinted parameter's faster values come first, fastest first. While
    timing is missed, any improvement re-plans from the new incumbent."""

    def __init__(self, params, seed=0, hints=None):
        super().__init__(params, seed)
        self.order = list(self.names)
        self.rng.shuffle(self.order)
        self.hints = {p: list(v) for p, v in (hints or {}).items() if p in params}
        self.gain: Dict[str, float] = {}       # param -> best WNS gain seen
        self.inc: Optional[Dict[str, Any]] = None
        self.idx = 0
        self.stale = 0
        self.queue: List[Dict[str, Any]] = []

    def _misses(self) -> bool:
        return self.inc is not None and self.seen[_key(self.inc)][0] != 0

    def _values(self, p: str) -> List[Any]:
        vals = list(self.params[p])
        self.rng.shuffle(vals)
        if p in self.hints and self._misses():
            h = self.hints[p]
            cur = h.index(self.inc[p]) if self.inc[p] in h else -1
            pos = {v: i for i, v in enumerate(h)}
            faster = sorted((v for v in vals if pos.get(v, -1) > cur),
                            key=lambda v: -pos[v])
            vals = faster + [v for v in vals if v not in faster]
        return vals

    def _moves(self, p: str) -> List[Dict[str, Any]]:
        q = [dict(self.inc, **{p: v}) for v in self._values(p)]
        return [c for c in q if _key(c) not in self.seen]

    def _guided(self) -> Optional[str]:
        """Parameter to move next while the incumbent misses timing."""
        cand = [p for p in self.order
                if any(_key(dict(self.inc, **{p: v})) not in self.seen
                       for v in self.params[p])]
        if not cand:
            return None

        def faster_left(p):
            h = self.hints.get(p)
            if not h or self.inc[p] not in h:
                return False
            return any(_key(dict(self.inc, **{p: v})) not in self.seen
                       for v in h[h.index(self.inc[p]) + 1:])
        # hinted with a faster value left, then unhinted (by WNS gain seen),
        # then hinted ones that can only get slower
        return min(cand, key=lambda p: (0 if faster_left(p) else 2 if p in self.hints else 1,
                                        -self.gain.get(p, 0.0), self.order.index(p)))

    def _refill(self) -> bool:
        while True:
            if self.inc is None or self.stale >= len(self.order):
                start = self.random_untried()
                if start is None:
                    return False
                self.inc, self.stale = None, 0
                self.queue = [start]
                return True
            p = self._guided() if self._misses() else None
            if p is None:
                p = self.order[self.idx % len(self.order)]
                self.idx += 1
            self.stale += 1
            q = self._moves(p)
            if q:
                self.queue = q
                return True

    def ask(self):
        while True:
            while self.queue and _key(self.queue[0]) in self.seen:
                self.queue.pop(0)
            if self.queue:
                return self.queue.pop(0)
            if not self._refill():
                return None

    def tell(self, choices, result):
        super().tell(choices, result)
        r = self.seen[_key(choices)]
        if self.inc is not None:
            diff = [p for p in self.names if choices[p] != self.inc[p]]
            w0 = self.results[_key(self.inc)].get("wns")
            w1 = result.get("wns")
            if len(diff) == 1 and w0 is not None and w1 is not None:
                p = diff[0]
                self.gain[p] = max(self.gain.get(p, float(w1) - float(w0)),
                                   float(w1) - float(w0))
        if self.inc is None or r < self.seen[_key(self.inc)]:
            if self.inc is not None:
                self.stale = 0
                if self._misses():      # guided: re-plan from the new incumbent
                    self.queue = []
            self.inc = dict(choices)


class LocalSearch(_Tracked):
    """Neighbours of the best point seen so far (points differing in one
    parameter), one at a time in seeded order; when the best point has no
    untried neighbour, the next-best seen point's; when none has, a random
    untried point. Starts at a seeded random point."""

    def ask(self):
        for b in self.best_seen():
            nb = [dict(b, **{p: v}) for p in self.names
                  for v in self.params[p] if v != b[p]]
            nb = [c for c in nb if _key(c) not in self.seen]
            if nb:
                return self.rng.choice(nb)
        return self.random_untried()


class TPE(_Tracked):
    """Optuna's TPE sampler (categorical parameters, seeded). A suggestion
    already evaluated is told its known value without counting as a trial;
    after 50 such repeats in a row a random untried point is taken instead.
    Infeasible points get a large penalty value (TPE needs finite values)."""

    def __init__(self, params, seed=0, n_startup=3):
        super().__init__(params, seed)
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self._optuna = optuna
        self.dists = {n: optuna.distributions.CategoricalDistribution(
            list(params[n])) for n in self.names}
        self.study = optuna.create_study(sampler=optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=n_startup))
        self.open: Dict[str, Any] = {}

    @staticmethod
    def _value(r: tuple) -> float:
        return r[1] if r[0] == 0 else 1e12 + (r[1] if r[0] == 1 else 1e9)

    def ask(self):
        if not self.untried():
            return None
        for _ in range(50):
            t = self.study.ask(self.dists)
            ch = {n: t.params[n] for n in self.names}
            k = _key(ch)
            if k in self.seen:
                self.study.tell(t, self._value(self.seen[k]))
                continue
            self.open[k] = t
            return ch
        return self.random_untried()

    def tell(self, choices, result):
        super().tell(choices, result)
        k = _key(choices)
        t = self.open.pop(k, None)
        if t is not None:
            self.study.tell(t, self._value(self.seen[k]))
        else:                                 # random fallback point
            self.study.add_trial(self._optuna.trial.create_trial(
                params=dict(choices), distributions=self.dists,
                value=self._value(self.seen[k])))


class SolverLoop(_Tracked):
    """Constraint-solver search with optimisation as an outer loop.

    Each ask() solves one problem over the parameter indices:

    - hard: not any evaluated point (a measured-infeasible point is thereby
      excluded for good);
    - hard, the area bound, once some point is feasible: not any untried
      point whose area the measurements already determine to be above the
      best feasible area so far. The model is additive
      (``c0 + sum_p c[p=v]``, least squares on every measured area, feasible
      or not); a point is pruned only when its one-hot vector lies in the
      span of the measured ones, i.e. when every additive fit of the data
      gives it the same estimate. So the bound is exact if area is additive
      and never guesses about combinations the data cannot pin down. The
      prune set is computed here and given to the solver as exclusions;
    - soft: ``prefs`` (list of (param, value), first is most important;
      the lowest priority is relaxed first).

    Unsat means no remaining point can beat the bound: the search stops
    (ask() -> None), possibly before the true best if area is not additive.
    ``interactions``: pairs (p, q) of parameters whose joint value gets its
    own term ``c[p=v, q=w]``; the model then pins down fewer untried points
    (fewer prunes, fewer misses when area is not additive in p and q).
    Backend: dv-solve (``SolveProblemBuilder``, ``SolveCtx.solve(seed)``)
    when importable, else a Python enumerator with the same constraints
    (``backend='python'`` forces it)."""

    def __init__(self, params, seed=0, prefs=None, backend="auto",
                 interactions=None):
        super().__init__(params, seed)
        self.prefs = list(prefs or [])
        self.interactions = [(a, b) for a, b in (interactions or [])
                             if a in params and b in params]
        self.n_asked = 0
        if backend == "auto":
            try:
                import dv_solve.ctx  # noqa: F401
                backend = "dv-solve"
            except Exception:
                backend = "python"
        self.backend = backend

    def _onehot(self, p):
        return [1.0] + [1.0 if p[n] == v else 0.0
                        for n in self.names for v in self.params[n]] + [
            1.0 if (p[a], p[b]) == (v, w) else 0.0
            for a, b in self.interactions
            for v in self.params[a] for w in self.params[b]]

    def pruned(self) -> set:
        """Keys of untried points the bound excludes."""
        fe = [float(r["area"]) for r in self.results.values() if score(r) < INF]
        if not fe:
            return set()
        B = min(fe)
        import numpy as np
        meas = [p for p in self.points if _key(p) in self.results
                and self.results[_key(p)].get("area") is not None]
        X = np.array([self._onehot(p) for p in meas])
        y = np.array([float(self.results[_key(p)]["area"]) for p in meas])
        Xp = np.linalg.pinv(X)
        coef, proj = Xp @ y, Xp @ X                  # proj: onto X's row space
        out = set()
        for p in self.untried():
            f = np.array(self._onehot(p))
            if np.abs(proj @ f - f).max() < 1e-6 and float(f @ coef) > B + 1e-6:
                out.add(_key(p))
        return out

    def ask(self):
        excl = {k for k in self.seen} | self.pruned()
        seed = self.seed * 1000003 + self.n_asked
        self.n_asked += 1
        if self.backend == "dv-solve":
            return self._ask_dvs(excl, seed)
        return self._ask_py(excl, seed)

    def _ask_py(self, excl, seed):
        cand = [p for p in self.points if _key(p) not in excl]
        if not cand:
            return None

        def soft(p):
            return tuple(0 if p[n] == v else 1 for n, v in self.prefs)
        top = min(soft(p) for p in cand)
        cand = [p for p in cand if soft(p) == top]
        return random.Random(seed).choice(cand)

    def _ask_dvs(self, excl, seed):
        from dv_solve.builder import SolveProblemBuilder
        from dv_solve.ctx import SolveCtx, SOLVE_OK
        from dv_solve.problem import BIN_EQ, BIN_NEQ, BIN_OR
        b = SolveProblemBuilder()
        for i, n in enumerate(self.names):
            b.add_var(i, 16, False, 0, len(self.params[n]) - 1)
        idx = {n: {repr(v): j for j, v in enumerate(self.params[n])}
               for n in self.names}
        for p in self.points:
            if _key(p) not in excl:
                continue
            e = None
            for i, n in enumerate(self.names):
                t = b.expr_binary(BIN_NEQ, b.expr_var(i),
                                  b.expr_const(idx[n][repr(p[n])]))
                e = t if e is None else b.expr_binary(BIN_OR, e, t)
            b.add_constraint(e)
        for pr, (n, v) in enumerate(self.prefs):
            b.add_soft_constraint(b.expr_binary(
                BIN_EQ, b.expr_var(self.names.index(n)),
                b.expr_const(idx[n][repr(v)])), pr)
        buf, _ = b.finalize()
        with SolveCtx(buf) as ctx:
            if ctx.solve(seed=seed & 0x7fffffff) != SOLVE_OK:
                return None
            return {n: self.params[n][ctx.get_value(i)]
                    for i, n in enumerate(self.names)}


def timing_hints(space_doc: Dict[str, Any]) -> Dict[str, List[Any]]:
    """Per-parameter value order from worst to best expected WNS, from the
    design's space description: a param's ``wns_order`` list when given,
    else ascending for a numeric ``latency`` parameter (more pipeline stages
    shorten the critical path). Parameters without either get no hint."""
    out: Dict[str, List[Any]] = {}
    for n, p in space_doc.get("params", {}).items():
        dom = list(p.get("domain") or [])
        if p.get("wns_order"):
            out[n] = list(p["wns_order"])
        elif p.get("latency") and dom and all(isinstance(v, (int, float)) for v in dom):
            out[n] = sorted(dom)
    return out


ALGORITHMS: Dict[str, Callable[..., Algorithm]] = {
    "exhaustive": Exhaustive, "random": RandomSearch,
    "descent": CoordinateDescent, "local": LocalSearch, "solver": SolverLoop}
try:                                          # optional dependency
    import optuna  # noqa: F401
    ALGORITHMS["tpe"] = TPE
except ImportError:
    pass


def make_algorithm(name: str, params, seed: int = 0, hints=None) -> Algorithm:
    """Build algorithm ``name``; timing hints go to those that take them."""
    cls = ALGORITHMS[name]
    if hints and cls is CoordinateDescent:
        return cls(params, seed, hints=hints)
    return cls(params, seed)


# -- study -----------------------------------------------------------------
class Study:
    """One resumable search. ``run`` may be killed at any point; calling it
    again (same database, same name) continues where it stopped."""

    def __init__(self, db: ExploreDB, name: str, design: str, pdk: str,
                 period: int, params: Dict[str, List[Any]],
                 fixed: Optional[Dict[str, Any]] = None,
                 algorithm: str = "random", seed: int = 0,
                 max_trials: Optional[int] = None,
                 max_cost_s: Optional[float] = None,
                 hints: Optional[Dict[str, List[Any]]] = None):
        self.hints = hints
        self.db, self.name = db, name
        self.design, self.pdk, self.period = design, pdk, int(period)
        self.params, self.fixed = params, dict(fixed or {})
        self.algorithm, self.seed = algorithm, seed
        self.max_trials, self.max_cost_s = max_trials, max_cost_s
        target = {"objective": "min F2 area, feasible at period",
                  "fixed": self.fixed, "params": params}
        budget = {"max_trials": max_trials, "max_cost_s": max_cost_s}
        c = db.conn
        row = c.execute("SELECT * FROM study WHERE name=?", (name,)).fetchone()
        if row is None:
            cur = c.execute(
                "INSERT INTO study(name, design, pdk, period_ps, target, algorithm, "
                "seed, budget, state, created, updated) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (name, design, pdk, self.period, canonical_json(target), algorithm,
                 seed, canonical_json(budget), "new", _now(), _now()))
            c.commit()
            self.id = cur.lastrowid
        else:
            same = (row["design"], row["pdk"], row["period_ps"], row["target"],
                    row["algorithm"], row["seed"]) == (
                design, pdk, self.period, canonical_json(target), algorithm, seed)
            if not same:
                raise ValueError("study %r exists with different settings" % name)
            self.id = row["id"]
            c.execute("UPDATE study SET budget=? WHERE id=?",
                      (canonical_json(budget), self.id))
            c.commit()

    def trials(self) -> List[Dict[str, Any]]:
        out = []
        for r in self.db.conn.execute(
                "SELECT * FROM trial WHERE study_id=? ORDER BY n", (self.id,)):
            out.append({"n": r["n"], "choices": json.loads(r["choices"]),
                        "variant": r["variant"], "state": r["state"],
                        "result": json.loads(r["result"]), "cost_s": r["cost_s"],
                        "evals": json.loads(r["evals"]), "created": r["created"]})
        return out

    def _set_state(self, state: str, result: Optional[Dict[str, Any]] = None):
        self.db.conn.execute(
            "UPDATE study SET state=?, result=COALESCE(?, result), updated=? WHERE id=?",
            (state, canonical_json(result) if result is not None else None,
             _now(), self.id))
        self.db.conn.commit()

    def best(self, trials: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        done = [t for t in (trials or self.trials()) if t["state"] == "done"]
        if not done:
            return {}
        t = min(done, key=lambda t: (score(t["result"]), t["n"]))
        return {"choices": t["choices"], "variant": t["variant"],
                "area": t["result"].get("area"), "feasible": score(t["result"]) < INF,
                "trial": t["n"], "trials": len(done),
                "cost_s": sum(x["cost_s"] for x in done)}

    def spent(self, variant: str, since: str) -> float:
        """Tool seconds recorded in ``evaluation`` for ``variant`` (and its
        perturbed replicates) at this study's platform since ``since``: the
        work done for a trial, including any part done by a killed run."""
        like = variant.replace("\\", "\\\\").replace("_", "\\_").replace("%", "\\%")
        row = self.db.conn.execute(
            "SELECT SUM(e.runtime_s) FROM evaluation e JOIN variant v ON e.variant_id=v.id "
            "JOIN design d ON v.design_id=d.id WHERE e.platform=? AND e.created>=? "
            "AND (d.name=? OR d.name LIKE ? ESCAPE '\\')",
            (self.pdk, since, variant, like + "\\_\\_p%")).fetchone()
        return float(row[0] or 0.0)

    def run(self, oracle: Oracle, log=None) -> Dict[str, Any]:
        alg = make_algorithm(self.algorithm, self.params, self.seed, self.hints)
        c = self.db.conn
        c.execute("UPDATE study SET pid=?, host=? WHERE id=?",
                  (os.getpid(), socket.gethostname(), self.id))
        c.execute("UPDATE trial SET state='stale' WHERE study_id=? AND state='running'",
                  (self.id,))
        c.commit()
        trials = self.trials()
        n = 0
        cost = 0.0
        for t in trials:                    # replay into the algorithm
            if t["state"] != "done":
                break
            ch = alg.ask()
            if ch != t["choices"]:
                raise RuntimeError("study %s: trial %d replay mismatch (%s vs %s)"
                                   % (self.name, t["n"], ch, t["choices"]))
            alg.tell(ch, t["result"])
            n += 1
            cost += t["cost_s"]
        pending = trials[n] if n < len(trials) else None
        if pending is not None and pending["variant"]:
            cost += self.spent(pending["variant"], pending["created"])
        self._set_state("running")
        exhausted = False
        while True:
            if self.max_trials is not None and n >= self.max_trials:
                break
            if self.max_cost_s is not None and cost >= self.max_cost_s:
                break
            if pending is not None:          # killed mid-evaluation
                ch = alg.ask()
                if ch != pending["choices"]:
                    raise RuntimeError("study %s: pending trial %d mismatch"
                                       % (self.name, n))
                created = pending["created"]
                cost -= self.spent(pending["variant"], created) if pending["variant"] else 0.0
                pending = None
            else:
                ch = alg.ask()
                if ch is None:
                    exhausted = True
                    break
                full = dict(self.fixed, **ch)
                created = _now()
                c.execute("INSERT INTO trial(study_id, n, choices, variant, state, "
                          "created) VALUES (?,?,?,?,?,?)",
                          (self.id, n, canonical_json(ch),
                           _name(self.design, full), "running", created))
                c.commit()
            full = dict(self.fixed, **ch)
            res = oracle(self.design, full, self.period)
            evals = res.pop("evals", [])
            if evals:            # live: count what this trial ran, across restarts
                res["cost_s"] = max(res.get("cost_s") or 0.0,
                                    self.spent(_name(self.design, full), created))
            c.execute("UPDATE trial SET state='done', result=?, cost_s=?, evals=? "
                      "WHERE study_id=? AND n=?",
                      (canonical_json(res), res.get("cost_s") or 0.0,
                       canonical_json(evals), self.id, n))
            c.commit()
            alg.tell(ch, res)
            cost += res.get("cost_s") or 0.0
            if log:
                log("%s #%d %s %s feasible=%s area=%s" % (
                    self.name, n, canonical_json(ch), res["status"],
                    res.get("feasible"), res.get("area")))
            n += 1
        best = self.best()
        self._set_state("done" if exhausted else "stopped", best)
        return best


def _parse_fix(items: List[str]) -> Dict[str, Any]:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="zuspec.synth.explore.study")
    ap.add_argument("--db", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--design", required=True)
    r.add_argument("--pdk", required=True)
    r.add_argument("--period", type=int, required=True)
    r.add_argument("--fix", nargs="*", default=[])
    r.add_argument("--flow", default="examples/explore/rungs")
    r.add_argument("--replay", nargs="*", help="sweep JSONs (else live)")
    r.add_argument("--algorithm", default="random", choices=sorted(ALGORITHMS))
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--max-trials", type=int)
    r.add_argument("--max-cost-s", type=float)
    r.add_argument("-k", type=int, default=3)
    sub.add_parser("list")
    a = ap.parse_args(argv)
    with ExploreDB(a.db) as db:
        if a.cmd == "list":
            for row in db.conn.execute("SELECT s.*, (SELECT COUNT(*) FROM trial t "
                                       "WHERE t.study_id=s.id) nt FROM study s"):
                st = study_state(row)
                open_n = [t["n"] for t in db.conn.execute(
                    "SELECT n FROM trial WHERE study_id=? AND state IN ('running','stale') "
                    "ORDER BY n", (row["id"],))]
                extra = (" %s trial %s" % ("stale" if st != "running" else "running",
                                           ",".join(map(str, open_n)))) if open_n else ""
                print("%s %s %s %d %s seed=%d trials=%d %s%s %s" % (
                    row["name"], row["design"], row["pdk"], row["period_ps"],
                    row["algorithm"], row["seed"], row["nt"], st, extra,
                    row["result"]))
            return 0
        from .space import Space
        sp = Space.load(os.path.abspath(a.flow), a.design)
        fixed = _parse_fix(a.fix)
        params = {n: list(p["domain"]) for n, p in sp.doc["params"].items()
                  if n not in fixed}
        log = lambda m: print(m, file=sys.stderr)
        if a.replay:
            oracle: Oracle = ReplayOracle(a.replay, a.pdk)
        else:
            oracle = LiveOracle(db, a.flow, a.pdk, k=a.k, log=log)
        st = Study(db, a.name, a.design, a.pdk, a.period, params, fixed,
                   a.algorithm, a.seed, a.max_trials, a.max_cost_s,
                   hints=timing_hints(sp.doc))
        print(json.dumps(st.run(oracle, log), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
