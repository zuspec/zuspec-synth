"""Phase 2b harness fixes: stale trials, cost across restarts, WNS-guided descent."""
import json
import subprocess

import pytest

from zuspec.synth.explore.db import ExploreDB
from zuspec.synth.explore.space import variant_name
from zuspec.synth.explore.study import (CoordinateDescent, Study, _main,
                                        score, study_state, timing_hints)

PARAMS = {"ARCH": ["a", "b"], "DEPTH": [1, 2]}


def _dead_pid() -> int:
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


class LiveLike:
    """Stands in for LiveOracle: writes one ``evaluation`` row per replicate
    (2 s each) and reuses rows already there; can die after n replicates."""

    def __init__(self, db, k=3, die_after=None):
        self.db, self.k, self.die_after, self.ran = db, k, die_after, 0

    def __call__(self, design, choices, period):
        name = variant_name(design, choices)
        used, evals = 0.0, []
        for s in range(self.k):
            rn = name if s == 0 else "%s__p%d" % (name, s)
            vid = self.db.variant(self.db.design(rn), "sha-" + rn)
            qor = {"status": "ok", "wns_ps": 1.0, "cell_area_um2": 10.0,
                   "run": {"fidelity": "F2", "platform": "sky130hd",
                           "constraints": {"clock_period_ps": period}}}
            from zuspec.synth.explore.db import eval_key, inputs_from_qor
            inputs = inputs_from_qor(qor, "sha-" + rn, s)
            if self.db.lookup(eval_key(inputs)) is None:
                if self.die_after is not None and self.ran >= self.die_after:
                    raise KeyboardInterrupt("killed")
                self.db.add_evaluation(vid, inputs, qor, 2.0)
                self.ran += 1
                used += 2.0
            evals.append({"name": rn, "seed": s, "rung": "F2", "pdk": "sky130hd",
                          "period": period})
        return {"status": "ok", "feasible": True, "area": 10.0, "wns": 1.0,
                "cost_s": used, "evals": evals}


def _study(db, **kw):
    return Study(db, "s", "toy", "sky130hd", 4000, PARAMS, {}, "exhaustive", **kw)


def test_stale_trial_listed_and_marked(tmp_path, capsys):
    path = str(tmp_path / "e.sqlite")
    with ExploreDB(path) as db:
        with pytest.raises(KeyboardInterrupt):
            _study(db).run(LiveLike(db, die_after=4))
        row = db.conn.execute("SELECT * FROM study").fetchone()
        assert study_state(row) == "running"          # our own process: alive
        db.conn.execute("UPDATE study SET pid=?", (_dead_pid(),))
        db.conn.commit()
        row = db.conn.execute("SELECT * FROM study").fetchone()
        assert study_state(row) == "stale"
    assert _main(["--db", path, "list"]) == 0
    out = capsys.readouterr().out
    assert " stale stale trial 1 " in out
    with ExploreDB(path) as db:                         # resume marks it, then redoes it
        with pytest.raises(KeyboardInterrupt):
            _study(db).run(LiveLike(db, die_after=0))
        states = [r[0] for r in db.conn.execute("SELECT state FROM trial ORDER BY n")]
        assert states == ["done", "stale"]
        best = _study(db).run(LiveLike(db))
        assert best["trials"] == 4
        states = [r[0] for r in db.conn.execute("SELECT state FROM trial ORDER BY n")]
        assert states == ["done"] * 4


def test_cost_counts_killed_run(tmp_path):
    path = str(tmp_path / "e.sqlite")
    with ExploreDB(path) as db:
        with pytest.raises(KeyboardInterrupt):           # trial 1: 2 of 3 replicates
            _study(db).run(LiveLike(db, die_after=5))
        # 6 s (trial 0) + 4 s already spent on trial 1 reach a 10 s budget
        best = _study(db, max_cost_s=10.0).run(LiveLike(db))
        assert db.conn.execute("SELECT state FROM study").fetchone()[0] == "stopped"
        assert best["trials"] == 1
        best = _study(db).run(LiveLike(db))
        costs = [r[0] for r in db.conn.execute("SELECT cost_s FROM trial ORDER BY n")]
        assert costs == [6.0] * 4                        # killed run's 4 s included
        assert best["cost_s"] == 24.0


def test_cost_ignores_older_cache(tmp_path):
    with ExploreDB(str(tmp_path / "e.sqlite")) as db:
        Study(db, "old", "toy", "sky130hd", 4000, PARAMS, {}, "exhaustive").run(LiveLike(db))
        import time
        time.sleep(1.1)                                  # created is to the second
        best = _study(db).run(LiveLike(db))              # everything cached
        assert best["cost_s"] == 0.0


# 2.4 live24: mulN W16 at 3200 ps, (ARCH, STAGES) -> (area, worst WNS)
LIVE24 = {("wallace", 2): (12910, -2500), ("array", 2): (13602, -2883),
          ("wallace", 0): (9429, -4630), ("wallace", 1): (10697, -2629),
          ("wallace", 3): (15170, 500), ("array", 3): (15676, -1635),
          ("array", 0): (8481, -9772), ("array", 1): (10703, -4438)}
SPACE24 = {"params": {"ARCH": {"domain": ["array", "wallace"], "kind": "implementation",
                               "latency": False},
                      "STAGES": {"domain": [0, 1, 2, 3], "kind": "implementation",
                                 "latency": True}}}


def _first_feasible(alg):
    n = 0
    while True:
        ch = alg.ask()
        if ch is None:
            return None
        n += 1
        area, wns = LIVE24[(ch["ARCH"], ch["STAGES"])]
        res = {"status": "ok", "feasible": wns >= 0, "area": area, "wns": wns}
        alg.tell(ch, res)
        if score(res) < float("inf"):
            return n


def test_timing_hints_from_space():
    assert timing_hints(SPACE24) == {"STAGES": [0, 1, 2, 3]}
    doc = {"params": {"FINAL": {"domain": ["ripple", "ks"], "wns_order": ["ripple", "ks"]}}}
    assert timing_hints(doc) == {"FINAL": ["ripple", "ks"]}


def test_wns_guided_descent_live24():
    params = {n: p["domain"] for n, p in SPACE24["params"].items()}
    hints = timing_hints(SPACE24)
    guided = [_first_feasible(CoordinateDescent(params, s, hints=hints)) for s in range(20)]
    assert max(guided) <= 3, guided
    plain = [_first_feasible(CoordinateDescent(params, s)) for s in range(20)]
    assert sum(plain) > sum(guided)


def test_wns_learned_without_hints():
    """No hints: after one move shows a parameter improves WNS, the descent
    keeps moving that parameter while timing is missed."""
    params = {n: p["domain"] for n, p in SPACE24["params"].items()}
    alg = CoordinateDescent(params, 0)
    alg.inc = {"ARCH": "array", "STAGES": 0}
    alg.tell(alg.inc, {"feasible": False, "area": 8481, "wns": -9772})
    alg.tell({"ARCH": "array", "STAGES": 1}, {"feasible": False, "area": 10703, "wns": -4438})
    alg.tell({"ARCH": "wallace", "STAGES": 1}, {"feasible": False, "area": 10697, "wns": -2629})
    assert alg.gain["STAGES"] > 0
    assert alg._guided() == "STAGES"
