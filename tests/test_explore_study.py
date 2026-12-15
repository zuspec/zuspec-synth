"""Studies, trials and oracles (zuspec.synth.explore.study)."""
import json

import pytest

from zuspec.synth.explore.db import ExploreDB
from zuspec.synth.explore.space import variant_name
from zuspec.synth.explore.study import (ReplayOracle, Study, _main)

PARAMS = {"ARCH": ["ripple", "ks", "bk", "sk"], "DEPTH": [1, 2, 3]}
FIXED = {"WIDTH": 16}
AREA = {("ripple", 1): 100, ("ripple", 2): 120, ("ripple", 3): 140,
        ("ks", 1): 300, ("ks", 2): 90, ("ks", 3): 95,
        ("bk", 1): 200, ("bk", 2): 210, ("bk", 3): 220,
        ("sk", 1): 250, ("sk", 2): 260, ("sk", 3): 270}
INFEASIBLE = {("ripple", 1), ("ripple", 2), ("ripple", 3)}   # too slow
SKIPPED = {("sk", 1), ("sk", 2), ("sk", 3)}                  # prior-skipped


def _sweep(tmp_path, period=4000):
    pts, skipped = [], []
    for (arch, depth), area in AREA.items():
        ch = dict(FIXED, ARCH=arch, DEPTH=depth)
        name = variant_name("toy", ch)
        if (arch, depth) in SKIPPED:
            skipped.append({"name": name, "prior_period": 9000})
            continue
        feas = (arch, depth) not in INFEASIBLE
        rows = [{"name": name if s == 0 else "%s__p%d" % (name, s), "seed": s,
                 "status": "ok", "met": feas, "wns_ps": 0.0 if feas else -50.0,
                 "area_um2": float(area), "cells": 10.0, "runtime_s": 2.0}
                for s in range(3)]
        pts.append({"name": name, "choices": ch, "F2": {
            "k": 3, "feasible": feas, "area": float(area),
            "wns": rows[0]["wns_ps"]}, "F2_rows": rows})
    d = {"design": "toy", "pdk": "sky130hd", "period_ps": period,
         "mode": "at_period", "points": pts, "skipped": skipped}
    p = tmp_path / ("toy_sky130hd_at%d.json" % period)
    p.write_text(json.dumps(d))
    return str(p)


class Counting:
    """Wraps an oracle; counts calls; can 'die' after n calls."""

    def __init__(self, inner, die_after=None):
        self.inner, self.die_after, self.calls = inner, die_after, []

    def __call__(self, design, choices, period):
        if self.die_after is not None and len(self.calls) >= self.die_after:
            raise KeyboardInterrupt("killed")
        self.calls.append(json.dumps(choices, sort_keys=True))
        return self.inner(design, choices, period)


def test_replay_oracle(tmp_path):
    o = ReplayOracle([_sweep(tmp_path)])
    r = o("toy", dict(FIXED, ARCH="ks", DEPTH=2), 4000)
    assert r["status"] == "ok" and r["feasible"] and r["area"] == 90.0
    assert r["cost_s"] == 6.0 and len(r["evals"]) == 3
    assert o("toy", dict(FIXED, ARCH="ripple", DEPTH=1), 4000)["feasible"] is False
    r = o("toy", dict(FIXED, ARCH="sk", DEPTH=1), 4000)
    assert r["status"] == "skipped" and not r["feasible"]
    assert o("toy", dict(FIXED, ARCH="ks", DEPTH=2), 5000)["status"] == "missing"


@pytest.mark.parametrize("alg", ["exhaustive", "random"])
def test_exhaustive_study_finds_best(tmp_path, alg):
    o = ReplayOracle([_sweep(tmp_path)])
    with ExploreDB(str(tmp_path / "e.sqlite")) as db:
        st = Study(db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, alg, seed=3)
        best = st.run(o)
        assert best["choices"] == {"ARCH": "ks", "DEPTH": 2}
        assert best["area"] == 90.0 and best["trials"] == 12
        row = db.conn.execute("SELECT state, result FROM study").fetchone()
        assert row["state"] == "done"
        assert json.loads(row["result"])["area"] == 90.0


def test_budget_stops_and_continues(tmp_path):
    o = ReplayOracle([_sweep(tmp_path)])
    with ExploreDB(str(tmp_path / "e.sqlite")) as db:
        st = Study(db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, "random",
                   seed=1, max_trials=4)
        st.run(o)
        assert len(st.trials()) == 4
        assert db.conn.execute("SELECT state FROM study").fetchone()[0] == "stopped"
        c = Counting(o)
        st = Study(db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, "random",
                   seed=1, max_trials=None)
        assert st.run(c)["area"] == 90.0
        assert len(c.calls) == 8                     # only the new ones


@pytest.mark.parametrize("die_after", [0, 1, 5, 11])
def test_kill_and_resume(tmp_path, die_after):
    sweep = _sweep(tmp_path)
    ref_db = ExploreDB(str(tmp_path / "ref.sqlite"))
    ref = Study(ref_db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, "random",
                seed=7).run(ReplayOracle([sweep]))

    path = str(tmp_path / "e.sqlite")
    first = Counting(ReplayOracle([sweep]), die_after=die_after)
    with ExploreDB(path) as db:
        with pytest.raises(KeyboardInterrupt):
            Study(db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, "random",
                  seed=7).run(first)
    with ExploreDB(path) as db:                      # a new process
        st = Study(db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, "random", seed=7)
        ts = st.trials()
        assert sum(t["state"] == "running" for t in ts) == 1
        second = Counting(ReplayOracle([sweep]))
        best = st.run(second)
        assert best == ref
        # every choice evaluated once overall (the killed one was never answered)
        assert sorted(first.calls + second.calls) == sorted(set(first.calls + second.calls))
        assert len(first.calls) + len(second.calls) == 12
        assert [t["state"] for t in st.trials()] == ["done"] * 12


def test_settings_mismatch(tmp_path):
    with ExploreDB(str(tmp_path / "e.sqlite")) as db:
        Study(db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, "random", seed=1)
        with pytest.raises(ValueError):
            Study(db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, "random", seed=2)


def test_cli_list(tmp_path, capsys):
    o = ReplayOracle([_sweep(tmp_path)])
    p = str(tmp_path / "e.sqlite")
    with ExploreDB(p) as db:
        Study(db, "s1", "toy", "sky130hd", 4000, PARAMS, FIXED, "random").run(o)
    assert _main(["--db", p, "list"]) == 0
    out = capsys.readouterr().out
    assert "s1 toy sky130hd 4000 random" in out and "trials=12 done" in out
