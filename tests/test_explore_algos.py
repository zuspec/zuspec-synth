"""Search algorithms of zuspec.synth.explore.study (plan 2.3a)."""
import itertools

import pytest

from zuspec.synth.explore.db import ExploreDB
from zuspec.synth.explore.study import ALGORITHMS, ReplayOracle, SolverLoop, Study

from test_explore_study import FIXED, PARAMS, Counting, _sweep

ADAPTIVE = [a for a in ("descent", "local", "tpe", "solver") if a in ALGORITHMS]

P3 = {"A": ["x", "y", "z", "w"], "B": [1, 2, 3], "C": [0, 1]}
BASE = {"x": 100, "y": 50, "z": 80, "w": 200}


def _area(c):                      # exactly additive
    return BASE[c["A"]] + 10 * c["B"] + 5 * c["C"]


def _res(c):
    feas = c["A"] != "y"
    return {"feasible": feas, "area": float(_area(c)), "wns": 0.0 if feas else -10.0}


def _drive(alg):
    seq = []
    while True:
        c = alg.ask()
        if c is None:
            return seq
        seq.append(c)
        alg.tell(c, _res(c))


@pytest.mark.parametrize("name", ADAPTIVE)
def test_no_repeats_and_deterministic(name):
    for seed in range(4):
        a = _drive(ALGORITHMS[name](P3, seed))
        b = _drive(ALGORITHMS[name](P3, seed))
        assert a == b
        keys = [tuple(sorted(c.items())) for c in a]
        assert len(keys) == len(set(keys))
        if name != "solver":                       # the others exhaust the space
            assert len(a) == 24


@pytest.mark.parametrize("backend", ["python", "dv-solve"])
def test_solver_finds_best_of_additive_space(backend):
    if backend == "dv-solve":
        pytest.importorskip("dv_solve.ctx")
    best = {"A": "z", "B": 1, "C": 0}
    for seed in range(8):
        seq = _drive(SolverLoop(P3, seed, backend=backend))
        assert best in seq
        assert len(seq) < 24                        # the bound pruned something


@pytest.mark.parametrize("backend", ["python", "dv-solve"])
def test_solver_soft_preferences(backend):
    if backend == "dv-solve":
        pytest.importorskip("dv_solve.ctx")
    s = SolverLoop(P3, 1, prefs=[("A", "w"), ("B", 3)], backend=backend)
    c = s.ask()
    assert (c["A"], c["B"]) == ("w", 3)
    s.tell(c, _res(c))
    c2 = s.ask()                                   # one left with both prefs
    assert (c2["A"], c2["B"]) == ("w", 3) and c2 != c
    s.tell(c2, _res(c2))
    assert s.ask()["A"] == "w"                     # lowest priority relaxed first


@pytest.mark.parametrize("alg", ADAPTIVE)
def test_study_finds_best(tmp_path, alg):
    o = ReplayOracle([_sweep(tmp_path)])
    with ExploreDB(str(tmp_path / "e.sqlite")) as db:
        best = Study(db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, alg,
                     seed=2).run(o)
        assert best["choices"] == {"ARCH": "ks", "DEPTH": 2}


@pytest.mark.parametrize("alg,die_after", list(itertools.product(ADAPTIVE, [0, 3])))
def test_kill_and_resume(tmp_path, alg, die_after):
    sweep = _sweep(tmp_path)
    ref = Study(ExploreDB(str(tmp_path / "ref.sqlite")), "s", "toy", "sky130hd",
                4000, PARAMS, FIXED, alg, seed=5).run(ReplayOracle([sweep]))
    path = str(tmp_path / "e.sqlite")
    with ExploreDB(path) as db:
        with pytest.raises(KeyboardInterrupt):
            Study(db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, alg,
                  seed=5).run(Counting(ReplayOracle([sweep]), die_after=die_after))
    with ExploreDB(path) as db:
        best = Study(db, "s", "toy", "sky130hd", 4000, PARAMS, FIXED, alg,
                     seed=5).run(ReplayOracle([sweep]))
        assert best == ref


@pytest.mark.parametrize("backend", ["python", "dv-solve"])
def test_solver_interactions_fix_non_additive_miss(backend):
    """Area with an A x B term the additive model cannot see: the additive
    bound may prune the true best; with the (A, B) interaction it never does."""
    if backend == "dv-solve":
        pytest.importorskip("dv_solve.ctx")

    def res(c):                                    # z,3 is cheap only jointly
        a = _area(c) - (60 if (c["A"], c["B"]) == ("z", 3) else 0)
        return {"feasible": True, "area": float(a), "wns": 0.0}
    best = {"A": "z", "B": 3, "C": 0}
    for seed in range(8):
        s = SolverLoop(P3, seed, backend=backend, interactions=[("A", "B")])
        seq = []
        while (c := s.ask()) is not None:
            seq.append(c)
            s.tell(c, res(c))
        assert best in seq
