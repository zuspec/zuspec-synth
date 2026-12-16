"""Unit tests for zuspec.synth.explore.refine (refinement loop v0)."""
from zuspec.synth.explore.refine import moves, parse_paths, parse_worst_path, reg_base, refine

REPORT = """\
Startpoint: u_core.bnd[8].row[1].q[3]$_DFF_P_
            (rising edge-triggered flip-flop clocked by clk)
Endpoint: as[12]$_DFF_P_ (rising edge-triggered flip-flop clocked by clk)
Path Group: clk
Path Type: max

  Delay    Time   Description
---------------------------------------------------------
   0.00    0.00   clock clk (rise edge)
  41.20  984.10   ^ as[12]$_DFF_P_/D
         984.10   data arrival time

 500.00  500.00   clock clk (rise edge)
         488.30   data required time
---------------------------------------------------------
         488.30   data required time
        -984.10   data arrival time
---------------------------------------------------------
        -495.80   slack (VIOLATED)

Startpoint: other_q (rising edge-triggered flip-flop clocked by clk)
Endpoint: other_d (rising edge-triggered flip-flop clocked by clk)
         100.00   data arrival time
         300.00   slack (MET)
"""


def test_parse_worst_path_first_path():
    w = parse_worst_path(REPORT)
    assert w == {"start": "u_core.bnd[8].row[1].q[3]$_DFF_P_", "end": "as[12]$_DFF_P_",
                 "arrival": 984.10, "slack": -495.80}


def test_parse_worst_path_none():
    assert parse_worst_path("") is None
    assert parse_worst_path("Startpoint: a\nEndpoint: b\n") is None


def test_reg_base():
    assert reg_base("u_core.bnd[8].row[1].q[3]$_DFF_P_") == "u_core.bnd[8].row[1].q"
    assert reg_base("\\acc[0]$_SDFF_PP0_") == "acc"
    assert reg_base("lo") == "lo"


def test_moves_pull_end_and_push_start():
    # stage 4..12 with cuts [4, 12]: end pulls back to mid 8 then 11; start pushes to 9 then 5
    m = dict((n, c) for n, c in moves((4, 12), (4, 12), T=14))
    assert m == {"end 12->8": (4, 8), "end 12->11": (4, 11),
                 "start 4->9": (9, 12), "start 4->5": (5, 12)}


def test_moves_respect_neighbours_and_fixed_ends():
    # stage from the input register (-1) to cut 4: only the end cut moves
    assert [c for _, c in moves((4, 8), (-1, 4), T=14)] == [(1, 8), (3, 8)]
    # stage from cut 8 to the output register (T+1): only the start cut moves, up to T
    assert [c for _, c in moves((4, 8), (8, 15), T=14)] == [(4, 12), (4, 9)]
    # tail stage (T+1..T+1) has no moves
    assert moves((4, 8), (15, 15), T=14) == []
    # a cut never crosses or lands on its neighbour
    assert all(len(set(c)) == len(c) and list(c) == sorted(c)
               for _, c in moves((4, 5), (5, 15), T=14))


def test_moves_add_stage():
    names = [n for n, _ in moves((2,), (2, 15), T=14, allow_add=True)]
    assert "add 8" in names


# Fake design: logic unit k (0..T+1) sits between boundary k-1 and k; a stage's
# delay is the sum of its units; the period is the slowest stage.
T = 6
DU = [1, 1, 1, 1, 5, 5, 1, 2]       # units 0..T+1


def _fake_eval(calls):
    def evaluate(cuts):
        calls.append(cuts)
        bnd = [-1] + list(cuts) + [T + 1]
        segs = [(a, b, sum(DU[a + 1:b + 1])) for a, b in zip(bnd, bnd[1:])]
        a, b, d = max(segs, key=lambda s: s[2])
        rpt = ("Startpoint: r%d$_DFF_P_\nEndpoint: r%d$_DFF_P_\n  %.1f   data arrival time\n"
               "  -1.0   slack (VIOLATED)\n" % (a + 1, b + 1, d))
        return {"period": float(d), "area": 10.0 * len(cuts), "report": rpt}
    return evaluate


def _bnd(name):
    return int(reg_base(name)[1:]) - 1


def test_refine_moves_cut_to_balance():
    calls = []
    res = refine(_fake_eval(calls), _bnd, [2], T, noise=0.0, max_iter=8)
    # start [2]: stages -1..2 = 3, 2..7 = 14 -> worst 2..7; [5] ties (14, dropped), [3] -> 13 kept,
    # then [4] -> 9 (-1..4) kept; from there no move of -1..4 helps
    assert res.history[0].period == 14
    assert res.best == (4,)
    assert res.best_period == 9
    assert [s.kept for s in res.history] == [True, False, True, False, True, False]
    assert len(calls) == len(set(calls))  # no cuts evaluated twice


def test_refine_noise_band_and_check():
    calls = []
    # check rejects every move: only the start is evaluated
    res = refine(_fake_eval(calls), _bnd, [2], T, check=lambda c: "PASS" if c == (2,) else "FAIL 1",
                 noise=0.0)
    assert res.best == (2,) and calls == [(2,)]
    assert any(s.check == "FAIL 1" and not s.kept for s in res.history)
    # a huge noise band keeps nothing
    res = refine(_fake_eval([]), _bnd, [2], T, noise=0.9)
    assert res.best == (2,)
    assert "| 0 | start | [2] |" in res.table()


def test_refine_stops_on_unmapped_worst():
    res = refine(_fake_eval([]), lambda n: None, [2], T)
    assert res.best == (2,) and len(res.history) == 1


def test_parse_paths_all_and_n():
    ps = parse_paths(REPORT)
    assert [p["end"] for p in ps] == ["as[12]$_DFF_P_", "other_d"]
    assert ps[1] == {"start": "other_q", "end": "other_d", "arrival": 100.0, "slack": 300.0}
    assert len(parse_paths(REPORT, 1)) == 1
    assert parse_paths("") == []
