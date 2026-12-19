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


# Loop v1 (batch 10.3): table fake shaped like the mulNc asap7 array_bk run from the model
# start (T 23); unlisted placements are slow with the worst stage at the output.
T2 = 23
TAB = {(7, 14): (572, 14, 24), (7, 20): (571, 7, 20), (7, 15): (528, 7, 15), (7, 11): (727, 11, 24),
       (12, 15): (693, -1, 12), (8, 15): (514, -1, 8), (3, 15): (500, 3, 15)}


def _tab_eval(calls):
    def evaluate(cuts):
        calls.append(cuts)
        p, a, b = TAB.get(cuts, (900, cuts[-1], T2 + 1))
        rpt = ("Startpoint: r%d$_DFF_P_\nEndpoint: r%d$_DFF_P_\n  %.1f   data arrival time\n"
               "  -1.0   slack (VIOLATED)\n" % (a + 1, b + 1, p))
        return {"period": float(p), "area": 1.0, "report": rpt}
    return evaluate


def test_refine_v1_cut_noise_keeps_small_real_gain():
    # v0: 514 vs 528 is inside the 3 % band, dropped
    res = refine(_tab_eval([]), _bnd, [7, 14], T2, noise=0.03, max_iter=8)
    assert res.best == (7, 15)
    # v1: neither worst path is in a tail, so the small cut-stage band applies
    res = refine(_tab_eval([]), _bnd, [7, 14], T2, noise=0.03, cut_noise=0.005, max_iter=8)
    assert res.best_period <= 514


def test_refine_v1_tail_rule():
    from zuspec.synth.explore.refine import is_tail
    assert is_tail((7, 15), None, T2)
    assert not is_tail((7, 15), (7, 15), T2)
    assert is_tail((3,), (3, 4), 3)          # last cut at T, stage to the output: no move


def test_refine_v1_lookahead_restarts_from_dropped():
    calls = []
    res = refine(_tab_eval(calls), _bnd, [7, 14], T2, noise=0.03, max_iter=12, lookahead=2)
    assert res.best == (3, 15) and res.best_period == 500
    assert any(s.move.startswith("via [8, 15]") and s.kept for s in res.history)
    assert len(calls) == len(set(calls))
    # lookahead=0 is v0
    res0 = refine(_tab_eval([]), _bnd, [7, 14], T2, noise=0.03, max_iter=12)
    assert res0.best == (7, 15)


# --- loop v1 option moves (10.3b) ---
from zuspec.synth.explore.refine import OptionMove, keep_option, keep_option_t70, option_moves, refine_options


def _f(w=("a[1]", "b[2]"), **kw):
    d = {"worst": [w]}
    d.update(kw)
    return d


def test_keep_option_rules():
    b = {"period": 5.0, "area": 1000.0, "feats": _f()}
    assert keep_option(b, {"period": 4.0, "area": 1020.0, "feats": _f()}) == (True, "period")
    assert keep_option(b, {"period": 4.0, "area": 1100.0, "feats": _f()})[0] is False
    assert keep_option(b, {"period": 5.1, "area": 900.0, "feats": _f()}) == (True, "area")
    # period much worse but the same worst registers (bits differ): placement variance
    assert keep_option(b, {"period": 6.0, "area": 900.0, "feats": _f(("a[3]", "b[0]"))}) == \
        (True, "area, same worst path")
    assert keep_option(b, {"period": 6.0, "area": 900.0, "feats": _f(("x", "y"))}) == (False, "period worse")
    assert keep_option(b, {"period": 4.0, "area": 900.0, "check": "FAIL"}) == (False, "check")
    assert keep_option(b, {"period": 5.0, "area": 999.0, "feats": _f()}) == (False, "no gain")


def test_option_moves_trigger_and_order():
    t = [OptionMove("p", lambda f: f["loop"]), OptionMove("q", lambda f: f["big"] > 1),
         OptionMove("r", lambda f: f["missing"])]
    assert option_moves((), {"loop": True, "big": 2}, t) == [("p", ("p",)), ("q", ("q",))]
    assert option_moves(("p",), {"loop": True, "big": 2}, t) == [("q", ("p", "q"))]


def test_refine_options_table_fake():
    # p fixes the worst path; q cuts area but worst period moves (same path); r refused by check
    T = {(): (6.5, 3600, ("ls", "e")), ("p",): (5.6, 3600, ("l", "l")), ("p", "q"): (6.5, 3000, ("l", "l")),
         ("p", "q", "s"): (4.7, 3050, ("a", "a"))}

    def ev(o):
        if o not in T:
            return {"period": None, "area": None, "check": "emit refused"}
        p, a, w = T[o]
        return {"period": p, "area": a, "feats": {"worst": [w], "s": w[0] == w[1]}}
    table = [OptionMove("p", lambda f: f["worst"][0][0] == "ls"), OptionMove("q", lambda f: True),
             OptionMove("r", lambda f: True), OptionMove("s", lambda f: f["s"])]
    res = refine_options(ev, (), table)
    assert res.best == ("p", "q", "s") and res.best_period == 4.7
    assert [h.move for h in res.history] == ["start", "+p", "+q", "+r", "+s", "+r"]
    assert [h.kept for h in res.history] == [True, True, True, False, True, False]
    assert "| +r |" in res.table()


def test_keep_option_t70_rules():
    b = {"period": 4.5, "t70": 7.56, "area": 27329.0}
    # faster clock but more clocks per item: T70 decides
    assert keep_option_t70(b, {"period": 4.6, "t70": 6.5, "area": 28000.0}) == (True, "T70")
    assert keep_option_t70(b, {"period": 4.0, "t70": 7.6, "area": 27329.0}) == (False, "no gain")
    assert keep_option_t70(b, {"period": 4.5, "t70": 6.5, "area": 30000.0}) == (False, "no gain")
    assert keep_option_t70(b, {"period": 4.5, "t70": 7.60, "area": 27000.0}) == (True, "area")
    assert keep_option_t70(b, {"period": 4.5, "t70": 8.0, "area": 27000.0}) == (False, "T70 worse")
    assert keep_option_t70(b, {"period": 4.5, "t70": None, "area": 1.0, "check": "pass"})[0] is False


def test_refine_options_t70_keep():
    vals = {(): (4.5, 7.5, 1000.0), ("a",): (4.4, 8.0, 1000.0), ("b",): (4.8, 6.0, 1010.0),
            ("a", "b"): (4.7, 6.2, 1010.0)}
    ev = lambda o: dict(zip(("period", "t70", "area"), vals[o]), feats={}, check="pass")
    table = [OptionMove("a", lambda f: True), OptionMove("b", lambda f: True)]
    res = refine_options(ev, (), table, noise=0.01, keep=keep_option_t70)
    assert res.best == ("b",)
    assert "T70" in res.table().splitlines()[0]


from zuspec.synth.explore.refine import (keep_threshold, make_keep_threshold, threshold_best,
                                         threshold_target)


def test_keep_threshold_rules():
    T = 4.80
    inf = {"period": 4.5, "t70": 7.56, "area": 27329.0}
    fe = {"period": 3.4, "t70": 4.50, "area": 30000.0}
    # infeasible -> feasible: kept whatever the area
    assert keep_threshold(T, inf, {"t70": 4.79, "area": 40000.0}) == (True, "meets T*")
    # both infeasible: the T70 rule decides (area band 5 %)
    assert keep_threshold(T, inf, {"t70": 6.0, "area": 28000.0}) == (True, "T70")
    assert keep_threshold(T, inf, {"t70": 6.0, "area": 30000.0}) == (False, "no gain")
    # feasible: area only, no T70 bonus, never back over T*
    assert keep_threshold(T, fe, {"t70": 3.9, "area": 30000.0}) == (False, "no gain")
    assert keep_threshold(T, fe, {"t70": 4.79, "area": 25000.0}) == (True, "area")
    assert keep_threshold(T, fe, {"t70": 4.81, "area": 20000.0}) == (False, "misses T*")
    assert keep_threshold(T, fe, {"t70": 4.0, "area": 29900.0}) == (False, "no gain")   # < area noise
    assert keep_threshold(T, fe, {"t70": 4.0, "area": 1.0, "check": "gate fail"}) == (False, "check")


def test_refine_options_threshold_shrinks_area():
    # start infeasible; +s makes it feasible (bigger); then +a shrinks area at T70 <= T*; +b is faster but
    # bigger (rejected once feasible); +c is smaller but misses T*.
    vals = {(): (6.0, 1000.0), ("s",): (4.5, 1300.0), ("a", "s"): (4.7, 1100.0),
            ("b", "s"): (3.9, 1350.0), ("c", "s"): (5.0, 900.0), ("a", "b", "s"): (4.0, 1150.0),
            ("a", "c", "s"): (5.1, 800.0)}
    ev = lambda o: {"period": 1.0, "t70": vals[o][0], "area": vals[o][1], "feats": {}, "check": "pass"}
    table = [OptionMove(n, lambda f: True) for n in ("s", "b", "c", "a")]
    res = refine_options(ev, (), table, keep=make_keep_threshold(4.8))
    assert res.best == ("a", "s") and res.best_area == 1100.0
    assert [(h.move, h.kept, h.rule) for h in res.history][:2] == [("start", True, "start"), ("+s", True, "meets T*")]


def test_threshold_best_and_target():
    pts = [{"t70": 3.9, "area": 31737.0}, {"t70": 4.7, "area": 28000.0}, {"t70": 4.7, "area": 28000.0 + 1e-9},
           {"t70": 5.3, "area": 20000.0}, {"t70": 4.0, "area": 1.0, "check": "gate fail"}]
    assert threshold_best(pts, 4.8)["area"] == 28000.0
    assert threshold_best(pts, 3.0)["t70"] == 3.9          # none feasible: least T70
    assert threshold_best([], 3.0) is None
    assert threshold_target(4.80, 1.16) == 4.10            # 4.138 -> 4.10
    assert threshold_target(3.94, 1.16) == 3.35
    assert threshold_target(2.0, 1.16) == 2.5              # floor


def test_option_moves_drop():
    t = [OptionMove("drop:p", lambda f: True), OptionMove("drop:q", lambda f: True), OptionMove("r", lambda f: True)]
    assert option_moves(("p", "r"), {}, t) == [("drop:p", ("r",))]
    assert option_moves((), {}, t) == [("r", ("r",))]


def test_refine_options_threshold_drops_option():
    # start feasible with p, q on; dropping q shrinks area and still meets T*; dropping p misses it.
    vals = {("p", "q"): (4.0, 1200.0), ("q",): (5.5, 900.0), ("p",): (4.6, 1000.0), (): (6.0, 800.0)}
    ev = lambda o: {"period": 1.0, "t70": vals[o][0], "area": vals[o][1], "feats": {}, "check": "pass"}
    table = [OptionMove("drop:p", lambda f: True), OptionMove("drop:q", lambda f: True)]
    res = refine_options(ev, ("p", "q"), table, keep=make_keep_threshold(4.8))
    assert res.best == ("p",) and res.best_area == 1000.0
    assert [(h.move, h.kept) for h in res.history] == [("start", True), ("-p", False), ("-q", True), ("-p", False)]


def test_option_moves_swap():
    """17.5: swap:<old>><new> replaces one option by another; skipped unless old is on and new off."""
    from zuspec.synth.explore.refine import OptionMove, option_moves, move_label
    t = [OptionMove("swap:cstate:p.o>slot1:p.o", lambda f: f["t70"] > 1.15, "")]
    assert option_moves(("cstate:p.o", "depth:c.i=0"), {"t70": 1.2}, t) == \
        [("swap:cstate:p.o>slot1:p.o", ("depth:c.i=0", "slot1:p.o"))]
    assert option_moves(("cstate:p.o",), {"t70": 1.1}, t) == []          # trigger off
    assert option_moves(("depth:c.i=0",), {"t70": 1.2}, t) == []         # old not on
    assert option_moves(("cstate:p.o", "slot1:p.o"), {"t70": 1.2}, t) == []  # new on already
    assert move_label("swap:cstate:p.o>slot1:p.o") == "cstate:p.o>slot1:p.o"


def test_group_paths_18_3():
    from zuspec.synth.explore.refine import group_paths, path_group
    assert path_group("wr e(wr_eng).run state addr[14] {start,issue_aw}") == "wr e(wr_eng).run state addr"
    ps = [{"start": "a[1] {s}", "end": "x[3]", "arrival": 3.0, "slack": 0.1},
          {"start": "b", "end": "x[2]", "arrival": 3.1, "slack": 0.0},
          {"start": "c", "end": "out[0]", "arrival": 1.0, "slack": 1.5},
          {"start": "d", "end": "y", "arrival": 2.9, "slack": 0.2}]
    assert group_paths(ps) == [["x", 3.1, 0.0, 2, "b"], ["y", 2.9, 0.2, 1, "d"], ["out", 1.0, 1.5, 1, "c"]]
    assert group_paths(ps, 1) == [["x", 3.1, 0.0, 2, "b"]]


def test_refine_options_screen_18_5a():
    # a screened candidate is not evaluated, is logged as "screened", and does not use up an iteration
    vals = {(): (6.0, 1200.0), ("s",): (4.5, 1100.0), ("b", "s"): (4.6, 900.0), ("c", "s"): (4.0, 1000.0)}
    seen = []
    def ev(o):
        seen.append(o)
        return {"period": 1.0, "t70": vals[o][0], "area": vals[o][1], "feats": {}, "check": "pass"}
    table = [OptionMove(n, lambda f: True) for n in ("s", "c", "b")]
    scr = lambda b, o, name: "no gain" if name == "c" else None
    res = refine_options(ev, (), table, keep=make_keep_threshold(4.8), screen=scr, max_iter=2)
    assert res.best == ("b", "s") and ("c", "s") not in seen
    assert [(h.move, h.rule) for h in res.history] == [("start", "start"), ("+s", "meets T*"),
                                                       ("+c", "screened: no gain"), ("+b", "area")]


def test_refine_options_batch_18_5c():
    # a batch union is one evaluation; a kept union replaces its members; a missed union splits into halves
    vals = {(): (6.0, 1200.0), ("s",): (4.5, 1100.0), ("b", "c", "s"): (4.6, 800.0),
            ("b", "s"): (4.6, 900.0), ("c", "s"): (4.0, 1000.0), ("b", "c", "d", "s"): (5.0, 700.0),
            ("d", "s"): (4.7, 1150.0)}
    seen = []
    def ev(o):
        seen.append(o)
        return {"period": 1.0, "t70": vals[o][0], "area": vals[o][1], "feats": {}, "check": "pass"}
    table = [OptionMove(n, lambda f: True) for n in ("s", "c", "b")]
    bat = lambda b, cands: [cands] if b["t70"] <= 4.8 and len(cands) >= 2 else []
    res = refine_options(ev, (), table, keep=make_keep_threshold(4.8), batch=bat, max_iter=3)
    assert res.best == ("b", "c", "s") and ("c", "s") not in seen and ("b", "s") not in seen
    assert [(h.move, h.rule) for h in res.history] == [("start", "start"), ("+s", "meets T*"), ("+c&+b", "area")]
    # miss: union of c, b, d misses T*; halves [c] (single: left to the single pass) and [b, d] (misses too)
    seen.clear()
    vals[("b", "d", "s")] = (4.9, 850.0)
    table = [OptionMove(n, lambda f: True) for n in ("s", "c", "b", "d")]
    res = refine_options(ev, (), table, keep=make_keep_threshold(4.8), batch=bat, max_iter=4)
    assert res.best == ("c", "s")
    assert [h.move for h in res.history] == ["start", "+s", "+c&+b&+d", "+b&+d", "+c"]
