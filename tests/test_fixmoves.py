"""19.3a: generic fix-move triggers on path-group kinds (zuspec.synth.explore.fixmoves)."""
from zuspec.synth.explore.fixmoves import group_kinds, speed_fix_moves, area_fix_moves


def _fired(worst, opts=(), kind=None):
    f = {"worst": worst, "opts": list(opts), "kind": kind or {"FIFO slots": (10.0, 1.0)}}
    return [m.name for m in speed_fix_moves() + area_fix_moves() if m.fires(f)]


def test_group_kinds_names_of_any_design():
    # a held-out descriptor's names (desc_adrd name(): "adrd.<inst> state <reg>[i]")
    assert group_kinds("adrd.rd state cnt[1]", "adrd.rd state cnt[6]") >= {"self_update", "state_state", "carry_chain"}
    assert "sel_add" in group_kinds("adrd.rd state len[2]", "adrd.rd state cnt[5]")
    assert "zero_test" in group_kinds("(m).run state left[3] {a}", "(m).run state left_cmp[9] {a}")
    assert "loop_state" in group_kinds("u loop state x", "y")
    assert group_kinds("in_port", "out_port") == set()


def test_triggers_and_order():
    names = [m.name for m in speed_fix_moves()]
    assert names == ["fix:9a", "fix:10s", "fix:11a", "fix:13c", "fix:13a", "fix:13s"]
    assert _fired([("p state c[0]", "p state c[5]")]) == ["fix:10s", "fix:13c", "fix:13a"]
    # 13s only with 13a and 13c on; 10s/9a look at the worst path only
    w = [("a", "b"), ("p state c[2]", "p state c_cmp[9]")]
    assert _fired(w) == ["fix:11a", "fix:13a"]
    assert "fix:13s" not in _fired(w) and "fix:13s" in _fired(w, ("fix:13a", "fix:13c"))
    assert "fix:10s" not in _fired(w)
    assert _fired([], kind={"FIFO slots": (10.0, 6.0)}) == ["fix:10c"]
    assert _fired([], kind={}) == []
