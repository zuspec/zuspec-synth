"""precompute (fix 13r): a state-only local of an action moves into a
register computed one cycle earlier by a new first action."""
import pytest

pytest.importorskip("pyslang")
pytest.importorskip("zuspec.fe.sv.module_mapper")

import zuspec.ir.core as ir
from zuspec.synth.passes import precompute as pc
from zuspec.synth.passes.guarded_to_task import guarded_to_task, _visit

from test_guarded_to_task import tmm, _comp  # noqa: F401  (fixture)

SRC_FROM = """        out.load(x);
        x <= inc(x); left <= left - 4'd1;"""
SRC_TO = """        logic [7:0] y;
        y = inc(x);
        out.load(y);
        x <= y; left <= left - 4'd1;"""


def _blk(comp):
    (b,) = [b for b in comp.proc_blocks if b.name == "actions"]
    return b


def _acts(b):
    return [s for s in b.body if isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas]


def _names(x, cls=ir.ExprRefLocal):
    out = []
    _visit(x, lambda y: out.append(y.name) if isinstance(y, cls) else None)
    return out


def test_spec():
    assert pc.parse_spec("rd_addr.issue_ar, wr_eng.issue_aw") == \
        {"rd_addr": {"issue_ar"}, "wr_eng": {"issue_aw"}}
    assert pc.actions_for("rd_addr", "rd_addr.a,rd_addrx.b") == {"a"}


def test_move(tmm):
    src = tmm.GMOD.replace(SRC_FROM, SRC_TO)
    assert src != tmm.GMOD
    comp = _comp(tmm, src)
    b = _blk(comp)
    assert pc.precompute(comp, b, ["beat"]) == ["beat"]
    acts = _acts(b)
    assert [a.pragmas["fw_action"] for a in acts] == ["beat_pre", "start", "beat"]
    pre, start, beat = acts
    # P: guard !v only (busy does not feed y = inc(x); out.room is a channel status)
    assert _names(pre.test) == ["beat_pv"]
    # the local is computed in P as in A (blocking), then registered
    assert isinstance(pre.body[0], ir.StmtAnnAssign) and pre.body[0].target.name == "y"
    nb = [(s.targets[0].name, bool(s.pragmas.get("nonblocking"))) for s in pre.body[1:]]
    assert nb == [("y", False), ("beat_q_y", True), ("beat_pv", True)]
    assert pre.body[2].value.name == "y"
    # A: guard has v; y gone, uses q_y; clears v (it writes x)
    assert "beat_pv" in _names(beat.test)
    assert "y" not in _names(beat.body) and "beat_q_y" in _names(beat.body)
    assert beat.body[-1].targets[0].name == "beat_pv"
    # start writes x -> clears v; reset clears v
    assert start.body[-1].targets[0].name == "beat_pv"
    assert b.reset_body[-1].targets[0].name == "beat_pv"
    decls = [s.target.name for s in b.body if isinstance(s, ir.StmtAnnAssign)]
    assert {"beat_pv", "beat_q_y"} <= set(decls)
    # and the task rewrite still accepts it
    guarded_to_task(comp, precompute="")


def test_hook_and_noop(tmm):
    src = tmm.GMOD.replace(SRC_FROM, SRC_TO)
    comp = _comp(tmm, src)
    guarded_to_task(comp, precompute=f"{comp.name}.beat")
    flags = [n for n in _names(comp.proc_blocks[0].body) if n.endswith("_f")]
    assert "beat_pre_f" in flags
    # original GMOD beat has no state-only local: nothing to do
    comp = _comp(tmm)
    assert pc.precompute(comp, _blk(comp), ["beat", "nosuch"]) == []


# -- complement counter (13.3b) ---------------------------------------------

def _csrc(tmm):
    src = tmm.GMOD.replace("left <= d.n;", "left <= desc.item.n;") \
        .replace("out.load(x);", "out.load(x + 8'(desc.item.n - left));")
    assert src.count("desc.item.n - left") == 1 and "left <= desc.item.n;" in src
    return src


def test_complement(tmm):
    comp = _comp(tmm, _csrc(tmm))
    b = _blk(comp)
    assert pc.complement(comp, b, ["beat"]) == ["beat:left"]
    start, beat = _acts(b)
    assert "left_cmp" in [s.target.name for s in b.body if isinstance(s, ir.StmtAnnAssign)]
    # the subtraction is gone from beat; D counts what left lost
    subs = []
    _visit(beat.body, lambda y: subs.append(y) if isinstance(y, ir.ExprBin) and y.op == ir.BinOp.Sub
           and isinstance(y.rhs, ir.ExprRefLocal) and y.rhs.name == "left" else None)
    assert subs == []
    nbs = lambda a: [s for s in a.body if isinstance(s, ir.StmtAssign) and s.targets[0].name == "left_cmp"]
    (s0,) = nbs(start)
    assert s0.value.value == 0
    (s1,) = nbs(beat)
    assert s1.value.op == ir.BinOp.Add and s1.value.lhs.name == "left_cmp"
    assert b.reset_body[-1].targets[0].name == "left_cmp"
    guarded_to_task(comp, compl="")


def test_complement_refused(tmm):
    # a write of left that is neither `left <= c` nor `left <= left - k`
    src = _csrc(tmm).replace("left <= left - 4'd1;", "left <= left >> 1;")
    comp = _comp(tmm, src)
    assert pc.complement(comp, _blk(comp), ["beat"]) == []
    comp = _comp(tmm, _csrc(tmm))
    guarded_to_task(comp, compl=f"{comp.name}.beat")
    assert "left_cmp" in _names(comp.proc_blocks[0].body)
