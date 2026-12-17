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
    # desc is popped with the last beat (busy <= 0), so its item holds while
    # left counts: the loan-time check accepts the move
    src = tmm.GMOD.replace("left <= d.n;", "left <= desc.item.n;") \
        .replace("        desc.pop();\n", "", 1) \
        .replace("if (last) busy <= 1'b0;", "if (last) begin busy <= 1'b0; desc.pop(); end") \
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


# -- loan-time check of the complement move (14.0) --------------------------

def test_complement_refused_pop_in_opener(tmm):
    # start captures desc.item.n and pops desc in the same action: the item
    # beat reads afterwards is the next descriptor's -> refused
    comp = _comp(tmm, _csrc(tmm).replace("if (last) begin busy <= 1'b0; desc.pop(); end",
                                         "if (last) busy <= 1'b0;").replace(
        "x <= d.a; left <= desc.item.n; busy <= 1'b1;", "x <= d.a; left <= desc.item.n; busy <= 1'b1; desc.pop();"))
    refused = []
    assert pc.complement(comp, _blk(comp), ["beat"], refused=refused) == []
    assert "opener start also changes" in refused[0]
    # popping on every beat (not only on the last one, under busy <= 0) is refused too
    comp = _comp(tmm, _csrc(tmm).replace("if (last) begin busy <= 1'b0; desc.pop(); end",
                                         "desc.pop(); if (last) busy <= 1'b0;"))
    refused = []
    assert pc.complement(comp, _blk(comp), ["beat"], refused=refused) == []
    assert "user beat" in refused[0]


def test_complement_refused_state_c(tmm):
    # c reads x, a register written by start and beat -> c changes while
    # left counts; refused, with a reason
    src = _csrc(tmm).replace("desc.item.n", "x[3:0]")
    comp = _comp(tmm, src)
    refused = []
    assert pc.complement(comp, _blk(comp), ["beat"], refused=refused) == []
    assert refused and refused[0].startswith("left:")


# -- 14.3b: a put port driven from state (loans.put_from_state) ------------

from zuspec.synth.passes import loans as _loans  # noqa: E402

_HSRC = '''
module eng (input logic clk, input logic rst, rv_if.cons desc, rv_if.prod out);
  import tp::*;
  logic       run;
  logic       bv;
  logic [7:0] x;
  logic [7:0] q;
  logic [3:0] left;
  always_ff @(posedge clk) begin
    if (rst) begin
      run <= 1'b0; bv <= 1'b0;
    end else begin
      if (desc.has && !run) begin : start
        x <= desc.item.a; left <= desc.item.n; run <= 1'b1; bv <= 1'b0;
      end
      if (run && !bv && left != 4'd0) begin : size
        q <= x + 8'd1; bv <= 1'b1;
      end
      if (run && bv && out.room) begin : issue
        out.load(q);
        x <= x + 8'd1; left <= left - 4'd1; bv <= 1'b0;
      end
      if (run && left == 4'd0) begin : finish
        run <= 1'b0;
        desc.pop();
      end
    end
  end
endmodule
'''


def test_from_state_gmod(tmm):
    # beat: valid = busy; x and busy change only in start (!busy) and beat
    act, g, item, why = _loans.put_from_state(_blk(_comp(tmm)), "out")
    assert (act, why) == ("beat", None) and _names(g) == ["busy"]


def test_from_state_invariant(tmm):
    # finish may fire with run && bv by its atoms; bv => left != 0 (size sets
    # bv under left != 0; start and issue write left and clear bv) rules it out
    b = _blk(_comp(tmm, _HSRC))
    assert len(_loans.implied(b, "bv")) == 1
    act, g, item, why = _loans.put_from_state(b, "out")
    assert (act, why) == ("issue", None) and sorted(_names(g)) == ["bv", "run"]


def test_from_state_refused(tmm):
    # start no longer clears bv: the invariant fails, finish may drop valid
    b = _blk(_comp(tmm, _HSRC.replace(" run <= 1'b1; bv <= 1'b0;", " run <= 1'b1;")))
    assert _loans.implied(b, "bv") == []
    _, _, _, why = _loans.put_from_state(b, "out")
    assert why and "finish may change valid" in why
    # start may fire while busy and write x, beat's item
    b = _blk(_comp(tmm, tmm.GMOD.replace("if (!busy && desc.has)", "if (desc.has)")))
    _, _, _, why = _loans.put_from_state(b, "out")
    assert why and "start may change" in why
