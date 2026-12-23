"""passes.putsplit: the action that loads a ``=0s`` put port is split where
another put port waits on it, so that its item waits for ready but the
rest of the engine does not."""
import copy
import importlib.util
import os

import pytest

pytest.importorskip("pyslang")
pytest.importorskip("zuspec.fe.sv.module_mapper")

import zuspec.ir.core as ir
from zuspec.synth.passes import precompute as PC
from zuspec.synth.passes.guarded_to_task import guarded_to_task, split_puts
from zuspec.synth.passes.precompute import _key
from zuspec.synth.passes.putsplit import _acts, _names, _writes, split_put
from zuspec.synth.passes.run_lower import port_depths, port_states

_TMM = os.path.join(os.path.dirname(__file__), "..", "..", "zuspec-fe-sv", "tests", "unit",
                    "test_module_mapper.py")


@pytest.fixture(scope="module")
def tmm():
    if not os.path.isfile(_TMM):
        pytest.skip("zuspec-fe-sv tests not beside zuspec-synth")
    spec = importlib.util.spec_from_file_location("_tmm_ps", _TMM)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# a write engine: W beats follow their AW (bon), the address steps per burst
ENG = """
module eng (input logic clk, input logic rst, rv_if.cons desc, rv_if.prod aw, rv_if.prod w);
  import tp::*;
  logic run, bon;
  logic [7:0] addr, n;
  always_ff @(posedge clk)
    if (rst) begin run <= 1'b0; bon <= 1'b0; end
    else begin
      if (!run && desc.has) begin : start
        addr <= 8'd0; n <= 8'd3; run <= 1'b1;
        desc.pop();
      end
      if (run && !bon && n != 0 && aw.room) begin : issue
        aw.load(addr);
        addr <= addr + 8'd4; n <= n - 8'd1; bon <= 1'b1;
      end
      if (bon && w.room) begin : beat
        w.load(8'd1);
        bon <= 1'b0;
      end
      if (run && !bon && n == 0) begin : finish
        run <= 1'b0;
      end
    end
endmodule
"""

TOP = """
module top (input logic clk, input logic rst);
  rv_if #(.T(tp::desc_t)) c_desc (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) c_aw (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) c_w (.clk(clk), .rst(rst));
  eng u (.clk(clk), .rst(rst), .desc(c_desc.cons), .aw(c_aw.prod), .w(c_w.prod));
endmodule
"""


def _comp(tmm, src):
    comp, errs = tmm._gmap(src + TOP)
    assert errs == [] and comp is not None
    return comp


def _blk(tmm, src):
    return next(b for b in _comp(tmm, src).proc_blocks if b.name == "actions")


def _refused(tmm, src, match, port="aw"):
    b = _blk(tmm, src)
    k = _key(b.body)
    new, why = split_put(b, port)
    assert new is b and _key(b.body) == k
    assert why and match in why, why


def test_split(tmm):
    b = _blk(tmm, ENG)
    k = _key(b.body)
    new, why = split_put(b, "aw")
    assert why is None and new is not b and _key(b.body) == k
    a = _acts(new)
    st = {s.target.name for s in new.body if isinstance(s, ir.StmtAnnAssign)}
    assert list(a) == ["start", "issue", "issue_taken", "beat", "finish"]
    assert "issue_pend" in st
    # the address moves on when AW is taken, all else when it is offered
    assert _writes(a["issue"].body, st) == {"n", "bon", "issue_pend"}
    assert _writes(a["issue_taken"].body, st) == {"addr", "issue_pend"}
    # the next command may not reload the address of the waiting AW; the beats go on
    assert {n for n, s in a.items() if "issue_pend" in _names(s.test)} == {"start", "issue", "issue_taken"}


def test_split_locals_and_conditions(tmm):
    # the item and the delayed write go through locals and an if: all of it is delayed
    src = ENG.replace("        aw.load(addr);\n        addr <= addr + 8'd4;", """        logic [7:0] x, y;
        x = addr | 8'd1; y = step + 8'd4;
        aw.load(x);
        if (step != 0) addr <= y;
        step <= step + 8'd1;""").replace("logic [7:0] addr, n;", "logic [7:0] addr, n, step;")
    new, why = split_put(_blk(tmm, src), "aw")
    assert why is None
    a = _acts(new)
    st = {s.target.name for s in new.body if isinstance(s, ir.StmtAnnAssign)}
    assert _writes(a["issue_taken"].body, st) == {"addr", "step", "issue_pend"}
    assert _writes(a["issue"].body, st) == {"n", "bon", "issue_pend"}
    assert not {"x", "y"} & _names(a["issue"].body)


def test_not_split_when_nothing_waits(tmm):
    # beats that do not depend on the AW action: no flag
    b = _blk(tmm, ENG.replace("if (bon && w.room)", "if (w.room)"))
    assert split_put(b, "aw") == (b, None)
    b = _blk(tmm, ENG)
    assert split_put(b, "w")[1] is None


def test_split_after_precompute(tmm):
    # beat counts n: as written it would have to wait for AW; with the burst
    # length registered ahead (precompute) it does not
    src = ENG.replace("addr <= addr + 8'd4; n <= n - 8'd1; bon <= 1'b1;",
                      "len = n + 8'd1; addr <= addr + len; bon <= 1'b1;") \
             .replace("aw.load(addr);", "logic [7:0] len;\n        aw.load(addr);") \
             .replace("        bon <= 1'b0;\n      end\n      if (run", "        bon <= 1'b0; n <= n - 8'd1;\n      end\n      if (run")
    _refused(tmm, src, "beat would have to wait for aw")
    comp = _comp(tmm, src)
    b = next(b for b in comp.proc_blocks if b.name == "actions")
    assert PC.precompute(comp, b, ["issue"]) == ["issue"]
    new, why = split_put(b, "aw")
    assert why is None, why
    a = _acts(new)
    assert {n for n, s in a.items() if "issue_pend" in _names(s.test)} == \
        {"start", "issue", "issue_taken", "issue_pre"}


def test_refused(tmm):
    # the beat reads the address, which moves on only when AW is taken
    _refused(tmm, ENG.replace("w.load(8'd1)", "w.load(addr)"), "beat would have to wait for aw (it reads addr")
    # the item is the head of a channel
    _refused(tmm, ENG.replace("aw.load(addr)", "aw.load(desc.item.a)"), "uses desc.item")
    # start may fire with issue and overwrite the address
    _refused(tmm, ENG.replace("if (!run && desc.has)", "if (desc.has)"), "start may change addr")
    # another action looks at aw.room
    _refused(tmm, ENG.replace("if (run && !bon && n == 0)", "if (run && !bon && n == 0 && aw.room)"),
             "aw is also read outside")
    # snap would wait, beat and count not: the source fires them together, on the same state
    _refused(tmm, ENG.replace("logic [7:0] addr, n;", "logic [7:0] addr, n, k, j;").replace(
        "      if (run && !bon && n == 0) begin : finish",
        "      if (bon) begin : snap\n        k <= addr + j;\n      end\n"
        "      if (bon) begin : count\n        j <= k;\n      end\n"
        "      if (run && !bon && n == 0) begin : finish"), "snap would have to wait for aw, but fires together")


# a read engine: the command to the data side (w) and the addresses are
# separate actions on a descriptor that stays in its channel until finish
RD = """
module eng (input logic clk, input logic rst, rv_if.cons desc, rv_if.prod aw, rv_if.prod w);
  import tp::*;
  logic run, sent;
  logic [7:0] addr, n;
  always_ff @(posedge clk)
    if (rst) begin run <= 1'b0; sent <= 1'b0; end
    else begin
      if (desc.has && !sent && w.room) begin : cmd
        w.load(8'd1);
        sent <= 1'b1;
      end
      if (desc.has && !run) begin : start
        addr <= desc.item.a; n <= 8'd3; run <= 1'b1;
      end
      if (run && n != 0 && aw.room) begin : issue
        aw.load(addr);
        addr <= addr + 8'd4; n <= n - 8'd1;
      end
      if (run && n == 0 && sent) begin : finish
        run <= 1'b0; sent <= 1'b0;
        desc.pop();
      end
    end
endmodule
"""


def test_split_next_command_may_wait(tmm):
    # start waits for the last address, and the w of the command after it with
    # it: that is a later command's, so it is no reason to refuse
    b = _blk(tmm, RD)
    new, why = split_put(b, "aw")
    assert why is None and new is not b, why
    a = _acts(new)
    assert {n for n, s in a.items() if "issue_pend" in _names(s.test)} == \
        {"start", "issue", "issue_taken"}
    # start takes the item itself: the pop in finish no longer ends start's command
    _refused(tmm, RD.replace("run <= 1'b1;", "run <= 1'b1; desc.pop();"), "start would have to wait for aw")
    # the pop depends on a condition: not surely the end of the command
    _refused(tmm, RD.replace("desc.pop();", "if (addr != 0) desc.pop();"), "start would have to wait for aw")


def test_split_puts_task(tmm):
    comp = _comp(tmm, ENG)
    guarded_to_task(comp)
    t = comp.proc_blocks[0]
    k = _key(t.body)
    s = split_puts(comp, t, ["aw"])
    assert s is not t and _key(t.body) == k
    assert s.fw_from_state["aw"] is None and s.fw_put_action["aw"] == "issue_taken"
    assert split_puts(comp, t, ["w"]).fw_from_state["w"] is None
    # type names qualified by the front end since are kept; any other change is an error
    t2 = copy.copy(t)
    t2.body = copy.deepcopy(t.body)
    t2.body[-1].body.pop(0)
    with pytest.raises(Exception, match="was changed after"):
        split_puts(comp, t2, ["aw"])
    # a refusal is the port's verdict, and names the way out
    comp = _comp(tmm, ENG.replace("w.load(8'd1)", "w.load(addr)"))
    guarded_to_task(comp)
    s = split_puts(comp, comp.proc_blocks[0], ["aw"])
    assert "beat would have to wait" in s.fw_from_state["aw"] and "=0t" in s.fw_from_state["aw"]
    assert comp.proc_blocks[0].fw_from_state["aw"] is None


def test_depth_0t():
    spec = "eng.aw=0t;eng.w=0s"
    assert port_depths(spec, "eng") == {"aw": 0, "w": 0}
    assert port_states(spec, "eng") == {"aw": "0t", "w": "0s"}
