"""split (batch 19.1): one G-form engine serving independent streams becomes
one engine per stream; actions that share a channel or state stay together."""
import pytest

pytest.importorskip("pyslang")
pytest.importorskip("zuspec.fe.sv.module_mapper")

import zuspec.ir.core as ir
from zuspec.synth.passes import split as sp
from zuspec.synth.passes.guarded_to_task import guarded_to_task

from test_guarded_to_task import tmm, _comp  # noqa: F401  (fixture)

# two paths like axi_dma_desc_mux: a 2:1 alternating mux (a0/a1 share `last`
# and `m`) and a pass-through (t) on its own channels
TWO = '''
module eng (input logic clk, input logic rst, rv_if.cons s0, rv_if.cons s1,
            rv_if.prod m, rv_if.cons si, rv_if.prod o);
  logic last;
  logic [7:0] cnt;
  always_ff @(posedge clk) begin
    if (rst) begin
      last <= 1'b1;
      cnt <= 8'd0;
    end else begin
      if (m.room && s0.has && (last || !s1.has)) begin : a0
        m.load(s0.item);
        s0.pop();
        last <= 1'b0;
      end
      if (m.room && s1.has && (!last || !s0.has)) begin : a1
        m.load(s1.item);
        s1.pop();
        last <= 1'b1;
      end
      if (si.has && o.room) begin : t
        o.load(si.item + cnt);
        si.pop();
        cnt <= cnt + 8'd1;
      end
    end
  end
endmodule
module top (input logic clk, input logic rst);
  rv_if #(.T(logic [7:0])) c0 (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) c1 (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) cm (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) ci (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) co (.clk(clk), .rst(rst));
  eng u (.clk(clk), .rst(rst), .s0(c0.cons), .s1(c1.cons), .m(cm.prod), .si(ci.cons), .o(co.prod));
endmodule
'''


def _two(tmm):
    comp, errs = tmm._gmap(TWO)
    assert errs == [] and comp is not None
    return comp


def _acts(c):
    (b,) = [b for b in c.proc_blocks if b.name == "actions"]
    return b, [s.pragmas["fw_action"] for s in b.body
               if isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas]


def _decls(b):
    return [s.target.name for s in b.body if isinstance(s, ir.StmtAnnAssign)]


def test_streams_and_split(tmm):
    comp = _two(tmm)
    assert sp.streams(comp) == [["a0", "a1"], ["t"]]
    mux, thru = sp.split(comp, names=["eng_mux", "eng_thru"])
    b, acts = _acts(mux)
    assert mux.name == "eng_mux" and acts == ["a0", "a1"] and _decls(b) == ["last"]
    assert {e.name for e in mux.api_endpoints} >= {"s0", "s1", "m"}
    assert not {"si", "o"} & {e.name for e in mux.api_endpoints}
    assert [s.targets[0].name for s in b.reset_body] == ["last"]
    b, acts = _acts(thru)
    assert acts == ["t"] and _decls(b) == ["cnt"]
    assert not {"s0", "s1", "m"} & {e.name for e in thru.api_endpoints}
    assert [s.targets[0].name for s in b.reset_body] == ["cnt"]
    # the original is untouched, and each part still lowers
    assert _acts(comp)[1] == ["a0", "a1", "t"]
    for c in (mux, thru):
        guarded_to_task(c)


def test_refuse_shared(tmm):
    comp = _two(tmm)
    with pytest.raises(sp.SplitError):
        sp.split(comp, "a0|a1,t")       # a0/a1 share m and last
    assert len(sp.split(comp, "a0,a1,t")) == 1
    with pytest.raises(sp.SplitError):
        sp.split(comp, "a0,a1")         # t missing


def test_one_stream(tmm):
    comp = _comp(tmm)                   # start/beat share busy
    assert sp.streams(comp) == [["start", "beat"]]


# threads (19.1b): w owns `cnt`, r only reads it -> two run() tasks in one
# component, `cnt` a component field; written by both -> refused
THR = '''
module eng (input logic clk, input logic rst, rv_if.cons si, rv_if.cons q, rv_if.prod o);
  logic [7:0] cnt;
  always_ff @(posedge clk) begin
    if (rst) begin
      cnt <= 8'd0;
    end else begin
      if (si.has) begin : w
        cnt <= cnt + si.item;
        si.pop();
      end
      if (q.has && o.room) begin : r
        o.load(q.item + cnt);
        q.pop();
        %s
      end
    end
  end
endmodule
module top (input logic clk, input logic rst);
  rv_if #(.T(logic [7:0])) ci (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) cq (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) co (.clk(clk), .rst(rst));
  eng u (.clk(clk), .rst(rst), .si(ci.cons), .q(cq.cons), .o(co.prod));
endmodule
'''


def test_threads_shared_reader(tmm):
    comp, errs = tmm._gmap(THR % "")
    assert errs == [] and comp is not None
    assert sp.streams(comp) == [["w", "r"]]          # one engine: cnt is shared
    assert sorted(sp.thread_streams(comp)) == [["r"], ["w"]]
    c = sp.threads(comp)
    assert c.name == comp.name
    tasks = sorted(b.name for b in c.proc_blocks if b.kind == ir.ProcKind.TASK)
    assert tasks == ["run_s0", "run_s1"]
    assert not any(b.name == "actions" for b in c.proc_blocks)
    assert "cnt" in [f.name for f in c.fields]
    assert _acts(comp)[1] == ["w", "r"]               # original untouched


def test_threads_refuse_two_writers(tmm):
    comp, errs = tmm._gmap(THR % "cnt <= 8'd0;")
    assert errs == [] and comp is not None
    assert sp.thread_streams(comp) == [["w", "r"]]
    with pytest.raises(sp.SplitError):
        sp.threads(comp, "w|r")
