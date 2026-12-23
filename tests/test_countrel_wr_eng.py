"""proc.countrel_decl: the relation declared for the write engine (wr_eng: AXIS beats left ``in_left`` beside
bytes left and W beats left) is proved for the split form of a ``=0s`` address port too (passes.putsplit),
where ``left`` has moved on and ``addr`` has not while the put is pending."""
import shutil

import pytest

pytest.importorskip("pyslang")
modtop = pytest.importorskip("fw.hdl.fe.sv.modtop")

RV_IF = """
// Transfer: rising edge with valid && ready. The module's side has a one-entry buffer; the other side is pins (*_TASK = 0).
interface rv_if #(type T = logic, int unsigned BUF = 1, bit PUT_TASK = 1, bit GET_TASK = 1) (input logic clk, input logic rst);
  bit valid, ready;  T data;
  wire xfer = valid && ready && !rst;
  T pmem, cmem;  bit pwr_b, pwr_q, prd_q, cwr_q, crd_b, crd_q;
  wire room = pwr_q == prd_q;
  wire has = cwr_q != crd_q;
  T item;
  assign item = cmem;
  function automatic void load(input T d); pmem <= d; pwr_q <= !pwr_q; endfunction
  function automatic void pop(); crd_q <= !crd_q; endfunction
  if (PUT_TASK) begin : g_put
    assign valid = pwr_q != prd_q;
    assign data = pmem;
    always_ff @(posedge clk) if (rst) prd_q <= pwr_q; else if (xfer) prd_q <= !prd_q;
  end
  if (GET_TASK) begin : g_get
    assign ready = cwr_q == crd_q;
    always_ff @(posedge clk) if (rst) cwr_q <= crd_q; else if (xfer) begin cmem <= data; cwr_q <= !cwr_q; end
  end
  task automatic put(input T d);     // returns when the item is in the buffer, not when it is taken
    while (rst) @(posedge clk);
    while (pwr_b != (prd_q ^ xfer)) @(posedge clk);
    pmem <= d; pwr_b = !pwr_b; pwr_q <= pwr_b;
  endtask
  task automatic get(output T d);
    while (rst) @(posedge clk);
    while (crd_b == (cwr_q ^ xfer)) @(posedge clk);
    d = (crd_b == cwr_q) ? data : cmem;
    crd_b = !crd_b; crd_q <= crd_b;
  endtask
  modport prod (output valid, output data, input ready, import put, input room, import load);
  modport cons (input valid, input data, output ready, import get, input has, input item, import pop);
endinterface
"""

PKG = """
package wt_pkg;
  typedef struct packed { logic [15:0] addr; logic [9:0] len; logic [7:0] tag; } desc_t;
  typedef struct packed { logic [15:0] addr; logic [7:0] len; } aw_t;
  typedef struct packed { logic [31:0] data; logic last; } beat_t;
endpackage
"""

# fw-axi-dma's write engine without unaligned transfers, the 4K limit and the status entries; the declaration
# goes by the component's and the registers' names
# (fix 17a refuses when fmask is constant, or when finish does not depend on ended). desc=0h:len: the legal
# length is assumed on the pins, so the proof needs a descriptor that is not buffered
ENG = """
module wr_eng (input logic clk, input logic rst, rv_if.cons desc, rv_if.prod aw, rv_if.cons axis, rv_if.prod w);
  import wt_pkg::*;
  bit run, bon, ended, fin;
  bit [15:0] addr;  bit [9:0] left;  bit [8:0] in_left;  bit [7:0] out_left;  bit [3:0] fmask;
  desc_t d;
  localparam bit [9:0] OFF_MASK = 10'd0;    // aligned
  assign d = desc.item;
  wire [9:0] d_off = 10'(d.addr) & OFF_MASK;
  wire need_in = !ended && in_left != 0;
  wire bdone = run && !bon && (left == 0 || fin);
  always_ff @(posedge clk)
    if (rst) begin run <= 1'b0; bon <= 1'b0; end
    else begin
      if (desc.has && !run) begin : start
        addr <= d.addr & 16'hfffc; left <= d.len; in_left <= 9'((d.len + 10'd3) >> 2);
        fmask <= 4'hf << d_off; ended <= 1'b0; fin <= 1'b0; run <= 1'b1;
      end
      if (run && !bon && left != 0 && !fin && aw.room) begin : issue_aw
        bit [9:0] b;
        bit [7:0] len;
        b = left < 10'd64 ? left : 10'd64;
        len = 8'((b - 10'd1) >> 2);
        aw.load('{addr: addr, len: len});
        addr <= addr + 16'(b); left <= left - b; out_left <= len; bon <= 1'b1;
      end
      if (bon && w.room && (!need_in || axis.has)) begin : beat
        beat_t x;
        bit en;
        x = axis.item;
        en = need_in ? x.last : ended;
        if (need_in) begin axis.pop(); in_left <= in_left - 9'd1; end
        w.load('{data: x.data & {8{fmask}}, last: out_left == 0});
        fmask <= 4'hf; ended <= en; fin <= en;
        if (out_left == 0) bon <= 1'b0; else out_left <= out_left - 8'd1;
      end
      if (bdone && !ended && axis.has) begin : drop
        ended <= axis.item.last;
        axis.pop();
      end
      if (bdone && ended) begin : finish
        run <= 1'b0;
        desc.pop();
      end
    end
endmodule
"""

TOP = """
module top import wt_pkg::*; (input logic clk, input logic rst,
    input logic desc_valid, input desc_t desc_data, output logic desc_ready,
    output logic aw_valid, output aw_t aw_data, input logic aw_ready,
    input logic axis_valid, input beat_t axis_data, output logic axis_ready,
    output logic w_valid, output beat_t w_data, input logic w_ready);
  rv_if #(.T(desc_t), .PUT_TASK(0)) c_desc (.clk(clk), .rst(rst));
  rv_if #(.T(aw_t), .GET_TASK(0)) c_aw (.clk(clk), .rst(rst));
  rv_if #(.T(beat_t), .PUT_TASK(0)) c_axis (.clk(clk), .rst(rst));
  rv_if #(.T(beat_t), .GET_TASK(0)) c_w (.clk(clk), .rst(rst));
  assign c_desc.valid = desc_valid; assign c_desc.data = desc_data; assign desc_ready = c_desc.ready;
  assign aw_valid = c_aw.valid; assign aw_data = c_aw.data; assign c_aw.ready = aw_ready;
  assign c_axis.valid = axis_valid; assign c_axis.data = axis_data; assign axis_ready = c_axis.ready;
  assign w_valid = c_w.valid; assign w_data = c_w.data; assign c_w.ready = w_ready;
  wr_eng e (.clk(clk), .rst(rst), .desc(c_desc.cons), .aw(c_aw.prod), .axis(c_axis.cons), .w(c_w.prod));
endmodule
"""


@pytest.mark.parametrize("aw", ["1", "0s"])
def test_wr_eng_count_goes(tmp_path, monkeypatch, aw):
    if not shutil.which("sby") or not shutil.which("boolector"):
        pytest.skip("no sby with boolector")
    monkeypatch.setenv("ZS_COUNTREL_SBY", str(tmp_path / "sby"))
    srcs = []
    for n, s in (("rv_if", RV_IF), ("wt_pkg", PKG), ("wr_eng", ENG), ("top", TOP)):
        srcs.append(tmp_path / f"{n}.sv")
        srcs[-1].write_text(s)
    out = tmp_path / "out"
    modtop.emit_module_top(srcs, "top", out, imports=["wt_pkg"], work_dir=tmp_path / "work",
                           run_compl="wr_eng.beat",
                           run_q3_fix_on="9a,10c,10s,11a,13a,13c,13s,17a,17b".split(","), run_precompute="wr_eng.issue_aw",
                           run_port_depth=f"wr_eng.aw={aw};wr_eng.desc=0h:len")
    sv = (out / "wr_eng.sv").read_text()
    assert ("issue_aw_pend" in sv) == (aw == "0s")     # split
    assert "in_left" not in sv      # aligned: the declared extra beat is constant 0 and goes as well
