"""Unit tests for zuspec.synth.explore.gnames (STA registers -> G-form names)."""
from zuspec.synth.explore.gnames import (flop_q_map, gform_channels, gname, name_paths, no_flop,
                                          parse_modules, parse_structs)

PKG = """
package t_pkg;
  typedef struct packed {
    bit [3:0] len;
    bit [1:0] tag;
    bit last;
  } ent_t;
endpackage
"""

EMIT = """
module eng(
  input logic clk,
  input logic rst,
  output logic ent_valid,
  input logic ent_ready,
  output t_pkg::ent_t ent_data
);
  logic run__state;
  logic [3:0] run_left;
  logic [6:0] run_ent_m0;
  always_ff @(posedge clk) begin
    if (rst) begin
      run__state <= 1'd0;
      run_left <= 4'd0;
      run_ent_wp <= 1'd0;
    end else begin
      run__state <= 1'd1;
      run_ent_m0 <= {run_left, 3'd0};
    end
  end
endmodule

module top_pins(
  input logic clk,
  input logic rst
);
  eng e (
    .clk(clk),
    .rst(rst),
    .ent_valid(e_ent_valid),
    .ent_ready(e_ent_ready),
    .ent_data(e_ent_data)
  );
endmodule

module top(
  input logic clk,
  input logic rst
);
  top_pins u (
    .clk(clk),
    .rst(rst)
  );
endmodule
"""

NETLIST = r"""
  sky130_fd_sc_hd__dfxtp_1 _10_ (
    .CLK(clk),
    .D(_1_),
    .Q(\x.u_eng.u.e.run_ent_m0 [5])
  );
  sky130_fd_sc_hd__dfxtp_4 _11_ (
    .CLK(clk),
    .D(_2_),
    .Q(\x.u_eng.u.e.run__state )
  );
  sky130_fd_sc_hd__nand2_1 _12_ (
    .A(a),
    .Y(b)
  );
"""

ROOTS = {"x.u_eng": "top"}


def _load():
    mods = parse_modules(EMIT)
    return mods, parse_structs(PKG)


def test_parse():
    mods, structs = _load()
    assert structs == {"ent_t": [("len", 4), ("tag", 2), ("last", 1)]}
    assert mods["eng"].ports["ent_data"] == "ent_t"
    assert mods["eng"].regs == ["run__state", "run_left", "run_ent_wp", "run_ent_m0"]
    assert mods["top_pins"].insts["e"][0] == "eng"
    assert mods["top"].insts["u"][0] == "top_pins"


def test_flop_q_map():
    assert flop_q_map(NETLIST) == {"_10_": "x.u_eng.u.e.run_ent_m0[5]", "_11_": "x.u_eng.u.e.run__state"}


def test_gname_kinds():
    mods, structs = _load()
    g = gname("x.u_eng.u.e.run_ent_m0[5]", mods, structs, ROOTS)
    assert (g.inst, g.module, g.proc, g.kind, g.name, g.slot, g.bit, g.field, g.channel) == \
        ("x.u_eng.u.e", "eng", "run", "slot", "ent", 0, 5, "len[2]", "e_ent_data")
    assert str(g) == "e(eng).run port ent ch e_ent_data slot 0[5] .len[2]"
    assert gname("x.u_eng.u.e.run__state", mods, structs, ROOTS).kind == "loop-state"
    s = gname("x.u_eng.u.e.run_left[2]", mods, structs, ROOTS)
    assert (s.kind, s.name, s.bit) == ("state", "left", 2)
    assert gname("x.u_eng.u.e.run_ent_wp", mods, structs, ROOTS).kind == "wp"
    assert gname("other.q", mods, structs, ROOTS).kind == "?"


def test_name_paths_and_no_flop():
    mods, structs = _load()
    cells = flop_q_map(NETLIST)
    ps = name_paths([{"start": "_11_", "end": "_10_", "arrival": 1.0, "slack": -0.5}],
                    cells, mods, structs, ROOTS)
    assert ps[0]["start_g"].kind == "loop-state" and ps[0]["end_g"].field == "len[2]"
    assert no_flop(cells, mods, ROOTS) == ["x.u_eng.u.e.run_left", "x.u_eng.u.e.run_ent_wp"]


def test_gform_channels():
    src = "module t import p::*; #(parameter bit UNAL = 1'b0) (input clk);\n  wr_eng #(.UNAL(UNAL)) e (.clk(clk), .ent(ent_e));\nendmodule\n"
    assert gform_channels(src) == {("e", "clk"): "clk", ("e", "ent"): "ent_e"}


def test_gform_actions():
    from zuspec.synth.explore.gnames import gform_actions
    src = """
    always_ff @(posedge clk)
        if (rst) begin
            run <= 1'b0;
        end else begin
            if (desc.has && !run) begin : start
                addr <= d.addr;   // why: begin end
                run <= 1'b1;
            end
            if (run) begin : issue
                aw.load('{addr: addr});
                addr <= addr + 1;
                if (x) begin
                    ent.load(e);
                end
            end
            if (fin) begin : finish
                run <= 1'b0;
                desc.pop();
            end
        end
    """
    a = gform_actions(src)
    assert a["addr"] == ["start", "issue"]
    assert a["run"] == ["start", "finish"]
    assert a["ent"] == ["issue"] and a["aw"] == ["issue"] and a["desc.pop"] == ["finish"]
