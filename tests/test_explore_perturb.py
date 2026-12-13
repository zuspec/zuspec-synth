"""Perturbed design copies (zuspec.synth.explore.perturb)."""
import json
import os
import shutil
import subprocess

import pytest

from zuspec.synth.explore import perturb as pt

RTL = """// top
module top (input wire clk, input wire [7:0] a, output reg [7:0] y);
  wire [7:0] t0 = a + 8'h01;   // inc
  wire [7:0] t1;
  reg  [7:0] q;
  assign t1 = t0 ^ 8'hA5;
  sub u_sub (.x(t1), .z());
  always @(posedge clk) begin q <= t1; end
  always @(posedge clk) begin y <= q; end
endmodule
module sub (input wire [7:0] x, output wire [7:0] z);
  wire [7:0] w = ~x;
  assign z = w;
endmodule
"""
SDC = "current_design top\nset clk_io_pct 0.2\n"
TB = "module tb; top dut(); endmodule\n"


@pytest.fixture
def flow(tmp_path):
    d = tmp_path / "designs" / "top"
    (d / "tb").mkdir(parents=True)
    (d / "top.v").write_text(RTL)
    (d / "constraint.sdc").write_text(SDC)
    (d / "tb" / "tb.v").write_text(TB)
    return str(tmp_path)


def _read(flow, n, f):
    with open(os.path.join(flow, "designs", n, f)) as fp:
        return fp.read()


def test_copy(flow):
    n = pt.perturb(flow, "top", 3)
    assert n == "top__p3"
    v = _read(flow, n, "top__p3.v")
    assert "module top__p3 (" in v and "sub__p3 " in v and "module sub__p3" in v
    for port in ("clk", "a", "y", "x", "z"):
        assert port in v
    pj = json.loads(_read(flow, n, "perturb.json"))
    for old in ("t0", "t1", "q", "u_sub"):
        assert old in pj["names"]["top"]
        assert " %s " % old not in v
    assert ".x(" in v                       # port connection names kept
    assert "//" not in v
    assert "current_design top__p3" in _read(flow, n, "constraint.sdc")
    assert "top__p3 dut" in _read(flow, n, "tb/tb.v")
    assert 0.95 <= pj["period_factor"] <= 1.05
    if shutil.which("iverilog"):
        r = subprocess.run(["iverilog", "-o", os.devnull,
                            os.path.join(flow, "designs", n, "top__p3.v")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_deterministic_and_seeded(flow):
    pt.perturb(flow, "top", 1)
    a = _read(flow, "top__p1", "top__p1.v")
    pt.perturb(flow, "top", 1, force=True)
    assert _read(flow, "top__p1", "top__p1.v") == a
    pt.perturb(flow, "top", 2)
    assert _read(flow, "top__p2", "top__p2.v").replace("__p2", "__p1") != a


def test_refuses(flow):
    with pytest.raises(ValueError):
        pt.perturb(flow, "top", 0)
    pt.perturb(flow, "top", 1)
    with pytest.raises(FileExistsError):
        pt.perturb(flow, "top", 1)
    with pytest.raises(ValueError):
        pt.tokenize("`define X 1\n")
