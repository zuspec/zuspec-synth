"""LI-equivalence fuzzer (proc/lifuzz.py): equal designs with different timing
pass, and timing-dependent bugs are caught."""
import shutil

import pytest

from zuspec.synth.proc.lifuzz import Chan, Design, check_li

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")

CHANS = [Chan("a", "in", "a_valid", "a_ready", [("a_data", 8)]),
         Chan("o", "out", "o_valid", "o_ready", [("o_data", 8)])]

HDR = ("(input clk, input rst, input a_valid, output a_ready, input [7:0] a_data,\n"
       " output o_valid, input o_ready, output [7:0] o_data);\n")

# one-slot register stage: o = a + 1
REG1 = "module reg1" + HDR + """
  reg v; reg [7:0] d;
  assign a_ready = !v || o_ready; assign o_valid = v; assign o_data = d;
  always @(posedge clk) if (rst) v <= 0; else if (a_ready) begin v <= a_valid; if (a_valid) d <= a_data + 1; end
endmodule
"""

# two slots in series, ready-registered second slot: same function, more latency
REG2 = "module reg2" + HDR + """
  wire m_valid, m_ready; wire [7:0] m_data;
  reg v1; reg [7:0] d1;
  assign a_ready = !v1 || m_ready; assign m_valid = v1; assign m_data = d1;
  always @(posedge clk) if (rst) v1 <= 0; else if (a_ready) begin v1 <= a_valid; if (a_valid) d1 <= a_data; end
  reg v2; reg [7:0] d2;
  assign m_ready = !v2 || o_ready; assign o_valid = v2; assign o_data = d2;
  always @(posedge clk) if (rst) v2 <= 0; else if (m_ready) begin v2 <= m_valid; if (m_valid) d2 <= m_data + 1; end
endmodule
"""

# bug: always ready, overwrites the slot when the output is stalled
DROP = "module drop" + HDR + """
  reg v; reg [7:0] d;
  assign a_ready = 1; assign o_valid = v; assign o_data = d;
  always @(posedge clk) if (rst) v <= 0;
    else begin if (o_ready) v <= 0; if (a_valid) begin v <= 1; d <= a_data + 1; end end
endmodule
"""

# bug: function depends on timing (adds 1 only when the output was ready)
TIMED = "module timed" + HDR + """
  reg v; reg [7:0] d;
  assign a_ready = !v || o_ready; assign o_valid = v; assign o_data = d;
  always @(posedge clk) if (rst) v <= 0; else if (a_ready) begin v <= a_valid; if (a_valid) d <= a_data + (o_ready ? 1 : 2); end
endmodule
"""


def mk(tmp_path, name, src):
    f = tmp_path / f"{name}.v"
    f.write_text(src)
    return Design(name, [f])


@needs_iverilog
def test_same_function_different_latency_passes(tmp_path):
    r = check_li(mk(tmp_path, "reg1", REG1), mk(tmp_path, "reg2", REG2), CHANS,
                 work=tmp_path / "w", trials=4, cycles=600, drain=400)
    assert r.ok, r.msg


@needs_iverilog
def test_self_check_passes(tmp_path):
    r = check_li(mk(tmp_path, "reg1", REG1), mk(tmp_path, "reg1", REG1), CHANS,
                 work=tmp_path / "w", trials=3, cycles=600, drain=400)
    assert r.ok, r.msg


@needs_iverilog
def test_dropped_items_caught(tmp_path):
    r = check_li(mk(tmp_path, "reg1", REG1), mk(tmp_path, "drop", DROP), CHANS,
                 work=tmp_path / "w", trials=4, cycles=600, drain=400)
    assert not r.ok
    assert "o" in r.msg


@needs_iverilog
def test_timing_dependent_value_caught(tmp_path):
    r = check_li(mk(tmp_path, "reg1", REG1), mk(tmp_path, "timed", TIMED), CHANS,
                 work=tmp_path / "w", trials=4, cycles=600, drain=400)
    assert not r.ok
    assert "o[" in r.msg


def ir_chans(d):
    """Channels of a test_proc_sched_random-style design (x_valid/x_data/x_rdy_o in, o_* out)."""
    ins = sorted({v.name[:-6] for v in d.vars if v.kind == "in" and v.name.endswith("_valid")})
    return ([Chan(n, "in", f"{n}_valid", f"{n}_rdy_o", [(f"{n}_data", 8)]) for n in ins] +
            [Chan("o", "out", "o_valid_o", "o_ready", [("o_data_o", 8)])])


def emit_ir(tmp_path, s, tag):
    from zuspec.synth.proc.emit import emit_verilog
    from zuspec.synth.proc.lower import lower, optimize
    f = tmp_path / f"{tag}.v"
    src = emit_verilog(optimize(lower(s)))
    f.write_text(src.replace(f"module {s.name}", f"module {s.name}_{tag}", 1))
    return Design(f"{s.name}_{tag}", [f])


@needs_iverilog
@pytest.mark.parametrize("which", ["filt", "merge"])
@pytest.mark.parametrize("engine", ["random:3", "random:11", "sdc:period=2"])
def test_schedules_are_li_equivalent(tmp_path, which, engine):
    import test_proc_sched_random as R
    from zuspec.synth.proc import sched
    d = getattr(R, which)()
    a = emit_ir(tmp_path, sched.schedule(d), "aw")
    b = emit_ir(tmp_path, sched.schedule(d, engine), "b")
    r = check_li(a, b, ir_chans(d), work=tmp_path / "w", trials=4, cycles=1500, drain=1500,
                 min_out=20)
    assert r.ok, r.msg
