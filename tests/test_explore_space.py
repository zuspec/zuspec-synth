"""Option spaces and variant copies (zuspec.synth.explore.space)."""
import json
import shutil

import pytest

from zuspec.synth.explore import perturb as pt
from zuspec.synth.explore import space as sp
from zuspec.synth.explore.db import ExploreDB

RTL = """module top #(
    parameter WIDTH = 8,
    parameter ARCH = "ripple",  // which adder
    parameter integer STAGES = 0
) (input wire clk, input wire [WIDTH-1:0] a, output reg [WIDTH-1:0] y);
  generate if (STAGES > 2) begin : g_bad
    nosuch_module u ();
  end endgenerate
  always @(posedge clk) y <= (ARCH == "ks") ? a + 1'b1 : a - 1'b1;
endmodule
module helper #(parameter WIDTH = 1) (); endmodule
"""
SPACE = {
    "params": {
        "ARCH": {"domain": ["ripple", "ks"], "kind": "implementation"},
        "WIDTH": {"domain": [8, 16], "kind": "functional"},
        "STAGES": {"domain": [0, 1, 3], "kind": "implementation", "latency": True},
    },
    "legal": ["not (ARCH == 'ripple' and STAGES > 0)"],
}


@pytest.fixture
def flow(tmp_path):
    d = tmp_path / "designs" / "top"
    (d / "tb").mkdir(parents=True)
    (d / "top.v").write_text(RTL)
    (d / "constraint.sdc").write_text("current_design top\n")
    (d / "tb" / "tb.v").write_text("module tb; top dut(); endmodule\n")
    (d / "space.json").write_text(json.dumps(SPACE))
    return str(tmp_path)


def test_points_legality(flow):
    s = sp.Space.load(flow, "top")
    pts = list(s.points())
    assert len(pts) == 2 * 2 + 2 * 1 * 2  # ks: 3 stages x 2 widths; ripple: 1 x 2
    assert all(not (p["ARCH"] == "ripple" and p["STAGES"]) for p in pts)
    assert len(list(s.points({"WIDTH": 16}))) == 4
    assert s.names("functional") == ["WIDTH"]
    with pytest.raises(ValueError):
        sp.Space("x", {"params": {"A": {"domain": [1], "kind": "free"}}})


def test_emit_variant(flow):
    ch = {"ARCH": "ks", "WIDTH": 16, "STAGES": 1}
    n = sp.emit_variant(flow, "top", ch)
    assert n == sp.variant_name("top", ch) and n.startswith("top__v")
    d = "%s/designs/%s" % (flow, n)
    v = open("%s/%s.v" % (d, n)).read()
    assert "module %s #(" % n in v
    assert "parameter WIDTH = 16," in v
    assert 'parameter ARCH = "ks",  // which adder' in v
    assert "parameter integer STAGES = 1\n" in v
    assert "module helper #(parameter WIDTH = 1)" in v  # other modules untouched
    assert open(d + "/constraint.sdc").read() == "current_design %s\n" % n
    assert open(d + "/tb/tb.v").read().startswith('`define P_ARCH "ks"\n')
    vj = sp.read_variant(flow, n)
    assert vj["base"] == "top" and vj["choices"] == ch
    assert vj["space_sha256"] == sp.Space.load(flow, "top").sha256
    # perturbed copy of a variant keeps variant.json
    p = pt.perturb(flow, n, 1)
    assert sp.read_variant(flow, p) == vj


def test_derived(flow):
    doc = dict(SPACE, derived={"bits_per_cycle": "WIDTH", "latency": "1 + STAGES"})
    open("%s/designs/top/space.json" % flow, "w").write(json.dumps(doc))
    ch = {"ARCH": "ks", "WIDTH": 16, "STAGES": 3}
    assert sp.Space.load(flow, "top").derived(ch) == {"bits_per_cycle": 16, "latency": 4}
    vj = sp.read_variant(flow, sp.emit_variant(flow, "top", ch))
    assert vj["derived"] == {"bits_per_cycle": 16, "latency": 4}
    # a space without derived writes none
    assert "derived" not in sp.Space("top", SPACE).doc


def test_unknown_parameter(flow):
    with pytest.raises(ValueError):
        sp.set_top(RTL, "top", "t2", {"DEPTH": 4})
    with pytest.raises(ValueError):
        sp.emit_variant(flow, "top", {"DEPTH": 4})


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="no iverilog")
def test_elaborate_and_illegal(flow, tmp_path):
    db = ExploreDB(str(tmp_path / "x.sqlite"))
    s = sp.Space.load(flow, "top")
    db.add_space("top", s.sha256, s.doc)
    ok_n = sp.emit_variant(flow, "top", {"ARCH": "ks", "WIDTH": 8, "STAGES": 1})
    bad_ch = {"ARCH": "ks", "WIDTH": 8, "STAGES": 3}
    bad_n = sp.emit_variant(flow, "top", bad_ch)
    assert sp.elaborate(flow, ok_n)[0]
    ok, msg = sp.elaborate(flow, bad_n)
    assert not ok and msg
    db.add_illegal(s.sha256, bad_ch, "elaborate", msg)
    assert [r["choices"] for r in db.illegal(s.sha256)] == [bad_ch]
