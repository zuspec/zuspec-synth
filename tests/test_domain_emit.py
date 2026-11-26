"""Domain emission (fw-hdl core-domains-plan §3.8, §6.4): each class's
domain ports, nets, inversions and connections, as ``struct_flatten`` adds
them, on hand-built IR."""
import shutil
import subprocess

import pytest

import zuspec.ir.core as ir
from zuspec.be.sv.structural import StructuralEmitter
from zuspec.synth.passes.domains import DomainError, DomainPorts
from zuspec.synth.passes.struct_flatten import StructFlattenError, flatten_structure

from test_domain_passes import (C, RS, assoc, child, comp, ctx, dom, dpin, ext, inp, k, outp,
                                ref)


def _ctx(*types):
    c = ctx(*types)
    c.type_m[RS].polarity = "active_low"
    return c


def _emit(c, *names):
    flatten_structure(c, module_name=lambda n: n)
    return {n: StructuralEmitter(c.type_m[n]).module() for n in names}


def _drive(d, sig, low=None):
    return ir.DomainDriver(domain=ref(decl=d), signal=sig.split("."),
                           attr={} if low is None else {"active_low": k(low)})


def _top(fields, **kw):
    """A top that creates clk and an active-low rst, makes them its
    defaults and drives them from clk_i and rst_ni."""
    kw.setdefault("domains", []).extend([dom("clk"), dom("rst", RS)])
    kw.setdefault("domain_assocs", []).extend([assoc("", ref(decl="clk")),
                                               assoc("", ref(decl="rst"), RS)])
    kw.setdefault("domain_drivers", []).extend([_drive("clk", "clk_i"),
                                                _drive("rst", "rst_ni", low=1)])
    return comp("top", [inp("clk_i"), inp("rst_ni")] + list(fields), **kw)


def test_ports_nets_and_inversion():
    """A pass-through class gets the ports its subtree uses; the top
    declares a net per domain, assigns it from its driver, and inverts the
    reset for the sink that expects the other polarity."""
    lo = ext("lo", [dpin("clk"), dpin("rst_n", RS, low=1)])
    hi = ext("hi", [dpin("clk"), dpin("rst", RS, low=0)])
    mid = comp("mid", [child("a", "hi")])
    top = _top([child("m", "mid"), child("b", "lo")])
    v = _emit(_ctx(lo, hi, mid, top), "mid", "top")
    assert v["mid"].startswith("module mid(\n  input logic clk,\n  input logic rst\n);")
    assert "hi a (\n    .clk(clk),\n    .rst(rst)\n  );" in v["mid"]
    t = v["top"]
    assert "  logic clk;\n  logic rst;\n  logic rst_inv;\n" in t
    assert "  assign clk = clk_i;\n  assign rst = rst_ni;\n  assign rst_inv = ~rst;\n" in t
    assert "mid m (\n    .clk(clk),\n    .rst(rst_inv)\n  );" in t
    assert "lo b (\n    .clk(clk),\n    .rst_n(rst)\n  );" in t


def test_top_undriven_domain_is_input_port():
    """In the top named to ``flatten_structure``, a domain the top creates
    that nothing drives is an input port; elsewhere, and when driven, it
    stays a net."""
    hi = ext("hi", [dpin("clk")])

    def top():
        return comp("top", [child("a", "hi")], domains=[dom("clk")],
                    domain_assocs=[assoc("", ref(decl="clk"))])
    c = _ctx(hi, top())
    flatten_structure(c, module_name=lambda n: n, top="top")
    t = StructuralEmitter(c.type_m["top"]).module()
    assert t.startswith("module top(\n  input logic clk\n);"), t
    assert "logic clk;" not in t
    assert "hi a (\n    .clk(clk)\n  );" in t
    t = _emit(_ctx(hi, top()), "top")["top"]
    assert "  logic clk;\n" in t
    driven = _top([child("a", "hi")])
    c = _ctx(hi, driven)
    flatten_structure(c, module_name=lambda n: n, top="top")
    assert "  logic clk;\n" in StructuralEmitter(c.type_m["top"]).module()


def test_output_port_and_named_association():
    """A divider below a class drives the class's named association "out":
    an output port. A named association the class reads but no parent sets
    is still a port, connected to the parent's default."""
    div = ext("div", [dpin("clk_i"), dpin("clk_o", d=ref(kind=C, assoc="out"), out=True)])
    sink = ext("sink", [dpin("clk")])
    wrap = comp("wrap", [child("d", "div"), child("s", "sink")],
                domain_assocs=[assoc("d", ref(kind=C, assoc="out"), name="out"),
                               assoc("s", ref(kind=C, assoc="wr"))])
    top = _top([child("w", "wrap"), child("e", "sink")],
               domains=[dom("slow", deriv="derived", sources=[ref(decl="clk")])],
               domain_assocs=[assoc("w", ref(decl="slow"), name="out"),
                              assoc("e", ref(decl="slow"))])
    v = _emit(_ctx(div, sink, wrap, top), "wrap", "top")
    assert v["wrap"].startswith("module wrap(\n  input logic clk,\n  output logic out_clk,\n"
                                "  input logic wr_clk\n);")
    assert ".clk_o(out_clk)" in v["wrap"] and "sink s (\n    .clk(wr_clk)\n  );" in v["wrap"]
    t = v["top"]
    assert "wrap w (\n    .clk(clk),\n    .out_clk(slow),\n    .wr_clk(clk)\n  );" in t
    assert "sink e (\n    .clk(slow)\n  );" in t


def test_drive_from_child_output_and_output_to_default():
    """A domain driven from a child's output reads a net named after it. A
    child's output port of an association its parent leaves to the
    parent's own default drives that: the parent's output port (a class
    does not know it is the top)."""
    osc = ext("osc", [ir.ExternPin(name="o", path=["o"])], fields=[outp("o")])
    gen = ext("gen", [dpin("clk_o", d=ref(kind=C, assoc="out"), out=True)])
    oscw = comp("oscw", [child("g", "gen")],
                domain_assocs=[assoc("g", ref(kind=C, assoc="out"), name="out")])
    sink = ext("sink", [dpin("clk")])
    top = comp("top", [child("x", "osc"), child("s", "sink"), child("w", "oscw")],
               domains=[dom("ck")], domain_assocs=[assoc("s", ref(decl="ck"))],
               domain_drivers=[_drive("ck", "x.o")])
    v = _emit(_ctx(osc, gen, oscw, sink, top), "oscw", "top")
    t = v["top"]
    assert "  logic x_o;\n" in t and "  assign ck = x_o;\n" in t
    assert "osc x (\n    .o(x_o)\n  );" in t and "sink s (\n    .clk(ck)\n  );" in t
    assert t.startswith("module top(\n  output logic clk\n);")
    assert "oscw w (\n    .out_clk(clk)\n  );" in t
    assert v["oscw"].startswith("module oscw(\n  output logic out_clk\n);")


def test_parameterized_form():
    """An instance array and a child in a generate arm: their domain pins
    connect to the module's domain nets from inside the generate blocks."""
    lo = ext("lo", [dpin("clk"), dpin("rst_n", RS, low=1)])
    hi = ext("hi", [dpin("clk"), dpin("rst", RS, low=0)])
    n = ir.ExprRefParam(name="n")
    top = _top([ir.Field(name="u", index_var="i",
                         datatype=ir.DataTypeArray(element_type=ir.DataTypeRef(ref_name="lo"),
                                                   size=2, size_expr=n))])
    top.template_params = [ir.TemplateParamValue(name="n", kind=ir.TemplateParamKind.VALUE,
                                                 value_type=ir.DataTypeInt(bits=32))]
    top.generates = [ir.GenerateIf(cond=n, label="g_1", items=[child("h", "hi")])]
    t = _emit(_ctx(lo, hi, top), "top")["top"]
    assert "  logic rst_inv;\n" in t and "  assign rst_inv = ~rst;\n" in t
    assert "lo u (\n      .clk(clk),\n      .rst_n(rst)\n    );" in t
    assert "hi h (\n      .clk(clk),\n      .rst(rst_inv)\n    );" in t


def test_port_name_collision():
    sink = ext("sink", [dpin("clk")])
    blk = comp("blk", [inp("clk"), child("s", "sink")])
    top = _top([child("b", "blk")])
    with pytest.raises(StructFlattenError, match="FW-E-DOM-PORTNAME"):
        flatten_structure(_ctx(sink, blk, top), module_name=lambda n: n)


def test_inner_domain_refused():
    """A parent cannot connect to a domain a child creates for itself: the
    child has no port for it."""
    sink = ext("sink", [dpin("clk")])
    own = comp("own", [child("s", "sink")], domains=[dom("c")],
               domain_assocs=[assoc("", ref(decl="c"))])
    top = _top([child("o", "own"), child("e", "sink")],
               domain_assocs=[assoc("e", ref(kind=C, target="o"))])
    c = _ctx(sink, own, top)
    with pytest.raises(DomainError, match="o.c|creates"):
        DomainPorts(c).wiring(c.type_m["top"])


def test_same_domain_two_associations_two_ports():
    """Two associations that resolve to one domain at an instance stay two
    ports, both connected to its net."""
    sink = ext("sink", [dpin("clk")])
    dual = comp("dual", [child("a", "sink"), child("b", "sink")],
                domain_assocs=[assoc("a", ref(kind=C, assoc="wr")),
                               assoc("b", ref(kind=C, assoc="out"))])
    top = _top([child("d", "dual")],
               domain_assocs=[assoc("d", ref(decl="clk"), name="wr"),
                              assoc("d", ref(decl="clk"), name="out")])
    t = _emit(_ctx(sink, dual, top), "top")["top"]
    assert "dual d (\n    .out_clk(clk),\n    .wr_clk(clk)\n  );" in t


def _u(bits):
    return ir.DataTypeInt(bits=bits, signed=False)


def _f(i):
    return ir.ExprRefField(base=ir.TypeExprRefSelf(), index=i)


def _cnt():
    """A counter as zuspec-fe-sv's ProcMapper maps it: register ``r`` (a
    step block with a reset branch and ``in_reset``), output ``q = r`` (a
    comb block); clock and reset are the class's defaults, not yet nets."""
    rst = ref(kind=RS)
    step = ir.ProcBlock(
        name="step", kind=ir.ProcKind.STEP, func="step", clock=ref(kind=C), reset=rst,
        body=[ir.StmtIf(
            test=ir.ExprUnary(op=ir.UnaryOp.Not, operand=ir.ExprInReset(reset=rst)),
            body=[ir.StmtAssign(targets=[_f(0)], value=ir.ExprBin(
                lhs=_f(0), op=ir.BinOp.Add, rhs=ir.ExprConstant(value=1, width=8)))])],
        reset_body=[ir.StmtAssign(targets=[_f(0)], value=ir.ExprConstant(value=0x5a, width=8))],
        writes=[["r"]])
    comb = ir.ProcBlock(name="comb", kind=ir.ProcKind.COMB, func="comb",
                        body=[ir.StmtAssign(targets=[_f(1)], value=_f(0))], writes=[["q"]])
    c = comp("cnt", [ir.Field(name="r", datatype=_u(8)),
                     ir.FieldInOut(name="q", datatype=_u(8), is_out=True)])
    c.proc_blocks = [step, comb]
    return c


def _proc_emit():
    c = _ctx(_cnt(), comp("top", [child("u", "cnt")], domains=[dom("clk"), dom("rst", RS)],
                          domain_assocs=[assoc("", ref(decl="clk")),
                                         assoc("", ref(decl="rst"), RS)],
                          domain_drivers=[_drive("clk", "clk_i"),
                                          _drive("rst", "rst_ni", low=1)]))
    c.type_m["top"].fields[:0] = [inp("clk_i"), inp("rst_ni")]
    return _emit(c, "cnt", "top")


def test_proc_block_domain_ports():
    """A step block's clock and reset become the class's domain ports; its
    field references move to the flat fields; the nets, polarity and style
    come from the wiring (the kind's pin default: active-high, async)."""
    v = _proc_emit()
    m = v["cnt"]
    assert m.startswith("module cnt(\n  input logic clk,\n  input logic rst,\n"), m
    assert "always_ff @(posedge clk or posedge rst) begin" in m
    assert "if (rst) begin" in m and "r <= 8'd90;" in m
    assert "if (!rst) begin" in m and "r <= r + 8'd1;" in m
    assert "q = r;" in m
    assert ".rst(rst_inv)" in v["top"]


@pytest.mark.skipif(shutil.which("verilator") is None, reason="verilator not on PATH")
def test_proc_block_lint(tmp_path):
    v = _proc_emit()
    for n, text in v.items():
        (tmp_path / f"{n}.sv").write_text(text)
    r = subprocess.run(["verilator", "--lint-only", "-Wall", "--top-module", "top",
                        "top.sv", "cnt.sv"], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, v["cnt"] + r.stdout + r.stderr
    assert "%Warning" not in r.stderr, v["cnt"] + r.stderr
