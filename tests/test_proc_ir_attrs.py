"""Directives in the process IR: ``Var.attrs``, ``Loop.attrs`` and
``Region``. The lowering ignores attrs and treats a region as its body (the
as-written schedule), and both survive ``dump`` and copying."""
import copy

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.lower import lower, optimize


def _design(wrap: bool):
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    en = P.Var("en", 1, "in")
    acc = P.Var("acc", 8, "reg", attrs={"fw_resource": "bypass"})
    n = P.Var("n", 8, "reg")
    step = [P.Assign(acc, T.add(T.var("acc", 8), T.var("n", 8)), nb=True),
            P.Await(None),
            P.Assign(n, T.add(T.var("n", 8), T.const(1, 8)), nb=True)]
    inner = [P.Region(timed=True, body=step, origin="c.step")] if wrap else step
    body = [P.Loop(body=[P.Await(None, initial=True),
                         P.If(T.var("en", 1), inner, [])],
                   attrs={"fw_ii": 2})]
    return P.Design("rg", clk, rst, ports=[P.Port("acc_o", 8, "out", acc)],
                    vars=[clk, rst, en, acc, n], procs=[P.Proc("p", body)])


def test_region_lowers_as_its_body():
    a = emit_verilog(optimize(lower(_design(True))))
    b = emit_verilog(optimize(lower(_design(False))))
    assert a == b


def test_dump_shows_attrs_and_regions():
    text = P.dump(_design(True))
    assert "reg  acc[8] = 0x0  (* fw_resource='bypass' *)" in text
    assert "loop pre=None post=None (* fw_ii=2 *)" in text
    assert "region timed  c.step" in text


def test_attrs_and_regions_survive_copy():
    d = copy.deepcopy(_design(True))
    acc = d.var("acc")
    assert acc.attrs == {"fw_resource": "bypass"}
    loop = d.procs[0].body[0]
    assert loop.attrs == {"fw_ii": 2}
    reg = loop.body[1].then[0]
    assert isinstance(reg, P.Region) and reg.timed and reg.origin == "c.step"
    # attrs are per object, not shared defaults
    assert P.Var("x", 1).attrs == {} and P.Loop().attrs == {}
    assert P.Var("x", 1).attrs is not P.Var("y", 1).attrs
