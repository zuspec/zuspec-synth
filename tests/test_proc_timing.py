"""zuspec.synth.proc: delay models and per-state timing analysis."""
import json

import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.delay import DelayModel
from zuspec.synth.proc.lower import LowerOptions, lower, optimize
from zuspec.synth.proc.timing import analyze


def V(v: P.Var) -> T.Term:
    return T.var(v.name, v.w)


def _design(name, procs, vars_, ports):
    clk = P.Var("clk", 1, "in")
    rst = P.Var("rst", 1, "in")
    return P.Design(name, clk, rst, ports=ports, vars=[clk, rst] + vars_, procs=procs)


def _out(*vs):
    return [P.Port(v.name + "_o", v.w, "out", v) for v in vs]


# ------------------------------------------------------------ delay model
def _model(**kw):
    d = {"name": "t", "clk_to_q": 5, "setup": 2, "wire": 1, "margin": 0,
         "ops": {"add": {"by": "width", "points": [[8, 10, 8], [32, 30, 32]]},
                 "ite": {"by": "inputs", "scale": "log2", "points": [[2, 4, 1], [8, 10, 7]]},
                 "xor": {"by": "fanin", "points": [[2, 3, 1]]}}}
    d.update(kw)
    return DelayModel.from_dict(d)


def test_lookup_interpolates_and_extrapolates():
    m = _model()
    assert m.op("add", 8)[0] == 10
    assert m.op("add", 16)[0] == pytest.approx(10 + 20 * 8 / 24)
    assert m.op("add", 64)[0] == pytest.approx(30 + 20 * 32 / 24)     # from the last two
    assert m.op("add", 4)[0] == 10                                     # clamped below
    assert m.op("ite", 4)[0] == pytest.approx(7)                       # log2: halfway 2..8
    assert m.op("xor", 9)[0] == 3                                      # one point
    assert m.op("slice", 32) == (0.0, 0.0)
    assert m.op("mul", 32) == (0.0, 0.0)                               # no entry: free


def test_load_builtin_and_file(tmp_path):
    u = DelayModel.load("unit")
    assert u.op("add", 64)[0] == 1 and u.op("ite", 1024)[0] == 1 and u.wire == 0
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"name": "f", "wire": 7, "ops": {}}))
    assert DelayModel.load(str(p)).wire == 7
    with pytest.raises(ValueError):
        DelayModel.load(str(tmp_path / "nope.json"))


# ------------------------------------------------------------ analysis
def _two_state():
    din = P.Var("din", 8, "in")
    acc = P.Var("acc", 8, "reg")
    body = [P.Loop([
        P.Await(None, initial=True, label="first"),
        P.Assign(acc, T.add(V(acc), V(din)), nb=True),
        P.Await(None, label="second"),
        P.Assign(acc, T.xor(T.add(V(acc), V(din)), T.sub(V(acc), V(din))), nb=True),
    ])]
    return _design("two", [P.Proc("p", body)], [din, acc], _out(acc))


def test_per_state_unit_levels():
    nl = optimize(lower(_two_state(), LowerOptions(seqcorr=False)))
    rep = analyze(nl, DelayModel.load("unit"))
    by = {(s.proc, s.label): s for s in rep.states}
    first, second = by[("p", "first")], by[("p", "second")]
    # after 'first': one add; after 'second': add/sub then xor
    assert first.worst.name == "acc" and first.worst.arrival == 1
    assert second.worst.name == "acc" and second.worst.arrival == 2
    assert rep.worst_state() is second
    ops = [s.op for s in second.worst.path]
    assert ops[0] in ("reg", "in") and ops[-1] == "xor"
    # merged over the states, the state select adds a level
    assert rep.worst.arrival >= 2
    assert any("state 1" in ln and "second" in ln for ln in rep.lines())
    json.dumps(rep.to_json())


def test_ite_tree_is_one_select():
    a, b, c, d = (T.var(n, 8) for n in "abcd")
    s0, s1 = T.var("s0", 1), T.var("s1", 1)
    t = T.ite(s1, T.ite(s0, a, b), T.ite(s0, c, d))
    nl = optimize(lower(_design("m", [], [], []), LowerOptions(seqcorr=False)))
    nl.regs = []
    nl.outputs = [("y", t)]
    rep = analyze(nl, _model(), input_delay=0)
    # a 4-input select: wire 1 + ite(4) 7, not two 2:1 levels (2 * (1 + 4))
    assert rep.worst.arrival == pytest.approx(8)
    assert [s.op for s in rep.worst.path][-1] == "ite*"


def test_endpoint_adds_wire_setup_and_margin():
    nl = optimize(lower(_two_state(), LowerOptions(seqcorr=False)))
    m = _model(margin=100)
    rep = analyze(nl, m, period=1000)
    first = next(s for s in rep.states if s.label == "first")
    # clk-to-q 5 + (wire 1 + add 10) + wire 1 + setup 2 + margin 100
    assert first.worst.arrival == pytest.approx(119)
    assert "slack" in rep.lines()[1]


# ------------------------------------------------------------ LUT mapping
def _lut_model(**kw):
    d = {"name": "l", "clk_to_q": 0, "setup": 0, "wire": 1, "margin": 0,
         "lut_k": 4, "lut_delay": 1,
         "ops": {"add": {"by": "width", "points": [[8, 8, 8], [64, 64, 64]]},
                 "ite": {"by": "inputs", "scale": "log2", "points": [[2, 1, 1], [32, 5, 31]]},
                 "shl": {"by": "width", "scale": "log2", "points": [[8, 3, 1], [1024, 10, 1]]}}}
    d.update(kw)
    return DelayModel.from_dict(d)


def _out_only(t, model):
    nl = optimize(lower(_design("m", [], [], []), LowerOptions(seqcorr=False)))
    nl.regs = []
    nl.outputs = [("y", t)]
    return analyze(nl, model, input_delay=0)


def test_one_bit_cone_is_costed_by_support():
    # a chain of 15 2-input ands/ors over 16 inputs: 2 LUT4 levels, not 15
    xs = [T.var(f"x{i}", 1) for i in range(16)]
    t = xs[0]
    for i, x in enumerate(xs[1:]):
        t = T.and_(t, x) if i % 2 else T.or_(t, x)
    rep = _out_only(t, _lut_model())
    assert rep.worst.arrival == pytest.approx(2 * (1 + 1))
    assert rep.worst.path[-1].op == "cone"


def test_eq_counts_bits():
    a, b = T.var("a", 8), T.var("b", 8)
    # 16 input bits: 2 levels of LUT4
    rep = _out_only(T.eq(a, b), _lut_model())
    assert rep.worst.arrival == pytest.approx(4)


def test_adds_in_series_overlap():
    a, b, c = T.var("a", 64), T.var("b", 64), T.var("c", 64)
    m = _lut_model()
    one = _out_only(T.add(a, b), m).worst.arrival
    two = _out_only(T.add(T.add(a, b), c), m).worst.arrival
    assert one == pytest.approx(1 + 64)
    # the second ripple starts as soon as the first one's LSB is out
    assert two < 2 * one and two == pytest.approx((1 + 2) + (1 + 64))


def test_low_slice_of_add_is_early():
    a, b = T.var("a", 64), T.var("b", 64)
    lo = _out_only(T.slice_(T.add(a, b), 0, 2), _lut_model()).worst.arrival
    assert lo < 10


def test_shift_by_index_times_power_of_two_is_a_select():
    regs = T.var("regs", 1024)
    idx = T.var("idx", 5)
    amt = T.mul(T.zext(idx, 1024), T.const(32, 1024))
    t = T.slice_(T.lshr(regs, amt), 0, 32)
    rep = _out_only(t, _lut_model())
    # a 32-input select (5 variable bits), not a 1024-bit barrel shift
    assert rep.worst.arrival == pytest.approx(1 + 5)


# ------------------------------------------------------------ source names (B2.1)
def test_path_names_source_variables_in_order():
    x, y, z = (P.Var(n, 8, "in") for n in "xyz")
    a, b, r = P.Var("a", 8, "reg"), P.Var("b", 8, "reg"), P.Var("r", 8, "reg")
    body = [P.Loop([
        P.Await(None, initial=True, label="s"),
        P.Assign(a, T.add(V(x), V(y)), loc="t.sv:1"),
        P.Assign(b, T.xor(V(a), V(z)), loc="t.sv:2"),
        P.Assign(r, V(b), nb=True, loc="t.sv:3"),
    ])]
    d = _design("m", [P.Proc("p", body)], [x, y, z, a, b, r], _out(r))
    nl = optimize(lower(d, LowerOptions(seqcorr=False, trace=True)))
    rep = analyze(nl, DelayModel.load("unit"))
    e = next(e for e in rep.registers if e.name == "r")
    names = e.source_path().split(" -> ")
    assert names[0] in ("x", "y") and "a" in names and "b" in names
    assert names.index("a") < names.index("b")
    locs = [s.loc for s in e.path if s.src in ("a", "b")]
    assert "t.sv:1" in locs and "t.sv:2" in locs
    assert "via" in "\n".join(rep.detail())
    js = rep.to_json()
    assert js["registers"][0]["source_path"] and json.dumps(js)
    # without trace: no source names beyond the sources themselves
    rep0 = analyze(optimize(lower(d, LowerOptions(seqcorr=False))), DelayModel.load("unit"))
    e0 = next(e for e in rep0.registers if e.name == "r")
    assert "a" not in e0.source_path().split(" -> ")


def test_ripple_adds_overlap():
    """DelayModel.ripple (sky130hd-tt-fwaxi, batch 7 T1): adds in series, with
    bitwise logic and a constant shift left between them, overlap bit by bit
    instead of summing whole ripples."""
    from zuspec.synth.proc.timing import _Arrival
    m = DelayModel.load("sky130hd-tt-fwaxi")
    assert m.ripple
    d = m.op("add", 32)[0]
    x, y = T.var("x", 32), T.var("y", 32)
    a = T.add(x, y)
    b = T.xor(a, T.shl(a, T.const(3, 32)))
    c = T.add(b, x)
    an = _Arrival(m, {"x", "y"}, {}, m.clk_to_q)
    t = an.of(c)
    assert t < m.clk_to_q + 1.5 * d             # not two whole ripples
    assert t >= m.clk_to_q + d
    off = _Arrival(m.with_(ripple=False), {"x", "y"}, {}, m.clk_to_q).of(c)
    assert off >= m.clk_to_q + 2 * d
