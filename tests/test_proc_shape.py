"""Shape estimates (proc/shape.py): LUT4 area, register bits, period."""
from zuspec.synth.proc import term as T
from zuspec.synth.proc.delay import DelayModel
from zuspec.synth.proc.lower import Netlist, Reg
from zuspec.synth.proc.shape import Shape, estimate, ff_bits, lut_area

W = 8
M = DelayModel.load("ecp5-s6")


def _nl(regs, outputs=()):
    return Netlist("m", [("a", W), ("b", W), ("c", W), ("en", 1)], list(outputs),
                   regs, [], [], "clk", "rst")


def _v(n, w=W):
    return T.var(n, w)


def test_xor3_is_one_lut4_per_bit():
    x = T.xor(_v("a"), T.xor(_v("b"), _v("c")))
    nl = _nl([Reg("r", W, 0, x)])
    assert sum(lut_area(nl, M).values()) == W


def test_hold_mux_is_a_clock_enable():
    # ite(en, d, r): the flop's CE; only the data tree costs LUTs
    d = T.xor(_v("a"), _v("b"))
    nl = _nl([Reg("r", W, 0, T.ite(_v("en", 1), d, _v("r")))])
    assert sum(lut_area(nl, M).values()) == W


def test_ff_bits_keeps_only_read_bits_of_replaced_regs():
    nl = _nl([Reg("r", W, 0, _v("a")), Reg("s", W, 0, _v("b"))])
    nl.subst["s"] = T.concat(T.const(0, 6), T.slice_(_v("s"), 0, 2))
    assert ff_bits(nl) == W + 2


def test_estimate_period_and_rate():
    x = T.xor(_v("a"), T.xor(_v("b"), _v("c")))
    nl = _nl([Reg("r", W, 0, x)])
    e = estimate(nl, M, Shape(name="t", cycles=4))
    assert e.period_ns > 0 and e.fmax_mhz > 0
    assert e.ff == W and e.rate == 0.25
    # inputs left out (as nextpnr reports): never slower than registered inputs
    free = estimate(nl, M, input_delay=float("-inf"))
    assert free.period_ns <= e.period_ns


def _asic():
    pts = lambda a: [[2, 100, a], [4, 200, 2 * a]]
    return DelayModel.from_dict({
        "name": "t", "clk_to_q": 0, "setup": 0, "wire": 0, "area_units": "nand2",
        "area_ref": 3.75, "reg": {"area": 5},
        "ops": {"xor": {"by": "fanin", "points": pts(16)},     # 2 per bit (8 bits)
                "ite": {"by": "inputs", "points": pts(96)},    # 3 per bit (32 bits)
                "ite1": {"by": "inputs", "points": pts(3)}}})


def test_asic_area_is_cells_plus_registers():
    # xor3: two 2-input gates per bit; nothing packs into LUTs
    m = _asic()
    x = T.xor(_v("a"), T.xor(_v("b"), _v("c")))
    nl = _nl([Reg("r", W, 0, x)])
    assert lut_area(nl, m) == {"xor": 2 * 2 * W}
    e = estimate(nl, m)
    assert e.lut4 == 4 * W and e.area == 4 * W + 5 * W and e.area_units == "nand2"
    # an FPGA model's registers are free
    assert estimate(nl, M).area == estimate(nl, M).lut4


def test_asic_hold_mux_costs_a_mux_per_bit():
    m = _asic()
    d = T.xor(_v("a"), _v("b"))
    nl = _nl([Reg("r", W, 0, T.ite(_v("en", 1), d, _v("r")))])
    by = lut_area(nl, m)
    assert by["xor"] == 2 * W
    assert by["hold"] == m.op("ite", 2.0, float(W))[1] > 3
