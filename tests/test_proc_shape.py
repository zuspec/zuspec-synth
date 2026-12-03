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
