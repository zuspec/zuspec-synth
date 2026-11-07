"""One writer per field (docs/methodology/timing.md, shared state): two of a
model's processes (priority 0) writing the same bits in the same cycle is an
error unless the var declares ``fw_arbitrate``. Contention with signal-level
code (priority > 0) keeps the priority rule and its warning."""
import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.lower import LowerError, lower


def V(v):
    return T.var(v.name, v.w)


def _design(prio_a=0, prio_b=0, attrs=None, disjoint=False):
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    s = P.Var("s", 2, "in")
    x = P.Var("x", 8, "reg", origin="c.x", attrs=dict(attrs or {}))

    def writer(bit, val, mask_hi):
        nv = T.concat(T.const(val, 4), T.slice_(V(x), 0, 4)) if mask_hi else \
            T.concat(T.slice_(V(x), 4, 4), T.const(val, 4))
        return [P.Loop([P.Await(None, initial=True),
                        P.If(T.slice_(V(s), bit, 1), [P.Assign(x, nv)], [])])]
    a = P.Proc("a", writer(0, 3, True), priority=prio_a)
    b = P.Proc("b", writer(1, 5, not disjoint), priority=prio_b)
    return P.Design("w", clk, rst, ports=[P.Port("x_o", 8, "out", x)], vars=[clk, rst, s, x],
                    procs=[a, b])


def test_two_model_writers_are_an_error():
    with pytest.raises(LowerError, match=r"x \(c\.x\) bits 7:4 are written by a, b in the same "
                                         r"cycle.*fw_arbitrate"):
        lower(_design())


def test_disjoint_bits_are_fine():
    nl = lower(_design(disjoint=True))
    assert not any("written by" in l for l in nl.report)


def test_fw_arbitrate_priority_allows_it():
    nl = lower(_design(attrs={"fw_arbitrate": "priority"}))
    assert any(l.startswith("x bits 7:4 written by a, b; fw_arbitrate=priority") for l in nl.report)


def test_other_policies_are_not_supported_yet():
    with pytest.raises(LowerError, match=r'fw_arbitrate="round_robin" is not supported yet'):
        lower(_design(attrs={"fw_arbitrate": "round_robin"}))


def test_signal_level_writer_keeps_the_priority_rule():
    nl = lower(_design(prio_a=2))
    assert any(l.startswith("warning: x bits 7:4 written by a, b; priority goes to a")
               for l in nl.report)
