"""19.0a: a depth-0 pop after a static-trip loop that doesn't wait is still in
the loop's first cycle (axi_ram's byte-strobe ``for`` before ``w.pop()``);
what that loop assigns counts as computed in the cycle."""
from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.from_core import _pop0_walk, _POP0, _POP0_DIRTY

MARK = f"{_POP0}w."


def _body(loop):
    f = P.Var("f", 1)
    x = P.Var("x", 8)
    return [P.Assign(f, T.var("go", 1)),
            P.If(T.var("f", 1), then=[loop(x), P.Assign(P.Var(MARK + "0", 1), T.const(1, 1))])]


def test_trip_loop_keeps_marker_in_first_cycle():
    found = {}
    _pop0_walk(_body(lambda x: P.Loop(body=[P.Assign(x, T.const(3, 8))], trip=4)),
               {}, MARK, found, [False])
    assert 0 in found
    # x is computed in the loop: at the marker it is the dirty name, not a value
    assert found[0][T.var("x", 8)] == T.var(_POP0_DIRTY + "x", 8)


def test_loop_without_trip_still_waits():
    found = {}
    _pop0_walk(_body(lambda x: P.Loop(body=[P.Assign(x, T.const(3, 8))])), {}, MARK, found, [False])
    assert 0 not in found


def test_trip_loop_with_await_still_waits():
    found = {}
    _pop0_walk(_body(lambda x: P.Loop(body=[P.Await(), P.Assign(x, T.const(3, 8))], trip=4)),
               {}, MARK, found, [False])
    assert 0 not in found
