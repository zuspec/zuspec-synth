"""Retiming of induction variables (proc.retime_iv; fw-des synthesis plan
B4a): a loop index's step moves ahead of a trailing wait that does not read
it; the outputs are the same for every input (bounded check from reset)."""
import copy

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.equiv import check_bounded
from zuspec.synth.proc.lower import lower
from zuspec.synth.proc.retime_iv import retime_iv


def V(v: P.Var) -> T.Term:
    return T.var(v.name, v.w)


def C(x: int, w: int) -> T.Term:
    return T.const(x, w)


def _design(body_of, extra=()):
    """One process ``await initial; loop { body_of(vars) }`` over input a,
    output o and private registers i (index) and s (a narrow shadow)."""
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    a = P.Var("a", 4, "in")
    o = P.Var("o", 4, "reg")
    i = P.Var("i", 4, "reg")
    s = P.Var("s", 1, "reg")
    vs = dict(a=a, o=o, i=i, s=s)
    d = P.Design("t", clk, rst, ports=[P.Port("o", 4, "out", o)],
                 vars=[clk, rst, a, o, i, s] + list(extra))
    d.procs = [P.Proc("run", [P.Await(None, initial=True), P.Loop(body_of(vs))])]
    return d


def _step(v):
    return P.Assign(v["i"], T.add(V(v["i"]), C(1, 4)))


def _equal(before, after, k=12):
    r = check_bounded(lower(before), lower(after), k=k)
    return r.status == "equal", r


def _check(body_of, moves, k=12):
    d = _design(body_of)
    d0 = copy.deepcopy(d)
    assert retime_iv(d) == moves
    ok, r = _equal(d0, d, k)
    assert ok, r
    return d


def test_step_moves_ahead_of_a_wait_that_does_not_read_it():
    d = _check(lambda v: [P.Assign(v["o"], T.add(V(v["i"]), V(v["a"]))),
                          P.Await(None), _step(v)], 1)
    body = d.procs[0].body[1].body
    assert isinstance(body[1], P.Assign) and body[1].var.name == "i"
    assert isinstance(body[2], P.Await)


def test_moving_a_step_the_wait_reads_is_caught():
    # negative control: the check sees a wrong move
    d = _design(lambda v: [P.Await(None), P.Assign(v["o"], V(v["i"])), _step(v)])
    bad = copy.deepcopy(d)
    lp = bad.procs[0].body[1]
    lp.body = [lp.body[2], lp.body[0], lp.body[1]]
    ok, _ = _equal(d, bad)
    assert not ok


def test_no_move_when_read_after_the_wait():
    _check(lambda v: [P.Await(None), P.Assign(v["o"], V(v["i"])), _step(v)], 0)


def test_no_move_past_a_break():
    _check(lambda v: [P.Loop([P.Assign(v["o"], V(v["i"])), P.Await(None),
                              P.If(T.eq(V(v["i"]), C(5, 4)), [P.Break()]), _step(v)]),
                      P.Assign(v["o"], V(v["i"])), P.Await(None)], 0)


def test_no_move_when_the_outside_reads_the_index():
    p = P.Var("p", 4, "net")
    d = _design(lambda v: [P.Assign(v["o"], V(v["i"])), P.Await(None), _step(v)],
                extra=[p])
    d.assigns.append(P.Assign(p, V(d.var("i"))))
    d.ports.append(P.Port("p", 4, "out", p))
    assert retime_iv(d) == 0


def test_a_shadow_of_the_index_moves_with_its_step():
    _check(lambda v: [P.Assign(v["o"], T.ite(V(v["s"]), V(v["a"]), V(v["i"]))),
                      P.Await(None), _step(v),
                      P.Assign(v["s"], T.eq(V(v["i"]), C(0, 4)))], 2)


def test_counted_loop_inside_a_forever_loop():
    def body(v):
        inner = P.Loop([P.Assign(v["o"], V(v["i"])), P.Await(None), _step(v)],
                       pre=T.ult(V(v["i"]), C(10, 4)))
        return [P.Assign(v["i"], C(0, 4)), inner, P.Assign(v["o"], V(v["a"])),
                P.Await(None)]
    _check(body, 1, k=30)


def _counted(v, start=True):
    """``[i = 0;] loop while (i < 10) { await; o = i; i = i + 1 }`` (its step
    stays: the tail reads it)"""
    inner = P.Loop([P.Await(None), P.Assign(v["o"], V(v["i"])), _step(v)],
                   pre=T.ult(V(v["i"]), C(10, 4)))
    return ([P.Assign(v["i"], C(0, 4))] if start else []) + [inner]


def _wait_on_a(v):
    return P.Loop([P.Await(None)], pre=T.ne(V(v["a"]), C(3, 4)))


def test_start_moves_ahead_of_the_waiting_loop_before_it():
    d = _check(lambda v: [_wait_on_a(v), *_counted(v), P.Assign(v["o"], V(v["a"])),
                          P.Await(None)], 1, k=40)
    body = d.procs[0].body[1].body
    assert isinstance(body[0], P.Assign) and body[0].var.name == "i"


def test_start_and_its_shadow_move_together():
    def body(v):
        c = _counted(v)
        return [_wait_on_a(v), c[0], P.Assign(v["s"], T.eq(V(v["i"]), C(0, 4))), c[1],
                P.Await(None)]
    _check(body, 2, k=40)


def test_no_start_move_when_the_loop_before_reads_it():
    def body(v):
        w = P.Loop([P.Assign(v["o"], V(v["i"])), P.Await(None)],
                   pre=T.ne(V(v["a"]), C(3, 4)))
        return [w, *_counted(v), P.Await(None)]
    _check(body, 0, k=40)


def test_no_start_move_without_a_waiting_loop_before_it():
    _check(lambda v: [P.Await(None), *_counted(v), P.Await(None)], 0, k=30)


def test_no_start_move_for_a_constant_that_is_not_an_index():
    _check(lambda v: [_wait_on_a(v), P.Assign(v["s"], C(1, 1)),
                      P.Assign(v["o"], T.ite(V(v["s"]), V(v["a"]), C(0, 4))),
                      P.Await(None)], 0, k=30)


def test_no_start_move_past_a_break():
    def body(v):
        return [P.Loop([_wait_on_a(v), P.If(T.eq(V(v["a"]), C(9, 4)), [P.Break()]),
                        *_counted(v), P.Await(None)]),
                P.Assign(v["o"], V(v["i"])), P.Await(None)]
    _check(body, 0, k=40)
