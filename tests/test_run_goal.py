"""RunLowerOptions.goal: the shapes a goal weighs, and cycles per item
(fw-des synthesis-algorithms-plan.md D1.3)."""
import zuspec.ir.core as ir

from zuspec.synth.passes import run_lower as rl
from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.shape_search import Goal


def _block(body):
    return ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", body=body, lower=True)


def _while(body=None):
    return ir.StmtWhile(test=ir.ExprConstant(value=1, width=1), body=body or [])


def test_goal_shapes_pipeline_last_loop():
    b = _block([_while([_while(), _while()])])
    ss = rl.goal_shapes(b, Goal(period_ns=10.0, rate=0.5), budget_s=5)
    assert ss[0].loop_attrs is None and ss[0].cycles is None
    pl = ss[1:]
    assert [s.period_ns for s in pl] == [6.0, 8.0, 10.0]
    assert all(s.loop_attrs == "0:fw_ii=1,fw_policy=auto;0.0:fw_unroll;0.1:fw_unroll"
               and s.cycles == 1.0 and s.optimize_budget_s == 5 for s in pl)


def test_goal_shapes_no_loop_no_period():
    assert [s.name for s in rl.goal_shapes(_block([]), Goal(rate=1.0))] == ["as-written"]
    b = _block([_while()])
    assert [s.period_ns for s in rl.goal_shapes(b, Goal(rate=1.0))[1:]] == [10.0, 20.0, 40.0]


def test_cycles():
    one = T.const(1, 1)
    v = P.Var("v", 1)
    a = P.Assign(v, one)
    # forever: get wait, compute, put wait -> 2 cycles per item
    assert rl._cycles([a, P.Loop(body=[P.Await(), a, P.If(T.var("c", 1), [P.Await()], [])],
                                 pre=one)]) == 2
    # a wait loop (no trip count) makes the rate unknown
    assert rl._cycles([P.Loop(body=[P.Loop(body=[P.Await()], post=T.var("c", 1))])]) is None
    # a loop left by a break is not the forever loop
    assert rl._cycles([P.Loop(body=[P.Await(), P.If(T.var("c", 1), [P.Break()], [])])]) is None
