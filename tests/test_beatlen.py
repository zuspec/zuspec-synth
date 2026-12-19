"""Beat-count burst-length rewrite (passes/beatlen.py, fix "17b"): the
helpers that find the min-function, match the derived beat count, and prove
the rewrite on bit vectors."""
import copy

import zuspec.ir.core as ir
from zuspec.synth.passes import beatlen as bl
from zuspec.synth.proc import term as T


def U(w):
    return ir.DataTypeInt(bits=w, signed=False)


def C(v, w=0):
    return ir.ExprConstant(value=v, width=w)


def R(n):
    return ir.ExprRefLocal(name=n)


def burst_of():
    """r = 20'(4096 - {0, addr[11:0]}); if (left < r) r = left; return r"""
    page = ir.ExprCast(target_type=U(20), value=ir.ExprBin(
        lhs=C(4096, 13), op=ir.BinOp.Sub,
        rhs=ir.ExprConcat(values=[C(0, 1), ir.ExprPartSelect(value=R("addr"), base=C(0), width=12)])))
    return ir.Function(
        name="burst_of",
        args=ir.Arguments(args=[ir.Arg(arg="addr", datatype=U(32)), ir.Arg(arg="left", datatype=U(20))]),
        body=[ir.StmtAnnAssign(target=R("r"), annotation=ir.ExprRefUnresolved(name=""), ir_type=U(20)),
              ir.StmtAssign(targets=[R("r")], value=page),
              ir.StmtIf(test=ir.ExprCompare(left=R("left"), ops=[ir.CmpOp.Lt], comparators=[R("r")]),
                        body=[ir.StmtAssign(targets=[R("r")], value=R("left"))], orelse=[]),
              ir.StmtReturn(value=R("r"))],
        returns=U(20))


def beats(b, c):
    """8'((b + c - 1) >> 2)"""
    return ir.ExprCast(target_type=U(8), value=ir.ExprBin(
        lhs=ir.ExprBin(lhs=ir.ExprBin(lhs=b, op=ir.BinOp.Add, rhs=c), op=ir.BinOp.Sub, rhs=C(1)),
        op=ir.BinOp.RShift, rhs=C(2)))


def setup(c, wide=False):
    fn = burst_of()
    funcs = {"burst_of": fn}
    env = {"addr": T.var("addr", 32), "left": T.var("left", 20)}
    call = ir.ExprCall(func=R("burst_of"), args=[R("addr"), R("left")], keywords=[])
    terms = bl._inline_terms(fn, call.args, bl._min_terms(fn))
    old = beats(copy.deepcopy(call), copy.deepcopy(c))
    tt, cc, one, S = bl._derived(beats(R("b"), copy.deepcopy(c)), "b")
    gs = []
    for t in terms:
        if wide:
            t = ir.ExprCast(target_type=U(bl._tm(t, env, funcs).w + 1), value=t)
        gs.append(bl._g(t, cc, one, S))
    new = ir.ExprCast(target_type=tt, value=bl._minexp(gs))
    return old, new, env, funcs


LEFT_NZ = ir.ExprCompare(left=R("left"), ops=[ir.CmpOp.NotEq], comparators=[C(0)])


def test_min_terms():
    params, defs, terms = bl._min_terms(burst_of())
    assert params == ["addr", "left"]
    assert len(terms) == 2 and isinstance(terms[1], ir.ExprRefLocal)


def test_derived_shape():
    d = bl._derived(beats(R("b"), C(0, 20)), "b")
    assert d is not None and d[0].bits == 8 and d[3].value == 2
    assert bl._derived(beats(R("x"), C(0, 20)), "b") is None
    assert bl._derived(R("b"), "b") is None


def test_proved_needs_guard():
    old, new, env, funcs = setup(C(0, 20))
    assert bl._proved(old, new, env, funcs, [LEFT_NZ])
    assert not bl._proved(old, new, env, funcs, [])


def test_unaligned_wrap_needs_wide_terms():
    off = ir.ExprBin(lhs=ir.ExprCast(target_type=U(20), value=R("addr")), op=ir.BinOp.BitAnd, rhs=C(3, 20))
    old, new, env, funcs = setup(off)
    # left near 2^20: left + off - 1 wraps in the rewritten term only
    assert not bl._proved(old, new, env, funcs, [LEFT_NZ])
    old, new, env, funcs = setup(off, wide=True)
    assert bl._proved(old, new, env, funcs, [LEFT_NZ])
