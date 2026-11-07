"""proc.lockcheck: hazard-lock operations (``Lock``) are checked on every path,
then erased by the as-written lowering."""
import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.lockcheck import check_locks, erase_locks
from zuspec.synth.proc.lower import LowerError, lower, optimize


def V(v):
    return T.var(v.name, v.w)


def inc(v, k=1):
    return P.Assign(v, T.add(V(v), T.const(k, v.w)))


def design(body, regs, ins=()):
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    ports = [P.Port(r.name + "_o", r.w, "out", r) for r in regs]
    proc = P.Proc("p", [P.Loop(body=[P.Await(None, initial=True, label="top")] + body)])
    return P.Design("lk", clk, rst, ports=ports, vars=[clk, rst, *ins, *regs], procs=[proc])


def acquire(res, key=None, rw="w"):
    return [P.Lock("reserve", res, key, rw), P.Lock("block", res, key)]


def release(res, key=None):
    return P.Lock("release", res, key)


def access(res, key=None):
    return P.Lock("access", res, key)


A = P.Var("a", 8, "reg")
GO = P.Var("go", 1, "in")


def test_acquire_access_release_passes_and_is_erased():
    body = acquire("mem") + [access("mem"), inc(A), P.Await(None), release("mem")]
    d = design(body, [A])
    check_locks(d)
    plain = design([inc(A), P.Await(None)], [A])
    assert emit_verilog(optimize(lower(d))) == emit_verilog(optimize(lower(plain)))


def test_a_path_missing_its_release():
    c = T.eq(V(A), T.const(3, 8))
    body = acquire("mem") + [P.If(c, then=[release("mem")], orelse=[]), inc(A)]
    with pytest.raises(LowerError, match=r"iteration of the loop ends holding mem .*taking !"):
        lower(design(body, [A]))


def test_access_before_acquire():
    body = [access("mem")] + acquire("mem") + [release("mem")]
    with pytest.raises(LowerError, match="accesses mem outside an acquire"):
        lower(design(body, [A]))


def test_release_before_access():
    body = acquire("mem") + [release("mem"), access("mem")]
    with pytest.raises(LowerError, match="accesses mem outside an acquire"):
        lower(design(body, [A]))


def test_release_before_block():
    body = [P.Lock("reserve", "mem", None, "r"), release("mem")]
    with pytest.raises(LowerError, match="releases mem before blocking"):
        lower(design(body, [A]))


def test_block_without_reserve():
    with pytest.raises(LowerError, match="blocks on mem without reserving it"):
        lower(design([P.Lock("block", "mem"), release("mem")], [A]))


def test_conditional_reserve_with_matching_conditional_release():
    """Reserve when a[0], wait a cycle, release when a[0]: a is this
    process's own register, unchanged in between, so the paths correlate."""
    c = T.slice_(V(A), 0, 1)
    body = [P.If(c, then=acquire("mem") + [access("mem")], orelse=[]),
            P.Await(None),
            P.If(c, then=[release("mem")], orelse=[]),
            inc(A)]
    check_locks(design(body, [A]))


def test_condition_on_an_input_does_not_correlate_across_an_edge():
    c = V(GO)
    body = [P.If(c, then=acquire("mem"), orelse=[]),
            P.Await(None),
            P.If(c, then=[release("mem")], orelse=[])]
    # go may have changed: one path releases what it never reserved
    with pytest.raises(LowerError, match="releases mem without reserving it .*taking !go, then go"):
        check_locks(design(body, [A], ins=[GO]))


def test_keys_are_separate_locks():
    k0, k1 = T.const(0, 4), T.const(1, 4)
    body = acquire("mem", k0, "r") + acquire("mem", k1, "w") + \
        [access("mem", k1), release("mem", k0), release("mem", k1)]
    check_locks(design(body, [A]))
    bad = acquire("mem", k0, "r") + [release("mem", k1)]
    with pytest.raises(LowerError, match=r"releases mem\[.*\] without reserving"):
        check_locks(design(bad, [A]))


def test_write_releases_go_in_program_order():
    k0, k1 = T.const(0, 4), T.const(1, 4)
    body = acquire("mem", k0) + acquire("mem", k1) + [release("mem", k1), release("mem", k0)]
    with pytest.raises(LowerError, match="write releases go in program order"):
        check_locks(design(body, [A]))
    # read releases are unordered
    ok = acquire("mem", k0, "r") + acquire("mem", k1, "r") + \
        [release("mem", k1), release("mem", k0)]
    check_locks(design(ok, [A]))


def test_reserving_in_two_fork_branches_is_rejected():
    body = [P.Par("all", [acquire("mem", T.const(0, 4)) + [release("mem", T.const(0, 4))],
                          acquire("mem", T.const(1, 4)) + [release("mem", T.const(1, 4))]])]
    with pytest.raises(LowerError, match="both reserve"):
        check_locks(design(body, [A]))


def test_erase_and_dump():
    d = design(acquire("mem", T.const(2, 4), "r") + [release("mem", T.const(2, 4))], [A])
    text = P.dump(d)
    assert "reserve mem[" in text and " r" in text and "release mem[" in text
    assert "reserve" not in P.dump(erase_locks(d))
