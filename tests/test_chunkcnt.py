"""LowerOptions.chunk_counters (fw-hdl-gpform 13.1, from_core fix 13c):
a down counter compared with zero reads per-chunk flag registers."""
import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.seqequiv import prove
from zuspec.synth.proc.lower import LowerOptions, lower


def _design(w=11, wide=False):
    # axi_dma rd_data: act <= left != 0; if (go) left <= n; else if (left != 0) left <= left - 1
    clk, rst, go, stall = (P.Var("clk", 1, "in"), P.Var("rst", 1, "in"), P.Var("go", 1, "in"),
                           P.Var("stall", 1, "in"))
    n = P.Var("n", w, "in")
    left, act = P.Var("left", w), P.Var("act", 1)
    V = lambda v: T.var(v.name, v.w)          # noqa: E731
    nz = T.ne(V(left), T.const(0, w))
    if wide:                                  # SV ``left - 1`` on 32 bits, truncated
        dec = T.slice_(T.sub(T.zext(V(left), 32), T.const(1, 32)), 0, w)
    else:
        dec = T.sub(V(left), T.const(1, w))
    loop = [P.Assign(act, nz),
            P.If(V(go), [P.Assign(left, V(n))],
                 [P.If(T.and_(nz, T.not_(V(stall))), [P.Assign(left, dec)], [])]),
            P.Await(None, label="tick")]
    body = [P.Await(None, initial=True, label="top"), P.Loop(body=loop)]
    return P.Design("d", clk, rst,
                    ports=[P.Port("left_o", w, "out", left), P.Port("act_o", 1, "out", act)],
                    vars=[clk, rst, go, stall, n, left, act], procs=[P.Proc("p", body)])


@pytest.mark.parametrize("w,wide", [(11, False), (9, True), (8, False)])
def test_chunk_counter_equal(w, wide):
    base = lower(_design(w, wide))
    opt = lower(_design(w, wide), LowerOptions(chunk_counters=True))
    assert any("chunked counters: left" in s for s in opt.report), opt.report
    flags = [r for r in opt.regs if r.name.startswith("left_cz")]
    assert len(flags) == (w + 3) // 4
    r = prove(base, opt)
    assert r.status == "equal", r.describe()


def test_chunk_counter_compare_reads_flags():
    opt = lower(_design(11), LowerOptions(chunk_counters=True))
    act = next(r for r in opt.regs if r.name == "act")
    # act <= left != 0 reads the flags, not left
    assert "left" not in {x.name for x in T.leaves(act.next) if x.op == "var"} - \
        {f"left_cz{i}" for i in range(3)}


def test_narrow_counter_untouched():
    opt = lower(_design(6), LowerOptions(chunk_counters=True))
    assert not any("chunked counters" in s for s in opt.report)


def _split_design(w=16):
    # axi_dma rd_addr after precompute: b <= n2 & 63 (burst size register);
    # act <= left != 0; if (go) left <= n; else if (left != 0 & ~stall) left <= left - b
    clk, rst, go, stall = (P.Var("clk", 1, "in"), P.Var("rst", 1, "in"), P.Var("go", 1, "in"),
                           P.Var("stall", 1, "in"))
    n, n2 = P.Var("n", w, "in"), P.Var("n2", w, "in")
    left, b, act = P.Var("left", w), P.Var("b", w), P.Var("act", 1)
    V = lambda v: T.var(v.name, v.w)          # noqa: E731
    nz = T.ne(V(left), T.const(0, w))
    loop = [P.Assign(act, nz),
            P.Assign(b, T.and_(V(n2), T.const(63, w))),
            P.If(V(go), [P.Assign(left, V(n))],
                 [P.If(T.and_(nz, T.not_(V(stall))), [P.Assign(left, T.sub(V(left), V(b)))], [])]),
            P.Await(None, label="tick")]
    body = [P.Await(None, initial=True, label="top"), P.Loop(body=loop)]
    return P.Design("d", clk, rst,
                    ports=[P.Port("left_o", w, "out", left), P.Port("act_o", 1, "out", act)],
                    vars=[clk, rst, go, stall, n, n2, left, b, act], procs=[P.Proc("p", body)])


def test_chunk_split_after_range_split():
    """13.3c (fix 13s): left - b split by range_split; left != 0 reads flags."""
    base = lower(_split_design())
    opt = lower(_split_design(), LowerOptions(range_split=True, chunk_split=True))
    assert any(s.startswith("split chunked counters: left") for s in opt.report), opt.report
    flags = {r.name for r in opt.regs if r.name.startswith("left_cz")}
    assert len(flags) == 1 + 3          # low 6 bits + 10 high bits in 4-bit chunks
    act = next(r for r in opt.regs if r.name == "act")
    assert "left" not in {x.name for x in T.leaves(act.next) if x.op == "var"} - flags
    r = prove(base, opt)
    assert r.status == "equal", r.describe()


@pytest.mark.parametrize("split", [False, True])
def test_nz_flag(split):
    """16.2c (fix 16c): left != 0 reads one registered flag left_nz."""
    base = lower(_split_design())
    opt = lower(_split_design(), LowerOptions(range_split=True, chunk_split=split, nz_flag=True))
    assert any(s == "nz flags: left" for s in opt.report), opt.report
    act = next(r for r in opt.regs if r.name == "act")
    assert {x.name for x in T.leaves(act.next) if x.op == "var"} == {"left_nz"}
    r = prove(base, opt)
    assert r.status == "equal", r.describe()


def test_nz_flag_plain_counter():
    base = lower(_design(11))
    opt = lower(_design(11), LowerOptions(nz_flag=True))
    assert any(s == "nz flags: left" for s in opt.report), opt.report
    r = prove(base, opt)
    assert r.status == "equal", r.describe()
