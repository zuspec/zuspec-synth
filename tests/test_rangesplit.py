"""LowerOptions.range_split (fw-hdl-gpform 13.2, from_core fix 13a): adds,
subtracts and compares with an operand a range analysis bounds below 2^k."""
from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.seqequiv import prove
from zuspec.synth.proc.lower import LowerOptions, lower
from zuspec.synth.proc.rangesplit import Ranges

W = 12
MAXB = 32


def _design(bounded=True):
    # axi_dma rd_addr: size: bq <= burst_of(addr, left); issue: addr += bq; left -= bq
    clk, rst, go, room = (P.Var("clk", 1, "in"), P.Var("rst", 1, "in"), P.Var("go", 1, "in"),
                          P.Var("room", 1, "in"))
    a0, n, cap = P.Var("a0", W, "in"), P.Var("n", W, "in"), P.Var("cap", W, "in")
    addr, left, bq, bv = P.Var("addr", W), P.Var("left", W), P.Var("bq", W), P.Var("bv", 1)
    lt, lq = P.Var("lt", 1), P.Var("lq", 4)
    V = lambda v: T.var(v.name, v.w)          # noqa: E731
    m = T.const(MAXB, W) if bounded else V(cap)
    b1 = T.ite(T.ult(V(left), m), V(left), m)
    t4 = T.zext(T.sub(T.const(0x100, 9), T.zext(T.slice_(V(addr), 0, 8), 9)), W)
    b = T.ite(T.ult(t4, b1), t4, b1)
    nz = T.ne(V(left), T.const(0, W))
    loop = [P.Assign(lt, T.ult(V(left), V(bq))),
            P.If(V(go), [P.Assign(addr, V(a0)), P.Assign(left, V(n)), P.Assign(bv, T.ZERO)],
                 [P.If(T.and_(T.not_(V(bv)), nz), [P.Assign(bq, b), P.Assign(bv, T.ONE),
                        P.Assign(lq, T.slice_(T.lshr(T.sub(b, T.const(1, W)), T.const(2, W)), 0, 4))],
                       [P.If(T.and_(V(bv), V(room)),
                             [P.Assign(addr, T.add(V(addr), V(bq))),
                              P.Assign(left, T.sub(V(left), V(bq))),
                              P.Assign(bv, T.ZERO)], [])])]),
            P.Await(None, label="tick")]
    body = [P.Await(None, initial=True, label="top"), P.Loop(body=loop)]
    return P.Design("d", clk, rst,
                    ports=[P.Port("addr_o", W, "out", addr), P.Port("left_o", W, "out", left),
                           P.Port("bq_o", W, "out", bq),
                           P.Port("lt_o", 1, "out", lt), P.Port("lq_o", 4, "out", lq)],
                    vars=[clk, rst, go, room, a0, n, cap, addr, left, bq, bv, lt, lq],
                    procs=[P.Proc("p", body)])


def test_bound_of_burst_size():
    nl = lower(_design())
    assert Ranges(nl).env["bq"] == MAXB


def test_range_split_equal():
    base = lower(_design())
    opt = lower(_design(), LowerOptions(range_split=True))
    rep = [s for s in opt.report if s.startswith("range split")]
    assert rep and "add" in rep[0] and "sub" in rep[0] and "ult" in rep[0] and "narrow" in rep[0], opt.report
    assert "min" in rep[0] and "shannon" in rep[0] and "csub" in rep[0] and "zero" in rep[0], rep
    r = prove(base, opt)
    assert r.status == "equal", r.describe()


def test_unbounded_untouched():
    opt = lower(_design(bounded=False), LowerOptions(range_split=True))
    rep = [s for s in opt.report if s.startswith("range split")]
    # bq <= cap is unbounded; only t4 < b1 (t4 <= 0x100) may split
    assert not rep or ("add" not in rep[0] and "sub" not in rep[0]), rep
