"""LowerOptions.sub_select (fw-hdl-gpform batch 10.2, from_core fix 10s):
``left - burst_of(addr, left)`` as a selection of differences."""
from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.seqequiv import prove
from zuspec.synth.proc.lower import LowerOptions, lower
from zuspec.synth.proc.subsel import add_select, sub_select


def _design():
    # axi_dma rd_addr: b = MAXB - off; if (left < b) b = left;
    # if (to_4k < b) b = to_4k; left <= left - b
    clk, rst, go = P.Var("clk", 1, "in"), P.Var("rst", 1, "in"), P.Var("go", 1, "in")
    a_in, l_in = P.Var("a_in", 12, "in"), P.Var("l_in", 12, "in")
    addr, left, b = P.Var("addr", 12), P.Var("left", 12), P.Var("b", 12)
    V = lambda v: T.var(v.name, v.w)          # noqa: E731
    off = T.and_(V(addr), T.const(0x3f, 12))
    to_4k = T.sub(T.const(0, 12), V(addr))
    issue = [P.Assign(b, T.sub(T.const(256, 12), off)),
             P.If(T.ult(V(left), V(b)), [P.Assign(b, V(left))], []),
             P.If(T.ult(to_4k, V(b)), [P.Assign(b, to_4k)], []),
             P.Assign(left, T.sub(V(left), V(b))),
             P.Assign(addr, T.add(V(addr), V(b)))]
    loop = [P.If(V(go), [P.Assign(left, V(l_in)), P.Assign(addr, V(a_in))],
                 [P.If(T.ne(V(left), T.const(0, 12)), issue, [])]),
            P.Await(None, label="tick")]
    body = [P.Await(None, initial=True, label="top"), P.Loop(body=loop)]
    return P.Design("d", clk, rst,
                    ports=[P.Port("left_o", 12, "out", left), P.Port("addr_o", 12, "out", addr)],
                    vars=[clk, rst, go, a_in, l_in, addr, left, b], procs=[P.Proc("p", body)])


def test_sub_select_term():
    a, x, y = T.var("a", 11), T.var("x", 11), T.var("y", 11)
    c1, c2 = T.var("c1", 1), T.var("c2", 1)
    b = T.ite(c2, x, T.ite(c1, a, y))
    # the term builder's split: {hi, lo} of a select whose one arm is a concat
    z = T.concat(T.slice_(y, 8, 3), T.slice_(x, 0, 8))
    bs = T.ite(c1, a, z)
    assert bs.op == "concat"
    r = sub_select(a, b)
    assert r is T.ite(c2, T.sub(a, x), T.ite(c1, T.const(0, 11), T.sub(a, y)))
    assert sub_select(a, bs) is None            # arm z is no whole term
    assert sub_select(a, T.ite(c1, x, y)) is None   # a is no arm


def test_sub_select_slice_split():
    a, x, y = T.var("a", 11), T.var("x", 11), T.var("y", 11)
    c1, c2 = T.var("c1", 1), T.var("c2", 1)
    hi = T.ite(c1, T.slice_(a, 8, 3), T.ite(c2, T.slice_(x, 8, 3), T.slice_(y, 8, 3)))
    lo = T.ite(c1, T.slice_(a, 0, 8), T.ite(c2, T.slice_(x, 0, 8), T.slice_(y, 0, 8)))
    b = T.concat(hi, lo)
    assert sub_select(a, b) is T.ite(c1, T.const(0, 11), T.ite(c2, T.sub(a, x), T.sub(a, y)))


def test_sub_select_equal():
    base = lower(_design())
    opt = lower(_design(), LowerOptions(sub_select=True))
    assert any("sub over select" in s for s in opt.report), opt.report
    r = prove(base, opt)
    assert r.status == "equal", r.describe()


def test_add_select_term():
    a, x, y = T.var("a", 11), T.var("x", 11), T.var("y", 11)
    c1, c2 = T.var("c1", 1), T.var("c2", 1)
    b = T.ite(c2, x, T.ite(c1, a, y))
    r = T.ite(c2, T.add(a, x), T.ite(c1, T.add(a, a), T.add(a, y)))
    assert add_select(a, b) is r
    assert add_select(b, a) is r                    # either order
    assert add_select(a, x) is None                 # no selection
    assert add_select(T.const(1, 11), b) is None    # constant + selection stays


def test_add_select_equal():
    base = lower(_design())
    opt = lower(_design(), LowerOptions(add_select=True))
    assert any("add over select" in s for s in opt.report), opt.report
    assert prove(base, opt).status == "equal"
    both = lower(_design(), LowerOptions(sub_select=True, add_select=True))
    assert prove(base, both).status == "equal"
