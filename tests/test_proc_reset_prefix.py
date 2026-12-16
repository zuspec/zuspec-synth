"""LowerOptions.reset_prefix (fw-hdl-gpform batch 9.1c, from_core fix 9a):
reset-value assignments right after the initial await are dropped, so a
``<reset values>; forever {..; tick}`` process has no start state of its own."""
from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.seqequiv import prove
from zuspec.synth.proc.lower import LowerOptions, lower


def _design(prefix_first=False):
    clk, rst, go = P.Var("clk", 1, "in"), P.Var("rst", 1, "in"), P.Var("go", 1, "in")
    n, m = P.Var("n", 8), P.Var("m", 8, init=3)
    V = lambda v: T.var(v.name, v.w)          # noqa: E731
    pre = [P.Assign(n, T.const(0, 8)), P.Assign(m, T.const(3, 8))]
    if prefix_first:        # n written before its reset value: that one stays
        pre = [P.Assign(n, T.const(5, 8))] + pre
    loop = [P.If(V(go), [P.Assign(n, T.add(V(n), V(m))), P.Assign(m, T.add(V(m), T.const(1, 8)))], []),
            P.Await(None, label="tick")]
    body = [P.Await(None, initial=True, label="top")] + pre + [P.Loop(body=loop)]
    return P.Design("d", clk, rst, ports=[P.Port("n_o", 8, "out", n)],
                    vars=[clk, rst, go, n, m], procs=[P.Proc("p", body)])


def test_reset_prefix_drops_start_state():
    base = lower(_design())
    opt = lower(_design(), LowerOptions(reset_prefix=True))
    assert any(r.name == "p__state" for r in base.regs)
    r = prove(base, opt)
    assert r.status == "equal", r.describe()
    assert any("reset-value assignments" in s for s in opt.report)


def test_reset_prefix_keeps_written_before():
    base = lower(_design(True))
    opt = lower(_design(True), LowerOptions(reset_prefix=True))
    r = prove(base, opt)
    assert r.status == "equal", r.describe()
    assert not any("2 reset-value" in s for s in opt.report)   # only m's is dropped


def _slot_design():
    """A one-slot FIFO entry (origin tagged as from_core does) and a valid flag."""
    clk, rst, go, x = P.Var("clk", 1, "in"), P.Var("rst", 1, "in"), P.Var("go", 1, "in"), P.Var("x", 8, "in")
    s = P.Var("q_m0", 8, origin="q: FIFO entry 0")
    vld = P.Var("q_v", 1)
    V = lambda v: T.var(v.name, v.w)          # noqa: E731
    loop = [P.If(V(go), [P.Assign(s, V(x)), P.Assign(vld, T.const(1, 1))], []),
            P.Await(None, label="tick")]
    body = [P.Await(None, initial=True, label="top"), P.Loop(body=loop)]
    return P.Design("d", clk, rst, ports=[P.Port("s_o", 8, "out", s), P.Port("v_o", 1, "out", vld)],
                    vars=[clk, rst, go, x, s, vld], procs=[P.Proc("p", body)])


def test_noreset_slots_only_with_option():
    """LowerOptions.noreset_slots (batch 10.1, from_core fix 10c): FIFO data
    slots lose their reset; other registers keep it."""
    base = {r.name: r for r in lower(_slot_design()).regs}
    opt = {r.name: r for r in lower(_slot_design(), LowerOptions(noreset_slots=True)).regs}
    assert not base["q_m0"].noreset
    assert opt["q_m0"].noreset
    assert not opt["q_v"].noreset
