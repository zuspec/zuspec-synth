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
