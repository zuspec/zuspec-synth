"""proc.unroll.unroll_loops: a kept loop (``Loop.trip``) unrolled in the IR.

- with a static guard, the result is the hand-unrolled body (same netlist);
- a `break` (a dynamic guard) is if-converted, and the netlist computes what
  the loop does (simulated with iverilog against a Python model);
- nested kept loops, loops the predicate leaves alone, and loops over
  cycles are handled."""
import random
import shutil
import subprocess

import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.lower import lower, optimize
from zuspec.synth.proc.unroll import unroll_loops


def V(v: P.Var) -> T.Term:
    return T.var(v.name, v.w)


def _design(name, body, vars_, ports):
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    return P.Design(name, clk, rst, ports=ports, vars=[clk, rst] + vars_,
                    procs=[P.Proc("p", [P.Loop(body=[P.Await(None, initial=True)] + body)])])


def _nl(d):
    """The netlist text, without the report comments (they count the
    private vars, and the kept form has its index as one)."""
    return "\n".join(l for l in emit_verilog(optimize(lower(d))).splitlines()
                     if not l.startswith("//"))


def _rot_rounds(kept: bool):
    """y <= 4 rounds of y = rotl8(y) ^ k*(r+1), from x."""
    x = P.Var("x", 32, "in")
    y = P.Var("y", 32, "reg")
    r = P.Var("r", 32, "reg")
    t = P.Var("t", 32, "reg")

    def rnd(rv):
        return T.xor(T.concat(T.slice_(V(t), 0, 24), T.slice_(V(t), 24, 8)),
                     T.mul(T.const(0x9e3779b9, 32), T.add(rv, T.const(1, 32))))
    if kept:
        loop = [P.Assign(r, T.const(0, 32)),
                P.Loop(body=[P.Assign(t, rnd(V(r))), P.Assign(r, T.add(V(r), T.const(1, 32)))],
                       pre=T.slt(V(r), T.const(4, 32)), trip=4)]
    else:
        loop = [P.Assign(t, rnd(T.const(k, 32))) for k in range(4)]
    body = [P.Assign(t, V(x))] + loop + [P.Assign(y, V(t), nb=True)]
    return _design("rot", body, [x, y, r, t], [P.Port("y_o", 32, "out", y)])


def test_static_guard_unrolls_to_the_hand_unrolled_netlist():
    kept = _rot_rounds(True)
    assert any(isinstance(s, P.Loop) and s.trip == 4 for s in kept.procs[0].body[0].body)
    assert _nl(unroll_loops(kept)) == _nl(_rot_rounds(False))


def test_predicate_leaves_loops_alone():
    kept = _rot_rounds(True)
    same = unroll_loops(kept, pred=lambda l: False)
    assert same is kept


def _scan(n=8):
    """y <= the number of trailing zeros of x[n-1:0] (a loop with a break)."""
    x = P.Var("x", 32, "in")
    y = P.Var("y", 32, "reg")
    i = P.Var("i", 32, "reg")
    c = P.Var("c", 32, "reg")
    brk = P.Var("brk", 1, "reg")
    bit = T.redor(T.and_(T.lshr(V(x), V(i)), T.const(1, 32)))
    body = [P.Assign(c, T.const(0, 32)), P.Assign(i, T.const(0, 32)),
            P.Assign(brk, T.ZERO),
            P.Loop(body=[P.If(bit, [P.Assign(brk, T.ONE)],
                              [P.Assign(c, T.add(V(c), T.const(1, 32))),
                               P.Assign(i, T.add(V(i), T.const(1, 32)))])],
                   pre=T.and_(T.slt(V(i), T.const(n, 32)), T.not_(V(brk))), trip=n),
            P.Assign(y, V(c), nb=True)]
    return _design("scan", body, [x, y, i, c, brk], [P.Port("y_o", 32, "out", y)])


def test_break_is_if_converted():
    d = unroll_loops(_scan())
    body = d.procs[0].body[0].body
    assert not any(isinstance(s, P.Loop) for s in body)
    # straight-line: the first copy runs unguarded and keeps its own if;
    # the guarded copies after it add no branch
    assert sum(isinstance(s, P.If) for s in body) == 1


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")
def test_break_netlist_computes_the_loop(tmp_path):
    n = 8
    nl = optimize(lower(unroll_loops(_scan(n))))
    xs = [random.Random(4).randrange(1 << 32) for _ in range(1)] + \
        [rr.randrange(1 << 32) for rr in [random.Random(5)] for _ in range(40)] + [0, 1, 1 << 7]

    def ref(x):
        k = 0
        while k < n and not (x >> k) & 1:
            k += 1
        return k
    vals = ", ".join(f"32'h{x:08x}" for x in xs)
    tb = f'''
module tb;
    reg clk = 0, rst = 1;
    reg [31:0] x = 0;
    wire [31:0] y_o;
    reg [31:0] xs [0:{len(xs) - 1}];
    integer k;
    {nl.name} u (.{nl.clock}(clk), .{nl.reset}(rst), .x(x), .y_o(y_o));
    always #5 clk = ~clk;
    initial begin
        {" ".join(f"xs[{k}] = 32'h{x:08x};" for k, x in enumerate(xs))}
        @(posedge clk); #1 rst = 0;
        for (k = 0; k < {len(xs)}; k = k + 1) begin
            x = xs[k];
            @(posedge clk); #1 $display("Y %0d", y_o);
        end
        $finish;
    end
endmodule
'''
    (tmp_path / "dut.v").write_text(emit_verilog(nl))
    (tmp_path / "tb.v").write_text(tb)
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp_path / "sim"), str(tmp_path / "tb.v"),
                    str(tmp_path / "dut.v")], check=True, capture_output=True)
    out = subprocess.run(["vvp", str(tmp_path / "sim")], capture_output=True, text=True,
                         check=True).stdout
    got = [int(l.split()[1]) for l in out.splitlines() if l.startswith("Y ")]
    assert got == [ref(x) for x in xs]


def test_nested_kept_loops():
    """for i<3: for j<2: acc += 1  ->  acc = 6, all constant."""
    acc = P.Var("acc", 8, "reg")
    i = P.Var("i", 8, "reg")
    j = P.Var("j", 8, "reg")
    one = T.const(1, 8)
    inner = P.Loop(body=[P.Assign(acc, T.add(V(acc), one)), P.Assign(j, T.add(V(j), one))],
                   pre=T.ult(V(j), T.const(2, 8)), trip=2)
    outer = P.Loop(body=[P.Assign(j, T.const(0, 8)), inner, P.Assign(i, T.add(V(i), one))],
                   pre=T.ult(V(i), T.const(3, 8)), trip=3)
    y = P.Var("y", 8, "reg")
    d = _design("nest", [P.Assign(acc, T.const(0, 8)), P.Assign(i, T.const(0, 8)), outer,
                         P.Assign(y, V(acc), nb=True)], [acc, i, j, y],
                [P.Port("y_o", 8, "out", y)])
    u = unroll_loops(d)
    last = u.procs[0].body[0].body[-1]
    assert isinstance(last, P.Assign) and last.value == T.const(6, 8)


def test_loop_with_a_wait_is_kept_as_is():
    """A loop over cycles has no trip count; unroll leaves it, and forgets
    what its body writes."""
    a = P.Var("a", 4, "reg")
    over_cycles = P.Loop(body=[P.Assign(a, T.add(V(a), T.const(1, 4))), P.Await(None)],
                         pre=T.ult(V(a), T.const(3, 4)))
    d = _design("cyc", [P.Assign(a, T.const(0, 4)), over_cycles], [a],
                [P.Port("a_o", 4, "out", a)])
    assert unroll_loops(d) is d


# -- unroll_by: partial unroll (B3.3b) ------------------------------------

from zuspec.synth.proc.equiv import check_bounded
from zuspec.synth.proc.unroll import unroll_by


def _kept(d):
    return [s for s in d.procs[0].body[0].body if isinstance(s, P.Loop)]


@pytest.mark.parametrize("k", [2, 4])
def test_partial_unroll_of_a_counted_loop_is_straight_line(k):
    """for r < 4: the guards all fold, so the k copies are unguarded, the
    loop runs 4 / k times, and the full unroll of it is the same netlist."""
    d = _rot_rounds(True)
    u = unroll_by(d, k)
    (loop,) = _kept(u)
    assert loop.trip == 4 // k
    assert len(loop.body) == 2 * k and all(isinstance(s, P.Assign) for s in loop.body)
    assert _nl(unroll_loops(u)) == _nl(unroll_loops(d))


def test_partial_unroll_skips_trip_counts_k_does_not_divide():
    d = _rot_rounds(True)
    assert unroll_by(d, 3) is d
    assert unroll_by(d, 1) is d


@pytest.mark.parametrize("k", [2, 4])
def test_partial_unroll_guards_copies_after_a_break(k):
    """scan: the guard reads the break flag, so copy j > 0 is under the
    loop's guard; the result equals the loop for every input."""
    d = _scan(8)
    u = unroll_by(d, k)
    (loop,) = _kept(u)
    assert loop.trip == 8 // k
    assert sum(isinstance(s, P.If) and s.cond is loop.pre for s in loop.body) == k - 1
    r = check_bounded(lower(unroll_loops(d)), lower(unroll_loops(u)), k=3)
    assert r.status == "equal", r


def test_partial_unroll_refuses_continue():
    d = _scan(8)
    (loop,) = _kept(d)
    loop.body.append(P.If(T.ONE, [P.Continue()], []))
    with pytest.raises(ValueError):
        unroll_by(d, 2)
