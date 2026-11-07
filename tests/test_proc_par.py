"""proc.par: fork/join (``Par``) in a timed process, expanded into the process.

The timing contract (docs/methodology/timing.md, timed code): the branches
start in the cycle the fork is reached, and the code after the join runs in
the cycle the last branch finishes, with no extra edge. Checked by simulating
the netlist (iverilog) and reading per-cycle changes of the registers."""
import shutil
import subprocess

import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.lower import LowerError, lower, optimize

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")


def V(v):
    return T.var(v.name, v.w)


def inc(v, k=1):
    return P.Assign(v, T.add(V(v), T.const(k, v.w)))


def design(body, regs, ins=()):
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    ports = [P.Port(r.name + "_o", r.w, "out", r) for r in regs]
    proc = P.Proc("p", [P.Loop(body=[P.Await(None, initial=True, label="top")] + body)])
    return P.Design("par", clk, rst, ports=ports, vars=[clk, rst, *ins, *regs], procs=[proc])


def trace(tmp_path, d, cycles=14, ins=None):
    """Per-cycle register values after reset, as tuples in port order.
    ``ins``: {input name: list of per-cycle values}."""
    nl = optimize(lower(d))
    ins = ins or {}
    outs = [p.name for p in d.ports]
    decl = "\n".join(f"    reg [{v.w - 1}:0] {v.name} = 0;" for v in d.vars
                     if v.kind == "in" and v.name not in ("clk", "rst"))
    wires = "\n".join(f"    wire [{p.w - 1}:0] {p.name};" for p in d.ports)
    conns = ", ".join([".clk(clk)", ".rst(rst)"] +
                      [f".{v.name}({v.name})" for v in d.vars
                       if v.kind == "in" and v.name not in ("clk", "rst")] +
                      [f".{o}({o})" for o in outs])
    drive = "\n".join(f"            {n} = {vals}[k];".replace(str(vals), f"{n}_v")
                      for n, vals in ins.items())
    tabs = "\n".join(f"    reg [31:0] {n}_v [0:{cycles - 1}];" for n in ins)
    init = "\n".join(f"        {n}_v[{k}] = {v};" for n, vals in ins.items()
                     for k, v in enumerate(vals[:cycles]))
    fmt = " ".join(["%0d"] * len(outs))
    tb = f'''
module tb;
    reg clk = 0, rst = 1;
{decl}
{wires}
{tabs}
    integer k;
    par u ({conns});
    always #5 clk = ~clk;
    initial begin
{init}
        @(posedge clk); #1 rst = 0;
        for (k = 0; k < {cycles}; k = k + 1) begin
{drive}
            @(posedge clk); #1 $display("T {fmt}", {", ".join(outs)});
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
    return [tuple(int(x) for x in l.split()[1:]) for l in out.splitlines() if l.startswith("T ")]


def deltas(tr):
    return [tuple(b - a for a, b in zip(x, y)) for x, y in zip(tr, tr[1:])]


def period(ds):
    """The repeating pattern of per-cycle changes, after the start."""
    for n in range(1, len(ds) // 2):
        body = ds[n:]
        for p in range(1, 6):
            if all(body[i] == body[i % p] for i in range(len(body))):
                return body[:p]
    return None


@needs_iverilog
def test_branches_start_together_and_join_without_an_edge(tmp_path):
    a, b, c = (P.Var(n, 8, "reg") for n in "abc")
    body = [inc(c),
            P.Par("all", [[inc(a), P.Await(None), inc(a)],
                          [inc(b), P.Await(None), P.Await(None), inc(b)]]),
            inc(c, 10)]
    pat = period(deltas(trace(tmp_path, design(body, [a, b, c]))))
    # fork cycle: c, a, b; then a's second; then b's second and, in the same
    # cycle, the code after the join (c += 10); then the loop's own edge
    assert sorted(pat) == sorted([(1, 1, 1), (1, 0, 0), (0, 1, 10)])
    i = pat.index((1, 1, 1))
    assert pat[i:] + pat[:i] == [(1, 1, 1), (1, 0, 0), (0, 1, 10)]


@needs_iverilog
def test_branches_that_never_wait_take_no_cycle(tmp_path):
    a, b, c = (P.Var(n, 8, "reg") for n in "abc")
    body = [inc(c), P.Par("all", [[inc(a)], [inc(b, 2)]]), inc(c, 10)]
    pat = period(deltas(trace(tmp_path, design(body, [a, b, c]))))
    assert pat == [(1, 2, 11)]


@needs_iverilog
def test_join_waits_for_the_slower_branch(tmp_path):
    a, b, c = (P.Var(n, 8, "reg") for n in "abc")
    body = [P.Par("all", [[inc(a)], [P.Await(None), P.Await(None), inc(b)]]), inc(c)]
    pat = period(deltas(trace(tmp_path, design(body, [a, b, c]))))
    i = pat.index((1, 0, 0))
    assert pat[i:] + pat[:i] == [(1, 0, 0), (0, 0, 0), (0, 1, 1)]


@needs_iverilog
def test_variable_latency_branch(tmp_path):
    """A handshake-style branch waits until `go`; the fixed branch finishes
    first; the join follows the handshake."""
    go = P.Var("go", 1, "in")
    a, b, c = (P.Var(n, 8, "reg") for n in "abc")
    wait_go = P.Loop(body=[P.Await(None)], pre=T.not_(V(go)))
    body = [P.Par("all", [[inc(a), P.Await(None), inc(a)], [wait_go, inc(b)]]), inc(c)]
    gos = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    tr = trace(tmp_path, design(body, [a, b, c], ins=[go]), cycles=len(gos), ins={"go": gos})
    # row k: the registers after cycle k (go is the input in cycle k)
    assert tr == [
        (1, 0, 0),      # fork: a's first step; b waits for go
        (2, 0, 0),      # a's second step: a is done
        (2, 0, 0), (2, 0, 0),
        (2, 1, 1),      # go: b's step, and the join in the same cycle
        (3, 1, 1),      # the next fork (after the loop's own edge)
        (4, 1, 1), (4, 1, 1), (4, 1, 1), (4, 1, 1), (4, 1, 1),
        (4, 2, 2),      # go: b, then the join
        (5, 3, 2),      # fork with go already high: b finishes in the fork cycle
        (6, 3, 3),      # a finishes later: the join follows a
        (7, 4, 3), (8, 4, 4), (9, 5, 4), (10, 5, 5)]


def test_a_branch_writing_what_another_writes_is_rejected():
    a = P.Var("a", 8, "reg")
    d = design([P.Par("all", [[inc(a)], [P.Await(None), inc(a)]])], [a])
    with pytest.raises(LowerError, match="fork branches 0 and 1 both write a"):
        lower(d)


def test_a_branch_reading_what_another_writes_is_rejected():
    a, b = P.Var("a", 8, "reg"), P.Var("b", 8, "reg")
    d = design([P.Par("all", [[inc(a)], [P.Assign(b, V(a))]])], [a, b])
    with pytest.raises(LowerError, match="fork branch 1 reads a, which branch 0 writes"):
        lower(d)


def test_join_any_is_not_supported_yet():
    a, b = P.Var("a", 8, "reg"), P.Var("b", 8, "reg")
    d = design([P.Par("any", [[inc(a)], [inc(b)]])], [a, b])
    with pytest.raises(LowerError, match="join_any is not supported yet"):
        lower(d)


def test_dump_shows_the_fork():
    a, b = P.Var("a", 8, "reg"), P.Var("b", 8, "reg")
    text = P.dump(design([P.Par("all", [[inc(a)], [inc(b)]])], [a, b]))
    assert "fork (join all)" in text and "branch 1" in text
