"""proc.sched.random: the random engine, a soundness harness for the untimed rules.

Each seed adds edges at random legal points of untimed code. The netlist of
every seed must produce the same stream on each port as the as-written
netlist (cosim streams, not cycles): the bench drives ready/valid at random,
independent of the design, and logs each transfer."""
import shutil
import subprocess

import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import sched
from zuspec.synth.proc import term as T
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.lower import lower, optimize
from zuspec.synth.proc.sched.random import edge_points, insert_edges

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")

SEEDS = range(1, 51)


def V(v):
    return T.var(v.name, v.w)


def K(k, w):
    return T.const(k, w)


def get(rdy, valid, data, x, name):
    """A latency-insensitive get, as a front end gives it: a timed call."""
    return P.Region(timed=True, call=f"{name}.get", origin=f"{name}.get", body=[
        P.Assign(rdy, K(1, 1), nb=True), P.Await(None), P.Await(V(valid)),
        P.Assign(x, V(data)), P.Assign(rdy, K(0, 1), nb=True)])


def put(valid, data, value, ready, name):
    return P.Region(timed=True, call=f"{name}.put", origin=f"{name}.put", body=[
        P.Assign(valid, K(1, 1), nb=True), P.Assign(data, value, nb=True), P.Await(None),
        P.Await(V(ready)), P.Assign(valid, K(0, 1), nb=True)])


class Stream:
    """The ports and vars of a design with inputs ``a`` (and ``b``) and an
    output ``o``, each ready/valid with 8-bit data."""
    def __init__(self, ins=("a",)):
        self.clk, self.rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
        self.ins = {}
        for n in ins:
            self.ins[n] = (P.Var(f"{n}_valid", 1, "in"), P.Var(f"{n}_data", 8, "in"),
                           P.Var(f"{n}_rdy", 1))
        self.o_valid, self.o_data = P.Var("o_valid", 1), P.Var("o_data", 8)
        self.o_ready = P.Var("o_ready", 1, "in")
        self.regs = []

    def reg(self, name, w=8):
        v = P.Var(name, w)
        self.regs.append(v)
        return v

    def get(self, n, x):
        valid, data, rdy = self.ins[n]
        return get(rdy, valid, data, x, n)

    def put(self, value):
        return put(self.o_valid, self.o_data, value, self.o_ready, "o")

    def design(self, body, name="rs"):
        ports = [P.Port(r.name + "_o", r.w, "out", r) for _, _, r in self.ins.values()]
        ports += [P.Port("o_valid_o", 1, "out", self.o_valid),
                  P.Port("o_data_o", 8, "out", self.o_data)]
        ins = [v for vv in self.ins.values() for v in vv[:2]] + [self.o_ready]
        regs = [r for _, _, r in self.ins.values()] + [self.o_valid, self.o_data] + self.regs
        proc = P.Proc("p", [P.Loop(body=[P.Await(None, initial=True, label="top")] + body)],
                      timed=False)
        return P.Design(name, self.clk, self.rst, ports=ports,
                        vars=[self.clk, self.rst, *ins, *regs], procs=[proc])


def filt():
    """A filter: per input, an accumulator, a branch and a kept loop, then one
    output; on odd inputs a second output."""
    s = Stream()
    x, acc, t, sm, i = (s.reg(n) for n in ("x", "acc", "t", "sm", "i"))
    body = [
        s.get("a", x),
        P.Assign(acc, T.add(V(acc), V(x))),
        P.Assign(t, T.xor(V(x), V(acc))),
        P.If(T.slice_(V(x), 0, 1), [P.Assign(t, T.add(V(t), K(3, 8)))],
             [P.Assign(t, T.sub(V(t), K(1, 8)))]),
        P.Assign(sm, K(0, 8)), P.Assign(i, K(0, 8)),
        P.Loop(body=[P.Assign(sm, T.add(V(sm), T.lshr(V(t), V(i)))),
                     P.Assign(i, T.add(V(i), K(1, 8)))],
               pre=T.ult(V(i), K(4, 8)), trip=4),
        s.put(T.xor(V(sm), V(acc))),
        P.If(T.slice_(V(x), 0, 1), [P.Assign(t, T.add(V(t), V(sm))), s.put(V(t))]),
    ]
    return s.design(body, "filt")


def merge():
    """Two inputs merged: the sum and, when it overflows, the carry."""
    s = Stream(("a", "b"))
    x, y, z = s.reg("x"), s.reg("y"), s.reg("z", 9)
    body = [
        s.get("a", x),
        s.get("b", y),
        P.Assign(z, T.add(T.zext(V(x), 9), T.zext(V(y), 9))),
        s.put(T.slice_(V(z), 0, 8)),
        P.If(T.slice_(V(z), 8, 1), [s.put(K(0xC1, 8))]),
    ]
    return s.design(body, "merge")


def stream(tmp_path, d, outs=40, cycles=3000, seed=7, o_ready_always=False):
    """The transfers on each port: {port: [data...]}, with the bench's
    ready/valid random and independent of the design."""
    nl = optimize(lower(d))
    ins = sorted({v.name[:-6] for v in d.vars if v.kind == "in" and v.name.endswith("_valid")})
    lines = ["module tb;", "  reg clk = 0, rst = 1;", "  reg o_ready = 0;",
             "  wire o_valid; wire [7:0] o_data;", f"  integer n_o = 0, c, sd = {seed};"]
    conns = [".clk(clk)", ".rst(rst)", ".o_ready(o_ready)", ".o_valid_o(o_valid)",
             ".o_data_o(o_data)"]
    for k, n in enumerate(ins):
        lines += [f"  reg {n}_valid = 0; reg [7:0] {n}_data = 0; wire {n}_rdy;",
                  f"  integer n_{n} = 0;"]
        conns += [f".{n}_valid({n}_valid)", f".{n}_data({n}_data)", f".{n}_rdy_o({n}_rdy)"]
    lines.append(f"  {d.name} u ({', '.join(conns)});")
    lines.append("  always #5 clk = ~clk;")
    lines.append("  always @(posedge clk) if (!rst) begin")
    for n in ins:
        lines.append(f"    if ({n}_valid && {n}_rdy) begin $display(\"{n} %0d\", {n}_data); "
                     f"n_{n} = n_{n} + 1; end")
    lines.append("    if (o_valid && o_ready) begin $display(\"o %0d\", o_data); "
                 "n_o = n_o + 1; end")
    lines.append("  end")
    lines.append("  initial begin")
    lines.append("    repeat (2) @(posedge clk); #1 rst = 0;")
    lines.append(f"    for (c = 0; c < {cycles} && n_o < {outs}; c = c + 1) begin")
    for k, n in enumerate(ins):
        # data is the transfer count's hash: the stream doesn't depend on timing
        lines.append(f"      {n}_valid = ($unsigned($random(sd)) % 3) != 0; "
                     f"{n}_data = (n_{n} * {37 + 64 * k} + {11 + k}) % 256;")
    lines.append("      o_ready = 1;" if o_ready_always else
                 "      o_ready = ($unsigned($random(sd)) % 3) != 0;")
    lines.append("      @(posedge clk); #1;")
    lines.append("    end")
    lines.append("    $finish;")
    lines.append("  end")
    lines.append("endmodule")
    (tmp_path / "dut.v").write_text(emit_verilog(nl))
    (tmp_path / "tb.v").write_text("\n".join(lines) + "\n")
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp_path / "sim"), str(tmp_path / "tb.v"),
                    str(tmp_path / "dut.v")], check=True, capture_output=True)
    out = subprocess.run(["vvp", "-n", str(tmp_path / "sim")], capture_output=True, text=True,
                         check=True).stdout
    res = {}
    for l in out.splitlines():
        p, _, v = l.partition(" ")
        if v.isdigit():
            res.setdefault(p, []).append(int(v))
    return res


def cut(res, outs=40):
    """The output stream (the inputs' are fixed by the bench)."""
    return res.get("o", [])[:outs]


@pytest.mark.parametrize("make", [filt, merge])
@needs_iverilog
def test_seeds_match_as_written(tmp_path, make):
    d = make()
    ref = stream(tmp_path, sched.schedule(d))
    assert len(ref["o"]) >= 40
    edges = 0
    for seed in SEEDS:
        s = sched.schedule(d, f"random:{seed}")
        assert s.scheduled == f"random:{seed}"
        edges += P.dump(s).count(f"random{seed}_")
        got = stream(tmp_path, s)
        assert cut(got) == cut(ref), f"seed {seed}"
    assert edges > 2 * len(SEEDS)          # the seeds did add edges


def test_points_are_untimed_code_only():
    d = filt()
    pts = edge_points(d)
    assert pts
    for pi, path, pos in pts:
        assert pi == 0
        assert path[:4] != (0, "body", 1, "body")      # never inside the get (a timed call)
        assert path[:4] != (0, "body", 7, "body")      # nor the kept loop (unrolled first)
        assert path[:4] != (0, "body", 8, "body")      # nor the put
    # a timed process has none
    t = filt()
    t.procs[0].timed = True
    assert edge_points(t) == []


def test_forced_edge_in_timed_code_is_refused():
    d = filt()
    inside_get = (0, (0, "body", 1, "body"), 2)       # between the get's two awaits
    with pytest.raises(ValueError, match="no edge may go at p 0/body/1/body @2"):
        insert_edges(d, {inside_get: 1})
    ok = edge_points(d)[0]
    assert "await edge" in P.dump(insert_edges(d, {ok: 1}))


def test_pending_nonblocking_write_blocks_a_point():
    """``x <= 1`` then a read of x in untimed code, same cycle: an edge
    between them would show the read the new value."""
    s = Stream()
    x, y = s.reg("x"), s.reg("y")
    d = s.design([s.get("a", y), P.Assign(x, V(y), nb=True), P.Assign(y, T.add(V(x), K(1, 8))),
                  s.put(V(y))])
    pts = {(path, pos) for _, path, pos in edge_points(d)}
    top = (0, "body")
    assert (top, 2) in pts            # before the nonblocking write
    assert (top, 3) not in pts        # between it and the read
    assert (top, 4) not in pts


def test_pending_nonblocking_write_blocks_a_point_before_a_put():
    """``x <= y`` then ``put(x)``: the put reads its data in the cycle it is
    entered, so an edge between them would put the new x (fuzz seed 82)."""
    s = Stream()
    x, y = s.reg("x"), s.reg("y")
    d = s.design([s.get("a", y), P.Assign(x, V(y), nb=True), s.put(V(x))])
    pts = {(path, pos) for _, path, pos in edge_points(d)}
    top = (0, "body")
    assert (top, 2) in pts            # before the nonblocking write
    assert (top, 3) not in pts        # between it and the put

def test_options():
    d = filt()
    with pytest.raises(ValueError, match="unknown options"):
        sched.schedule(d, "random:seed=1,ii=2")
    assert sched.parse_spec("random:5") == ("random", {"seed": "5"})
    assert sched.parse_spec("random:seed=5,n=3") == ("random", {"seed": "5", "n": "3"})
    a = P.dump(sched.schedule(d, "random:seed=4,n=20"))
    b = P.dump(sched.schedule(d, "random:seed=4,n=20"))
    assert a == b                     # deterministic per seed
    assert a.count("await edge") > P.dump(sched.schedule(d)).count("await edge")


@needs_iverilog
def test_bench_catches_an_illegal_edge(tmp_path):
    """The harness has teeth: an edge inside the get, between seeing valid
    and reading data, reads the next item and changes the stream."""
    d = filt()
    ref = stream(tmp_path, sched.schedule(d))
    get_body = d.procs[0].body[0].body[1].body
    get_body.insert(3, P.Await(None))
    got = stream(tmp_path, sched.schedule(d))
    assert cut(got) != cut(ref)


def test_no_edge_before_the_start():
    """The process starts at its initial await: no point on the way in (an
    emitted class would first block there), nor before the forever loop."""
    d = filt()
    d.procs[0].body.insert(0, P.Assign(d.procs[0].body[0].body[2].var, K(0, 8)))
    pts = {(path, pos) for _, path, pos in edge_points(d)}
    assert all(path[:2] == (1, "body") for path, _ in pts)
    assert ((1, "body"), 0) not in pts            # before the initial await
    assert ((1, "body"), 1) in pts                # after it


def test_inserted_edge_runs_the_edge_update():
    # an engine's edge does what a written one does: the process's crossing
    # update (a get port's queue load) right after it. Without it a get
    # port's ready (= queue empty) took an item that no state loaded.
    d = filt()
    q = P.Var("upd_q", 1)
    d.vars.append(q)
    d.procs[0].edge_update = [P.If(T.ONE, [P.Assign(q, T.ONE)])]
    pt = edge_points(d)[0]
    out = insert_edges(d, {pt: 2})

    def after_edges(ss):
        n = 0
        for i, s in enumerate(ss):
            if isinstance(s, P.Await) and s.label.startswith("edge_"):
                nx = ss[i + 1]
                assert isinstance(nx, P.If) and nx.then[0].var is q
                assert nx is not d.procs[0].edge_update[0]
                n += 1
            for k in ("then", "orelse", "body"):
                n += after_edges(getattr(s, k, None) or [])
        return n
    assert after_edges(out.procs[0].body) == 2
