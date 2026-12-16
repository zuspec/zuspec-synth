"""proc.pipeline: a fw_ii stream loop pipelined (C1).

The design is the shape a front end gives a get/compute/put run(): a 1-deep
queue on each side, whose per-cycle code follows every await. The pipelined
netlist must give the same output stream as the as-written one (cosim with
random valid/ready, test_proc_sched_random.stream), and take one item a cycle
when the output is always ready."""
import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import sched
from zuspec.synth.proc import term as T
from zuspec.synth.proc.pipeline import PipelineError, pipeline_loops

from test_proc_sched_random import K, V, needs_iverilog, stream


def qdesign(compute, ii=1, latency=None, rounds=0):
    """forever { get(x); y = compute(x) [; rounds of y = y*3 + x]; put(y) }."""
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    a_valid, a_data, o_ready = P.Var("a_valid", 1, "in"), P.Var("a_data", 8, "in"), \
        P.Var("o_ready", 1, "in")
    a_qv, a_qd, o_qv, o_qd = P.Var("a_qv", 1), P.Var("a_qd", 8), P.Var("o_qv", 1), \
        P.Var("o_qd", 8)
    a_rdy, o_valid, o_data = P.Var("a_rdy", 1, "net"), P.Var("o_valid", 1, "net"), \
        P.Var("o_data", 8, "net")
    x, y, i = P.Var("x", 8), P.Var("y", 8), P.Var("i", 8)

    def snoop():
        return [P.If(T.land(V(a_valid), T.lnot(V(a_qv))),
                     [P.Assign(a_qv, K(1, 1)), P.Assign(a_qd, V(a_data))]),
                P.If(T.land(V(o_qv), V(o_ready)), [P.Assign(o_qv, K(0, 1))])]
    ops = [P.Assign(x, V(a_qd)), P.Assign(a_qv, K(0, 1))] + compute(x, y)
    if rounds:
        ops += [P.Assign(i, K(0, 8)),
                P.Loop(body=[P.Assign(y, T.add(T.mul(V(y), K(3, 8)), T.xor(V(x), V(i)))),
                             P.Assign(i, T.add(V(i), K(1, 8)))],
                       pre=T.ult(V(i), K(rounds, 8)), trip=rounds)]
    ops += [P.Assign(o_qv, K(1, 1)), P.Assign(o_qd, V(y))]
    attrs = {"fw_ii": ii}
    if latency is not None:
        attrs["fw_latency"] = latency
    loop = P.Loop(attrs=attrs, body=[
        P.Loop(pre=T.lnot(V(a_qv)), body=[P.Await(None)] + snoop()),
        *ops,
        P.Loop(post=V(o_qv), body=[P.Await(None)] + snoop())])
    body = [P.Await(None, initial=True)] + snoop() + [loop]
    ports = [P.Port("a_rdy_o", 1, "out", a_rdy), P.Port("o_valid_o", 1, "out", o_valid),
             P.Port("o_data_o", 8, "out", o_data)]
    return P.Design("pl", clk, rst, ports=ports,
                    vars=[clk, rst, a_valid, a_data, o_ready, a_qv, a_qd, o_qv, o_qd,
                          a_rdy, o_valid, o_data, x, y, i],
                    assigns=[P.Assign(a_rdy, T.lnot(V(a_qv))), P.Assign(o_valid, V(o_qv)),
                             P.Assign(o_data, V(o_qd))],
                    procs=[P.Proc("p", body)])


def chain(x, y):
    """y from x through four dependent steps."""
    return [P.Assign(y, T.add(V(x), K(5, 8))),
            P.Assign(y, T.xor(V(y), T.shl(V(x), K(1, 8)))),
            P.Assign(y, T.add(V(y), V(x))),
            P.Assign(y, T.sub(V(y), K(9, 8)))]


def _strip(d):
    """The same design without the fw_ii attribute (the as-written reference)."""
    import copy
    d = copy.deepcopy(d)
    d.procs[0].body[-1].attrs = {}
    return d


@pytest.mark.parametrize("ii,latency", [(1, 1), (1, 3), (2, 1), (2, 3), (1, 0)])
def test_stages_and_registers(ii, latency):
    rep = []
    d = pipeline_loops(qdesign(chain, ii, latency), report=rep)
    (st,) = rep
    assert st.depth == latency + 1 and st.ii == ii
    assert st.stage[0] == 0 and st.stage[1] == 0          # the get's ops
    assert st.stage[-1] == latency and st.stage[-2] == latency   # the put's
    assert all(a <= b for a, b in zip(st.stage, st.stage[1:]))   # a chain: in order
    loop = d.procs[0].body[-1]
    assert loop.attrs["fw_pipelined"] == latency + 1
    assert sum(isinstance(s, P.Await) for s in loop.body) == 1   # one pass, one cycle
    names = {v.name for v in d.vars}
    assert {f"p_pl{k}_v" for k in range(1, latency + 1)} <= names
    assert ("p_pl_c" in names) == (ii > 1)


def test_rejects_carried_value():
    def acc(x, y):            # y += x: y is carried to the next pass
        return [P.Assign(y, T.add(V(y), V(x)))]
    with pytest.raises(PipelineError, match="carried to the next pass"):
        pipeline_loops(qdesign(acc, 1, 1))


def test_rejects_a_wait_inside():
    d = qdesign(chain, 1, 1)
    d.procs[0].body[-1].body.insert(2, P.Await(None))
    with pytest.raises(PipelineError, match="only assignments"):
        pipeline_loops(d)


def test_no_fw_ii_is_unchanged():
    d = _strip(qdesign(chain))
    assert pipeline_loops(d) is d


@needs_iverilog
@pytest.mark.parametrize("ii,latency,rounds", [(1, 1, 0), (1, 3, 0), (2, 1, 0), (2, 3, 0),
                                               (1, 3, 4)])
def test_cosim_matches_as_written(tmp_path, ii, latency, rounds):
    d = qdesign(chain, ii, latency, rounds)
    ref = stream(tmp_path, sched.schedule(_strip(d)), outs=60, cycles=4000)
    assert len(ref["o"]) >= 60
    got = stream(tmp_path, sched.schedule(pipeline_loops(d)), outs=60, cycles=4000)
    assert got["o"][:60] == ref["o"][:60]
    assert got["a"][:60] == ref["a"][:60]


T8, S1 = P.Var("t", 8), P.Var("s", 1)


def rotations(x, y):
    """t = x*3 rotated four times, left or right by x[0]; y the sum of each
    value (each stage reads the rotated t: a permutation chain, C3.3)."""
    t, s = T8, S1

    def rot(v, n):
        return T.concat(T.slice_(v, 0, 8 - n), T.slice_(v, 8 - n, n))
    ops = [P.Assign(s, T.slice_(V(x), 0, 1)), P.Assign(t, T.mul(V(x), K(3, 8))),
           P.Assign(y, K(0, 8))]
    for _ in range(4):
        ops += [P.Assign(t, T.ite(V(s), rot(V(t), 1), rot(V(t), 7))),
                P.Assign(y, T.add(V(y), V(t)))]
    return ops


def _rdesign():
    d = qdesign(rotations, 1)
    d.vars += [T8, S1]
    return d


def test_permutation_chain_carries_its_source():
    rep = []
    d = pipeline_loops(_rdesign(), period=3, report=rep)   # unit delays: 3 stages
    (st,) = rep
    assert len(st.live) == 2
    # past the snapshot the stages carry t's source, not each rotated t
    assert "t__src" in st.live[-1] and "t" not in st.live[-1]
    assert any(v.name == "t__src" for v in d.vars)


def test_fold_permutations_keeps_values():
    import random
    from zuspec.synth.proc.permfold import fold_permutations
    x, y = P.Var("x", 8), P.Var("y", 8)
    ops = rotations(x, y)
    new = []
    out, _ = fold_permutations(ops, lambda n, w: new.append(P.Var(n, w)) or new[-1])
    assert [v.name for v in new] == ["t__src"]
    assert sum(a.var.name == "t__src" for a in out) == 1

    def run(stmts, xv):
        env = {"x": (xv, 8)}
        for a in stmts:
            r = T.substitute(a.value, {T.var(n, w): K(v, w) for n, (v, w) in env.items()})
            assert r.is_const
            env[a.var.name] = (r.val, a.var.w)
        return env["y"], env["t"]
    for xv in random.Random(1).sample(range(256), 40):
        assert run(out, xv) == run(ops, xv)


@needs_iverilog
@pytest.mark.parametrize("period", [2, 3, 5])
def test_permutation_chain_cosim(tmp_path, period):
    d = _rdesign()
    ref = stream(tmp_path, sched.schedule(_strip(d)), outs=40, cycles=3000)
    assert len(ref["o"]) >= 40
    got = stream(tmp_path, sched.schedule(pipeline_loops(d, period=period)), outs=40,
                 cycles=3000)
    assert got["o"][:40] == ref["o"][:40]


def ddesign(compute, ii=1, latency=None, fw_in=None, fw_out=None, fw_stall=None):
    """qdesign as from_core gives DES: the get has no queue (a ready reg w,
    ``w = 1; do await while (!a_valid); x = a_data; w = 0``) and the put's
    data is a net on y, observed only at the put's await."""
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    a_valid, a_data, o_ready = P.Var("a_valid", 1, "in"), P.Var("a_data", 8, "in"), \
        P.Var("o_ready", 1, "in")
    w, o_qv = P.Var("w", 1), P.Var("o_qv", 1)
    a_rdy, o_valid, o_data = P.Var("a_rdy", 1, "net"), P.Var("o_valid", 1, "net"), \
        P.Var("o_data", 8, "net")
    o_data.attrs["fw_observed_at_awaits"] = True
    x, y = P.Var("x", 8), P.Var("y", 8)

    def snoop():
        return [P.If(T.land(V(o_qv), V(o_ready)), [P.Assign(o_qv, K(0, 1))])]
    attrs = {"fw_ii": ii}
    if latency is not None:
        attrs["fw_latency"] = latency
    if fw_in is not None:
        attrs["fw_in"] = fw_in
    if fw_out is not None:
        attrs["fw_out"] = fw_out
    if fw_stall is not None:
        attrs["fw_stall"] = fw_stall
    loop = P.Loop(attrs=attrs, body=[
        P.Assign(w, K(1, 1)),
        P.Loop(post=T.lnot(V(a_valid)), body=[P.Await(None)] + snoop()),
        P.Assign(x, V(a_data)), P.Assign(w, K(0, 1)),
        *compute(x, y),
        P.Assign(o_qv, K(1, 1)),
        P.Loop(post=V(o_qv), body=[P.Await(None, observe=[V(y)])] + snoop())])
    body = [P.Await(None, initial=True)] + snoop() + [loop]
    ports = [P.Port("a_rdy_o", 1, "out", a_rdy), P.Port("o_valid_o", 1, "out", o_valid),
             P.Port("o_data_o", 8, "out", o_data)]
    return P.Design("pl", clk, rst, ports=ports,
                    vars=[clk, rst, a_valid, a_data, o_ready, w, o_qv, a_rdy, o_valid,
                          o_data, x, y],
                    assigns=[P.Assign(a_rdy, V(w)), P.Assign(o_valid, V(o_qv)),
                             P.Assign(o_data, V(y))],
                    procs=[P.Proc("p", body)])


def test_direct_get_is_buffered():
    rep = []
    d = pipeline_loops(ddesign(chain, 1, 2), report=rep)
    (st,) = rep
    assert st.depth == 3
    names = {v.name for v in d.vars}
    assert {"p_pl_qv", "p_pl_q_a_data"} <= names
    (aw,) = [s for s in d.procs[0].body[-1].body if isinstance(s, P.Await)]
    assert [str(o) for o in aw.observe] == [str(V(d.var("y")))]


def test_skid_input_buffer():
    d = pipeline_loops(ddesign(chain, 1, 2, "skid"))
    names = {v.name for v in d.vars}
    assert {"p_pl_qv", "p_pl_qv1", "p_pl_q_a_data", "p_pl_q1_a_data"} <= names
    # the fill comes after the stages, before the one await
    body = d.procs[0].body[-1].body
    k = next(i for i, s in enumerate(body) if isinstance(s, P.Await))
    assert isinstance(body[k - 1], P.Assign) and body[k - 1].var.name == "w"
    with pytest.raises(PipelineError, match="fw_in='flop'"):
        pipeline_loops(ddesign(chain, 1, 2, "flop"))
    with pytest.raises(PipelineError, match="only for a get with no queue"):
        d = qdesign(chain, 1, 2)
        d.procs[0].body[-1].attrs["fw_in"] = "skid"
        pipeline_loops(d)


def test_skid_output_buffer():
    d = pipeline_loops(ddesign(chain, 1, 2, fw_out="skid"))
    names = {v.name for v in d.vars}
    assert {"p_pl_ov1", "p_pl_o1_y", "p_pl_w_y"} <= names
    # the enable reads only the skid entry's flag, not the put's ready
    body = d.procs[0].body[-1].body
    (en,) = [s for s in body if isinstance(s, P.Assign) and s.var.name == "p_pl_en"]
    assert str(en.value) == str(T.lnot(V(d.var("p_pl_ov1"))))
    with pytest.raises(PipelineError, match="fw_out='x'"):
        pipeline_loops(ddesign(chain, 1, 2, fw_out="x"))


def test_valid_stall_per_stage_enables():
    d = pipeline_loops(ddesign(chain, 1, 2, fw_stall="valid"))
    body = d.procs[0].body[-1].body
    ens = {s.var.name: s for s in body if isinstance(s, P.Assign) and "_pl_en" in s.var.name}
    assert set(ens) == {"p_pl_en", "p_pl_en0", "p_pl_en1"}
    # a stage moves when the next is empty or moves
    assert str(ens["p_pl_en1"].value) == str(T.lor(T.lnot(V(d.var("p_pl2_v"))),
                                                    V(d.var("p_pl_en"))))
    assert str(ens["p_pl_en0"].value) == str(T.lor(T.lnot(V(d.var("p_pl1_v"))),
                                                    V(d.var("p_pl_en1"))))
    # each stage under its own enable
    conds = [str(s.cond) for s in body if isinstance(s, P.If)]
    assert all(str(V(d.var(e))) in conds for e in ens)
    with pytest.raises(PipelineError, match="fw_stall='x'"):
        pipeline_loops(ddesign(chain, 1, 2, fw_stall="x"))


def test_skid_stall_cuts_the_enable_chain():
    d = pipeline_loops(ddesign(chain, 1, 3, fw_stall="skid:1"))
    body = d.procs[0].body[-1].body
    ens = {s.var.name: s for s in body if isinstance(s, P.Assign) and "_pl_en" in s.var.name}
    assert set(ens) == {"p_pl_en", "p_pl_en0", "p_pl_en1", "p_pl_en2"}
    # at the skid the enable is the second entry's flag, a register
    assert str(ens["p_pl_en1"].value) == str(T.lnot(V(d.var("p_pl2_sv"))))
    assert str(ens["p_pl_en0"].value) == str(T.lor(T.lnot(V(d.var("p_pl1_v"))),
                                                    V(d.var("p_pl_en1"))))
    assert str(ens["p_pl_en2"].value) == str(T.lor(T.lnot(V(d.var("p_pl3_v"))),
                                                    V(d.var("p_pl_en"))))
    assert any(v.name.startswith("p_pl2_s_") for v in d.vars)
    for bad in ("skid:3", "skid:", "skid:a", "skid:-1"):
        with pytest.raises(PipelineError, match="fw_stall="):
            pipeline_loops(ddesign(chain, 1, 3, fw_stall=bad))


def test_auto_policy_is_skid_skid_global():
    def auto(d):
        d.procs[0].body[-1].attrs["fw_policy"] = "auto"
        return pipeline_loops(d)

    got, want = auto(ddesign(chain, 1, 2)), pipeline_loops(ddesign(chain, 1, 2, "skid", "skid"))
    assert str(got.procs[0].body[-1].body) == str(want.procs[0].body[-1].body)
    assert [v.name for v in got.vars] == [v.name for v in want.vars]
    attrs = got.procs[0].body[-1].attrs
    assert (attrs["fw_in"], attrs["fw_out"], attrs["fw_stall"]) == ("skid", "skid", "global")
    # a get with a queue has no input skid: auto falls back to bypass there
    q = auto(qdesign(chain, 1, 2)).procs[0].body[-1].attrs
    assert q["fw_in"] == "bypass"
    with pytest.raises(PipelineError, match="fw_policy=auto with fw_stall"):
        auto(ddesign(chain, 1, 2, fw_stall="valid"))
    with pytest.raises(PipelineError, match="fw_policy='x'"):
        d = ddesign(chain, 1, 2)
        d.procs[0].body[-1].attrs["fw_policy"] = "x"
        pipeline_loops(d)


def _static(d):
    d.procs[0].body[-1].attrs["fw_static"] = 1
    return d


def test_none_stall_has_no_enable():
    d = pipeline_loops(_static(ddesign(chain, 1, 2, fw_stall="none")))
    names = {v.name for v in d.vars}
    assert not any("_pl_en" in n for n in names)
    assert {"p_pl1_v", "p_pl2_v"} <= names
    # the stages are straight in the loop body, under no enable
    body = d.procs[0].body[-1].body
    assert not any(isinstance(s, P.If) and "_pl_en" in str(s.cond) for s in body)
    # fewer registers than the global enable (the enable and its logic go)
    g = pipeline_loops(ddesign(chain, 1, 2))
    assert len(d.vars) < len(g.vars)
    with pytest.raises(PipelineError, match="fw_static=1"):
        pipeline_loops(ddesign(chain, 1, 2, fw_stall="none"))
    with pytest.raises(PipelineError, match="fw_out=skid"):
        pipeline_loops(_static(ddesign(chain, 1, 2, fw_out="skid", fw_stall="none")))


def _depth(d, n):
    d.procs[0].body[-1].attrs["fw_credit_depth"] = n
    return d


def test_credit_stall_has_no_enable_and_a_fifo():
    d = pipeline_loops(ddesign(chain, 1, 2, fw_stall="credit"))
    names = {v.name for v in d.vars}
    assert not any("_pl_en" in n for n in names)
    assert {"p_pl_used", "p_pl_fc", "p_pl1_v", "p_pl2_v"} <= names
    # L + 1 = 3 FIFO entries by default; fw_credit_depth sets it
    assert {n.split("_")[2] for n in names if n.startswith("p_pl_f") and n[6].isdigit()} \
        == {"f0", "f1", "f2"}
    d1 = pipeline_loops(_depth(ddesign(chain, 1, 2, fw_stall="credit"), 1))
    assert not any(v.name.startswith("p_pl_f1_") for v in d1.vars)
    body = d.procs[0].body[-1].body
    assert not any(isinstance(s, P.If) and "_pl_en" in str(s.cond) for s in body)
    with pytest.raises(PipelineError, match="fw_out=skid"):
        pipeline_loops(ddesign(chain, 1, 2, fw_out="skid", fw_stall="credit"))
    with pytest.raises(PipelineError, match="fw_credit_depth"):
        pipeline_loops(_depth(ddesign(chain, 1, 2, fw_stall="credit"), 0))


@needs_iverilog
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("ii,latency", [(1, 0), (1, 3), (2, 2)])
def test_credit_shallow_fifo_cosim(tmp_path, ii, latency, depth):
    # fewer credits than stages: slower, never wrong
    d = _depth(ddesign(chain, ii, latency, None, None, "credit"), depth)
    ref = stream(tmp_path, sched.schedule(_strip(d)), outs=60, cycles=4000)
    got = stream(tmp_path, sched.schedule(pipeline_loops(d)), outs=60, cycles=4000)
    assert got["o"][:60] == ref["o"][:60]
    assert got["a"][:60] == ref["a"][:60]


@needs_iverilog
@pytest.mark.parametrize("fw_in", [None, "skid"])
@pytest.mark.parametrize("ii,latency", [(1, 0), (1, 2), (1, 3), (2, 1), (2, 3)])
def test_none_stall_cosim_with_ready_consumer(tmp_path, ii, latency, fw_in):
    # random input valid, output always ready: the same stream as written
    d = ddesign(chain, ii, latency, fw_in, None, "none")
    ref = stream(tmp_path, sched.schedule(_strip(d)), outs=60, cycles=4000,
                 o_ready_always=True)
    assert len(ref["o"]) >= 60
    got = stream(tmp_path, sched.schedule(pipeline_loops(_static(d))), outs=60,
                 cycles=4000, o_ready_always=True)
    assert got["o"][:60] == ref["o"][:60]
    assert got["a"][:60] == ref["a"][:60]


@needs_iverilog
@pytest.mark.parametrize("ii", [1, 2])
def test_none_stall_rate_and_latency_match_global(tmp_path, ii):
    # with nothing blocking, none moves exactly as the global enable does
    n = 40
    g = _rate(tmp_path, ddesign(chain, ii, 3), n)
    z = _rate(tmp_path, _static(ddesign(chain, ii, 3, fw_stall="none")), n)
    assert z == g, (z, g)


_POLICIES = [(None, None, None), ("skid", None, None), (None, "skid", None),
             ("skid", "skid", None), (None, None, "valid"), ("skid", "skid", "valid"),
             (None, None, "skid:0"), ("skid", "skid", "skid:1"), (None, "skid", "skid:0/2"),
             (None, None, "credit"), ("skid", None, "credit")]


def _skid_fits(fw_stall, latency):
    ks = fw_stall[5:].split("/") if fw_stall and fw_stall.startswith("skid:") else []
    return all(int(k) < latency for k in ks)


@needs_iverilog
@pytest.mark.parametrize("fw_in,fw_out,fw_stall", _POLICIES)
@pytest.mark.parametrize("ii,latency", [(1, 0), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (2, 3)])
def test_direct_get_cosim_matches_as_written(tmp_path, ii, latency, fw_in, fw_out, fw_stall):
    if not _skid_fits(fw_stall, latency):
        pytest.skip("skid boundary past the last stage")
    d = ddesign(chain, ii, latency, fw_in, fw_out, fw_stall)
    ref = stream(tmp_path, sched.schedule(_strip(d)), outs=60, cycles=4000)
    assert len(ref["o"]) >= 60
    got = stream(tmp_path, sched.schedule(pipeline_loops(d)), outs=60, cycles=4000)
    assert got["o"][:60] == ref["o"][:60]
    assert got["a"][:60] == ref["a"][:60]


def _rate(tmp_path, d, n=40):
    """Cycles from reset to the n-th output, input always valid and output
    always ready."""
    import subprocess
    from zuspec.synth.proc.emit import emit_verilog
    from zuspec.synth.proc.lower import lower, optimize
    nl = optimize(lower(sched.schedule(pipeline_loops(d))))
    tb = f"""module tb;
  reg clk = 0, rst = 1; wire a_rdy, o_valid; wire [7:0] o_data;
  integer n = 0, c = 0;
  pl u (.clk(clk), .rst(rst), .a_valid(1'b1), .a_data(8'd7), .o_ready(1'b1),
        .a_rdy_o(a_rdy), .o_valid_o(o_valid), .o_data_o(o_data));
  always #5 clk = ~clk;
  always @(posedge clk) if (!rst) begin c = c + 1; if (o_valid) n = n + 1;
    if (n == {n}) begin $display("cycles %0d", c); $finish; end end
  initial begin repeat (2) @(posedge clk); #1 rst = 0; repeat (5000) @(posedge clk);
    $display("cycles -1"); $finish; end
endmodule
"""
    (tmp_path / "dut.v").write_text(emit_verilog(nl))
    (tmp_path / "tb.v").write_text(tb)
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp_path / "sim"), str(tmp_path / "tb.v"),
                    str(tmp_path / "dut.v")], check=True, capture_output=True)
    out = subprocess.run(["vvp", "-n", str(tmp_path / "sim")], capture_output=True, text=True,
                         check=True).stdout
    return int(out.split("cycles ")[-1].split()[0])


@needs_iverilog
@pytest.mark.parametrize("ii", [1, 2])
def test_rate_one_item_per_ii_cycles(tmp_path, ii):
    n = 40
    ref = _rate(tmp_path, _strip(qdesign(chain, ii, 3)), n)
    got = _rate(tmp_path, qdesign(chain, ii, 3), n)
    # as written: the body is one cycle, an item a cycle (in one long path);
    # pipelined: the same rate at ii 1 after the 3-cycle fill, half at ii 2
    assert ref <= n + 2, ref
    assert ii * n - 2 <= got <= ii * n + 3 + 2, (got, ref)


@needs_iverilog
@pytest.mark.parametrize("fw_in,fw_out,fw_stall", _POLICIES)
@pytest.mark.parametrize("ii", [1, 2])
def test_direct_get_rate(tmp_path, ii, fw_in, fw_out, fw_stall):
    # the DES form, 4 stages: one item per ii cycles after the fill
    n = 40
    got = _rate(tmp_path, ddesign(chain, ii, 3, fw_in, fw_out, fw_stall), n)
    # a skid buffer adds a cycle of latency (the item is registered before
    # stage 0), not of rate
    extra = 1 if fw_in == "skid" else 0
    assert ii * n - 2 <= got <= ii * n + 3 + 2 + extra, got


# ------------------------------------------- static-island wrapper (9.3c2)

def _tagged(d):
    """ddesign with from_core's endpoint tags: get a, put o."""
    tags = {"a_valid": ("a", "get", "valid"), "a_data": ("a", "get", "data"),
            "w": ("a", "get", "ready"), "o_ready": ("o", "put", "ready"),
            "o_qv": ("o", "put", "valid"), "y": ("o", "put", "data")}
    for v in d.vars:
        if v.name in tags:
            e, dr, role = tags[v.name]
            v.attrs["fw_fact_endpoint"] = (e, dr, "pin", role)
    return d


@pytest.mark.parametrize("hold", [False, True])
def test_mark_static_from_the_classifier(hold):
    from zuspec.synth.proc.handshake import channel_graph, loop_put_endpoints, mark_static, \
        side_facts
    from test_proc_handshake import _gside
    d = _tagged(ddesign(chain, 1, 2))
    assert loop_put_endpoints(d, d.procs[0].body[-1]) == ["o"]
    # consumer c always takes o (hold=False), or only while a state var allows
    c = _gside("c", ["o"], [], guard_extra="hold" if hold else None)
    g = channel_graph({"o": (("pl", side_facts(d, "o")), ("c", side_facts(c, "o")))})
    assert g["o"].ready_static is (not hold)
    marked = mark_static(d, {"o": g["o"]}, stall="none")
    loop = d.procs[0].body[-1]
    if hold:
        assert marked == [] and "fw_static" not in loop.attrs and "fw_stall" not in loop.attrs
        with pytest.raises(PipelineError, match="fw_static=1"):
            pipeline_loops(_with(d, fw_stall="none"))
    else:
        assert marked == ["p"] and loop.attrs["fw_static"] == 1
        assert loop.attrs["fw_stall"] == "none"
        out = pipeline_loops(d)
        assert not any("_pl_en" in v.name for v in out.vars)


def test_mark_static_leaves_untagged_and_unbound_puts():
    from zuspec.synth.proc.handshake import mark_static
    d = ddesign(chain, 1, 2)                        # no tags: put endpoint unknown
    assert mark_static(d, {"o": True}) == [] and "fw_static" not in d.procs[0].body[-1].attrs
    d = _tagged(ddesign(chain, 1, 2, fw_stall="credit"))
    assert mark_static(d, {}) == []                 # put outside the design: no label
    assert mark_static(d, {"o": True}, stall="none") == ["p"]
    assert d.procs[0].body[-1].attrs["fw_stall"] == "credit"     # caller's choice kept


def _with(d, **attrs):
    d.procs[0].body[-1].attrs.update(attrs)
    return d


def _wrapped(d, outer=True):
    """*d* with the get's and the put's wait loops each in a timed region, as the
    front end gives them (fw-des run(), batch 9.3d)."""
    import copy
    d = copy.deepcopy(d)
    loop = d.procs[0].body[-1]
    loop.body[0] = P.Region(True, [loop.body[0]], origin="get")
    loop.body[-1] = P.Region(True, [loop.body[-1]], origin="put")
    if outer:
        d.procs[0].body[-1] = P.Region(True, [loop], origin="run")
    return d


@pytest.mark.parametrize("outer", [True, False])
def test_timed_regions_are_unwrapped(outer):
    d = qdesign(chain, 1, 3)
    rep, rep_w = [], []
    a = pipeline_loops(d, report=rep)
    b = pipeline_loops(_wrapped(d, outer), report=rep_w)
    assert rep_w[0].stage == rep[0].stage and rep_w[0].depth == rep[0].depth
    assert b.procs[0].body[-1].attrs["fw_pipelined"] == 4
    assert {v.name for v in b.vars} == {v.name for v in a.vars}


def test_untimed_regions_are_kept():
    d = _wrapped(qdesign(chain))
    d.procs[0].body[-1].timed = False            # untimed: the pipeliner does not look inside
    assert pipeline_loops(d) is d


@needs_iverilog
def test_cosim_wrapped_matches_as_written(tmp_path):
    d = qdesign(chain, 1, 3)
    ref = stream(tmp_path, sched.schedule(_strip(d)), outs=60, cycles=4000)
    got = stream(tmp_path, sched.schedule(pipeline_loops(_wrapped(d))), outs=60, cycles=4000)
    assert got["o"][:60] == ref["o"][:60]
