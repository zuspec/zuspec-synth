"""Handshake classifier (proc.handshake): per-side facts from endpoint-tagged
vars and call regions, joined into a channel graph whose labels are a
greatest fixpoint (scheduled / valid-only / elastic, with reasons)."""
import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.handshake import channel_graph, classify, endpoints_of, side_facts


def V(v):
    return T.var(v.name, v.w)


def _ep(v, name, dir_, role):
    v.attrs["fw_fact_endpoint"] = (name, dir_, "pin", role)
    return v


def _gside(name, ins, outs, guard_extra=None, extra_edge=False, var_loop=False):
    """A G-form-like component: one action per iteration, guarded by
    has(in) & room(out) for each in/out endpoint (control vars only), plus
    ``guard_extra`` (a state var) if given."""
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    vs = [clk, rst]
    conds, body = [], []
    for e in ins:
        v = _ep(P.Var(f"{e}_valid", 1, "in"), e, "get", "valid")
        d = _ep(P.Var(f"{e}_data", 8, "in"), e, "get", "data")
        vs += [v, d]
        conds.append(V(v))
    for e in outs:
        r = _ep(P.Var(f"{e}_ready", 1, "in"), e, "put", "ready")
        vs.append(r)
        conds.append(V(r))
    f = P.Var(f"{name}_f", 1)
    vs.append(f)
    if guard_extra:
        s = P.Var(guard_extra, 1)
        vs.append(s)
        conds.append(V(s))
    acts = [P.Region(True, [], call=f"{e}.pop") for e in ins] + \
           [P.Region(True, [], call=f"{e}.load") for e in outs]
    body = [P.Assign(f, T.and_(*conds)), P.If(V(f), acts)]
    if var_loop:
        n = P.Var("n", 4)
        vs.append(n)
        body.append(P.Loop([P.Await()], pre=T.ne(V(n), T.const(0, 4))))
    body.append(P.Await())
    if extra_edge:
        body.append(P.Await())
    proc = P.Proc("run", [P.Await(initial=True), P.Loop(body)])
    return P.Design(name, clk, rst, vars=vs, procs=[proc])


def _sf(d, ep):
    return side_facts(d, ep)


def test_side_facts_reads_through_the_guard_local():
    d = _gside("a", ["i"], ["o"])
    sf = _sf(d, "i")
    assert sf.dir == "get" and [o.op for o in sf.ops] == ["pop"]
    assert sf.flow_deps == {"o": "put"} and not sf.data_deps
    assert sf.own_reasons() == [] and set(endpoints_of(d)) == {"i", "o"}


def test_chain_of_flow_only_stages_is_scheduled():
    a, b = _gside("a", [], ["x"]), _gside("b", ["x"], ["y"])
    c = _gside("c", ["y"], [])
    g = channel_graph({"x": (("a", _sf(a, "x")), ("b", _sf(b, "x"))),
                       "y": (("b", _sf(b, "y")), ("c", _sf(c, "y")))})
    assert g["x"].kind == "scheduled" and g["y"].kind == "scheduled", g


def test_state_guard_on_producer_is_valid_only():
    a, b = _gside("a", [], ["x"], guard_extra="busy"), _gside("b", ["x"], [])
    lab = classify(_sf(a, "x"), _sf(b, "x"))
    assert lab.kind == "valid-only" and lab.ready_static and not lab.valid_static
    assert any("busy" in r for r in lab.reasons)


def test_state_guard_on_consumer_is_elastic_and_propagates_upstream():
    a, b = _gside("a", [], ["x"]), _gside("b", ["x"], ["y"])
    c = _gside("c", ["y"], [], guard_extra="hold")
    g = channel_graph({"x": (("a", _sf(a, "x")), ("b", _sf(b, "x"))),
                       "y": (("b", _sf(b, "y")), ("c", _sf(c, "y")))})
    assert g["y"].kind == "elastic"
    # b's pop of x waits for y's room: y's ready is needed, so x's is too
    assert g["x"].kind == "elastic"
    assert any("channel y ready" in r for r in g["x"].reasons)


def test_boundary_and_latency_reasons():
    a = _gside("a", [], ["x"], var_loop=True)
    lab = classify(_sf(a, "x"), None)
    assert lab.kind == "elastic"
    assert any("variable latency" in r for r in lab.reasons)
    assert any("consumer outside the design" in r for r in lab.reasons)
    b = _gside("b", ["x"], [], extra_edge=True)
    assert any("more cycle" in r for r in classify(None, _sf(b, "x")).reasons)


def test_blocking_get_wait_loop_counts_as_own_wait():
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    qv = _ep(P.Var("x_qv", 1), "x", "get", "qv")
    w = _ep(P.Var("x_w", 1), "x", "get", "w")
    body = [P.Region(True, [P.Loop([P.Assign(w, T.ONE), P.Await()], pre=T.not_(V(qv))),
                            P.Assign(qv, T.const(0, 1))], call="x.get")]
    d = P.Design("b", clk, rst, vars=[clk, rst, qv, w],
                 procs=[P.Proc("run", [P.Await(initial=True), P.Loop(body)])])
    sf = side_facts(d, "x")
    assert sf.waits == 1 and sf.extra_edges == 0 and sf.own_reasons() == []


def _counted(trip, form):
    """get x; a counted loop of ``trip`` rounds with one edge each (as fw-des
    lowers its 16 rounds); put y, whose wait loop exits on a flag the body
    clears when y_ready (as from_core lowers a blocking put)."""
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    xv = _ep(P.Var("x_valid", 1, "in"), "x", "get", "valid")
    yr = _ep(P.Var("y_ready", 1, "in"), "y", "put", "ready")
    i, acc, qv = P.Var("i", 5), P.Var("acc", 8), P.Var("qv", 1)
    nxt = T.add(V(i), T.const(1, 5))
    rnd = [P.Assign(acc, T.add(V(acc), T.const(3, 8)))]
    if form == "break":     # forever { round; if (i == trip-1) {i++; break}; i++; await }
        loop = P.Loop(rnd + [P.If(T.eq(V(i), T.const(trip - 1, 5)), [P.Assign(i, nxt), P.Break()]),
                             P.Assign(i, nxt), P.Await()])
    else:                   # while (i < trip) { round; i++; await }
        loop = P.Loop(rnd + [P.Assign(i, nxt), P.Await()], pre=T.ult(V(i), T.const(trip, 5)))
    clr = P.If(T.and_(V(qv), V(yr)), [P.Assign(qv, T.ZERO)], update=True)   # an edge update
    body = [P.Region(True, [P.Loop([P.Await()], post=T.not_(V(xv)))], call="x.get"),
            P.Assign(i, T.const(0, 5)), loop,
            P.Region(True, [P.Assign(qv, T.ONE), P.Loop([P.Await(), clr], post=V(qv))], call="y.put")]
    return P.Design("c", clk, rst, vars=[clk, rst, xv, yr, i, acc, qv],
                    procs=[P.Proc("run", [P.Await(initial=True), P.Loop(body)])])


@pytest.mark.parametrize("form,edges", [("break", 15), ("pre", 16)])
def test_counted_loop_is_fixed_latency(form, edges):
    d = _counted(16, form)
    for ep, other in (("x", "y"), ("y", "x")):
        sf = side_facts(d, ep)
        assert sf.var_loops == 0 and sf.waits == 1, sf
        assert sf.fixed_loops == [edges] and sf.extra_edges == edges
        assert set(sf.other_waits) == {other}
        assert not any("variable" in r for r in sf.own_reasons())


def test_loop_with_unknown_bound_stays_variable():
    d = _counted(16, "pre")
    body = d.procs[0].body[1].body
    n = P.Var("n", 5)                        # a bound from state, not a constant
    d.vars.append(n)
    body[1] = P.Assign(body[1].var, V(n))
    sf = side_facts(d, "y")
    assert sf.var_loops == 1 and sf.fixed_loops == []


# ------------------------------------------------------ a G-form side (from_core)

def test_gform_pass_through_side(tmm_td):
    td = tmm_td(None)
    sd, so = side_facts(td.design, "desc"), side_facts(td.design, "out")
    assert [o.op for o in sd.ops] == ["pop"] and [o.op for o in so.ops] == ["load"]
    assert sd.flow_deps == {"out": "put"} and not sd.data_deps
    assert so.flow_deps == {"desc": "get"} and not so.data_deps
    # depth 0: the pop has no region; its guard is the ready net
    sd0 = side_facts(tmm_td({"desc": 0}).design, "desc")
    assert [o.op for o in sd0.ops] == ["pop0"] and sd0.flow_deps == {"out": "put"}
    lab = classify(None, sd)
    assert lab.kind == "elastic"


@pytest.fixture(scope="module")
def tmm_td():
    pytest.importorskip("pyslang")
    pytest.importorskip("zuspec.fe.sv.module_mapper")
    import importlib.util
    import os
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    import test_guarded_from_core as g
    if not os.path.isfile(g._TMM):
        pytest.skip("zuspec-fe-sv tests not beside zuspec-synth")
    spec = importlib.util.spec_from_file_location("_tmm_hs", g._TMM)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return lambda depths: g._td(m, depths=depths)
