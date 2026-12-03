"""The optimization IR's tables on ``Netlist`` (fw-hdl docs/design/opt-ir.md,
fw-des synthesis-algorithms-plan Z1b): process FSMs, port endpoints and the
facts the front end carries down. Facts change nothing by themselves."""
from zuspec.synth.proc import sched
from zuspec.synth.proc.from_core import task_design
from zuspec.synth.proc.lower import lower, optimize

from test_proc_from_core import _api_comp, _api_task, _comp, _task


def _nl(rounds=16, tick=True):
    comp, xs = _comp()
    td = task_design(comp, _task(rounds, tick), xs)
    return lower(sched.schedule(td.design, "as-written"))


def _api_nl():
    comp, tm = _api_comp()
    td = task_design(comp, _api_task(), {}, type_m=tm)
    return lower(sched.schedule(td.design, "as-written"))


def test_fsm_table_and_codes():
    nl = _nl()
    (f,) = nl.fsms
    (pi,) = nl.procs
    assert f.proc == pi.proc.name and f.state_reg == pi.state_var
    assert f.codes == pi.codes and len(f.labels) == 4 and f.encoding == "binary"
    (c,) = [x for x in nl.facts if x.kind == "codes"]
    assert c.key == pi.state_var and c.payload == pi.codes and c.status == "assumed"


def test_loop_index_range_and_declared_width():
    # i: a 32-bit signed local, narrowed to a 5-bit counter 0..16 (the
    # exit value included)
    nl = _nl()
    (r,) = nl.facts_of("run_i", "range")
    assert r.payload == (0, 16, 1)
    (w,) = nl.facts_of("run_i", "width")
    assert w.payload == (32, True)
    assert nl.facts_of("run_y", "width")[0].payload == (16, False)


def test_queue_endpoints():
    nl = _nl()
    eps = {e.name: e for e in nl.ports}
    assert (eps["inq"].dir, eps["inq"].protocol) == ("get", "queue")
    assert (eps["outq"].dir, eps["outq"].protocol) == ("put", "queue")
    assert eps["inq"].vars["w"] == "run_inq_w" and eps["outq"].vars["qd"] == "run_outq_qd"
    prot = {f.key: f.payload for f in nl.facts if f.kind == "protocol"}
    assert prot == {"inq": ("get", "queue"), "outq": ("put", "queue")}


def test_pin_endpoints_and_observe():
    nl = _api_nl()
    eps = {e.name: e for e in nl.ports}
    assert (eps["req"].dir, eps["req"].protocol) == ("get", "pin")
    assert (eps["rsp"].dir, eps["rsp"].protocol) == ("put", "pin")
    assert {"valid", "ready", "data"} <= set(eps["req"].vars)
    assert {"valid", "ready", "data"} <= set(eps["rsp"].vars)
    assert eps["rsp"].vars["data"] == "rsp_data"
    # rsp_data is forwarded from the put's item: observed only at its await
    (o,) = [f for f in nl.facts if f.kind == "observe"]
    assert o.key == "rsp_data" and o.payload == [("run", 2)]


def test_optimize_keeps_or_drops_facts():
    nl = _nl()
    before = list(nl.facts)
    optimize(nl)
    regs = {r.name for r in nl.regs} - set(nl.subst)
    for f in nl.facts:
        assert f in before
        if f.kind in ("range", "width", "codes"):
            assert f.key in regs


def test_fact_checker_proves_facts():
    from zuspec.synth.proc.facts import check_facts
    nl = _nl()
    res = {(r.fact.kind, r.fact.key): r for r in check_facts(nl)}
    st = nl.procs[0].state_var
    assert res[("codes", st)].status == "proved"
    assert res[("width", "run_i")].status == "proved"
    # the loop index's range needs the state: not inductive alone
    assert res[("range", "run_i")].status == "bounded"
    assert res[("protocol", "inq")].status == "present"
    assert nl.facts_of(st, "codes")[0].status == "proved"
    assert nl.facts_of("run_i", "range")[0].status == "bounded"
    api = check_facts(_api_nl())
    assert {r.status for r in api if r.fact.kind == "protocol"} == {"present"}
    assert {r.status for r in api if r.fact.kind == "observe"} == {"skipped"}


def test_fact_checker_finds_wrong_facts():
    from zuspec.synth.proc.facts import check_facts
    from zuspec.synth.proc.lower import Endpoint, Fact
    nl = _nl(rounds=4)
    (r,) = nl.facts_of("run_i", "range")
    lo, hi, step = r.payload
    st = nl.procs[0].state_var
    nl.facts += [Fact("range", "run_i", (lo, hi - 1, step)),
                 Fact("codes", st, nl.facts_of(st, "codes")[0].payload[:-1]),
                 Fact("protocol", "nope", ("get", "pin"))]
    nl.ports.append(Endpoint("nope", "get", "pin", {"valid": "no_such_pin"}))
    bad, codes, proto = check_facts(nl, k=8)[-3:]
    assert bad.status == "failed" and bad.cycles == hi
    assert bad.counterexample[f"run_i@{hi}"] == hi
    assert codes.status == "failed"
    assert proto.status == "missing" and "no_such_pin" in proto.note
    assert bad.fact.status == "assumed"


def test_optimize_keeps_tables_valid():
    # every pass leaves the tables naming live signals (checked after each
    # pass under verify_passes): outq's queue register is replaced by sum,
    # and the pin endpoints' w / qv by slices of the state register
    from zuspec.synth.proc.lower import LowerOptions
    nl = _nl()
    optimize(nl, LowerOptions(verify_passes=True))
    assert nl.check_tables() == []
    assert {e.name: e for e in nl.ports}["outq"].vars["qd"] == "sum"
    nl = _api_nl()
    optimize(nl, LowerOptions(verify_passes=True))
    assert nl.check_tables() == []
    eps = {e.name: e for e in nl.ports}
    assert "w" not in eps["req"].vars and "qv" not in eps["rsp"].vars
    assert eps["rsp"].vars["data"] == "rsp_data"


def test_prune_tables_remaps_or_drops_a_state_register():
    from zuspec.synth.proc import term as T
    from zuspec.synth.proc.lower import Endpoint, Fact, Fsm, Netlist, Reg
    nl = Netlist("n", [("a", 1)], [], [], [], [], "clk", None,
                 fsms=[Fsm("p", "p_state", 2, [0, 1], ["", ""], "binary"),
                       Fsm("q", "q_state", 1, [0, 1], ["", ""], "binary")],
                 ports=[Endpoint("e", "get", "pin", {"valid": "a", "w": "q_state"})],
                 facts=[Fact("codes", "p_state", [0, 1]), Fact("codes", "q_state", [0, 1])])
    nl.regs = [Reg("r", 2, 0, T.var("r", 2))]
    nl.subst = {"p_state": T.var("r", 2), "q_state": T.const(0, 1)}
    assert sorted(nl.check_tables()) == [
        "endpoint e: w=q_state", "fact codes p_state", "fact codes q_state",
        "fsm p: state_reg p_state", "fsm q: state_reg q_state"]
    nl.prune_tables()
    nl.prune_facts()
    assert [f.state_reg for f in nl.fsms] == ["r", None]
    assert nl.ports[0].vars == {"valid": "a"}
    assert nl.facts == [] and nl.check_tables() == []
