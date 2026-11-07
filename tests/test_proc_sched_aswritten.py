"""proc.sched: the engine interface and the as-written engine."""
import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import sched
from zuspec.synth.proc import term as T
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.lower import LowerError, lower, optimize


def V(v):
    return T.var(v.name, v.w)


def inc(v, k=1):
    return P.Assign(v, T.add(V(v), T.const(k, v.w)))


def design(body, regs):
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    ports = [P.Port(r.name + "_o", r.w, "out", r) for r in regs]
    proc = P.Proc("p", [P.Loop(body=[P.Await(None, initial=True, label="top")] + body)])
    return P.Design("sw", clk, rst, ports=ports, vars=[clk, rst, *regs], procs=[proc])


def netlist(d):
    return emit_verilog(optimize(lower(d)))


A, B, C = (P.Var(n, 8, "reg") for n in "abc")


def test_registry():
    assert "as-written" in sched.engines()
    with pytest.raises(ValueError, match="no scheduler named 'fast'"):
        sched.get("fast")
    with pytest.raises(ValueError, match="no options"):
        sched.schedule(design([inc(A)], [A]), "as-written", {"ii": 1})


def test_identity_on_timed_only_ir():
    d = design([inc(A), P.Await(None), inc(B)], [A, B])
    assert sched.is_scheduled(d)
    assert sched.schedule(d) is d


def test_everything_placed():
    """An untimed region round a kept loop, a timed call (tick) in it, a fork
    and locks: the result is timed, keeps the fork for the emitter, and
    lowers to the same netlist as the unscheduled design (lower schedules it
    as written)."""
    tick = P.Region(timed=True, call="fw_component.tick", origin="fw_component.tick",
                    body=[P.Await(None)])
    loop = P.Loop(body=[inc(A, 3)], trip=4)
    par = P.Par("all", [[inc(B)], [P.Await(None), inc(C)]])
    locks = [P.Lock("reserve", "m", T.const(0, 1), "w"), P.Lock("block", "m", T.const(0, 1)),
             P.Lock("release", "m", T.const(0, 1))]
    body = [P.Region(timed=False, origin="x.run", body=locks[:2] + [loop, tick, par] + locks[2:])]
    d = design(body, [A, B, C])
    assert not sched.is_scheduled(d)
    s = sched.schedule(d)
    assert sched.is_scheduled(s)
    assert s.scheduled == "as-written"
    text = P.dump(s)
    assert "region " not in text and "reserve " not in text and "fork (join all)" in text
    fin = P.dump(sched.finish(s))
    assert "fork (join" not in fin
    assert netlist(s) == netlist(d)


def test_call_regions_stay_until_finish():
    site = P.CallSite(recv="dst.t", method="put", args=[T.var("a", 8)], dirs=["in"])
    call = P.Region(timed=True, origin="x.put", body=[P.Await(None)], site=site)
    d = design([inc(A), call, inc(B)], [A, B])
    s = sched.schedule(d)
    text = P.dump(s)
    assert "region timed  x.put  at dst.t.put(a)" in text
    assert "region " not in P.dump(sched.finish(s))
    plain = design([inc(A), P.Await(None), inc(B)], [A, B])
    assert netlist(s) == netlist(plain)


def test_regions_add_nothing_to_the_netlist():
    plain = design([inc(A), P.Await(None), inc(B)], [A, B])
    wrapped = design([P.Region(timed=False, origin="x.run",
                               body=[inc(A), P.Region(timed=True, call="api.m",
                                                      body=[P.Await(None)]), inc(B)])], [A, B])
    assert netlist(wrapped) == netlist(plain)


def test_lock_misuse_is_reported_by_the_engine():
    d = design([P.Lock("block", "m")], [A])
    with pytest.raises(LowerError, match="blocks on m without reserving it"):
        sched.schedule(d)
