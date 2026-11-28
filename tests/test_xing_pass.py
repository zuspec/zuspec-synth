"""Task code touches no signal (fw-hdl-spec processes.md, "Task code";
diagnostics.md FW-E-TASK-SIGNAL): the check_task_signal pass, over
hand-built concrete IR. Task code is a component's TASK blocks and the API
implementations they reach through ports (a function as well as a task),
mirroring the spec's conformance scenario task_signal_bad."""
import zuspec.ir.core as ir
from zuspec.synth.passes.domains import Resolution
from zuspec.synth.passes.task_signal import check_task_signal

from test_domain_passes import child, comp, ctx, diags, inp, outp

TASK, STEP, COMB = ir.ProcKind.TASK, ir.ProcKind.STEP, ir.ProcKind.COMB


def blk(name, kind, writes=(), reads=(), calls=()):
    return ir.ProcBlock(name=name, kind=kind, func=name,
                        writes=[p.split(".") for p in writes],
                        reads=[p.split(".") for p in reads],
                        port_calls=[_pc(c) for c in calls])


def _pc(c):
    p, m = c.rsplit(".", 1)
    return ir.PortCall(path=p.split("."), method=m)


def impl(name, task=False, reads=(), writes=(), calls=()):
    return ir.ApiImpl(name=name, task=task,
                      reads=[p.split(".") for p in reads],
                      writes=[p.split(".") for p in writes],
                      port_calls=[_pc(c) for c in calls])


def ep(name, kind, imp=()):
    return ir.ApiEndpoint(name=name, kind=kind, api="put_if", imp=list(imp))


def conn(src, dst, kind="connect"):
    return ir.ApiConnection(kind=kind, src=src.split("."), dst=dst.split("."))


def _check(*types, top="top"):
    return check_task_signal(Resolution(ctx(*types), top))


def test_task_signal():
    """Any signal a TASK block touches: an error on the component, one per
    signal, naming the task blocks; run() and an export's API task alike."""
    leaf = comp("leaf", [outp("o"), inp("i")], proc_blocks=[
        blk("run", TASK, writes=["o"]),
        blk("xfer", TASK, reads=["i", "o"])])
    top = comp("top", [child("c", "leaf")])
    d = _check(leaf, top)
    assert [(x.id, x.path, x.severity) for x in d] == [("FW-E-TASK-SIGNAL", "top.c", "error")] * 2
    assert "(run(), xfer()) reads and writes signal 'o'" in d[0].msg, d[0].msg
    assert "(xfer()) reads signal 'i'" in d[1].msg, d[1].msg


def test_child_signals():
    """Task code touching a child's port or a grandchild's signal: the
    same error, on the component whose code makes the access (no scope
    rule: the old FW-E-RUN-SYNC-ACCESS is retired)."""
    leaf = comp("leaf", [outp("o")])
    mid = comp("mid", [inp("i"), child("g", "leaf")])
    top = comp("top", [child("c", "mid")], proc_blocks=[blk("run", TASK, writes=["c.i", "c.g.o"])])
    assert diags(_check(leaf, mid, top)) == [("FW-E-TASK-SIGNAL", "top")] * 2


def test_step_and_comb_untouched():
    """Signals written by step and comb blocks, read by comb: no error; a
    signal written by comb() and run() is task code's error only (the old
    WRITE-MULTI task clause and C5 default are retired)."""
    both = comp("both", [outp("o"), outp("p"), inp("q")], proc_blocks=[
        blk("comb", COMB, writes=["o"], reads=["p"]),
        blk("step", STEP, writes=["p"]),
        blk("run", TASK, writes=["o"])])
    top = comp("top", [child("b", "both")])
    assert diags(_check(both, top)) == [("FW-E-TASK-SIGNAL", "top.b")]


def test_handoff():
    """Task code that only hands off (no reads or writes): no error."""
    leaf = comp("leaf", [outp("o")], proc_blocks=[blk("run", TASK)])
    top = comp("top", [child("c", "leaf")])
    assert _check(leaf, top) == []


def test_no_domain_kinds():
    """The pass needs no domain kinds (a design without clocks or resets)."""
    leaf = comp("leaf", [outp("o")], proc_blocks=[blk("run", TASK, writes=["o"])])
    top = comp("top", [child("c", "leaf")])
    c = ir.Context(type_m={"leaf": leaf, "top": top})
    d = check_task_signal(Resolution(c, "top"))
    assert diags(d) == [("FW-E-TASK-SIGNAL", "top.c")]


def _drv(calls=("p.put",)):
    return comp("drv", [], proc_blocks=[blk("run", TASK, calls=calls)],
                api_endpoints=[ep("p", "port")])


def test_api_function_from_task():
    """An API implemented as a function, called from task code through a
    port: it runs on the caller's thread, so it is task code; reported on
    its own component, naming the caller and the port."""
    tgt = comp("tgt", [inp("i")], api_endpoints=[ep("e", "export")],
               api_impls=[impl("put", reads=["i"])])
    top = comp("top", [child("w", "drv"), child("r", "tgt")],
               api_connections=[conn("w.p", "r.e")])
    d = _check(_drv(), tgt, top)
    assert diags(d) == [("FW-E-TASK-SIGNAL", "top.r")]
    assert "put(), called from top.w run() through p" in d[0].msg, d[0].msg
    assert "reads signal 'i'" in d[0].msg


def test_api_function_from_sync_only():
    """The same function with no task-code caller (a step block's listener
    call, say): not task code, no error."""
    tgt = comp("tgt", [inp("i")], api_endpoints=[ep("e", "export")],
               api_impls=[impl("put", reads=["i"])])
    top = comp("top", [child("w", "drv"), child("r", "tgt")],
               api_connections=[conn("w.p", "r.e")])
    assert _check(_drv(calls=()), tgt, top) == []


def test_api_chain_connect_up():
    """A port passed up and an export provided by a child's (connect_up),
    an implementation that forwards through its own port to a function
    that writes a pin: each hop is followed; the error is on the last."""
    leaf = comp("leaf", [outp("o")], api_endpoints=[ep("e", "export")],
                api_impls=[impl("put", writes=["o"])])
    fwd = comp("fwd", [], api_endpoints=[ep("e", "export"), ep("q", "port")],
               api_impls=[impl("put", task=True, calls=["q.put"])])
    wrap_d = comp("wrap_d", [child("d", "drv")], api_endpoints=[ep("p", "port")],
                  api_connections=[conn("d.p", "p", "connect_up")])
    wrap_t = comp("wrap_t", [child("f", "fwd")], api_endpoints=[ep("e", "export")],
                  api_connections=[conn("f.e", "e", "connect_up")])
    top = comp("top", [child("a", "wrap_d"), child("b", "wrap_t"), child("l", "leaf")],
               api_connections=[conn("a.p", "b.e"), conn("b.f.q", "l.e")])
    d = _check(_drv(), leaf, fwd, wrap_d, wrap_t, top)
    assert diags(d) == [("FW-E-TASK-SIGNAL", "top.l")]
    assert "called from top.b.f put() through q" in d[0].msg, d[0].msg


def test_api_task_with_own_block():
    """An API task with its own TASK block is reported once, by the block."""
    tgt = comp("tgt", [inp("i")], api_endpoints=[ep("e", "export")],
               proc_blocks=[blk("put", TASK, reads=["i"])],
               api_impls=[impl("put", task=True, reads=["i"])])
    top = comp("top", [child("w", "drv"), child("r", "tgt")],
               api_connections=[conn("w.p", "r.e")])
    d = _check(_drv(), tgt, top)
    assert [(x.path, x.msg.split(")")[0]) for x in d] == [("top.r", "task code (put(")]


def test_socket_peer():
    """A call through a socket reaches its peer socket's implementation."""
    drv = comp("drv", [], proc_blocks=[blk("run", TASK, calls=["s.put"])],
               api_endpoints=[ep("s", "socket")])
    tgt = comp("tgt", [outp("o")], api_endpoints=[ep("s", "socket")],
               api_impls=[impl("put", writes=["o"])])
    top = comp("top", [child("w", "drv"), child("r", "tgt")],
               api_connections=[conn("w.s", "r.s")])
    assert diags(_check(drv, tgt, top)) == [("FW-E-TASK-SIGNAL", "top.r")]
