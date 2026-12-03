"""State optimizations (A5c): the checker sees a pin put's data only while
its valid register is high, so state that only feeds data may change while
valid is low."""
from zuspec.synth.proc import term as T
from zuspec.synth.proc.equiv import _windows, check_bounded
from zuspec.synth.proc.lower import Endpoint, Netlist, Reg


def _put(data):
    """A pin put: ``go`` loads ``x`` into ``qd`` and sets ``qv``; ``ready``
    clears ``qv``. ``data(qv, qd)`` gives the ``rsp_data`` wire."""
    go, x, ready = T.var("go", 1), T.var("x", 4), T.var("ready", 1)
    qv, qd = T.var("qv", 1), T.var("qd", 4)
    load = T.and_(go, T.not_(qv))
    regs = [Reg("qv", 1, 0, T.ite(load, T.ONE, T.ite(ready, T.ZERO, qv))),
            Reg("qd", 4, 0, T.ite(load, x, qd))]
    nl = Netlist("n", [("go", 1), ("x", 4), ("ready", 1)], [], regs,
                 [("rsp_valid", qv), ("rsp_data", data(qv, qd))], [], "clk", None)
    nl.ports = [Endpoint("rsp", "put", "pin", {"qv": "qv", "qd": "qd",
                                               "valid": "rsp_valid",
                                               "data": "rsp_data", "ready": "ready"})]
    return nl


def test_put_data_window():
    assert set(_windows(_put(lambda v, d: d))) == {"rsp_data"}


def test_put_data_differs_only_while_invalid():
    before = _put(lambda v, d: d)
    after = _put(lambda v, d: T.ite(v, d, T.not_(d)))
    assert check_bounded(before, after, k=4, observe=True).equal
    # without the protocol window the data wire is compared every cycle
    assert not check_bounded(before, after, k=4).equal


def test_put_data_differs_while_valid():
    before = _put(lambda v, d: d)
    after = _put(lambda v, d: T.ite(v, T.not_(d), d))
    assert not check_bounded(before, after, k=4, observe=True).equal


def _copy(guard_src=True):
    """``go`` loads ``x`` into ``a`` and sets ``busy``; the next cycle puts
    ``~a`` into the put register ``qd`` (sets ``qv``). With ``guard_src``,
    ``a`` is held while ``qv`` is set, so ``qd`` is a copy of ``~a``."""
    go, x, ready = T.var("go", 1), T.var("x", 4), T.var("ready", 1)
    a, busy = T.var("a", 4), T.var("busy", 1)
    qv, qd = T.var("qv", 1), T.var("qd", 4)
    take = T.and_(go, T.not_(busy), T.not_(qv)) if guard_src else T.and_(go, T.not_(busy))
    load = T.and_(busy, T.not_(qv))
    regs = [Reg("a", 4, 0, T.ite(take, x, a)),
            Reg("busy", 1, 0, T.ite(take, T.ONE, T.ite(load, T.ZERO, busy))),
            Reg("qv", 1, 0, T.ite(load, T.ONE, T.ite(ready, T.ZERO, qv))),
            Reg("qd", 4, 0, T.ite(load, T.not_(a), qd))]
    nl = Netlist("n", [("go", 1), ("x", 4), ("ready", 1)], [], regs,
                 [("rsp_valid", qv), ("rsp_data", qd)], [], "clk", None)
    nl.ports = [Endpoint("rsp", "put", "pin", {"qv": "qv", "qd": "qd",
                                               "valid": "rsp_valid",
                                               "data": "rsp_data", "ready": "ready"})]
    return nl


def _reads(t, name):
    stack = [t]
    while stack:
        s = stack.pop()
        if s.op == "var" and s.name == name:
            return True
        stack.extend(s.args)
    return False


def test_provenance_reads_the_source():
    from zuspec.synth.opt.state import provenance
    before, after = _copy(), _copy()
    assert provenance(after, None)
    assert not _reads(dict(after.wires)["rsp_data"], "qd")
    assert check_bounded(before, after, k=6, observe=True).equal


def test_provenance_needs_a_held_source():
    from zuspec.synth.opt.state import provenance
    nl = _copy(guard_src=False)
    assert not provenance(nl, None)
    assert _reads(dict(nl.wires)["rsp_data"], "qd")
