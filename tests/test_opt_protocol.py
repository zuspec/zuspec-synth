"""Invariants from port protocols (opt/protocol.py, A5b): proposed from the
port and FSM tables, proved inductive together, failing ones dropped."""
from zuspec.synth.opt.protocol import Inv, candidates, prove
from zuspec.synth.proc import term as T
from zuspec.synth.proc.lower import Endpoint, Fsm, Netlist, Reg


def _get_put(queued=False, late_w=False):
    """One process: state 0 idles until ``go`` (and the put queue is empty),
    state 1 waits for the get (``w``); the item goes to a put queue ``pv``,
    which ``ready`` empties. With ``queued``, the get has a depth-1 queue
    ``qv`` filled while waiting; else a pin get's ``qv`` that never sets.
    With ``late_w``, ``w`` sets one cycle after entering state 1, so it is
    not equal to ``st``."""
    go, valid, ready = T.var("go", 1), T.var("valid", 1), T.var("ready", 1)
    st, w, pv, qv = T.var("st", 1), T.var("w", 1), T.var("pv", 1), T.var("qv", 1)
    s0, s1 = T.not_(st), st
    start = T.and_(s0, T.and_(go, T.not_(pv)))
    got = T.and_(s1, T.or_(valid, qv) if queued else valid)
    regs = [Reg("st", 1, 0, T.ite(start, T.ONE, T.ite(got, T.ZERO, st))),
            Reg("w", 1, 0, T.ite(got, T.ZERO, T.ite(st, T.ONE, w)) if late_w
                else T.ite(start, T.ONE, T.ite(got, T.ZERO, w))),
            Reg("pv", 1, 0, T.ite(got, T.ONE, T.ite(ready, T.ZERO, pv)))]
    if queued:
        # an item that comes before the get waits is queued, taken by the get
        regs.append(Reg("qv", 1, 0, T.ite(got, T.ZERO,
                                          T.ite(T.and_(T.not_(w), valid), T.ONE, qv))))
    else:
        regs.append(Reg("qv", 1, 0, qv))
    nl = Netlist("n", [("go", 1), ("valid", 1), ("ready", 1)],
                 [("o", T.concat(pv, w)), ("q", qv)], regs, [], [], "clk", None)
    nl.fsms = [Fsm("p", "st", 1, [0, 1], ["p@idle", "p@get"], "binary")]
    nl.ports = [Endpoint("i", "get", "queue" if queued else "pin",
                         {"w": "w", "qv": "qv", "valid": "valid"}),
                Endpoint("o", "put", "queue", {"qv": "pv"})]
    return nl


def test_pin_get():
    nl = _get_put()
    cs = candidates(nl)
    names = set(map(str, cs))
    assert "qv == 0" in names
    assert "w -> st in {1}" in names
    assert "!(w & pv)" in names
    proved, dropped = prove(nl, cs)
    assert set(map(str, proved)) >= {"qv == 0", "w -> st in {1}", "!(w & pv)",
                                     "pv -> st in {0}"}, (proved, dropped)
    assert not dropped


def test_queued_get():
    nl = _get_put(queued=True)
    cs = candidates(nl)
    proved, _ = prove(nl, cs)
    names = set(map(str, proved))
    # the queue fills, in either state and with the put queue full
    assert not any(n.startswith("qv") or "qv &" in n for n in names), names
    assert {"w -> st in {1}", "!(w & pv)", "pv -> st in {0}"} <= names, names


def test_counterexample_dropped():
    """A false candidate is dropped, at reset or in the step; the true
    ones it was proposed with are still proved."""
    nl = _get_put()
    bad_reset = Inv("in_states", "pv", state="st", codes=(1,))   # reset: st 0, pv 0: holds
    bad_step = Inv("in_states", "w", state="st", codes=(0,))     # w set in state 1
    bad_zero = Inv("zero", "pv")
    good = Inv("excl", "w", "pv")
    proved, dropped = prove(nl, [bad_reset, bad_step, bad_zero, good,
                                 Inv("in_states", "w", state="st", codes=(1,))])
    assert set(dropped) == {bad_reset, bad_step, bad_zero}
    assert good in proved


def test_one_invariant_alone():
    """``!(w & pv)`` is inductive by itself: a get starts only with the put
    queue empty, and the item fills it as the wait ends."""
    nl = _get_put()
    proved, dropped = prove(nl, [Inv("excl", "w", "pv")])
    assert proved == [Inv("excl", "w", "pv")] and not dropped


def _with_dead_read(nl, nested=False):
    """Output ``o2`` reads register ``z`` only while the get waits in the
    idle state, which never happens. ``nested`` puts the two conditions on
    two muxes, so no single signal is the dead condition."""
    x, z = T.var("x", 8), T.var("z", 8)
    w, st, go = T.var("w", 1), T.var("st", 1), T.var("go", 1)
    nl.inputs.append(("x", 8))
    nl.regs.append(Reg("z", 8, 0, T.ite(go, x, z)))
    nl.outputs.append(("o2", T.ite(w, T.ite(st, x, z), x) if nested
                       else T.ite(T.and_(w, T.not_(st)), z, x)))
    return nl


def test_fold_dead_read():
    from zuspec.synth.opt.protocol import fold
    nl = _with_dead_read(_get_put())
    proved, _ = prove(nl, candidates(nl))
    assert fold(nl, proved) >= 1
    assert dict(nl.outputs)["o2"] == T.var("x", 8)


def test_pipeline_runs_protocol_fold_checked():
    """In the default pipeline (after seqcorr), checked by a bounded run
    from reset (raises otherwise); ``z`` is gone."""
    from zuspec.synth.opt.pipeline import default_manager, optimize
    from zuspec.synth.proc.lower import LowerOptions
    assert "protocol_fold" in default_manager().passes
    nl = _with_dead_read(_get_put())
    optimize(nl, LowerOptions(verify_passes=True))
    assert "z" not in {r.name for r in nl.regs}


def test_only_protocol_fold_removes_read(monkeypatch):
    """``w`` is not ``st`` and the dead read sits under two muxes, so no
    equal-signal pass finds it: only protocol_fold (path-sensitive) does."""
    from zuspec.synth.opt.pipeline import optimize
    from zuspec.synth.proc.lower import LowerOptions

    def run():
        nl = _with_dead_read(_get_put(late_w=True), nested=True)
        optimize(nl, LowerOptions(verify_passes=True))
        return {r.name for r in nl.regs}
    monkeypatch.setenv("ZSP_PROTOCOL", "0")
    assert "z" in run()
    monkeypatch.delenv("ZSP_PROTOCOL")
    assert "z" not in run()


def test_no_fold_without_dead_register():
    """Folding copies shared logic per path, so the pass leaves a netlist
    alone when no register would become unread."""
    from zuspec.synth.opt.protocol import protocol_fold
    nl = _get_put(late_w=True)
    x = T.var("x", 8)
    nl.inputs.append(("x", 8))
    nl.outputs.append(("o2", T.ite(T.var("w", 1), T.ite(T.var("st", 1), x, T.not_(x)), x)))
    before = list(nl.outputs)
    assert not protocol_fold(nl, None)
    assert nl.outputs == before
