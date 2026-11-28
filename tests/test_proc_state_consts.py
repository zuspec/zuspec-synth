"""Per-state constants (LowerOptions.state_consts, lower._state_consts).

A register one process alone writes can have a known value on entry to some
of the process's states. The usual case is a valid/ready handshake written
as a thread: a flag set on one side of a wait and cleared on the other. The
lowering reads it as that constant in those states, so code behind a
condition that can't hold there is not written."""
import shutil
import subprocess

import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.cosim import random_tb
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.lower import LowerOptions, lower, optimize
from zuspec.synth.proc.structured import emit_structured

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")


def V(v: P.Var) -> T.Term:
    return T.var(v.name, v.w)


def C(x: int, w: int) -> T.Term:
    return T.const(x, w)


def handshake(keep: bool = False):
    """Request, then response, as one thread with nonblocking handshake flags.

    In the state that issues the request, `req_valid` is 0 (it is set in
    this cycle and lands at the edge), so the wait for acceptance can't pass
    in the same cycle; in the state waiting for acceptance, `rsp_ready` is
    0, so the wait for the response can't either. Only the response state
    adds to `acc`. *keep*: the response cycle leaves `rsp_ready` set when
    `keep` is high, so its value on entry to the request states is unknown
    and the response can come in the cycle the request is accepted."""
    go = P.Var("go", 1, "in")
    req_ready = P.Var("req_ready", 1, "in")
    rsp_valid = P.Var("rsp_valid", 1, "in")
    rsp_dat = P.Var("rsp_dat", 8, "in")
    keep_in = P.Var("keep", 1, "in")
    req_valid = P.Var("req_valid", 1, "reg")
    rsp_ready = P.Var("rsp_ready", 1, "reg")
    acc = P.Var("acc", 8, "reg")
    n = P.Var("n", 8, "reg")
    clear = P.Assign(rsp_ready, C(0, 1), nb=True)
    body = [P.Loop([
        P.Await(None, initial=True, label="top"),
        P.If(V(go), [
            P.Assign(req_valid, C(1, 1), nb=True),
            P.Await(T.and_(V(req_ready), V(req_valid)), label="req"),
            P.Assign(req_valid, C(0, 1), nb=True),
            P.Assign(rsp_ready, C(1, 1), nb=True),
            P.Await(T.and_(V(rsp_valid), V(rsp_ready)), label="rsp"),
            P.If(V(keep_in), [], [clear]) if keep else clear,
            P.Assign(acc, T.add(V(acc), V(rsp_dat))),
            P.Assign(n, T.add(V(n), C(1, 8))),
        ], []),
    ])]
    clk = P.Var("clk", 1, "in")
    rst = P.Var("rst", 1, "in")
    outs = [req_valid, rsp_ready, acc, n]
    ports = [P.Port(v.name + "_o", v.w, "out", v) for v in outs]
    return P.Design("hs_keep" if keep else "hs", clk, rst, ports=ports,
                    vars=[clk, rst, go, req_ready, rsp_valid, rsp_dat, keep_in] + outs,
                    procs=[P.Proc("p", body)])


def _lower(d, on=True):
    return optimize(lower(d, LowerOptions(seqcorr=False, state_consts=on)))


def _sim(tmp_path, a: str, b: str, nl):
    (tmp_path / "f.v").write_text(a)
    (tmp_path / "s.v").write_text(b)
    (tmp_path / "tb.v").write_text(random_tb(nl))
    r = subprocess.run(["iverilog", "-o", str(tmp_path / "sim"), str(tmp_path / "tb.v"),
                        str(tmp_path / "f.v"), str(tmp_path / "s.v")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(["vvp", "-n", str(tmp_path / "sim")], capture_output=True, text=True)
    assert "PASS" in r.stdout, r.stdout[-2000:]


def _named(text, nl, tag):
    return text.replace(f"module {nl.name} (", f"module {nl.name}_{tag} (")


def _note(nl):
    return next((r for r in nl.report if "constant in some" in r), "")


def test_handshake_flags_are_known_per_state():
    nl = _lower(handshake())
    note = _note(nl)
    # each flag: one constant in all three states
    assert "req_valid 1/1 bits in 3" in note and "rsp_ready 1/1 bits in 3" in note, note
    on = emit_structured(nl)
    off = emit_structured(_lower(handshake(), on=False))
    # without the pass, the request states also carry the response code
    assert on.count("acc__n = (") == 1, on
    assert off.count("acc__n = (") == 3, off


def test_a_value_paths_disagree_on_is_not_known():
    """`keep` leaves rsp_ready set on one path back to the top: on entry to
    the request states its value is unknown, so it is known in the response
    state only, and the response can come in the cycle the request is
    accepted."""
    nl = _lower(handshake(keep=True))
    note = _note(nl)
    assert "rsp_ready 1/1 bits in 1" in note, note
    assert emit_structured(nl).count("acc__n = (") == 2


@needs_iverilog
@pytest.mark.parametrize("keep", [False, True])
def test_structured_simulates_as_flat(tmp_path, keep):
    nl = _lower(handshake(keep))
    _sim(tmp_path, _named(emit_verilog(nl), nl, "f"), _named(emit_structured(nl), nl, "s"), nl)


@needs_iverilog
@pytest.mark.parametrize("keep", [False, True])
def test_simulates_as_without(tmp_path, keep):
    """From reset on (and across resets) the design behaves as lowered
    without the pass."""
    on = _lower(handshake(keep))
    off = _lower(handshake(keep), on=False)
    _sim(tmp_path, _named(emit_structured(on), on, "f"), _named(emit_structured(off), off, "s"),
         on)


def test_off_is_plain_reachability():
    """With the pass off, nothing is read as a constant."""
    nl = _lower(handshake(), on=False)
    assert not _note(nl)
