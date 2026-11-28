"""Thread a test into the branch before it (proc.thread).

The design returns early by a flag, as a front end inlines ``return``:
``ret`` is set where ``ok`` is 0 (and, in the nested form, where ``y`` is 1),
the rest is under ``if (!ret)``, and a test of ``t``, a flag set on the same
paths, follows. Threaded, the test is decided on every path: its arm is
written where ``t`` is 1 and dropped where it is 0, so no path reads ``cnt``
through the increment of another. The design must behave as before (random
inputs, simulated against the design without the pass). Left alone: a test
of an input or of a var another process writes (either may change at any
clock edge a schedule adds), a test of a flag a loop may clear (unknown after
it, so the test would stay on that path), a test whose arms would be copied
more than ``max_copies`` times, and a test whose arm waits."""
import shutil
import subprocess

import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.cosim import random_tb
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.lower import LowerOptions, lower, optimize
from zuspec.synth.proc.thread import thread_tests

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")


def V(v: P.Var) -> T.Term:
    return T.var(v.name, v.w)


def C(x: int, w: int) -> T.Term:
    return T.const(x, w)


def design(kind: str = "flat"):
    ok = P.Var("ok", 1, "in")
    y = P.Var("y", 1, "in")
    x = P.Var("x", 8, "in")
    ret = P.Var("ret", 1, "reg")
    t = P.Var("t", 1, "reg")
    other = P.Var("other", 1, "reg")
    cnt = P.Var("cnt", 8, "reg")
    r = P.Var("r", 8, "reg")
    tail = [P.Assign(r, V(x)), P.Assign(cnt, T.add(V(cnt), C(1, 8)))]
    if kind in ("nested", "cap"):
        tail = [P.If(V(y), [P.Assign(t, C(1, 1)), P.Assign(ret, C(1, 1))],
                     [P.Assign(ret, C(0, 1))]),
                P.Assign(r, C(1, 8)),
                P.If(T.not_(V(ret)), tail)]
    flag = {"input": V(ok), "other": V(other)}.get(kind, V(t))
    arm = [P.Assign(cnt, T.add(V(cnt), C(2, 8)))]
    if kind == "waits":
        arm = [P.Await(None, label="w")] + arm
    set_t = [P.Assign(t, C(1, 1))]
    if kind == "loop":                      # t is 1 unless the loop ran
        set_t += [P.Loop([P.Await(None, label="l"), P.Assign(t, C(0, 1))], pre=V(y))]
    body = [P.Loop([
        P.Await(None, initial=True, label="top"),
        P.Assign(t, C(0, 1)),
        P.If(T.not_(V(ok)), set_t + [P.Assign(ret, C(1, 1))],
             [P.Assign(ret, C(0, 1))], loc="b.sv:1"),
        # (between the two ifs, so the guard below is not itself threaded)
        P.Assign(r, C(0, 8)),
        P.If(T.not_(V(ret)), tail, loc="b.sv:2"),
        P.If(flag, arm, loc="b.sv:3"),
    ])]
    procs = [P.Proc("p", body)]
    if kind == "other":
        procs.append(P.Proc("q", [P.Loop([P.Await(None, initial=True, label="q"),
                                          P.Assign(other, V(y))])]))
    clk = P.Var("clk", 1, "in")
    rst = P.Var("rst", 1, "in")
    outs = [cnt, r]
    ports = [P.Port(v.name + "_o", v.w, "out", v) for v in outs]
    return P.Design(f"th_{kind}", clk, rst, ports=ports,
                    vars=[clk, rst, ok, y, x, ret, t, other] + outs, procs=procs)


def _lower(d):
    return optimize(lower(d, LowerOptions(seqcorr=False)))


def _tests_of(ss, name):
    """The ifs testing var *name*, and the copies of cnt += 2 (their arm)."""
    ifs = adds = 0
    for s in ss:
        if isinstance(s, P.If):
            ifs += int(s.cond.op == "var" and s.cond.name == name)
            a, b = _tests_of(s.then, name), _tests_of(s.orelse, name)
            ifs, adds = ifs + a[0] + b[0], adds + a[1] + b[1]
        elif isinstance(s, P.Loop):
            a = _tests_of(s.body, name)
            ifs, adds = ifs + a[0], adds + a[1]
        elif isinstance(s, P.Assign) and s.value.op == "add" and s.value.args[1].val == 2:
            adds += 1
    return ifs, adds


@pytest.mark.parametrize("kind,copies", [("flat", 1), ("nested", 2)])
def test_threaded(kind, copies):
    notes = []
    d = thread_tests(design(kind), notes)
    assert notes == [f"p: b.sv:3: a test threaded into the branch before it (b.sv:2): "
                     f"its arms written {copies} time{'s' * (copies != 1)}"], notes
    # no test of t is left; its arm is written where t is 1
    assert _tests_of(d.procs[0].body, "t") == (0, copies)


@pytest.mark.parametrize("kind", ["input", "other", "waits", "loop"])
def test_left_alone(kind):
    notes = []
    d = thread_tests(design(kind), notes)
    assert notes == []
    assert emit_verilog(_lower(d)) == emit_verilog(_lower(design(kind)))


def test_copies_capped():
    notes = []
    d = thread_tests(design("nested"), notes, max_copies=1)
    assert notes == []
    assert emit_verilog(_lower(d)) == emit_verilog(_lower(design("nested")))


@needs_iverilog
@pytest.mark.parametrize("kind,seed", [("flat", 1), ("nested", 1), ("nested", 2)])
def test_simulates_as_without(tmp_path, kind, seed):
    on = _lower(thread_tests(design(kind)))
    off = _lower(design(kind))
    (tmp_path / "f.v").write_text(emit_verilog(on).replace(f"module {on.name} (",
                                                           f"module {on.name}_f ("))
    (tmp_path / "s.v").write_text(emit_verilog(off).replace(f"module {off.name} (",
                                                            f"module {off.name}_s ("))
    (tmp_path / "tb.v").write_text(random_tb(on, cycles=1500, seed=seed))
    r = subprocess.run(["iverilog", "-o", str(tmp_path / "sim"), str(tmp_path / "tb.v"),
                        str(tmp_path / "f.v"), str(tmp_path / "s.v")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(["vvp", "-n", str(tmp_path / "sim")], capture_output=True, text=True)
    assert "PASS" in r.stdout, r.stdout[-2000:]
