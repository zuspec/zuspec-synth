"""zuspec.synth.proc.structured: the structured emission simulates as the flat one.

Each design is lowered and optimized once, written both ways, and the two
modules are simulated side by side with iverilog on the same random inputs
(with occasional resets); every output is compared every cycle."""
import shutil
import subprocess

import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.lower import LowerError, LowerOptions, lower, optimize
from zuspec.synth.proc.cosim import random_tb
from zuspec.synth.proc.structured import emit_structured

pytestmark = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")


def V(v: P.Var) -> T.Term:
    return T.var(v.name, v.w)


def _design(name, procs, vars_, ports):
    clk = P.Var("clk", 1, "in")
    rst = P.Var("rst", 1, "in")
    return P.Design(name, clk, rst, ports=ports, vars=[clk, rst] + vars_, procs=procs)


def _out(*vs):
    return [P.Port(v.name + "_o", v.w, "out", v) for v in vs]


def counters():
    en = P.Var("en", 1, "in")
    a = P.Var("a", 4, "reg")
    b = P.Var("b", 4, "reg")
    z = P.Var("z", 4, "reg")
    one = T.const(1, 4)
    body = [P.Loop([
        P.Await(None, initial=True, label="w"),
        P.If(V(en), [P.Assign(a, T.add(V(a), one), nb=True),
                     P.Assign(b, T.add(V(b), one), nb=True)], []),
        P.If(T.eq(V(a), V(b)), [], [P.Assign(z, T.concat(V(en), V(en), V(en), V(en)), nb=True)]),
    ])]
    return _design("counters", [P.Proc("p", body)], [en, a, b, z], _out(a, b, z))


def handshake():
    """A request/response process: conditional waits, a loop with a break,
    blocking reads after writes, a private temp with no register."""
    req = P.Var("req", 1, "in")
    din = P.Var("din", 8, "in")
    busy = P.Var("busy", 1, "reg")
    acc = P.Var("acc", 8, "reg")
    cnt = P.Var("cnt", 3, "reg")
    done = P.Var("done", 1, "reg")
    tmp = P.Var("tmp", 8, "reg")          # private, never live across an edge
    body = [P.Loop([
        P.Await(None, initial=True, label="idle"),
        P.Assign(done, T.ZERO),
        P.Await(V(req), label="wait_req"),
        P.Assign(busy, T.ONE),
        P.Assign(cnt, T.const(0, 3)),
        P.Assign(acc, V(din)),
        P.Loop([
            P.Await(None, label="step"),
            P.Assign(tmp, T.add(V(acc), V(din))),
            P.If(T.eq(T.slice_(V(tmp), 0, 1), T.ONE),
                 [P.Assign(acc, T.xor(V(tmp), T.const(0x5A, 8)))],
                 [P.Assign(acc, V(tmp))]),
            P.Assign(cnt, T.add(V(cnt), T.const(1, 3))),
            P.If(T.eq(V(cnt), T.const(5, 3)), [P.Break()], []),
            P.If(T.land(V(req), T.eq(T.slice_(V(din), 7, 1), T.ONE)), [P.Break()], []),
        ]),
        P.Assign(busy, T.ZERO),
        P.Assign(done, T.ONE),
    ])]
    return _design("handshake", [P.Proc("hs", body)], [req, din, busy, acc, cnt, done, tmp],
                   _out(busy, acc, cnt, done))


def nonblocking():
    """Reads after a nonblocking write see the old value."""
    i = P.Var("i", 4, "in")
    a = P.Var("a", 4, "reg")
    b = P.Var("b", 4, "reg")
    body = [P.Loop([
        P.Await(None, initial=True, label="w"),
        P.Assign(a, T.add(V(a), V(i)), nb=True),
        P.Assign(b, V(a), nb=True),
    ])]
    return _design("nonblocking", [P.Proc("p", body)], [i, a, b], _out(a, b))


def two_writers():
    """Two processes write bits of one var; one of them overlaps."""
    s = P.Var("s", 2, "in")
    x = P.Var("x", 8, "reg")
    hi = [P.Loop([
        P.Await(None, initial=True, label="h"),
        P.If(T.slice_(V(s), 0, 1),
             [P.Assign(x, T.concat(T.add(T.slice_(V(x), 4, 4), T.const(1, 4)),
                                   T.slice_(V(x), 0, 4)))], []),
    ])]
    lo = [P.Loop([
        P.Await(None, initial=True, label="l"),
        P.If(T.slice_(V(s), 1, 1),
             [P.Assign(x, T.concat(T.slice_(V(x), 5, 3),
                                   T.sub(T.slice_(V(x), 0, 5), T.const(3, 5))))], []),
    ])]
    return _design("two_writers", [P.Proc("hi", hi, priority=1), P.Proc("lo", lo)], [s, x],
                   _out(x))


def rtl_fsm():
    """An always_ff-style block: one state, a case on a state register (as an
    if chain), a wide counter reloaded with the same value in several arms."""
    go = P.Var("go", 1, "in")
    ld = P.Var("ld", 8, "in")
    st = P.Var("st", 2, "reg")
    cnt = P.Var("cnt", 8, "reg")
    out = P.Var("out", 1, "reg")
    zero = T.eq(V(cnt), T.const(0, 8))

    def is_(k):
        return T.eq(V(st), T.const(k, 2))
    dec = P.Assign(cnt, T.sub(V(cnt), T.const(1, 8)), nb=True)
    body = [P.Loop([
        P.Await(None, initial=True, label="clk"),
        P.If(is_(0), [P.If(V(go), [P.Assign(st, T.const(1, 2), nb=True),
                                   P.Assign(cnt, V(ld), nb=True)], [])],
             [P.If(is_(1), [P.If(zero, [P.Assign(st, T.const(2, 2), nb=True),
                                        P.Assign(cnt, V(ld), nb=True),
                                        P.Assign(out, T.ONE, nb=True)], [dec])],
                   [P.If(is_(2), [P.If(zero, [P.Assign(st, T.const(0, 2), nb=True),
                                              P.Assign(cnt, V(ld), nb=True),
                                              P.Assign(out, T.ZERO, nb=True)], [dec])],
                         [P.Assign(st, T.const(0, 2), nb=True)])])]),
    ])]
    return _design("rtl_fsm", [P.Proc("f", body)], [go, ld, st, cnt, out], _out(st, cnt, out))


def early_wait():
    """A dispatch where some arms wait for an input (ending the cycle when it
    is low) and the others go straight on, then a common tail. The arms'
    only common successor is the tail, and it has no post-dominator in the
    cycle: the tail is written once, under a join flag."""
    op = P.Var("op", 2, "in")
    rdy = P.Var("rdy", 1, "in")
    din = P.Var("din", 8, "in")
    acc = P.Var("acc", 8, "reg")
    val = P.Var("val", 8, "reg")
    n = P.Var("n", 8, "reg")

    def is_(k):
        return T.eq(V(op), T.const(k, 2))
    body = [P.Loop([
        P.Await(None, initial=True, label="top"),
        P.If(is_(0), [P.Assign(val, V(din))],
             [P.If(is_(1), [P.Await(V(rdy), label="w1"),
                            P.Assign(val, T.add(V(din), T.const(1, 8)))],
                   [P.If(is_(2), [P.Assign(val, T.xor(V(acc), V(din)))],
                         [P.Await(T.lnot(V(rdy)), label="w3"),
                          P.If(T.eq(T.slice_(V(din), 0, 1), T.ONE),
                               [P.Assign(val, V(acc))],
                               [P.Await(V(rdy), label="w4"),
                                P.Assign(val, T.const(0, 8))])])])]),
        P.Assign(acc, T.add(V(acc), V(val))),
        P.Assign(n, T.add(V(n), T.const(1, 8))),
    ])]
    return _design("early_wait", [P.Proc("p", body)], [op, rdy, din, acc, val, n],
                   _out(acc, n))


def record_fields():
    """A record filled across a wait and copied out: its high field crosses
    the second wait; its low field is written and copied out in one cycle,
    or copied out after the first wait while still at the 0 it was cleared
    to. Only the high field needs flops."""
    rdy = P.Var("rdy", 1, "in")
    go = P.Var("go", 1, "in")
    din = P.Var("din", 8, "in")
    r = P.Var("r", 16, "reg")
    o = P.Var("o", 16, "reg")
    hi = T.slice_(V(r), 8, 8)
    body = [P.Loop([
        P.Await(None, initial=True, label="top"),
        P.Assign(r, T.const(0, 16)),
        P.Await(V(rdy), label="w1"),
        P.Assign(r, T.concat(V(din), T.slice_(V(r), 0, 8))),
        P.If(T.eq(T.slice_(V(din), 0, 1), T.ONE),
             [P.Assign(o, V(r))],
             [P.Await(V(go), label="w2"),
              P.Assign(r, T.concat(hi, T.xor(V(din), hi))),
              P.Assign(o, V(r))]),
    ])]
    return _design("record_fields", [P.Proc("p", body)], [rdy, go, din, r, o], _out(o))


def bumps():
    """A counter bumped by constants in several paths, some of them in the
    same cycle (through a conditional wait whose condition holds), and read
    between the bumps. Up to 3 + 2 is added in one cycle on the static
    paths, so the offset is 3 bits wide; the 4-bit counter wraps."""
    a = P.Var("a", 1, "in")
    b = P.Var("b", 1, "in")
    rdy = P.Var("rdy", 1, "in")
    cnt = P.Var("cnt", 4, "reg")
    o = P.Var("o", 4, "reg")

    def bump(k):
        return P.Assign(cnt, T.add(V(cnt), T.const(k, 4)))
    body = [P.Loop([
        P.Await(None, initial=True, label="top"),
        P.If(V(a), [bump(1), P.Assign(o, V(cnt))],
             [P.If(V(b), [bump(3)], [])]),
        P.Await(V(rdy), label="w1"),
        P.If(V(b), [P.Assign(o, T.xor(V(cnt), V(o))), bump(1)], [bump(2)]),
    ])]
    return _design("bumps", [P.Proc("p", body)], [a, b, rdy, cnt, o], _out(cnt, o))


DESIGNS = [counters, handshake, nonblocking, two_writers, rtl_fsm, early_wait, record_fields,
           bumps]


def _run(tmp_path, design, opts):
    nl = optimize(lower(design(), opts))
    flat = emit_verilog(nl).replace(f"module {nl.name} (", f"module {nl.name}_f (")
    st = emit_structured(nl).replace(f"module {nl.name} (", f"module {nl.name}_s (")
    (tmp_path / "f.v").write_text(flat)
    (tmp_path / "s.v").write_text(st)
    (tmp_path / "tb.v").write_text(random_tb(nl))
    r = subprocess.run(["iverilog", "-o", str(tmp_path / "sim"), str(tmp_path / "tb.v"),
                        str(tmp_path / "f.v"), str(tmp_path / "s.v")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(["vvp", "-n", str(tmp_path / "sim")], capture_output=True, text=True)
    assert "PASS" in r.stdout, r.stdout[-2000:]
    return nl, st


@pytest.mark.parametrize("design", DESIGNS, ids=lambda d: d.__name__)
@pytest.mark.parametrize("seqcorr", [False, "all"])
def test_structured_simulates_as_flat(tmp_path, design, seqcorr):
    if seqcorr:
        pytest.importorskip("pysat")
    _run(tmp_path, design, LowerOptions(seqcorr=seqcorr))


def test_removed_registers_become_wires(tmp_path):
    pytest.importorskip("pysat")
    _nl, st = _run(tmp_path, counters, LowerOptions(seqcorr="all"))
    # b is a and z is 0: no flops of their own
    assert "wire [3:0] b;" in st and "wire [3:0] z;" in st
    assert "reg [3:0] a;" in st


def test_structure_follows_the_source(tmp_path):
    _nl, st = _run(tmp_path, handshake, LowerOptions(seqcorr=False))
    assert "case (hs__state)" in st
    assert st.count("always @*") == 1
    # the private temp is block-local: no flop
    assert "tmp <=" not in st


def test_case_and_value_selector(tmp_path):
    _nl, st = _run(tmp_path, rtl_fsm, LowerOptions(seqcorr=False))
    assert "case (st)" in st
    # cnt is loaded with ld in three arms and decremented in two: a selector
    assert "case (cnt__sel)" in st and "cnt__n = ld;" in st


def test_mixed_blocking_nonblocking_is_an_error():
    a = P.Var("a", 4, "reg")
    body = [P.Loop([P.Await(None, initial=True, label="w"),
                    P.Assign(a, T.add(V(a), T.const(1, 4))),
                    P.Assign(a, V(a), nb=True)])]
    nl = optimize(lower(_design("mixed", [P.Proc("p", body)], [a], _out(a)),
                        LowerOptions(seqcorr=False)))
    with pytest.raises(LowerError, match="blocking and nonblocking"):
        emit_structured(nl)


def test_common_tail_after_waiting_arms_is_written_once(tmp_path):
    _nl, st = _run(tmp_path, early_wait, LowerOptions(seqcorr=False))
    # one copy of the tail per state the cycle can start in (top, w1, w3, w4),
    # not one per arm of the dispatch
    assert st.count("n__n = (n__n + 8'h1);") <= 4, st


def test_bits_dead_or_constant_across_edges_get_no_flop(tmp_path):
    nl, st = _run(tmp_path, record_fields, LowerOptions(seqcorr=False))
    # r[7:0] is never live across an edge except after w1, where it is 0
    assert any("r 8/16 bits" in line for line in nl.report), nl.report
    assert "r__ff[15:8]" in st and "r__ff[7:0]" not in st and "r__ff[0]" not in st, st


@pytest.mark.parametrize("design", DESIGNS, ids=lambda d: d.__name__)
def test_bit_liveness_simulates_as_without(tmp_path, monkeypatch, design):
    """The flat netlist with bits dead or constant across edges dropped
    simulates as the one that keeps them."""
    from zuspec.synth.proc import lower as L
    new = optimize(lower(design(), LowerOptions(seqcorr=False)))
    real = L._dead_private
    monkeypatch.setattr(L, "_dead_private", lambda *a, **k: (real(*a, **k)[0], {}))
    old = optimize(lower(design(), LowerOptions(seqcorr=False)))
    (tmp_path / "f.v").write_text(
        emit_verilog(new).replace(f"module {new.name} (", f"module {new.name}_f ("))
    (tmp_path / "s.v").write_text(
        emit_verilog(old).replace(f"module {old.name} (", f"module {old.name}_s ("))
    (tmp_path / "tb.v").write_text(random_tb(new))
    r = subprocess.run(["iverilog", "-o", str(tmp_path / "sim"), str(tmp_path / "tb.v"),
                        str(tmp_path / "f.v"), str(tmp_path / "s.v")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(["vvp", "-n", str(tmp_path / "sim")], capture_output=True, text=True)
    assert "PASS" in r.stdout, r.stdout[-2000:]


def test_constant_bumps_add_to_a_narrow_offset(tmp_path):
    _nl, st = _run(tmp_path, bumps, LowerOptions(seqcorr=False))
    assert "reg [2:0] cnt__off;" in st, st
    assert "cnt__n = (cnt + {1'h0, cnt__off});" in st, st
    assert "(cnt__n + " not in st, st
