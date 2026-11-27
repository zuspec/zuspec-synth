"""One shifter for the exclusive shifts of a selection (proc.shiftshare).

The design is an ALU-like selection on ``op``: ``<<``, ``>>`` and ``>>>``
of ``a`` by ``n``, and ``<<`` of ``b`` by ``a[3:0]`` (another operand and
amount), between arms without shifts. The amount is 4 bits on 8-bit operands,
so amounts of 8 and more are covered. All four share one 9-bit arithmetic
right shift; the design must behave as before (random inputs, simulated
against the design without the pass). Two selections where sharing would be
wrong are left alone: two shifts on one path, and an arm that assigns a var
another arm's shift reads."""
import re
import shutil
import subprocess

import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.cosim import random_tb
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.lower import LowerOptions, lower, optimize
from zuspec.synth.proc.shiftshare import share_shifts

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")


def V(v: P.Var) -> T.Term:
    return T.var(v.name, v.w)


def C(x: int, w: int) -> T.Term:
    return T.const(x, w)


def _chain(sel: T.Term, arms, default):
    """``if (sel == 0) arms[0] else if (sel == 1) arms[1] ... else default``."""
    out = default
    for k in reversed(range(len(arms))):
        out = [P.If(T.eq(sel, C(k, sel.w)), arms[k], out)]
    return out


def design(kind: str = "alu"):
    op = P.Var("op", 3, "in")
    a = P.Var("a", 8, "in")
    b = P.Var("b", 8, "in")
    alt = P.Var("alt", 1, "in")
    r = P.Var("r", 8, "reg")
    q = P.Var("q", 8, "reg")
    c = P.Var("c", 8, "reg")
    n = T.slice_(V(b), 0, 4)
    if kind == "alu":
        tree = _chain(V(op), [
            [P.Assign(r, T.add(V(a), V(b)))],
            [P.Assign(r, T.shl(V(a), n))],
            [P.Assign(r, T.ite(V(alt), T.ashr(V(a), n), T.lshr(V(a), n)))],
            [P.Assign(q, V(a)), P.Assign(r, T.shl(V(b), T.slice_(V(a), 0, 4)))],
        ], [P.Assign(r, T.xor(V(a), V(b)))])
    elif kind == "two_on_a_path":
        tree = _chain(V(op), [
            [P.Assign(r, T.shl(V(a), n)), P.Assign(q, T.lshr(V(a), n))],
        ], [P.Assign(r, V(b))])
    else:                                   # an arm assigns what a shift reads
        tree = _chain(V(op), [
            [P.Assign(c, T.not_(V(a))), P.Assign(r, T.lshr(V(a), n))],
            [P.Assign(r, T.shl(V(c), n))],
        ], [P.Assign(r, V(b))])
    body = [P.Loop([P.Await(None, initial=True, label="top")] + tree)]
    clk = P.Var("clk", 1, "in")
    rst = P.Var("rst", 1, "in")
    outs = [r, q, c]
    ports = [P.Port(v.name + "_o", v.w, "out", v) for v in outs]
    return P.Design(f"ss_{kind}", clk, rst, ports=ports,
                    vars=[clk, rst, op, a, b, alt] + outs, procs=[P.Proc("p", body)])


def _lower(d):
    return optimize(lower(d, LowerOptions(seqcorr=False)))


def _shifts(text):
    return len(re.findall(r"<<|>>>?", text))


def test_alu_shares_one_shifter():
    notes = []
    d = share_shifts(design(), notes)
    assert notes == ["p: a selection: 4 shifts of 8 bits (<<, >>, >>>) share one 9-bit shifter"], notes
    shifts = {t.op for s in _assigns(d.procs[0].body) for t in _all(s.value) if t.op in
              ("shl", "lshr", "ashr")}
    assert shifts == {"ashr"}
    nodes = {t for s in _assigns(d.procs[0].body) for t in _all(s.value) if t.op == "ashr"}
    assert len(nodes) == 1 and next(iter(nodes)).w == 9
    assert _shifts(emit_verilog(_lower(design()))) == 4
    assert _shifts(emit_verilog(_lower(d))) == 1


@pytest.mark.parametrize("kind", ["two_on_a_path", "operand_assigned"])
def test_left_alone(kind):
    notes = []
    d = share_shifts(design(kind), notes)
    assert notes == []
    assert emit_verilog(_lower(d)) == emit_verilog(_lower(design(kind)))


@needs_iverilog
@pytest.mark.parametrize("seed", [1, 2])
def test_simulates_as_without(tmp_path, seed):
    on = _lower(share_shifts(design()))
    off = _lower(design())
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


def _assigns(ss):
    for s in ss:
        if isinstance(s, P.Assign):
            yield s
        elif isinstance(s, P.If):
            yield from _assigns(s.then)
            yield from _assigns(s.orelse)
        elif isinstance(s, P.Loop):
            yield from _assigns(s.body)


def _all(t, seen=None):
    seen = set() if seen is None else seen
    if t in seen:
        return
    seen.add(t)
    yield t
    for x in t.args:
        yield from _all(x, seen)
