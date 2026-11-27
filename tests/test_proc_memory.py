"""Storage binding: an array var bound to a memory (LowerOptions.memories).

The word-level array terms (term.aread/awrite) are checked against a model of
a packed array; a bound design is simulated flat against structured, and
against the same design with the array as logic (expanded)."""
import random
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


# ------------------------------------------------------------------ terms
def _elems(val, n, ew):
    return [(val >> (e * ew)) & ((1 << ew) - 1) for e in range(n)]


def _pack(es, ew):
    return sum(x << (e * ew) for e, x in enumerate(es))


def _ev(t, env):
    """*t* with the vars of *env* (name -> value) substituted: a constant."""
    m = {T.var(n, w): T.const(v, w) for n, (v, w) in env.items()}
    r = T.substitute(t, m)
    assert r.is_const, T.to_str(r)
    return r.val


@pytest.mark.parametrize("n,ew,iw", [(8, 4, 3), (8, 4, 5), (5, 3, 4), (300, 2, 10)])
def test_array_terms_match_a_packed_array(n, ew, iw):
    """aread/awrite, their logic form, and a read of a write (forwarding),
    against a list model: out of range a read is 0 and a write is dropped."""
    rng = random.Random(n * 31 + iw)
    a, i, j, x = T.var("a", n * ew), T.var("i", iw), T.var("j", iw), T.var("x", ew)
    rd, wr = T.aread(a, i, ew), T.awrite(a, i, x)
    rd_wr = T.aread(T.awrite(a, i, x), j, ew)
    assert rd.op == "aread" and wr.op == "awrite" and rd_wr.op == "ite"
    forms = [(rd, T.expand_arrays(rd)), (wr, T.expand_arrays(wr)),
             (rd_wr, T.expand_arrays(rd_wr))]
    for _ in range(60):
        av = rng.getrandbits(n * ew)
        iv = rng.randrange(min(1 << iw, n + 3))
        jv = iv if rng.random() < 0.3 else rng.randrange(min(1 << iw, n + 3))
        xv = rng.getrandbits(ew)
        env = {"a": (av, n * ew), "i": (iv, iw), "j": (jv, iw), "x": (xv, ew)}
        es = _elems(av, n, ew)
        ws = list(es)
        if iv < n:
            ws[iv] = xv
        want = [es[iv] if iv < n else 0, _pack(ws, ew), ws[jv] if jv < n else 0]
        for (t, lt), w in zip(forms, want):
            assert _ev(t, env) == w and _ev(lt, env) == w


def test_constant_index_stays_word_level_on_a_var():
    a = T.var("a", 32)
    assert T.aread(a, T.const(2, 3), 4).op == "aread"
    assert T.expand_arrays(T.aread(a, T.const(2, 3), 4)) is T.slice_(a, 8, 4)


# ------------------------------------------------------------------ designs
def _design(name, body, vars_, outs):
    clk = P.Var("clk", 1, "in")
    rst = P.Var("rst", 1, "in")
    ports = [P.Port(v.name + "_o", v.w, "out", v) for v in outs]
    return P.Design(name, clk, rst, ports=ports, vars=[clk, rst] + vars_,
                    procs=[P.Proc("p", body)])


def regfile(twice: bool = False):
    """An 8 x 4-bit array: read before the write, after it (same cycle), and
    after a conditional wait, which continues the cycle when it holds. The
    write's and the second read's indexes are 4 bits wide, so they can be
    out of range (the write is dropped, the read gives 0). *twice*:
    a second write after the wait, so a cycle can write twice."""
    we = P.Var("we", 1, "in")
    wa = P.Var("wa", 4, "in")
    wd = P.Var("wd", 4, "in")
    ra = P.Var("ra", 3, "in")
    rb = P.Var("rb", 4, "in")
    rdy = P.Var("rdy", 1, "in")
    m = P.Var("m", 32, "reg", init=0x76543210)
    o1, o2, o3 = (P.Var(f"o{k}", 4, "reg") for k in (1, 2, 3))

    def rd(i):
        return T.aread(V(m), i, 4)
    body = [P.Loop([
        P.Await(None, initial=True, label="top"),
        P.Assign(o1, rd(V(ra))),
        P.If(V(we), [P.Assign(m, T.awrite(V(m), V(wa), V(wd)))], []),
        P.Assign(o2, rd(V(rb))),
        P.Await(V(rdy), label="w1"),
        P.Assign(o3, rd(T.add(V(ra), T.const(1, 3)))),
    ] + ([P.If(T.lnot(V(we)), [P.Assign(m, T.awrite(V(m), V(ra), V(wd)))], [])]
         if twice else []))]
    return _design("regfile2" if twice else "regfile", body,
                   [we, wa, wd, ra, rb, rdy, m, o1, o2, o3], [o1, o2, o3])


def _sim(tmp_path, a: str, b: str, nl, resets=True):
    (tmp_path / "f.v").write_text(a)
    (tmp_path / "s.v").write_text(b)
    (tmp_path / "tb.v").write_text(random_tb(nl, resets=resets))
    r = subprocess.run(["iverilog", "-o", str(tmp_path / "sim"), str(tmp_path / "tb.v"),
                        str(tmp_path / "f.v"), str(tmp_path / "s.v")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(["vvp", "-n", str(tmp_path / "sim")], capture_output=True, text=True)
    assert "PASS" in r.stdout, r.stdout[-2000:]


def _named(text, nl, tag):
    return text.replace(f"module {nl.name} (", f"module {nl.name}_{tag} (")


@needs_iverilog
def test_bound_structured_simulates_as_flat(tmp_path):
    nl = optimize(lower(regfile(), LowerOptions(seqcorr=False, memories=("m",))))
    assert any(r.startswith("memory m: 8 x 4 bits") for r in nl.report), nl.report
    assert not any(r.name == "m" for r in nl.regs)
    st = emit_structured(nl)
    flat = emit_verilog(nl)
    for text in (st, flat):
        assert "reg [3:0] m [0:7];" in text
        # the write's element number is 4 bits: out of range, no write
        assert "if (!rst && m__we && m__wa < 4'd8) m[m__wa] <= m__wd;" in text, text
    _sim(tmp_path, _named(flat, nl, "f"), _named(st, nl, "s"), nl)


@needs_iverilog
def test_bound_simulates_as_logic(tmp_path):
    """The memory has no reset, so they agree from the first reset on, with
    no reset later (the memory starts as the var's reset value in
    simulation)."""
    mem = optimize(lower(regfile(), LowerOptions(seqcorr=False, memories=("m",))))
    logic = optimize(lower(regfile(), LowerOptions(seqcorr=False)))
    assert not logic.mems and any(r.name == "m" for r in logic.regs)
    _sim(tmp_path, _named(emit_structured(mem), mem, "f"),
         _named(emit_structured(logic), logic, "s"), mem, resets=False)


@needs_iverilog
def test_two_writes_in_a_cycle_are_not_bound(tmp_path):
    nl = optimize(lower(regfile(twice=True), LowerOptions(seqcorr=False, memories=("m",))))
    assert "memory m: not bound, a cycle can write it twice (one write port)" in nl.report
    assert not nl.mems
    _sim(tmp_path, _named(emit_verilog(nl), nl, "f"), _named(emit_structured(nl), nl, "s"), nl)


def test_seqcorr_skips_a_netlist_with_memories():
    nl = optimize(lower(regfile(), LowerOptions(seqcorr="all", memories=("m",))))
    assert nl.mems and "seqcorr/obsmerge skipped: the netlist has memories" in nl.report
