"""Per-pass combinational equivalence (zuspec.synth.proc.equiv)."""
import copy

from zuspec.synth.proc import term as T
from zuspec.synth.proc.equiv import check_equiv
from zuspec.synth.proc.lower import Netlist, Reg


def _nl(regs, outputs=(), wires=()):
    return Netlist("m", [("clk", 1), ("rst", 1), ("en", 1), ("d", 8), ("x", 8)],
                   list(outputs), list(regs), list(wires), [], "clk", "rst")


def _held(name="r"):
    """r <= en ? d : r; output o = r."""
    r = T.var(name, 8)
    nl = _nl([Reg(name, 8, 0, T.ite(T.var("en", 1), T.var("d", 8), r))], [("o", r)])
    return nl


def test_terms():
    a = T.var("a", 8)
    assert check_equiv(T.xor(a, a), T.const(0, 8)).equal
    r = check_equiv(T.add(a, T.const(1, 8)), T.add(a, T.const(2, 8)))
    assert r.status == "differ" and "a" in r.counterexample


def test_identical_netlists():
    nl = _held()
    assert check_equiv(nl, copy.deepcopy(nl)).equal


def test_wrong_mux_arms():
    nl = _held()
    bad = copy.deepcopy(nl)
    r = bad.regs[0]
    r.next = T.ite(T.var("en", 1), r.next.args[2], r.next.args[1])
    res = check_equiv(nl, bad)
    assert res.status == "differ" and res.points == ["reg r"]
    assert res.counterexample["d"] != res.counterexample["r"]


def test_wrong_slice():
    x = T.var("x", 8)
    nl = _nl([], [("o", T.slice_(x, 1, 4))])
    bad = _nl([], [("o", T.slice_(x, 2, 4))])
    res = check_equiv(nl, bad)
    assert res.status == "differ" and res.points == ["output o"]


def test_dropped_enable():
    nl = _held()
    bad = copy.deepcopy(nl)
    bad.regs[0].next = T.var("d", 8)
    res = check_equiv(nl, bad)
    assert res.status == "differ" and res.counterexample["en"] == 0


def test_wire_renamed_apart():
    # the same wire name with different definitions on the two sides
    d, x = T.var("d", 8), T.var("x", 8)
    nl = _nl([], [("o", T.var("w", 8))], [("w", T.add(d, x))])
    ok = _nl([], [("o", T.var("w", 8))], [("w", T.add(x, d))])
    bad = _nl([], [("o", T.var("w", 8))], [("w", T.sub(d, x))])
    assert check_equiv(nl, ok).equal
    res = check_equiv(nl, bad)
    assert res.status == "differ" and "wire w" in res.points


def _two_copies(next_b):
    """a <= d; b <= next_b; output o = a ^ b."""
    a, b = T.var("a", 8), T.var("b", 8)
    return _nl([Reg("a", 8, 0, T.var("d", 8)), Reg("b", 8, 0, next_b)], [("o", T.xor(a, b))])


def _merge_b_into_a(nl):
    after = copy.deepcopy(nl)
    a = T.var("a", 8)
    after.regs = [r for r in after.regs if r.name != "b"]
    after.outputs = [("o", T.xor(a, a))]
    after.record_subst({T.var("b", 8): a})
    return after


def test_register_correspondence():
    nl = _two_copies(T.var("d", 8))
    assert check_equiv(nl, _merge_b_into_a(nl)).equal


def test_wrong_register_correspondence():
    nl = _two_copies(T.not_(T.var("d", 8)))
    res = check_equiv(nl, _merge_b_into_a(nl))
    assert res.status == "differ" and res.points == ["subst b"]
    # without the induction step the merge looks fine (o is 0 either way)
    assert check_equiv(nl, _merge_b_into_a(nl), induct=False).equal


def test_dead_register_bits():
    # u is read by nothing observable: the cone-of-influence pass may make
    # its next value its reset value
    nl = _held()
    nl.regs.append(Reg("u", 8, 3, T.var("x", 8)))
    after = copy.deepcopy(nl)
    after.regs[1].next = T.const(3, 8)
    assert check_equiv(nl, after).equal
    # but not a bit something reads
    nl.outputs.append(("p", T.slice_(T.var("u", 8), 0, 1)))
    after.outputs.append(("p", T.slice_(T.var("u", 8), 0, 1)))
    res = check_equiv(nl, after)
    assert res.status == "differ" and res.points == ["reg u[0:0]"]


# ------------------------------------------------ bounded check, pass checking
from zuspec.synth.proc import lower as L
from zuspec.synth.opt import passes as OP
from zuspec.synth.proc.equiv import PassCheckError, check_bounded, verify_passes


def test_bounded():
    nl = _two_copies(T.var("d", 8))
    res = check_bounded(nl, _merge_b_into_a(nl), k=4)
    assert res.equal and res.notes[0].startswith("bounded")
    bad = _two_copies(T.not_(T.var("d", 8)))
    res = check_bounded(bad, _merge_b_into_a(bad), k=4)
    # equal in cycle 0 (both reset), differs from cycle 1
    assert res.status == "differ" and res.points[0] == "cycle 1 output o"
    assert check_bounded(bad, _merge_b_into_a(bad), k=1).equal
    assert res.cycles == 1


def test_bounded_partial_depth():
    # checked cycle by cycle: a spent budget still reports the depth reached
    nl = _two_copies(T.var("d", 8))
    res = check_bounded(nl, _merge_b_into_a(nl), k=4, timeout_s=0.0)
    assert res.status == "unknown" and res.cycles == 0
    assert "equal for 0 of 4 cycles" in res.notes[-1]
    assert check_bounded(nl, _merge_b_into_a(nl), k=4).cycles == 4


def test_bounded_reachable_only():
    # s counts 0,1,2,0,..; t mirrors it one-hot-free as s+1 mod 3: t never 3,
    # so o = (s == 3) is 0 on every reachable state but not by one step
    s = T.var("s", 2)
    wrap = T.ite(T.eq(s, T.const(2, 2)), T.const(0, 2), T.add(s, T.const(1, 2)))
    nl = _nl([Reg("s", 2, 0, wrap)], [("o", T.eq(s, T.const(3, 2)))])
    after = _nl([Reg("s", 2, 0, wrap)], [("o", T.ZERO)])
    assert check_equiv(nl, after).status == "differ"
    assert check_bounded(nl, after, k=6).equal


def _opt_netlist():
    """Held register r (output), a duplicate r2 read by p, a dead u."""
    nl = _held()
    r2 = T.var("r2", 8)
    nl.regs.append(Reg("r2", 8, 0, T.ite(T.var("en", 1), T.var("d", 8), r2)))
    nl.regs.append(Reg("u", 8, 3, T.var("x", 8)))
    nl.outputs.append(("p", T.slice_(r2, 0, 4)))
    return nl


def _optimize(nl, **opt):
    o = dict(reg_corr=True, seqcorr=False, obsmerge=False)
    o.update(opt)
    return L.optimize(nl, L.LowerOptions(**o))


def test_optimize_verified(monkeypatch):
    monkeypatch.delenv("ZSP_VERIFY_PASSES", raising=False)
    with verify_passes():
        nl = _optimize(_opt_netlist())
    lines = [s for s in nl.report if s.startswith("verify ")]
    assert lines and all(": equal" in s for s in lines), nl.report
    assert {r.name for r in nl.regs} == {"r"}
    # off: no checks
    nl = _optimize(_opt_netlist())
    assert not [s for s in nl.report if s.startswith("verify ")]


def test_optimize_verified_env(monkeypatch):
    monkeypatch.setenv("ZSP_VERIFY_PASSES", "1")
    nl = _optimize(_opt_netlist())
    assert [s for s in nl.report if s.startswith("verify coi")]


def test_seqcorr_verified():
    with verify_passes():
        nl = _optimize(_opt_netlist(), seqcorr="all", reg_corr=False)
    assert [s for s in nl.report if s.startswith("verify seqcorr")], nl.report


def test_wrong_pass_caught(monkeypatch):
    coi = OP._coi

    def bad_coi(nl):
        coi(nl)
        for r in nl.regs:                   # drops r's enable
            if r.name == "r":
                r.next = T.var("d", 8)
        return True
    monkeypatch.setattr(OP, "_coi", bad_coi)
    monkeypatch.delenv("ZSP_VERIFY_PASSES", raising=False)
    with verify_passes():
        try:
            _optimize(_opt_netlist())
        except PassCheckError as e:
            assert e.pass_name == "coi" and e.result.points == ["reg r"]
        else:
            assert False, "the wrong pass was not caught"
    # unchecked, the wrong pass goes through
    _optimize(_opt_netlist())


def test_wrong_merge_caught(monkeypatch):
    def bad_corr(nl):                       # merges u (x) into r
        if not any(r.name == "u" for r in nl.regs):
            return False
        OP._subst_all(nl, {T.var("u", 8): T.var("r", 8)})
        nl.regs = [r for r in nl.regs if r.name != "u"]
        return True
    monkeypatch.setattr(OP, "_reg_corr", bad_corr)
    nl = _opt_netlist()
    nl.outputs.append(("q", T.var("u", 8)))
    with verify_passes():
        try:
            _optimize(nl)
        except PassCheckError as e:
            assert e.pass_name == "reg_corr" and e.result.points == ["subst u"]
        else:
            assert False, "the wrong merge was not caught"
