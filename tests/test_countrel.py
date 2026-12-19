"""proc.countrel (fw-hdl-gpform 17.2): a second count of a stream, read only
as ``!= 0``, becomes a declared predicate over the first count and a hold
bit; the rewrite is kept only when proved equal."""
from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.countrel import CountRel, count_relation
from zuspec.synth.proc.lower import lower
from zuspec.synth.proc.seqequiv import prove
from zuspec.synth.proc.equiv import check_bounded

W = 6


def _design(m_in=False, act2=False):
    # go: out <= n, in <= n + n[0]; per step (out != 0 && !stall) both count down;
    # act = in != 0  (in == out + e, e = n[0] held over the command)
    clk, rst, go, stall = (P.Var("clk", 1, "in"), P.Var("rst", 1, "in"), P.Var("go", 1, "in"),
                           P.Var("stall", 1, "in"))
    n = P.Var("n", W, "in")
    m = P.Var("m", 1, "in")      # m_in: the extra bit is an input (== n[0] by contract)
    a2 = P.Var("act2", 1)        # act2: a second copy of act (dropped as a declared term)
    out, inl, act = P.Var("out_left", W), P.Var("in_left", W + 1), P.Var("act", 1)
    V = lambda v: T.var(v.name, v.w)          # noqa: E731
    step = T.and_(T.ne(V(out), T.const(0, W)), T.not_(V(stall)))
    load_in = T.add(T.zext(V(n), W + 1), T.zext(V(m) if m_in else T.slice_(V(n), 0, 1), W + 1))
    loop = [P.Assign(act, T.ne(V(inl), T.const(0, W + 1))),
            *([P.Assign(a2, T.ne(V(inl), T.const(0, W + 1)))] if act2 else []),
            P.If(V(go), [P.Assign(out, V(n)), P.Assign(inl, load_in)],
                 [P.If(step, [P.Assign(out, T.sub(V(out), T.const(1, W))),
                              P.Assign(inl, T.sub(V(inl), T.const(1, W + 1)))], [])]),
            P.Await(None, label="tick")]
    body = [P.Await(None, initial=True, label="top"), P.Loop(body=loop)]
    return P.Design("d", clk, rst,
                    ports=[P.Port("out_o", W, "out", out), P.Port("act_o", 1, "out", act)] +
                    ([P.Port("act2_o", 1, "out", a2)] if act2 else []),
                    vars=[clk, rst, go, stall, n, out, inl, act] + ([m] if m_in else []) +
                    ([a2] if act2 else []), procs=[P.Proc("p", body)])


def _rel(nz_ok=True, value=True, **kw):
    e = T.var("extra", 1)
    nz0 = T.ne(T.var("out_left", W), T.const(0, W))
    return CountRel(reg="in_left", flag="extra", flag_w=1,
                    load=T.slice_(T.var("n", W), 0, 1),
                    nz=T.or_(nz0, e) if nz_ok else nz0,
                    value=T.add(T.zext(T.var("out_left", W), W + 1), T.zext(e, W + 1))
                    if value else None, **kw)


def test_count_replaced_and_proved():
    base = lower(_design())
    nl, notes = count_relation(base, [_rel()])
    assert notes == ["in_left: replaced by extra"], notes
    assert "in_left" not in {r.name for r in nl.regs}
    assert "extra" in {r.name for r in nl.regs}
    # without the value hint correspondence cannot close it; bounded check from reset
    assert prove(lower(_design()), nl).status == "unknown"
    assert check_bounded(lower(_design()), nl, k=10).status != "differ"


def test_wrong_declaration_refused():
    base = lower(_design())
    nl, notes = count_relation(base, [_rel(nz_ok=False)])
    assert nl is base
    assert notes[0].startswith("in_left: refused: differ"), notes


def test_value_read_refused():
    base = lower(_design())
    base.outputs.append(("in_o", T.var("in_left", W + 1)))
    nl, notes = count_relation(base, [_rel()])
    assert nl is base and "read other than" in notes[0], notes


def test_explicit_load_condition():
    # when: e loads where in_left does (go), not found from in_left's next
    nl, notes = count_relation(lower(_design()), [_rel(when=T.var("go", 1))])
    assert notes == ["in_left: replaced by extra"], notes
    base = lower(_design())
    nl, notes = count_relation(base, [_rel(when=T.var("stall", 1))])
    assert nl is base and notes[0].startswith("in_left: refused: differ"), notes


def test_environment_contract():
    # in_left loads n + m; the declaration's load n[0] holds only when m == n[0]
    base = lower(_design(m_in=True))
    nl, notes = count_relation(base, [_rel()])
    assert nl is base and notes[0].startswith("in_left: refused: differ"), notes
    rel = _rel(assume={"m": T.slice_(T.var("n", W), 0, 1)}, assume_note="m == n[0]")
    nl, notes = count_relation(base, [rel])
    assert notes == ["in_left: replaced by extra (assumes m == n[0])"], notes
    assert "m" in dict(nl.inputs)     # the contract is for the proof only


def test_drop_second_register():
    base = lower(_design(act2=True))
    nl, notes = count_relation(base, [_rel(drop={"act2": T.var("act", 1)})])
    assert notes == ["in_left: replaced by extra"], notes
    assert not {"in_left", "act2"} & {r.name for r in nl.regs}
    nl, notes = count_relation(base, [_rel(drop={"act2": T.not_(T.var("act", 1))})])
    assert nl is base and "refused" in notes[0], notes


def test_bounded_only():
    nl, notes = count_relation(lower(_design()), [_rel(value=False)], bounded_k=10)
    assert notes == ["in_left: replaced by extra (bounded k=10, not proved)"], notes
    base = lower(_design())
    nl, notes = count_relation(base, [_rel(nz_ok=False)], bounded_k=10)
    assert nl is base and notes[0].startswith("in_left: refused: bounded k=10: differ"), notes


def test_kinduction_with_invariants(tmp_path):
    # in_left == out_left + extra: with it (and the kept registers equal) the
    # equivalence is 1-inductive; a false invariant is refused (17.2c)
    il, ol, e = T.var("in_left", W + 1), T.var("out_left", W), T.var("extra", 1)
    good = T.eq(il, T.add(T.zext(ol, W + 1), T.zext(e, W + 1)))
    nl, notes = count_relation(lower(_design()), [_rel(value=False, invariants=[("cnt", good)])],
                               sby_dir=str(tmp_path))
    assert notes[0].startswith("in_left: replaced by extra (k-induction depth 3, 1 invariants"), notes
    base = lower(_design())
    bad = T.eq(il, T.zext(ol, W + 1))
    nl, notes = count_relation(base, [_rel(value=False, invariants=[("bad", bad)])],
                               sby_dir=str(tmp_path / "bad"))
    assert nl is base and notes[0].startswith("in_left: refused: k-induction: FAIL"), notes
