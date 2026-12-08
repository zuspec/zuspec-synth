"""step_knobs: prep_ahead on a tiny step block (structure of the rewrite)."""
import copy
import pytest
import zuspec.ir.core as ir
from zuspec.synth.passes.step_knobs import apply_step_knobs, parse_spec


def _u(bits):
    return ir.DataTypeInt(bits=bits, signed=False)


def _f(comp, name):
    return ir.ExprRefField(base=ir.TypeExprRefSelf(),
                           index=[f.name for f in comp.fields].index(name))


def _l(name):
    return ir.ExprRefLocal(name=name)


def _c(v, w=8):
    return ir.ExprConstant(value=v, width=w)


def _asg(t, v):
    return ir.StmtAssign(targets=[t], value=v)


def _build():
    """step():
        n_state: u1 = 0; tr: u8; n_cnt: u8 = cnt
        if state == 1:
            if cnt > 4: tr = 4  else: tr = cnt     # C, computes tr
            n_state = 1
            n_cnt = cnt - tr
            out = tr
        cnt = n_cnt; state = n_state
    """
    comp = ir.DataTypeComponent(name="c", super=None, fields=[
        ir.Field(name="cnt", datatype=_u(8)),
        ir.Field(name="state", datatype=_u(1)),
        ir.Field(name="out", datatype=_u(8))])
    C = ir.StmtIf(test=ir.ExprBin(lhs=_f(comp, "cnt"), op=ir.BinOp.Gt, rhs=_c(4)),
                  body=[_asg(_l("tr"), _c(4))], orelse=[_asg(_l("tr"), _f(comp, "cnt"))])
    body = [
        ir.StmtAnnAssign(target=_l("n_state"), annotation=None, value=_c(0, 1), ir_type=_u(1)),
        ir.StmtAnnAssign(target=_l("tr"), annotation=None, value=None, ir_type=_u(8)),
        ir.StmtAnnAssign(target=_l("n_cnt"), annotation=None, value=_f(comp, "cnt"), ir_type=_u(8)),
        ir.StmtIf(test=ir.ExprBin(lhs=_f(comp, "state"), op=ir.BinOp.Eq, rhs=_c(1, 1)), body=[
            C,
            _asg(_l("n_state"), _c(1, 1)),
            _asg(_l("n_cnt"), ir.ExprBin(lhs=_f(comp, "cnt"), op=ir.BinOp.Sub, rhs=_l("tr"))),
            _asg(_f(comp, "out"), _l("tr"))], orelse=[]),
        _asg(_f(comp, "cnt"), _l("n_cnt")),
        _asg(_f(comp, "state"), _l("n_state")),
    ]
    pb = ir.ProcBlock(name="step", kind=ir.ProcKind.STEP, body=body,
                      state=["cnt", "state"], writes=[["cnt"], ["state"], ["out"]])
    comp.proc_blocks = [pb]
    ctx = ir.Context(type_m={"c": comp})
    return ctx, comp, pb, C


def _is_field(e, comp, name):
    return isinstance(e, ir.ExprRefField) and comp.fields[e.index].name == name


def test_parse_spec():
    assert parse_spec(" prep_ahead=step.tr ; prep_ahead=step.x;") == \
        [("prep_ahead", "step.tr"), ("prep_ahead", "step.x")]
    with pytest.raises(ValueError):
        parse_spec("prep_ahead")


def test_prep_ahead_rewrite():
    ctx, comp, pb, C = _build()
    assert apply_step_knobs(ctx, "prep_ahead=step.tr") == ["prep_ahead c.step.tr"]
    names = [f.name for f in comp.fields]
    assert "tr_pre" in names and "tr_pre_valid" in names
    body = pb.body
    # prep at the top (no leaf locals): tr_nx declared, valid = 1, C writing
    # tr_nx, tr_pre = tr_nx, then the derived n_cnt = cnt - tr into a register
    assert isinstance(body[0], ir.StmtAnnAssign) and body[0].target.name == "tr_nx"
    assert _is_field(body[1].targets[0], comp, "tr_pre_valid") and body[1].value.value == 1
    prep = body[2]
    assert isinstance(prep, ir.StmtIf) and prep is not C
    assert prep.body[0].targets[0].name == "tr_nx" and prep.orelse[0].targets[0].name == "tr_nx"
    assert _is_field(body[3].targets[0], comp, "tr_pre") and body[3].value.name == "tr_nx"
    assert _is_field(body[4].targets[0], comp, "tr_pre_n_cnt")
    assert body[4].value.rhs.name == "tr_nx"
    # the if body is now one gate on valid
    top_if = [s for s in body if isinstance(s, ir.StmtIf)][-1]
    assert len(top_if.body) == 1
    gate = top_if.body[0]
    assert _is_field(gate.test, comp, "tr_pre_valid")
    assert isinstance(gate.body[0], ir.StmtAssign) and gate.body[0].targets[0].name == "tr"
    assert _is_field(gate.body[0].value, comp, "tr_pre")
    # n_cnt (alias of cnt, copied back) clears valid right after its write
    i = next(i for i, s in enumerate(gate.body)
             if isinstance(s, ir.StmtAssign) and isinstance(s.targets[0], ir.ExprRefLocal)
             and s.targets[0].name == "n_cnt")
    assert _is_field(gate.body[i].value, comp, "tr_pre_n_cnt")
    assert _is_field(gate.body[i + 1].targets[0], comp, "tr_pre_valid")
    assert gate.body[i + 1].value.value == 0
    # stall cycle: only the next-state assignment (constant-default local) runs;
    # not the register write `out = tr`, not n_cnt
    stall = [(s.targets[0].name if isinstance(s.targets[0], ir.ExprRefLocal) else None)
             for s in gate.orelse]
    assert "n_state" in stall and "n_cnt" not in stall and None not in stall
    # the copy back `cnt = n_cnt` does not clear valid
    cb = next(i for i, s in enumerate(body)
              if isinstance(s, ir.StmtAssign) and _is_field(s.targets[0], comp, "cnt"))
    assert not _is_field(body[cb + 1].targets[0], comp, "tr_pre_valid")
    # reset clears valid; the new registers are written by the block
    assert _is_field(pb.reset_body[-1].targets[0], comp, "tr_pre_valid")
    assert ["tr_pre"] in pb.writes and ["tr_pre_valid"] in pb.writes


def test_unknown_target_is_an_error():
    ctx, _, _, _ = _build()
    with pytest.raises(ValueError):
        apply_step_knobs(ctx, "prep_ahead=step.nope")
    with pytest.raises(ValueError):
        apply_step_knobs(ctx, "carry_select=step.tr")


def _eval_body(comp, body, env):
    """Run a straight-line/if step body on Python ints; assignments wrap to
    the target's declared width."""
    widths = {s.target.name: s.ir_type.bits for lst in [body] for s in lst
              if isinstance(s, ir.StmtAnnAssign)}
    ops = {ir.BinOp.Add: lambda x, y: x + y, ir.BinOp.Sub: lambda x, y: x - y,
           ir.BinOp.BitAnd: lambda x, y: x & y, ir.BinOp.BitOr: lambda x, y: x | y,
           ir.BinOp.LShift: lambda x, y: x << y, ir.BinOp.RShift: lambda x, y: x >> y,
           ir.BinOp.NotEq: lambda x, y: int(x != y)}

    def name(e):
        return e.name if isinstance(e, ir.ExprRefLocal) else comp.fields[e.index].name

    def ev(e):
        if isinstance(e, ir.ExprConstant):
            return e.value
        if isinstance(e, ir.ExprBin):
            return ops[e.op](ev(e.lhs), ev(e.rhs))
        return env[name(e)]

    def run(stmts):
        for s in stmts:
            if isinstance(s, ir.StmtIf):
                run(s.body if ev(s.test) else s.orelse)
            elif isinstance(s, ir.StmtAssign):
                n = name(s.targets[0])
                w = widths.get(n) or comp.fields[s.targets[0].index].datatype.bits
                env[n] = ev(s.value) & ((1 << w) - 1)
    run(body)
    return env


@pytest.mark.parametrize("op", [ir.BinOp.Add, ir.BinOp.Sub])
@pytest.mark.parametrize("k,lo", [(6, 3), (8, 4), (6, None)])
def test_carry_select_values(op, k, lo):
    """t = a +/- b (a: u8, b < 2**k) gives the same t for every a, b."""
    comp = ir.DataTypeComponent(name="c", super=None, fields=[
        ir.Field(name="a", datatype=_u(8)), ir.Field(name="t", datatype=_u(8))])
    body = [ir.StmtAnnAssign(target=_l("b"), annotation=None, value=None, ir_type=_u(10)),
            _asg(_f(comp, "t"), ir.ExprBin(lhs=_f(comp, "a"), op=op, rhs=_l("b")))]
    pb = ir.ProcBlock(name="step", kind=ir.ProcKind.STEP, body=body, state=["a"], writes=[["t"]])
    comp.proc_blocks = [pb]
    ctx = ir.Context(type_m={"c": comp})
    spec = f"carry_select=step.t,k={k}" + (f",lo={lo}" if lo else "")
    assert apply_step_knobs(ctx, spec) == ["carry_select c.step.t"]
    assert not any(isinstance(s, ir.StmtAssign) and isinstance(s.value, ir.ExprBin)
                   and s.value.op == op and _is_field(s.targets[0], comp, "t") for s in pb.body)
    # b's assignment is the test's input: drop it from the run, set b directly
    for a in range(256):
        for b in range(1 << k):
            env = _eval_body(comp, pb.body, {"a": a, "b": b})
            want = (a + b if op == ir.BinOp.Add else a - b) & 0xff
            assert env["t"] == want, (a, b)


def test_carry_select_bad_spec():
    ctx, _, _, _ = _build()
    with pytest.raises(ValueError):
        apply_step_knobs(ctx, "carry_select=step.n_cnt")      # no k
    with pytest.raises(ValueError):
        apply_step_knobs(ctx, "carry_select=step.n_state,k=4")  # not a + b


def test_prep_ahead_per_branch():
    """per_branch: the derived register tr_pre_n_cnt is set in both branches
    of the prep, after tr_nx, and not after the prep."""
    ctx, comp, pb, _ = _build()
    assert apply_step_knobs(ctx, "prep_ahead=step.tr,per_branch") == ["prep_ahead c.step.tr"]
    prep = next(s for s in pb.body if isinstance(s, ir.StmtIf)
                and any(isinstance(x, ir.StmtAssign) and isinstance(x.targets[0], ir.ExprRefLocal)
                        and x.targets[0].name == "tr_nx" for x in s.body))
    for br in (prep.body, prep.orelse):
        assert [x.targets[0].name if isinstance(x.targets[0], ir.ExprRefLocal)
                else comp.fields[x.targets[0].index].name for x in br] == ["tr_nx", "tr_pre_n_cnt"]
    assert not any(isinstance(s, ir.StmtAssign) and _is_field(s.targets[0], comp, "tr_pre_n_cnt")
                   for s in pb.body)


def test_prep_ahead_fold_values():
    """per_branch,fold: with nx = 16 - x, x = r & 15 (nx: u5), each derived
    value folded by _fold_nx equals the original for every r, y (u8)."""
    from zuspec.synth.passes.step_knobs import _fold_nx
    B = lambda l, o, r: ir.ExprBin(lhs=l, op=o, rhs=r)
    S, A = ir.BinOp.Sub, ir.BinOp.Add
    T8 = lambda e: ir.ExprCast(target_type=_u(8), value=e)
    xd = ir.StmtAnnAssign(target=_l("x"), annotation=None, ir_type=_u(8),
                          value=B(_l("r"), ir.BinOp.BitAnd, _c(15)))
    top = {"x": (0, xd)}
    v = B(_c(16), S, _l("x"))
    exprs = [B(_l("r"), A, _l("nx")), B(_l("y"), S, _l("nx")),
             B(T8(_l("nx")), S, _c(1)), B(B(T8(_l("nx")), A, _l("y")), S, _c(1))]
    ops = {A: lambda a, b: a + b, S: lambda a, b: a - b, ir.BinOp.BitAnd: lambda a, b: a & b,
           ir.BinOp.BitOr: lambda a, b: a | b}

    def ev(e, env):
        if isinstance(e, ir.ExprConstant):
            return e.value
        if isinstance(e, ir.ExprCast):
            return ev(e.value, env) & ((1 << e.target_type.bits) - 1)
        if isinstance(e, ir.ExprBin):
            return ops[e.op](ev(e.lhs, env), ev(e.rhs, env))
        return env[e.name]

    def has_nx(e):
        return any(isinstance(x, ir.ExprRefLocal) and x.name == "nx"
                   for x in [e] + [getattr(e, f) for f in ("lhs", "rhs", "value") if hasattr(e, f)]) \
            or any(has_nx(getattr(e, f)) for f in ("lhs", "rhs", "value")
                   if isinstance(getattr(e, f, None), ir.Expr))
    for e in exprs:
        f = _fold_nx(copy.deepcopy(e), "nx", v, _u(5), top)
        assert not has_nx(f)
        for r in range(256):
            for y in range(0, 256, 7):
                env = {"r": r, "y": y, "x": r & 15}
                env["nx"] = (16 - env["x"]) & 31
                assert ev(f, env) & 0xff == ev(e, env) & 0xff, (e, r, y)
    # nx too narrow to hold 16 - x: left alone
    for e in exprs:
        assert has_nx(_fold_nx(copy.deepcopy(e), "nx", v, _u(4), top))


def _build_fifo():
    """step():  (go, x are inputs set before each cycle)
        nx: u8 = x + 1
        if go == 1:  mem[wp] = nx;  wp = wp + 1
        x = nx   (a reader of x after the if)
    """
    comp = ir.DataTypeComponent(name="f", super=None, fields=[
        ir.Field(name="mem", datatype=ir.DataTypeArray(element_type=_u(8), size=4)),
        ir.Field(name="wp", datatype=_u(2)),
        ir.Field(name="go", datatype=_u(1)),
        ir.Field(name="x", datatype=_u(8))])
    sub = lambda: ir.ExprSubscript(value=_f(comp, "mem"), slice=_f(comp, "wp"))
    body = [
        ir.StmtAnnAssign(target=_l("nx"), annotation=None,
                         value=ir.ExprBin(lhs=_f(comp, "x"), op=ir.BinOp.Add, rhs=_c(1)), ir_type=_u(8)),
        ir.StmtIf(test=ir.ExprBin(lhs=_f(comp, "go"), op=ir.BinOp.Eq, rhs=_c(1, 1)), body=[
            _asg(sub(), _l("nx")),
            _asg(_f(comp, "wp"), ir.ExprBin(lhs=_f(comp, "wp"), op=ir.BinOp.Add, rhs=_c(1, 2)))],
            orelse=[]),
        _asg(_f(comp, "x"), _l("nx")),
    ]
    pb = ir.ProcBlock(name="step", kind=ir.ProcKind.STEP, body=body,
                      state=["mem", "wp", "x"], writes=[["mem"], ["wp"], ["x"]])
    comp.proc_blocks = [pb]
    return ir.Context(type_m={"f": comp}), comp, pb


def _run_fifo(comp, pb, gos):
    """Cycle-run the block (reset_body first); returns mem/wp after each cycle."""
    ops = {ir.BinOp.Add: lambda x, y: x + y, ir.BinOp.Eq: lambda x, y: int(x == y)}
    env = {f.name: ([0] * f.datatype.size if isinstance(f.datatype, ir.DataTypeArray) else 0)
           for f in comp.fields}
    width = {f.name: (f.datatype.element_type if isinstance(f.datatype, ir.DataTypeArray)
                      else f.datatype).bits for f in comp.fields}

    def ev(e):
        if isinstance(e, ir.ExprConstant):
            return e.value
        if isinstance(e, ir.ExprBin):
            return ops[e.op](ev(e.lhs), ev(e.rhs))
        if isinstance(e, ir.ExprSubscript):
            return ev(e.value)[ev(e.slice)]
        if isinstance(e, ir.ExprRefLocal):
            return env[e.name]
        return env[comp.fields[e.index].name]

    def run(stmts):
        for s in stmts:
            if isinstance(s, ir.StmtIf):
                run(s.body if ev(s.test) else s.orelse)
            elif isinstance(s, (ir.StmtAssign, ir.StmtAnnAssign)):
                t = s.targets[0] if isinstance(s, ir.StmtAssign) else s.target
                if isinstance(s, ir.StmtAnnAssign):
                    width[t.name] = s.ir_type.bits
                    if s.value is None:
                        continue
                if isinstance(t, ir.ExprSubscript):
                    n = comp.fields[t.value.index].name
                    env[n][ev(t.slice)] = ev(s.value) & ((1 << width[n]) - 1)
                else:
                    n = t.name if isinstance(t, ir.ExprRefLocal) else comp.fields[t.index].name
                    env[n] = ev(s.value) & ((1 << width[n]) - 1)
    run(pb.reset_body or [])
    out = []
    for g in gos:
        env["go"] = g
        run(pb.body)
        out.append((list(env["mem"]), env["wp"]))
    return out


def test_delay_write_values():
    gos = [1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0]
    _, comp, pb = _build_fifo()
    ref = _run_fifo(comp, pb, gos)
    ctx, comp, pb = _build_fifo()
    assert apply_step_knobs(ctx, "delay_write=step.mem") == ["delay_write f.step.mem"]
    names = [f.name for f in comp.fields]
    assert "mem_dly_we" in names and "mem_dly_0" in names and "mem_dly_1" not in names
    got = _run_fifo(comp, pb, gos)
    assert got[1:] == ref[:-1]    # same writes, same order, one cycle later


def test_delay_write_second_writer_is_an_error():
    ctx, comp, pb = _build_fifo()
    pb.body.append(_asg(_f(comp, "wp"), _c(0, 2)))
    with pytest.raises(ValueError, match="outside the delayed if"):
        apply_step_knobs(ctx, "delay_write=step.mem")
    with pytest.raises(ValueError, match="no step block"):
        apply_step_knobs(_build_fifo()[0], "delay_write=step.nosuch")
