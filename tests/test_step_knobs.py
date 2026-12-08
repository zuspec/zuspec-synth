"""step_knobs: prep_ahead on a tiny step block (structure of the rewrite)."""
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
