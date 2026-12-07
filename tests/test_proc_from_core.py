"""proc.from_core: core IR task code -> process IR (fw-hdl
run-lowering-plan.md P2), and what the as-written engine and the lowering
make of it. End to end (fe-sv, be-sv, Verilator against the class model):
fw-hdl-fe-sv tests/e2e/test_run_lower.py."""
import pytest

import zuspec.ir.core as ir
from zuspec.synth.proc import sched
from zuspec.synth.proc import term as T
from zuspec.synth.proc.from_core import Exprs, FromCoreError, Val, Xing, task_design
from zuspec.synth.proc import ir as P
from zuspec.synth.proc.lower import lower


def U(w):
    return ir.DataTypeInt(bits=w, signed=False)


S32 = ir.DataTypeInt(bits=32, signed=True)


def C(v, w=0):
    return ir.ExprConstant(value=v, width=w)


def L(n):
    return ir.ExprRefLocal(name=n)


def F(i):
    return ir.ExprRefField(base=ir.TypeExprRefSelf(), index=i)


def B(a, op, b):
    return ir.ExprBin(lhs=a, op=op, rhs=b)


def X(name):
    return ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=name)])


def _exprs(env, comp=None):
    comp = comp or ir.DataTypeComponent(name="c", super=None)
    vals = {n: Val(T.var(n, w), s) for n, (w, s) in env.items()}
    return Exprs(comp, vals.get, lambda i: None, "t")


def _cval(t):
    assert t.is_const, t
    return t.val


# ------------------------------------------------------------------ sizing
def test_context_width_keeps_the_carry():
    ex = _exprs({})
    e = B(C(0xff, 8), ir.BinOp.Add, C(1, 8))
    assert _cval(ex.assign_value(e, 9)) == 0x100      # 9-bit target: the carry
    assert _cval(ex.assign_value(e, 8)) == 0
    # a comparison's operands are sized together: (a + b) > a at 9 bits
    big = B(e, ir.BinOp.Gt, C(0xff, 8))
    assert _cval(ex.val(big).t) == 0                   # self-determined: 8 bits


def test_signedness():
    ex = _exprs({})
    neg = ir.ExprUnary(op=ir.UnaryOp.USub, operand=C(1))     # int -1
    assert _cval(ex.val(B(neg, ir.BinOp.Lt, C(3))).t) == 1   # signed compare
    # with an unsigned operand the compare is unsigned: 32'hffffffff > 3
    assert _cval(ex.val(B(neg, ir.BinOp.Lt, C(3, 8))).t) == 0
    # a signed 8-bit value sign-extends into a wider signed context
    ex = _exprs({"s": (8, True)})
    t = ex.assign_value(B(L("s"), ir.BinOp.Add, C(0)), 16)
    assert T.substitute(t, {T.var("s", 8): T.const(0x80, 8)}).val == 0xff80


def test_function_inlined_with_a_table_and_early_return():
    tab = ir.ProcConst(name="TAB", datatype=U(2), left=0, right=3, values=[3, 2, 1, 0])
    # rev(x): y[i] = x[TAB[i]]; if (x == 0) return 5; return y
    body = [ir.StmtAnnAssign(target=L("y"), annotation=ir.ExprRefUnresolved(name=""),
                             ir_type=U(4)),
            ir.StmtAnnAssign(target=L("i"), annotation=ir.ExprRefUnresolved(name=""),
                             value=C(0), ir_type=S32),
            ir.StmtFor(target=L("i"), iter=ir.ExprCall(
                func=ir.ExprRefUnresolved(name="range"), args=[C(0), C(4), C(1)]),
                body=[ir.StmtAssign(targets=[ir.ExprSubscript(value=L("y"), slice=L("i"))],
                                    value=ir.ExprSubscript(value=L("x"), slice=ir.ExprSubscript(
                                        value=ir.ExprRefParam(name="TAB"), slice=L("i"))))]),
            ir.StmtIf(test=B(L("x"), ir.BinOp.Eq, C(0)), body=[ir.StmtReturn(value=C(5))]),
            ir.StmtReturn(value=L("y"))]
    f = ir.Function(name="rev", args=ir.Arguments(args=[ir.Arg(arg="x", datatype=U(4))]),
                    body=body, returns=U(4))
    comp = ir.DataTypeComponent(name="c", super=None)
    comp.proc_funcs = [f]
    comp.proc_consts = [tab]
    ex = _exprs({"a": (4, False)}, comp)
    t = ex.val(ir.ExprCall(func=L("rev"), args=[L("a")])).t
    for a in range(16):
        r = T.substitute(t, {T.var("a", 4): T.const(a, 4)})
        exp = 5 if a == 0 else sum(((a >> b) & 1) << (3 - b) for b in range(4))
        assert _cval(r) == exp, a
    # a table read at a run-time index is a mux
    m = ex.val(ir.ExprSubscript(value=ir.ExprRefParam(name="TAB"), slice=L("a"))).t
    assert [_cval(T.substitute(m, {T.var("a", 4): T.const(k, 4)})) for k in range(6)] == \
        [3, 2, 1, 0, 0, 0]


# ------------------------------------------------------------------ the task
def _comp():
    """inq: fw_from_sync of 8 bits, outq: fw_to_sync of 16 (their ports as
    the crossing lowering leaves them), and a field sum."""
    def port(n, w, out):
        return ir.FieldInOut(name=n, datatype=U(w), is_out=out,
                             direction=ir.SignalDirection.OUTPUT if out
                             else ir.SignalDirection.INPUT)
    fields = [port("inq_valid", 1, True), port("inq_ready", 1, False),
              port("inq_data", 8, True), port("inq_wait", 1, False),
              port("outq_valid", 1, False), port("outq_ready", 1, True),
              port("outq_data", 16, False), ir.Field(name="sum", datatype=U(16))]
    comp = ir.DataTypeComponent(name="acc", super=None, fields=fields)
    xs = {"inq": Xing("inq", ir.SyncXingDir.FROM_SYNC, 8, 1,
                      {"valid": 0, "ready": 1, "data": 2, "wait": 3}),
          "outq": Xing("outq", ir.SyncXingDir.TO_SYNC, 16, 1,
                       {"valid": 4, "ready": 5, "data": 6})}
    return comp, xs


def _decl(n, dt, v=None):
    return ir.StmtAnnAssign(target=L(n), annotation=ir.ExprRefUnresolved(name=""),
                            value=v, ir_type=dt)


def _call(x, m, *args):
    return ir.StmtExpr(expr=ir.ExprAwait(value=ir.ExprCall(
        func=ir.ExprAttribute(value=X(x), attr=m), args=list(args))))


def _tick(n=1):
    return ir.StmtExpr(expr=ir.ExprCall(func=L("tick"), args=[L("this"), C(n)]))


def _task(rounds=16, tick=False):
    """forever { inq.get(d); y = sum; for (i < rounds) { y += d; [tick] }
    sum = y; outq.put(y); }"""
    inner = [ir.StmtAugAssign(target=L("y"), op=ir.AugOp.Add, value=L("d"))]
    if tick:
        inner.append(_tick())
    loop = [_call("inq", "get", L("d")),
            ir.StmtAssign(targets=[L("y")], value=F(7)),
            _decl("i", S32, C(0)),
            ir.StmtFor(target=L("i"), iter=ir.ExprCall(func=ir.ExprRefUnresolved(name="range"),
                                                       args=[C(0), C(rounds), C(1)]),
                       body=inner),
            ir.StmtAssign(targets=[F(7)], value=L("y")),
            _call("outq", "put", L("y"))]
    body = [_decl("d", U(8)), _decl("y", U(16)),
            ir.StmtWhile(test=C(True), body=loop)]
    return ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", body=body, lower=True)


def _lower(rounds, tick):
    comp, xs = _comp()
    td = task_design(comp, _task(rounds, tick), xs)
    d = sched.schedule(td.design, "as-written")
    return td, lower(d)


def test_waitless_loop_is_unrolled_into_one_cycle():
    # Three states: the first (at reset), the get's wait, the put's wait.
    # The 16 adds are in the cycle of the get: no index register.
    td, nl = _lower(16, False)
    (pi,) = nl.procs
    assert len(pi.states) == 3, [s.label for s in pi.states]
    regs = {r.name for r in nl.regs}
    assert "run_i" not in regs, regs
    assert {"sum", "run_inq_qv", "run_inq_w", "run_outq_qv", "run_outq_qd"} <= regs, regs
    assert td.written == {7} and set(td.drives) == {1, 3, 4, 6}


def test_tick_loop_is_a_counter_and_one_round():
    # A tick per round: a loop over cycles, its index a 5-bit counter
    # (0..16), one add in the datapath, one more state (the tick).
    td, nl = _lower(16, True)
    (pi,) = nl.procs
    assert len(pi.states) == 4, [s.label for s in pi.states]
    regs = {r.name: r for r in nl.regs}
    assert regs["run_i"].w == 5

    assert _adds16(nl) == 1


def _adds16(nl):
    seen = set()

    def adds(t):
        if t in seen:
            return 0
        seen.add(t)
        return (t.op == "add" and t.w == 16) + sum(adds(a) for a in t.args)
    return sum(adds(r.next) for r in nl.regs)


@pytest.mark.parametrize("per", [1, 2, 4])
@pytest.mark.parametrize("local", [False, True])
def test_tick_every_n_rounds(per, local):
    # fw_des's form: if ((i + 1) % per == 0 && i != 15) tick(this). A loop
    # over cycles of `per` rounds (per adds, not 16), the last cycle leaving
    # before its tick; the index a 5-bit counter.
    comp, xs = _comp()
    b = _task(16, False)
    f = b.body[2].body[3]
    assert isinstance(f, ir.StmtFor)
    # `per` as a constant, or as fw_des has it, a local set once: int n = per
    nexp = L("n") if local else C(per)
    if local:
        b.body.insert(0, _decl("n", S32, C(per)))
    cond = ir.ExprBool(op=ir.BoolOp.And, values=[
        B(B(B(L("i"), ir.BinOp.Add, C(1)), ir.BinOp.Mod, nexp), ir.BinOp.Eq, C(0)),
        B(L("i"), ir.BinOp.NotEq, C(15))])
    f.body.append(ir.StmtIf(test=cond, body=[_tick()]))
    td = task_design(comp, b, xs)
    nl = lower(sched.schedule(td.design, "as-written"))
    assert len(nl.procs[0].states) == 4
    assert _adds16(nl) == per
    assert {r.name: r.w for r in nl.regs}["run_i"] == 5


def test_errors_name_the_construct():
    comp, xs = _comp()
    b = _task()
    b.body[2].body.insert(0, ir.StmtWhile(test=B(L("y"), ir.BinOp.Gt, C(3)), body=[
        ir.StmtAugAssign(target=L("y"), op=ir.AugOp.Sub, value=C(1))]))
    with pytest.raises(FromCoreError, match="a while loop that doesn't wait"):
        task_design(comp, b, xs)
    comp, xs = _comp()
    xs["inq"].depth = 2
    with pytest.raises(FromCoreError, match="crossing 'inq' has depth 2"):
        task_design(comp, _task(), xs)
    comp, xs = _comp()
    b = _task()
    b.body[2].body[0] = _call("p", "get", L("d"))
    with pytest.raises(FromCoreError, match="'p' \\(not a crossing or a port of std's"):
        task_design(comp, b, xs)


# -- P5: std get/put ports to pins, packed structs ---------------------------
def _api_comp(api_scope="fw_hdl_std_pkg"):
    """acc with ports req (fw_get_if of req_t: {clr, d[7:0]}) and rsp
    (fw_put_if of 16 bits), no crossings; the struct in type_m."""
    req_t = ir.DataTypeStruct(name="p::req_t", super=None, packed=True, fields=[
        ir.Field(name="clr", datatype=U(1)), ir.Field(name="d", datatype=U(8))])
    comp = ir.DataTypeComponent(name="acc", super=None, fields=[
        ir.Field(name="sum", datatype=U(16))])
    comp.api_endpoints = [
        ir.ApiEndpoint(name="req", kind="port", api="fw_get_if", api_scope=api_scope,
                       api_params={"T": ir.DataTypeRef(ref_name="req_t")}),
        ir.ApiEndpoint(name="rsp", kind="port", api="fw_put_if", api_scope=api_scope,
                       api_params={"T": U(16)})]
    return comp, {"p::req_t": req_t}


def _api_task():
    """forever { req.get(r); if (r.clr) sum = 0; sum += r.d; rsp.put(sum); }"""
    rd = ir.ExprAttribute(value=L("r"), attr="d")
    loop = [_call("req", "get", L("r")),
            ir.StmtIf(test=ir.ExprAttribute(value=L("r"), attr="clr"),
                      body=[ir.StmtAssign(targets=[F(0)], value=C(0, 16))], orelse=[]),
            ir.StmtAssign(targets=[F(0)], value=B(F(0), ir.BinOp.Add, rd)),
            _call("rsp", "put", F(0))]
    body = [_decl("r", ir.DataTypeRef(ref_name="p::req_t")),
            ir.StmtWhile(test=C(True), body=loop)]
    return ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", body=body, lower=True)


def test_api_ports_become_pins():
    # The ports' pins, with the item's type for data; the task drives
    # req_ready (a get waits) and rsp_valid/rsp_data (a put waits).
    comp, tm = _api_comp()
    td = task_design(comp, _api_task(), {}, type_m=tm)
    pins = {p.name: (p.out, p.w) for p in td.pins}
    assert pins == {"req_valid": (False, 1), "req_ready": (True, 1), "req_data": (False, 9),
                    "rsp_valid": (True, 1), "rsp_ready": (False, 1), "rsp_data": (True, 16)}
    assert next(p for p in td.pins if p.name == "req_data").dtype.ref_name == "p::req_t"
    nets = {a.var.name for a in td.design.assigns}
    assert nets == {"req_ready", "rsp_valid", "rsp_data"}
    lower(sched.schedule(td.design, "as-written"))


def test_struct_fields_read_and_write():
    # r.d is bits [7:0] of r, r.clr bit 8 (the first field is the MSB); a
    # member write updates its bits only.
    comp, tm = _api_comp()
    b = _api_task()
    b.body.insert(1, _decl("q", ir.DataTypeRef(ref_name="p::req_t")))
    b.body[2].body.insert(1, ir.StmtAssign(targets=[ir.ExprAttribute(value=L("q"), attr="d")],
                                           value=C(5, 8)))
    td = task_design(comp, b, {}, type_m=tm)
    q = td.design.var("run_q")
    assert q.w == 9
    from zuspec.synth.proc.from_core import Types
    ty = Types(tm)
    assert ty.field(ir.DataTypeRef(ref_name="p::req_t"), "clr", "x")[:2] == (8, 1)
    assert ty.field(ir.DataTypeRef(ref_name="p::req_t"), "d", "x")[:2] == (0, 8)


def test_other_api_ports_are_named():
    # A port of another API (not std's get/put) that was not inlined (P6:
    # unbound, or bound to no task) is outside the subset, with its own code.
    comp, tm = _api_comp(api_scope="my_pkg")
    with pytest.raises(FromCoreError, match="FW-E-RUN-UNBOUND-API: .*API port 'req'") as e:
        task_design(comp, _api_task(), {}, type_m=tm)
    assert e.value.code == "FW-E-RUN-UNBOUND-API"


def test_a_tick_that_never_runs_is_no_wait():
    # fw_des with rounds_per_cycle 0: the tick's condition folds to false
    # for every index, so the loop doesn't wait and unrolls into one cycle.
    comp, xs = _comp()
    b = _task(rounds=4)
    loop = b.body[2].body[3]
    loop.body.append(ir.StmtIf(test=B(C(0), ir.BinOp.NotEq, C(0)), body=[_tick()], orelse=[]))
    td = task_design(comp, b, xs)
    nl = lower(sched.schedule(td.design, "as-written"))
    assert not any(r.name == "run_i" for r in nl.regs)


# -- fw-des ppa-plan Q3: the iterative shape's lowering ----------------------
def _loop_of(body, pred):
    for s in body:
        if pred(s):
            return s
        for sub in ((s.then, s.orelse) if isinstance(s, P.If)
                    else (s.body,) if isinstance(s, P.Loop) else ()):
            r = _loop_of(sub, pred)
            if r is not None:
                return r
    return None


def _tick_loop(td):
    """The loop over cycles of the task's counted loop (its index's step)."""
    return _loop_of(td.design.procs[0].body, lambda s: isinstance(s, P.Loop) and any(
        isinstance(x, P.Assign) and x.var.name == "run_i" for x in s.body)
        and any(isinstance(x, P.Await) for x in s.body))


def test_index_step_ahead_of_the_tick():
    # The index's step goes ahead of the pass's tick, so its register holds
    # the next pass's index across the edge: no adder in front of the body.
    comp, xs = _comp()
    td = task_design(comp, _task(16, True), xs)
    body = _tick_loop(td).body
    kinds = [("step" if isinstance(s, P.Assign) and s.var.name == "run_i" else
              "edge" if isinstance(s, P.Await) else "") for s in body]
    assert kinds.index("step") < kinds.index("edge"), kinds
    # the segmented form (a tick every pass but the last, fw_des's) too
    b = _task(16, False)
    f = b.body[2].body[3]
    f.body.append(ir.StmtIf(test=B(L("i"), ir.BinOp.NotEq, C(15)), body=[_tick()]))
    td = task_design(comp, b, xs)
    body = _tick_loop(td).body
    kinds = [("step" if isinstance(s, P.Assign) and s.var.name == "run_i" else
              "edge" if isinstance(s, P.Await) else "") for s in body]
    assert kinds.index("step") < kinds.index("edge"), kinds
    # not when the code after the tick reads the index
    b = _task(16, False)
    f = b.body[2].body[3]
    f.body += [_tick(), ir.StmtAugAssign(target=L("y"), op=ir.AugOp.Add, value=L("i"))]
    td = task_design(comp, b, xs)
    body = _tick_loop(td).body
    assert isinstance(body[-1], P.Assign) and body[-1].var.name == "run_i"


def test_table_read_at_a_narrow_index_folds_the_index():
    # TAB[3 - a] with a 4-bit a: a table on a's bits (no subtract), the
    # same values (0 past the end and for a negative index).
    tab = ir.ProcConst(name="TAB", datatype=U(4), left=0, right=3, values=[9, 8, 7, 6])
    comp = ir.DataTypeComponent(name="c", super=None)
    comp.proc_consts = [tab]
    ex = _exprs({"a": (4, False)}, comp)
    idx = B(C(3), ir.BinOp.Sub, ir.ExprCast(target_type=S32, value=L("a")))
    t = ex.val(ir.ExprSubscript(value=ir.ExprRefParam(name="TAB"), slice=idx)).t

    def ops(x, seen=None):
        seen = set() if seen is None else seen
        if x in seen:
            return set()
        seen.add(x)
        return {x.op}.union(*(ops(y, seen) for y in x.args))
    assert "sub" not in ops(t) and "add" not in ops(t), ops(t)
    got = [_cval(T.substitute(t, {T.var("a", 4): T.const(k, 4)})) for k in range(16)]
    assert got == [6, 7, 8, 9] + [0] * 12


def test_api_get_port_has_no_queue():
    # A get port on pins: ready is the wait flag, the item comes from the
    # pins in the cycle it is taken; no queue registers.
    comp, tm = _api_comp()
    td = task_design(comp, _api_task(), {}, type_m=tm)
    names = {v.name for v in td.design.vars}
    assert "run_req_qv" not in names and "run_req_qd" not in names, names
    ready = next(a for a in td.design.assigns if a.var.name == "req_ready")
    assert ready.value == T.var("run_req_w", 1)
    lower(sched.schedule(td.design, "as-written"))


def test_api_put_item_forwarded_from_registers():
    # rsp.put(sum): the data pin is the field's register while the put
    # waits (nothing in the wait writes it), so the item needs no register;
    # the net is observed only at the wait's await.
    comp, tm = _api_comp()
    td = task_design(comp, _api_task(), {}, type_m=tm)
    names = {v.name for v in td.design.vars}
    assert "run_rsp_qd" not in names, names
    data = next(a for a in td.design.assigns if a.var.name == "rsp_data")
    assert data.value == T.var("sum", 16)
    assert data.var.attrs.get("fw_observed_at_awaits")
    w = _loop_of(td.design.procs[0].body,
                 lambda s: isinstance(s, P.Loop) and s.post == T.var("run_rsp_qv", 1))
    (aw,) = [s for s in w.body if isinstance(s, P.Await)]
    assert aw.observe == [T.var("sum", 16)]
    # an item through a local assigned from it just before: the same
    b = _api_task()
    b.body.insert(1, _decl("y", U(16)))
    loop = b.body[2].body
    loop[-1] = _call("rsp", "put", L("y"))
    loop.insert(-1, ir.StmtAssign(targets=[L("y")], value=B(F(0), ir.BinOp.Add, C(1, 16))))
    td = task_design(comp, b, {}, type_m=tm)
    data = next(a for a in td.design.assigns if a.var.name == "rsp_data")
    assert data.value == T.add(T.var("sum", 16), T.const(1, 16)), data.value
    # two puts on the port: the queue's item register stays
    b = _api_task()
    b.body[1].body.append(_call("rsp", "put", C(7, 16)))
    td = task_design(comp, b, {}, type_m=tm)
    assert "run_rsp_qd" in {v.name for v in td.design.vars}


def test_api_put_with_several_sites_forwarded():
    # fix 4b: rsp.put(sum); rsp.put(7): a site register picks the item,
    # each wait observes its own term and the site register
    from zuspec.synth.proc.from_core import Q3_FIXES
    comp, tm = _api_comp()
    b = _api_task()
    b.body[1].body.append(_call("rsp", "put", C(7, 16)))
    td = task_design(comp, b, {}, type_m=tm, fixes=Q3_FIXES | {"4b"})
    names = {v.name for v in td.design.vars}
    assert "run_rsp_qd" not in names, names
    sel = T.var("run_rsp_site", 1)
    data = next(a for a in td.design.assigns if a.var.name == "rsp_data")
    assert data.value == T.ite(T.eq(sel, T.const(0, 1)), T.var("sum", 16),
                               T.const(7, 16)), data.value
    obs = []
    _loop_of(td.design.procs[0].body,
             lambda s: isinstance(s, P.Loop) and s.post == T.var("run_rsp_qv", 1)
             and obs.append([a.observe for a in s.body if isinstance(a, P.Await)]) and False)
    assert sorted(map(str, obs)) == sorted(map(str, [[[sel, T.var("sum", 16)]],
                                                     [[sel, T.const(7, 16)]]])), obs
    # the same item at both sites: no site register
    b = _api_task()
    b.body[1].body.append(_call("rsp", "put", F(0)))
    td = task_design(comp, b, {}, type_m=tm, fixes=Q3_FIXES | {"4b"})
    names = {v.name for v in td.design.vars}
    assert "run_rsp_qd" not in names and "run_rsp_site" not in names, names
    # an item built in steps (y = sum; y = y + 1; put(y)): taken back
    # through both writes of y, to sum + 1
    b = _api_task()
    b.body.insert(1, _decl("y", U(16)))
    loop = b.body[2].body
    loop[-1] = _call("rsp", "put", L("y"))
    loop[-1:-1] = [ir.StmtAssign(targets=[L("y")], value=F(0)),
                   ir.StmtAssign(targets=[L("y")], value=B(L("y"), ir.BinOp.Add, C(1, 16)))]
    td = task_design(comp, b, {}, type_m=tm, fixes=Q3_FIXES | {"4b"})
    data = next(a for a in td.design.assigns if a.var.name == "rsp_data")
    assert data.value == T.add(T.var("sum", 16), T.const(1, 16)), data.value


def _shadow_task():
    """_task with a tick per pass whose body adds (i == 0) and TAB[3 - i]
    (TAB: 2 bits)."""
    b = _task(4, True)
    f = b.body[2].body[3]
    f.body.insert(0, ir.StmtAugAssign(target=L("y"), op=ir.AugOp.Add, value=ir.ExprSubscript(
        value=ir.ExprRefParam(name="TAB"), slice=B(C(3), ir.BinOp.Sub, L("i")))))
    f.body.insert(0, ir.StmtIf(test=B(L("i"), ir.BinOp.Eq, C(0)), body=[
        ir.StmtAugAssign(target=L("y"), op=ir.AugOp.Add, value=C(1))]))
    return b


def test_index_init_ahead_of_the_get_and_shadows():
    # The index's constant start moves ahead of the get's wait (its register
    # already 0 in the cycle the loop starts), and values of the index alone
    # and narrower than it (i == 0, a 2-bit TAB[3 - i], the loop's test
    # i < 4) are registers set where the index is set.
    comp, xs = _comp()
    comp.proc_consts = [ir.ProcConst(name="TAB", datatype=U(2), left=0, right=3,
                                     values=[1, 2, 3, 0])]
    td = task_design(comp, _shadow_task(), xs)
    fb = td.design.procs[0].body[-1].body          # the forever loop's body
    first = [i for i, s in enumerate(fb) if isinstance(s, P.Assign) and s.var.name == "run_i"]
    wait = next(i for i, s in enumerate(fb) if isinstance(s, P.Loop))
    assert first and first[0] < wait, P.dump(td.design)
    sh = sorted(v.name for v in td.design.vars if "_sh" in v.name)
    assert len(sh) == 3, sh
    # what the loop's body reads: the shadows, not the index
    body = _tick_loop(td).body
    reads = set()
    for s in body:
        if isinstance(s, P.Assign) and s.var.name == "run_y":
            reads |= {x.name for x in T.leaves(s.value)}
        if isinstance(s, P.If):
            reads |= {x.name for x in T.leaves(s.cond)}
    reads |= {x.name for x in T.leaves(_tick_loop(td).pre)}
    assert "run_i" not in reads and set(sh) <= reads, reads
    # each shadow's reset value is its function at the index's reset value
    inits = {v.name: v.init for v in td.design.vars if v.name in sh}
    assert sorted(inits.values()) == [0, 1, 1], inits    # TAB[3]; i == 0; 0 < 4
    lower(sched.schedule(td.design, "as-written"))


def test_shadows_match_the_index_in_simulation():
    # The netlist against a reference model of the task, edge for edge: the
    # sums with the shadows are the sums with the index.
    comp, xs = _comp()
    comp.proc_consts = [ir.ProcConst(name="TAB", datatype=U(2), left=0, right=3,
                                     values=[1, 2, 3, 0])]
    td = task_design(comp, _shadow_task(), xs)
    nl = lower(sched.schedule(td.design, "as-written"))
    ins = [5, 9, 200]
    out = _drive(nl, ins)
    s, exp = 0, []
    for d in ins:
        y = s
        for i in range(4):
            y = (y + (1 if i == 0 else 0) + [1, 2, 3, 0][3 - i] + d) & 0xffff
        s = y
        exp.append(y)
    assert out == exp, (out, exp)


def _ev(t, env, wires):
    m = {}
    for x in T.leaves(t):
        if x.name in env:
            m[x] = T.const(env[x.name], x.w)
        elif x.name in wires:
            m[x] = T.const(_ev(wires[x.name], env, wires), x.w)
        else:
            m[x] = T.const(0, x.w)
    r = T.substitute(t, m)
    assert r.is_const, r
    return r.val


def _drive(nl, ins, cycles=200):
    """Cycles of netlist ``nl`` (_comp's crossings): items ``ins`` given on
    inq as the step side would (valid until taken), outq always ready; the
    items put on outq."""
    wires = dict(nl.wires)
    st = {r.name: r.init for r in nl.regs}
    k, out = 0, []
    for _ in range(cycles):
        env = dict(st)
        env.update({"__clk": 0, "__rst": 0, "outq_ready": 1, "inq_valid": int(k < len(ins)),
                    "inq_data": ins[k] if k < len(ins) else 0})
        if k < len(ins) and _ev(T.var("inq_ready", 1), env, wires):
            k += 1                        # given at this edge
        if _ev(T.var("outq_valid", 1), env, wires):
            out.append(_ev(T.var("outq_data", 16), env, wires))
        st = {r.name: _ev(r.next, env, wires) for r in nl.regs}
    return out


def test_q3_fixes_turn_off_one_at_a_time():
    # Each Q3 point fix (Q3_FIXES) can be turned off: the design loses what
    # the fix gives and still lowers (fw-des synthesis-algorithms-plan P0).
    from zuspec.synth.proc.from_core import Q3_FIXES, Q3_FIXES_DEFAULT
    from zuspec.synth.passes.run_lower import RunLowerOptions
    assert Q3_FIXES == {"1a", "1b", "2", "3a", "3b", "3c"}
    # fw-des G1: 1a, 1b, 3a retired (off by default; passes do them);
    # D1.5.2: 3c back on (rpc1 Fmax)
    assert RunLowerOptions().q3_fix == Q3_FIXES_DEFAULT == {"2", "3b", "3c"}
    assert RunLowerOptions().retime_iv

    def off(f):
        return Q3_FIXES - {f}

    # 1a: the index's step stays after the tick
    comp, xs = _comp()
    td = task_design(comp, _task(16, True), xs, fixes=off("1a"))
    body = _tick_loop(td).body
    assert isinstance(body[-1], P.Assign) and body[-1].var.name == "run_i"
    lower(sched.schedule(td.design, "as-written"))
    # 1b: no folded table, the subtract stays ahead of the read
    tab = ir.ProcConst(name="TAB", datatype=U(4), left=0, right=3, values=[9, 8, 7, 6])
    c = ir.DataTypeComponent(name="c", super=None)
    c.proc_consts = [tab]
    ex = _exprs({"a": (4, False)}, c)
    ex.fold_tables = False
    idx = B(C(3), ir.BinOp.Sub, ir.ExprCast(target_type=S32, value=L("a")))
    t = ex.val(ir.ExprSubscript(value=ir.ExprRefParam(name="TAB"), slice=idx)).t
    got = [_cval(T.substitute(t, {T.var("a", 4): T.const(k, 4)})) for k in range(16)]
    assert got == [6, 7, 8, 9] + [0] * 12
    assert "sub" in {x.op for x in _walk(t)}
    # 2: a get port on pins has a queue; the put's item has a register
    comp, tm = _api_comp()
    td = task_design(comp, _api_task(), {}, type_m=tm, fixes=off("2"))
    names = {v.name for v in td.design.vars}
    assert {"run_req_qv", "run_req_qd", "run_rsp_qd"} <= names, names
    lower(sched.schedule(td.design, "as-written"))
    # 3a, 3b: the index's start stays after the wait; no shadows
    comp, xs = _comp()
    comp.proc_consts = [ir.ProcConst(name="TAB", datatype=U(2), left=0, right=3,
                                     values=[1, 2, 3, 0])]
    td = task_design(comp, _shadow_task(), xs, fixes=off("3a"))
    fb = td.design.procs[0].body[-1].body
    first = [i for i, s in enumerate(fb) if isinstance(s, P.Assign) and s.var.name == "run_i"]
    wait = next(i for i, s in enumerate(fb) if isinstance(s, P.Loop))
    assert not first or first[0] > wait, P.dump(td.design)
    td = task_design(comp, _shadow_task(), xs, fixes=off("3b"))
    assert not [v.name for v in td.design.vars if "_sh" in v.name]
    lower(sched.schedule(td.design, "as-written"))


def _walk(x, seen=None):
    seen = set() if seen is None else seen
    if x not in seen:
        seen.add(x)
        yield x
        for y in x.args:
            yield from _walk(y, seen)


def test_source_lines_reach_the_states_and_assignments():
    # A front end's Loc on a statement becomes the 'file:line' of what it
    # lowers to: the get's wait state, the assignment of sum.
    comp, xs = _comp()
    task = _task(16, False)
    loop = task.body[-1].body
    loop[0].loc = ir.Loc(file="/src/t.py", line=10, pos=1)
    loop[4].loc = ir.Loc(file="/src/t.py", line=14, pos=1)
    td = task_design(comp, task, xs)
    nl = lower(sched.schedule(td.design, "as-written"))
    (pi,) = nl.procs
    assert "t.py:10" in [s.loc for s in pi.states], [s.loc for s in pi.states]

    def assigns(ss):
        for s in ss:
            if isinstance(s, P.Assign):
                yield s
            for b in ("then", "orelse", "body"):
                yield from assigns(getattr(s, b, None) or [])
    locs = {s.var.name: s.loc for p in td.design.procs for s in assigns(p.body)}
    assert locs.get("sum") == "t.py:14", locs


def test_loop_annotations_become_attrs():
    # (* fw_ii = 1 *) forever / (* fw_unroll, fw_stage = "c" *) for: the
    # fw_* annotations of a source loop are the attrs of its proc loop.
    def ann(n, v):
        return ir.Annotation(type_qname=n, values={"value": v})
    comp, xs = _comp()
    task = _task(4, False)
    fe = task.body[-1]
    fe.annotations = [ann("fw_ii", 1), ann("other", 2)]
    fr = next(s for s in fe.body if isinstance(s, ir.StmtFor))
    fr.annotations = [ann("fw_unroll", 1), ann("fw_stage", "c")]
    td = task_design(comp, task, xs)
    body = td.design.procs[0].body
    outer = _loop_of(body, lambda s: isinstance(s, P.Loop) and s.attrs.get("fw_ii") == 1)
    assert outer is not None and outer.attrs == {"fw_ii": 1}
    inner = _loop_of(outer.body, lambda s: isinstance(s, P.Loop) and s.trip == 4)
    assert inner.attrs == {"fw_unroll": 1, "fw_stage": "c"}
    assert "(* fw_ii=1 *)" in P.dump(td.design)


def test_loop_attrs_option_sets_source_loops():
    # RunLowerOptions.loop_attrs: the same attrs from outside the source,
    # by loop path; a name given replaces the source's
    from zuspec.synth.passes.run_lower import set_loop_attrs
    comp, xs = _comp()
    task = _task(4, False)
    task.body[-1].annotations = [ir.Annotation(type_qname="fw_ii", values={"value": 2})]
    set_loop_attrs(task, "0:fw_ii=1; 0.0:fw_unroll,fw_stage=c")
    td = task_design(comp, task, xs)
    outer = _loop_of(td.design.procs[0].body, lambda s: isinstance(s, P.Loop) and "fw_ii" in s.attrs)
    assert outer.attrs == {"fw_ii": 1}
    inner = _loop_of(outer.body, lambda s: isinstance(s, P.Loop) and s.trip == 4)
    assert inner.attrs == {"fw_unroll": 1, "fw_stage": "c"}
    with pytest.raises(ValueError, match="no loop '0.1'"):
        set_loop_attrs(task, "0.1:fw_ii=1")


def test_held_get_local_is_the_queue_item():
    # fix 4a: d's only write is inq.get(d), so d is the queue's item
    # register: no copy, the queue loads only while the get waits (ready
    # = w && !qv), so the item holds until the next get
    from zuspec.synth.proc.from_core import Q3_FIXES
    comp, xs = _comp()
    td = task_design(comp, _task(16, True), xs, fixes=Q3_FIXES | {"4a"})
    names = {v.name for v in td.design.vars}
    assert "run_d" not in names and "run_inq_qd" in names, names
    ready = next(a for a in td.design.assigns if a.var.name == "inq_ready")
    assert ready.value == T.and_(T.var("run_inq_w", 1), T.not_(T.var("run_inq_qv", 1)))
    nl = lower(sched.schedule(td.design, "as-written"))
    assert "run_d" not in {r.name for r in nl.regs}
    # off: the copy stays, ready = !qv
    td = task_design(comp, _task(16, True), xs)
    assert "run_d" in {v.name for v in td.design.vars}
    # d also written in the loop: the copy stays
    b = _task(16, True)
    b.body[2].body.insert(1, ir.StmtAugAssign(target=L("d"), op=ir.AugOp.Add, value=C(1)))
    td = task_design(comp, b, xs, fixes=Q3_FIXES | {"4a"})
    names = {v.name for v in td.design.vars}
    assert "run_d" in names, names
    ready = next(a for a in td.design.assigns if a.var.name == "inq_ready")
    assert ready.value == T.not_(T.var("run_inq_qv", 1))


def test_step_xing_locals_defaulted_ahead_of_reset_guard():
    # fix 4d: a step's crossing block wraps its body in if (!rst); a local
    # set only in there would hold in reset (a latch). _local_defaults gives
    # each declared local, also one declared in a nested if, a 0 first
    from zuspec.synth.proc.from_core import KNOWN_FIXES
    from zuspec.synth.passes.sync_xing_lower import _local_defaults
    assert "4d" in KNOWN_FIXES
    ann = lambda n, w: ir.StmtAnnAssign(target=ir.ExprRefLocal(name=n),
                                       annotation=ir.ExprRefUnresolved(name=""),
                                       value=C(1, w), ir_type=U(w))
    body = [ir.StmtIf(test=C(1, 1), body=[
        ann("s", 8),
        ir.StmtIf(test=C(0, 1), body=[ann("c", 9), ann("s", 8)], orelse=[])], orelse=[])]
    got = _local_defaults(body)
    assert [d.target.name for d in got] == ["s", "c"]
    assert all(isinstance(d.value, ir.ExprCast) and d.value.value.value == 0 for d in got)
    assert got[1].ir_type.bits == 9


def _get_put_task():
    """forever { req.get(r); n = n + r.d; rsp.put(n); rsp.put(r.d); }"""
    rd = ir.ExprAttribute(value=L("r"), attr="d")
    loop = [_call("req", "get", L("r")),
            ir.StmtAssign(targets=[L("n")], value=B(L("n"), ir.BinOp.Add, rd)),
            _call("rsp", "put", L("n")),
            _call("rsp", "put", rd)]
    body = [_decl("r", ir.DataTypeRef(ref_name="p::req_t")), _decl("n", U(16)),
            ir.StmtWhile(test=C(True), body=loop)]
    return ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", body=body, lower=True)


def test_unread_reset_values_dropped():
    # fix 4e: a register no cycle out of the reset state reads before writing
    # (the get's target r; the local n, set to 0 by its declaration after the
    # initial wait) has no reset: its next value goes to a step block with no
    # reset branch. A register read first (the put queue's valid, the state)
    # keeps its reset. Fix off: one step block, everything reset
    from zuspec.synth.proc.from_core import KNOWN_FIXES, Q3_FIXES_DEFAULT
    from zuspec.synth.proc.lower import LowerOptions
    from zuspec.synth.passes.run_lower import RunLowerOptions, lower_runs
    assert "4e" in KNOWN_FIXES
    comp, tm = _api_comp()
    td = task_design(comp, _get_put_task(), {}, type_m=tm, fixes=Q3_FIXES_DEFAULT)
    for on in (False, True):
        nl = lower(sched.schedule(td.design, "as-written"), LowerOptions(noreset_unread=on))
        nr = {r.name for r in nl.regs if r.noreset}
        assert nr == ({"run_r", "run_n"} if on else set()), nr
    assert (RunLowerOptions(q3_fix=Q3_FIXES_DEFAULT | {"4e"}).lower_options().noreset_unread
            and not RunLowerOptions().lower_options().noreset_unread)

    def steps(fixes):
        comp, tm = _api_comp()
        comp.task_blocks = [_get_put_task()]
        lower_runs(comp, {}, RunLowerOptions(q3_fix=fixes), type_m=tm)
        out = {}
        for b in comp.proc_blocks:
            if b.kind == ir.ProcKind.STEP:
                w: set = set()
                for s in b.reset_body:
                    if isinstance(s, ir.StmtAssign):
                        w |= {comp.fields[x.index].name for x in s.targets
                              if hasattr(x, "index")}
                out[b.name] = ({p[0] for p in b.writes}, w)
        return out
    off = steps(Q3_FIXES_DEFAULT)
    assert set(off) == {"run"}, off
    writes, rst = off["run"]
    assert {"run_r", "run_n", "run__state"} <= writes and rst == writes, off
    on = steps(Q3_FIXES_DEFAULT | {"4e"})
    assert set(on) == {"run", "run_d"}, on
    assert on["run_d"] == ({"run_r", "run_n"}, set()), on
    assert on["run"][0] == writes - {"run_r", "run_n"} and on["run"][1] == on["run"][0], on


def test_get_reads_registered_item():
    # fix 4c: inq's queue loads at the edge (nonblocking), so the code after
    # inq.get(d) reads the queue register: inq_data reaches only the queue
    # item's next value. Off: an item given at this edge is taken in the
    # same cycle, so other registers (d, y) read inq_data too (the bypass)
    from zuspec.synth.proc.from_core import KNOWN_FIXES, Q3_FIXES
    assert "4c" in KNOWN_FIXES

    def readers(fixes):
        comp, xs = _comp()
        td = task_design(comp, _task(16, True), xs, fixes=fixes)
        nl = lower(sched.schedule(td.design, "as-written"))
        wires = dict(nl.wires)

        def reads(t, seen=()):
            for x in T.leaves(t):
                if x.name == "inq_data":
                    return True
                if x.name in wires and x.name not in seen \
                        and reads(wires[x.name], seen + (x.name,)):
                    return True
            return False
        return ({r.name for r in nl.regs if reads(r.next)}
                | {n for n, t in nl.outputs if reads(t)})
    assert readers(Q3_FIXES) - {"run_inq_qd"}, readers(Q3_FIXES)
    assert readers(Q3_FIXES | {"4c"}) == {"run_inq_qd"}, readers(Q3_FIXES | {"4c"})


def _access_task():
    """An inlined wb-style access: m__reqs (fw_put_if, 8 b), m__rsps
    (fw_get_if with a slot, 8 b); forever { m__reqs.put(sum);
    m__rsps.get(r); sum = r; }"""
    comp = ir.DataTypeComponent(name="eng", super=None, fields=[
        ir.Field(name="sum", datatype=U(8))])
    comp.api_endpoints = [
        ir.ApiEndpoint(name="m__reqs", kind="port", api="fw_put_if",
                       api_scope="fw_hdl_std_pkg", api_params={"T": U(8)}),
        ir.ApiEndpoint(name="m__rsps", kind="port", api="fw_get_if",
                       api_scope="fw_hdl_std_pkg", api_params={"T": U(8), "slot": 1})]
    loop = [_call("m__reqs", "put", F(0)), _call("m__rsps", "get", L("r")),
            ir.StmtAssign(targets=[F(0)], value=L("r"))]
    body = [_decl("r", U(8)), ir.StmtWhile(test=C(True), body=loop)]
    return comp, ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", body=body,
                              lower=True)


def _wb(nl, lat, cycles=60):
    """Cycles of ``nl`` (_access_task) against wb_initiator's step side: a
    cycle runs while reqs_valid && rsps_ready; ``lat`` cycles in, the
    request is taken and the response (its item + 3) given at one edge.
    The items taken, with the cycle each was taken in."""
    wires = dict(nl.wires)
    st = {r.name: r.init for r in nl.regs}
    n, out = 0, []
    for c in range(cycles):
        env = dict(st)
        env.update({"__clk": 0, "__rst": 0, "m__reqs_ready": 0, "m__rsps_valid": 0,
                    "m__rsps_data": 0})
        cyc = _ev(T.var("m__reqs_valid", 1), env, wires) \
            and _ev(T.var("m__rsps_ready", 1), env, wires)
        n = n + 1 if cyc else 0
        if cyc and n > lat:
            d = _ev(T.var("m__reqs_data", 8), env, wires)
            env.update({"m__reqs_ready": 1, "m__rsps_valid": 1, "m__rsps_data": (d + 3) & 255})
            out.append((d, c))
            n = 0
        st = {r.name: _ev(r.next, env, wires) for r in nl.regs}
    return out


def _held_comp():
    """cfg: a held fw_from_sync of 8 bits (ports valid, ready, data, busy);
    outq: fw_to_sync of 16."""
    def port(n, w, out):
        return ir.FieldInOut(name=n, datatype=U(w), is_out=out,
                             direction=ir.SignalDirection.OUTPUT if out
                             else ir.SignalDirection.INPUT)
    fields = [port("cfg_valid", 1, True), port("cfg_ready", 1, False),
              port("cfg_data", 8, True), port("cfg_busy", 1, False),
              port("outq_valid", 1, False), port("outq_ready", 1, True),
              port("outq_data", 16, False)]
    comp = ir.DataTypeComponent(name="hc", super=None, fields=fields)
    xs = {"cfg": Xing("cfg", ir.SyncXingDir.FROM_SYNC, 8, 1,
                      {"valid": 0, "ready": 1, "data": 2, "busy": 3}, held=True),
          "outq": Xing("outq", ir.SyncXingDir.TO_SYNC, 16, 1,
                       {"valid": 4, "ready": 5, "data": 6})}
    return comp, xs


def _held_task(write=False):
    """forever { cfg.get(c); tick; outq.put(c); outq.put(c + 1); cfg.done(); }"""
    loop = [_call("cfg", "get", L("c")), _tick(), _call("outq", "put", L("c")),
            _call("outq", "put", B(L("c"), ir.BinOp.Add, C(1))), _call("cfg", "done")]
    if write:
        loop.insert(1, ir.StmtAssign(targets=[L("c")], value=C(0)))
    body = [_decl("c", U(8)), ir.StmtWhile(test=C(True), body=loop)]
    return ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", body=body, lower=True)


def test_held_crossing_reads_in_place():
    # S2b (held-crossing.md): a fw_from_sync_held has no queue and the get's
    # local no register: c reads cfg_data in place. busy rises at the take
    # and falls after done(); the producer holds data while busy (here
    # it drives 0xEE when it gives nothing, so a stale read would show)
    from zuspec.synth.proc.from_core import Q3_FIXES_DEFAULT
    comp, xs = _held_comp()
    td = task_design(comp, _held_task(), xs, fixes=Q3_FIXES_DEFAULT)
    names = {v.name for v in td.design.vars}
    assert not {"run_cfg_qv", "run_cfg_qd", "run_c"} & names, names
    assert set(td.drives) == {1, 3, 4, 6}
    nl = lower(sched.schedule(td.design, "as-written"))
    assert sum(r.w for r in nl.regs if r.name.startswith("run_cfg")) == 2, \
        [(r.name, r.w) for r in nl.regs]            # w and busy only
    wires = dict(nl.wires)
    st = {r.name: r.init for r in nl.regs}
    items, k, hv, out, busy = [5, 9, 200], 0, 0, [], []
    for _ in range(80):
        env = dict(st)
        b = _ev(T.var("cfg_busy", 1), env, wires)
        give = k < len(items) and not b
        env.update({"__clk": 0, "__rst": 0, "outq_ready": 1, "cfg_valid": int(give),
                    "cfg_data": hv if b else (items[k] if give else 0xEE)})
        busy.append(b)
        if _ev(T.var("outq_valid", 1), env, wires):
            out.append(_ev(T.var("outq_data", 16), env, wires))
        if give and _ev(T.var("cfg_ready", 1), env, wires):
            hv, k = items[k], k + 1               # taken at this edge
        st = {r.name: _ev(r.next, env, wires) for r in nl.regs}
    assert out == [5, 6, 9, 10, 200, 201], out
    assert 0 in busy[busy.index(1):], busy        # released between items
    # a write to the held local is an error
    comp, xs = _held_comp()
    with pytest.raises(FromCoreError, match="FW-E-HELD-WRITE"):
        task_design(comp, _held_task(write=True), xs, fixes=Q3_FIXES_DEFAULT)


def test_access_put_get_fused():
    # fix 4f: the put of an inlined access() raises rsps' ready and the get
    # after it waits for both: no rsps slot (qv/qd), rsps_ready is the
    # wait flag. The bus sees the same accesses at the same cycles.
    from zuspec.synth.proc.from_core import KNOWN_FIXES, Q3_FIXES_DEFAULT
    assert "4f" in KNOWN_FIXES
    runs = {}
    for fixes in (Q3_FIXES_DEFAULT, Q3_FIXES_DEFAULT | {"4f"}):
        comp, blk = _access_task()
        td = task_design(comp, blk, {}, fixes=fixes)
        names = {v.name for v in td.design.vars}
        ready = next(a for a in td.design.assigns if a.var.name == "m__rsps_ready")
        if "4f" in fixes:
            assert "run_m__rsps_qv" not in names and "run_m__rsps_qd" not in names, names
            assert ready.value == T.var("run_m__rsps_w", 1)
        else:
            assert "run_m__rsps_qv" in names
        nl = lower(sched.schedule(td.design, "as-written"))
        runs[fixes] = [_wb(nl, lat) for lat in (0, 1, 3)]
    off, on = runs.values()
    assert off[0][:4] == [(0, 1), (3, 2), (6, 3), (9, 4)], off[0]   # back to back
    assert on == off, (on, off)
    assert all(len(r) >= 8 for r in on), on


def _held_sync_comp(arg):
    """cfg: a held fw_from_sync of 8 bits; step: if (go) cfg.give(<arg>)."""
    self_f = lambda i: ir.ExprRefField(base=ir.TypeExprRefSelf(), index=i)
    fields = [ir.Field(name="cfg", datatype=ir.DataTypeSyncXing(
                  direction=ir.SyncXingDir.FROM_SYNC, element_type=U(8), held=True)),
              ir.Field(name="r", datatype=U(8)),
              ir.FieldInOut(name="go", datatype=U(1), is_out=False,
                            direction=ir.SignalDirection.INPUT)]
    give = ir.StmtExpr(expr=ir.ExprCall(
        func=ir.ExprAttribute(value=self_f(0), attr="give"), args=[arg(self_f)]))
    body = [ir.StmtIf(test=self_f(2), body=[give], orelse=[])]
    step = ir.ProcBlock(name="hand", kind=ir.ProcKind.STEP, body=body)
    return ir.DataTypeComponent(name="hs", super=None, fields=fields, proc_blocks=[step])


def test_held_crossing_sync_side():
    # S2b.2b: a held from_sync gets a task-driven busy port; the give's
    # value drives data outside the give's guard (it holds while busy), only
    # valid is guarded; the record says held
    from zuspec.synth.passes.sync_xing_lower import _Lower, SyncXingLowerError
    t = _held_sync_comp(lambda f: f(1))
    lw = _Lower(t)
    lw.run()
    ports = {f.name: f for f in lw.ports()}
    assert set(ports) == {"cfg_valid", "cfg_ready", "cfg_data", "cfg_busy"}
    assert not ports["cfg_busy"].is_out and ports["cfg_data"].is_out
    assert lw.records()[0].held and lw.records()[0].ports["busy"] == "cfg_busy"
    comb = [b for b in t.proc_blocks if b.kind == ir.ProcKind.COMB]
    assert len(comb) == 1
    names = [f.name for f in t.fields]
    def tgt(s):
        return names[s.targets[0].index]
    def flat(xs, guarded=False):
        for s in xs:
            if isinstance(s, ir.StmtIf):
                yield from flat(s.body, True)
            elif isinstance(s, ir.StmtAssign):
                yield tgt(s), guarded, s.value
    got = [(n, g) for n, g, v in flat(comb[0].body)]
    assert ("cfg_valid", True) in got, got
    data = [(g, v) for n, g, v in flat(comb[0].body) if n == "cfg_data"]
    # the 0 default, then r unguarded
    assert data[-1][0] is False and isinstance(data[-1][1], ir.ExprRefField), data
    assert names[data[-1][1].index] == "r"
    # a local value need not hold: an error
    t = _held_sync_comp(lambda f: ir.ExprRefLocal(name="v"))
    with pytest.raises(SyncXingLowerError, match="FW-E-HELD-GIVE"):
        _Lower(t).run()
