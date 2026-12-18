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
                    else (s.body,) if isinstance(s, (P.Loop, P.Region)) else ()):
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


def _map_comp():
    """map with ports req (fw_get_if of 8 bits) and rsp (fw_put_if of 16)."""
    comp = ir.DataTypeComponent(name="map", super=None, fields=[
        ir.Field(name="n", datatype=U(16))])
    comp.api_endpoints = [
        ir.ApiEndpoint(name="req", kind="port", api="fw_get_if", api_scope="fw_hdl_std_pkg",
                       api_params={"T": U(8)}),
        ir.ApiEndpoint(name="rsp", kind="port", api="fw_put_if", api_scope="fw_hdl_std_pkg",
                       api_params={"T": U(16)})]
    return comp


def _map_task():
    """forever { req.get(x); y = x + n; n += 1; rsp.put(y); } (n a field: carried state)"""
    loop = [_call("req", "get", L("x")),
            ir.StmtAssign(targets=[L("y")], value=B(L("x"), ir.BinOp.Add, F(0))),
            ir.StmtAssign(targets=[F(0)], value=B(F(0), ir.BinOp.Add, C(1, 16))),
            _call("rsp", "put", L("y"))]
    body = [_decl("x", U(8)), _decl("y", U(16)), ir.StmtWhile(test=C(True), body=loop)]
    return ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", body=body, lower=True)


def _map_sim(nl, ins, pv, pr, seed, cycles=400):
    """Drive req with items ``ins`` (valid with probability pv %, held until
    taken), rsp ready with probability pr %; per cycle (req fire, rsp fire)
    and the items out."""
    import random
    rnd = random.Random(seed)
    wires = dict(nl.wires)
    st = {r.name: r.init for r in nl.regs}
    k, out, fires, offered = 0, [], [], False
    for _ in range(cycles):
        offered = k < len(ins) and (offered or rnd.randrange(100) < pv)
        rdy = int(rnd.randrange(100) < pr)
        env = dict(st)
        env.update({"__clk": 0, "__rst": 0, "rsp_ready": rdy, "req_valid": int(offered),
                    "req_data": ins[k] if offered else 0xEE})
        fi = offered and _ev(T.var("req_ready", 1), env, wires)
        fo = rdy and _ev(T.var("rsp_valid", 1), env, wires)
        if fo:
            out.append(_ev(T.var("rsp_data", 16), env, wires))
        fires.append((bool(fi), bool(fo)))
        if fi:
            k, offered = k + 1, False
        st = {r.name: _ev(r.next, env, wires) for r in nl.regs}
    return fires, out


def test_get_put_joined():
    # fix 4g: req.get(x); y = x + n; n += 1; rsp.put(y) is one wait on both
    # ports: req_ready = j & rsp_ready, rsp_valid = j & req_valid, rsp_data
    # = req_data + n; no rsp slot. One item a cycle, through in the cycle it
    # is taken (zero latency); without the fix, two cycles an item.
    from zuspec.synth.proc.from_core import KNOWN_FIXES, Q3_FIXES_DEFAULT
    assert "4g" in KNOWN_FIXES
    ins = list(range(3, 43))
    want = [(x + i) & 0xffff for i, x in enumerate(ins)]
    td = task_design(_map_comp(), _map_task(), {}, fixes=Q3_FIXES_DEFAULT | {"4g"})
    names = {v.name for v in td.design.vars}
    assert not {"run_rsp_qv", "run_rsp_qd", "run_req_w"} & names, names
    nets = {a.var.name: a.value for a in td.design.assigns}
    w = T.var("run_req_j0", 1)
    assert nets["req_ready"] == T.and_(w, T.var("rsp_ready", 1))
    assert nets["rsp_valid"] == T.and_(w, T.var("req_valid", 1))
    assert T.var("req_data", 8) in T.leaves(nets["rsp_data"])
    nl = lower(sched.schedule(td.design, "as-written"))
    fires, out = _map_sim(nl, ins, 100, 100, 0)
    assert out == want, out
    assert all(a == b for a, b in fires), "req and rsp fire together"
    first = next(i for i, (a, _) in enumerate(fires) if a)
    assert all(a for a, _ in fires[first:first + len(ins)]), fires[:60]   # 1 item a cycle
    for seed in range(4):
        fires, out = _map_sim(nl, ins, 60, 60, seed)
        assert out == want and all(a == b for a, b in fires), seed
    # fix off: the same items, two cycles an item at best
    td = task_design(_map_comp(), _map_task(), {}, fixes=Q3_FIXES_DEFAULT)
    nl = lower(sched.schedule(td.design, "as-written"))
    fires, out = _map_sim(nl, ins, 100, 100, 0)
    assert out == want, out
    n_in = [i for i, (a, _) in enumerate(fires) if a]
    assert n_in[-1] - n_in[0] >= 2 * (len(ins) - 1), n_in[:6]


def _beats_task():
    """forever { req.get(x); n = x & 15;
                 while (n != 0) { n -= 1; if (n & 1) req.get(x); rsp.put(x + n); } }
    a plain get, then a guarded get joined with the put"""
    inner = [ir.StmtAssign(targets=[L("n")], value=B(L("n"), ir.BinOp.Sub, C(1, 4))),
             ir.StmtIf(test=B(L("n"), ir.BinOp.BitAnd, C(1, 4)),
                       body=[_call("req", "get", L("x"))], orelse=[]),
             _call("rsp", "put", B(L("x"), ir.BinOp.Add, L("n")))]
    loop = [_call("req", "get", L("x")),
            ir.StmtAssign(targets=[L("n")], value=B(L("x"), ir.BinOp.BitAnd, C(15, 8))),
            ir.StmtWhile(test=B(L("n"), ir.BinOp.NotEq, C(0, 4)), body=inner)]
    body = [_decl("x", U(8)), _decl("n", U(4)), ir.StmtWhile(test=C(True), body=loop)]
    return ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", body=body, lower=True)


def _beats_ref(ins):
    it, out = iter(ins), []
    try:
        while True:
            x = next(it)
            n = x & 15
            while n:
                n -= 1
                if n & 1:
                    x = next(it)
                out.append((x + n) & 0xffff)
    except StopIteration:
        return out


def test_get_put_joined_guarded():
    # fix 4g: a guarded get (if (n & 1) req.get(x)) joined with the put after
    # it, and a plain get on the same port: req_ready is the plain wait flag
    # or the site's (guard and rsp_ready); rsp_valid the site flag and
    # (no guard or req_valid). The items are the class model's under random
    # valid/ready, and the beat loop runs at one put a cycle.
    from zuspec.synth.proc.from_core import Q3_FIXES_DEFAULT
    import random
    rnd = random.Random(7)
    ins = [rnd.randrange(256) for _ in range(60)]
    want = _beats_ref(ins)
    td = task_design(_map_comp(), _beats_task(), {}, fixes=Q3_FIXES_DEFAULT | {"4g"})
    names = {v.name for v in td.design.vars}
    assert "run_req_w" in names and "run_req_j0" in names, names
    assert not {"run_rsp_qv", "run_rsp_qd"} & names, names
    nl = lower(sched.schedule(td.design, "as-written"))
    for seed, p in ((0, 100), (1, 60), (2, 40), (3, 75)):
        fires, out = _map_sim(nl, ins, p, p, seed, cycles=1500)
        assert out[:len(want)] == want, (seed, out[:20], want[:20])
    fires, out = _map_sim(nl, ins, 100, 100, 0, cycles=1500)
    last = max(i for i, (_, b) in enumerate(fires) if b)
    n_out = sum(b for _, b in fires[:last + 1])
    n_hdr = sum(a and not b for a, b in fires[:last + 1])
    # one cycle per put and per header get (115 cycles for 101 puts here;
    # 162 without the fix)
    assert last + 1 <= n_out + n_hdr + 2, (last, n_out, n_hdr)
    # fix off: same items
    td = task_design(_map_comp(), _beats_task(), {}, fixes=Q3_FIXES_DEFAULT)
    fires, out = _map_sim(lower(sched.schedule(td.design, "as-written")), ins, 60, 60, 1,
                          cycles=3000)
    assert out[:len(want)] == want


def _chain_task():
    """forever { req.get(x); n += x; n += x; n += x; n += x; rsp.put(n); }: a
    body over a short period."""
    loop = [_call("req", "get", L("x"))]
    loop += [ir.StmtAssign(targets=[F(0)], value=B(F(0), ir.BinOp.Add, L("x")))
             for _ in range(4)]
    loop.append(_call("rsp", "put", F(0)))
    body = [_decl("x", U(8)), ir.StmtWhile(test=C(True), body=loop)]
    return ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", body=body, lower=True)


def test_get_put_joined_sdc():
    # sdc joins=keep (default): no edge in a join's loop, one item a cycle
    # whatever the period; joins=split places its region as any other (an
    # edge in the loop: two cycles an item at period 2)
    from zuspec.synth.proc.from_core import Q3_FIXES_DEFAULT
    from zuspec.synth.proc.sched.sdc import SdcEngine
    ins = list(range(3, 43))
    want, n = [], 0
    for x in ins:
        n = (n + 4 * x) & 0xffff
        want.append(n)
    spans = {}
    for j in ("", ",joins=keep", ",joins=split"):
        td = task_design(_map_comp(), _chain_task(), {}, fixes=Q3_FIXES_DEFAULT | {"4g"})
        nl = lower(sched.schedule(td.design, f"sdc:period=2,untimed=1{j}"))
        fires, out = _map_sim(nl, ins, 100, 100, 0)
        assert out == want, (j, out)
        at = [i for i, (a, _) in enumerate(fires) if a]
        spans[j] = at[-1] - at[0] + 1
        kept = [k[3] for k in SdcEngine.last.kept]
        assert any("join run_req_j0" in k for k in kept) == (j != ",joins=split"), kept
    assert spans[""] == spans[",joins=keep"] == len(ins), spans
    assert spans[",joins=split"] > len(ins) * 3 // 2, spans
    with pytest.raises(ValueError, match="joins"):
        sched.schedule(task_design(_map_comp(), _chain_task(), {},
                                   fixes=Q3_FIXES_DEFAULT | {"4g"}).design,
                       "sdc:period=2,untimed=1,joins=maybe")


def _count_task():
    """forever { n += 1; n += 2; n += 3; n += 4; rsp.put(n); }: a put-only loop."""
    loop = [ir.StmtAssign(targets=[F(0)], value=B(F(0), ir.BinOp.Add, C(k, 16)))
            for k in (1, 2, 3, 4)]
    loop.append(_call("rsp", "put", F(0)))
    return ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run",
                        body=[ir.StmtWhile(test=C(True), body=loop)], lower=True)


def test_put_depth():
    # depths={"rsp": 1}: the put loads its slot and returns, the code after
    # it runs while the item waits; same items, and under backpressure more
    # of them when the body takes cycles (sdc at period 2 splits it)
    from zuspec.synth.proc.from_core import Q3_FIXES_DEFAULT
    want = [(10 * (i + 1)) & 0xffff for i in range(200)]
    got = {}
    for eng in ("as-written", "sdc:period=2,untimed=1"):
        for dep in (None, {"rsp": 1}, {"rsp": 2}, {"rsp": 4}):
            td = task_design(_map_comp(), _count_task(), {}, fixes=Q3_FIXES_DEFAULT, depths=dep)
            names = {v.name for v in td.design.vars}
            if dep == {"rsp": 1}:
                assert "run_rsp_qd" in names                     # the slot
            elif dep:
                assert f"run_rsp_m{dep['rsp'] - 1}" in names     # a FIFO
            nl = lower(sched.schedule(td.design, eng))
            for pr in (100, 60):
                _, out = _map_sim(nl, [], 100, pr, 0, cycles=200)
                assert out == want[:len(out)], (eng, dep, pr)
                got[(eng, (dep or {}).get("rsp", 0), pr)] = len(out)
    sdc = "sdc:period=2,untimed=1"
    assert got[(sdc, 1, 60)] > got[(sdc, 0, 60)], got
    assert got[("as-written", 1, 100)] >= got[("as-written", 0, 100)] - 1, got
    # sdc gives the body two cycles an item whatever the depth; a FIFO
    # (depth >= 2, registered valid/data) absorbs more of the backpressure
    assert got[(sdc, 2, 100)] == got[(sdc, 0, 100)], got
    assert got[(sdc, 0, 60)] < got[(sdc, 1, 60)] <= got[(sdc, 2, 60)] <= got[(sdc, 4, 60)], got
    assert got[(sdc, 4, 60)] >= got[(sdc, 4, 100)] - 1, got
    with pytest.raises(FromCoreError, match="not a port"):
        task_design(_map_comp(), _count_task(), {}, fixes=Q3_FIXES_DEFAULT, depths={"nope": 1})
    with pytest.raises(FromCoreError, match="power of 2"):
        task_design(_map_comp(), _count_task(), {}, fixes=Q3_FIXES_DEFAULT, depths={"rsp": 3})


def test_port_depths_spec():
    from zuspec.synth.passes.run_lower import port_depths
    s = "rd_addr.ar=1; wr_eng.aw=2;cmd=1"
    assert port_depths(s, "rd_addr") == {"ar": 1, "cmd": 1}
    assert port_depths(s, "wr_eng") == {"aw": 2, "cmd": 1}
    assert port_depths(None, "x") == {}
    with pytest.raises(ValueError):
        port_depths("rd_addr.ar", "rd_addr")


def test_port_pipes_spec():
    # 14.3: "=1p" is depth 1 in the 1-slot full-rate form; the last entry wins
    from zuspec.synth.passes.run_lower import port_depths, port_pipes
    s = "rd_data.axis=2;rd_data.r=0;rd_data.axis=1p;wr_eng.w=1p;wr_eng.w=2"
    assert port_depths(s, "rd_data") == {"axis": 1, "r": 0}
    assert port_pipes(s, "rd_data") == {"axis"}
    assert port_pipes(s, "wr_eng") == set()
    assert port_pipes(None, "x") == set()


def test_port_halves_spec():
    # 16.2a: "=0h:<field>[+<field>]" is depth 0 with a half slot on those fields
    from zuspec.synth.passes.run_lower import port_depths, port_halves
    s = "wr_eng.desc=0h:len;rd_addr.desc=0h:len+addr;wr_eng.w=2"
    assert port_depths(s, "wr_eng") == {"desc": 0, "w": 2}
    assert port_halves(s, "wr_eng") == {"desc": ("len",)}
    assert port_halves(s, "rd_addr") == {"desc": ("len", "addr")}
    assert port_halves(s + ";wr_eng.desc=0", "wr_eng") == {}
    assert port_halves(None, "x") == {}
    with pytest.raises(ValueError, match="needs a field"):
        port_halves("wr_eng.desc=0h:", "wr_eng")


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_get_fifo_depth(depth):
    # depths={"req": n}: an n-entry FIFO ahead of req (ready = not full, from
    # registers). Items as the class model's under random valid/ready, with
    # and without the join (4g), for the map and for a guarded get plus a
    # plain get on one port; joined, depth >= 2 is one item a cycle and
    # does better than no FIFO under backpressure
    from zuspec.synth.proc.from_core import Q3_FIXES_DEFAULT
    import random
    rnd = random.Random(5)
    ins = list(range(3, 103))
    want = [(x + i) & 0xffff for i, x in enumerate(ins)]
    bins = [rnd.randrange(256) for _ in range(60)]
    bwant = _beats_ref(bins)
    span = {}
    for fx in (frozenset(), frozenset({"4g"})):
        for dep in (None, {"req": depth}):
            td = task_design(_map_comp(), _map_task(), {}, fixes=Q3_FIXES_DEFAULT | fx,
                             depths=dep)
            names = {v.name for v in td.design.vars}
            assert (f"run_req_m{depth - 1}" in names) == bool(dep), names
            nl = lower(sched.schedule(td.design, "as-written"))
            for seed, pv, pr in ((0, 100, 100), (1, 70, 70), (2, 50, 90), (3, 90, 50)):
                fires, out = _map_sim(nl, ins, pv, pr, seed, cycles=1000)
                assert out == want, (fx, dep, seed)
                span[(fx, bool(dep), seed)] = max(i for i, (_, b) in enumerate(fires) if b) + 1
            td = task_design(_map_comp(), _beats_task(), {}, fixes=Q3_FIXES_DEFAULT | fx,
                             depths=dep)
            nl = lower(sched.schedule(td.design, "as-written"))
            for seed, p in ((0, 100), (1, 60), (2, 40)):
                _, out = _map_sim(nl, bins, p, p, seed, cycles=2000)
                assert out[:len(bwant)] == bwant, (fx, dep, seed)
    j = frozenset({"4g"})
    if depth >= 2:
        assert span[(j, True, 0)] == span[(j, False, 0)] == len(ins) + 1, span
        assert span[(j, True, 1)] < span[(j, False, 1)], span
    with pytest.raises(FromCoreError, match="power of 2"):
        task_design(_map_comp(), _map_task(), {}, fixes=Q3_FIXES_DEFAULT, depths={"req": 3})


@pytest.mark.parametrize("depth", [2, 4])
def test_get_put_joined_fifo_put(depth):
    # depths={"rsp": n >= 2} with 4g: the get still joins the put; the join
    # waits for the FIFO's room, so req_ready = j & not full (registers, no
    # rsp_ready in it) and the item goes into the FIFO at the beat: one item
    # a cycle (without the join, a put with a FIFO took a cycle of its own)
    from zuspec.synth.proc.from_core import Q3_FIXES_DEFAULT
    import random
    rnd = random.Random(9)
    ins = list(range(3, 103))
    want = [(x + i) & 0xffff for i, x in enumerate(ins)]
    bins = [rnd.randrange(256) for _ in range(60)]
    bwant = _beats_ref(bins)
    fx = Q3_FIXES_DEFAULT | {"4g"}
    for dep in ({"rsp": depth}, {"rsp": depth, "req": 2}):
        td = task_design(_map_comp(), _map_task(), {}, fixes=fx, depths=dep)
        names = {v.name for v in td.design.vars}
        assert {"run_req_j0", f"run_rsp_m{depth - 1}"} <= names, names
        nets = {a.var.name: a.value for a in td.design.assigns}
        assert T.var("rsp_ready", 1) not in T.leaves(nets["req_ready"]), nets["req_ready"]
        for eng in ("as-written", "sdc:period=2,untimed=1"):
            nl = lower(sched.schedule(td.design, eng))
            for seed, pv, pr in ((0, 100, 100), (1, 70, 70), (2, 50, 90), (3, 90, 50)):
                fires, out = _map_sim(nl, ins, pv, pr, seed, cycles=1000)
                assert out == want, (dep, eng, seed)
                if seed == 0 and eng == "as-written":
                    at = [i for i, (a, _) in enumerate(fires) if a]
                    assert at[-1] - at[0] + 1 == len(ins), at[:8]    # 1 item a cycle
        td = task_design(_map_comp(), _beats_task(), {}, fixes=fx, depths=dep)
        nl = lower(sched.schedule(td.design, "as-written"))
        for seed, p in ((0, 100), (1, 60), (2, 40)):
            _, out = _map_sim(nl, bins, p, p, seed, cycles=2000)
            assert out[:len(bwant)] == bwant, (dep, seed)


def test_get_slot_no_queue():
    # fix 5a: a get port with a slot (an inlined channel's get) has no queue
    # (qv/qd); ready is the wait flag, so the callee's slot is the only
    # register on the link. The same items in the same order; each get waits
    # for ready to rise, so it may take later cycles
    from zuspec.synth.proc.from_core import KNOWN_FIXES, Q3_FIXES_DEFAULT
    assert "5a" in KNOWN_FIXES
    runs = {}
    for fixes in (Q3_FIXES_DEFAULT, Q3_FIXES_DEFAULT | {"5a"}):
        comp, blk = _access_task()
        td = task_design(comp, blk, {}, fixes=fixes)
        names = {v.name for v in td.design.vars}
        ready = next(a for a in td.design.assigns if a.var.name == "m__rsps_ready")
        if "5a" in fixes:
            assert "run_m__rsps_qv" not in names and "run_m__rsps_qd" not in names, names
            assert ready.value == T.var("run_m__rsps_w", 1)
        else:
            assert "run_m__rsps_qv" in names
        nl = lower(sched.schedule(td.design, "as-written"))
        runs[fixes] = [[d for d, _ in _wb(nl, lat, cycles=120)] for lat in (0, 1, 3)]
    off, on = runs.values()
    # the limit of 5a: wb_initiator's step starts a cycle on rsps_ready (the
    # slot is empty), which 5a only raises once the get waits, after the put
    # was taken: no access ever runs. 5a is for callees that hand over at
    # valid && ready (k4_chan); kernels K4/K5 check it (fw-verilog-axi logs/e13)
    assert all(len(r) >= 8 for r in off), off
    assert on == [[], [], []], on


def test_depth_random_schedules():
    # the engine may add edges where the edge update's FIFO/queue writes are
    # pending (random.edge_points); random schedules of FIFO and posted-put
    # designs give the class model's items under random handshakes
    from zuspec.synth.proc.from_core import Q3_FIXES_DEFAULT
    from zuspec.synth.proc.sched.random import edge_points
    import dataclasses as dc
    import random
    rnd = random.Random(5)
    ins = list(range(3, 43))
    want = [(x + i) & 0xffff for i, x in enumerate(ins)]
    bins = [rnd.randrange(256) for _ in range(30)]
    bwant = _beats_ref(bins)
    for fx in (frozenset(), frozenset({"4g"})):
        for dep in ({"req": 2}, {"req": 4, "rsp": 2}, {"rsp": 1}):
            td = task_design(_map_comp(), _beats_task(), {}, fixes=Q3_FIXES_DEFAULT | fx,
                             depths=dep)
            untimed = dc.replace(td.design, procs=[dc.replace(p, timed=False)
                                                   for p in td.design.procs])
            assert edge_points(untimed)
            for seed in range(1, 5):
                eng = f"random:seed={seed},n=6,untimed=1"
                for task, data, w in ((_map_task, ins, want), (_beats_task, bins, bwant)):
                    td = task_design(_map_comp(), task(), {}, fixes=Q3_FIXES_DEFAULT | fx,
                                     depths=dep)
                    _, out = _map_sim(lower(sched.schedule(td.design, eng)), data, 70, 70,
                                      seed, cycles=1500)
                    assert out[:len(w)] == w, (fx, dep, seed, task.__name__)


def _prep_task():
    """forever { req.get(x); rsp.put(x); y = 3x + 3n (5 adds); rsp.put(y); n += 1; }:
    long logic over x and n, which hold from the first put on."""
    loop = [_call("req", "get", L("x")), _call("rsp", "put", L("x")),
            ir.StmtAssign(targets=[L("y")], value=B(L("x"), ir.BinOp.Add, F(0))),
            ir.StmtAssign(targets=[L("y")], value=B(L("y"), ir.BinOp.Add, L("x"))),
            ir.StmtAssign(targets=[L("y")], value=B(L("y"), ir.BinOp.Add, F(0))),
            ir.StmtAssign(targets=[L("y")], value=B(L("y"), ir.BinOp.Add, L("x"))),
            ir.StmtAssign(targets=[L("y")], value=B(L("y"), ir.BinOp.Add, F(0))),
            _call("rsp", "put", L("y")),
            ir.StmtAssign(targets=[F(0)], value=B(F(0), ir.BinOp.Add, C(1, 16)))]
    body = [_decl("x", U(8)), _decl("y", U(16)), ir.StmtWhile(test=C(True), body=loop)]
    return ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", body=body, lower=True)


def test_sdc_prep_ahead():
    # sdc prep=1: the long logic of y is computed ahead in registers when sdc
    # would split it into more cycles than prep adds edges; same items under
    # random handshakes, and under random schedules on top
    from zuspec.synth.proc.from_core import Q3_FIXES_DEFAULT
    from zuspec.synth.proc.sched.sdc import SdcEngine
    ins = list(range(3, 43))
    want = [v for i, x in enumerate(ins) for v in (x, (3 * x + 3 * i) & 0xffff)]
    got = {}
    for prep in (0, 1):
        for dep in (None, {"rsp": 2}):
            td = task_design(_map_comp(), _prep_task(), {}, fixes=Q3_FIXES_DEFAULT, depths=dep)
            d = sched.schedule(td.design, f"sdc:period=2,untimed=1,prep={prep}")
            if prep:
                assert SdcEngine.last.prep.prepped, SdcEngine.last.prep
                assert any(v.name.endswith("_pre") for v in d.vars)
            nl = lower(d)
            for seed, p in ((0, 100), (1, 70), (2, 50)):
                _, out = _map_sim(nl, ins, p, p, seed, cycles=1500)
                assert out[:len(want)] == want, (prep, dep, seed)
            fires, out = _map_sim(nl, ins, 100, 100, 0, cycles=1500)
            got[(prep, bool(dep))] = max(i for i, (_, b) in enumerate(fires) if b)
    assert got[(1, False)] <= got[(0, False)], got
