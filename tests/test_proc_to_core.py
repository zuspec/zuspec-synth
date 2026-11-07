"""proc.to_core and proc.emit_src: a schedule as source (an SV class through
Zuspec core IR and zuspec-be-sv)."""
import pytest

from zuspec.ir.core import expr as E
from zuspec.ir.core import stmt as S

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import sched
from zuspec.synth.proc import term as T
from zuspec.synth.proc.emit_src import Ctor, emit_class
from zuspec.synth.proc.to_core import EmitError, ToCore


def V(v):
    return T.var(v.name, v.w)


def field(name, w, init=0, flat=True):
    return P.Var(f"root_{name}", w, init=init, origin=f"c.{name}", obj="root", member=name,
                 flat=flat)


def local(name, w, init=0):
    return P.Var(f"c_run_{name}", w, init=init, origin=f"local {name} in c_run")


def design(body, vars_):
    clk, rst = P.Var("clock", 1, "in"), P.Var("reset", 1, "in")
    proc = P.Proc("root_run", [P.Loop(body=body)], obj="root", task="c.run")
    return P.Design("top", clk, rst, vars=[clk, rst, *vars_], procs=[proc])


def names(table):
    return lambda n: E.ExprRefLocal(name=table[n]) if n in table else None


def text(stmts, table):
    from zuspec.be.sv.ir.core_to_sv import translate_stmts
    from zuspec.be.sv.ir.stmt_emit import SVStmtEmitter
    return SVStmtEmitter().emit_stmts(translate_stmts(stmts), indent="")


def test_terms_keep_sv_sizing():
    a, b = T.var("a", 8), T.var("b", 8)
    tc = ToCore(names({"a": "a", "b": "b"}))
    S_ = lambda t: tc.term(t)
    from zuspec.be.sv.ir.expr_emit import SVExprEmitter
    em = SVExprEmitter().emit
    assert em(S_(T.slice_(a, 2, 3))) == "a[4:2]"
    # a slice of an expression: a sized cast of a shift
    assert em(S_(T.slice_(T.mul(a, b), 4, 4))) in ("4'(((a * b) >> 4))", "4'(((b * a) >> 4))")
    assert em(S_(T.const(5, 8))) == "8'h5"
    assert em(S_(T.slt(a, b))) == "($signed(a) < $signed(b))"
    assert em(S_(T.ashr(a, b))) == "$unsigned(($signed(a) >>> b))"
    assert em(S_(T.concat(a, b))) == "{a, b}"


def test_a_packed_array_reads_as_one_vector():
    r = T.var("r", 64)
    tc = ToCore(names({"r": "r"}), flat=lambda n: False)
    from zuspec.be.sv.ir.expr_emit import SVExprEmitter
    assert SVExprEmitter().emit(tc.term(T.slice_(r, 32, 32))) == "32'(({r} >> 32))"


def test_statements():
    a = local("a", 8)
    tc = ToCore(names({a.name: "a"}))
    body = [P.Assign(a, T.add(V(a), T.const(1, 8))),
            P.Await(None),
            P.Await(T.eq(V(a), T.const(3, 8))),
            P.Assign(a, T.const(0, 8), nb=True)]
    assert text(tc.stmts(body), {}) == [
        "a = (a + 8'h1);",
        "tick(1);",
        "while (!((a == 8'h3))) begin",
        "  tick(1);",
        "end",
        "a <= 8'h0;",
    ]


def test_a_call_region_is_the_call():
    a, r = local("a", 8), local("r", 8)
    site = P.CallSite(recv="dst.t", method="get", args=[V(a), V(r)], dirs=["in", "out"])
    reg = P.Region(timed=True, origin="x.get", body=[P.Await(None)], site=site)
    tc = ToCore(names({a.name: "a", r.name: "r"}))
    assert text(tc.stmts([reg]), {}) == ["dst.t.get(a, r);"]
    ret = P.CallSite(recv="", method="f", args=[None], dirs=["in"], ret=r)
    assert text(tc.stmts([P.Region(timed=False, site=ret)]), {}) == ["r = f();"]


def test_par_is_a_fork():
    a, b = local("a", 8), local("b", 8)
    tc = ToCore(names({a.name: "a", b.name: "b"}))
    par = P.Par("all", [[P.Assign(a, T.const(1, 8)), P.Await(None)], [P.Assign(b, V(a))]])
    out = text(tc.stmts([par]), {})
    assert out[0] == "fork" and out[-1] == "join"
    assert "a = 8'h1;" in " ".join(out) and "tick(1);" in " ".join(out)


def test_locks_and_kept_loops_are_refused():
    tc = ToCore(names({}))
    with pytest.raises(EmitError, match="lock on m"):
        tc.stmts([P.Lock("reserve", "m")])
    with pytest.raises(EmitError, match="kept loop"):
        tc.stmts([P.Loop(body=[], trip=4)])


def test_emit_class():
    acc, n = field("acc", 8, init=3), local("n", 8)
    site = P.CallSite(recv="dst.t", method="put", args=[V(acc)], dirs=["in"])
    body = [P.Assign(n, T.add(V(n), T.const(1, 8))),
            P.Assign(acc, T.sub(V(acc), V(n))),
            P.Region(timed=True, origin="x.put", body=[P.Await(None)], site=site)]
    d = sched.schedule(design(body, [acc, n]))
    out = emit_class(d, "root_run", ctor=Ctor([("string", "name"), ("fw_component", "parent")]))
    assert out.splitlines() == [
        "(* fw_timed *)",
        "class c_sched extends c;",
        "",
        "  function new(input string name, input fw_component parent);",
        "    super.new(name, parent);",
        "  endfunction",
        "",
        "  virtual task run();",
        "    bit [7:0] c_run_n = 8'h0;",
        "    // the state where the process starts",
        "    acc = 8'h3;",
        "    forever begin",
        "      c_run_n = (c_run_n + 8'h1);",
        "      acc = (acc - c_run_n);",
        "      dst.t.put(acc);",
        "    end",
        "  endtask",
        "endclass",
    ]


def test_dead_local_resets_are_dropped():
    """A callee's local reset after the call (the front end's) is dropped
    once the call is a call: nothing in the emitted body reads it."""
    acc, inner = field("acc", 8), local("put_v", 8)
    site = P.CallSite(recv="dst.t", method="put", args=[V(acc)], dirs=["in"])
    body = [P.Region(timed=True, origin="x.put",
                     body=[P.Assign(inner, V(acc)), P.Await(None)], site=site),
            P.Assign(inner, T.const(0, 8))]
    out = emit_class(sched.schedule(design(body, [acc, inner])), "root_run")
    assert "put_v" not in out and "dst.t.put(acc);" in out


def test_a_var_the_source_cant_name_is_an_error():
    pin, acc = P.Var("u_if_x", 8, origin="top.u_if.x"), field("acc", 8)
    body = [P.Assign(acc, V(pin)), P.Await(None)]
    with pytest.raises(EmitError, match="u_if_x .* neither a field of root nor a local"):
        emit_class(design(body, [pin, acc]), "root_run")
