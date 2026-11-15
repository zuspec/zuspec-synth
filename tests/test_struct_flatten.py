"""Structural flattening (Z3): structural component IR to the flat form."""
import pytest

import zuspec.ir.core as ir
from zuspec.synth.passes import StructFlattenError, flatten_structure
from zuspec.synth.passes.struct_flatten import flat_ports

R = ir.BundleRole


def u(bits):
    return ir.DataTypeInt(bits=bits, signed=False)


def inp(name, bits=1):
    return ir.FieldInOut(name=name, datatype=u(bits), is_out=False)


def outp(name, bits=1):
    return ir.FieldInOut(name=name, datatype=u(bits), is_out=True)


def bundle(name, role, btype="rv"):
    return ir.Field(name=name, datatype=ir.DataTypeRef(ref_name=btype), role=role)


def child(name, tname):
    return ir.Field(name=name, datatype=ir.DataTypeRef(ref_name=tname))


def hp(path):
    return ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=n) for n in path.split(".")])


def bind(a, b):
    if isinstance(b, str):
        b = hp(b)
    return ir.Bind(lhs=hp(a), rhs=b)


def comp(name, fields, binds=()):
    return ir.DataTypeComponent(name=name, super=None, fields=list(fields), bind_map=list(binds))


def ctx(*types):
    c = ir.Context()
    for t in types:
        c.type_m[t.name] = t
    return c


def rv_bundle():
    return ir.DataTypeBundle(name="rv", super=None, fields=[
        outp("valid"), inp("ready"), outp("data", 8)])


def ports(c):
    return [(f.name, "inout" if f.is_inout else ("out" if f.is_out else "in"), f.datatype.bits)
            for f in c.fields if isinstance(f, ir.FieldInOut)]


def nets(c):
    return [f.name for f in c.fields if not isinstance(f, ir.FieldInOut)]


def conns(mi):
    out = {}
    for pc in mi.connections:
        s = pc.signal
        out[pc.port] = (s.value, s.width) if isinstance(s, ir.ExprConstant) else s
    return out


def assigns(c):
    return [(a.lhs, (a.rhs.value, a.rhs.width) if isinstance(a.rhs, ir.ExprConstant) else a.rhs)
            for a in c.net_assigns]


# ---------------------------------------------------------------- (a)

def hier_ctx():
    stage = comp("stage", [bundle("in", R.MIRROR), bundle("out", R.INITIATOR)],
                 [bind("in", "out")])
    mid = comp("mid", [bundle("in", R.MIRROR), bundle("out", R.INITIATOR), child("s", "stage")],
               [bind("in", "s.in"),      # own mirror <-> child mirror
                bind("s.out", "out")])   # child bundle <-> own bundle
    top = comp("top", [bundle("in", R.MIRROR), bundle("out", R.INITIATOR),
                       child("u[0]", "mid"), child("u[1]", "stage")],
               [bind("in", "u[0].in"),
                bind("u[0].out", "u[1].in"),   # siblings: bundle <-> mirror
                bind("u[1].out", "out")])
    return ctx(rv_bundle(), stage, mid, top)


def test_hierarchy_rv():
    c = hier_ctx()
    flatten_structure(c)
    rv_ports = [("in_valid", "in", 1), ("in_ready", "out", 1), ("in_data", "in", 8),
                ("out_valid", "out", 1), ("out_ready", "in", 1), ("out_data", "out", 8)]
    stage, mid, top = c.type_m["stage"], c.type_m["mid"], c.type_m["top"]
    for t in (stage, mid, top):
        assert ports(t) == rv_ports
        assert t.bind_map == []
        assert not any(getattr(f, "role", None) for f in t.fields)
    # stage: own mirror <-> own bundle is all port-to-port assigns.
    assert sorted(assigns(stage)) == [("in_ready", "out_ready"), ("out_data", "in_data"),
                                      ("out_valid", "in_valid")]
    assert nets(stage) == [] and stage.module_instances == []
    # mid: pass-through, the child connects straight to the own ports.
    assert nets(mid) == [] and assigns(mid) == []
    (s,) = mid.module_instances
    assert (s.module, s.name) == ("stage", "s")
    assert conns(s) == {"in_valid": "in_valid", "in_ready": "in_ready", "in_data": "in_data",
                        "out_valid": "out_valid", "out_ready": "out_ready",
                        "out_data": "out_data"}
    # top: sibling nets named after their source.
    assert nets(top) == ["u_0_out_valid", "u_1_in_ready", "u_0_out_data"]
    u0, u1 = top.module_instances
    assert (u0.module, u0.name, u1.module, u1.name) == ("mid", "u_0", "stage", "u_1")
    assert conns(u0) == {"in_valid": "in_valid", "in_ready": "in_ready", "in_data": "in_data",
                         "out_valid": "u_0_out_valid", "out_ready": "u_1_in_ready",
                         "out_data": "u_0_out_data"}
    assert conns(u1) == {"in_valid": "u_0_out_valid", "in_ready": "u_1_in_ready",
                         "in_data": "u_0_out_data", "out_valid": "out_valid",
                         "out_ready": "out_ready", "out_data": "out_data"}
    assert assigns(top) == []
    net_t = {f.name: f.datatype.bits for f in top.fields}
    assert net_t["u_0_out_data"] == 8


def test_effective_direction_nested():
    # axi-like: a channel bundle, one nested channel mirrored.
    ch = ir.DataTypeBundle(name="ch", super=None, fields=[outp("valid"), inp("ready"),
                                                          outp("addr", 4), ir.FieldInOut(
                                                              name="io", datatype=u(1),
                                                              is_out=False, is_inout=True)])
    axi = ir.DataTypeBundle(name="axi", super=None, fields=[
        bundle("aw", R.INITIATOR, "ch"), bundle("r", R.MIRROR, "ch")])
    t = comp("t", [bundle("m", R.INITIATOR, "axi"), bundle("s", R.MIRROR, "axi"),
                   bundle("mon", R.MONITOR, "axi")])
    c = ctx(ch, axi, t)
    got = {p.name: p.dir for p in flat_ports(t, c.type_m)}
    assert got["m_aw_valid"] == "out" and got["m_aw_ready"] == "in"
    assert got["m_r_valid"] == "in" and got["m_r_ready"] == "out"
    assert got["s_aw_valid"] == "in" and got["s_r_valid"] == "out"   # two flips
    assert all(got[f"mon_{ch_}_{m}"] == "in" for ch_ in ("aw", "r")
               for m in ("valid", "ready", "addr"))
    assert got["m_r_io"] == got["s_aw_io"] == got["mon_r_io"] == "inout"


# ---------------------------------------------------------------- (b)

def test_monitor_tap():
    stage = comp("stage", [bundle("in", R.MIRROR), bundle("out", R.INITIATOR)],
                 [bind("in", "out")])
    tap = comp("tap", [bundle("m", R.MONITOR)])
    top = comp("top", [bundle("in", R.MIRROR), bundle("out", R.INITIATOR),
                       child("s", "stage"), child("mon", "tap")],
               [bind("in", "s.in"), bind("s.out", "out"), bind("mon.m", "s.out")])
    c = ctx(rv_bundle(), stage, tap, top)
    flatten_structure(c)
    assert ports(c.type_m["tap"]) == [("m_valid", "in", 1), ("m_ready", "in", 1),
                                      ("m_data", "in", 8)]
    s, mon = c.type_m["top"].module_instances
    assert conns(mon) == {"m_valid": "out_valid", "m_ready": "out_ready",
                          "m_data": "out_data"}
    assert conns(s)["out_ready"] == "out_ready"
    assert nets(c.type_m["top"]) == []


# ---------------------------------------------------------------- (c)

def extern_ctx():
    fifo = ir.DataTypeExtern(
        name="rv_fifo#(bit[7:0])", super=None, extern_name="fw_rv_fifo",
        fields=[inp("clk"), bundle("in", R.MIRROR), bundle("out", R.INITIATOR),
                inp("en"), outp("cnt", 4)],
        extern_params={"WIDTH": ir.ExprConstant(value=8), "DEPTH": ir.ExprConstant(value=2)},
        pins=[ir.ExternPin(name="clk", path=["clk"]),
              ir.ExternPin(name="in_vld", path=["in", "valid"]),     # renamed
              ir.ExternPin(name="in_rdy", path=["in", "ready"]),
              ir.ExternPin(name="in_dat", path=["in", "data"]),
              ir.ExternPin(name="out_vld", path=["out", "valid"]),
              ir.ExternPin(name="out_rdy", path=["out", "ready"]),
              ir.ExternPin(name="out_dat", path=["out", "data"]),
              ir.ExternPin(name="cfg", tie=ir.ExprConstant(value=0, width=4)),
              ir.ExternPin(name="en", path=["en"]),
              ir.ExternPin(name="dbg", open=True),
              ir.ExternPin(name="cnt_o", path=["cnt"])])
    top = comp("top_x", [inp("clk"), bundle("in", R.MIRROR), bundle("out", R.INITIATOR),
                         child("f", fifo.name)],
               [bind("clk", "f.clk"), bind("in", "f.in"), bind("f.out", "out"),
                bind("f.en", ir.ExprConstant(value=1, width=1))])
    return ctx(rv_bundle(), fifo, top)


def test_extern_child():
    c = extern_ctx()
    flatten_structure(c)
    top = c.type_m["top_x"]
    assert c.type_m["rv_fifo#(bit[7:0])"].fields[1].role is R.MIRROR   # untouched
    (f,) = top.module_instances
    assert (f.module, f.name) == ("fw_rv_fifo", "f")
    assert {k: v.value for k, v in f.parameters.items()} == {"WIDTH": 8, "DEPTH": 2}
    assert [pc.port for pc in f.connections] == [
        "clk", "in_vld", "in_rdy", "in_dat", "out_vld", "out_rdy", "out_dat",
        "cfg", "en", "dbg", "cnt_o"]
    assert conns(f) == {"clk": "clk", "in_vld": "in_valid", "in_rdy": "in_ready",
                        "in_dat": "in_data", "out_vld": "out_valid", "out_rdy": "out_ready",
                        "out_dat": "out_data", "cfg": (0, 4), "en": (1, 1), "dbg": None,
                        "cnt_o": "f_cnt_unused"}
    # An output nothing reads gets a net of its own, named so lint tools see
    # it is unread on purpose; an open pin of unknown type stays empty.
    assert nets(top) == ["f_cnt_unused"] and assigns(top) == []
    assert top.fields[-1].datatype.bits == 4


# ---------------------------------------------------------------- (d)

def test_own_in_to_own_out():
    t = comp("t", [inp("a", 4), outp("b", 4), outp("c", 4), outp("d", 3)],
             [bind("b", "a"), bind("a", "c"), bind("d", ir.ExprConstant(value=5, width=3))])
    c = ctx(t)
    flatten_structure(c)
    assert assigns(t) == [("b", "a"), ("c", "a"), ("d", (5, 3))]
    assert nets(t) == [] and t.module_instances == []


def test_local_signal_is_the_net():
    leaf = comp("leaf", [bundle("in", R.MIRROR)])
    src = comp("src", [bundle("out", R.INITIATOR)])
    t = comp("t", [ir.Field(name="v", datatype=u(1)), child("a", "src"), child("b", "leaf")],
             [bind("a.out.valid", "v"), bind("v", "b.in.valid"),
              bind("a.out.data", "b.in.data"), bind("b.in.ready", "a.out.ready")])
    c = ctx(rv_bundle(), leaf, src, t)
    flatten_structure(c)
    assert nets(t) == ["v", "b_in_ready", "a_out_data"]
    a, b = t.module_instances
    assert conns(a) == {"out_valid": "v", "out_ready": "b_in_ready", "out_data": "a_out_data"}
    assert conns(b) == {"in_valid": "v", "in_ready": "b_in_ready", "in_data": "a_out_data"}


# ---------------------------------------------------------------- (e)

def test_name_flat_collision():
    t = comp("t", [bundle("out", R.INITIATOR), inp("out_valid")])
    c = ctx(rv_bundle(), t)
    with pytest.raises(StructFlattenError, match="FW-E-NAME-FLAT") as ei:
        flatten_structure(c)
    assert ei.value.code == "FW-E-NAME-FLAT"
    assert "out_valid" in str(ei.value)


def test_name_flat_collision_array_element():
    t = comp("t", [bundle("u[0]", R.INITIATOR), bundle("u_0", R.INITIATOR)])
    with pytest.raises(StructFlattenError, match="FW-E-NAME-FLAT"):
        flatten_structure(ctx(rv_bundle(), t))


# ------------------------------------------------- parameterized structure (Z5)

def _p(name):
    return ir.ExprRefParam(name=name)


def _g(name):
    return ir.ExprRefLocal(name=name)


def _hp(*elems):
    return ir.ExprHierarchical(elements=[
        ir.ExprHierarchicalElem(name=e) if isinstance(e, str)
        else ir.ExprHierarchicalElem(name=e[0], subscript=e[1]) for e in elems])


def test_param_instance_array_and_generate():
    """A chain of n generic extern stages: an instance array, links in a
    generate loop, template parameters substituted into the extern's
    parameters and the nets' types."""
    rv = ir.DataTypeBundle(name="rv", super=None, fields=[
        outp("valid"), inp("ready"),
        ir.FieldInOut(name="data", datatype=ir.DataTypeRef(ref_name="T"), is_out=True)],
        template_params=[ir.TemplateParamType(name="T", kind=ir.TemplateParamKind.TYPE)])
    T = {"T": ir.DataTypeRef(ref_name="T")}
    stage = ir.DataTypeExtern(
        name="stage", super=None, extern_name="fifo",
        template_params=[ir.TemplateParamType(name="T", kind=ir.TemplateParamKind.TYPE),
                         ir.TemplateParamValue(name="d", kind=ir.TemplateParamKind.VALUE,
                                               value_type=u(32))],
        extern_params={"W": ir.ExprCall(func=ir.ExprRefUnresolved(name="bits"), args=[_p("T")]),
                       "D": _p("d")},
        fields=[ir.Field(name="i", datatype=ir.DataTypeRef(ref_name="rv"), role=R.MIRROR,
                         inst_params=T),
                ir.Field(name="o", datatype=ir.DataTypeRef(ref_name="rv"), role=R.INITIATOR,
                         inst_params=T)],
        pins=[ir.ExternPin(name=f"{b}_{m}", path=[b, m]) for b in ("i", "o")
              for m in ("valid", "ready", "data")])
    i, n = _g("i"), _p("n")
    one = ir.ExprConstant(value=1)
    chain = ir.DataTypeComponent(
        name="chain", super=None,
        template_params=[ir.TemplateParamType(name="T", kind=ir.TemplateParamKind.TYPE),
                         ir.TemplateParamValue(name="n", kind=ir.TemplateParamKind.VALUE,
                                               value_type=u(32))],
        fields=[ir.Field(name="in", datatype=ir.DataTypeRef(ref_name="rv"), role=R.MIRROR,
                         inst_params=T),
                ir.Field(name="out", datatype=ir.DataTypeRef(ref_name="rv"), role=R.INITIATOR,
                         inst_params=T),
                ir.Field(name="u", index_var="i",
                         datatype=ir.DataTypeArray(element_type=ir.DataTypeRef(ref_name="stage"),
                                                   size=2, size_expr=n),
                         inst_params={"T": ir.DataTypeRef(ref_name="T"),
                                      "d": ir.ExprBin(lhs=i, op=ir.BinOp.Add, rhs=one)})],
        bind_map=[ir.Bind(lhs=_hp(("u", ir.ExprConstant(value=0)), "i"), rhs=_hp("in")),
                  ir.Bind(lhs=_hp(("u", ir.ExprBin(lhs=n, op=ir.BinOp.Sub, rhs=one)), "o"),
                          rhs=_hp("out"))],
        generates=[ir.GenerateFor(
            var="i", start=ir.ExprConstant(value=0), label="g_1",
            cond=ir.ExprCompare(left=ir.ExprBin(lhs=i, op=ir.BinOp.Add, rhs=one),
                                ops=[ir.CmpOp.Lt], comparators=[n]),
            items=[ir.Bind(lhs=_hp(("u", i), "o"),
                           rhs=_hp(("u", ir.ExprBin(lhs=i, op=ir.BinOp.Add, rhs=one)), "i"))])])
    c = ctx(rv, stage, chain)
    flatten_structure(c)
    assert chain.flat_structural and not chain.bind_map
    assert [(f.name, f.datatype.ref_name if isinstance(f.datatype, ir.DataTypeRef) else None)
            for f in chain.fields if isinstance(f, ir.FieldInOut)][-1] == ("out_data", "T")
    nets = {f.name: f.datatype for f in chain.fields if not isinstance(f, ir.FieldInOut)}
    assert nets["u_i_data"].element_type.ref_name == "T" and nets["u_i_data"].size_expr is n
    loop, links = chain.generates
    assert loop.label == "u" and loop.var == "i"
    (mi,) = loop.items
    assert mi.module == "fifo" and mi.name == "u"
    w = mi.parameters["W"]
    assert isinstance(w, ir.ExprCall) and w.args[0].name == "T"   # $bits of the parent's T
    assert mi.parameters["D"].op == ir.BinOp.Add                    # d = i + 1
    sig = {pc.port: pc.signal for pc in mi.connections}
    assert sig["i_valid"].elements[0].name == "u_i_valid"
    assert sig["i_valid"].elements[0].subscript is mi.parameters["D"].lhs or \
        sig["i_valid"].elements[0].subscript.name == "i"
    a = {(x.lhs if isinstance(x.lhs, str) else x.lhs.elements[0].name):
         (x.rhs if isinstance(x.rhs, str) else x.rhs.elements[0].name) for x in chain.net_assigns}
    assert a == {"u_i_valid": "in_valid", "in_ready": "u_i_ready", "u_i_data": "in_data",
                 "out_valid": "u_o_valid", "u_o_ready": "out_ready", "out_data": "u_o_data"}
    assert links.label == "g_1" and len(links.items) == 3


def _fifo_ext(name="fifo", module="fifo"):
    """An extern with an rv in and out (pins i_*, o_*)."""
    return ir.DataTypeExtern(
        name=name, super=None, extern_name=module,
        fields=[bundle("i", R.MIRROR), bundle("o", R.INITIATOR)],
        pins=[ir.ExternPin(name=f"{b}_{m}", path=[b, m]) for b in ("i", "o")
              for m in ("valid", "ready", "data")])


def _sig_name(s):
    return s if isinstance(s, str) else s.elements[0].name


def test_param_children_in_generate_if():
    """A child in each arm of a generate if: its nets and its instance go in
    its arm's block; the connections made in the arm stay there."""
    use = _p("use_fifo")
    top = ir.DataTypeComponent(
        name="top", super=None,
        template_params=[ir.TemplateParamValue(name="use_fifo", kind=ir.TemplateParamKind.VALUE,
                                               value_type=u(1))],
        fields=[bundle("in", R.MIRROR), bundle("out", R.INITIATOR)],
        generates=[ir.GenerateIf(cond=use, label="g_1", items=[
            child("f", "fifo"), bind("f.i", "in"), bind("f.o", "out")], orelse=[
            child("w", "wire"), bind("w.i", "in"), bind("w.o", "out")])])
    c = ctx(rv_bundle(), _fifo_ext(), _fifo_ext("wire", "rv_wire"), top)
    flatten_structure(c)
    assert top.flat_structural and not top.module_instances and not top.net_assigns
    assert [f.name for f in top.fields] == ["in_valid", "in_ready", "in_data",
                                            "out_valid", "out_ready", "out_data"]
    (g,) = top.generates
    assert isinstance(g, ir.GenerateIf) and g.cond is use and g.label == "g_1"
    for arm, name, mod in ((g.items, "f", "fifo"), (g.orelse, "w", "rv_wire")):
        nets = {x.name for x in arm if isinstance(x, ir.Field)}
        assert nets == {f"{name}_{b}_{m}" for b in "io" for m in ("valid", "ready", "data")}
        (mi,) = [x for x in arm if isinstance(x, ir.ModuleInstance)]
        assert mi.module == mod and mi.name == name
        a = {_sig_name(x.lhs): _sig_name(x.rhs) for x in arm if isinstance(x, ir.NetAssign)}
        assert a[f"{name}_i_valid"] == "in_valid" and a["out_data"] == f"{name}_o_data"
        # Items order: nets, then the instance, then the assigns.
        kinds = [type(x).__name__ for x in arm]
        assert kinds.index("ModuleInstance") > max(i for i, k in enumerate(kinds) if k == "Field")


def test_param_child_connected_outside_its_block():
    top = ir.DataTypeComponent(
        name="top", super=None, fields=[bundle("in", R.MIRROR)],
        bind_map=[bind("f.i", "in")],
        generates=[ir.GenerateIf(cond=_p("x"), label="g_1", items=[child("f", "fifo")])])
    with pytest.raises(NotImplementedError, match="outside the generate block"):
        flatten_structure(ctx(rv_bundle(), _fifo_ext(), top))


def _arr(dt, n):
    return ir.DataTypeArray(element_type=dt, size=2, size_expr=n)


def test_param_port_arrays():
    """Own bundle and port arrays connected per index to an instance array:
    unpacked array ports, subscripts on both sides."""
    i, n = _g("i"), _p("n")
    lanes = ir.DataTypeComponent(
        name="lanes", super=None,
        template_params=[ir.TemplateParamValue(name="n", kind=ir.TemplateParamKind.VALUE,
                                               value_type=u(32))],
        fields=[ir.Field(name="in", datatype=_arr(ir.DataTypeRef(ref_name="rv"), n),
                         role=R.MIRROR),
                ir.Field(name="out", datatype=_arr(ir.DataTypeRef(ref_name="rv"), n),
                         role=R.INITIATOR),
                ir.FieldInOut(name="fire", datatype=_arr(u(1), n), is_out=True),
                ir.Field(name="u", index_var="i",
                         datatype=_arr(ir.DataTypeRef(ref_name="fifo"), n))],
        generates=[ir.GenerateFor(
            var="i", start=ir.ExprConstant(value=0), label="g_1",
            cond=ir.ExprCompare(left=i, ops=[ir.CmpOp.Lt], comparators=[n]),
            items=[ir.Bind(lhs=_hp(("u", i), "i"), rhs=_hp(("in", i))),
                   ir.Bind(lhs=_hp(("u", i), "o"), rhs=_hp(("out", i))),
                   ir.Bind(lhs=_hp(("fire", i)), rhs=_hp(("u", i), "o", "valid"))])])
    c = ctx(rv_bundle(), _fifo_ext(), lanes)
    ps = {p.name: p for p in flat_ports(lanes, c.type_m)}
    assert ps["in_valid"].dir == "in" and ps["in_ready"].dir == "out"
    assert isinstance(ps["in_data"].dtype, ir.DataTypeArray) and ps["in_data"].dtype.size_expr is n
    flatten_structure(c)
    port = {f.name: f for f in lanes.fields if isinstance(f, ir.FieldInOut)}
    assert set(port) == {"in_valid", "in_ready", "in_data", "out_valid", "out_ready",
                         "out_data", "fire"}
    assert port["out_data"].is_out and port["out_data"].datatype.element_type.bits == 8
    inst_loop, links = lanes.generates
    assert inst_loop.label == "u" and links.label == "g_1"
    a = {(x.lhs.elements[0].name, x.lhs.elements[0].subscript.name):
         (x.rhs.elements[0].name, x.rhs.elements[0].subscript.name) for x in links.items}
    assert a[("u_i_valid", "i")] == ("in_valid", "i")
    assert a[("in_ready", "i")] == ("u_i_ready", "i")
    assert a[("out_data", "i")] == ("u_o_data", "i")
    assert a[("fire", "i")] == ("u_o_valid", "i")


def test_param_child_port_arrays():
    """A parent connecting, per index, to a child's bundle array: the
    child's flattened ports are arrays, its nets array nets, the subscript
    on the net."""
    i, n = _g("i"), _p("n")
    lanes = ir.DataTypeComponent(
        name="lanes", super=None,
        template_params=[ir.TemplateParamValue(name="n", kind=ir.TemplateParamKind.VALUE,
                                               value_type=u(32))],
        fields=[ir.Field(name="in", datatype=_arr(ir.DataTypeRef(ref_name="rv"), n),
                         role=R.MIRROR)])
    top = ir.DataTypeComponent(
        name="top", super=None,
        template_params=[ir.TemplateParamValue(name="n", kind=ir.TemplateParamKind.VALUE,
                                               value_type=u(32))],
        fields=[ir.Field(name="in", datatype=_arr(ir.DataTypeRef(ref_name="rv"), n),
                         role=R.MIRROR),
                ir.Field(name="x", datatype=ir.DataTypeRef(ref_name="lanes"),
                         inst_params={"n": n})],
        generates=[ir.GenerateFor(
            var="i", start=ir.ExprConstant(value=0), label="g_1",
            cond=ir.ExprCompare(left=i, ops=[ir.CmpOp.Lt], comparators=[n]),
            items=[ir.Bind(lhs=_hp("x", ("in", i)), rhs=_hp(("in", i)))])])
    c = ctx(rv_bundle(), lanes, top)
    flatten_structure(c)
    nets = {f.name: f.datatype for f in top.fields if not isinstance(f, ir.FieldInOut)}
    assert isinstance(nets["x_in_valid"], ir.DataTypeArray) and nets["x_in_valid"].size_expr is n
    (mi,) = top.module_instances
    assert mi.module == "lanes" and mi.parameters == {"n": n}
    assert {pc.port: pc.signal for pc in mi.connections}["in_valid"] == "x_in_valid"
    (links,) = top.generates
    a = {(x.lhs.elements[0].name, x.lhs.elements[0].subscript.name):
         (x.rhs.elements[0].name, x.rhs.elements[0].subscript.name) for x in links.items}
    assert a[("x_in_valid", "i")] == ("in_valid", "i")
    assert a[("in_ready", "i")] == ("x_in_ready", "i")


def test_param_same_child_in_both_arms():
    """One child name in each arm of a generate if (a different type in
    each): the arms exclude each other, so the names (and the nets' names)
    may repeat; each arm's connections reach its own child."""
    top = ir.DataTypeComponent(
        name="top", super=None, fields=[bundle("in", R.MIRROR), bundle("out", R.INITIATOR)],
        generates=[ir.GenerateIf(cond=_p("use_fifo"), label="g_1", items=[
            child("u", "fifo"), bind("u.i", "in"), bind("u.o", "out")], orelse=[
            child("u", "wire"), bind("u.i", "in"), bind("u.o", "out")])])
    flatten_structure(ctx(rv_bundle(), _fifo_ext(), _fifo_ext("wire", "rv_wire"), top))
    (g,) = top.generates
    for arm, mod in ((g.items, "fifo"), (g.orelse, "rv_wire")):
        (mi,) = [x for x in arm if isinstance(x, ir.ModuleInstance)]
        assert mi.module == mod and mi.name == "u"
        assert {x.name for x in arm if isinstance(x, ir.Field)} == \
            {f"u_{b}_{m}" for b in "io" for m in ("valid", "ready", "data")}
        assert len([x for x in arm if isinstance(x, ir.NetAssign)]) == 6
    # Not in arms that exclude each other: a clash.
    bad = ir.DataTypeComponent(
        name="bad", super=None, fields=[bundle("in", R.MIRROR), child("u", "fifo")],
        generates=[ir.GenerateIf(cond=_p("x"), label="g_1", items=[child("u", "wire")])])
    with pytest.raises(StructFlattenError, match="FW-E-NAME-FLAT"):
        flatten_structure(ctx(rv_bundle(), _fifo_ext(), _fifo_ext("wire", "rv_wire"), bad))


# ------------------------------------------- open pins, packed types (M8)

def test_open_pin_typed_gets_unused_net():
    """An open extern pin whose type is known (from the module header) is
    connected to an ``_unused`` net of that type, its width substituted
    from the child's parameters; a name already taken gets a suffix."""
    W = ir.ExprRefParam(name="W")
    ext = ir.DataTypeExtern(
        name="x", super=None, extern_name="xmod", fields=[inp("a")],
        template_params=[ir.TemplateParamValue(name="W", kind=ir.TemplateParamKind.VALUE,
                                               value_type=u(32),
                                               default_value=ir.ExprConstant(value=4))],
        extern_params={"WIDTH": W},
        pins=[ir.ExternPin(name="a", path=["a"]),
              ir.ExternPin(name="dbg", open=True,
                           datatype=ir.DataTypeInt(bits=4, signed=False, width_expr=W))])
    top = comp("top", [inp("a"), ir.Field(name="u_dbg_unused", datatype=u(1)),
                       ir.Field(name="u", datatype=ir.DataTypeRef(ref_name="x"),
                                inst_params={"W": ir.ExprConstant(value=6)})],
               [bind("a", "u.a")])
    c = ctx(ext, top)
    flatten_structure(c)
    (mi,) = top.module_instances
    assert conns(mi) == {"a": "a", "dbg": "u_dbg_unused_1"}
    net = next(f for f in top.fields if f.name == "u_dbg_unused_1")
    assert net.datatype.width_expr.value == 6
    assert mi.parameters["WIDTH"].value == 6


def test_param_form_unread_output_gets_unused_net():
    """In the parameterized form, an output of an instance array nothing
    reads gets an ``_unused`` array net, indexed per instance."""
    leaf = comp("leaf", [inp("i"), outp("o", 3)])
    n = ir.ExprRefParam(name="n")
    top = comp("top", [inp("i"),
                       ir.Field(name="u", index_var="k",
                                datatype=ir.DataTypeArray(element_type=ir.DataTypeRef(ref_name="leaf"),
                                                          size=2, size_expr=n))])
    top.template_params = [ir.TemplateParamValue(name="n", kind=ir.TemplateParamKind.VALUE,
                                                 value_type=u(32),
                                                 default_value=ir.ExprConstant(value=2))]
    k = ir.ExprRefLocal(name="k")
    top.generates = [ir.GenerateFor(
        var="k", start=ir.ExprConstant(value=0),
        cond=ir.ExprCompare(left=k, ops=[ir.CmpOp.Lt], comparators=[n]), label="g",
        items=[ir.Bind(lhs=ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name="u", subscript=k),
                                                         ir.ExprHierarchicalElem(name="i")]),
                       rhs=hp("i"))])]
    c = ctx(leaf, top)
    flatten_structure(c)
    net = next(f for f in top.fields if f.name == "u_o_unused")
    assert isinstance(net.datatype, ir.DataTypeArray) and net.datatype.element_type.bits == 3
    (gen,) = [g for g in top.generates if isinstance(g, ir.GenerateFor) and g.label == "u"]
    (mi,) = gen.items
    o = next(pc.signal for pc in mi.connections if pc.port == "o")
    assert o.elements[0].name == "u_o_unused" and o.elements[0].subscript.name == "k"


def _pair_types():
    mode = ir.DataTypeEnum(name="p::mode_e", items={"A": 0, "B": 1}, width=2,
                           base_type=ir.DataTypeInt(bits=2, signed=False, four_state=True))
    pair = ir.DataTypeStruct(name="p::pair_t", super=None, packed=True, fields=[
        ir.Field(name="a", datatype=u(5)),
        ir.Field(name="m", datatype=ir.DataTypeRef(ref_name="p::mode_e"))])
    return mode, pair


def test_packed_struct_and_enum_ports_kept():
    """Ports, local signals and nets typed by a packed struct or enum keep
    their ``DataTypeRef``; a child's ``$bits(T)`` with ``T`` a packed struct
    folds to the struct's width."""
    mode, pair = _pair_types()
    T = ir.DataTypeRef(ref_name="T")
    leaf = comp("leaf", [ir.FieldInOut(name="i", datatype=T, is_out=False),
                         ir.FieldInOut(name="w", is_out=True, datatype=ir.DataTypeInt(
                             bits=7, signed=False, width_expr=ir.ExprCall(
                                 func=ir.ExprRefUnresolved(name="bits"),
                                 args=[ir.ExprRefParam(name="T")])))])
    leaf.template_params = [ir.TemplateParamType(name="T", kind=ir.TemplateParamKind.TYPE)]
    pref = ir.DataTypeRef(ref_name="p::pair_t")
    top = comp("top", [ir.FieldInOut(name="i", datatype=pref, is_out=False),
                       ir.Field(name="s", datatype=ir.DataTypeRef(ref_name="p::mode_e")),
                       ir.Field(name="u", datatype=ir.DataTypeRef(ref_name="leaf"),
                                inst_params={"T": pref})],
               [bind("i", "u.i")])
    c = ctx(mode, pair, leaf, top)
    flatten_structure(c)
    assert top.fields[0].datatype.ref_name == "p::pair_t"
    assert top.fields[1].datatype.ref_name == "p::mode_e"
    (mi,) = top.module_instances
    assert mi.parameters["T"].ref_name == "p::pair_t"
    w = next(f for f in top.fields if f.name == "u_w_unused")
    assert w.datatype.width_expr.value == 7          # $bits(p::pair_t) = 5 + 2
