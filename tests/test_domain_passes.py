"""The domain passes (fw-hdl core-domains-plan §6.3): resolution, crossing
and realization, over hand-built concrete IR."""
import pytest

import zuspec.ir.core as ir
from zuspec.synth.passes.domains import Resolution, check_crossings, realize, severity_option

C, RS = "fw_clock_kind", "fw_reset_kind"
S = ir.DomainSeverity
BR = ir.BundleRole


def k(v):
    return ir.ExprConstant(value=v)


def u1():
    return ir.DataTypeInt(bits=1, signed=False)


def inp(name):
    return ir.FieldInOut(name=name, datatype=u1(), is_out=False)


def outp(name):
    return ir.FieldInOut(name=name, datatype=u1(), is_out=True)


def sig(name):
    return ir.Field(name=name, datatype=u1())


def bundle(name, role):
    return ir.Field(name=name, datatype=ir.DataTypeRef(ref_name="rv"), role=role)


def child(name, tname):
    return ir.Field(name=name, datatype=ir.DataTypeRef(ref_name=tname))


def hp(path):
    return ir.ExprHierarchical(elements=[ir.ExprHierarchicalElem(name=n) for n in path.split(".")])


def bind(a, b):
    return ir.Bind(lhs=hp(a), rhs=hp(b))


def ref(decl=None, kind=None, assoc="", target=""):
    return ir.DomainRef(decl=decl, kind=kind, assoc=assoc,
                        target=target.split(".") if target else [])


def dom(name, kind=C, deriv="root", sources=()):
    return ir.DomainDecl(name=name, kind=kind, deriv=deriv, sources=list(sources))


def assoc(target, d, kind=C, name=""):
    return ir.DomainAssoc(target=target.split(".") if target else [], kind=kind, assoc=name,
                          domain=d)


def comp(name, fields=(), binds=(), **kw):
    return ir.DataTypeComponent(name=name, super=None, fields=list(fields),
                                bind_map=list(binds), **kw)


def ext(name, pins, fields=()):
    return ir.DataTypeExtern(name=name, super=None, extern_name=name, fields=list(fields),
                             pins=pins)


def dpin(name, kind=C, d=None, out=False, low=None):
    return ir.ExternPin(name=name, domain_kind=kind, domain=d, output=out,
                        domain_attr={} if low is None else {"active_low": k(low)})


def kinds():
    clock = ir.DataTypeDomainKind(
        name=C, derivations={"root": ir.DomainDerivDecl(),
                             "derived": ir.DomainDerivDecl(sources=["from"])},
        severities={"same": S.NONE, "related": S.INFO, "unrelated": S.ERROR},
        port_names={"/": "clk", "wr/": "wr_clk", "out/": "out_clk"})
    reset = ir.DataTypeDomainKind(
        name=RS, derivations={"root": ir.DomainDerivDecl()},
        severities={"same": S.NONE, "related": S.WARNING, "unrelated": S.ERROR},
        pin_default={"active_low": k(0)},
        port_names={"/active_low=0": "rst", "/active_low=1": "rst_n"})
    marker = ir.DataTypeDomainKind(name="macro_kind", physical=False,
                                   severities={"same": S.NONE, "related": S.INFO,
                                               "unrelated": S.INFO})
    return [clock, reset, marker]


def ctx(*types):
    c = ir.Context()
    for t in kinds() + [ir.DataTypeBundle(name="rv", super=None,
                                          fields=[outp("valid"), inp("ready")])] + list(types):
        c.type_m[t.name] = t
    return c


def diags(ds):
    return sorted((d.id, d.path) for d in ds)


# ------------------------------------------------------------- resolution

def _lookup_ctx():
    # leaf: set(this.b, get(this, "wr"))
    leaf = comp("leaf", [inp("i"), bundle("b", BR.MIRROR)],
                domain_assocs=[assoc("b", ref(kind=C, assoc="wr"))])
    mid = comp("mid", [child("l", "leaf")],
               domains=[dom("m", sources=[ref(kind=C)], deriv="derived")])
    top = comp("top", [child("u", "mid"), child("v", "mid")],
               domains=[dom("c0"), dom("c1"), dom("c2", deriv="derived",
                                                    sources=[ref(decl="c0")])],
               domain_assocs=[assoc("", ref(decl="c0")),
                              assoc("v", ref(decl="c1")),
                              assoc("v", ref(decl="c2"), name="wr")])
    return ctx(leaf, mid, top)


def test_lookup():
    res = Resolution(_lookup_ctx(), "top")
    i = res.by_path
    assert [x.path for x in res.insts] == ["top", "top.u", "top.u.l", "top.v", "top.v.l"]
    # defaults inherit; a named association falls back to the default
    assert res.get(i["top.u.l"], C).path == "top.c0"
    assert res.get(i["top.v.l"], C).path == "top.c1"
    assert res.get(i["top.v"], C, "wr").path == "top.c2"
    assert res.get(i["top.u"], C, "wr").path == "top.c0"
    # an interface: its own association (leaf's "wr", which no leaf has:
    # the leaf's default), else the component's default
    assert res.get_iface(i["top.v.l"], ["b", "valid"], C).path == "top.c1"
    assert res.get_iface(i["top.v.l"], ["i"], C).path == "top.c1"
    # a domain declared over get(this): resolved per instance
    mu, mv = i["top.u"].doms["m"], i["top.v"].doms["m"]
    assert [s.path for s in res.sources(mu)] == ["top.c0"]
    assert [s.path for s in res.sources(mv)] == ["top.c1"]
    assert res.relate(mu, i["top"].doms["c0"]) is ir.DomainRel.RELATED
    assert res.relate(mv, i["top"].doms["c0"]) is ir.DomainRel.UNRELATED
    assert res.relate(i["top"].doms["c2"], i["top"].doms["c0"]) is ir.DomainRel.RELATED
    assert res.get(i["top"], RS) is None


def test_ref_forms():
    res = Resolution(_lookup_ctx(), "top")
    top = res.by_path["top"]
    assert res.ref(top, ref(decl="c1")).path == "top.c1"
    assert res.ref(top, ref(kind=C, target="v")).path == "top.c1"
    assert res.ref(top, ref(kind=C, assoc="wr", target="v")).path == "top.c2"
    assert res.ref(top, ref(kind=C, target="v.l.b")).path == "top.c1"
    assert res.ref(top, None) is None


def test_parameterized_refused():
    t = comp("top", template_params=[ir.TemplateParamValue(
        name="N", kind=ir.TemplateParamKind.VALUE, value_type=u1(), default_value=k(1))])
    with pytest.raises(NotImplementedError, match="parameterized"):
        Resolution(ctx(t), "top")


# --------------------------------------------------------------- crossing

def _cross_ctx(waivers=()):
    src = comp("src", [outp("o")])
    snk = comp("snk", [inp("i")])
    bsrc = comp("bsrc", [bundle("out", BR.INITIATOR)])
    bsnk = comp("bsnk", [bundle("in", BR.MIRROR)])
    top = comp(
        "top",
        [inp("x"), sig("s")] + [child(f"a{n}", "src") for n in range(4)]
        + [child(f"b{n}", "snk") for n in range(5)] + [child("a4", "bsrc"), child("b5", "bsnk")],
        [bind("b0.i", "a0.o"), bind("b1.i", "a1.o"), bind("b2.i", "a2.o"),
         bind("s", "a3.o"), bind("b3.i", "s"), bind("b4.i", "x"), bind("b5.in", "a4.out")],
        domains=[dom("c0"), dom("c1", deriv="derived", sources=[ref(decl="c0")]), dom("c2")],
        domain_assocs=[assoc("", ref(decl="c0")), assoc("b1", ref(decl="c1")),
                       assoc("b2", ref(decl="c2")), assoc("b3", ref(decl="c2")),
                       assoc("x", ref(decl="c2")), assoc("b5", ref(decl="c2"))],
        domain_waivers=list(waivers))
    return ctx(src, snk, bsrc, bsnk, top)


def test_crossings():
    res = Resolution(_cross_ctx(), "top")
    got = check_crossings(res)
    # b0: same domain, nothing; b4.i (top's default) from top's own input
    # x (c2): on the lesser path, b4's
    assert diags(got) == [("FW-E-DOM-CROSS", "top.a2.o"),     # unrelated
                          ("FW-E-DOM-CROSS", "top.a3.o"),     # through a local signal
                          ("FW-E-DOM-CROSS", "top.a4.out"),   # a bundle, once
                          ("FW-E-DOM-CROSS", "top.b4.i"),     # an own port
                          ("FW-I-DOM-CROSS", "top.a1.o")]     # related
    msg = next(d.msg for d in got if d.path == "top.a1.o")
    assert msg == "fw_clock_kind crossing from top.c0 to top.c1 (top.b1.i)"
    assert next(d.severity for d in got if d.path == "top.a1.o") == "info"


def test_severity_option():
    res = Resolution(_cross_ctx(), "top")
    got = check_crossings(res, {C: {"unrelated": "warning", "related": "none"}})
    assert {d.id for d in got} == {"FW-W-DOM-CROSS"}
    assert not any(d.path == "top.a1.o" for d in got)


def test_severity_option_forms():
    want = {"fw_reset_kind": {"unrelated": "warning"}, "fw_clock_kind": {"related": "none"}}
    assert severity_option("fw_reset_kind.unrelated=warning, fw_clock_kind.related=none") == want
    assert severity_option(want) == want
    assert severity_option("") == {} and severity_option(None) == {}
    for bad in ("fw_reset_kind=warning", "fw_reset_kind.close=warning",
                "fw_reset_kind.unrelated=fatal", {"fw_reset_kind": "warning"}):
        with pytest.raises(ValueError):
            severity_option(bad)


def test_waivers():
    W = ir.DomainWaiver
    res = Resolution(_cross_ctx([W(kind=C, a=["b2", "i"], b=["a2", "o"], reason="quasi-static"),
                                 W(kind=C, a=["a0", "o"], b=["b0", "i"], reason="no crossing"),
                                 W(kind=RS, a=["a3", "o"], b=["b3", "i"], reason="wrong kind")]),
                     "top")
    got = diags(check_crossings(res))
    assert ("FW-E-DOM-CROSS", "top.a2.o") not in got
    assert ("FW-E-DOM-CROSS", "top.a3.o") in got
    assert ("FW-W-DOM-WAIVE", "top.a0.o") in got and ("FW-W-DOM-WAIVE", "top.a3.o") in got


def test_marker_kind_crossing_and_null():
    src, snk = comp("src", [outp("o")]), comp("snk", [inp("i")])
    top = comp("top", [child("a", "src"), child("b", "snk"), child("c", "snk")],
               [bind("b.i", "a.o"), bind("c.i", "a.o")],
               domains=[dom("m0", kind="macro_kind"), dom("m1", kind="macro_kind")],
               domain_assocs=[assoc("a", ref(decl="m0"), kind="macro_kind"),
                              assoc("b", ref(decl="m1"), kind="macro_kind")])
    got = check_crossings(Resolution(ctx(src, snk, top), "top"))
    # c resolves to no macro domain: not checked
    assert diags(got) == [("FW-I-DOM-CROSS", "top.a.o")]


# ------------------------------------------------------------ realization

def _real_ctx(extra_mid=None, mid_fields=()):
    """top drives clk and rst_n from its ports; two instances of mid wrap a
    reset sink each (one active low, one active high in the second class),
    and a clock divider whose output drives mid's named association
    ``out``; a sink below mid reads ``out``."""
    sink_lo = ext("sink_lo", [dpin("clk"), dpin("rst_n", RS, low=1)])
    sink_hi = ext("sink_hi", [dpin("clk"), dpin("rst", RS, low=0)])
    div = ext("div", [dpin("clk_i"), dpin("clk_o", d=ref(kind=C, assoc="out"), out=True)])
    osink = ext("osink", [dpin("clk")])
    mid = comp("mid", list(mid_fields) + [child("s", "sink_lo"), child("d", "div"),
                                          child("o", "osink")],
               domain_assocs=[assoc("d", ref(kind=C, assoc="out"), name="out"),
                              assoc("o", ref(kind=C, assoc="out"))],
               **(extra_mid or {}))
    mid2 = comp("mid2", [child("s", "sink_lo"), child("t", "sink_hi")])
    top = comp("top", [inp("clk_i"), inp("rst_ni"), child("u", "mid"), child("v", "mid"),
                       child("w", "mid2")],
               domains=[dom("clk"), dom("rst", RS), dom("slow", deriv="derived",
                                                       sources=[ref(decl="clk")])],
               domain_assocs=[assoc("", ref(decl="clk")), assoc("", ref(decl="rst"), RS),
                              assoc("u", ref(decl="slow"), name="out"),
                              assoc("v", ref(decl="slow"), name="out")],
               domain_drivers=[ir.DomainDriver(domain=ref(decl="clk"), signal=["clk_i"]),
                               ir.DomainDriver(domain=ref(decl="rst"), signal=["rst_ni"],
                                               attr={"active_low": k(1)})])
    return ctx(sink_lo, sink_hi, div, osink, mid, mid2, top)


def _ports(r, t):
    return [(p.kind, p.assoc, p.name, "out" if p.output else "in") for p in r.ports.get(t, [])]


def test_ports():
    r = realize(Resolution(_real_ctx(), "top"))
    assert r.diags == []
    assert sorted(r.realized) == ["top.clk", "top.rst", "top.slow"]
    assert _ports(r, "mid") == [(C, "", "clk", "in"), (C, "out", "out_clk", "out"),
                                (RS, "", "rst_n", "in")]
    # the sinks disagree on polarity: the kind's default (active high)
    assert _ports(r, "mid2") == [(C, "", "clk", "in"), (RS, "", "rst", "in")]
    # top creates and drives its domains: local nets, no ports
    assert _ports(r, "top") == []


def test_port_name_and_collision():
    pn = ir.DomainPortName(kind=C, assoc="", port="ck")
    r = realize(Resolution(_real_ctx({"domain_port_names": [pn]}, [inp("out_clk")]), "top"))
    assert _ports(r, "mid")[0] == (C, "", "ck", "in")
    assert diags(r.diags) == [("FW-E-DOM-PORTNAME", "top.u")]


def test_nodriver_and_local_net():
    sink = ext("sink", [dpin("clk")])
    blk = comp("blk", [child("e", "sink")], domains=[dom("own")],
               domain_assocs=[assoc("e", ref(decl="own"))])
    top = comp("top", [child("b", "blk")])
    r = realize(Resolution(ctx(sink, blk, top), "top"))
    assert diags(r.diags) == [("FW-E-DOM-NODRIVER", "top.b.own")]
    assert _ports(r, "blk") == []          # created in blk: a local net
