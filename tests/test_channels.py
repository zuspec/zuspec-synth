"""Engine-to-engine channels (``ApiConnection`` of kind ``channel``): the
join in ``lower_sync_xings`` and the edits in ``passes.channels``, over
hand-built IR: ``top`` holds ``s -> m -> k``, each engine a ``run()`` in the
form ``guarded_to_task`` makes, with a get port ``i`` and a put port ``o``."""
import copy

import pytest

import zuspec.ir.core as ir
from zuspec.synth.passes.channels import ChannelError, cut_pass_through, share_channels
from zuspec.synth.passes.run_lower import RunLowerOptions
from zuspec.synth.passes.sync_xing_lower import SyncXingLowerError, lower_sync_xings

from test_domain_passes import child, comp, ctx, k, outp
from test_xing_pass import conn

BIT = ir.DataTypeInt(bits=1, signed=False)


def u(bits):
    return ir.DataTypeInt(bits=bits, signed=False)


def lo(n):
    return ir.ExprRefLocal(name=n)


def call(port, meth, *args):
    return ir.ExprCall(func=ir.ExprAttribute(value=ir.ExprHierarchical(
        elements=[ir.ExprHierarchicalElem(name=port)]), attr=meth), args=list(args))


def asg(n, v):
    return ir.StmtAssign(targets=[lo(n)], value=v)


def do(port, meth, *args):
    return ir.StmtExpr(expr=call(port, meth, *args))


def both(*v):
    return ir.ExprBool(op=ir.BoolOp.And, values=list(v))


def inv(e):
    return ir.ExprUnary(op=ir.UnaryOp.Invert, operand=e)


def eng(name, load=None, go=None, act=None, more=(), pre=(), orelse=(), bits=8, extra=(), fields=()):
    """A pass-through, but for what the arguments change."""
    decl = [ir.StmtAnnAssign(target=lo(n), annotation=ir.ExprRefUnresolved(name="logic"), ir_type=t)
            for n, t in (("i_has", BIT), ("i_item", u(bits)), ("o_room", BIT), ("f", BIT))]
    body = [asg("i_has", call("i", "has")), asg("i_item", call("i", "item")),
            asg("o_room", call("o", "room")), asg("f", go or both(lo("i_has"), lo("o_room"))),
            ir.StmtIf(test=lo("f"), body=act or [do("o", "load", load or lo("i_item")), do("i", "pop")],
                      orelse=list(orelse), pragmas={"fw_action": "pass"}), *more,
            ir.StmtExpr(expr=ir.ExprCall(func=lo("tick"), args=[lo("this")]))]
    run = ir.ProcBlock(name="run", kind=ir.ProcKind.TASK, func="run", lower=True, body=[
        *decl, *pre, ir.StmtWhile(test=k(True), body=body)])
    eps = [ir.ApiEndpoint(name=n, kind="port", api=a, api_params={"T": u(bits)})
           for n, a in (("i", "fw_get_if"), ("o", "fw_put_if"))]
    return comp(name, list(fields), proc_blocks=[run], api_endpoints=eps + list(extra))


def design(mid=None, src=None, conns=("s.o m.i", "m.o k.i"), insts="s:src m:mid k:snk"):
    top = comp("top", [child(*x.split(":")) for x in insts.split()],
               api_connections=[conn(*c.split(), kind="channel") for c in conns])
    return ctx(src or eng("src", load=inv(lo("i_item"))), mid or eng("mid"),
               eng("snk", load=inv(lo("i_item"))), top)


def chans(c):
    return [(".".join(x.src), ".".join(x.dst)) for x in c.type_m["top"].api_connections]


# --- the join

def test_join():
    c = design()
    lower_sync_xings(c, RunLowerOptions())
    t = c.type_m["top"]
    pins = [f.name for f in t.fields if isinstance(f, ir.FieldInOut)]
    assert sorted(pins) == sorted(f"{p}_{r}" for p in ("s_i", "k_o") for r in ("valid", "ready", "data"))
    nets = {f.name for f in t.fields if not isinstance(f, ir.FieldInOut)} - {"s", "m", "k"}
    assert nets == {f"{p}_{r}" for p in ("s_o", "m_o") for r in ("valid", "ready", "data")}
    b = {".".join(e.name for e in x.lhs.elements): x.rhs.elements[0].name for x in t.bind_map}
    for r in ("valid", "ready", "data"):
        assert b[f"s.o_{r}"] == b[f"m.i_{r}"] == f"s_o_{r}"
        assert b[f"m.o_{r}"] == b[f"k.i_{r}"] == f"m_o_{r}"
        assert b[f"k.o_{r}"] == f"k_o_{r}"


@pytest.mark.parametrize("kw,msg", [
    ({"conns": ["s.o m.i", "s.o k.i"]}, "'s.o' is in two channels"),
    ({"conns": ["s.o x.i"]}, "'x.i' is not a port of an instance"),
    ({"conns": ["s.o m.nope"]}, "'m.nope' has no valid pin"),
    ({"conns": ["m.i s.o"]}, "'m.i' is the wrong way round"),
    ({"conns": ["s.o m.o"]}, "'m.o' is the wrong way round"),
    ({"src": eng("src", bits=9)}, "different item types"),
])
def test_join_refused(kw, msg):
    with pytest.raises(SyncXingLowerError, match=msg) as e:
        lower_sync_xings(design(**copy.deepcopy(kw)), RunLowerOptions())
    assert e.value.code == "FW-E-EMIT-CHANNEL"


def test_join_net_name_taken():
    c = design()
    c.type_m["top"].fields.append(outp("s_o_valid"))
    with pytest.raises(SyncXingLowerError, match="'s_o_valid'.*has the name of another field"):
        lower_sync_xings(c, RunLowerOptions())


# --- the cut

def test_cut():
    c = design()
    cut_pass_through(c, "top", ["m"])
    assert chans(c) == [("s.o", "k.i")]
    assert [f.name for f in c.type_m["top"].fields] == ["s", "k"] and "mid" not in c.type_m
    lower_sync_xings(c, RunLowerOptions())
    assert not any(f.name.startswith("m_") for f in c.type_m["top"].fields)


def test_cut_forms():
    """Guard terms and the two operations in either order."""
    c = design(eng("mid", go=both(lo("o_room"), lo("i_has")),
                   act=[do("i", "pop"), do("o", "load", lo("i_item"))]))
    cut_pass_through(c, "top", ["m"])
    assert chans(c) == [("s.o", "k.i")]


def test_cut_two_in_a_row():
    """Both instances of one component; it goes with the last one."""
    conns, insts = ["s.o m.i", "m.o n.i", "n.o k.i"], "s:src m:mid n:mid k:snk"
    c = design(conns=conns, insts=insts)
    cut_pass_through(c, "top", ["n"])
    assert chans(c) == [("s.o", "m.i"), ("m.o", "k.i")] and "mid" in c.type_m
    c = design(conns=conns, insts=insts)
    cut_pass_through(c, "top", ["m", "n"])
    assert chans(c) == [("s.o", "k.i")] and "mid" not in c.type_m


@pytest.mark.parametrize("kw,msg", [
    ({"load": inv(lo("i_item"))}, "loads 'o' with something other than the unchanged item"),
    ({"load": lo("i_has")}, "loads 'o' with something other than the unchanged item"),
    ({"go": lo("i_has")}, "'f' is not the plain condition"),
    ({"go": both(lo("i_has"), lo("o_room"), lo("en"))}, "'f' is not the plain condition"),
    ({"go": both(lo("i_has"), inv(lo("o_room")))}, "'f' is not the plain condition"),
    ({"act": [do("i", "pop")]}, r"is not one 'o.load' and one 'i.pop' \(it calls i.pop\)"),
    ({"act": [do("o", "load", lo("i_item"))]}, "is not one 'o.load' and one 'i.pop'"),
    ({"act": [do("o", "load", lo("i_item")), do("i", "pop"), asg("f", k(0))]}, "StmtAssign"),
    ({"orelse": [do("i", "pop")]}, "not guarded by just"),
    ({"more": [do("i", "pop")]}, "more than one action"),
    ({"more": [asg("f", k(0))]}, "more than one action"),
    ({"pre": [do("i", "pop")]}, "before its loop"),
    ({"fields": [outp("busy")]}, r"it has fields \(busy\)"),
    ({"extra": [ir.ApiEndpoint(name="q", kind="port", api="fw_put_if")]}, "one get port and one put port"),
])
def test_cut_refused(kw, msg):
    c = design(eng("mid", **copy.deepcopy(kw)))
    with pytest.raises(ChannelError, match=f"cannot cut out 'm': 'mid' is not a pass-through: .*{msg}"):
        cut_pass_through(c, "top", ["m"])
    assert chans(c) == [("s.o", "m.i"), ("m.o", "k.i")] and "mid" in c.type_m


@pytest.mark.parametrize("name,kw,msg", [
    ("x", {}, "no such instance"),
    ("s", {}, "0 in and 1 out"),
    ("m", {"conns": ["s.o m.i", "m.o s.i"]}, "'s' would feed itself"),
])
def test_cut_wrong_place(name, kw, msg):
    with pytest.raises(ChannelError, match=msg):
        cut_pass_through(design(**kw), "top", [name])


def test_cut_changes_type():
    """A stage that narrows its item, and one that widens it again: cutting
    both would lose the truncation with no type left to differ."""
    nar, wid = eng("nar"), eng("wid")
    nar.api_endpoints[0].api_params = wid.api_endpoints[1].api_params = {"T": u(16)}
    c = design(conns=["s.o m.i", "m.o n.i", "n.o k.i"], insts="s:src m:nar n:wid k:snk")
    c.type_m.update(nar=nar, wid=wid)
    with pytest.raises(ChannelError, match="'nar' is not a pass-through: 'i' and 'o' carry different"):
        cut_pass_through(c, "top", ["m", "n"])


# --- the shared buffer

def test_share():
    c = design()
    assert share_channels(c, "top", ["all"]) == "src.o=2;mid.i=0;mid.o=2;snk.i=0"
    assert share_channels(c, "top", ["snk.i"]) == "mid.o=2;snk.i=0"
    assert share_channels(c, "top", []) == ""
    with pytest.raises(ChannelError, match="not the consumer end"):
        share_channels(c, "top", ["mid.o"])
    cut_pass_through(c, "top", ["m"])
    assert share_channels(c, "top", ["all"]) == "src.o=2;snk.i=0"
