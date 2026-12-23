"""from_core lowers a G-form task's channel ops (scoping §4 item 3): has/item
on a get port read its buffer (rv_if's, BUF 1: a FIFO of one entry), room
on a put port; pop/load move its pointers, each an atomic call region.

The input is guarded_to_task's rewrite of zuspec-fe-sv's G-form fixture
``GMOD`` (test_module_mapper.py, loaded by path)."""
import dataclasses as dc
import importlib.util
import os

import pytest

pytest.importorskip("pyslang")
pytest.importorskip("zuspec.fe.sv.module_mapper")

import zuspec.ir.core as ir
from zuspec.synth.passes.guarded_to_task import guarded_to_task, is_gform
from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.from_core import FromCoreError, task_design

_TMM = os.path.join(os.path.dirname(__file__), "..", "..", "zuspec-fe-sv", "tests", "unit",
                    "test_module_mapper.py")


@pytest.fixture(scope="module")
def tmm():
    if not os.path.isfile(_TMM):
        pytest.skip("zuspec-fe-sv tests not beside zuspec-synth")
    spec = importlib.util.spec_from_file_location("_tmm_gfc", _TMM)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# rd_cmd_chan's shape (fw-verilog-axi glib): a pass-through. GMOD assigns a
# struct literal to a local struct, which from_core does not type yet.
PASS = """
module eng (input logic clk, input logic rst, rv_if.cons desc, rv_if.prod out);
  import tp::*;
  always_ff @(posedge clk)
    if (!rst && desc.has && out.room) begin : pass
      out.load(desc.item);
      desc.pop();
    end
endmodule
"""


def _td(tmm, src=None, depths=None, states=frozenset(), halves=None, item=None):
    comp, errs = tmm._gmap(tmm._wrap(src or PASS))
    assert errs == [] and comp is not None
    guarded_to_task(comp)
    # the item type, tp::desc_t, as a 12-bit vector (packed struct layout is not under test)
    refs = {d.ir_type.ref_name for d in comp.proc_blocks[0].body
            if isinstance(d, ir.StmtAnnAssign) and isinstance(d.ir_type, ir.DataTypeRef)}
    tm = {r: ir.DataTypeInt(bits=12, signed=False) for r in refs | {"tp::desc_t"}}
    if item is not None:
        tm["tp::desc_t"] = item
    return task_design(comp, comp.proc_blocks[0], {}, type_m=tm, depths=depths, states=states,
                       halves=halves)


def _regions(x, out):
    if isinstance(x, list):
        for y in x:
            _regions(y, out)
    elif isinstance(x, P.Region):
        out.append(x.call)
        _regions(x.body, out)
    elif dc.is_dataclass(x) and not isinstance(x, type):
        for f in dc.fields(x):
            v = getattr(x, f.name)
            if isinstance(v, list) or (dc.is_dataclass(v) and not isinstance(v, type)):
                _regions(v, out)
    return out


def test_channel_ops_lower_to_fifos(tmm):
    td = _td(tmm)
    pins = {(p.port, p.role, p.out) for p in td.pins}
    assert pins == {("desc", "valid", False), ("desc", "data", False), ("desc", "ready", True),
                    ("out", "valid", True), ("out", "data", True), ("out", "ready", False)}
    names = {v.name for v in td.design.vars}
    # one-entry buffers (rv_if BUF 1) on both sides, a put port's too
    assert {"run_desc_wp", "run_desc_rp", "run_desc_m0",
            "run_out_wp", "run_out_rp", "run_out_m0"} <= names
    assert not any(n.startswith("run_out_q") for n in names)     # not the posted slot
    assert {"desc.pop", "out.load"} <= set(_regions(td.design.procs, []))


def test_depth_from_task_design(tmm):
    names = {v.name for v in _td(tmm, depths={"desc": 2, "out": 4}).design.vars}
    assert {"run_desc_m1", "run_out_m3"} <= names and "run_desc_m2" not in names


def test_depth0_get_reads_pins(tmm):
    # no buffer on desc (the producer's FIFO is the channel's): has/item are
    # the pins, ready is the pop's guard as a net of the cycle's start state
    td = _td(tmm, depths={"desc": 0})
    names = {v.name for v in td.design.vars}
    assert not any(n.startswith(("run_desc_wp", "run_desc_rp", "run_desc_m", "run_desc_w"))
                   for n in names)
    assert {"run_out_wp", "run_out_m0"} <= names
    rdy = next(a for a in td.design.assigns if a.var.name == "desc_ready")
    leaves = {v.name for v in T.leaves(rdy.value)}
    assert leaves == {"desc_valid", "run_out_wp", "run_out_rp"}
    assert "desc.pop" not in set(_regions(td.design.procs, []))
    assert ("desc", "ready", True) in {(p.port, p.role, p.out) for p in td.pins}


# 16.2a: desc_t as {hi[7:0], len[3:0]} (len the low 4 bits)
_DESC = ir.DataTypeStruct(name="tp::desc_t", super=None, packed=True, fields=[
    ir.Field(name="hi", datatype=ir.DataTypeInt(bits=8, signed=False)),
    ir.Field(name="len", datatype=ir.DataTypeInt(bits=4, signed=False))])


def test_depth0_half_slot(tmm):
    # a half slot on desc: a valid flag and .len in registers, loaded from
    # the pins; has() is the flag, item() the pins with .len from its register
    td = _td(tmm, depths={"desc": 0}, halves={"desc": ("len",)}, item=_DESC)
    vs = {v.name: v for v in td.design.vars}
    assert vs["run_desc_hv"].w == 1 and vs["run_desc_h_len"].w == 4
    assert vs["run_desc_h_len"].attrs["fw_half_lo"] == 0
    assert not any(n.startswith(("run_desc_wp", "run_desc_rp", "run_desc_m")) for n in vs)
    rdy = next(a for a in td.design.assigns if a.var.name == "desc_ready")
    assert "run_desc_hv" in {v.name for v in T.leaves(rdy.value)}


def test_half_slot_needs_depth0_and_field(tmm):
    with pytest.raises(FromCoreError, match="half slot on desc"):
        _td(tmm, depths={"desc": 1}, halves={"desc": ("len",)}, item=_DESC)
    with pytest.raises(FromCoreError, match="no field 'nope'"):
        _td(tmm, depths={"desc": 0}, halves={"desc": ("nope",)}, item=_DESC)


def test_depth0_put_port_refused(tmm):
    with pytest.raises(FromCoreError, match="depth 0"):
        _td(tmm, depths={"out": 0})


# 14.3b: a put driven from state (spec `<mod>.<put>=0s`, loans.put_from_state):
# beat's item and guard are registers no other action may change while it waits
HOLD = """
module eng (input logic clk, input logic rst, rv_if.cons desc, rv_if.prod out);
  import tp::*;
  logic       busy;
  logic [7:0] x;
  always_ff @(posedge clk)
    if (rst) busy <= 1'b0;
    else begin
      if (!busy && desc.has) begin : start
        x <= x + 8'd3; busy <= 1'b1;
        desc.pop();
      end
      if (busy && out.room) begin : beat
        out.load(x);
        busy <= 1'b0;
      end
    end
endmodule
"""


def test_put_from_state(tmm):
    # no slot: out_valid = busy, out_data = x, neither reads out_ready
    td = _td(tmm, HOLD, depths={"out": 0}, states={"out"})
    names = {v.name for v in td.design.vars}
    assert not any(n.startswith(("run_out_wp", "run_out_rp", "run_out_m", "run_out_q"))
                   for n in names), names
    val = {a.var.name: {v.name for v in T.leaves(a.value)} for a in td.design.assigns}
    assert val["out_valid"] == {"run_busy"}, val
    assert val["out_data"] == {"run_x"}, val
    assert ("out", "ready", False) in {(p.port, p.role, p.out) for p in td.pins}


def test_put_from_state_refused(tmm):
    # start may fire while busy and change x, beat's item: FW-E-EMIT-DEPTH with the reason
    with pytest.raises(FromCoreError, match="start may change") as e:
        _td(tmm, HOLD.replace("if (!busy && desc.has)", "if (desc.has)"),
            depths={"out": 0}, states={"out"})
    assert e.value.code == "FW-E-EMIT-DEPTH"


# P-form: rv_if's put returns once the item is buffered, not when it is taken
PPUT = """
module eng (input logic clk, input logic rst, rv_if.cons desc, rv_if.prod out);
  import tp::*;
  always begin
    logic [7:0] x;
    desc.get(x);
    out.put(x);
    out.put(x + 8'd1);
  end
endmodule
"""


def _ptd(tmm, depths=None, module=True):
    comp, errs = tmm._map(tmm._wrap(PPUT))
    assert errs == [] and comp is not None
    if module:
        assert not is_gform(comp)           # as the front end asks of each module
    else:
        for b in comp.proc_blocks:          # a class component's run(): no note
            vars(b).pop("fw_buffered_puts", None)
    return task_design(comp, comp.proc_blocks[0], {}, depths=depths,
                       type_m={"tp::desc_t": ir.DataTypeInt(bits=8, signed=False)})


def test_pform_put_buffered_by_default(tmm):
    # same design as `=1`; `=0`, and a class component's put, wait until taken
    dflt, one, zero = (repr(_ptd(tmm, d).design) for d in (None, {"out": 1}, {"out": 0}))
    assert dflt == one
    assert dflt != zero
    assert repr(_ptd(tmm, module=False).design) == zero


# 15.2: `=0c`, the load under a condition; the guard waits for room only
# when it loads (`n != 0 || out.room`, load under `n == 0`)
HOLDC = """
module eng (input logic clk, input logic rst, rv_if.cons desc, rv_if.prod out);
  import tp::*;
  logic       busy;
  logic [7:0] x;
  logic [1:0] n;
  always_ff @(posedge clk)
    if (rst) busy <= 1'b0;
    else begin
      if (!busy && desc.has) begin : start
        x <= x + 8'd3; busy <= 1'b1; n <= 2'd2;
        desc.pop();
      end
      if (busy && (n != 0 || out.room)) begin : beat
        if (n == 0) begin
          out.load(x);
          busy <= 1'b0;
        end else n <= n - 2'd1;
      end
    end
endmodule
"""


def test_put_from_state_cond(tmm):
    # out_valid = busy & n == 0, out_data = x; `=0s` refuses the conditional load
    td = _td(tmm, HOLDC, depths={"out": 0}, states={"out": "0c"})
    val = {a.var.name: {v.name for v in T.leaves(a.value)} for a in td.design.assigns}
    assert val["out_valid"] == {"run_busy", "run_n"}, val
    assert val["out_data"] == {"run_x"}, val
    with pytest.raises(FromCoreError, match="under a condition"):
        _td(tmm, HOLDC, depths={"out": 0}, states={"out"})


def test_put_from_state_cond_refused(tmm):
    # waits for room also when it does not load: valid would be low while it waits
    with pytest.raises(FromCoreError, match="exactly when it loads") as e:
        _td(tmm, HOLDC.replace("(n != 0 || out.room)", "out.room"),
            depths={"out": 0}, states={"out": "0c"})
    assert e.value.code == "FW-E-EMIT-DEPTH"


def test_put_from_state_cond_channel(tmm):
    # valid reads desc.has: accepted only while beat is desc's one popper
    src = HOLDC.replace("if (!busy && desc.has) begin : start", "if (!busy) begin : start") \
        .replace("        desc.pop();\n      end\n      if (busy",
                 "      end\n      if (busy && desc.has") \
        .replace("          busy <= 1'b0;", "          busy <= 1'b0;\n          desc.pop();")
    td = _td(tmm, src, depths={"out": 0}, states={"out": "0c"})
    val = {a.var.name: {v.name for v in T.leaves(a.value)} for a in td.design.assigns}
    assert "run_busy" in val["out_valid"] and "run_n" in val["out_valid"], val
    # a second popper that can fire while out waits: refused; one exclusive with it: fine
    drop = "      if (busy && desc.has && x == 8'd0) begin : drop\n        desc.pop();\n      end\n    end\nendmodule"
    with pytest.raises(FromCoreError, match="which drop may change"):
        _td(tmm, src.replace("    end\nendmodule", drop), depths={"out": 0}, states={"out": "0c"})
    _td(tmm, src.replace("    end\nendmodule", drop.replace("busy && desc.has", "!busy && desc.has")),
        depths={"out": 0}, states={"out": "0c"})


# A struct literal loaded into a struct-typed put port (rd_addr's shape): the
# port's item type gives the literal its fields.
# The load region first assigns the item to a temp, run_out_li<N>.
SLIT = """
module eng (input logic clk, input logic rst, rv_if.cons desc, rv_if.prod out);
  import tp::*;
  always_ff @(posedge clk)
    if (!rst && desc.has && out.room) begin : pass
      out.load('{%s});
      desc.pop();
    end
endmodule
"""


def _slit_td(tmm, fields, nname="n"):
    src = tmm._wrap(SLIT % fields).replace("rv_if #(.T(logic [7:0])) c_out",
                                           "rv_if #(.T(tp::desc_t)) c_out")
    comp, errs = tmm._gmap(src)
    assert errs == [] and comp is not None
    guarded_to_task(comp)
    st = ir.DataTypeStruct(name="desc_t", super=None, fields=[
        ir.Field(name="a", datatype=ir.DataTypeInt(bits=8, signed=False)),
        ir.Field(name=nname, datatype=ir.DataTypeInt(bits=4, signed=False))], packed=True)
    tm = {"tp::desc_t": st, "desc_t": st}
    return task_design(comp, comp.proc_blocks[0], {}, type_m=tm)


def _load_value(td):
    found = []

    def walk(x, inload):
        if isinstance(x, list):
            for y in x:
                walk(y, inload)
        elif isinstance(x, P.Region):
            walk(x.body, inload or x.call == "out.load")
        elif isinstance(x, P.Assign):
            if inload and x.var.name.startswith("run_out_li"):
                found.append(x.value)
        elif dc.is_dataclass(x) and not isinstance(x, type):
            for f in dc.fields(x):
                v = getattr(x, f.name)
                if isinstance(v, list) or (dc.is_dataclass(v) and not isinstance(v, type)):
                    walk(v, inload)
    walk(td.design.procs, False)
    assert found, "no item temp assigned in the out.load region"
    return found[0]


def test_struct_literal_packs_first_field_msb(tmm):
    v = _load_value(_slit_td(tmm, "n: 4'd5, a: 8'hA7"))
    assert v.w == 12 and v.op == "const" and v.val == (0xA7 << 4) | 5


def test_struct_literal_default_fills_unnamed(tmm):
    v = _load_value(_slit_td(tmm, "n: 4'd3, default: 0"))
    assert v.w == 12 and v.op == "const" and v.val == 3


def test_struct_literal_unknown_field(tmm):
    # the IR's struct (type_m) names its second field 'm': the literal's 'n' is unknown
    from zuspec.synth.proc.from_core import FromCoreError
    with pytest.raises(FromCoreError, match="no field 'n'"):
        _slit_td(tmm, "a: 8'd1, n: 4'd2", nname="m")


def test_depth0_ready_through_in_cycle_locals():
    # 11.4 (rd_data's shape after run lowering): the pop sits under
    # 'if (beat) if (last)', both locals computed in the cycle; the ready is
    # their cone over the loop-carried 'left' (a register) at the marker
    from zuspec.synth.proc.from_core import _POP0, _pop0_init, _pop0_strip, _pop0_walk
    left, last, beat, run = P.Var("left", 4), P.Var("last", 1), P.Var("beat", 1), P.Var("run", 1)
    v = lambda x: T.var(x.name, x.w)
    mark = P.Assign(P.Var(f"{_POP0}cmd.0", 1, "net"), T.var(_POP0, 1))
    body = [P.Assign(beat, T.and_(v(run), T.var("room", 1))),
            P.If(v(beat), [P.Assign(last, T.eq(v(left), T.const(0, 4))),
                           P.If(v(last), [P.Region(True, [mark])],
                                [P.Assign(left, T.sub(v(left), T.const(1, 4)))])]),
            P.Await(None)]
    found = {}
    _pop0_walk(body, {}, f"{_POP0}cmd.", found, [False])
    rdy = T.substitute(T.and_(v(beat), v(last)), found[0])
    assert {x.name for x in T.leaves(rdy)} == {"run", "room", "left"}
    # a marker after an await is not in the ready's cycle
    found = {}
    _pop0_walk([P.Await(None)] + body, {}, f"{_POP0}cmd.", found, [False])
    assert found == {}
    assert _pop0_init([P.Await(None, initial=True), P.Assign(left, T.const(0, 4))]) == {"left": 0}
    _pop0_strip(body)
    assert body[1].then[1].then == []                # the marker's region is gone
