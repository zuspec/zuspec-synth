"""Fitted delay models load by name and grow with size; the characterization
designs and fit (zuspec.synth.proc.charact) run without the vendor tools."""
import pytest

from zuspec.synth.proc import charact
from zuspec.synth.proc.delay import DelayModel, builtin_names


@pytest.mark.parametrize("name", ["ecp5-s6", "ecp5-s8"])
def test_fitted_model_loads_by_name(name):
    assert name in builtin_names()
    m = DelayModel.load(name)
    assert m.units == "ps" and m.lut_k == 4
    assert m.clk_to_q > 0 and m.wire > 0 and m.lut_delay > 0
    for op in ("add", "sub", "eq", "ult", "slt", "and", "or", "xor", "ite", "table",
               "shl", "lshr", "ashr", "redor", "redand", "redxor", "mul"):
        assert op in m.ops, op
    assert m.by("ite") == "inputs" and m.by("table") == "inputs" and m.by("xor") == "fanin"


@pytest.mark.parametrize("name", ["ecp5-s6", "ecp5-s8"])
def test_fitted_delay_grows_with_size(name):
    m = DelayModel.load(name)
    for op in m.ops:
        ds = [m.op(op, x)[0] for x in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)]
        assert ds == sorted(ds), (op, ds)
    assert m.op("add", 64)[0] > m.op("add", 8)[0]
    assert m.op("ite", 32)[0] > m.op("ite", 2)[0]


def test_aig_model_counts_levels():
    m = DelayModel.load("aig")
    assert m.units == "levels" and m.wire == 0 and "aig" in builtin_names()
    assert m.op("and", 2)[0] == 1 and m.op("and", 8)[0] == 3
    assert m.op("xor", 4)[0] == 4 and m.op("ite", 4)[0] == 4
    assert m.op("add", 32)[0] == 12 and m.op("eq", 8)[0] == 5
    assert m.op("table", 4) == (6, 21)
    for op in m.ops:
        ds = [m.op(op, x)[0] for x in (2, 3, 4, 6, 8, 16, 32, 64, 128)]
        assert ds == sorted(ds), (op, ds)


def test_speed8_is_faster_than_speed6():
    s6, s8 = DelayModel.load("ecp5-s6"), DelayModel.load("ecp5-s8")
    assert s8.clk_to_q < s6.clk_to_q and s8.lut_delay < s6.lut_delay
    assert s8.op("add", 32)[0] < s6.op("add", 32)[0]


def test_unknown_name_lists_the_builtins():
    with pytest.raises(ValueError, match="ecp5-s6"):
        DelayModel.load("no-such-model")


@pytest.mark.parametrize("op,x", charact.select())
def test_every_design_is_well_formed(op, x):
    text, ins, wy = charact.design(op, x)
    assert text.startswith("module char_top(") and text.rstrip().endswith("endmodule")
    assert f"reg [{wy - 1}:0] y_q;" in text
    assert f"reg [{sum(ins) - 1}:0] src;" in text


def test_table_is_fixed_and_not_constant():
    a, b = charact._tables(5), charact._tables(5)
    assert a == b and len(a) == charact.TABLE_W
    assert all(0 < t < (1 << 32) - 1 for t in a)


def test_select():
    assert charact.select("add:8,table:4") == [("add", 8), ("table", 4)]
    assert charact.select("table") == [("table", k) for k in (3, 4, 5, 6)]
    with pytest.raises(ValueError):
        charact.select("nope:3")


def _row(op_ns, lut4=4, fold=1, ccu2c=0):
    run = {"total": op_ns + 2.0, "clk_to_q": 0.5, "setup": 0.0, "last_route": 0.7,
           "first_route": 0.8}
    return {"runs": [run], "op_ns": op_ns, "to_y": True, "lut4": lut4, "ccu2c": ccu2c,
            "fold": fold}


def test_fit_is_monotone_and_merges_reductions():
    rows = {"add:8": _row(1.0, ccu2c=4), "add:16": _row(0.9, ccu2c=8),
            "xor:2": _row(0.2), "xor:16": _row(1.5), "redxor:16": _row(9.0),
            "redxor:64": _row(2.0), "table:4": _row(0.25)}
    m = charact.fit(rows, 6, [1])
    assert m["clk_to_q"] == 500 and m["wire"] == 750 and m["lut_delay"] == 200
    assert m["ops"]["add"]["points"] == [[8, 1000, 11], [16, 1000, 19]]
    # xor:16 measured directly wins over redxor:16; redxor:64 extends the table
    assert [p[0] for p in m["ops"]["xor"]["points"]] == [2, 16, 64]
    assert m["ops"]["xor"]["points"][1][1] == 1500
    assert m["ops"]["xor"]["points"][2][1] == 2000
    assert m["ops"]["table"] == {"by": "inputs", "points": [[4, 250, 3]]}
    DelayModel.from_dict(m)


def test_sky130hd_model_loads_by_name():
    assert "sky130hd-tt" in builtin_names()
    m = DelayModel.load("sky130hd-tt")
    assert m.units == "ps" and m.lut_k == 0 and m.wire == 0
    assert 0 < m.setup < m.clk_to_q < 1000
    for op in ("add", "sub", "eq", "ult", "slt", "and", "or", "xor", "ite", "table",
               "shl", "lshr", "ashr", "redor", "redand", "redxor", "mul"):
        assert op in m.ops, op
    assert m.op("add", 32)[0] > m.op("add", 8)[0] > 0
    assert m.op("add", 32)[1] > m.op("add", 8)[1] > 0      # area, um^2
    for op in m.ops:
        ds = [m.op(op, x)[0] for x in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)]
        assert ds == sorted(ds), (op, ds)


def test_asic_design_has_no_fold():
    text, ins, wy = charact.design("add", 16, fold=False)
    assert text.startswith("module char_top(input clk, input din, output [15:0] dout);")
    assert "assign dout = y_q;" in text and " f0" not in text
    assert charact.design("add", 16)[0] != text


def test_asic_fit():
    def row(total, q=0.3, area=10.0):
        return {"runs": [{"total": total, "clk_to_q": q, "setup": 0.12}],
                "op_ns": total - q, "area": area, "cells": 1}
    rows = {"add:8": row(1.3, area=100.0), "add:16": row(1.2, area=200.0),
            "mux:2": row(1.3, q=1.0)}
    m = charact.asic_fit(rows, "sky130hd", 6.0)
    assert m["name"] == "sky130hd-tt" and m["wire"] == 0 and m["lut_k"] == 0
    assert m["clk_to_q"] == 300 and m["setup"] == 120
    assert m["ops"]["add"]["points"] == [[8, 1000, 100.0], [16, 1000, 200.0]]
    # a loaded source's extra Q delay is the operator's
    assert m["ops"]["ite"]["points"] == [[2, 1000, 10.0]]
    DelayModel.from_dict(m)
