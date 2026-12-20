"""portfolio (batch 19.2): structural variants listed from a design's IR."""
import os

import pytest

pytest.importorskip("pyslang")
pytest.importorskip("zuspec.fe.sv.module_mapper")

from zuspec.synth.explore import portfolio as pf

from test_guarded_to_task import tmm  # noqa: F401  (fixture)
from test_split import TWO

# two engines of TWO's kind in a chain: u1.o -> co -> u2.si
CHAIN = TWO.split("module top")[0] + '''
module top (input logic clk, input logic rst);
  rv_if #(.T(logic [7:0])) a0 (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) a1 (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) am (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) ai (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) co (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) b0 (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) b1 (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) bm (.clk(clk), .rst(rst));
  rv_if #(.T(logic [7:0])) bo (.clk(clk), .rst(rst));
  eng u1 (.clk(clk), .rst(rst), .s0(a0.cons), .s1(a1.cons), .m(am.prod), .si(ai.cons), .o(co.prod));
  eng u2 (.clk(clk), .rst(rst), .s0(b0.cons), .s1(b1.cons), .m(bm.prod), .si(co.cons), .o(bo.prod));
endmodule
'''


@pytest.fixture
def design(tmm, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "rv_if.sv").write_text(tmm.RV_G)
    (src / "chain.sv").write_text(CHAIN)
    return {"design": "chain", "source": {"path": "src", "top": "top"}}, str(tmp_path)


def test_load_engines_and_channels(design):
    m, root = design
    engines, chans = pf.load(m, root)
    assert [(e.inst, e.module) for e in engines] == [("u1", "eng"), ("u2", "eng")]
    assert all(e.comp is not None and e.err == "" for e in engines)
    assert [(c.name, c.prod, c.cons) for c in chans] == [("co", ("u1", "o"), ("u2", "si"))]


def test_detectors(design):
    m, root = design
    engines, chans = pf.load(m, root)
    d1 = pf.d1_split(engines)
    assert [v.options for v in d1] == [["split:u1"], ["split:u2"]]
    assert "a0,a1 | t" in d1[0].why
    assert pf.d2_passes(engines) == []           # no burst-length min, no count declarations
    assert [v.options for v in pf.d3_overlap(engines, chans)] == [["depth:eng.si=0"], ["depth:eng.o=2"]]


def test_needs_top(design):
    m, root = design
    del m["source"]["top"]
    with pytest.raises(ValueError):
        pf.load(m, root)


def test_check_gate(tmp_path):
    """19.2b: --check runs tests.variant per variant: exit 0 pass, 3 refused, else fail."""
    import json
    (tmp_path / "explore" / "bench").mkdir(parents=True)
    m = {"design": "t", "protocol": "v1", "source": {"path": "src"}, "reference": {"name": "r", "path": "r"},
         "tests": {"bench": "tb", "variant": "mkdir -p {out}; case '{options}' in *ok*) exit 0;; *no*) exit 3;; esac; "
                                             "echo bad; exit 1"},
         "t_star": [1.0]}
    mp = tmp_path / "explore" / "bench" / "t.json"
    mp.write_text(json.dumps(m))
    vs = [pf.Variant("a", ["x:ok"], "D1", ""), pf.Variant("b", ["x:no"], "D1", ""), pf.Variant("c", ["x:y"], "D1", "")]
    r = pf.check(str(mp), vs, str(tmp_path / "out"), log=lambda *a, **k: None)
    assert r["a"] == "pass" and r["b"].startswith("refused") and r["c"] == "fail: bad"
    assert (tmp_path / "out" / "a").is_dir()


def test_d4_boundary(design):
    """19.2c: top-pin channel ends get bypass/ahead, once per (module, port), none where D3 already acts."""
    m, root = design
    ends = []
    engines, chans = pf.load(m, root, ends)
    assert [(c.name, c.prod, c.cons) for c in chans] == [("co", ("u1", "o"), ("u2", "si"))]   # D3 unchanged
    assert ("ai", None, ("u1", "si")) in [(c.name, c.prod, c.cons) for c in ends]
    d4 = pf.d4_boundary(engines, chans, ends)
    assert [v.options for v in d4] == [["depth:eng.s0=0"], ["depth:eng.s1=0"], ["depth:eng.m=2"]]
    assert {v.detector for v in d4} == {"D4"}
