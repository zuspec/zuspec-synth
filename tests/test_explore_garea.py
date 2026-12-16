"""10.0: area attribution of a flat gate netlist by register (zuspec.synth.explore.gnames)."""
from zuspec.synth.explore.gnames import liberty_areas, area_by_register

LIB = '''library (t) {
  cell ("dff") { area : 20.0; pin (Q) { direction : output; } }
  cell ("nand2") { area : 4.0;
    pin (Y) { direction : output; } }
  cell ("inv") { area : 2.0; }
}'''

NET = r'''
module top(clk, a, y);
  input clk;
  input [1:0] a;
  output y;
  wire _1_;
  wire _2_;
  wire [1:0] \u.r ;
  wire \u.alias ;
  nand2 _10_ (.A(a[0]), .B(a[1]), .Y(_1_));
  inv _11_ (.A(_1_), .Y(_2_));
  assign \u.alias  = _2_;
  dff _20_ (.CLK(clk), .D(\u.alias ), .Q(\u.r [0]));
  dff _21_ (.CLK(clk), .D(_1_), .Q(\u.r [1]));
  dff _22_ (.CLK(clk), .D(_1_), .Q(\u.s ));
  inv _12_ (.A(\u.s ), .Y(y));
endmodule
'''


def test_liberty_areas():
    assert liberty_areas(LIB) == {"dff": 20.0, "nand2": 4.0, "inv": 2.0}


def test_area_by_register():
    r = area_by_register(NET, liberty_areas(LIB), ff_cell="dff")
    # flops by Q net without bit select; nand2 reaches u.r (twice) and u.s -> split over 2 groups;
    # inv _11_ reaches u.r through the assign alias; inv _12_ drives the output y.
    assert r["u.r"] == [40.0, 2.0 + 2.0]
    assert r["u.s"] == [20.0, 2.0]
    assert r["out:y"] == [0.0, 2.0]
    assert sum(a + b for a, b in r.values()) == 68.0   # 3 dff + nand2 + 2 inv


def test_area_by_register_key():
    r = area_by_register(NET, liberty_areas(LIB), ff_cell="dff", key=lambda n: n.split(".")[0])
    assert r["u"] == [60.0, 6.0]
