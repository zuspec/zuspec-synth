"""The domain relation (core-domains-plan §6.3) over a hand-built graph."""
from zuspec.ir.core import DomainRel
from zuspec.synth.passes.domains import relate, roots


class G:
    """Domains by name, with their sources."""

    def __init__(self, **src):
        self.src = src

    def sources(self, d):
        return self.src.get(d, [])

    def key(self, d):
        return d


def test_relation():
    # clk, alt: roots; div2 from clk; gclk from div2; mux from clk and alt;
    # other: an unrelated root.
    g = G(div2=["clk"], gclk=["div2"], mux=["clk", "alt"])
    assert relate(g, "clk", "clk") is DomainRel.SAME
    assert relate(g, "clk", "gclk") is DomainRel.RELATED
    assert relate(g, "gclk", "div2") is DomainRel.RELATED
    assert relate(g, "alt", "mux") is DomainRel.RELATED
    assert relate(g, "gclk", "mux") is DomainRel.RELATED     # through clk
    assert relate(g, "alt", "div2") is DomainRel.UNRELATED
    assert relate(g, "other", "clk") is DomainRel.UNRELATED
    assert roots(g, "mux") == {"clk", "alt"}
