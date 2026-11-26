"""Crossing ports (fw-hdl-spec processes.md, Crossings): the check_xing
pass, over hand-built concrete IR mirroring the spec's conformance
scenarios xing_access and xing_write_multi."""
import zuspec.ir.core as ir
from zuspec.synth.passes.domains import Resolution, check_xing

from test_domain_passes import C, RS, child, comp, ctx, diags, dom, assoc, ref, inp, outp

TASK, STEP, COMB = ir.ProcKind.TASK, ir.ProcKind.STEP, ir.ProcKind.COMB


def blk(name, kind, writes=(), reads=()):
    return ir.ProcBlock(name=name, kind=kind, func=name,
                        writes=[p.split(".") for p in writes],
                        reads=[p.split(".") for p in reads])


def _top(fields, blocks=()):
    return comp("top", fields,
                domains=[dom("clk"), dom("rst", kind=RS)],
                domain_assocs=[assoc("", ref(decl="clk")),
                               assoc("", ref(decl="rst"), kind=RS)],
                proc_blocks=list(blocks))


def test_access():
    """top's run() writes its child's input c.i (allowed) and its
    grandchild's output c.g.o (FW-E-RUN-SYNC-ACCESS)."""
    leaf = comp("leaf", [outp("o")])
    mid = comp("mid", [inp("i"), child("g", "leaf")])
    top = _top([child("c", "mid")], [blk("run", TASK, writes=["c.i", "c.g.o"])])
    r = check_xing(Resolution(ctx(leaf, mid, top), "top"))
    assert diags(r.diags) == [("FW-E-RUN-SYNC-ACCESS", "top.c.g.o")]
    (p,) = r.ports["top"]
    assert p.path == ["c", "i"] and p.written and not p.read
    assert p.clock == ir.DomainRef(kind=C, target=["c", "i"])
    assert p.reset == ir.DomainRef(kind=RS, target=["c", "i"])


def test_write_multi():
    """o written by comb() and run(): FW-E-WRITE-MULTI. p written by step()
    and run(): the step block is p's default (C5), no error."""
    both = comp("both", [outp("o"), outp("p"), inp("q")], proc_blocks=[
        blk("comb", COMB, writes=["o"], reads=["p"]),
        blk("step", STEP, writes=["p"]),
        blk("run", TASK, writes=["o", "p"], reads=["q"])])
    top = _top([child("b", "both")])
    r = check_xing(Resolution(ctx(both, top), "top"))
    assert diags(r.diags) == [("FW-E-WRITE-MULTI", "top.b.o")]
    ports = {tuple(p.path): p for p in r.ports["top.b"]}
    assert ports[("o",)].default == ""
    assert ports[("p",)].default == "step" and ports[("p",)].written
    assert ports[("q",)].read and not ports[("q",)].written
    assert ports[("q",)].clock == ir.DomainRef(kind=C, target=["q"])
    assert "top" not in r.ports            # no task code in top


def test_child_local_signal():
    """A child's local signal is not a port: FW-E-RUN-SYNC-ACCESS."""
    from test_domain_passes import sig
    leaf = comp("leaf", [sig("s"), outp("o")])
    top = _top([child("c", "leaf")], [blk("run", TASK, reads=["c.s", "c.o"])])
    r = check_xing(Resolution(ctx(leaf, top), "top"))
    assert diags(r.diags) == [("FW-E-RUN-SYNC-ACCESS", "top.c.s")]
    assert [p.path for p in r.ports["top"]] == [["c", "o"]]
