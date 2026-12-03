"""zuspec.synth.proc.seqequiv: each design's optimized netlist is proved
equivalent to its unoptimized one, unbounded, by signal correspondence on the
miter; a wrong rewrite is caught."""
import shutil

import pytest

from zuspec.synth.proc import term as T
from zuspec.synth.proc.lower import LowerOptions, lower, optimize
from zuspec.synth.proc.seqequiv import prove, prove_sby

from test_proc_structured import DESIGNS
from test_proc_obsmerge import copy, relay

pytestmark = [pytest.mark.filterwarnings("ignore"), pytest.mark.usefixtures("sat_backend")]


@pytest.mark.parametrize("design", DESIGNS + [copy, relay], ids=lambda d: d.__name__)
def test_optimized_is_equivalent(design):
    before = lower(design(), LowerOptions())
    after = optimize(lower(design(), LowerOptions(obsmerge=True)))
    r = prove(before, after)
    assert r.status == "equal", r.describe()


def _wrong_merge():
    before = lower(copy(), LowerOptions())
    after = optimize(lower(copy(), LowerOptions()))
    m = {T.var("cp", 8): T.not_(T.var("src", 8))}
    after.regs = [r for r in after.regs if r.name != "cp"]
    for r in after.regs:
        r.next = T.substitute(r.next, m)
    after.outputs = [(n, T.substitute(t, m)) for n, t in after.outputs]
    after.wires = [(n, T.substitute(t, m)) for n, t in after.wires]
    return before, after


def test_wrong_merge_differs():
    """cp merged into the complement of src: a bounded counterexample."""
    before, after = _wrong_merge()
    r = prove(before, after)
    assert r.status == "differ", r.describe()


@pytest.mark.skipif(shutil.which("sby") is None, reason="needs SymbiYosys")
def test_sby_confirms(tmp_path):
    """SymbiYosys (abc pdr) proves the same miter, and fails the wrong merge."""
    before = lower(copy(), LowerOptions())
    after = optimize(lower(copy(), LowerOptions(obsmerge=True)))
    st, _ = prove_sby(before, after, str(tmp_path / "ok"), timeout_s=120)
    assert st == "PASS"
    st, _ = prove_sby(*_wrong_merge(), str(tmp_path / "bad"), timeout_s=120)
    assert st == "FAIL"
