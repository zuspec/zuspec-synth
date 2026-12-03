"""lower() keeps its term-building options in module-level switches that
outlive the call. Their import-time values are LowerOptions()'s, and
set_flags resets them, so what a process lowered before does not change the
next design (fw-des synthesis-algorithms-plan Z1b: dfm emits many designs in
one process). The optimizer's switches are not global: optimize() takes them
from its options or the netlist's (Z1d.3)."""
import subprocess
import sys

import zuspec.synth.proc.lower as L
import zuspec.synth.proc.term as T

_SHOW = ("import zuspec.synth.proc.lower as L, zuspec.synth.proc.term as T; "
         "print(repr((L._GROUP[0], L._DROP_COMMON[0], T.SIMPLIFY_OR[0])))")


def _want(o):
    return (o.group_selects, o.drop_common, o.simplify_or)


def test_import_defaults_are_lower_options():
    out = subprocess.run([sys.executable, "-c", _SHOW], capture_output=True,
                         text=True, check=True).stdout
    assert eval(out) == _want(L.LowerOptions())


def test_set_flags_resets():
    try:
        L.set_flags(L.LowerOptions(simplify_or=True, drop_common=True, seqcorr=False))
        assert T.SIMPLIFY_OR[0] and L._DROP_COMMON[0]
    finally:
        L.set_flags()
    assert (L._GROUP[0], L._DROP_COMMON[0], T.SIMPLIFY_OR[0]) == _want(L.LowerOptions())


def test_optimize_switches_from_netlist():
    """optimize(nl) with no options uses those lower() made nl with; given
    options win; there is no global optimizer switch left."""
    from zuspec.synth.opt.pipeline import run_opts
    assert not hasattr(L, "_OPT")
    o = L.LowerOptions(seqcorr=False, reg_corr=False, pass_limit=3)
    assert run_opts(o)["seqcorr"] is False and run_opts(o)["pass_limit"] == 3
    assert run_opts(L.LowerOptions())["seqcorr"] == L.LowerOptions().seqcorr
