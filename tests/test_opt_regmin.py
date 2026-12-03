"""Register minimization (plan C3.1): run_lower's ``project`` declares a
register field with only its live bits. A bit whose next value is always its
reset value is that constant; reads see the constant, the field drops it."""
from zuspec.synth.passes.run_lower import RunLowerOptions, lower_runs
from zuspec.synth.proc import term as T

from test_proc_from_core import _comp, _task


def _lowered(**kw):
    got = {}

    def check(name, r):
        if r.nl is not None:
            got["nl"] = r.nl

    comp, xs = _comp()
    comp.task_blocks = [_task(16, True)]
    lower_runs(comp, xs, RunLowerOptions(check=check, **kw))
    return comp, got["nl"]


def _const_bits(r):
    return [i for i in range(r.w) if T.slice_(r.next, i, 1).is_const
            and T.slice_(r.next, i, 1).val == (r.init >> i) & 1]


def test_fields_keep_only_live_bits():
    comp, nl = _lowered()
    width = {f.name: f.datatype.bits for f in comp.fields}
    packed = 0
    for r in nl.regs:
        c = len(_const_bits(r))
        want = r.w if c in (0, r.w) else r.w - c
        assert width[r.name] == want, r.name
        packed += want != r.w
    # the loop counter's top bit is never set: 5 bits declared as 4
    assert packed and width["run_i"] == 4


def test_packed_reset():
    comp, _nl = _lowered()
    step = [b for b in comp.proc_blocks if b.name == "run"][0]
    idx = {f.name: i for i, f in enumerate(comp.fields)}
    rst = [s for s in step.reset_body if hasattr(s, "targets")
           and getattr(s.targets[0], "index", None) == idx["run_i"]]
    # reset to the live bits' reset value, at the field's width
    assert len(rst) == 1 and rst[0].value.width == 4


def test_unoptimized_lowering_packs_too():
    comp, nl = _lowered(optimize=False)
    width = {f.name: f.datatype.bits for f in comp.fields}
    for r in nl.regs:
        c = len(_const_bits(r))
        assert width[r.name] == (r.w if c in (0, r.w) else r.w - c), r.name
