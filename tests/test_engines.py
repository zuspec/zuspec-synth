"""One engine interface: local schedulers and block engines under one name
space (proc.sched.catalog / resolve; fw-des synthesis-algorithms-plan.md X1)."""
import os

import pytest

from zuspec.ir.core import engine as core_engine
from zuspec.synth.proc.from_core import Q3_FIXES
from zuspec.synth.passes.run_lower import (BlockEngineError, RunLowerOptions,
                                           lower_runs)
from zuspec.synth.proc import sched
from zuspec.synth.proc.emit import emit_verilog

from test_proc_from_core import _comp, _task

DATA = os.path.join(os.path.dirname(__file__), "data")


class _FakeBlock:
    name = "fake-block"

    def version(self):
        return "0"


@pytest.fixture
def fake_block():
    core_engine.register_engine(_FakeBlock.name, _FakeBlock)
    yield _FakeBlock.name
    core_engine._registry.pop(_FakeBlock.name, None)


def test_catalog_lists_local_and_block_engines(fake_block):
    cat = sched.catalog()
    for n in sched.engines():
        assert cat[n] == sched.LOCAL
    assert cat[fake_block] == sched.BLOCK


def test_resolve_local_with_options():
    c = sched.resolve("random:3")
    assert (c.name, c.kind, c.opts) == ("random", sched.LOCAL, {"seed": "3"})
    assert isinstance(c.engine(), sched.Scheduler)


def test_resolve_block(fake_block):
    c = sched.resolve(fake_block + ":k=v")
    assert (c.kind, c.opts) == (sched.BLOCK, {"k": "v"})
    assert isinstance(c.engine(), _FakeBlock)


def test_unknown_engine_names_both_kinds(fake_block):
    with pytest.raises(ValueError) as e:
        sched.resolve("nope")
    assert "as-written (local)" in str(e.value)
    assert f"{fake_block} (block)" in str(e.value)


def test_run_lower_refuses_a_block_engine(fake_block):
    comp, xs = _comp()
    comp.task_blocks = [_task(16, True)]
    with pytest.raises(BlockEngineError):
        lower_runs(comp, xs, RunLowerOptions(engine=fake_block))


def _verilog(opt, **kw):
    got = {}

    def check(name, r):
        if r.nl is not None:
            got[name] = emit_verilog(r.nl)
    comp, xs = _comp()
    comp.task_blocks = [_task(16, True)]
    # every Q3 fix on, no retime_iv: the defaults when the Verilog was saved
    lower_runs(comp, xs, RunLowerOptions(optimize=opt, check=check, q3_fix=Q3_FIXES,
                                         retime_iv=False, **kw))
    return got["optimize" if opt else "lower"]


@pytest.mark.parametrize("opt", [False, True])
@pytest.mark.parametrize("kw", [{}, {"engine": "as-written"}])
def test_as_written_is_byte_identical(opt, kw):
    # data/x1_as_written*.v: the Verilog before the engine interface (X1.1)
    fn = os.path.join(DATA, f"x1_as_written{'_opt' if opt else ''}.v")
    with open(fn) as f:
        assert _verilog(opt, **kw) == f.read()
