"""The optimizer's pass manager (zuspec.synth.opt): pipelines as data."""
import pytest

from zuspec.synth.opt import Context, Fixpoint, Note, Pass, PassManager, Repeat, When
from zuspec.synth.opt.pipeline import DEFAULT_PIPELINE, pipeline
from zuspec.synth.proc import budget


class _Nl:
    def __init__(self):
        self.report = []
        self.trace = []


def _counter(name, n):
    """A pass that reports a change its first *n* applications."""
    def fn(nl, ctx):
        nl.trace.append(name)
        k = ctx.state[name] = ctx.state.get(name, 0) + 1
        return k <= n
    return Pass(name, fn)


def _pm(**conds):
    return PassManager([_counter("a", 2), _counter("b", 0), _counter("c", 1)], conds)


def test_fixpoint_runs_until_no_change():
    nl = _Nl()
    _pm().run(nl, [Fixpoint(("a", "b"))])
    assert nl.trace == ["a", "b"] * 3


def test_fixpoint_limit():
    nl = _Nl()
    _pm().run(nl, [Fixpoint(("a",), limit=1)])
    assert nl.trace == ["a"]


def test_when_and_note():
    nl = _Nl()
    pm = _pm(yes=lambda nl, ctx: True, no=lambda nl, ctx: False)
    pm.run(nl, [When("no", ("a",)), When("yes", ("b",)),
                Note("yes", "noted"), Note("no", "not noted")])
    assert nl.trace == ["b"]
    assert nl.report == ["noted"]


def test_repeat_until():
    nl = _Nl()
    pm = _pm(c_done=lambda nl, ctx: ctx.state.get("c", 0) >= 2)
    pm.run(nl, [Repeat(("c",), times=5, until="c_done")])
    assert nl.trace == ["c", "c"]


def test_disabled_pass_is_skipped_and_not_counted():
    nl = _Nl()
    pm = _pm()
    pm.register(Pass("off", lambda nl, ctx: nl.trace.append("off"),
                     enabled=lambda nl, ctx: ctx.opts.get("off", False)))
    with budget.pass_limit(None):
        pm.run(nl, ["off", "b"], Context())
        assert budget.passes_run() == 1
    assert nl.trace == ["b"]


def test_pass_limit_stops_before_the_next_application():
    nl = _Nl()
    with pytest.raises(budget.PassLimit):
        with budget.pass_limit(3):
            _pm().run(nl, [Fixpoint(("a", "b"))])
    assert nl.trace == ["a", "b", "a"]


def test_levels():
    assert list(pipeline(0)) == []
    assert pipeline(1) is DEFAULT_PIPELINE
