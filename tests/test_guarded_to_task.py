"""guarded_to_task: a G-form 'actions' step block becomes a run() task.

The input is zuspec-fe-sv's mapping of the G-form module ``GMOD`` in its
test_module_mapper.py (loaded by path, so the fixture stays in one place)."""
import copy
import importlib.util
import os

import pytest

pytest.importorskip("pyslang")
pytest.importorskip("zuspec.fe.sv.module_mapper")

import zuspec.ir.core as ir
from zuspec.ir.core.proc_block import ProcKind
from zuspec.synth.passes.guarded_to_task import (GuardedToTaskError, guarded_to_task,
                                                 is_gform, _chan_call, _visit)

_TMM = os.path.join(os.path.dirname(__file__), "..", "..", "zuspec-fe-sv", "tests", "unit",
                    "test_module_mapper.py")


@pytest.fixture(scope="module")
def tmm():
    if not os.path.isfile(_TMM):
        pytest.skip("zuspec-fe-sv tests not beside zuspec-synth")
    spec = importlib.util.spec_from_file_location("_tmm_g2t", _TMM)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _comp(tmm, src=None):
    comp, errs = tmm._gmap(tmm._wrap(src or tmm.GMOD))
    assert errs == [] and comp is not None
    return comp


def _nodes(x):
    out = []
    _visit(x, out.append)
    return out


def test_task_shape(tmm):
    comp = guarded_to_task(_comp(tmm))
    assert not is_gform(comp)
    (blk,) = comp.proc_blocks
    assert blk.name == "run" and blk.kind == ProcKind.TASK and blk.lower
    *head, loop = blk.body
    assert isinstance(loop, ir.StmtWhile) and loop.test.value is True
    decls = [s.target.name for s in head if isinstance(s, ir.StmtAnnAssign)]
    assert decls[:3] == ["busy", "x", "left"]
    assert set(decls[3:]) == {"busy_n", "x_n", "left_n", "desc_has", "desc_item",
                              "out_room", "start_f", "beat_f"}
    # reset branch: busy = 0, blocking, before the loop
    rst = [s for s in head if isinstance(s, ir.StmtAssign)]
    assert [s.targets[0].name for s in rst] == ["busy"]
    assert "nonblocking" not in rst[0].pragmas
    body = loop.body
    # tick(this) last
    t = body[-1]
    assert isinstance(t, ir.StmtExpr) and t.expr.func.name == "tick" \
        and t.expr.args[0].name == "this"
    # status snapshots first, from channel calls
    snaps = {s.targets[0].name: _chan_call(s.value) for s in body[:3]}
    assert snaps == {"desc_has": ("desc", "has"), "desc_item": ("desc", "item"),
                     "out_room": ("out", "room")}
    # guards evaluated into flags before any action
    names = [s.targets[0].name if isinstance(s, ir.StmtAssign) else None for s in body]
    assert names.index("start_f") < names.index("beat_f") < \
        next(i for i, s in enumerate(body) if isinstance(s, ir.StmtIf))
    acts = [s for s in body if isinstance(s, ir.StmtIf)]
    assert [a.pragmas["fw_action"] for a in acts] == ["start", "beat"]
    assert [a.test.name for a in acts] == ["start_f", "beat_f"]
    # actions: no status calls, no non-blocking writes, state written via x_n
    calls = [_chan_call(n) for n in _nodes(acts) if _chan_call(n)]
    assert sorted(calls) == [("desc", "pop"), ("out", "load")]
    asg = [n for n in _nodes(acts) if isinstance(n, ir.StmtAssign)]
    assert not any(a.pragmas.get("nonblocking") for a in asg)
    wr = {a.targets[0].name for a in asg}
    assert {"busy_n", "x_n", "left_n"} <= wr and not ({"busy", "x", "left"} & wr)
    # commits after the actions, before the tick
    commits = [s for s in body[body.index(acts[-1]) + 1:-1]]
    assert [(c.targets[0].name, c.value.name) for c in commits] == \
        [("busy", "busy_n"), ("x", "x_n"), ("left", "left_n")]
    assert {(p.path[0], p.method) for p in blk.port_calls} >= {("desc", "pop"), ("out", "load")}


def test_blocking_state_write_is_error(tmm):
    comp = _comp(tmm)
    (blk,) = comp.proc_blocks
    a = next(s for s in blk.body if isinstance(s, ir.StmtIf))
    nb = next(n for n in _nodes(a.body) if isinstance(n, ir.StmtAssign)
              and n.pragmas.get("nonblocking"))
    nb.pragmas.pop("nonblocking")
    with pytest.raises(GuardedToTaskError, match="blocking write"):
        guarded_to_task(comp)


def test_two_ops_on_one_channel_is_error(tmm):
    src = tmm.GMOD.replace("out.load(x);", "out.load(x); out.load(x);")
    with pytest.raises(GuardedToTaskError, match="two ops"):
        guarded_to_task(_comp(tmm, src))


def test_put_action_and_contract(tmm):
    """15.3b: the run task records the action loading each put port and the
    ports' fw_contract annotations (none: no entry, i.e. elastic)."""
    comp = _comp(tmm)
    out = next(e for e in comp.api_endpoints if e.name == "out")
    out.annotations = list(out.annotations or []) + [
        ir.Annotation(type_qname="fw_contract", values={"kind": "0,1p"})]
    (blk,) = guarded_to_task(comp).proc_blocks
    assert blk.fw_put_action == {"out": "beat"}
    assert set(blk.fw_from_state) == set(blk.fw_from_state_c) == {"out"}
    assert blk.fw_contract == {"out": "0,1p"}
