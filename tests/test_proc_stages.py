"""The run-lowering pipeline as named stages (passes/run_lower.py STAGES;
fw-des synthesis-algorithms-plan.md Z1c)."""
import pytest

from zuspec.synth.passes.run_lower import RunLowerOptions, lower_runs, stages
from zuspec.synth.proc import sched
from zuspec.synth.proc.from_core import Q3_FIXES, task_design
from zuspec.synth.proc.lower import LowerOptions, lower, optimize

from test_proc_from_core import _comp, _task


def _regs(nl):
    return [(r.name, r.w, str(r.next), r.init) for r in nl.regs]


def test_default_stages():
    # the optimizer is on by default (fw-des A6c), and retime_iv (fw-des G1)
    assert stages() == ["task_design", "pipeline", "retime_iv", "schedule", "lower", "optimize",
                        "project"]
    assert stages(RunLowerOptions(optimize=False, retime_iv=False)) == [
        "task_design", "pipeline", "schedule", "lower", "project"]


@pytest.mark.parametrize("opt", [False, True])
def test_stages_give_the_netlist_of_the_calls_they_replace(opt):
    # what lower_runs did before it was a list of stages
    comp, xs = _comp()
    lopts = LowerOptions()
    td = task_design(comp, _task(16, True), xs)
    want = lower(sched.schedule(td.design, "as-written"), lopts)
    if opt:
        want = optimize(want)

    seen, regs = [], {}

    def check(name, r):
        seen.append(name)
        if r.nl is not None:
            regs[name] = _regs(r.nl)

    comp, xs = _comp()
    comp.task_blocks = [_task(16, True)]
    # every Q3 fix on, no retime_iv: what task_design and lower do by default
    ropts = dict(optimize=opt, q3_fix=Q3_FIXES, retime_iv=False)
    lower_runs(comp, xs, RunLowerOptions(check=check, **ropts))
    assert seen == stages(RunLowerOptions(**ropts))
    assert regs["optimize" if opt else "lower"] == _regs(want)
    assert not comp.task_blocks


def test_a_timing_model_adds_a_timing_stage_and_report():
    o = RunLowerOptions(timing_model="unit", timing_period=4)
    assert stages(o) == ["task_design", "pipeline", "retime_iv", "schedule", "lower", "optimize",
                         "timing", "project"]
    assert o.lower_options().trace and not RunLowerOptions().lower_options().trace
    comp, xs = _comp()
    comp.task_blocks = [_task(16, True)]
    lower_runs(comp, xs, o)
    [(name, rep)] = o.timing_reports
    assert name.endswith("." + _task(16, True).name)
    assert rep.worst is not None and rep.period == 4
    assert rep.detail()[0].startswith("timing: model unit")
    assert rep.to_json()["worst"]["name"] == rep.worst.name


def _lowered():
    comp, xs = _comp()
    td = task_design(comp, _task(16, True), xs)
    return lower(sched.schedule(td.design, "as-written"), LowerOptions())


def test_a_zero_budget_keeps_the_lowered_netlist():
    nl = _lowered()
    want = _regs(nl)
    nl = optimize(nl, LowerOptions(opt_budget_s=0))
    assert _regs(nl) == want
    assert any("budget 0s reached in fixpoint" in s for s in nl.report), nl.report


def test_a_budget_in_seqcorr_keeps_a_correct_netlist(monkeypatch):
    # the budget runs out at seqcorr's first SAT call: the netlist is the
    # fixpoint's, equivalent to the lowered one
    import copy
    from zuspec.synth.proc import budget
    from zuspec.synth.proc.equiv import check_bounded
    real = budget.check

    def check(where):
        if where == "seqcorr":
            raise budget.OptBudget(where)
        real(where)
    monkeypatch.setattr(budget, "check", check)
    nl = _lowered()
    before = copy.deepcopy(nl)
    nl = optimize(nl, LowerOptions(opt_budget_s=1e6))
    assert any("reached in seqcorr" in s for s in nl.report), nl.report
    assert check_bounded(before, nl, 8).status == "equal"
    full = optimize(_lowered(), LowerOptions())
    assert sum(r.w for r in full.regs) <= sum(r.w for r in nl.regs)


def test_the_budget_option_reaches_optimize():
    assert RunLowerOptions(optimize_budget_s=60).lower_options().opt_budget_s == 60
    # 180 s by default; None: no budget
    assert RunLowerOptions().lower_options().opt_budget_s == 180
    assert (RunLowerOptions(optimize_budget_s=None, q3_fix=Q3_FIXES).lower_options()
            == LowerOptions())


def test_a_dv_solve_call_under_a_budget_is_stopped_at_the_deadline():
    # the native call cannot be interrupted: under a deadline it runs in a
    # child that is killed (one rpc0 seqcorr call of fw-des takes minutes)
    from zuspec.synth.proc import budget
    from zuspec.synth.solve.cnf import cnf_solver
    cls = [[1, 2], [-1, 2], [-2, 3]]
    with budget.deadline(30):
        s = cnf_solver("dv-solve", cls)
        assert s.solve(assumptions=[-3]) is False
        assert s.solve() is True
        m = s.get_model()
        assert 2 in m and 3 in m
    with budget.deadline(0):
        with pytest.raises(budget.OptBudget) as e:
            cnf_solver("dv-solve", cls).solve()
        assert e.value.where == "sat"


def test_a_zero_pass_limit_keeps_the_lowered_netlist(monkeypatch):
    monkeypatch.setenv("ZSP_PASS_LIMIT", "0")
    nl = _lowered()
    want = _regs(nl)
    nl = optimize(nl, LowerOptions())
    assert _regs(nl) == want
    assert any("pass limit 0 reached before hold_unread" in s for s in nl.report), nl.report


def test_a_pass_limit_runs_that_many_passes(monkeypatch):
    # each limit N runs passes 1..N of the full run, in order; past the
    # number of passes the full run makes, the result is the full one
    from zuspec.synth.proc import equiv
    names = []
    real = equiv.run_checked

    def spy(nl, name, fn, bounded=False, opts=None):
        out = real(nl, name, fn, bounded, opts)
        names.append(name)
        return out
    monkeypatch.setattr(equiv, "run_checked", spy)
    full = optimize(_lowered(), LowerOptions())
    order = list(names)
    assert len(order) >= 3
    for n in (1, 2, len(order) - 1):
        names.clear()
        nl = optimize(_lowered(), LowerOptions(pass_limit=n))
        assert names == order[:n]
        assert any(f"pass limit {n} reached before {order[n]}" in s for s in nl.report)
    nl = optimize(_lowered(), LowerOptions(pass_limit=len(order)))
    assert _regs(nl) == _regs(full)
    assert not any("pass limit" in s for s in nl.report)


def test_the_pass_log_records_every_pass(tmp_path, monkeypatch):
    # one JSON line per pass application, numbered from 1, each starting
    # from the sizes the one before ended with; the report is unchanged
    import json
    from zuspec.synth.proc import equiv
    plain = optimize(_lowered(), LowerOptions())
    nl = _lowered()
    size0 = equiv.netlist_size(nl)
    log = tmp_path / "passes.jsonl"
    nl = optimize(nl, LowerOptions(pass_log=str(log)))
    recs = [json.loads(l) for l in log.read_text().splitlines()]
    assert [r["n"] for r in recs] == list(range(1, len(recs) + 1))
    assert recs[0]["name"] == "hold_unread"
    assert (recs[0]["nodes_before"], recs[0]["reg_bits_before"]) == size0
    for a, b in zip(recs, recs[1:]):
        assert (a["nodes_after"], a["reg_bits_after"]) == (b["nodes_before"], b["reg_bits_before"])
    assert all(r["seconds"] >= 0 and r["design"] == nl.name for r in recs)
    assert any(r["changed"] for r in recs)
    assert nl.report == plain.report and _regs(nl) == _regs(plain)
    # $ZSP_PASS_LOG names the file too; log_passes() keeps the records in memory
    log2 = tmp_path / "env.jsonl"
    monkeypatch.setenv("ZSP_PASS_LOG", str(log2))
    optimize(_lowered(), LowerOptions())
    assert len(log2.read_text().splitlines()) == len(recs)
    monkeypatch.delenv("ZSP_PASS_LOG")
    equiv.PASS_LOG.clear()
    with equiv.log_passes():
        optimize(_lowered(), LowerOptions())
    assert [r["name"] for r in equiv.PASS_LOG] == [r["name"] for r in recs]
    equiv.PASS_LOG.clear()
    optimize(_lowered(), LowerOptions())
    assert equiv.PASS_LOG == []


def test_bisection_names_a_seeded_bad_pass(monkeypatch):
    # coi's second application also flips a live register's reset value:
    # the search names that application, by number and name; with the
    # real passes it finds nothing
    from zuspec.synth.proc import equiv, lower as L
    from zuspec.synth.opt import passes as OP
    assert equiv.first_bad_pass(_lowered) is None
    with equiv.log_passes():
        optimize(_lowered(), LowerOptions())
    order = [(r["n"], r["name"]) for r in equiv.PASS_LOG]
    equiv.PASS_LOG.clear()
    want = [x for x in order if x[1] == "coi"][1]
    real = OP._coi

    def seeded(nl):
        out = real(nl)
        seeded.n += 1
        if seeded.n == 2:
            r = next(r for r in nl.regs if r.w > 0)
            r.init ^= 1
            return True
        return out
    seeded.n = 0
    real_opt = L.optimize

    def opt(nl, opts=None):
        seeded.n = 0
        return real_opt(nl, opts)
    # counted per optimize() run
    monkeypatch.setattr(OP, "_coi", seeded)
    monkeypatch.setattr(L, "optimize", opt)
    bad = equiv.first_bad_pass(_lowered, None)
    assert bad is not None, "seeded bug not found"
    assert (bad.n, bad.name) == want, (bad.describe(), bad.tried)
    assert bad.result.status == "differ"
    assert equiv.PASS_LOG == []


def test_the_default_sat_backend_is_pysat_when_installed():
    # pysat solves incrementally; dv-solve is the fallback (fw-des A6c)
    import importlib.util
    from zuspec.synth.solve import cnf
    want = "pysat" if importlib.util.find_spec("pysat") else "dv-solve"
    assert cnf._default_backend() == want
