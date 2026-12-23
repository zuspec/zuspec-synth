"""Lowering a component's ``run()`` to RTL in the component itself (fw-hdl
``docs/design/run-lowering-plan.md`` P2, P3).

A task block with ``ProcBlock.lower`` set (a front end's lowering option;
the code within the lowered subset) is lowered here, from inside the
crossing lowering (``sync_xing_lower.lower_sync_xings``), after the
component's crossings have become ready/valid port fields and before
those ports are lifted to the parent:

1. ``proc.from_core.task_design``: the task as a process design, the far
   side of its crossings' ports with their queues (see that module for the
   timing);
2. an engine (``proc.sched``, ``as-written`` by default) and
   ``proc.lower.lower``: the netlist, one register per state that must
   survive an edge, a state register when the task has more than one wait;
3. the netlist back to the component's core IR (:func:`project`): a step
   block ``<task>`` (every register's next value, nonblocking; the reset
   branch sets the task's own registers to their reset values: the queues,
   flags, state and locals, which restart with the process, and the fields
   that ``reset_state()`` sets, D2) and a comb block ``<task>_xing`` (the
   crossing ports the task side drives). Terms shared by several values
   are block locals, so the size stays that of the netlist DAG. New
   registers are fields of the component named ``<task>_<name>``.

An API port of std's ``fw_get_if``/``fw_put_if`` that the task calls
``get``/``put`` through (P5) becomes pins of the component, ``<port>_valid``,
``<port>_ready`` and ``<port>_data`` (the item's type), with std's pin
endpoint's timing (``fw_rv_get_ep``, ``fw_rv_initiator``; see
``proc.from_core``); they are ports, lifted to the top as crossing ports
are, and the port's endpoint record is dropped.

The crossings the task uses go internal: their port fields become plain
fields (nets of the module) and their records (``sync_xings``) are
dropped, so nothing lifts them. A step-side port no block drives (a
crossing with no ``take``/``give`` in the component) is driven to 0.

Errors are :class:`~zuspec.synth.proc.from_core.FromCoreError`
(``FW-E-EMIT-RUN``, naming the construct).
"""
from __future__ import annotations

import copy
import re
import dataclasses as dc
from typing import Callable, Dict, List, Optional, Set, Tuple

import zuspec.ir.core as ir

from ..proc import ir as P
from ..proc import sched
from ..proc import term as T
from ..proc.from_core import Q3_FIXES, Q3_FIXES_DEFAULT, FromCoreError, TaskDesign, Xing, task_design
from ..proc.lower import LowerOptions, Netlist, lower, optimize, set_flags


@dc.dataclass
class RunLowerOptions:
    engine: str = "as-written"
    optimize: bool = True            # proc.lower.optimize on the netlist
    # the fw-des Q3 point fixes that are on (proc.from_core.Q3_FIXES); one
    # off gives a correct but worse netlist, the input a general pass must
    # recover (fw-des synthesis-algorithms-plan.md §1.2). Default: the kept
    # fixes only (Q3_FIXES_DEFAULT); the retired ones are done by passes
    q3_fix: frozenset = Q3_FIXES_DEFAULT
    # stage retime_iv (proc.retime_iv, plan B4a): a loop index's step ahead of
    # a trailing wait that does not read it; the general form of fixes 1a, 3a
    retime_iv: bool = True
    # directives on run()'s source loops, set from outside the source (the
    # same as ``(* fw_ii = 1 *)`` on the loop): "<path>:<k>[=<v>],...;..."
    # with <path> the loop's index among the loops at each nesting level,
    # "0" the first top-level loop, "0.1" the second loop in it
    # (set_loop_attrs); e.g. "0:fw_ii=1;0.0:fw_unroll,fw_stage=1"
    loop_attrs: Optional[str] = None
    # buffer depth per std pin port, a sweep knob (task_design ``depths``):
    # "<component>.<port>=<n>;..." (or "<port>=<n>" for every component with
    # that port); e.g. "rd_addr.ar=1;wr_eng.aw=1"
    port_depth: Optional[str] = None
    # called after each stage that ran, with the stage's name and the
    # LowerRun: a check between stages (proc.equiv, proc.facts) or a probe
    check: Optional[Callable[[str, "LowerRun"], None]] = None
    # the optimize stage's time budget in seconds (None: none; proc.budget);
    # past it the optimizer stops early with a correct netlist
    optimize_budget_s: Optional[float] = 180.0
    # the optimizer's per-pass log file (LowerOptions.pass_log)
    pass_log: Optional[str] = None
    # a delay model (proc.delay.DelayModel.load name or path): when set, the
    # netlist keeps where its terms come from (LowerOptions.trace) and stage
    # timing analyzes it (proc.timing.analyze); the reports, one per lowered
    # block as ('<component>.<block>', TimingReport), are appended to timing_reports
    timing_model: Optional[str] = None
    # the characterized target (a delay model name or path): the model of
    # retime and of a goal's search when retime_model / timing_model are unset
    target: str = "ecp5-s6"
    # the clock period in the model's units (ps for ecp5): sets the slack
    timing_period: Optional[float] = None
    timing_reports: list = dc.field(default_factory=list)
    # stage retime (proc.retime, plan B4b): the pipeliner's stage data
    # registers moved (Leiserson-Saxe) to the minimum period under
    # retime_model (None: target), then to the fewest register bits at that period
    retime: bool = False
    retime_model: Optional[str] = None
    retime_budget_s: Optional[float] = 120.0  # min_area's budget
    # a goal (proc.shape_search.Goal: a clock period in ns, a rate in items
    # per cycle): with no loop_attrs, the block's shapes (as written; its last
    # loop pipelined at ii 1 at a few period cuts) are lowered, estimated, and
    # the least area meeting the goal is lowered (goal_shapes); the search,
    # proc.shape_search.SearchResult, is left in goal_result. A source
    # parameter (DES rounds_per_cycle) is fixed before this and still rules
    goal: object = None
    goal_budget_s: Optional[float] = 30.0  # each candidate's optimize budget
    goal_result: object = None

    def lower_options(self) -> LowerOptions:
        return LowerOptions(hold_free="3c" in self.q3_fix,
                            noreset_unread="4e" in self.q3_fix,
                            reset_prefix="9a" in self.q3_fix,
                            noreset_slots="10c" in self.q3_fix,
                            sub_select="10s" in self.q3_fix,
                            add_select="11a" in self.q3_fix,
                            chunk_counters="13c" in self.q3_fix,
                            range_split="13a" in self.q3_fix,
                            chunk_split="13s" in self.q3_fix,
                            nz_flag="16c" in self.q3_fix,
                            beat_len="17b" in self.q3_fix,
                            opt_budget_s=self.optimize_budget_s,
                            pass_log=self.pass_log,
                            trace=self.timing_model is not None)


@dc.dataclass
class LowerRun:
    """One task block's lowering: its inputs and what each stage hands on."""
    t: ir.DataTypeComponent
    b: ir.ProcBlock
    xs: Dict[str, Xing]
    opts: RunLowerOptions
    lopts: LowerOptions
    type_m: object = None
    td: Optional[TaskDesign] = None
    pins: List[ir.FieldInOut] = dc.field(default_factory=list)  # new ports of t
    design: Optional[P.Design] = None      # td.design, scheduled
    nl: Optional[Netlist] = None
    timing: object = None                  # proc.timing.TimingReport (stage timing)
    pl_regs: Dict[str, int] = dc.field(default_factory=dict)  # stage data reg -> stage
    retimed: object = None                 # proc.retime.Result (stage retime)
    # several run() tasks (passes.split.threads): the port specs (depth, pipe,
    # state, half) go to each task only for ports still ports of t; lower_runs
    # checks them once against the ports before the first task
    shared_specs: bool = False


def _source_loops(body) -> List[list]:
    """The loops in *body* at its outermost loop level (through ifs), each as
    [loop, its own loops]."""
    out = []
    for s in body:
        if isinstance(s, (ir.StmtWhile, ir.StmtFor)):
            out.append([s, _source_loops(s.body)])
        elif isinstance(s, ir.StmtIf):
            out += _source_loops(s.body) + _source_loops(s.orelse)
        elif isinstance(s, ir.StmtIfChain):
            for cl in s.clauses:
                out += _source_loops(cl.body)
            out += _source_loops(s.orelse)
    return out


def _attr_value(v: str):
    try:
        return int(v, 0)
    except ValueError:
        return v


def set_loop_attrs(b: ir.ProcBlock, spec: str) -> None:
    """Annotate the source loops of *b* from *spec* (RunLowerOptions.loop_attrs):
    task_design copies them into the proc loops' attrs, as it does the
    loops' own SV attributes; a name given here replaces the source's."""
    for part in filter(None, (x.strip() for x in spec.split(";"))):
        path, _, kvs = part.partition(":")
        loops, s = _source_loops(b.body), None
        for i in path.strip().split("."):
            k = int(i)
            if k >= len(loops):
                raise ValueError(f"loop_attrs: no loop {path.strip()!r} in "
                                 f"{b.name} ({len(loops)} at that level)")
            s, loops = loops[k]
        at = {}
        for kv in filter(None, (x.strip() for x in kvs.split(","))):
            k, eq, v = kv.partition("=")
            at[k.strip()] = _attr_value(v.strip()) if eq else 1
        s.annotations = [a for a in s.annotations if a.type_qname not in at] + [
            ir.Annotation(type_qname=k, values={"value": v}) for k, v in at.items()]


def _st_loop_attrs(r: LowerRun) -> None:
    set_loop_attrs(r.b, r.opts.loop_attrs)


def port_depths(spec: Optional[str], comp: str) -> Dict[str, int]:
    """The ports of component ``comp`` given a depth in ``spec``
    (RunLowerOptions.port_depth)."""
    out: Dict[str, int] = {}
    for item in (spec or "").replace(",", ";").split(";"):
        if not item.strip():
            continue
        key, eq, n = item.partition("=")
        key, n = key.strip(), n.strip()
        if n == "1p":                   # 14.3: 1-slot full-rate put (port_pipes)
            n = "1"
        if n in ("0s", "0t", "0c") or n.startswith("0h:"):   # 14.3b/15.2: from state; 16.2a half slot
            n = "0"
        if not eq or not n.isdigit():
            raise ValueError(f"port_depth: {item.strip()!r}: want <component>.<port>=<n> "
                             "(or =1p, =0s, =0t, =0c, =0h:<field>[+<field>..])")
        c, _, port = key.rpartition(".")
        if c in ("", comp):
            out[port] = int(n)
    return out


def port_states(spec: Optional[str], comp: str) -> Dict[str, str]:
    """14.3b: the put ports of ``comp`` given ``=0s`` in ``spec`` (last entry
    wins): no slot, valid and data driven from the loading action's guard and
    item, held until ready (loans.put_from_state checks it; task_design
    ``states``). Where another put port waits on the loading action, that
    action is split so that it does not wait for ready (passes.putsplit).
    ``=0t`` ("until taken"): the same without the split, for a consumer that
    takes the item without waiting for another channel of this module (a read
    address). 15.2: ``=0c`` also allows a load under a condition (not split).
    Returns {port: "0s" | "0t" | "0c"}."""
    out: Dict[str, str] = {}
    for item in (spec or "").replace(",", ";").split(";"):
        key, eq, n = item.partition("=")
        c, _, port = key.strip().rpartition(".")
        if eq and c in ("", comp):
            out[port] = n.strip()
    return {p: v for p, v in out.items() if v in ("0s", "0t", "0c")}


def port_halves(spec: Optional[str], comp: str) -> Dict[str, Tuple[str, ...]]:
    """16.2a: the get ports of ``comp`` given ``=0h:<field>[+<field>..]`` in
    ``spec`` (last entry wins): depth 0 with a half slot, the named fields
    of the item (and a valid flag) in registers, the rest read from the
    held pins (task_design ``halves``). Returns {port: fields}."""
    out: Dict[str, Optional[Tuple[str, ...]]] = {}
    for item in (spec or "").replace(",", ";").split(";"):
        key, eq, n = item.partition("=")
        c, _, port = key.strip().rpartition(".")
        n = n.strip()
        if eq and c in ("", comp):
            fs = tuple(f.strip() for f in n[3:].split("+") if f.strip()) if n.startswith("0h:") else None
            if fs == ():
                raise ValueError(f"port_depth: {item.strip()!r}: =0h: needs a field")
            out[port] = fs
    return {p: v for p, v in out.items() if v}


def port_pipes(spec: Optional[str], comp: str) -> Set[str]:
    """14.3: the put ports of ``comp`` given ``=1p`` in ``spec`` (the last
    entry for a port wins, as in :func:`port_depths`): a 1-slot full-rate
    buffer, room = not full or the consumer takes the item this cycle
    (task_design ``pipes``)."""
    out: Dict[str, bool] = {}
    for item in (spec or "").replace(",", ";").split(";"):
        key, eq, n = item.partition("=")
        c, _, port = key.strip().rpartition(".")
        if eq and c in ("", comp):
            out[port] = n.strip() == "1p"
    return {p for p, v in out.items() if v}


def _port_specs(spec: Optional[str], comp: str) -> List[dict]:
    return [port_depths(spec, comp), port_pipes(spec, comp),
            port_states(spec, comp), port_halves(spec, comp)]


def _st_task_design(r: LowerRun) -> None:
    set_flags(r.lopts)                  # term building in task_design reads them
    specs = _port_specs(r.opts.port_depth, r.t.name)
    if r.shared_specs:
        eps = {e.name for e in getattr(r.t, "api_endpoints", None) or []}
        specs = [{k: v for k, v in d.items() if k in eps} if isinstance(d, dict)
                 else type(d)(k for k in d if k in eps) for d in specs]
    depths, pipes, states, halves = specs
    s0 = [p for p, v in states.items() if v == "0s"]
    if s0:
        from .guarded_to_task import split_puts
        r.b = split_puts(r.t, r.b, s0)
    r.td = task_design(r.t, r.b, r.xs, type_m=r.type_m, fixes=r.opts.q3_fix,
                       depths=depths, pipes=pipes, states=states, halves=halves)
    r.pins = _add_pins(r.t, r.td)


class BlockEngineError(ValueError):
    """``RunLowerOptions.engine`` names a block engine (proc.sched.BLOCK):
    it builds the block's RTL itself, so the front end runs it in place of
    this lowering."""


def _st_pipeline(r: LowerRun) -> None:
    from ..proc.delay import DelayModel
    from ..proc.pipeline import pipeline_loops
    model = DelayModel.load(r.opts.timing_model) if r.opts.timing_model else None
    period = r.opts.timing_period
    if period is not None and model is not None and model.units == "ps":
        period = period / 1000.0                    # pipeline_loops takes ns
    r.td.design = pipeline_loops(r.td.design, model, period)
    for v in r.td.design.vars:
        m = _PL_REG.match(v.origin or "")
        if m:
            r.pl_regs[v.name] = int(m.group(1))


# proc.pipeline's origin of a stage data register (_Pipe.rewrite)
_PL_REG = re.compile(r"pipeline: \S+ into stage (\d+)$")


def _st_retime_iv(r: LowerRun) -> None:
    from ..proc.retime_iv import retime_iv
    retime_iv(r.td.design)


def _st_schedule(r: LowerRun) -> None:
    c = sched.resolve(r.opts.engine)
    if c.kind != sched.LOCAL:
        raise BlockEngineError(
            f"engine {c.name!r} is a {c.kind} engine: it builds the RTL of "
            f"{getattr(r.t, 'name', 'the block')} itself; run it from the "
            f"front end, not run_lower")
    r.design = c.engine().schedule(r.td.design, c.opts or None)


def _st_lower(r: LowerRun) -> None:
    if "17a" in r.opts.q3_fix:     # count relations: declarations keyed by component
        import os
        r.lopts = dc.replace(r.lopts, count_rel=getattr(r.t, "name", None),
                             count_rel_sby=os.environ.get("ZS_COUNTREL_SBY", "/tmp/zs_countrel"),
                             count_rel_bounded=int(os.environ.get("ZS_COUNTREL_BOUNDED", "0")) or None)
    r.nl = lower(r.design, r.lopts)


def _st_optimize(r: LowerRun) -> None:
    r.nl = optimize(r.nl, r.lopts)


def _st_retime(r: LowerRun) -> None:
    from ..proc import retime as R
    from ..proc.delay import DelayModel
    free = {n: k for n, k in r.pl_regs.items() if n in {g.name for g in r.nl.regs}}
    if not free:
        return
    res = R.min_period(r.nl, free, DelayModel.load(r.opts.retime_model or r.opts.target))
    res = R.min_area(res, budget_s=r.opts.retime_budget_s)
    r.nl = R.apply(r.nl, res)
    r.retimed = res


def _st_timing(r: LowerRun) -> None:
    from ..proc.delay import DelayModel
    from ..proc.timing import analyze
    r.timing = analyze(r.nl, DelayModel.load(r.opts.timing_model), r.opts.timing_period)
    r.opts.timing_reports.append((f"{r.t.name}.{r.b.name}", r.timing))


def _st_project(r: LowerRun) -> None:
    project(r.t, r.b, r.td, r.nl)


# the lowering's stages in order: (name, stage, does it run under the options)
STAGES: List[Tuple[str, Callable[[LowerRun], None],
                   Callable[[RunLowerOptions], bool]]] = [
    ("loop_attrs", _st_loop_attrs, lambda o: bool(o.loop_attrs)),
    ("task_design", _st_task_design, lambda o: True),
    # proc.pipeline (plan C1): a fw_ii loop at the end of run() split into
    # stages; does nothing when no loop has fw_ii
    ("pipeline", _st_pipeline, lambda o: True),
    ("retime_iv", _st_retime_iv, lambda o: o.retime_iv),
    ("schedule", _st_schedule, lambda o: True),
    ("lower", _st_lower, lambda o: True),
    ("optimize", _st_optimize, lambda o: o.optimize),
    ("retime", _st_retime, lambda o: o.retime),
    ("timing", _st_timing, lambda o: o.timing_model is not None),
    ("project", _st_project, lambda o: True),
]


def stages(opts: Optional[RunLowerOptions] = None) -> List[str]:
    """The names of the stages that run under ``opts``, in order."""
    opts = opts or RunLowerOptions()
    return [n for n, _, on in STAGES if on(opts)]


def run_stages(r: LowerRun) -> LowerRun:
    """Run the stages ``r.opts`` picks on ``r``, calling ``r.opts.check``
    after each."""
    for name, st, on in STAGES:
        if not on(r.opts):
            continue
        st(r)
        if r.opts.check is not None:
            r.opts.check(name, r)
    return r


def goal_shapes(b: ir.ProcBlock, goal, budget_s: Optional[float] = 30.0) -> list:
    """The shapes a goal searches on *b* (proc.shape.Shape): as written, and
    its last top-level loop pipelined (``fw_ii=1,fw_policy=auto``, its own
    loops unrolled) with stages cut at 0.6, 0.8 and 1x the goal's period
    (10, 20 and 40 ns without one)."""
    from ..proc.shape_search import space
    loops = _source_loops(b.body)
    las: List[Optional[str]] = [None]
    if loops:
        k = len(loops) - 1
        la = f"{k}:fw_ii=1,fw_policy=auto" + "".join(
            f";{k}.{j}:fw_unroll" for j in range(len(loops[k][1])))
        las.append(la)
    per = getattr(goal, "period_ns", None)
    periods = [round(per * f, 2) for f in (0.6, 0.8, 1.0)] if per else [10.0, 20.0, 40.0]
    out = space(loop_attrs=[None], optimize_budget_s=budget_s)
    if len(las) > 1:
        out += space(loop_attrs=las[1:], periods=periods, optimize_budget_s=budget_s,
                     cycles=lambda s: 1.0)
    return out


def _breaks(stmts) -> bool:
    """A break in *stmts* that leaves the loop they are the body of."""
    for s in stmts:
        if isinstance(s, P.Break):
            return True
        if isinstance(s, P.If) and (_breaks(s.then) or _breaks(s.orelse)):
            return True
        if isinstance(s, P.Region) and _breaks(s.body):
            return True
    return False


def _cycles(stmts) -> Optional[float]:
    """Cycles per item of a scheduled process: the awaits in its forever
    loop, the longest branch of an if; None (rate unknown) for a loop that
    waits and has no trip count, as a handshake's wait loop has."""
    n = 0.0
    for s in stmts:
        if isinstance(s, P.Await):
            n += 1
        elif isinstance(s, P.Region):
            c = _cycles(s.body)
            if c is None:
                return None
            n += c
        elif isinstance(s, P.If):
            a, c = _cycles(s.then), _cycles(s.orelse)
            if a is None or c is None:
                return None
            n += max(a, c)
        elif isinstance(s, P.Loop):
            c = _cycles(s.body)
            if c is None:
                return None
            if c and not _breaks(s.body) and all(
                    x is None or (x.op == "const" and x.val) for x in (s.pre, s.post)):
                return c                    # the forever loop: one item per pass
            if c:
                if s.trip is None:
                    return None
                n += c * s.trip
    return n


def goal_options(t: ir.DataTypeComponent, b: ir.ProcBlock, xs: Dict[str, Xing],
                 opts: RunLowerOptions, type_m=None) -> RunLowerOptions:
    """*opts* with the shape that meets ``opts.goal`` at least area
    (goal_shapes, proc.shape_search.search on copies of *t*); when none
    does, the fastest shape that meets the rate (else the fastest)."""
    from ..proc.shape_search import search
    i = t.task_blocks.index(b)
    timing = opts.timing_model or opts.target

    def build(s):
        t2, xs2 = copy.deepcopy((t, xs))
        o = s.options(timing)
        o = dc.replace(opts, goal=None, check=None, pass_log=None, timing_reports=[],
                       loop_attrs=o.loop_attrs, retime_model=opts.retime_model or timing,
                       optimize_budget_s=o.optimize_budget_s,
                       timing_model=o.timing_model, timing_period=o.timing_period)
        r = LowerRun(t2, t2.task_blocks[i], xs2, o, o.lower_options(), type_m=type_m)
        for name, st, on in STAGES:
            if name != "project" and on(o):
                st(r)
        if s.cycles is None:
            c = None
            for p in r.design.procs:
                if not p.comb:
                    c = _cycles(p.body)
            s = dc.replace(s, cycles=c)
        return r.nl, s

    res = search(build, goal_shapes(b, opts.goal, opts.goal_budget_s), timing,
                 opts.goal)
    p = res.pick
    if p is None and res.points:
        g = opts.goal
        ok = [q for q in res.points if g.rate is None
              or (q.est.rate is not None and q.est.rate >= g.rate)] or res.points
        p = min(ok, key=lambda q: (q.est.period_ns, q.est.area))
    if p is None:
        raise FromCoreError(f"{t.name}.{b.name}: goal: no shape lowers:\n{res.table()}")
    s = p.shape
    kw = dict(goal_result=res, loop_attrs=s.loop_attrs)
    if s.period_ns is not None:
        kw.update(timing_model=timing, timing_period=s.period_ns * 1000.0)
    return dc.replace(opts, **kw)


def _u(w: int) -> ir.DataType:
    return ir.DataTypeInt(bits=w, signed=False)


def _self_field(i: int) -> ir.Expr:
    return ir.ExprRefField(base=ir.TypeExprRefSelf(), index=i)


def _const(v: int, w: int) -> ir.Expr:
    return ir.ExprConstant(value=v, width=w)


class _TermEmitter:
    """Terms -> core expressions for one block. A term used more than once
    (over all the roots) becomes a local ``<prefix><k>``, assigned before
    its first use; ``names`` maps var names to expressions."""

    def __init__(self, names: Dict[str, ir.Expr], roots: List[T.Term], prefix: str):
        self.names = names
        self.prefix = prefix
        self.uses: Dict[T.Term, int] = {}
        for r in roots:
            self._count(r)
        self.local: Dict[T.Term, str] = {}
        self.stmts: List[ir.Stmt] = []
        self.cut: Set[T.Term] = set()
        self.nchunk = 0
        self._cut(roots)

    # A term whose inlined expression would have more than this many nodes
    # becomes a local too, so no emitted line grows without bound (a deep
    # ``?:`` tree for a wide register).
    MAX_NODES = 64
    MAX_CAT = 16          # parts of a concatenation per local

    def _cut(self, roots: List[T.Term]) -> None:
        size: Dict[T.Term, int] = {}
        for r in roots:
            stack: List[Tuple[T.Term, bool]] = [(r, False)]
            while stack:
                x, done = stack.pop()
                if x in size:
                    continue
                if not done:
                    stack.append((x, True))
                    stack.extend((a, False) for a in x.args if a not in size)
                    continue
                n = 1 + sum(1 if (self._shared(a) or a in self.cut) else size[a]
                            for a in x.args)
                if n > self.MAX_NODES and x.op not in ("var", "const"):
                    self.cut.add(x)
                    n = 1
                size[x] = n

    def _count(self, t: T.Term) -> None:
        stack = [t]
        while stack:
            x = stack.pop()
            n = self.uses.get(x, 0)
            self.uses[x] = n + 1
            if n == 0:
                stack.extend(x.args)

    def _shared(self, t: T.Term) -> bool:
        if t.op in ("var", "const"):
            return False
        if t in getattr(self, "cut", ()):
            return True
        if t.op == "slice" and t.args[0].op == "var":
            return False
        if t.op == "not" and t.args[0].op == "var":
            return False
        return self.uses.get(t, 0) > 1

    def expr(self, t: T.Term) -> ir.Expr:
        # post-order without recursion limits: emit the shared terms below t
        order: List[T.Term] = []
        seen: Set[T.Term] = set()
        stack: List[Tuple[T.Term, bool]] = [(t, False)]
        while stack:
            x, done = stack.pop()
            if done:
                if self._shared(x) and x not in self.local:
                    order.append(x)
                continue
            if x in seen or x in self.local:
                continue
            seen.add(x)
            stack.append((x, True))
            for a in x.args:
                stack.append((a, False))
        for x in order:
            name = f"{self.prefix}{len(self.local)}"
            e = self._build(x)
            self.local[x] = name
            self.stmts.append(ir.StmtAnnAssign(target=ir.ExprRefLocal(name=name),
                                               annotation=ir.ExprRefUnresolved(name=""),
                                               value=e, ir_type=_u(x.w)))
        return self.ref(t)

    def ref(self, t: T.Term) -> ir.Expr:
        n = self.local.get(t)
        if n is not None:
            return ir.ExprRefLocal(name=n)
        return self._build(t)

    def _var(self, name: str) -> ir.Expr:
        e = self.names.get(name)
        if e is None:
            raise FromCoreError(f"run lowering: no field for netlist signal '{name}'")
        return copy.deepcopy(e)

    def _build(self, t: T.Term) -> ir.Expr:
        op = t.op
        if op == "const":
            return _const(t.val, t.w)
        if op == "var":
            return self._var(t.name)
        if op == "slice":
            base = t.args[0]
            if base.op == "var" or base in self.local:
                x = self._var(base.name) if base.op == "var" else ir.ExprRefLocal(
                    name=self.local[base])
                return ir.ExprPartSelect(value=x, base=_const(t.val, 0), width=t.w)
            x = self.ref(base)
            if t.val:
                x = ir.ExprBin(lhs=x, op=ir.BinOp.RShift, rhs=_const(t.val, 0))
            return ir.ExprCast(target_type=_u(t.w), value=x)
        if op == "concat":
            if len(t.args) <= self.MAX_CAT:
                return ir.ExprConcat(values=[self.ref(a) for a in t.args])
            # a wide concatenation: a local per MAX_CAT parts
            parts = []
            for i in range(0, len(t.args), self.MAX_CAT):
                grp = t.args[i:i + self.MAX_CAT]
                name = f"{self.prefix}k{self.nchunk}"
                self.nchunk += 1
                self.stmts.append(ir.StmtAnnAssign(
                    target=ir.ExprRefLocal(name=name),
                    annotation=ir.ExprRefUnresolved(name=""),
                    value=ir.ExprConcat(values=[self.ref(a) for a in grp]),
                    ir_type=_u(sum(a.w for a in grp))))
                parts.append(ir.ExprRefLocal(name=name))
            return ir.ExprConcat(values=parts)
        if op == "not":
            return ir.ExprUnary(op=ir.UnaryOp.Invert, operand=self.ref(t.args[0]))
        if op in _NARY:
            x = self.ref(t.args[0])
            for a in t.args[1:]:
                x = ir.ExprBin(lhs=x, op=_NARY[op], rhs=self.ref(a))
            return x
        if op in _BIN:
            return ir.ExprBin(lhs=self.ref(t.args[0]), op=_BIN[op], rhs=self.ref(t.args[1]))
        if op == "slt":
            return ir.ExprBin(lhs=ir.ExprSigned(value=self.ref(t.args[0])), op=ir.CmpOp.Lt,
                              rhs=ir.ExprSigned(value=self.ref(t.args[1])))
        if op == "ashr":
            return ir.ExprCast(target_type=_u(t.w), value=ir.ExprBin(
                lhs=ir.ExprSigned(value=self.ref(t.args[0])), op=ir.BinOp.ARShift,
                rhs=self.ref(t.args[1])))
        if op == "ite":
            return ir.ExprIfExp(test=self.ref(t.args[0]), body=self.ref(t.args[1]),
                                orelse=self.ref(t.args[2]))
        if op in _RED:
            return ir.ExprUnary(op=_RED[op], operand=self.ref(t.args[0]))
        if op in ("aread", "awrite"):
            return self._build(T.expand_arrays(t))
        raise FromCoreError(f"run lowering: term operator {op} has no core form")


_NARY = {"and": ir.BinOp.BitAnd, "or": ir.BinOp.BitOr, "xor": ir.BinOp.BitXor,
         "add": ir.BinOp.Add, "mul": ir.BinOp.Mult}
_BIN = {"sub": ir.BinOp.Sub, "eq": ir.CmpOp.Eq, "ult": ir.CmpOp.Lt,
        "shl": ir.BinOp.LShift, "lshr": ir.BinOp.RShift}
_RED = {"redor": ir.UnaryOp.OrReduce, "redand": ir.UnaryOp.AndReduce,
        "redxor": ir.UnaryOp.XorReduce}


def _assigned_fields(body, out: Set[int]) -> None:
    for s in body:
        if isinstance(s, (ir.StmtAssign, ir.StmtAugAssign)):
            for t in (s.targets if isinstance(s, ir.StmtAssign) else [s.target]):
                while isinstance(t, (ir.ExprSubscript, ir.ExprPartSelect, ir.ExprAttribute)):
                    t = t.value
                if isinstance(t, ir.ExprRefField):
                    out.add(t.index)
        for k in ("body", "orelse"):
            _assigned_fields(getattr(s, k, None) or [], out)
        for cl in getattr(s, "clauses", None) or []:
            _assigned_fields(cl.body, out)


def _read_fields(body) -> Set[int]:
    """Fields of the component that *body* refers to (reads or writes)."""
    from .guarded_to_task import _visit
    out: Set[int] = set()

    def f(x):
        if isinstance(x, ir.ExprRefField) and isinstance(x.base, ir.TypeExprRefSelf):
            out.add(x.index)
    _visit(body, f)
    return out


def lower_runs(t: ir.DataTypeComponent, xs: Dict[str, Xing],
               opts: Optional[RunLowerOptions] = None, type_m=None,
               pins: Optional[List[ir.FieldInOut]] = None) -> Set[str]:
    """Lower the task blocks of ``t`` marked ``lower`` (in ``t.task_blocks``,
    after the crossing lowering): ``xs`` its crossings by name, ``type_m``
    the context's types (packed structs). Returns the names of the
    crossings that went internal; the pins of the API ports lowered (P5,
    new ports of ``t``) are appended to ``pins``."""
    opts = opts or RunLowerOptions()
    internal: Set[str] = set()
    todo = [b for b in t.task_blocks if b.lower]
    if len(todo) > 1:
        # several run() threads (passes.split.threads, batch 19.1b): a field
        # one thread writes and another reads is lowered reader first (a
        # lowered run() may not read a field a step block writes, D1)
        wr = []
        for b in todo:
            s: Set[int] = set()
            _assigned_fields(b.body, s)
            wr.append(s)
        rd = [_read_fields(b.body) for b in todo]
        later = [any(wr[i] & rd[j] for j in range(len(todo)) if j != i)
                 for i in range(len(todo))]
        for i, b in enumerate(todo):
            if later[i] and any(wr[i] & wr[j] for j in range(len(todo)) if j != i):
                raise FromCoreError(f"{t.name}: tasks share a written field")
        todo = [b for i, b in enumerate(todo) if not later[i]] + \
               [b for i, b in enumerate(todo) if later[i]]
        eps = {e.name for e in getattr(t, "api_endpoints", None) or []}
        bad = sorted(set().union(*_port_specs(opts.port_depth, t.name)) - eps)
        if bad:
            raise FromCoreError(f"{t.name}: depth for {', '.join(bad)}: not a port of it",
                                code="FW-E-EMIT-DEPTH")
    for b in todo:
        if opts.goal is not None and not opts.loop_attrs:
            g = goal_options(t, b, xs, opts, type_m)
            opts.goal_result, opts = g.goal_result, g
        r = run_stages(LowerRun(t, b, xs, opts, opts.lower_options(), type_m=type_m,
                                shared_specs=len(todo) > 1))
        td = r.td
        if pins is not None:
            pins.extend(r.pins)
        t.task_blocks = [x for x in t.task_blocks if x is not b]
        used = {n for n, x in xs.items()
                if any(i in td.drives for i in x.ports.values())}
        internal |= used
        _internalize(t, [xs[n] for n in used])
    return internal


def _add_pins(t: ir.DataTypeComponent, td: TaskDesign) -> List[ir.FieldInOut]:
    """The pins of the API ports ``td`` lowers, as ports of ``t`` (``<port>_valid``,
    ``_ready``, ``_data``); the ones the task drives go in ``td.drives``. The
    ports' endpoints are dropped from ``t.api_endpoints``: they are pins now."""
    out: List[ir.FieldInOut] = []
    for p in td.pins:
        dt = copy.deepcopy(p.dtype) if p.dtype is not None else _u(p.w)
        f = ir.FieldInOut(name=p.name, datatype=dt, is_out=p.out,
                          direction=ir.SignalDirection.OUTPUT if p.out
                          else ir.SignalDirection.INPUT)
        if p.out:
            td.drives[len(t.fields)] = p.name
        t.fields.append(f)
        out.append(f)
    gone = {p.port for p in td.pins}
    if gone:
        t.api_endpoints = [e for e in t.api_endpoints if e.name not in gone]
    return out


def _internalize(t: ir.DataTypeComponent, used: List[Xing]) -> None:
    """The port fields of crossings ``used`` become nets of the module; a
    step-side port no block drives is driven to 0 (by a comb block)."""
    written: Set[int] = set()
    for b in t.proc_blocks:
        _assigned_fields(b.body, written)
        _assigned_fields(b.reset_body, written)
    zeros: List[ir.Stmt] = []
    for x in used:
        for role, i in x.ports.items():
            f = t.fields[i]
            t.fields[i] = ir.Field(name=f.name, datatype=f.datatype)
            if i not in written:
                zeros.append(ir.StmtAssign(targets=[_self_field(i)],
                                           value=ir.ExprCast(target_type=copy.deepcopy(
                                               f.datatype), value=_const(0, 0))
                                           if not isinstance(f.datatype, ir.DataTypeInt)
                                           else _const(0, f.datatype.bits)))
    if zeros:
        t.proc_blocks.append(ir.ProcBlock(name="xing_idle", kind=ir.ProcKind.COMB,
                                          body=zeros,
                                          writes=[[t.fields[s.targets[0].index].name]
                                                  for s in zeros]))


def project(t: ir.DataTypeComponent, b: ir.ProcBlock, td: TaskDesign, nl: Netlist) -> None:
    """Adds netlist ``nl`` of task ``b`` to ``t``: its registers as fields
    (the task's fields stay theirs), a step block of their next values and
    a comb block of the nets the task drives (see the module)."""
    fx = {f.name: i for i, f in enumerate(t.fields)}
    names: Dict[str, ir.Expr] = {}
    for n, i in td.fields.items():
        names[n] = _self_field(i)
    for i, n in td.drives.items():
        names[n] = _self_field(i)
    for n, _w in nl.inputs:
        if n in fx and n not in names:
            names[n] = _self_field(fx[n])
    regs = []
    own: Set[str] = set()
    for r in nl.regs:
        if r.name in names:
            regs.append((r, names[r.name]))
            continue
        own.add(r.name)
        nm = r.name
        while nm in fx:
            nm += "_"
        fx[nm] = len(t.fields)
        t.fields.append(ir.Field(name=nm, datatype=_u(r.w)))
        names[r.name] = _self_field(fx[nm])
        regs.append((r, names[r.name]))
    for n, tm in nl.wires:
        if n not in names:
            names[n] = None                 # a wire: inlined below
    wires = {n: tm for n, tm in nl.wires}
    # wires the netlist names (constants, assigns) are substituted into the
    # terms, except the ones the task drives (fields)
    sub = {T.var(n, tm.w): tm for n, tm in wires.items() if names.get(n) is None}

    # a register bit (of a field made here) whose next is always its reset
    # value is that constant: the field keeps only the other bits (plan C3.1)
    pack: Dict[T.Term, T.Term] = {}
    live_of: Dict[str, List[int]] = {}
    for r, e in regs:
        if r.name not in own:
            continue
        nx = T.substitute(r.next, sub) if sub else r.next
        live = [i for i in range(r.w) if not (
            T.slice_(nx, i, 1).is_const and T.slice_(nx, i, 1).val == (r.init >> i) & 1)]
        if not live or len(live) == r.w:
            continue
        key = r.name + "__pk"
        while key in names:
            key += "_"
        pv = T.var(key, len(live))
        names[key] = e
        t.fields[e.index] = ir.Field(name=t.fields[e.index].name, datatype=_u(len(live)))
        pos = {b: k for k, b in enumerate(live)}
        pack[T.var(r.name, r.w)] = T.concat(*[
            T.slice_(pv, pos[i], 1) if i in pos else T.const((r.init >> i) & 1, 1)
            for i in reversed(range(r.w))])
        live_of[r.name] = live

    def resolve(tm: T.Term) -> T.Term:
        if sub:
            tm = T.substitute(tm, sub)
        return T.substitute(tm, pack) if pack else tm

    def packed(r, nx: T.Term) -> T.Term:
        live = live_of.get(r.name)
        if live is None:
            return nx
        # slice runs of adjacent live bits, not single bits: a slice is pushed
        # into the arms of an ite, so one slice per bit makes one tree per bit
        runs: List[List[int]] = []
        for i in live:
            if runs and runs[-1][0] + runs[-1][1] == i:
                runs[-1][1] += 1
            else:
                runs.append([i, 1])
        return T.concat(*[T.slice_(nx, lo, w) for lo, w in reversed(runs)])

    def packed_init(r) -> T.Term:
        live = live_of.get(r.name)
        if live is None:
            return _const(r.init, r.w)
        return _const(sum(((r.init >> b) & 1) << k for k, b in enumerate(live)), len(live))

    # the step block: registers <= next; reset branch for the task's own
    # registers and the fields reset_state() sets (moved here from the
    # step block that has them)
    nexts = [(r, e, packed(r, resolve(r.next))) for r, e in regs]
    written = set(td.written)
    moved_w: Set[int] = set()          # fields reset_state() statements moved here set
    for sb in t.proc_blocks:
        if sb.kind == ir.ProcKind.STEP and sb.reset_body:
            for s in sb.reset_body:
                w: Set[int] = set()
                _assigned_fields([s], w)
                if w and w <= written:
                    moved_w |= w
    # fix 4e: registers whose reset value is never read (Reg.noreset) get no
    # reset; their next values go to a step block of their own, with no
    # reset branch (assigned in reset too: their value then is unread)
    nr = {r.name for r, e in regs
          if getattr(r, "noreset", False) and e.index not in moved_w
          and (r.name in td.internal or r.name not in td.fields)}

    def emit(sel, prefix):
        em = _TermEmitter({k: v for k, v in names.items() if v is not None},
                          [n for _, _, n in sel], prefix)
        out: List[ir.Stmt] = []
        for r, e, nx in sel:
            if nx.op == "var" and nx.name in (r.name, r.name + "__pk") and names.get(nx.name) is e:
                continue                         # holds
            v = em.expr(nx)
            out.append(ir.StmtAssign(targets=[copy.deepcopy(e)], value=v))
        return em.stmts + out
    body = emit([x for x in nexts if x[0].name not in nr], f"{b.name}_t")
    reset: List[ir.Stmt] = []
    for r, e in regs:
        if r.name in nr:
            continue
        if r.name in td.internal or r.name not in td.fields:
            reset.append(ir.StmtAssign(targets=[copy.deepcopy(e)], value=packed_init(r)))
    for sb in t.proc_blocks:
        if sb.kind != ir.ProcKind.STEP or not sb.reset_body:
            continue
        keep = []
        for s in sb.reset_body:
            w: Set[int] = set()
            _assigned_fields([s], w)
            if w and w <= written:
                reset.append(s)
            elif w & written:
                raise FromCoreError(f"{t.name}: reset_state() statement writes fields of "
                                    f"{b.name}() and of a step block together")
            else:
                keep.append(s)
        if len(keep) != len(sb.reset_body):
            # the fields are this block's registers now, not that block's
            moved = {t.fields[i].name for i in written}
            sb.state = [n for n in sb.state if n not in moved]
            sb.writes = [p for p in sb.writes if not p or p[0] not in moved]
        sb.reset_body = keep
    step = ir.ProcBlock(name=b.name, kind=ir.ProcKind.STEP, func=b.func, body=body,
                        clock=ir.DomainRef(kind="fw_clock_kind", target=[]),
                        reset=ir.DomainRef(kind="fw_reset_kind", target=[]),
                        reset_body=reset,
                        writes=[[t.fields[e.index].name] for r, e in regs
                                if r.name not in nr])
    blocks = [step]
    if nr:
        nb = emit([x for x in nexts if x[0].name in nr], f"{b.name}_dt")
        blocks.append(ir.ProcBlock(name=f"{b.name}_d", kind=ir.ProcKind.STEP, func=b.func,
                                   body=nb,
                                   clock=ir.DomainRef(kind="fw_clock_kind", target=[]),
                                   reset=None, reset_body=[],
                                   writes=[[t.fields[e.index].name] for r, e in regs
                                           if r.name in nr]))
    # the comb block: the crossing ports the task side drives
    drv = [(i, resolve(wires[n])) for i, n in td.drives.items()]
    if drv:
        em = _TermEmitter({k: v for k, v in names.items() if v is not None},
                          [x for _, x in drv], f"{b.name}_c")
        cb: List[ir.Stmt] = []
        for i, x in drv:
            cb.append(ir.StmtAssign(targets=[_self_field(i)], value=em.expr(x)))
        blocks.append(ir.ProcBlock(name=f"{b.name}_xing", kind=ir.ProcKind.COMB,
                                   func=b.func, body=em.stmts + cb,
                                   writes=[[t.fields[i].name] for i, _ in drv]))
    t.proc_blocks = list(t.proc_blocks) + blocks
