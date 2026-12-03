"""The optimizer's entry point (:func:`optimize`) and its default pipeline.

The passes are those of ``opt.passes`` (sequential constants, register
correspondence, bit-level cone of influence, dropping constant registers)
and of ``proc.seqcorr`` / ``proc.obsmerge``. Their switches come from
``Context.opts``, which :func:`optimize` builds from the run's
``LowerOptions`` (:func:`run_opts`).
"""
from __future__ import annotations

import os
from typing import Sequence

from .manager import Context, Fixpoint, Note, Pass, PassManager, Repeat, Step, When

# sequential constants, register correspondence, narrowing (A3), word-level
# simplification (A2), next-value merging (A5a) and cone of influence, until
# none of them changes the netlist
BASIC = Fixpoint(("seq_const", "reg_corr", "narrow", "narrow_regs", "narrow_tables",
                  "simplify", "merge_arms", "coi"))

DEFAULT_PIPELINE: Sequence[Step] = (
    # holds where a register is unread (A5a.3): once, while the state code
    # still separates the states (reg_corr and seqcorr blur it)
    "hold_unread",
    # per-value expansion on small state registers (A4; off by default), once:
    # in the fixpoint, merge_arms and simplify could undo it
    "specialize",
    # bounded BDDs on 1-bit logic (A4; off by default): constants, leaves and
    # equal functions shared
    "bdd",
    BASIC,
    # both bit-blast the netlist, and a memory read is not a function of
    # register bits
    Note("mems_block_sat", "seqcorr/obsmerge skipped: the netlist has memories"),
    # protocol invariants (A5b) fold logic read only in states that never
    # happen; they need seqcorr's AIG, so not with memories either
    # and a put register that copies held state reads it instead (A5c)
    When("seqcorr", ("drop_const_regs", "seqcorr", BASIC, "protocol_fold", BASIC,
                     "provenance", BASIC)),
    When("obsmerge", (Repeat(("drop_const_regs", "obsmerge", BASIC),
                             times=4, until="no_merges"),)),
)

# by optimization level: 0 runs nothing, 1 is today's optimize()
PIPELINES = {0: (), 1: DEFAULT_PIPELINE}


def pipeline(level: int = 1) -> Sequence[Step]:
    return PIPELINES[max(0, min(level, max(PIPELINES)))]


def default_manager() -> PassManager:
    from ..proc import lower as L
    from . import arms, bdd, narrow, protocol, simplify, specialize, state
    from . import passes as P

    def seqcorr_pre(nl, ctx):
        # seqcorr also replaces internal signals by equivalent ones, which
        # can leave a register unread here that code written in the source's
        # structure still reads: what that code needs is decided on this
        # snapshot (see register_values)
        nl.var_view = ({r.name: r.next for r in nl.regs}, P._roots(nl))

    def seqcorr_fn(nl, ctx):
        from ..proc import seqcorr
        nodes = "flops" if ctx.opts["seqcorr"] == "flops" else "all"
        ctx.state["after_seqcorr"] = True  # merge_arms guards from now on
        return seqcorr.optimize(nl, nodes=nodes, solver=ctx.opts["sat_solver"])

    def obsmerge_fn(nl, ctx):
        from ..proc import obsmerge
        return obsmerge.optimize(nl, log=L._progress(), solver=ctx.opts["sat_solver"])

    def obsmerge_post(nl, ctx, out):
        lines, merges = out
        nl.report.extend(lines)
        nl.merges.extend(merges)
        ctx.state["merges"] = merges

    def _narrow_on(nl, ctx):
        # opts "narrow" (default on); $ZSP_NARROW=0 turns narrowing off for a whole run
        if ctx.opts.get("narrow", True) is False:
            return False
        return os.environ.get("ZSP_NARROW", "1") != "0"

    def _arms_on(nl, ctx):
        # opts "merge_arms" (default on); $ZSP_MERGE_ARMS=0 turns it off for a whole run
        if ctx.opts.get("merge_arms", True) is False:
            return False
        return os.environ.get("ZSP_MERGE_ARMS", "1") != "0"

    def _hold_on(nl, ctx):
        # opts "hold_unread" (default on); $ZSP_HOLD_UNREAD=0 turns it off for a whole run
        if ctx.opts.get("hold_unread", True) is False:
            return False
        return os.environ.get("ZSP_HOLD_UNREAD", "1") != "0"

    def _protocol_on(nl, ctx):
        # opts "protocol_fold" (default on); $ZSP_PROTOCOL=0 turns it off for a whole run
        if ctx.opts.get("protocol_fold", True) is False:
            return False
        return os.environ.get("ZSP_PROTOCOL", "1") != "0"

    passes = (
        Pass("hold_unread", arms.hold_unread, bounded="observe",
             enabled=_hold_on),
        Pass("seq_const", lambda nl, ctx: P._seq_const(nl)),
        Pass("reg_corr", lambda nl, ctx: P._reg_corr(nl),
             enabled=lambda nl, ctx: bool(ctx.opts["reg_corr"])),
        Pass("narrow", narrow.narrow_ops,
             enabled=_narrow_on),
        Pass("narrow_regs", narrow.narrow_regs,
             enabled=_narrow_on),
        Pass("narrow_tables", narrow.narrow_tables,
             enabled=_narrow_on),
        Pass("specialize", specialize.specialize,
             enabled=specialize.enabled),
        Pass("bdd", bdd.bdd, enabled=bdd.enabled),
        Pass("simplify", simplify.simplify,
             enabled=simplify.enabled),
        Pass("merge_arms", arms.merge_arms,
             enabled=_arms_on),
        Pass("coi", lambda nl, ctx: P._coi(nl)),
        Pass("drop_const_regs", lambda nl, ctx: P._drop_const_regs(nl), bounded=True),
        Pass("seqcorr", seqcorr_fn, bounded=True, pre=seqcorr_pre,
             post=lambda nl, ctx, out: nl.report.extend(out)),
        Pass("protocol_fold", protocol.protocol_fold, bounded=True,
             enabled=_protocol_on),
        Pass("provenance", state.provenance, bounded="observe",
             enabled=state.enabled),
        Pass("obsmerge", obsmerge_fn, bounded=True, post=obsmerge_post),
    )
    conds = {
        "mems_block_sat": lambda nl, ctx: bool(nl.mems) and bool(
            ctx.opts["seqcorr"] or ctx.opts["obsmerge"]),
        "seqcorr": lambda nl, ctx: bool(ctx.opts["seqcorr"]) and not nl.mems,
        "obsmerge": lambda nl, ctx: bool(ctx.opts["obsmerge"]) and not nl.mems,
        "no_merges": lambda nl, ctx: not ctx.state.get("merges"),
    }
    return PassManager(passes, conds)


def run_default(nl, opts: dict, level: int = 1) -> None:
    default_manager().run(nl, pipeline(level), Context(opts=opts))


def run_opts(lopts) -> dict:
    """``Context.opts`` for a run with ``LowerOptions`` *lopts*: its
    optimizer switches, with the environment's fallbacks for the SAT solver
    (``$ZS_SAT_SOLVER``) and the pass limit (``$ZSP_PASS_LIMIT``)."""
    import os
    limit = lopts.pass_limit
    if limit is None:
        env = os.environ.get("ZSP_PASS_LIMIT", "")
        limit = int(env) if env not in ("", "-1") else None
    return dict(reg_corr=lopts.reg_corr, seqcorr=lopts.seqcorr, obsmerge=lopts.obsmerge,
                sat_solver=lopts.sat_solver or os.environ.get("ZS_SAT_SOLVER") or None,
                verify_passes=lopts.verify_passes, opt_budget_s=lopts.opt_budget_s,
                pass_limit=limit, pass_log=lopts.pass_log)


def optimize(nl, opts=None, level: int = 1):
    """Run the optimizer on *nl* (in place; returns it). The switches are
    those of ``LowerOptions`` *opts* when given, else of the options
    ``lower()`` made *nl* with (``Netlist.lopts``), else LowerOptions()'s.
    Given or from lower(), they also set the term-building switches
    (``lower.set_flags``) the passes' rewrites see.

    With a budget (``opt_budget_s``) it stops at the first pass boundary
    past it, reported as ``optimize: budget ...``. With a pass limit N
    (``pass_limit``, ``$ZSP_PASS_LIMIT``) it stops before its pass
    application N+1, reported as ``optimize: pass limit``. Then it drops
    the registers left constant, checks every read is defined and prunes
    the FSM, endpoint and fact tables of what is gone."""
    from ..proc import budget
    from ..proc.lower import LowerOptions, set_flags
    from . import passes as P
    lopts = opts if opts is not None else getattr(nl, "lopts", None)
    if lopts is not None:
        set_flags(lopts)
    o = run_opts(lopts or LowerOptions())
    before = sum(r.w for r in nl.regs)
    try:
        with budget.deadline(o["opt_budget_s"]), budget.pass_limit(o["pass_limit"]):
            default_manager().run(nl, pipeline(level), Context(opts=o))
    except budget.PassLimit as e:
        nl.report.append(f"optimize: pass limit {e.limit} reached before {e.name}")
    except budget.OptBudget as e:
        nl.report.append(f"optimize: budget {o['opt_budget_s']}s reached "
                         f"in {e.where}; kept the netlist so far")
    P._drop_const_regs(nl)
    P._check_defined(nl)
    nl.prune_tables()
    nl.prune_facts()
    after_bits = sum(r.w for r in nl.regs)
    nl.report.append(f"optimize: {before} register bits -> {after_bits}")
    return nl
