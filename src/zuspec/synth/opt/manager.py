"""The netlist optimizer's pass manager.

A pipeline is data: a sequence of steps, each a pass name (looked up in
the manager's registry) or a group:

- :class:`Fixpoint`: its steps again until none of them changes the
  netlist (at most ``limit`` rounds); a budget check before each round.
- :class:`When`: its steps only if a named condition holds.
- :class:`Repeat`: its steps up to ``times`` times, stopping after a round
  in which the ``until`` condition holds.
- :class:`Note`: a line for ``nl.report`` if a named condition holds.

Every pass application goes through ``proc.equiv.run_checked``, so the
pass log, the pass limit, per-pass verification and the time budget work
the same for any pipeline. The manager itself sets no budget or limit:
the caller (``opt.pipeline.optimize``) does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Union


@dataclass
class Pass:
    """A named netlist rewrite. ``fn(nl, ctx)`` rewrites ``nl`` in place
    and returns its result: False when it changed nothing (that skips the
    per-pass check), a truth value a :class:`Fixpoint` reads as
    "changed". ``pre(nl, ctx)`` runs just before it (outside the pass
    count and check); ``post(nl, ctx, out)`` after it, with its result
    (for reporting and for conditions). ``enabled(nl, ctx)`` False skips
    it entirely (not counted). ``bounded``: verify it by bounded check from
    reset rather than induction (passes that need reachability);
    ``"observe"``: bounded, comparing outputs only in their observe windows.
    ``preserves``: the analyses (``opt.analysis`` names) still valid after
    it changed the netlist; every other one is invalidated."""
    name: str
    fn: Callable[[Any, "Context"], Any]
    bounded: Union[bool, str] = False
    enabled: Optional[Callable[[Any, "Context"], bool]] = None
    pre: Optional[Callable[[Any, "Context"], None]] = None
    post: Optional[Callable[[Any, "Context", Any], None]] = None
    preserves: Sequence[str] = ()


@dataclass
class Fixpoint:
    steps: Sequence["Step"]
    limit: int = 64
    where: str = "fixpoint"


@dataclass
class When:
    cond: str
    steps: Sequence["Step"]


@dataclass
class Repeat:
    steps: Sequence["Step"]
    times: int
    until: Optional[str] = None


@dataclass
class Note:
    cond: str
    text: str


Step = Union[str, Fixpoint, When, Repeat, Note]


@dataclass
class Context:
    """What passes and conditions see besides the netlist: the optimizer's
    switches, a scratch dict passes can leave results in, and the shared
    analyses (``opt.analysis.AnalysisManager``; the manager makes one for
    the netlist it runs on if none is given)."""
    opts: Dict[str, Any] = field(default_factory=dict)
    state: Dict[str, Any] = field(default_factory=dict)
    analyses: Any = None


class PassManager:
    """Runs pipelines over a registry of passes and named conditions."""

    def __init__(self, passes: Sequence[Pass] = (),
                 conds: Optional[Dict[str, Callable[[Any, Context], bool]]] = None):
        self.passes: Dict[str, Pass] = {p.name: p for p in passes}
        self.conds: Dict[str, Callable[[Any, Context], bool]] = dict(conds or {})

    def register(self, p: Pass) -> None:
        self.passes[p.name] = p

    def run(self, nl, pipeline: Sequence[Step], ctx: Optional[Context] = None) -> bool:
        """Run *pipeline* on *nl*; True if some pass reported a change."""
        ctx = ctx if ctx is not None else Context()
        if ctx.analyses is None:
            from .analysis import AnalysisManager
            ctx.analyses = AnalysisManager(nl)
        changed = False
        for s in pipeline:
            changed |= self._step(nl, s, ctx)
        return changed

    def _step(self, nl, s: Step, ctx: Context) -> bool:
        if isinstance(s, str):
            return self._pass(nl, self.passes[s], ctx)
        if isinstance(s, Fixpoint):
            from ..proc import budget
            any_change = False
            for _ in range(s.limit):
                budget.check(s.where)
                if not self.run(nl, s.steps, ctx):
                    break
                any_change = True
            return any_change
        if isinstance(s, When):
            return self.run(nl, s.steps, ctx) if self.conds[s.cond](nl, ctx) else False
        if isinstance(s, Repeat):
            any_change = False
            for _ in range(s.times):
                any_change |= self.run(nl, s.steps, ctx)
                if s.until is not None and self.conds[s.until](nl, ctx):
                    break
            return any_change
        if isinstance(s, Note):
            if self.conds[s.cond](nl, ctx):
                nl.report.append(s.text)
            return False
        raise TypeError(f"not a pipeline step: {s!r}")

    def _pass(self, nl, p: Pass, ctx: Context) -> bool:
        from ..proc.equiv import run_checked
        if p.enabled is not None and not p.enabled(nl, ctx):
            return False
        if p.pre is not None:
            p.pre(nl, ctx)
        out = run_checked(nl, p.name, lambda: p.fn(nl, ctx), bounded=p.bounded,
                          opts=ctx.opts)
        if out is not False and ctx.analyses is not None:
            ctx.analyses.invalidate(p.preserves)
        if p.post is not None:
            p.post(nl, ctx, out)
        return bool(out)
