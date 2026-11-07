"""Schedulers (engines): untimed process IR in, timed process IR out.

An engine takes the front end's ``proc.ir`` Design, where untimed code sits in
untimed ``Region`` s, loops may be kept (``Loop.trip``), fork/join is ``Par``
and resources are ``Lock`` statements. It returns the schedule: a timed Design
(``Design.scheduled`` set) with no untimed code, lock or kept loop left. Two
things stay, because the schedule is also emitted as source (proc.emit_src):

  - ``Par``: fork/join, the source's and any the engine adds;
  - call regions (``Region.site``): a call kept as a call. Each is placed as
    a unit; an engine that splits one drops its ``site``.

``finish`` turns a schedule into what the lowering implements cycle for cycle
(Par expanded, regions spliced); ``lower`` runs it.

How an engine places the untimed code in cycles is its choice, within the
rules of docs/methodology/timing.md (fw-hdl). Engines are registered by name;
``schedule(design, "as-written")`` runs one, and ``schedule(design,
"random:3")`` one with options. ``random`` (proc.sched.random) adds edges at
random legal points: a soundness harness for the rules and the lowering.
``delay`` (proc.sched.delay) adds edges where the logic would break a clock
period, by a delay model.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

from .. import ir as P


class Scheduler:
    """An engine. ``schedule`` returns a new Design (or ``d`` when nothing
    changes); ``opts`` are engine-specific."""
    name = ""

    def schedule(self, d: P.Design, opts: Optional[Dict[str, object]] = None) -> P.Design:
        raise NotImplementedError


_REGISTRY: Dict[str, Callable[[], Scheduler]] = {}


def register(name: str, factory: Callable[[], Scheduler]) -> None:
    _REGISTRY[name] = factory


def engines():
    return sorted(_REGISTRY)


def get(name: str) -> Scheduler:
    f = _REGISTRY.get(name)
    if f is None:
        raise ValueError(f"no scheduler named {name!r} (have: {', '.join(engines())})")
    return f()


def parse_spec(spec: str) -> Tuple[str, Dict[str, object]]:
    """An engine spec as the flow takes it: ``name``, ``name:<seed>`` (a bare
    value is the ``seed`` option) or ``name:k=v,k=v``."""
    name, _, rest = spec.partition(":")
    opts: Dict[str, object] = {}
    for item in filter(None, (x.strip() for x in rest.split(","))):
        k, eq, v = item.partition("=")
        if not eq:
            k, v = "seed", item
        opts[k.strip()] = v.strip()
    return name.strip(), opts


def schedule(d: P.Design, engine: str = "as-written",
             opts: Optional[Dict[str, object]] = None) -> P.Design:
    """Run ``engine``: a name, or a spec with options (``parse_spec``)."""
    name, sopts = parse_spec(engine)
    if opts:
        sopts.update(opts)
    return get(name).schedule(d, sopts or None)


def finish(d: P.Design) -> P.Design:
    """A schedule as the lowering takes it: fork/join expanded (proc.par) and
    every region replaced by its body."""
    from ..par import expand_par
    from .aswritten import drop_regions
    return drop_regions(expand_par(d))


def is_scheduled(d: P.Design) -> bool:
    """Whether ``d`` is timed: an engine's output, or IR with nothing an
    engine has to place."""
    if d.scheduled:
        return True

    def ok(stmts) -> bool:
        for s in stmts:
            if isinstance(s, (P.Region, P.Par, P.Lock)):
                return False
            if isinstance(s, P.Loop) and (s.trip is not None or not ok(s.body)):
                return False
            if isinstance(s, P.If) and not (ok(s.then) and ok(s.orelse)):
                return False
        return True
    return all(ok(p.body) for p in d.procs)


from .aswritten import AsWritten  # noqa: E402
from .random import RandomEngine  # noqa: E402
from .delay import DelayEngine  # noqa: E402

register(AsWritten.name, AsWritten)
register(RandomEngine.name, RandomEngine)
register(DelayEngine.name, DelayEngine)
