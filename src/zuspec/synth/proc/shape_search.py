"""A search over design shapes: the area/rate/period curve and a pick (plan D1.2).

The caller says how to build a shape (``build(shape) -> Netlist``: the
front end elaborates ``shape.params`` and lowers with ``shape.options()``);
:func:`search` builds each shape of the space, costs it with
:func:`~.shape.estimate`, and returns

- ``points``: every shape that built, with its estimate (``failed``: the
  ones that did not, and why);
- ``curve``: the Pareto points -- no other point has less or equal LUT4,
  a shorter or equal period and a higher or equal rate, and is better in one;
- ``pick``: for a :class:`Goal` (a clock period and/or a rate in items per
  cycle), the point with the least LUT4 that meets it (ties: fewer
  registers, then shorter period). ``None`` when no shape meets it.

The pick is always on the curve: a point that dominates it meets the goal
too, with no more area.
"""
import dataclasses as dc
import itertools
import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .delay import DelayModel
from .shape import Estimate, Shape, estimate


@dc.dataclass(frozen=True)
class Goal:
    period_ns: Optional[float] = None      # the clock: estimated period at most this
    rate: Optional[float] = None           # items per cycle, at least this

    def met(self, e: Estimate) -> bool:
        if self.period_ns is not None and e.period_ns > self.period_ns:
            return False
        if self.rate is not None and (e.rate is None or e.rate < self.rate):
            return False
        return True


@dc.dataclass
class Point:
    shape: Shape
    est: Estimate

    def key(self) -> Tuple[float, float, float]:
        """(area, period, -rate): each lower is better."""
        r = self.est.rate if self.est.rate is not None else 0.0
        return (self.est.area, self.est.period_ns, -r)


@dc.dataclass
class SearchResult:
    goal: Optional[Goal]
    points: List[Point]
    curve: List[Point]
    pick: Optional[Point]
    failed: List[Tuple[Shape, str]] = dc.field(default_factory=list)

    def table(self) -> str:
        """One line per point: on the curve (*), picked (>)."""
        on = {id(p) for p in self.curve}
        rows = []
        for p in sorted(self.points, key=Point.key):
            e = p.est
            mark = (">" if p is self.pick else " ") + ("*" if id(p) in on else " ")
            rate = "-" if e.rate is None else f"{e.rate:.3f}"
            rows.append(f"{mark} {p.shape.name:24s} {e.area_units} {e.area:8.0f} ff {e.ff:6d} "
                        f"period {e.period_ns:7.2f} ns rate {rate}")
        for s, why in self.failed:
            rows.append(f"  {s.name:24s} failed: {why}")
        return "\n".join(rows)


def dominates(a: Point, b: Point) -> bool:
    ka, kb = a.key(), b.key()
    return all(x <= y for x, y in zip(ka, kb)) and ka != kb


def pareto(points: Sequence[Point]) -> List[Point]:
    """The points no other point dominates, by area."""
    return sorted((p for p in points if not any(dominates(q, p) for q in points)),
                  key=Point.key)


def pick(points: Sequence[Point], goal: Goal) -> Optional[Point]:
    ok = [p for p in points if goal.met(p.est)]
    if not ok:
        return None
    return min(ok, key=lambda p: (p.est.area, p.est.ff, p.est.period_ns))


def space(params: Optional[Dict[str, Iterable]] = None,
          loop_attrs: Iterable[Optional[str]] = (None,),
          periods: Iterable[Optional[float]] = (None,),
          retime: Iterable[bool] = (False,),
          cycles: Optional[Callable[[Shape], Optional[float]]] = None,
          **kw) -> List[Shape]:
    """Every combination of the given choices as a Shape. *cycles* gives
    cycles per item for a shape (its rate); *kw* goes to every Shape
    (e.g. ``optimize_budget_s``)."""
    names = sorted(params or {})
    out = []
    for vals, la, per, rt in itertools.product(
            itertools.product(*[list(params[n]) for n in names]),
            list(loop_attrs), list(periods), list(retime)):
        ps = tuple(zip(names, vals))
        name = ",".join(f"{n}={v}" for n, v in ps)
        if la:
            name += ("/" if name else "") + la
        if per is not None:
            name += f"@{per:g}ns"
        if rt:
            name += "+rt"
        s = Shape(name=name or "as-written", params=ps, loop_attrs=la, period_ns=per,
                  retime=rt, **kw)
        if cycles is not None:
            s = dc.replace(s, cycles=cycles(s))
        out.append(s)
    return out


def search(build: Callable[[Shape], object], shapes: Iterable[Shape],
           model="ecp5-s6", goal: Optional[Goal] = None,
           input_delay: Optional[float] = -math.inf) -> SearchResult:
    """Build and estimate each shape; the curve and the pick for *goal*.
    *model* is the target: a DelayModel or a name/path for DelayModel.load.
    *input_delay* as in :func:`~.shape.estimate` (default: pin paths left
    out, as nextpnr reports without an input constraint)."""
    if isinstance(model, str):
        model = DelayModel.load(model)
    points: List[Point] = []
    failed: List[Tuple[Shape, str]] = []
    for s in shapes:
        try:
            nl = build(s)
            if isinstance(nl, tuple):       # (netlist, the shape as built)
                nl, s = nl
        except Exception as ex:             # a shape the lowering refuses
            failed.append((s, f"{type(ex).__name__}: {ex}"))
            continue
        points.append(Point(s, estimate(nl, model, s, input_delay=input_delay)))
    curve = pareto(points)
    return SearchResult(goal, points, curve, pick(points, goal) if goal else None, failed)
