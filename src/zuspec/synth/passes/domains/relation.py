"""The relation of two domains of one kind (fw-hdl-spec semantics/domains.md,
"Relation").

- ``SAME`` when they are the same domain object;
- ``RELATED`` when the root domains reached from each by following its
  same-kind sources, transitively, intersect;
- ``UNRELATED`` otherwise.

It depends only on the domains' declarations, so it is computed the same
way during elaboration and by later passes.
"""
from __future__ import annotations

from typing import Callable, Hashable, Iterable, Protocol, Set, TypeVar

from zuspec.ir.core.domain import DomainRel

D = TypeVar("D")


class DomainGraph(Protocol[D]):
    """The domains' declarations, as the relation reads them."""

    def sources(self, d: D) -> Iterable[D]:
        """``d``'s sources of its own kind; empty for a root domain."""
        ...

    def key(self, d: D) -> Hashable:
        """``d``'s identity: two handles of one domain have one key."""
        ...


def roots(g: DomainGraph, d) -> Set[Hashable]:
    """The keys of the root domains ``d`` derives from (``d`` itself when it
    is a root)."""
    out: Set[Hashable] = set()
    seen: Set[Hashable] = set()
    stack = [d]
    while stack:
        x = stack.pop()
        k = g.key(x)
        if k in seen:
            continue
        seen.add(k)
        srcs = list(g.sources(x))
        if not srcs:
            out.add(k)
        stack.extend(srcs)
    return out


def relate(g: DomainGraph, a, b) -> DomainRel:
    """The relation of domains ``a`` and ``b`` (neither None)."""
    if g.key(a) == g.key(b):
        return DomainRel.SAME
    return DomainRel.RELATED if roots(g, a) & roots(g, b) else DomainRel.UNRELATED
