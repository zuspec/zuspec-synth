"""Engine split (batch 19.1, move ``split:<engine>[:<streams>]``).

A G-form engine (``DataTypeComponent`` with an ``actions`` STEP block, see
``guarded_to_task``) whose actions fall into groups that share no channel
and no state register serves independent streams. ``streams`` finds the
groups (union-find over the channels and state each action reads or
writes, guards included); ``split`` returns one engine per group, each with
its own actions, state declarations, reset statements and endpoints.

Legality: the actions of one engine fire in the same cycle when their guards
hold and they share no resource, so for disjoint groups the per-cycle
behaviour of the split engines equals the original's. Groups that share a
resource are refused (``SplitError``); replicating, partitioning or
arbitrating shared state is a later extension. The bench equivalence gate
remains the proof for a whole design.

``streams`` spec text: ``a,b|c,d`` (action names, ``|`` between engines);
empty = the automatic partition. A requested grouping must be a union of
automatic groups.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence

import zuspec.ir.core as ir
from zuspec.ir.core.data_type import DataTypeComponent

from .guarded_to_task import _root, _visit


class SplitError(Exception):
    pass


def _blk(comp: DataTypeComponent):
    bs = [b for b in comp.proc_blocks if b.name == "actions"]
    if len(bs) != 1:
        raise SplitError(f"{comp.name}: expected one actions block, found {len(bs)}")
    return bs[0]


def _acts(blk) -> list:
    return [s for s in blk.body if isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas]


def _state(blk) -> List[str]:
    return [s.target.name for s in blk.body if isinstance(s, ir.StmtAnnAssign)]


def resources(act, state: Sequence[str], chans: Sequence[str]) -> set:
    """Channels (``ch:<name>``) and state registers (``st:<name>``) that
    action *act* touches, in its guard or body."""
    out = set()
    st, ch = set(state), set(chans)

    def f(x):
        if isinstance(x, ir.ExprRefLocal) and x.name in st:
            out.add("st:" + x.name)
        elif isinstance(x, ir.ExprHierarchical) and x.elements:
            n = getattr(x.elements[0], "name", None)
            if n in ch:
                out.add("ch:" + n)
    _visit([act.test, act.body, act.orelse], f)
    return out


def streams(comp: DataTypeComponent) -> List[List[str]]:
    """Action names grouped into independent streams, in action order."""
    blk = _blk(comp)
    acts = _acts(blk)
    chans = [e.name for e in comp.api_endpoints]
    st = _state(blk)
    parent = list(range(len(acts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner: Dict[str, int] = {}
    for i, a in enumerate(acts):
        for r in resources(a, st, chans):
            if r in owner:
                parent[find(i)] = find(owner[r])
            else:
                owner[r] = i
    groups: Dict[int, List[str]] = {}
    for i, a in enumerate(acts):
        groups.setdefault(find(i), []).append(a.pragmas["fw_action"])
    return list(groups.values())


def parse_streams(text: str) -> List[List[str]]:
    return [[a.strip() for a in g.split(",") if a.strip()] for g in text.split("|") if g.strip()]


def split(comp: DataTypeComponent, spec: str = "",
          names: Optional[Sequence[str]] = None) -> List[DataTypeComponent]:
    """One engine per stream (see module doc). *comp* is not modified. With
    one stream the result is ``[deepcopy(comp)]`` renamed."""
    auto = streams(comp)
    want = parse_streams(spec) if spec else auto
    allacts = [n for g in auto for n in g]
    seen = [n for g in want for n in g]
    if sorted(seen) != sorted(allacts):
        raise SplitError(f"{comp.name}: streams {spec!r} must name each action once: {allacts}")
    where = {n: k for k, g in enumerate(auto) for n in g}
    for g in want:
        for k in {where[n] for n in g}:
            if not set(auto[k]) <= set(g):
                raise SplitError(f"{comp.name}: actions {auto[k]} share a channel or state "
                                 f"register; they cannot be in different engines")
    names = list(names) if names else [f"{comp.name}_s{i}" for i in range(len(want))]
    if len(names) != len(want):
        raise SplitError(f"{comp.name}: {len(want)} streams but {len(names)} names")

    blk = _blk(comp)
    st = _state(blk)
    chans = [e.name for e in comp.api_endpoints]
    use = {a.pragmas["fw_action"]: resources(a, st, chans) for a in _acts(blk)}
    used_any = set().union(*use.values()) if use else set()
    out = []
    for i, (g, nm) in enumerate(zip(want, names)):
        res = set().union(*(use[n] for n in g))
        # state/channels no action uses stay with the first engine
        keep = lambda r: r in res or (i == 0 and r not in used_any)  # noqa: E731
        c = copy.deepcopy(comp)
        c.name = nm
        b = _blk(c)
        body = []
        for s in b.body:
            if isinstance(s, ir.StmtAnnAssign):
                if keep("st:" + s.target.name):
                    body.append(s)
            elif isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas:
                if s.pragmas["fw_action"] in g:
                    body.append(s)
            else:
                body.append(s)
        b.body = body
        rb = []
        for s in b.reset_body or []:
            ts = getattr(s, "targets", None) or [getattr(s, "target", None)]
            roots = {_root(t) for t in ts if t is not None}
            if not roots or any(keep("st:" + r) for r in roots if r):
                rb.append(s)
        b.reset_body = rb
        c.api_endpoints = [e for e in c.api_endpoints if keep("ch:" + e.name)]
        out.append(c)
    return out


# -- threads: one module, one run() per stream (batch 19.1b) ---------------

def _writes(act, state: Sequence[str]) -> set:
    """State registers action *act* assigns."""
    out, st = set(), set(state)

    def f(x):
        ts = []
        if isinstance(x, ir.StmtAssign):
            ts = x.targets
        elif isinstance(x, (ir.StmtAugAssign, ir.StmtAnnAssign)):
            ts = [x.target]
        for t in ts:
            r = _root(t)
            if r in st:
                out.add(r)
    _visit([act.body, act.orelse], f)
    return out


def thread_streams(comp: DataTypeComponent) -> List[List[str]]:
    """Action groups for :func:`threads`: like :func:`streams`, but a state
    register written by one group and only read by others does not join
    them (it becomes a field the writer's thread owns)."""
    blk = _blk(comp)
    acts = _acts(blk)
    chans = [e.name for e in comp.api_endpoints]
    st = _state(blk)
    parent = list(range(len(acts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner: Dict[str, int] = {}
    for i, a in enumerate(acts):
        rs = {r for r in resources(a, st, chans) if r.startswith("ch:")}
        rs |= {"st:" + w for w in _writes(a, st)}
        for r in rs:
            if r in owner:
                parent[find(i)] = find(owner[r])
            else:
                owner[r] = i
    groups: Dict[int, List[str]] = {}
    for i, a in enumerate(acts):
        groups.setdefault(find(i), []).append(a.pragmas["fw_action"])
    return list(groups.values())


def threads(comp: DataTypeComponent, spec: str = "", opts=None) -> DataTypeComponent:
    """*comp* (not modified) as one component with one ``run_s<i>`` task per
    action group (spec as :func:`split`, default :func:`thread_streams`).
    State used by more than one group must be written by one group only; it
    becomes a component field (the writer's thread registers it, the others
    read the register, as the actions of one engine read the value before
    this cycle's writes). Each group goes through ``guarded_to_task``."""
    from .guarded_to_task import guarded_to_task, _map as _gmap
    blk = _blk(comp)
    st = _state(blk)
    chans = [e.name for e in comp.api_endpoints]
    acts = {a.pragmas["fw_action"]: a for a in _acts(blk)}
    want = parse_streams(spec) if spec else thread_streams(comp)
    if sorted(n for g in want for n in g) != sorted(acts):
        raise SplitError(f"{comp.name}: streams {spec!r} must name each action once: {sorted(acts)}")
    grp = {n: k for k, g in enumerate(want) for n in g}
    users: Dict[str, set] = {}
    writers: Dict[str, set] = {}
    for n, a in acts.items():
        for r in resources(a, st, chans):
            users.setdefault(r, set()).add(grp[n])
        for w in _writes(a, st):
            writers.setdefault(w, set()).add(grp[n])
    for r, ks in users.items():
        if len(ks) > 1 and r.startswith("ch:"):
            raise SplitError(f"{comp.name}: channel {r[3:]} is used by more than one thread")
    shared = sorted(r[3:] for r, ks in users.items() if r.startswith("st:") and len(ks) > 1)
    for s in shared:
        if len(writers.get(s, ())) > 1:
            raise SplitError(f"{comp.name}: state {s} is written by more than one thread")
    c = copy.deepcopy(comp)
    b = _blk(c)
    idx: Dict[str, int] = {}
    body = []
    for s in b.body:
        if isinstance(s, ir.StmtAnnAssign) and s.target.name in shared:
            n = s.target.name
            idx[n] = len(c.fields)
            dt = s.ir_type if isinstance(s.ir_type, ir.DataType) else None
            if dt is None:
                raise SplitError(f"{comp.name}: state {n}: no type to make it a field")
            c.fields.append(ir.Field(name=n, datatype=copy.deepcopy(dt),
                                     initial_value=copy.deepcopy(s.value)))
        else:
            body.append(s)

    def to_field(y):
        if isinstance(y, ir.ExprRefLocal) and y.name in idx:
            return ir.ExprRefField(base=ir.TypeExprRefSelf(), index=idx[y.name])
        return None
    b.body = _gmap(body, to_field)
    b.reset_body = _gmap(list(b.reset_body or []), to_field)
    # the reset statements of a shared field go with its writer's thread
    names = ",".join(f"{c.name}_t{i}" for i in range(len(want)))
    parts = split(c, "|".join(",".join(g) for g in want), names.split(","))
    nf = len(c.fields)
    tasks = []
    for i, p in enumerate(parts):
        if shared:
            rb = []
            for s in _blk(p).reset_body or []:
                ts = getattr(s, "targets", None) or [getattr(s, "target", None)]
                fs = {t.index for t in ts if isinstance(t, ir.ExprRefField)} | \
                     {getattr(t, "value", None).index for t in ts
                      if isinstance(getattr(t, "value", None), ir.ExprRefField)}
                own = {idx[n] for n in shared if i in writers.get(n, ())}
                if fs and not (fs & own):
                    continue
                rb.append(s)
            _blk(p).reset_body = rb
        p.name = c.name
        guarded_to_task(p, opts=opts)
        if len(p.fields) != nf:
            raise SplitError(f"{comp.name}: thread {i}: its moves added fields")
        for t in p.proc_blocks:
            if t.kind == ir.ProcKind.TASK and t.name == "run":
                t.name = t.func = f"run_s{i}"
                tasks.append(t)
    c.proc_blocks = [x for x in c.proc_blocks if x is not b] + tasks
    return c
