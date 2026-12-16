"""Handshake classifier: which channels need valid, ready, or neither.

The proc IR has no channel object: ``from_core`` builds one process per
component and tags the vars that serve each endpoint with
``attrs["fw_fact_endpoint"] = (name, "get"|"put", "pin"|"queue", role)``.
So each *side* of a channel is read from one component's design
(:func:`side_facts`), and the two sides are joined by the parent's binding
(:func:`channel_graph`).

Per side, the evidence is:

- the side's ops: call regions ``x.get``/``x.put``/``x.pop``/``x.load``
  (``from_core._atomic``), or, for a depth-0 G-form pop, the ``x_ready``
  net (no region; the pop's guard is the net's value);
- the guard of each op: what the enclosing ``If`` conditions read, back
  through the iteration's own assignments (``pass_f = has & room``);
- wait loops: a loop with an edge whose condition reads this endpoint's
  vars (a blocking get/put waiting for valid / its queue);
- other waits: wait loops on other endpoints, loops of variable trip,
  and edges beyond the one an iteration takes.

A channel's **valid** is static when the producer offers an item in every
cycle (its op's guard reads only its own room/ready, or the flow of channels
that are static themselves, and nothing else holds it); its **ready** is
static when the consumer likewise takes in every cycle an item is offered.
The labels (a greatest fixpoint over the graph, so a chain of static
channels stays static):

- ``scheduled``: both static; the handshake is a constant (a schedule);
- ``valid-only``: ready static, valid not; ready can be tied high;
- ``elastic``: ready needed; full valid/ready (or credits).

Each label carries the reasons that ruled out the stronger ones. Entry
points for other tools (Track B: throughput, deadlock): ``side_facts``,
``classify``, ``channel_graph``, ``Label``.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, Iterable, List, Optional, Set, Tuple

from . import ir as P
from . import term as T

# roles that carry an item, not flow control
_DATA_ROLES = ("data", "qd")


def _is_data_role(role: str) -> bool:
    return role in _DATA_ROLES or (role.startswith("m") and role[1:].isdigit()) \
        or role.startswith("li")


@dc.dataclass
class Op:
    op: str                      # get | put | pop | load | pop0
    guard: Set[str]              # vars the op's path condition reads (resolved)


@dc.dataclass
class SideFacts:
    """One component's view of one endpoint."""
    name: str                    # endpoint name in the component
    dir: str                     # 'get' (consumer side) | 'put' (producer side)
    proto: str = "pin"
    ops: List[Op] = dc.field(default_factory=list)
    waits: int = 0               # wait loops on this endpoint (blocking op)
    # endpoint name -> its dir, for other endpoints the guards read the flow of
    flow_deps: Dict[str, str] = dc.field(default_factory=dict)
    data_deps: Set[str] = dc.field(default_factory=set)   # other vars in guards
    other_waits: Dict[str, str] = dc.field(default_factory=dict)  # endpoint -> dir
    var_loops: int = 0           # waiting loops with a variable trip
    extra_edges: int = 0         # edges per iteration beyond the one allowed
    fixed_loops: List[int] = dc.field(default_factory=list)  # edges per counted loop
    arbitrated: bool = False

    def own_reasons(self) -> List[str]:
        """Why this side's op may not fire in every cycle, apart from the
        flow of other channels (judged in the graph)."""
        who = "consumer" if self.dir == "get" else "producer"
        r: List[str] = []
        if not self.ops:
            r.append(f"{who} {self.name}: no op found")
        if self.data_deps:
            r.append(f"{who} {self.name}: guard reads state/data "
                     f"({', '.join(sorted(self.data_deps)[:4])}"
                     f"{', ...' if len(self.data_deps) > 4 else ''})")
        if self.var_loops:
            r.append(f"{who} {self.name}: {self.var_loops} loop(s) of variable latency")
        if self.extra_edges:
            fx = (f", {'+'.join(map(str, self.fixed_loops))} in counted loop(s)"
                  if self.fixed_loops else "")
            r.append(f"{who} {self.name}: {self.extra_edges} more cycle(s) per item{fx}")
        if self.arbitrated:
            r.append(f"{who} {self.name}: arbitrated")
        return r


# ---------------------------------------------------------------- per side

def _endpoints(d: P.Design) -> Dict[str, Tuple[str, str, str]]:
    """var name -> (endpoint, dir, role)."""
    out = {}
    for v in d.vars:
        ep = v.attrs.get("fw_fact_endpoint")
        if ep is not None:
            out[v.name] = (ep[0], ep[1], ep[3])
    return out


def _main_loop(body: List[P.Stmt]) -> List[P.Stmt]:
    for s in body:
        if isinstance(s, P.Loop) and s.pre is None and s.post is None and s.trip is None:
            return s.body
    return body


def _has_await(stmts: Iterable[P.Stmt]) -> bool:
    for s in stmts:
        if isinstance(s, P.Await):
            return True
        if isinstance(s, (P.Loop, P.Region)) and _has_await(s.body):
            return True
        if isinstance(s, P.If) and (_has_await(s.then) or _has_await(s.orelse)):
            return True
        if isinstance(s, P.Par) and any(_has_await(b) for b in s.branches):
            return True
    return False


def _body_assigns(stmts: Iterable[P.Stmt], path: Set[str],
                  out: Dict[str, Set[str]]) -> Dict[str, Set[str]]:
    """var -> raw leaves its assignments in ``stmts`` read (value and path)."""
    for s in stmts:
        if isinstance(s, P.Assign):
            if not s.nb:
                out.setdefault(s.var.name, set()).update(
                    {v.name for v in T.leaves(s.value)} | path)
        elif isinstance(s, P.If):           # edge updates too: they assign
            c = path | {v.name for v in T.leaves(s.cond)}
            _body_assigns(s.then, c, out)
            _body_assigns(s.orelse, c, out)
        elif isinstance(s, (P.Loop, P.Region)):
            _body_assigns(s.body, path, out)
        elif isinstance(s, P.Par):
            for b in s.branches:
                _body_assigns(b, path, out)
    return out


_TRIP_CAP = 4096


class _NoTrip(Exception):
    pass


def _const_trip(s: P.Loop, consts: Dict[str, T.Term]) -> Optional[int]:
    """Edges one run of loop ``s`` takes when its exit depends only on vars
    with a known constant value on entry (a counted loop: ``i = 0; ...;
    if (i == 15) break; i = i + 1; await``). None if it can't be told."""
    vals = dict(consts)

    def ev(t: Optional[T.Term]) -> Optional[int]:
        if t is None:
            return None
        m = {T.var(n, c.w): c for n, c in vals.items()}
        r = T.substitute(t, m)
        return r.val if r.op == "const" else None

    def kill(stmts):
        for n in _body_assigns(stmts, set(), {}):
            vals.pop(n, None)

    def run(stmts) -> Tuple[int, bool]:      # (edges, broke)
        edges = 0
        for x in stmts:
            if isinstance(x, P.Assign):
                if x.nb:
                    continue
                v = ev(x.value)
                if v is None:
                    vals.pop(x.var.name, None)
                else:
                    vals[x.var.name] = T.const(v, x.var.w)
            elif isinstance(x, P.If):
                if x.update:
                    kill([x])
                    continue
                c = ev(x.cond)
                if c is None:
                    if _has_ctl(x.then) or _has_ctl(x.orelse) \
                            or _has_await(x.then) or _has_await(x.orelse):
                        raise _NoTrip()
                    kill(x.then)
                    kill(x.orelse)
                    continue
                e, b = run(x.then if c else x.orelse)
                edges += e
                if b:
                    return edges, True
            elif isinstance(x, P.Await):
                if x.cond is not None:
                    raise _NoTrip()
                edges += 1
            elif isinstance(x, P.Break):
                return edges, True
            elif isinstance(x, P.Region):
                e, b = run(x.body)
                edges += e
                if b:
                    return edges, True
            else:                            # nested loop, par, continue
                if _has_await([x]) or isinstance(x, P.Continue):
                    raise _NoTrip()
                kill([x])
        return edges, False

    total = 0
    try:
        for _ in range(_TRIP_CAP):
            if s.pre is not None:
                c = ev(s.pre)
                if c is None:
                    return None
                if not c:
                    return total
            e, b = run(s.body)
            total += e
            if b:
                return total
            if s.post is not None:
                c = ev(s.post)
                if c is None:
                    return None
                if not c:
                    return total
            elif s.pre is None and not _has_ctl(s.body):
                return None                  # forever
    except _NoTrip:
        return None
    return None


def _has_ctl(stmts: Iterable[P.Stmt]) -> bool:
    for s in stmts:
        if isinstance(s, (P.Break, P.Continue)):
            return True
        if isinstance(s, P.If) and (_has_ctl(s.then) or _has_ctl(s.orelse)):
            return True
        if isinstance(s, P.Region) and _has_ctl(s.body):
            return True
    return False


def _region_ops(call: str) -> List[Tuple[str, str]]:
    """'x.get' -> [(x, get)]; a join 'g.get -> p.put' -> both."""
    out = []
    for part in call.split("->"):
        part = part.strip()
        if "." in part:
            n, op = part.rsplit(".", 1)
            if op in ("get", "put", "pop", "load"):
                out.append((n, op))
    return out


class _Walk:
    def __init__(self, d: P.Design):
        self.eps = _endpoints(d)
        self.skip = {v.name for v in (d.clock, d.reset) if v is not None}
        # endpoint -> [Op]; endpoint -> wait loops; var loops; bare edges
        self.ops: Dict[str, List[Op]] = {}
        self.waits: Dict[str, int] = {}
        self.var_loops = 0
        self.edges = 0
        self.fixed_loops: List[int] = []     # edges per run of each counted loop
        self.consts: Dict[str, T.Term] = {}  # vars with a known constant value

    def support(self, t: Optional[T.Term], env: Dict[str, Set[str]]) -> Set[str]:
        if t is None:
            return set()
        out: Set[str] = set()
        for v in T.leaves(t):
            out |= env.get(v.name, {v.name})
        return out

    def loop_eps(self, s: P.Loop, env) -> Set[str]:
        """Endpoints the loop's exit reads, also through the vars the body
        assigns that the exit reads (``do await; if (qv & ready) qv = 0;
        while (qv)`` waits on ready)."""
        raw = {v.name for t in (s.pre, s.post) if t is not None for v in T.leaves(t)}
        asg = _body_assigns(s.body, set(), {})
        todo = list(raw)
        while todo:
            n = todo.pop()
            for m in asg.get(n, ()):
                if m not in raw:
                    raw.add(m)
                    todo.append(m)
        sup: Set[str] = set()
        for n in raw:
            sup |= env.get(n, {n})
        return {self.eps[v][0] for v in sup if v in self.eps}

    def kill(self, stmts) -> None:
        for n in _body_assigns(stmts, set(), {}):
            self.consts.pop(n, None)

    def walk(self, stmts: List[P.Stmt], env: Dict[str, Set[str]], path: Set[str],
             in_wait: bool = False) -> None:
        for s in stmts:
            if isinstance(s, P.Assign):
                sup = self.support(s.value, env)
                if not s.nb:
                    env[s.var.name] = sup | (path if path else set())
                    v = T.substitute(s.value, {T.var(n, c.w): c for n, c in self.consts.items()})
                    if v.op == "const" and not path:
                        self.consts[s.var.name] = v
                    else:
                        self.consts.pop(s.var.name, None)
            elif isinstance(s, P.If):
                if s.update:
                    self.kill([s])
                    continue
                c = path | self.support(s.cond, env)
                e1, e2 = dict(env), dict(env)
                self.walk(s.then, e1, c, in_wait)
                self.walk(s.orelse, e2, c, in_wait)
                for k in set(e1) | set(e2):
                    env[k] = e1.get(k, set()) | e2.get(k, set())
                self.kill([s])
            elif isinstance(s, P.Region):
                for n, op in _region_ops(s.call):
                    self.ops.setdefault(n, []).append(Op(op, set(path)))
                self.walk(s.body, env, path, in_wait)
            elif isinstance(s, P.Loop):
                if _has_await(s.body):
                    eps = self.loop_eps(s, env)
                    if eps:
                        for n in eps:
                            self.waits[n] = self.waits.get(n, 0) + 1
                        self.walk(s.body, env, path, True)
                        self.kill([s])
                        continue
                    n = None if path else _const_trip(s, self.consts)
                    if n is not None:
                        # a counted loop: a fixed number of edges per run
                        self.fixed_loops.append(n)
                        if not in_wait:
                            self.edges += n
                        self.walk(s.body, env, path, True)
                        self.kill([s])
                        continue
                    if s.pre is not None or s.post is not None or _has_ctl(s.body):
                        self.var_loops += 1
                self.walk(s.body, env, path, in_wait)
                self.kill([s])
            elif isinstance(s, P.Await):
                if not in_wait and not s.initial:
                    self.edges += 1
            elif isinstance(s, P.Par):
                for b in s.branches:
                    self.walk(b, env, path, in_wait)


def side_facts(d: P.Design, endpoint: str, proc: Optional[P.Proc] = None) -> SideFacts:
    """Facts on ``endpoint`` (a port name as tagged by from_core) of the
    component whose IR is ``d`` (one process: ``proc`` or ``d.procs[0]``)."""
    w = _Walk(d)
    tagged = [(n, e) for n, e in w.eps.items() if e[0] == endpoint]
    if not tagged:
        raise KeyError(f"{d.name}: no vars tagged for endpoint '{endpoint}'")
    dir_ = tagged[0][1][1]
    proto = next(v.attrs["fw_fact_endpoint"][2] for v in d.vars if v.name == tagged[0][0])
    proc = proc or d.procs[0]
    w.walk(_main_loop(proc.body), {}, set())
    sf = SideFacts(endpoint, dir_, proto, ops=list(w.ops.get(endpoint, [])),
                   waits=w.waits.get(endpoint, 0))
    if not sf.ops and dir_ == "get":
        # depth-0 pop: no region; ready is the pop's path as a net
        rdy = next((n for n, e in tagged if e[2] == "ready"), None)
        a = next((a for a in d.assigns if a.var.name == rdy), None) if rdy else None
        if a is not None:
            env: Dict[str, Set[str]] = {}
            sf.ops.append(Op("pop0", w.support(a.value, env)))
    sf.var_loops = w.var_loops
    sf.fixed_loops = list(w.fixed_loops)
    sf.extra_edges = max(0, w.edges - (0 if sf.waits else 1))
    sf.other_waits = {n: _dir_of(w.eps, n) for n in w.waits if n != endpoint}
    sf.arbitrated = any(v.attrs.get("fw_arbitrate") for v in d.vars
                        if w.eps.get(v.name, ("",))[0] == endpoint)
    for op in sf.ops:
        for v in op.guard:
            if v in w.skip:
                continue
            e = w.eps.get(v)
            if e is None or _is_data_role(e[2]):
                sf.data_deps.add(v)
            elif e[0] != endpoint:
                sf.flow_deps[e[0]] = e[1]
    for n, dr in sf.other_waits.items():
        sf.flow_deps.setdefault(n, dr)
    return sf


def _dir_of(eps, name: str) -> str:
    return next(e[1] for e in eps.values() if e[0] == name)


def endpoints_of(d: P.Design) -> List[str]:
    """The endpoints from_core tagged in ``d``, in order."""
    out: List[str] = []
    for n, (ep, _, _) in _endpoints(d).items():
        if ep not in out:
            out.append(ep)
    return out


# ---------------------------------------------------------------- the graph

@dc.dataclass
class Label:
    kind: str                    # scheduled | valid-only | elastic
    reasons: List[str] = dc.field(default_factory=list)
    valid_static: bool = False
    ready_static: bool = False


def _kind(vs: bool, rs: bool) -> str:
    return "scheduled" if vs and rs else "valid-only" if rs else "elastic"


def classify(prod: Optional[SideFacts], cons: Optional[SideFacts]) -> Label:
    """One channel on its own (its sides' flow deps on other channels count
    as not static). ``None``: the side is outside the design."""
    return channel_graph({"c": (("p", prod) if prod else None,
                                ("c", cons) if cons else None)})["c"]


Side = Tuple[str, SideFacts]     # (instance name, facts)


def channel_graph(chans: Dict[str, Tuple[Optional[Side], Optional[Side]]]) -> Dict[str, Label]:
    """``chans``: channel name -> (producer side, consumer side), each
    ``(instance, SideFacts)`` or None (outside the design). Returns a
    :class:`Label` per channel: the greatest fixpoint where a side is static
    iff it has no reasons of its own and every channel whose flow it reads
    is static in the direction it reads (a get endpoint: that channel's
    valid; a put endpoint: its ready)."""
    where: Dict[Tuple[str, str], str] = {}
    for c, (p, q) in chans.items():
        for s in (p, q):
            if s is not None:
                where[(s[0], s[1].name)] = c
    vs = {c: True for c in chans}
    rs = {c: True for c in chans}
    why: Dict[str, Dict[str, List[str]]] = {c: {"v": [], "r": []} for c in chans}

    def own(c, s, key, flag, who):
        if s is None:
            why[c][key] = [f"{who} outside the design"]
            flag[c] = False
            return
        r = s[1].own_reasons()
        if r:
            why[c][key] = r
            flag[c] = False

    for c, (p, q) in chans.items():
        own(c, p, "v", vs, "producer")
        own(c, q, "r", rs, "consumer")
    changed = True
    while changed:
        changed = False
        for c, (p, q) in chans.items():
            for s, key, flag in ((p, "v", vs), (q, "r", rs)):
                if s is None or not flag[c]:
                    continue
                for ep, dr in sorted(s[1].flow_deps.items()):
                    d = where.get((s[0], ep))
                    ok = d is not None and (vs[d] if dr == "get" else rs[d])
                    if not ok:
                        what = "valid" if dr == "get" else "ready"
                        tgt = f"channel {d}" if d else f"{s[0]}.{ep} (unbound)"
                        wait = "waits on" if ep in s[1].other_waits else "guard reads"
                        who = "producer" if key == "v" else "consumer"
                        why[c][key].append(f"{who} {s[1].name}: {wait} {tgt} {what}, not static")
                        flag[c] = False
                        changed = True
                        break
    out = {}
    for c in chans:
        r = ([] if vs[c] else ["valid needed: " + x for x in why[c]["v"]]) + \
            ([] if rs[c] else ["ready needed: " + x for x in why[c]["r"]])
        out[c] = Label(_kind(vs[c], rs[c]), r, vs[c], rs[c])
    return out


# ------------------------------------------------- static islands (9.3c2)

def loop_put_endpoints(d: P.Design, loop: P.Loop) -> List[str]:
    """The put endpoints a ``fw_ii`` loop's last statement (the put's wait)
    serves: endpoints from_core tagged ``put`` among the vars that wait
    reads or writes. Empty when the wait touches no tagged var."""
    from .pipeline import _stmt_vars
    if not loop.body or not isinstance(loop.body[-1], P.Loop):
        return []
    eps = _endpoints(d)
    out: List[str] = []
    for n in sorted(_stmt_vars([loop.body[-1]])):
        e = eps.get(n)
        if e is not None and e[1] == "put" and e[0] not in out:
            out.append(e[0])
    return out


def mark_static(d: P.Design, labels: Dict[str, "Label | bool"],
                stall: Optional[str] = None) -> List[str]:
    """Static-island wrapper: set ``fw_static=1`` on each ``fw_ii`` loop at
    the end of a process body whose put endpoints all have a static ready
    (``labels``: this component's endpoint name -> :class:`Label`, or a bool
    for ready-static; e.g. from :func:`channel_graph` through the parent's
    binding). With ``stall`` (e.g. ``"none"``) also set ``fw_stall`` where
    the loop has none. A loop with no tagged put endpoint, or one missing
    from ``labels``, is left alone. Opt-in: no flow calls this by default.
    Changes the loops in place; returns the names of the procs marked."""
    marked: List[str] = []
    for p in d.procs:
        if not p.body or not isinstance(p.body[-1], P.Loop) or "fw_ii" not in p.body[-1].attrs:
            continue
        loop = p.body[-1]
        puts = loop_put_endpoints(d, loop)
        if not puts:
            continue
        ok = all(ep in labels and (labels[ep].ready_static if isinstance(labels[ep], Label)
                                   else bool(labels[ep])) for ep in puts)
        if not ok:
            continue
        loop.attrs["fw_static"] = 1
        if stall is not None and "fw_stall" not in loop.attrs:
            loop.attrs["fw_stall"] = stall
        marked.append(p.name)
    return marked
