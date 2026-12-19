"""Lower clocked processes to a register-transfer netlist.

Each process becomes a state machine whose states are its awaits. For every
state, one clock cycle is executed symbolically: from the await, through the
code, to the awaits the cycle ends at. Branches, a ``wait`` whose condition
already holds, and loop exits cost no cycle; only clock edges do. The result
per state is, for every var, its value at the end of the cycle, and the next
state, as bit-vector terms.

Writes are then resolved per bit. A bit a process writes back unchanged
simplifies to the register bit itself, so it is not a write: a struct
read-modify-write only writes the fields it changed. Bits that several
processes write go to the highest-priority writer that writes them. Priority
is for timed signal-level code (a bridge over its model); a model's own
processes are one writer per bit in a cycle, and two of them writing the same
bits is an error unless the var carries ``fw_arbitrate`` (see ir.py).

Semantics are those of :mod:`zuspec.synth.proc.ir`. Two choices are made here:

  - a ``wait`` reached a second time in one cycle ends the cycle (it is checked
    again in the next one), so a loop through a wait never becomes a
    combinational loop;
  - a cycle that loops back without passing any await is an error (a loop that
    never waits for the clock).
"""
from __future__ import annotations

import copy
import dataclasses as dc
import os
import math
import sys
from typing import Callable, Dict, List, Optional, Set, Tuple

from . import ir as P
from . import term as T


class LowerError(Exception):
    pass


# ======================================================================= CFG
class Node:
    __slots__ = ("id", "kind", "var", "value", "nb", "cond", "next", "alt", "await_",
                 "label", "loc", "stmt")

    def __init__(self, nid: int, kind: str):
        self.id = nid
        self.kind = kind          # 'assign' | 'branch' | 'await' | 'end' | 'nop'
        self.var: Optional[P.Var] = None
        self.value: Optional[T.Term] = None
        self.nb = False
        self.cond: Optional[T.Term] = None
        self.next: Optional[Node] = None
        self.alt: Optional[Node] = None   # branch: taken when cond is false
        self.await_: Optional[P.Await] = None
        self.label = ""
        self.loc = ""                     # source 'file:line'
        self.stmt = None                  # the IR statement (assign, branch)

    def __repr__(self) -> str:
        return f"<{self.kind}{self.id}>"


class CFG:
    def __init__(self, proc: P.Proc):
        self.nodes: List[Node] = []
        self.awaits: List[Node] = []
        self.initial: Optional[Node] = None
        self.end = self._new("end")
        entry = self._build(proc.body, self.end, None, None)
        # the process body runs once; when it falls off the end it stays done
        self.entry = entry
        if self.initial is None:
            raise LowerError(f"process {proc.name} has no initial await")

    def _new(self, kind: str) -> Node:
        n = Node(len(self.nodes), kind)
        self.nodes.append(n)
        return n

    def _build(self, stmts: List[P.Stmt], succ: Node, brk: Optional[Node],
               cont: Optional[Node]) -> Node:
        cur = succ
        for s in reversed(stmts):
            cur = self._stmt(s, cur, brk, cont)
        return cur

    def _stmt(self, s, succ: Node, brk, cont) -> Node:
        if isinstance(s, P.Assign):
            n = self._new("assign")
            n.var, n.value, n.nb, n.next = s.var, s.value, s.nb, succ
            n.loc, n.stmt = s.loc, s
            return n
        if isinstance(s, P.If):
            n = self._new("branch")
            n.cond = s.cond
            n.loc, n.stmt = s.loc, s
            n.next = self._build(s.then, succ, brk, cont)
            n.alt = self._build(s.orelse, succ, brk, cont)
            return n
        if isinstance(s, P.Await):
            n = self._new("await")
            n.await_ = s
            n.cond = s.cond
            n.next = succ
            n.label = s.label
            n.loc = s.loc
            self.awaits.append(n)
            if s.initial:
                if self.initial is not None:
                    raise LowerError("two initial awaits")
                self.initial = n
            return n
        if isinstance(s, P.Region):
            return self._build(s.body, succ, brk, cont)     # as written
        if isinstance(s, P.Par):
            raise LowerError("a Par reached the CFG unexpanded (proc.par.expand_par)")
        if isinstance(s, P.Loop):
            head = self._new("nop")          # loop head (the pre-test)
            exit_ = succ
            if s.post is not None:
                # do { body } while (post): body first, then test
                test = self._new("branch")
                test.cond = s.post
                test.next = head
                test.alt = exit_
                body = self._build(s.body, test, exit_, test)
                head.next = body
                if s.pre is not None:
                    pre = self._new("branch")
                    pre.cond = s.pre
                    pre.next = body
                    pre.alt = exit_
                    head.next = pre
                return head
            body = self._build(s.body, head, exit_, head)
            if s.pre is not None:
                pre = self._new("branch")
                pre.cond = s.pre
                pre.next = body
                pre.alt = exit_
                head.next = pre
            else:
                head.next = body
            return head
        if isinstance(s, P.Break):
            if brk is None:
                raise LowerError("break outside a loop")
            n = self._new("nop")
            n.next = brk
            return n
        if isinstance(s, P.Continue):
            if cont is None:
                raise LowerError("continue outside a loop")
            n = self._new("nop")
            n.next = cont
            return n
        raise LowerError(f"unknown statement {s!r}")


# ================================================================ symbolic
@dc.dataclass
class Env:
    """Values at a program point within one cycle."""
    cur: Dict[P.Var, T.Term]                       # blocking-visible value
    nbw: Dict[P.Var, Tuple[T.Term, T.Term]]        # var -> (written, value)
    # value at the cycle's start, where the state it started in fixes it
    # (_state_consts); a var not here starts at its register
    known: Dict[P.Var, T.Term] = dc.field(default_factory=dict)


@dc.dataclass
class Leaf:
    cond: T.Term
    next: Node                                     # the await the cycle ends at
    env: Env


class CycleExec:
    """Symbolic execution of one cycle from one state."""

    def __init__(self, cfg: CFG, qref: Dict[P.Var, T.Term], proc_name: str,
                 dead: Optional[Dict[P.Var, T.Term]] = None, trace=None):
        self.cfg = cfg
        # with a dict: each value an assignment computes, and each branch
        # condition, -> the IR statements that compute it (Netlist.trace)
        self.trace = trace
        self.q = qref                              # var -> its register/net term
        self.proc_name = proc_name
        # private vars with no value across a clock edge: read before written
        # in a cycle they are don't-care (0), so they never need a register
        self.dead = dead or {}

    def rd(self, v: P.Var) -> T.Term:
        return self.dead.get(v, self.q[v])

    def run(self, start: Node) -> List[Leaf]:
        return self.run_multi([(start, T.ONE)])

    def run_multi(self, starts: List[Tuple[Node, T.Term]],
                  known: Optional[Dict[int, Dict[P.Var, T.Term]]] = None) -> List[Leaf]:
        """One cycle from several states at once, each guarded by its state
        condition. Paths from different states that reach the same program
        point merge there, so code after a join (the rest of a subroutine
        called from several states, a common tail) is evaluated once over
        muxed values instead of once per state. *known*: per state (await
        id), vars whose start value that state fixes (Env.known)."""
        known = known or {}
        leaves: List[Leaf] = []
        pending: Dict[tuple, List[Tuple[T.Term, Env]]] = {}
        order: List[tuple] = []
        graph_nodes: Dict[tuple, Node] = {}
        first = []
        for start, at in starts:
            if start.kind != "await":
                raise LowerError("a state must be an await")
            env0 = Env(cur={}, nbw={}, known=known.get(start.id, {}))
            if start.cond is None:
                first.append((start.next, frozenset(), at, env0))
            else:
                c = self._eval(start.cond, env0)
                leaves.append(Leaf(T.and_(at, T.not_(c)), start, env0))
                first.append((start.next, frozenset([start.id]), T.and_(at, c), env0))
        keys = []
        for node, passed, c, env0 in first:
            key = self._key(node, passed)
            keys.append((key, node))
            self._add(pending, order, graph_nodes, key, node, c, env0)
        # topological processing of the (node, passed) DAG
        for key in self._toposort(keys):
            contribs = pending.get(key)
            if not contribs:
                continue
            node = graph_nodes[key]
            c, env = self._merge(contribs)
            if c.is_const and not c.val:
                continue
            self._step(node, key[1], c, env, leaves, pending, order, graph_nodes)
        return leaves

    def _key(self, node: Node, passed: frozenset) -> tuple:
        """The DAG key of a program point. Of the waits already passed this
        cycle only those that can still be reached matter (reaching one again
        ends the cycle); dropping the others lets paths from different states
        merge."""
        if passed:
            passed = passed & self._reach()[node.id]
        return (node.id, passed)

    def _reach(self) -> Dict[int, frozenset]:
        """Per node: the conditional waits reachable from it within a cycle
        (not through a clock edge, which always ends the cycle)."""
        r = self.cfg.__dict__.get("_cond_reach")
        if r is not None:
            return r
        nodes = self.cfg.nodes
        reach: Dict[int, Set[int]] = {n.id: set() for n in nodes}
        changed = True
        while changed:
            changed = False
            for n in reversed(nodes):
                if n.kind == "end" or (n.kind == "await" and n.cond is None):
                    continue
                cur = reach[n.id]
                new = set(cur)
                if n.kind == "await":
                    new.add(n.id)
                for x in (n.next, n.alt):
                    if x is not None:
                        new |= reach[x.id]
                if len(new) != len(cur):
                    reach[n.id] = new
                    changed = True
        r = {k: frozenset(v) for k, v in reach.items()}
        self.cfg.__dict__["_cond_reach"] = r
        return r

    # -- DAG order -------------------------------------------------------
    def _succ(self, node: Node, passed: frozenset):
        """Successor (node, passed) keys within the cycle."""
        k = node.kind
        if k == "assign" or k == "nop":
            return [self._key(node.next, passed)]
        if k == "branch":
            return [self._key(node.next, passed), self._key(node.alt, passed)]
        if k == "await":
            if node.cond is None or node.id in passed:
                return []
            return [self._key(node.next, passed | {node.id})]
        return []

    def _toposort(self, first: List[Tuple[tuple, Node]]) -> List[tuple]:
        order: List[tuple] = []
        state: Dict[tuple, int] = {}       # 1 = on stack, 2 = done
        byid = {n.id: n for n in self.cfg.nodes}

        def visit(key):
            st = state.get(key)
            if st == 2:
                return
            if st == 1:
                node = byid[key[0]]
                raise LowerError(f"process {self.proc_name}: a loop that never waits "
                                 f"for the clock (through node {node.id} {node.label})")
            state[key] = 1
            for kk in self._succ(byid[key[0]], key[1]):
                visit(kk)
            state[key] = 2
            order.append(key)

        import sys
        old = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old, 100000))
        try:
            for key, _node in first:
                visit(key)
        finally:
            sys.setrecursionlimit(old)
        order.reverse()
        return order

    def _add(self, pending, order, graph_nodes, key, node, c, env) -> None:
        if c.is_const and not c.val:
            return
        graph_nodes[key] = node
        pending.setdefault(key, []).append((c, env))

    # -- one node --------------------------------------------------------
    def _step(self, node: Node, passed, c, env: Env, leaves, pending, order,
              graph_nodes) -> None:
        k = node.kind

        def go(nx: Node, cond: T.Term, e: Env, p=passed):
            self._add(pending, order, graph_nodes, self._key(nx, p), nx, cond, e)
        if k == "nop":
            go(node.next, c, env)
        elif k == "assign":
            val = self._eval(node.value, env)
            if self.trace is not None and node.stmt is not None:
                self.trace.setdefault(val, []).append(node.stmt)
            if node.nb:
                nbw = dict(env.nbw)
                nbw[node.var] = (T.ONE, val)
                env2 = Env(cur=env.cur, nbw=nbw, known=env.known)
            else:
                cur = dict(env.cur)
                cur[node.var] = val
                env2 = Env(cur=cur, nbw=env.nbw, known=env.known)
            go(node.next, c, env2)
        elif k == "branch":
            b = T.bool_(self._eval(node.cond, env))
            if self.trace is not None and node.stmt is not None:
                self.trace.setdefault(b, []).append(node.stmt)
            go(node.next, T.and_(c, b), env)
            go(node.alt, T.and_(c, T.not_(b)), env)
        elif k == "await":
            if node.cond is None or node.id in passed:
                leaves.append(Leaf(c, node, env))
                return
            w = T.bool_(self._eval(node.cond, env))
            leaves.append(Leaf(T.and_(c, T.not_(w)), node, env))
            go(node.next, T.and_(c, w), env, passed | {node.id})
        elif k == "end":
            leaves.append(Leaf(c, node, env))
        else:
            raise LowerError(f"bad node {k}")

    # -- values ----------------------------------------------------------
    def _eval(self, t: T.Term, env: Env) -> T.Term:
        """A term over vars, with each var replaced by its current value."""
        m: Dict[T.Term, T.Term] = {}
        for v, d0 in self.dead.items():
            m[self.q[v]] = d0
        for v, val in env.known.items():
            m[self.q[v]] = val
        for v, val in env.cur.items():
            m[self.q[v]] = val
        if not m:
            return t
        return T.substitute(t, m)

    def _merge(self, contribs: List[Tuple[T.Term, Env]]) -> Tuple[T.Term, Env]:
        if len(contribs) == 1:
            return contribs[0]
        conds = [c for c, _ in contribs]
        cond = T.or_(*conds)
        keys_cur: Set[P.Var] = set()
        keys_nb: Set[P.Var] = set()
        for _, e in contribs:
            keys_cur.update(e.cur)
            keys_nb.update(e.nbw)
        cur: Dict[P.Var, T.Term] = {}
        for v in keys_cur:
            vals = [(c, e.cur.get(v, e.known.get(v, self.rd(v)))) for c, e in contribs]
            cur[v] = _select(vals)
        # a start value stays known where every path agrees on it
        k0 = contribs[0][1].known
        known = {v: t for v, t in k0.items()
                 if all(e.known.get(v) is t for _, e in contribs[1:])}
        nbw: Dict[P.Var, Tuple[T.Term, T.Term]] = {}
        for v in keys_nb:
            ws = [(c, e.nbw.get(v, (T.ZERO, self.rd(v)))) for c, e in contribs]
            we = _select([(c, w[0]) for c, w in ws])
            val = _select([(c, w[1]) for c, w in ws])
            nbw[v] = (we, val)
        return cond, Env(cur=cur, nbw=nbw, known=known)


def _select(vals: List[Tuple[T.Term, T.Term]]) -> T.Term:
    """ite chain over disjoint conditions; the last value is the default.

    The select is only used where one of the conditions holds, so conjuncts
    common to all of them (the condition of the code around the branch that
    split them) are dropped from each."""
    if _DROP_COMMON[0] and len(vals) > 1:
        live = [c for c, _ in vals if not (c.is_const and not c.val)]
        if len(live) > 1:
            common = frozenset.intersection(*[T.conjuncts(c) for c in live])
            if common:
                vals = [(c if c.is_const else T.and_(*(T.conjuncts(c) - common)), v)
                        for c, v in vals]
    if _GROUP[0]:
        return _select_grouped(vals)
    out = vals[-1][1]
    for c, v in reversed(vals[:-1]):
        out = T.ite(c, v, out)
    return out


# set by set_flags; the defaults are LowerOptions()'s
_GROUP = [True]
_DROP_COMMON = [False]


def _select_grouped(vals: List[Tuple[T.Term, T.Term]]) -> T.Term:
    """The same select with the arms grouped by value: one OR of conditions
    per distinct value, and the value with the most arms (usually "keeps its
    value") is the default, so it needs no condition at all. Correct because
    the conditions are disjoint and the select is only used where one of them
    holds."""
    conds: Dict[T.Term, List[T.Term]] = {}
    for c, v in vals:
        if c.is_const and not c.val:
            continue
        conds.setdefault(v, []).append(c)
    if not conds:
        return vals[-1][1]
    if len(conds) == 1:
        return next(iter(conds))
    groups = list(conds.items())
    # default: the group with the most arms; ties go to the later one (the
    # old default)
    di = max(range(len(groups)), key=lambda i: (len(groups[i][1]), i))
    dv = groups[di][0]
    out = dv
    if _GROUP[0] == "or":
        for i in reversed(range(len(groups))):
            if i != di:
                out = T.ite(T.or_(*groups[i][1]), groups[i][0], out)
        return out
    # the other arms stay as they were, in order (no OR of conditions)
    for c, v in reversed(vals):
        if v is not dv and not (c.is_const and not c.val):
            out = T.ite(c, v, out)
    return out


# ================================================================ netlist
@dc.dataclass
class Reg:
    name: str
    w: int
    init: int
    next: T.Term
    origin: str = ""
    # its reset value is never read (LowerOptions.noreset_unread): the
    # emitter gives it no reset; analyses model it as unreset
    noreset: bool = False


@dc.dataclass
class Mem:
    """A var bound to a memory (``LowerOptions.memories``): ``n`` elements of
    ``ew`` bits. Terms read it as ``aread(var(name), i)``. One write port, the
    wires named ``we``, ``wa`` and ``wd``: at a clock edge out of reset, with
    ``we`` set, element ``wa`` takes ``wd`` (an element number out of range
    writes nothing). A memory has no reset; ``init`` (the var's reset value)
    is its content for simulation only."""
    name: str
    ew: int
    n: int
    init: int
    we: str
    wa: str
    wd: str
    writer: str = ""                   # the process that writes it
    origin: str = ""


@dc.dataclass
class ProcInfo:
    """What the lowering decided for one clocked process (for structured
    emission, :mod:`zuspec.synth.proc.structured`)."""
    proc: P.Proc
    cfg: CFG
    states: List[Node]                 # reachable awaits; index = state number
    state_var: Optional[str]           # None: one state, no state register
    state_w: int
    codes: List[int]                   # per state: its code in state_var
    onehot: bool
    dead: Dict[P.Var, T.Term]          # private vars with no register
    qref: Dict[P.Var, T.Term]
    # per state (await id): vars whose value the state fixes (_state_consts)
    known: Dict[int, Dict[P.Var, T.Term]] = dc.field(default_factory=dict)


@dc.dataclass
class Fsm:
    """The optimization IR's record of one clocked process's FSM (fw-hdl
    ``docs/design/opt-ir.md`` §1): its state register (None: one state),
    the code of each state and each state's label (``'<proc>@<source>'``)."""
    proc: str
    state_reg: Optional[str]
    w: int
    codes: List[int]
    labels: List[str]
    encoding: str                      # binary | onehot | factored | none


@dc.dataclass
class Endpoint:
    """A get or put port endpoint (opt-ir.md §1): its protocol (``pin``:
    ready/valid pins; ``queue``: a depth-1 queue on a crossing) and the
    netlist names that carry each role (valid, ready, data, and for a queue
    qv, qd, w)."""
    name: str
    dir: str                           # get | put
    protocol: str                      # pin | queue
    vars: Dict[str, str] = dc.field(default_factory=dict)


@dc.dataclass
class Fact:
    """An annotation (opt-ir.md §5): a claim about ``key`` (a register or
    wire name, an endpoint name, or an FSM's process name), made by the
    front end (``assumed``) or proved by a checker. Kinds and payloads:
    ``range`` (lo, hi, step) on a register; ``width`` (declared width,
    signed) on a register; ``protocol`` (dir, protocol) on an endpoint;
    ``observe`` [(proc, state number)] on a wire; ``codes`` [code per
    state] on a state register. Facts change nothing by themselves."""
    kind: str
    key: str
    payload: object
    source: str = ""
    status: str = "assumed"            # assumed | bounded | proved


@dc.dataclass
class Netlist:
    name: str
    inputs: List[Tuple[str, int]]
    outputs: List[Tuple[str, T.Term]]
    regs: List[Reg]
    wires: List[Tuple[str, T.Term]]
    instances: List[P.Instance]
    clock: str
    reset: Optional[str]
    report: List[str] = dc.field(default_factory=list)
    # every register the lowering made: name -> (width, reset value)
    reg_shapes: Dict[str, Tuple[int, int]] = dc.field(default_factory=dict)
    procs: List[ProcInfo] = dc.field(default_factory=list)
    # before seqcorr: (register -> next, observable roots); see optimize
    var_view: Optional[tuple] = None
    # register var -> the processes that write it, highest priority first
    writers: Dict[str, List[str]] = dc.field(default_factory=dict)
    nets: List[Tuple[str, int]] = dc.field(default_factory=list)   # driven by instances
    # registers the optimizer replaced: name -> full-width value over the
    # surviving signals (bits it kept are slices of the register itself);
    # see register_values
    subst: Dict[str, T.Term] = dc.field(default_factory=dict)
    # register var -> what a cycle reads for it at its start, where some bits
    # are constant (or don't-care) wherever an edge carries them; such bits
    # have no flop whatever the optimizer finds about them (_dead_private)
    read_subst: Dict[str, T.Term] = dc.field(default_factory=dict)
    # obsmerge: the register bits merged while live (obsmerge.Merge)
    merges: list = dc.field(default_factory=list)
    # LowerOptions.trace: term -> the IR statements that compute it (an
    # assignment's value, a branch's condition), kept through the optimizer's
    # substitutions
    trace: Optional[Dict[T.Term, list]] = None
    # vars bound to memories (their write ports are wires of this netlist)
    mems: List[Mem] = dc.field(default_factory=list)
    # the optimization IR's tables (opt-ir.md): process FSMs, port endpoints
    # and facts; no pass reads them yet, every pass keeps them naming live
    # signals (prune_tables, prune_facts after each pass; check_tables)
    fsms: List[Fsm] = dc.field(default_factory=list)
    ports: List[Endpoint] = dc.field(default_factory=list)
    facts: List[Fact] = dc.field(default_factory=list)
    # the LowerOptions lower() made it with (optimize's default switches)
    lopts: Optional["LowerOptions"] = None

    def facts_of(self, key: str, kind: Optional[str] = None) -> List[Fact]:
        return [f for f in self.facts if f.key == key and (kind is None or f.kind == kind)]

    def prune_facts(self) -> None:
        """Drop the facts whose key a pass removed or changed (opt-ir.md
        §5.1: the default is drop): registers replaced or gone, bits
        obsmerge merged, wires and endpoints no longer present."""
        live = self._fact_keys()
        self.facts = [f for f in self.facts if f.key in live.get(f.kind, ())]

    def _fact_keys(self) -> Dict[str, Set[str]]:
        """Fact kind -> the keys a fact of that kind may still have."""
        merged = {m.reg for m in self.merges}
        regs = {r.name for r in self.regs} - set(self.subst) - merged
        wires = {n for n, _ in self.wires} | {n for n, _ in self.outputs}
        return {"range": regs, "width": regs, "codes": regs, "observe": wires,
                "protocol": {e.name for e in self.ports}}

    def _live_names(self) -> Set[str]:
        return ({n for n, _ in self.inputs} | {n for n, _ in self.outputs}
                | {n for n, _ in self.wires} | {n for n, _ in self.nets}
                | {r.name for r in self.regs})

    def _follow(self, name: str, live: Set[str]) -> Optional[str]:
        """*name* if still in the netlist, else the signal it was replaced
        by when that is a plain live var, else None."""
        if name in live:
            return name
        v = self.subst.get(name)
        if v is not None and v.op == "var" and v.name in live:
            return v.name
        return None

    def prune_tables(self) -> None:
        """Keep the FSM and endpoint tables naming live signals (opt-ir.md
        §1): a state register or endpoint var a pass removed is remapped to
        the register that replaced it (a plain var), else dropped (a state
        register replaced by a constant or an expression: ``None``)."""
        live = self._live_names()
        for f in self.fsms:
            if f.state_reg is not None:
                f.state_reg = self._follow(f.state_reg, live)
        for e in self.ports:
            vs = {role: self._follow(n, live) for role, n in e.vars.items()}
            e.vars = {role: n for role, n in vs.items() if n is not None}

    def check_tables(self) -> List[str]:
        """What in the FSM, endpoint and fact tables names something not in
        the netlist (empty: the tables are valid)."""
        live = self._live_names()
        bad = [f"fsm {f.proc}: state_reg {f.state_reg}" for f in self.fsms
               if f.state_reg is not None and f.state_reg not in live]
        bad += [f"endpoint {e.name}: {role}={n}" for e in self.ports
                for role, n in e.vars.items() if n not in live]
        keys = self._fact_keys()
        bad += [f"fact {f.kind} {f.key}" for f in self.facts
                if f.key not in keys.get(f.kind, ())]
        return bad

    def record_subst(self, m: Dict[T.Term, T.Term]) -> None:
        """Note a substitution of register vars (var term -> value)."""
        memo: Dict[T.Term, T.Term] = {}
        self.subst = {n: T.substitute(v, m, memo) for n, v in self.subst.items()}
        for q, v in m.items():
            if q.op == "var" and q.name not in self.subst:
                self.subst[q.name] = v

    def _needed_by_source(self) -> Optional[Dict[str, int]]:
        """With a var_view: the register bits observable when only register
        substitutions are applied (code in the source's structure)."""
        if self.var_view is None:
            return None
        from ..opt.passes import _needed
        nexts, roots = self.var_view
        m = {T.var(n, self.reg_shapes[n][0]): v for n, v in self.subst.items()}
        memo: Dict[T.Term, T.Term] = {}
        nexts = {n: T.substitute(t, m, memo) for n, t in nexts.items() if n not in self.subst
                 or any(T.slice_(self.subst[n], b, 1) is T.slice_(T.var(n, t.w), b, 1)
                        for b in range(t.w))}
        return _needed(nexts, [T.substitute(t, m, memo) for t in roots])

    def next_by_source(self, name: str) -> Optional[T.Term]:
        """A register's next value in the var_view (registers substituted)."""
        if self.var_view is None or name not in self.var_view[0]:
            return None
        m = {T.var(n, self.reg_shapes[n][0]): v for n, v in self.subst.items()}
        return T.substitute(self.var_view[0][name], m)

    def register_values(self) -> Dict[str, T.Term]:
        """After optimize: for every register var the lowering made, what it
        is now. A bit that is still a flop is a slice of the var itself; a bit
        the optimizer replaced is its replacement; a bit that is constant or
        that nothing observable reads is its reset value. Only vars with at
        least one bit that is not a flop are listed."""
        from ..opt.passes import _is_const_reg
        live = {r.name: r for r in self.regs if not _is_const_reg(r)}
        need = self._needed_by_source()
        # a bit is a flop when it is not replaced and (with a var_view) the
        # code in the source's structure observes it, (without) the flat
        # netlist still has it
        out: Dict[str, T.Term] = {}
        for name, (w, init) in self.reg_shapes.items():
            q = T.var(name, w)
            val = self.subst.get(name, q)
            r = live.get(name)
            bits = []
            changed = False
            rs = self.read_subst.get(name)
            for b in range(w):
                vb = T.slice_(val, b, 1)
                if rs is not None and T.slice_(rs, b, 1).is_const:
                    vb = T.slice_(rs, b, 1)
                    changed = True
                elif vb is T.slice_(q, b, 1):
                    if need is not None:
                        dead = not (need.get(name, 0) >> b) & 1
                    else:
                        nb = T.slice_(r.next, b, 1) if r is not None else None
                        dead = r is None or (nb.is_const and nb.val == (init >> b) & 1)
                    if dead:
                        vb = T.const((init >> b) & 1, 1)
                        changed = True
                else:
                    changed = True
                bits.append(vb)
            if changed:
                out[name] = T.concat(*reversed(bits))
        return out


@dc.dataclass
class LowerOptions:
    encoding: str = "binary"         # 'binary' | 'onehot' | 'factored'
    # execute all states of a process in one pass, merging paths from
    # different states where they join (see CycleExec.run_multi)
    share_joins: bool = True
    # selects grouped by value (see _select_grouped)
    group_selects: object = True     # False | True (drop default arms) | "or"
    # selects drop conjuncts common to all their conditions (see _select)
    drop_common: bool = False
    # 1-bit ORs of conjunctions simplified where paths rejoin (term.or_)
    simplify_or: bool = False
    # netlist optimizer: register correspondence (see _reg_corr)
    reg_corr: bool = True
    # netlist optimizer: sequential redundancy by SAT induction over the
    # whole netlist (seqcorr.optimize): False | "flops" | "all"
    seqcorr: object = "all"
    # netlist optimizer, the tight view (synthesis-plan §0.8): register bits
    # merged into what they equal while they are live (obsmerge.optimize)
    obsmerge: bool = False
    # SAT backend of seqcorr/obsmerge (zuspec.synth.solve.cnf.BACKENDS);
    # None: $ZS_SAT_SOLVER, else cnf.DEFAULT_BACKEND
    sat_solver: Optional[str] = None
    # check each optimizer pass's output equivalent to its input
    # (equiv.run_checked; also $ZSP_VERIFY_PASSES=1): slow, for debugging
    verify_passes: bool = False
    # optimize()'s time budget in seconds (None: none); at the budget it
    # stops after the pass it is in and keeps that netlist (proc.budget)
    opt_budget_s: Optional[float] = None
    # run only the first N pass applications of each optimize() call (None:
    # all; also $ZSP_PASS_LIMIT=N): for bisecting a bad pass (proc.budget)
    pass_limit: Optional[int] = None
    # append one JSON line per pass application (name, time, sizes before
    # and after) to this file (also $ZSP_PASS_LOG; equiv.run_checked)
    pass_log: Optional[str] = None
    # record where terms come from (Netlist.trace): for an engine that maps a
    # timing path back to statements
    trace: bool = False
    # storage binding: vars (by name) to bind to a memory, where they qualify
    # (_bind_arrays). The front end keeps their element accesses word-level
    memories: tuple = ()
    # registers a process alone writes are read as constants in the states
    # that fix their value (_state_consts)
    state_consts: bool = True
    # a private register holds at an await where its value is never read,
    # whatever the cycle into it computed (_dead_private's ``free``): an
    # enable rather than a select of a value no one uses
    hold_free: bool = True
    # a private register no cycle out of the reset state reads before writing
    # has no reset (Reg.noreset; fix 4e, run_lower passes it)
    noreset_unread: bool = False
    # the code right after a process's initial await, up to the first
    # statement that is not a blocking assignment of a register's reset value,
    # is dropped (it changes nothing: the state reset leaves every register
    # at its reset value), and the initial state's registers are not read as
    # their reset constants: a process ``<reset values>; forever {..; tick}``
    # then computes the same in its first cycle as in the loop's, rather than
    # being a state of its own whose reads are ``state ? r : init``
    # (_skip_reset_prefix; from_core fix 9a)
    reset_prefix: bool = False
    # FIFO data slots (from_core's ``<port>_m<i>``, origin "...: FIFO entry
    # <i>") have no reset (Reg.noreset): their FIFO's valid/pointers keep
    # theirs, so an empty slot's value is never used (from_core fix 10c)
    noreset_slots: bool = False
    # ``a - sel(.., a, ..)`` becomes ``sel(.., a - x, .., 0, ..)``: the
    # subtract no longer follows the compares that select its subtrahend
    # (proc.subsel; from_core fix 10s)
    sub_select: bool = False
    # ``a + sel(x, y)`` becomes ``sel(a + x, a + y)`` (proc.subsel;
    # from_core fix 11a)
    add_select: bool = False
    # a down counter ``r <= r - 1`` gets a ``chunk == 0`` flag register per
    # 4-bit chunk; the decrement borrows and ``r == 0`` read the flags
    # (proc.chunkcnt; from_core fix 13c)
    chunk_counters: bool = False
    # ``x + y`` / ``x - y`` / ``x < y`` with ``y`` bounded below 2^k by a
    # range analysis: k-bit add/compare plus a +-1 / zero test on the high
    # part (proc.rangesplit; from_core fix 13a)
    range_split: bool = False
    # after range_split: a register whose high part is decremented (the borrow
    # of a split ``r - y``) gets ``== 0`` flags for its low part and each 4-bit
    # high chunk (proc.chunkcnt split mode; from_core fix 13s)
    chunk_split: bool = False
    # a counter compared with zero gets one registered ``r != 0`` flag
    # ``r_nz``; ``r == 0`` / ``|r`` read it (proc.chunkcnt.nz_flags; from_core
    # fix 16c; runs before range_split)
    nz_flag: bool = False
    # 17a: the component's name; its count-relation declarations
    # (proc.countrel_decl.DECLS) are applied, each only if proved, before
    # the counter passes (from_core fix 17a; fw-hdl-gpform 17.2b)
    count_rel: Optional[str] = None
    count_rel_sby: Optional[str] = None   # dir for the sby fallback proof
    count_rel_bounded: Optional[int] = None   # bounded check only (exploration)
    # G-form retiming moves, applied by passes.guarded_to_task when the
    # front end maps a G-form module (14.0; were module globals in
    # passes.precompute): "comp.action,.." specs of the actions to
    # precompute (13.3a) and to give a complement counter (13.3b)
    precompute: str = ""
    # 17b: before precompute, a precomputed action's (b + c - 1) >> S of a min-function
    # local b becomes the min of shifted terms (passes.beatlen; proved per rewrite)
    beat_len: bool = False
    complement: str = ""


def _slot_noreset(opts: "LowerOptions", v) -> bool:
    """LowerOptions.noreset_slots: ``v`` is a FIFO data slot."""
    return opts.noreset_slots and ": FIFO entry " in (getattr(v, "origin", "") or "")


def _skip_reset_prefix(cfg: "CFG", report: List[str], name: str) -> None:
    """LowerOptions.reset_prefix: drop the blocking assignments of a
    register's reset value in the code the initial await runs into (up to
    the next await, not inside a loop) when no earlier node on any path from
    the initial await writes that register: the state reset left it there."""
    ini = cfg.initial

    def succs(nd):
        return [x for x in (nd.next, nd.alt) if x is not None] if nd.kind != "end" else []

    def reaches(src, dst) -> bool:
        seen, work = set(), list(succs(src))
        while work:
            x = work.pop()
            if x is dst:
                return True
            if x.id not in seen:
                seen.add(x.id)
                work.extend(succs(x))
        return False
    if reaches(ini, ini):
        return                      # re-entered: not only at reset
    # the region: nodes the initial await runs into before an await, off cycles
    region, work = {}, [ini.next]
    while work:
        x = work.pop()
        if x is None or x.id in region or x.kind in ("await", "end") or reaches(x, x):
            continue
        region[x.id] = x
        work.extend(succs(x))
    preds: Dict[int, List[Node]] = {i: [] for i in region}
    for x in [ini] + list(region.values()):
        for y in (x.next, x.alt) if x is not ini else (x.next,):
            if y is not None and y.id in region:
                preds[y.id].append(x)
    # topological order of the region (a DAG) and what is written before each node
    order, indeg = [], {i: len(set(p.id for p in ps)) for i, ps in preds.items()}
    ready = [region[i] for i, d in indeg.items() if d == 0 or all(p is ini for p in preds[i])]
    before: Dict[int, Set[str]] = {}
    done = set()
    while ready:
        x = ready.pop()
        if x.id in done:
            continue
        done.add(x.id)
        order.append(x)
        w = set()
        for p in preds[x.id]:
            if p is not ini:
                w |= before[p.id] | ({p.var.name} if p.kind == "assign" else set())
        before[x.id] = w
        for y in set(succs(x)):
            if y.id in region and all(p.id in done or p is ini for p in preds[y.id]):
                ready.append(y)
    if len(order) != len(region):
        return                      # not a DAG as expected: leave it
    k = 0
    for x in order:
        v = x.var if x.kind == "assign" else None
        if v is None or x.nb or v.kind != "reg" or not x.value.is_const \
                or x.value.val != (v.init & ((1 << v.w) - 1)) or v.name in before[x.id]:
            continue
        for p in preds[x.id]:
            if p.next is x:
                p.next = x.next
            if p is not ini and p.alt is x:
                p.alt = x.next
        nx = x.next
        if nx is not None and nx.id in region:
            preds[nx.id] = [q for q in preds[nx.id] if q is not x] + preds[x.id]
        k += 1
    if k:
        report.append(f"{name}: {k} reset-value assignments after the initial await dropped")


def set_flags(opts: Optional[LowerOptions] = None) -> None:
    """Set the module-level switches lower() and term building read from
    ``opts`` (default: LowerOptions()). They outlive the call:
    callers that build terms before lower() (from_core) set them first, so a
    design does not depend on what the process lowered before it."""
    opts = opts or LowerOptions()
    _GROUP[0] = opts.group_selects
    _DROP_COMMON[0] = opts.drop_common
    T.SIMPLIFY_OR[0] = opts.simplify_or


def lower(d: P.Design, opts: Optional[LowerOptions] = None) -> Netlist:
    from . import sched
    opts = opts or LowerOptions()
    if not sched.is_scheduled(d):           # an engine's choices still to make
        d = sched.schedule(d, "as-written")
    d = sched.finish(d)
    report: List[str] = []
    d, bound = _bind_arrays(d, tuple(opts.memories or ()), report)
    set_flags(opts)
    qref: Dict[P.Var, T.Term] = {v: T.var(v.name, v.w) for v in d.vars}
    regs: List[Reg] = []
    # per var: [(proc priority, proc index, next term)]
    writers: Dict[P.Var, List[Tuple[int, int, T.Term]]] = {}
    comb_wires = _lower_comb(d, qref, report)
    trace: Optional[Dict[T.Term, list]] = {} if opts.trace else None
    seq = [p for p in d.procs if not p.comb]
    if len(seq) != len(d.procs):
        d = dc.replace(d, procs=seq)
    cfgs = [CFG(proc) for proc in d.procs]
    if opts.reset_prefix:
        for proc, cfg in zip(d.procs, cfgs):
            _skip_reset_prefix(cfg, report, proc.name)
    # what combinational processes write or read is observed by them
    comb_seen = set(comb_wires) | set(bound)
    for t in comb_wires.values():
        comb_seen |= {x.name for x in T.leaves(t)}
    # per await: private vars whose value there is never read (free)
    free: Dict[int, Dict[P.Var, int]] = {}
    unread_init: Set[P.Var] = set()
    dead, partial = _dead_private(d, cfgs, qref, comb_seen, free if opts.hold_free else None,
                                  unread_init if opts.noreset_unread else None)
    # what a cycle reads for a private var at its start: 0 for a var or bits
    # of one that no edge carries
    rdsub = {**dead, **partial}
    infos: List[ProcInfo] = []
    if dead:
        report.append(f"no register for {len(dead)} process-private vars "
                      f"({sum(v.w for v in dead)} bits) not live across a clock edge")
    if partial:
        def ndead(t):
            return sum(p.w for p in (t.args if t.op == "concat" else [t]) if p.is_const)
        report.append(f"no register for parts of {len(partial)} process-private vars "
                      "not live across a clock edge: " + ", ".join(
                          f"{v.name} {ndead(t)}/{t.w} bits"
                          for v, t in sorted(partial.items(), key=lambda x: x[0].name)))
    # registers one process alone writes (by any statement), for
    # _state_consts: not memories, not private vars already read as
    # constants, not driven by an instance or a combinational process
    wrote: Dict[P.Var, Set[int]] = {}
    for pi, cfg in enumerate(cfgs):
        for nd in cfg.nodes:
            if nd.kind == "assign":
                wrote.setdefault(nd.var, set()).add(pi)
    driven = {c.var for inst in d.instances for c in inst.conns
              if c.var is not None and c.direction != "in"}
    for pi, proc in enumerate(d.procs):
        cfg = cfgs[pi]
        owned = {v for v, ps in wrote.items()
                 if ps == {pi} and v.kind == "reg" and v not in rdsub and v not in driven
                 and v.name not in bound and v.name not in comb_wires} \
            if opts.state_consts else set()
        states, consts = _state_consts(cfg, qref, proc.name, rdsub, owned)
        known = {s.id: known_terms(qref, consts[s.id]) for s in states}
        if opts.reset_prefix:
            known.pop(cfg.initial.id, None)
        known = {k: m for k, m in known.items() if m}
        if known:
            report.append(_known_note(proc.name, states, consts))
        n = len(states)
        idx = {s.id: i for i, s in enumerate(states)}
        sname = f"{proc.name}__state"
        if opts.encoding == "onehot" and n > 1:
            sw = n
            sq = T.var(sname, sw)

            def at(i, sq=sq):
                return T.slice_(sq, i, 1)

            def code(i, sw=sw):
                return T.const(1 << i, sw)
            sinit = 1 << idx[cfg.initial.id]
        elif opts.encoding == "factored" and n > 1:
            # copies of one source wait (a subroutine inlined at several call
            # sites) share a position code; a site field tells them apart:
            # code = {position, site}, so logic that is the same for every
            # copy decodes the position alone
            groups: Dict[str, List[int]] = {}
            for i, s in enumerate(states):
                # the label's source part: '<call path>@<source location>'
                src = s.label.rpartition("@")[2] if s.label else ""
                groups.setdefault(src or f"#{s.id}", []).append(i)
            gl = list(groups.values())
            pw = max(1, (len(gl) - 1).bit_length())
            kw = max(0, (max(len(g) for g in gl) - 1).bit_length())
            sw = pw + kw
            codes = [0] * n
            for p_, g in enumerate(gl):
                for k, i in enumerate(g):
                    codes[i] = (p_ << kw) | k
            sq = T.var(sname, sw)

            def at(i, sq=sq, sw=sw, codes=codes):
                return T.eq(sq, T.const(codes[i], sw))

            def code(i, sw=sw, codes=codes):
                return T.const(codes[i], sw)
            sinit = codes[idx[cfg.initial.id]]
        else:
            sw = max(1, (n - 1).bit_length())
            sq = T.var(sname, sw)

            def at(i, sq=sq, sw=sw):
                return T.eq(sq, T.const(i, sw))

            def code(i, sw=sw):
                return T.const(i, sw)
            sinit = idx[cfg.initial.id]
        written: Set[P.Var] = set()
        if opts.encoding == "onehot" and n > 1:
            codes_ = [1 << i for i in range(n)]
        elif opts.encoding == "factored" and n > 1:
            codes_ = list(codes)
        else:
            codes_ = list(range(n))
        pnames = set()
        for nd in cfg.nodes:
            pnames |= _node_uses(nd, {v.name: v for v in dead})
            if nd.kind == "assign" and nd.var in dead:
                pnames.add(nd.var)
        infos.append(ProcInfo(proc, cfg, states, sname if n > 1 else None, sw, codes_,
                              opts.encoding == "onehot", {v: dead[v] for v in pnames}, qref,
                              known))

        def finals(leaves: List[Leaf], stay: T.Term):
            # a leaf ending at an await that is not a state is infeasible:
            # _state_consts ran each state's cycle alone and no path got
            # there (e.g. ``await until c; await until c``: stopping at the
            # second needs c & ~c). Under a state guard the builders may not
            # fold its condition to 0, so drop it here
            leaves = [lf for lf in leaves if lf.next.kind != "await" or lf.next.id in idx]
            vs: Set[P.Var] = set()
            for lf in leaves:
                vs.update(lf.env.cur)
                vs.update(lf.env.nbw)
            vs -= set(dead)
            final: Dict[P.Var, T.Term] = {}
            for v in vs:
                vals = []
                for lf in leaves:
                    if lf.next.kind == "await" and v in free.get(lf.next.id, ()):
                        # the next cycle doesn't read it: hold (an enable,
                        # not a value to select)
                        vals.append((lf.cond, qref[v]))
                        continue
                    b = lf.env.cur.get(v, qref[v])
                    if v in lf.env.nbw:
                        we, nv = lf.env.nbw[v]
                        b = T.ite(we, nv, b)
                    vals.append((lf.cond, b))
                final[v] = _select(vals)
            nxt = _select([(lf.cond, code(idx[lf.next.id]) if lf.next.kind == "await"
                            else stay) for lf in leaves])
            return vs, final, nxt
        if opts.share_joins:
            leaves = CycleExec(cfg, qref, proc.name, rdsub, trace).run_multi(
                [(s, at(i) if n > 1 else T.ONE) for i, s in enumerate(states)], known)
            vs, final, nstate = finals(leaves, sq)
            written |= vs
            if n > 1:
                regs.append(Reg(sname, sw, sinit, nstate,
                                origin=f"state of {proc.name} ({n} states)"))
            for v in vs:
                if final[v] is not qref[v]:
                    writers.setdefault(v, []).append((proc.priority, pi, final[v]))
            report.append(f"{proc.name}: {n} states")
            continue
        per_state: List[Tuple[T.Term, Dict[P.Var, T.Term], T.Term]] = []
        for i, s in enumerate(states):
            leaves = CycleExec(cfg, qref, proc.name, rdsub, trace).run_multi(
                [(s, T.ONE)], known)
            vs, final, nxt = finals(leaves, code(i))
            written |= vs
            per_state.append((at(i), final, nxt))
        # combine states: the last state's logic is the default
        if n > 1:
            nstate = _select([(m, nx) for (m, _f, nx) in per_state])
            regs.append(Reg(sname, sw, sinit, nstate, origin=f"state of {proc.name} ({n} states)"))
        for v in written:
            vals = [(m, f.get(v, qref[v])) for (m, f, _nx) in per_state]
            nv = _select(vals) if n > 1 else vals[0][1]
            if nv is qref[v]:
                continue
            writers.setdefault(v, []).append((proc.priority, pi, nv))
        report.append(f"{proc.name}: {n} states")
    # resolve writes per bit
    for v in d.vars:
        ws = writers.get(v)
        if not ws:
            continue
        if v.kind != "reg":
            raise LowerError(f"a process writes {v.name}, which is a {v.kind}")
        ws.sort(key=lambda x: (-x[0], x[1]))
        if len(ws) == 1:
            regs.append(Reg(v.name, v.w, v.init, ws[0][2], origin=v.origin,
                            noreset=v in unread_init or _slot_noreset(opts, v)))
            continue
        bits = []
        contested = []
        for b in range(v.w):
            qb = T.slice_(qref[v], b, 1)
            cand = []
            for prio, pi, nv in ws:
                nb_ = T.slice_(nv, b, 1)
                we = _we_of(nb_, qb)
                if not (we.is_const and not we.val):
                    cand.append((we, nb_, pi))
            if len(cand) > 1:
                contested.append((b, [pi for _, _, pi in cand]))
            out = qb
            for we, nb_, _pi in reversed(cand):
                out = T.ite(we, nb_, out)
            bits.append(out)
        nv = T.concat(*reversed(bits))
        if contested:
            groups: Dict[tuple, List[int]] = {}
            for b, pis in contested:
                groups.setdefault(tuple(pis), []).append(b)
            arb = v.attrs.get("fw_arbitrate")
            if arb not in (None, "priority"):
                raise LowerError(f"{v.name}: fw_arbitrate=\"{arb}\" is not supported yet "
                                 "(only \"priority\")")
            for pis, bl in groups.items():
                names = [d.procs[pi].name for pi in pis]
                models = [d.procs[pi].name for pi in pis if d.procs[pi].priority == 0]
                if arb is None and len(models) > 1:
                    # two processes of the model (not signal-level code) write
                    # the same bits in the same cycle (docs/methodology/timing.md,
                    # shared state)
                    raise LowerError(
                        f"{v.name} ({v.origin or 'state'}) bits {_ranges(bl)} are written by "
                        f"{', '.join(models)} in the same cycle. One process writes a "
                        "field; to let several, declare the arbitration, e.g. "
                        "(* fw_arbitrate=\"priority\" *)")
                if arb == "priority":
                    report.append(f"{v.name} bits {_ranges(bl)} written by {', '.join(names)}; "
                                  f"fw_arbitrate=priority: {names[0]} first")
                else:
                    report.append(f"warning: {v.name} bits {_ranges(bl)} written by "
                                  f"{', '.join(names)}; priority goes to {names[0]}")
        regs.append(Reg(v.name, v.w, v.init, nv, origin=v.origin,
                        noreset=v in unread_init or _slot_noreset(opts, v)))
    mems, mem_wires = _memories(d, regs, bound, writers, report)
    # state no process writes keeps its reset value
    driven = {r.name for r in regs} | {m.name for m in mems}
    consts = [(v.name, T.const(v.init, v.w)) for v in d.vars
              if v.kind == "reg" and v.name not in driven]
    inputs = [(d.clock.name, 1)] + ([(d.reset.name, 1)] if d.reset else [])
    for v in d.vars:
        if v.kind in ("in",) and v is not d.clock and v is not d.reset:
            inputs.append((v.name, v.w))
    outputs = [(p.name, qref[p.var]) for p in d.ports if p.direction == "out"]
    for v in d.vars:
        if v.name in comb_wires and (v.name in driven or v.kind == "in"):
            raise LowerError(f"{v.name}: written by a combinational process and "
                             f"{'a clocked process' if v.name in driven else 'is an input'}")
    consts = [(n, t) for n, t in consts if n not in comb_wires]
    wires = [(a.var.name, a.value) for a in d.assigns] + list(comb_wires.items()) + consts \
        + mem_wires
    assigned = {n for n, _ in wires}
    nets = [(v.name, v.w) for v in d.vars
            if v.kind == "net" and v.name not in assigned]
    if opts.count_rel:
        from .countrel_decl import apply as _count_rel
        pre = Netlist(name=d.name, inputs=inputs, outputs=outputs, regs=regs, wires=wires,
                      instances=list(d.instances), clock=d.clock.name,
                      reset=d.reset.name if d.reset else None, nets=nets, mems=mems,
                      reg_shapes={r.name: (r.w, r.init) for r in regs})
        post = _count_rel(opts.count_rel, pre, report, sby_dir=opts.count_rel_sby,
                          bounded_k=opts.count_rel_bounded)
        if post is not pre:
            regs[:], wires[:], outputs[:] = post.regs, post.wires, post.outputs
    if opts.sub_select or opts.add_select:
        from .subsel import sub_over_select
        sub_over_select(_SubSelView(regs, wires, outputs), report,
                        sub=opts.sub_select, add=opts.add_select)
    if opts.chunk_counters:
        from .chunkcnt import chunk_counters
        chunk_counters(_SubSelView(regs, wires, outputs), report)
    if opts.nz_flag:
        from .chunkcnt import nz_flags
        nz_flags(_SubSelView(regs, wires, outputs), report)
    if opts.range_split:
        from .rangesplit import range_split
        range_split(_SubSelView(regs, wires, outputs), report)
    if opts.chunk_split:
        from .chunkcnt import chunk_counters
        chunk_counters(_SubSelView(regs, wires, outputs), report, split=True)
    fsms, ports, facts = _opt_tables(d, infos, regs, opts.encoding)
    return Netlist(name=d.name, inputs=inputs, outputs=outputs, regs=regs, wires=wires,
                   fsms=fsms, ports=ports, facts=facts,
                   instances=list(d.instances), clock=d.clock.name,
                   reset=d.reset.name if d.reset else None, report=report, nets=nets,
                   reg_shapes={r.name: (r.w, r.init) for r in regs}, procs=infos,
                   writers={v.name: [d.procs[pi].name for _, pi, _ in ws]
                            for v, ws in writers.items()}, trace=trace,
                   read_subst={v.name: t for v, t in partial.items()}, mems=mems,
                   lopts=opts)


@dc.dataclass
class _SubSelView:
    regs: list
    wires: list
    outputs: list


def _opt_tables(d: P.Design, infos: List[ProcInfo], regs: List[Reg], encoding: str):
    """The optimization IR's tables (opt-ir.md §1, §5.3), from the processes'
    FSMs and the ``fw_fact_*`` attrs ``from_core`` leaves on vars."""
    fsms: List[Fsm] = []
    facts: List[Fact] = []
    for inf in infos:
        n = len(inf.states)
        fsms.append(Fsm(inf.proc.name, inf.state_var, inf.state_w, list(inf.codes),
                        [s.label for s in inf.states], encoding if n > 1 else "none"))
        if inf.state_var is not None:
            facts.append(Fact("codes", inf.state_var, list(inf.codes),
                              f"{inf.proc.name}: {n} states"))
    rnames = {r.name: r for r in regs}
    ports: Dict[str, Endpoint] = {}
    for v in d.vars:
        ep = v.attrs.get("fw_fact_endpoint")
        if ep is not None:
            name, dir_, proto, role = ep
            e = ports.setdefault(name, Endpoint(name, dir_, proto))
            e.vars[role] = v.name
        r = rnames.get(v.name)
        if r is None:
            continue
        rg = v.attrs.get("fw_fact_range")
        if rg:
            # the loops' hulls joined, with the reset value (a fact holds
            # from reset)
            lo = min([a for a, _, _ in rg] + [r.init])
            hi = max([b for _, b, _ in rg] + [r.init])
            step = 0
            for a, _, k in rg:
                step = math.gcd(step, k, a - lo)
            step = math.gcd(step, r.init - lo) or 1
            facts.append(Fact("range", v.name, (lo, hi, step), v.origin))
        wd = v.attrs.get("fw_fact_width")
        if wd is not None:
            facts.append(Fact("width", v.name, tuple(wd), v.origin))
    for e in ports.values():
        facts.append(Fact("protocol", e.name, (e.dir, e.protocol), f"port {e.name}"))
    for a in d.assigns:
        if not a.var.attrs.get("fw_observed_at_awaits"):
            continue
        lv = {x.name for x in T.leaves(a.value)}
        at = [(inf.proc.name, i) for inf in infos for i, s in enumerate(inf.states)
              if s.await_ is not None
              and any(lv & {x.name for x in T.leaves(o)} for o in s.await_.observe)]
        facts.append(Fact("observe", a.var.name, at, a.var.origin))
    return fsms, list(ports.values()), facts


# ================================================================ storage
def _bind_arrays(d: P.Design, names: Tuple[str, ...],
                 report: List[str]) -> Tuple[P.Design, Dict[str, int]]:
    """Storage binding. Each var in *names* whose element accesses the front
    end kept word-level (``aread``/``awrite``) binds to a memory when:

      - it is a register no port, instance or combinational code touches;
      - one clocked process writes it, every write is ``v = awrite(v, i, x)``
        (blocking) and every read is ``aread(v, j)``, all of one element
        width;
      - no path writes it twice in one cycle (one write port).

    Every other ``aread``/``awrite`` is expanded to logic. Returns the design
    and the bound vars (name -> element width)."""
    if not _has_arrays(d):
        for nm in names:
            report.append(f"memory {nm}: not bound, no word-level element access "
                          "(the front end expands the others)")
        return d, {}
    cfgs = [(p, CFG(p)) for p in d.procs if not p.comb]
    bound: Dict[str, int] = {}
    for nm in names:
        why, ew = _mem_check(d, cfgs, nm)
        if why:
            report.append(f"memory {nm}: not bound, {why}")
        else:
            bound[nm] = ew
    d = copy.deepcopy(d)
    memo: Dict[T.Term, T.Term] = {}
    keep = set(bound)
    _map_terms(d, lambda t: T.expand_arrays(t, memo, keep))
    return d, bound


def _stmt_terms(ss):
    """Every term of the statements *ss*."""
    for s in ss:
        if isinstance(s, P.Assign):
            yield s.value
        elif isinstance(s, P.If):
            yield s.cond
            yield from _stmt_terms(s.then)
            yield from _stmt_terms(s.orelse)
        elif isinstance(s, P.Loop):
            yield from (t for t in (s.pre, s.post) if t is not None)
            yield from _stmt_terms(s.body)
        elif isinstance(s, P.Await):
            if s.cond is not None:
                yield s.cond
        elif isinstance(s, P.Region):
            if s.site is not None:
                yield from (t for t in s.site.args if t is not None)
            yield from _stmt_terms(s.body)
        elif isinstance(s, P.Par):
            for b in s.branches:
                yield from _stmt_terms(b)
        elif isinstance(s, P.Lock):
            if s.key is not None:
                yield s.key


def _outside_terms(d: P.Design):
    """The terms of *d* outside its clocked processes."""
    for p in d.procs:
        if p.comb:
            yield from _stmt_terms(p.body)
    for a in d.assigns:
        yield a.value
    for inst in d.instances:
        for c in inst.conns:
            if c.term is not None:
                yield c.term


def _map_terms(d: P.Design, f: Callable[[T.Term], T.Term]) -> None:
    """Replace every term of *d* (in place) by f(term)."""
    def stmts(ss):
        for s in ss:
            if isinstance(s, P.Assign):
                s.value = f(s.value)
            elif isinstance(s, P.If):
                s.cond = f(s.cond)
                stmts(s.then)
                stmts(s.orelse)
            elif isinstance(s, P.Loop):
                s.pre = f(s.pre) if s.pre is not None else None
                s.post = f(s.post) if s.post is not None else None
                stmts(s.body)
            elif isinstance(s, P.Await):
                s.cond = f(s.cond) if s.cond is not None else None
                s.observe = [f(t) for t in s.observe]
            elif isinstance(s, P.Region):
                if s.site is not None:
                    s.site.args = [f(t) if t is not None else None for t in s.site.args]
                stmts(s.body)
            elif isinstance(s, P.Par):
                for b in s.branches:
                    stmts(b)
            elif isinstance(s, P.Lock):
                s.key = f(s.key) if s.key is not None else None
    for p in d.procs:
        stmts(p.body)
    for a in d.assigns:
        a.value = f(a.value)
    for inst in d.instances:
        for c in inst.conns:
            if c.term is not None:
                c.term = f(c.term)


def _has_arrays(d: P.Design) -> bool:
    seen: Set[T.Term] = set()
    terms = [t for p in d.procs if not p.comb for t in _stmt_terms(p.body)]
    for t in terms + list(_outside_terms(d)):
        stack = [t]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            if x.op in ("aread", "awrite"):
                return True
            stack.extend(x.args)
    return False


def _mem_check(d: P.Design, cfgs, nm: str) -> Tuple[str, int]:
    """Why var *nm* cannot bind to a memory ('' if it can), and its element
    width."""
    v = next((x for x in d.vars if x.name == nm), None)
    if v is None:
        return "no such var", 0
    if v.kind != "reg":
        return f"a {v.kind}, not a register", 0
    if any(p.var is v for p in d.ports):
        return "a port", 0
    if any(c.var is v for i in d.instances for c in i.conns):
        return "connected to an instance", 0
    q = T.var(v.name, v.w)
    widths: Set[int] = set()

    def other_use(t: T.Term) -> bool:
        """*t* reads q other than as aread(q, j)."""
        stack, seen = [t], set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            if x is q:
                return True
            if x.op == "aread" and x.args[0] is q:
                widths.add(x.w)
                stack.append(x.args[1])
                continue
            stack.extend(x.args)
        return False
    if any(q in T.leaves(t) for t in _outside_terms(d)):
        return "read outside clocked processes", 0
    for p in d.procs:
        if p.comb and any(isinstance(n, P.Assign) and n.var is v for n in _all_stmts(p.body)):
            return "written by a combinational process", 0
    if any(a.var is v for a in d.assigns):
        return "continuously assigned", 0
    writers = []
    for p, cfg in cfgs:
        wrote = False
        for n in cfg.nodes:
            ts = []
            if n.kind == "assign" and n.var is v:
                x = n.value
                if n.nb:
                    return "a nonblocking write", 0
                if not (x.op == "awrite" and x.args[0] is q):
                    return "a write that is not one element", 0
                widths.add(x.args[2].w)
                ts += [x.args[1], x.args[2]]
                wrote = True
            elif n.kind == "assign":
                ts.append(n.value)
            elif n.kind in ("branch", "await") and n.cond is not None:
                ts.append(n.cond)
            if any(other_use(t) for t in ts):
                return "read other than one element at a time", 0
        if wrote:
            writers.append((p, cfg))
    if not writers:
        return "never written (a constant table)", 0
    if len(writers) > 1:
        return f"written by {len(writers)} processes", 0
    if len(widths) != 1:
        return f"accessed with element widths {sorted(widths)}", 0
    p, cfg = writers[0]
    most = max_per_cycle(cfg, lambda n: int(n.kind == "assign" and n.var is v))
    if most > 1:
        return "a cycle can write it twice (one write port)", 0
    ew = widths.pop()
    if v.w % ew:
        return f"{v.w} bits are not whole elements of {ew}", 0
    return "", ew


def _all_stmts(ss):
    for s in ss:
        yield s
        for b in ([s.then, s.orelse] if isinstance(s, P.If) else
                  [s.body] if isinstance(s, (P.Loop, P.Region)) else
                  s.branches if isinstance(s, P.Par) else []):
            yield from _all_stmts(b)


def max_per_cycle(cfg: CFG, weight: Callable[[Node], int]) -> int:
    """A bound on the largest sum of *weight* over the nodes one cycle of
    the process runs: the heaviest path from an await (or the entry) to the
    await that ends the cycle. A conditional wait whose condition holds
    continues the cycle. Where such paths loop (a cycle passes each
    conditional wait at most once, but the walk does not track that), the
    bound is the total weight times one more than the number of conditional
    waits."""
    memo: Dict[int, int] = {}
    onstack: Set[int] = set()

    class _Loop(Exception):
        pass

    def most(n: Optional[Node]) -> int:
        if n is None or n.kind == "end" or (n.kind == "await" and n.cond is None):
            return 0
        r = memo.get(n.id)
        if r is not None:
            return r
        if n.id in onstack:
            raise _Loop()
        onstack.add(n.id)
        if n.kind == "branch":
            r = max(most(n.next), most(n.alt))
        else:
            r = most(n.next)            # a conditional await: 0 if it ends here
        onstack.discard(n.id)
        r += weight(n)
        memo[n.id] = r
        return r

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 100000))
    try:
        return max(most(s) for s in [cfg.entry] + [a.next for a in cfg.awaits])
    except _Loop:
        total = sum(weight(n) for n in cfg.nodes)
        return total * (1 + sum(1 for a in cfg.awaits if a.cond is not None))
    finally:
        sys.setrecursionlimit(old)


def _memories(d: P.Design, regs: List[Reg], bound: Dict[str, int], writers,
              report: List[str]) -> Tuple[List[Mem], List[Tuple[str, T.Term]]]:
    """Take the bound vars out of *regs*: each becomes a memory whose write
    port (enable, element number, data) comes from its next-state term, an
    if-then-else tree whose leaves are the var itself (no write) or one
    ``awrite`` on it."""
    mems: List[Mem] = []
    wires: List[Tuple[str, T.Term]] = []
    byname = {v.name: v for v in d.vars}
    for nm, ew in bound.items():
        r = next((x for x in regs if x.name == nm), None)
        if r is None:
            continue                       # never written in any cycle
        regs.remove(r)
        q = T.var(nm, r.w)
        en, wa, wd = _write_port(r.next, q)
        lw = max(1, (r.w // ew - 1).bit_length())
        if wa is not None and wa.w > lw:
            hi = T.slice_(wa, lw, wa.w - lw)
            if hi.is_const and hi.val == 0:
                wa = T.slice_(wa, 0, lw)        # every write is in range
        aw = wa.w if wa is not None else lw
        v = byname[nm]
        names = [f"{nm}__we", f"{nm}__wa", f"{nm}__wd"]
        wires += [(names[0], en), (names[1], wa if wa is not None else T.const(0, aw)),
                  (names[2], wd if wd is not None else T.const(0, ew))]
        ws = writers.get(v) or []
        mems.append(Mem(nm, ew, r.w // ew, v.init, *names,
                        writer=d.procs[ws[0][1]].name if ws else "", origin=v.origin))
        report.append(f"memory {nm}: {r.w // ew} x {ew} bits, one write port; no reset "
                      "(the reset value is for simulation only)")
    return mems, wires


def _write_port(t: T.Term, q: T.Term):
    """(enable, element number, data) of a next-state term over memory *q*."""
    if t is q:
        return T.ZERO, None, None
    if t.op == "awrite" and t.args[0] is q:
        return T.ONE, t.args[1], t.args[2]
    if t.op == "ite":
        c = t.args[0]
        ea, ia, xa = _write_port(t.args[1], q)
        eb, ib, xb = _write_port(t.args[2], q)

        def pick(a, b):
            if a is None or b is None:
                return a if b is None else b
            w = max(a.w, b.w)
            return T.ite(c, T.zext(a, w), T.zext(b, w))
        return T.ite(c, ea, eb), pick(ia, ib), pick(xa, xb)
    raise LowerError(f"internal: memory {q.name}: next value is not a tree of single "
                     f"writes ({t.op})")


def _lower_comb(d: P.Design, qref, report: List[str]) -> Dict[str, T.Term]:
    """Combinational processes -> {net name: value}. The body runs once,
    symbolically, from no state; each var it writes must be written on every
    path (a var kept on some path is a latch) and not read before it is
    written (a combinational loop)."""
    out: Dict[str, T.Term] = {}
    for proc in d.procs:
        if not proc.comb:
            continue
        body = [P.Await(None, initial=True, label=f"{proc.name}@comb")] + list(proc.body)
        cfg = CFG(P.Proc(proc.name, body, origin=proc.origin))
        if len(cfg.awaits) != 1:
            raise LowerError(f"combinational process {proc.name} waits")
        leaves = CycleExec(cfg, qref, proc.name).run(cfg.initial)
        leaves = [lf for lf in leaves if not (lf.cond.is_const and not lf.cond.val)]
        vs: Set[P.Var] = set()
        for lf in leaves:
            if lf.env.nbw:
                raise LowerError(f"combinational process {proc.name}: nonblocking write to "
                                 f"{', '.join(sorted(v.name for v in lf.env.nbw))}")
            vs.update(lf.env.cur)
        for v in sorted(vs, key=lambda v: v.name):
            missing = [lf for lf in leaves if v not in lf.env.cur]
            if missing:
                raise LowerError(f"combinational process {proc.name}: {v.name} is not written "
                                 "on every path (it would be a latch)")
            val = _select([(lf.cond, lf.env.cur[v]) for lf in leaves])
            if any(x.name == v.name for x in T.leaves(val)):
                raise LowerError(f"combinational process {proc.name}: {v.name} keeps its "
                                 "value on some path (a latch) or is read before it is "
                                 "written (a combinational loop)")
            if v.name in out:
                raise LowerError(f"{v.name}: written by two combinational processes")
            out[v.name] = val
    if out:
        report.append(f"combinational processes: {sum(1 for p in d.procs if p.comb)}, "
                      f"{len(out)} nets")
    return out


def _node_uses(n: Node, byname: Dict[str, P.Var]) -> Set[P.Var]:
    ts = []
    if n.kind == "assign":
        ts.append(n.value)
    if n.kind in ("branch", "await") and n.cond is not None:
        ts.append(n.cond)
    out: Set[P.Var] = set()
    for t in ts:
        for leaf in T.leaves(t):
            v = byname.get(leaf.name)
            if v is not None:
                out.add(v)
    return out


def _dead_private(d: P.Design, cfgs: List[CFG], qref,
                  observed_names: Set[str] = frozenset(),
                  free: Optional[Dict[int, Dict[P.Var, int]]] = None,
                  unread_init: Optional[Set[P.Var]] = None
                  ) -> Dict[P.Var, T.Term]:
    """Process-private vars whose value never has to survive a clock edge.

    A var is private when one process alone reads and writes it and nothing
    else observes it (not a port, not read by an instance or a continuous
    assignment). Backward liveness over the process's CFG: if it is live at no
    await, every read of it in a cycle follows a write in the same cycle (or
    is of an undefined value), so it needs no register.

    ``free``, if given, gets per await node id the private vars that are not
    live there (all bits): what a cycle ending at that await leaves in them
    is never read, so the lowering may hold them (see ``lower``).

    ``unread_init``, if given, gets the private vars no bit of which is live
    at the process's initial await (the state reset puts it in): their reset
    value is never read (Reg.noreset)."""
    byname = {v.name: v for v in d.vars}
    observed: Set[P.Var] = {v for v in d.vars if v.name in observed_names}
    for p in d.ports:
        observed.add(p.var)
    for a in d.assigns:
        if a.var.attrs.get("fw_observed_at_awaits"):
            continue                    # observed where an await says (Await.observe)
        observed |= {byname[x.name] for x in T.leaves(a.value) if x.name in byname}
    for inst in d.instances:
        for c in inst.conns:
            if c.var is not None:
                observed.add(c.var)
            if c.term is not None:
                observed |= {byname[x.name] for x in T.leaves(c.term) if x.name in byname}
    refs: Dict[P.Var, Set[int]] = {}
    per_proc_uses: List[Dict[int, Set[P.Var]]] = []
    for pi, cfg in enumerate(cfgs):
        uses: Dict[int, Set[P.Var]] = {}
        for n in cfg.nodes:
            u = _node_uses(n, byname)
            uses[n.id] = u
            for v in u:
                refs.setdefault(v, set()).add(pi)
            if n.kind == "assign":
                refs.setdefault(n.var, set()).add(pi)
        per_proc_uses.append(uses)
    dead: Dict[P.Var, T.Term] = {}
    partial: Dict[P.Var, T.Term] = {}
    for pi, cfg in enumerate(cfgs):
        private = {v for v, ps in refs.items()
                   if ps == {pi} and v.kind == "reg" and v not in observed}
        if not private:
            continue
        pv = {v.name: v for v in private}
        full = {v: (1 << v.w) - 1 for v in private}
        # per node: the bits of each private var whose value on entry is read
        # later in the cycle (or, through an await, in a later cycle)
        live_in: Dict[int, Dict[P.Var, int]] = {n.id: {} for n in cfg.nodes}
        changed = True
        while changed:
            changed = False
            for n in reversed(cfg.nodes):
                out: Dict[P.Var, int] = {}
                for x in (n.next, n.alt):
                    if x is not None:
                        for v, b in live_in[x.id].items():
                            out[v] = out.get(v, 0) | b
                li = dict(out)
                if n.kind == "assign":
                    if n.nb:
                        # the write lands at the clock edge: no kill in the cycle
                        _or_into(li, _demand(n.value, (1 << n.value.w) - 1, pv))
                    else:
                        ob = out.get(n.var, 0) if n.var in private else full.get(n.var, -1)
                        if n.var in private:
                            li.pop(n.var, None)
                        if ob:
                            ob = (1 << n.value.w) - 1 if ob < 0 else ob
                            _or_into(li, _demand(n.value, ob, pv))
                elif n.kind in ("branch", "await") and n.cond is not None:
                    _or_into(li, _demand(n.cond, (1 << n.cond.w) - 1, pv))
                if n.kind == "await":
                    for t in n.await_.observe:
                        _or_into(li, _demand(t, (1 << t.w) - 1, pv))
                li = {v: b for v, b in li.items() if b}
                if li != live_in[n.id]:
                    live_in[n.id] = li
                    changed = True
        # per await: the bits a cycle starting there reads before writing
        live_at: Dict[int, Dict[P.Var, int]] = {}
        for n in cfg.awaits:
            la = dict(live_in[n.next.id])
            if n.cond is not None:
                _or_into(la, _demand(n.cond, (1 << n.cond.w) - 1, pv))
            for t in n.await_.observe:
                _or_into(la, _demand(t, (1 << t.w) - 1, pv))
            live_at[n.id] = la
            if free is not None:
                free[n.id] = {v: 1 for v in private if not la.get(v)}
        if unread_init is not None:
            unread_init.update(v for v in private if not live_at[cfg.initial.id].get(v))
        known = _const_at_awaits(cfg, private, pv)
        for v in private:
            # a bit needs a flop unless, at every await where it is live, it
            # holds the same constant on every path into that await; where no
            # await has it live, it is don't-care (0)
            km, kv = full[v], 0
            for n in cfg.awaits:
                lb = live_at[n.id].get(v, 0)
                if not lb:
                    continue
                am, av = known.get(n.id, {}).get(v, (0, 0))
                disagree = lb & km & (kv ^ av) & am
                km &= ~(lb & ~am) & ~disagree
                kv |= lb & am & av
            km &= full[v]
            kv &= km
            if km == full[v] and kv == 0:
                dead[v] = T.const(0, v.w)
            elif km:
                # bits never read across an edge, or constant wherever they
                # are: a cycle reads the constant (0 for don't-care), so their
                # flops have no readers
                partial[v] = _with_consts(qref[v], km, kv)
    return dead, partial


def _with_consts(q: T.Term, km: int, kv: int) -> T.Term:
    """*q* with the bits of mask *km* replaced by those of *kv*."""
    parts = []
    b = 0
    while b < q.w:
        on = (km >> b) & 1
        e = b
        while e < q.w and ((km >> e) & 1) == on:
            e += 1
        w = e - b
        parts.append(T.const((kv >> b) & ((1 << w) - 1), w) if on
                     else T.slice_(q, b, w))
        b = e
    return T.concat(*reversed(parts))


def _state_consts(cfg: CFG, qref, name: str, dead, owned: Set[P.Var]
                  ) -> Tuple[List[Node], Dict[int, Dict[P.Var, Tuple[int, int]]]]:
    """The reachable states of a process, and per state the bits of each var
    in *owned* that hold one constant whenever a cycle starts there, as
    (mask, value).

    *owned* are registers that this process alone writes: their value at a
    cycle's start is what the process's previous cycle left (or the reset
    value), whatever reads them. Conditional constant propagation over the
    states: the initial state starts at the reset values; each reached
    state's cycle runs with its known values (so a branch they decide is
    taken one way only), and each state a cycle can end at meets what the
    cycle leaves there. To a fixpoint; a state no feasible path reaches is
    not a state. With *owned* empty this is plain reachability, in the same
    order."""
    init = {v: ((1 << v.w) - 1, v.init & ((1 << v.w) - 1)) for v in owned}
    ins: Dict[int, Dict[P.Var, Tuple[int, int]]] = {cfg.initial.id: init}
    order: List[Node] = [cfg.initial]
    work: List[Node] = [cfg.initial]
    queued = {cfg.initial.id}
    while work:
        s = work.pop(0)
        queued.discard(s.id)
        kt = known_terms(qref, ins[s.id])
        for lf in CycleExec(cfg, qref, name, dead).run_multi([(s, T.ONE)], {s.id: kt}):
            if lf.cond.is_const and not lf.cond.val:
                continue
            nx = lf.next
            if nx.kind == "end":
                raise LowerError(f"process {name} can finish; a process must run forever")
            out: Dict[P.Var, Tuple[int, int]] = {}
            for v in owned:
                b = lf.env.cur.get(v)
                if b is None:
                    b = lf.env.known.get(v, qref[v])
                if v in lf.env.nbw:
                    we, nv = lf.env.nbw[v]
                    b = T.ite(we, nv, b)
                out[v] = _const_bits(b, {}, {})
            old = ins.get(nx.id)
            if old is None:
                order.append(nx)
                new = out
            else:
                new = {}
                for v in owned:
                    am, av = old[v]
                    bm, bv = out[v]
                    m = am & bm & ~(av ^ bv)
                    new[v] = (m, av & m)
                if new == old:
                    continue
            ins[nx.id] = new
            if nx.id not in queued:
                queued.add(nx.id)
                work.append(nx)
    return order, ins


def _known_note(name: str, states: List[Node], consts) -> str:
    """Report line: per var, the bits _state_consts found and in how many
    states."""
    per: Dict[P.Var, List[int]] = {}
    for s in states:
        for v, (m, _val) in consts[s.id].items():
            if m:
                per.setdefault(v, []).append(bin(m).count("1"))
    items = sorted(per.items(), key=lambda x: x[0].name)
    shown = ", ".join(f"{v.name} {max(b)}/{v.w} bits in {len(b)}" for v, b in items[:8])
    more = f", and {len(items) - 8} more" if len(items) > 8 else ""
    return (f"{name}: registers constant in some of its {len(states)} states "
            f"(bits, states): {shown}{more}")


def known_terms(qref, consts: Dict[P.Var, Tuple[int, int]]) -> Dict[P.Var, T.Term]:
    """Start values for Env.known: each var with known bits, those bits
    constant and the rest read from its register."""
    return {v: _with_consts(qref[v], m, val) for v, (m, val) in consts.items() if m}


def _const_at_awaits(cfg: CFG, private: Set[P.Var], pv: Dict[str, P.Var]
                     ) -> Dict[int, Dict[P.Var, Tuple[int, int]]]:
    """Forward over the CFG from the initial await (vars at their reset
    values), through awaits: per await, the bits of each private var that
    have one constant value on every path reaching it, as (mask, value)."""
    init = {v: ((1 << v.w) - 1, v.init & ((1 << v.w) - 1)) for v in private}
    ins: Dict[int, Dict[P.Var, Tuple[int, int]]] = {cfg.initial.id: init}
    work = [cfg.initial]
    queued = {cfg.initial.id}
    while work:
        n = work.pop()
        queued.discard(n.id)
        st = ins[n.id]
        if n.kind == "assign" and n.var in private:
            st = dict(st)
            if n.nb:
                st[n.var] = (0, 0)
            else:
                st[n.var] = _const_bits(n.value, st, pv)
        for x in (n.next, n.alt):
            if x is None:
                continue
            old = ins.get(x.id)
            if old is None:
                new = st
            else:
                new = {}
                for v in private:
                    am, av = old.get(v, (0, 0))
                    bm, bv = st.get(v, (0, 0))
                    m = am & bm & ~(av ^ bv)
                    new[v] = (m, av & m)
                if new == old:
                    continue
            ins[x.id] = new
            if x.id not in queued:
                queued.add(x.id)
                work.append(x)
    return {n.id: ins[n.id] for n in cfg.awaits if n.id in ins}


def _const_bits(t: T.Term, st: Dict[P.Var, Tuple[int, int]],
                pv: Dict[str, P.Var]) -> Tuple[int, int]:
    """The bits of *t* that are constant given the known bits *st* of private
    vars, as (mask, value)."""
    memo: Dict[T.Term, Tuple[int, int]] = {}
    order: List[T.Term] = []
    stack: List[Tuple[T.Term, bool]] = [(t, False)]
    while stack:
        x, done = stack.pop()
        if done:
            order.append(x)
            continue
        if x in memo:
            continue
        memo[x] = (0, 0)
        stack.append((x, True))
        for a in x.args:
            if a not in memo:
                stack.append((a, False))
    for x in order:
        full = (1 << x.w) - 1
        op = x.op
        a = [memo[y] for y in x.args]
        if op == "const":
            r = (full, x.val & full)
        elif op == "var":
            v = pv.get(x.name)
            r = st.get(v, (0, 0)) if v is not None else (0, 0)
        elif op == "slice":
            m, val = a[0]
            r = ((m >> x.val) & full, (val >> x.val) & full)
        elif op == "concat":
            m = val = 0
            for (am, av), y in zip(a, x.args):
                m = (m << y.w) | am
                val = (val << y.w) | av
            r = (m, val)
        elif op == "not":
            r = (a[0][0], ~a[0][1] & a[0][0])
        elif op in ("and", "or"):
            # and: 0 where any arg is known 0, 1 where all are known 1 (or: dual)
            dom, every = 0, full
            for am, av in a:
                dom |= am & (~av if op == "and" else av)
                every &= am & (av if op == "and" else ~av)
            dom &= full
            every &= full
            ones = every if op == "and" else dom
            r = (dom | every, ones)
        elif op == "xor":
            m, val = full, 0
            for am, av in a:
                m &= am
                val ^= av
            r = (m, val & m)
        elif op == "ite":
            (cm, cv), (bm, bv), (em, ev) = a
            if cm:
                r = (bm, bv) if cv else (em, ev)
            else:
                m = bm & em & ~(bv ^ ev)
                r = (m, bv & m)
        elif all(am == (1 << y.w) - 1 for (am, _), y in zip(a, x.args)):
            c = T.rebuild(x, [T.const(av, y.w) for (_, av), y in zip(a, x.args)])
            r = (full, c.val) if c.is_const else (0, 0)
        else:
            r = (0, 0)
        memo[x] = r
    return memo[t]


def _or_into(acc: Dict[P.Var, int], d: Dict[P.Var, int]) -> None:
    for v, b in d.items():
        acc[v] = acc.get(v, 0) | b


def _demand(t: T.Term, mask: int, pv: Dict[str, P.Var]) -> Dict[P.Var, int]:
    """Which bits of the vars in *pv* the bits *mask* of *t* depend on. Exact
    through slices, concatenations, bitwise operators and ite data; an adder's
    bit depends on all lower bits; any other operator on all operand bits."""
    order: List[T.Term] = []
    seen: Set[T.Term] = set()
    stack: List[Tuple[T.Term, bool]] = [(t, False)]
    while stack:
        x, done = stack.pop()
        if done:
            order.append(x)
            continue
        if x in seen:
            continue
        seen.add(x)
        stack.append((x, True))
        for a in x.args:
            if a not in seen:
                stack.append((a, False))
    need: Dict[T.Term, int] = {t: mask}
    out: Dict[P.Var, int] = {}
    for x in reversed(order):            # parents before children
        m = need.get(x, 0)
        if not m:
            continue
        op = x.op
        if op == "var":
            v = pv.get(x.name)
            if v is not None:
                out[v] = out.get(v, 0) | m
            continue
        if op == "const":
            continue
        if op == "slice":
            sub = [m << x.val]
        elif op == "concat":
            sub = []
            pos = x.w
            for a in x.args:             # MSB first
                pos -= a.w
                sub.append((m >> pos) & ((1 << a.w) - 1))
        elif op in ("not", "and", "or", "xor"):
            sub = [m] * len(x.args)
        elif op == "ite":
            sub = [1, m, m]
        elif op in ("add", "sub", "mul"):
            lo = (1 << m.bit_length()) - 1
            sub = [lo & ((1 << a.w) - 1) for a in x.args]
        else:
            sub = [(1 << a.w) - 1 for a in x.args]
        for a, am in zip(x.args, sub):
            if am:
                need[a] = need.get(a, 0) | am
    return out


def _we_of(t: T.Term, qb: T.Term) -> T.Term:
    """Write enable of one bit: where the next-value term is not the register
    bit itself."""
    if t is qb:
        return T.ZERO
    if t.op == "ite":
        return T.ite(t.args[0], _we_of(t.args[1], qb), _we_of(t.args[2], qb))
    return T.ONE


def _ranges(bits: List[int]) -> str:
    bits = sorted(bits)
    out = []
    lo = prev = bits[0]
    for b in bits[1:]:
        if b == prev + 1:
            prev = b
            continue
        out.append(f"{prev}:{lo}" if prev != lo else f"{lo}")
        lo = prev = b
    out.append(f"{prev}:{lo}" if prev != lo else f"{lo}")
    return ",".join(out)


# ============================================================ netlist passes
def optimize(nl: Netlist, opts: Optional[LowerOptions] = None) -> Netlist:
    """Sequential constants and bit-level cone of influence, to a fixpoint
    (``opt.pipeline.optimize``, which has the switches, budget and pass
    limit; with no *opts* it uses those lower() made *nl* with).

    - A register bit whose next value is, on every path, either itself or its
      reset value never changes: it is a constant.
    - A register bit nothing observable depends on (outputs, instance inputs,
      continuous assignments, through any chain of registers) is dead.
    Both become constants at their reset value, which removes the flop.
    - Register bits that are always equal (register correspondence) are
      replaced by one of them; the others are then dead."""
    from ..opt.pipeline import optimize as run
    return run(nl, opts)


def _progress():
    """Progress lines on stderr when ZUSPEC_SYNTH_LOG is set."""
    import os
    import sys
    import time
    if not os.environ.get("ZUSPEC_SYNTH_LOG"):
        return None
    t0 = time.time()
    return lambda s: print(f"[{time.time() - t0:6.1f}s] {s}", file=sys.stderr, flush=True)

