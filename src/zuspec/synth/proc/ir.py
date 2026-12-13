"""Process IR: clocked processes over bit-vector state, before FSM lowering.

A :class:`Design` is what a front end hands the lowering: a single-clock
netlist with

  - ``vars``: every signal the processes touch. ``reg`` is state a process
    writes (the lowering makes it a register, reset to ``init``); ``in`` is a
    module input; ``net`` is driven by something else in the netlist (a leaf
    instance output, a continuous assignment);
  - ``procs``: clocked processes, each a structured statement body that awaits
    clock edges and conditions, and combinational processes (``comb``: no
    awaits; what they write are nets);
  - ``assigns``: continuous assignments (``net = term``);
  - ``instances``: leaf modules kept as they are, connected to vars.

Semantics (the contract the lowering implements):

  - A process runs from its ``initial`` await. Code between awaits runs in one
    clock cycle. ``Await(None)`` waits for the next clock edge;
    ``Await(cond)`` continues in the same cycle if ``cond`` holds, otherwise it
    waits, checking ``cond`` every cycle.
  - Reading a var gives the process's current view: its own blocking writes in
    this cycle are visible at once; nonblocking writes and other processes'
    writes are visible from the next cycle.
  - A bit that several processes write in the same cycle goes to the process
    with the highest ``priority`` (ties: the lower index in ``procs``). Two
    processes of priority 0 (a model's own processes, not signal-level code)
    may write the same bits in the same cycle only when the var carries
    ``attrs["fw_arbitrate"]`` (``"priority"``: this same order); otherwise the
    lowering reports an error.
  - Reset (``Design.reset``, active high, synchronous) puts every process in
    its initial await and every reg at ``init``.
  - A net with ``attrs["fw_observed_at_awaits"]`` is observed only while a
    process waits at an await whose ``observe`` lists what its assignment
    reads; elsewhere its value is free. A private reg's value at an await
    where nothing reads it before writing it (and nothing observes it) is
    free too: the lowering holds it there.

Directives (fw-hdl's ``fw_*`` attributes, or the same from another front end)
travel as ``attrs`` on vars and loops, and as :class:`Region` around code
whose timing context differs from its caller's: timed code follows program
order as cycle order, untimed code only its dependencies. The lowering treats a
region as its body (the as-written schedule). :class:`Lock` statements order
accesses to a resource; the lowering checks them and, since the as-written
schedule never overlaps iterations, erases them.
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Union

from .term import Term


@dc.dataclass(eq=False)
class Var:
    name: str
    w: int
    kind: str = "reg"            # 'reg' | 'in' | 'out' | 'net'
    init: int = 0
    origin: str = ""             # where it came from, for reports
    attrs: Dict[str, object] = dc.field(default_factory=dict)   # directives
    # a field of a class object: the object (a front-end name, as on Proc.obj)
    # and the member's name in source syntax, for emitting source
    obj: str = ""
    member: str = ""
    # whether the member's bits can be part-selected by position ([hi:lo]):
    # False for a packed array of vectors or structs, where [i] is an element
    flat: bool = True

    def __repr__(self) -> str:
        return f"Var({self.name}:{self.w})"


@dc.dataclass(eq=False)
class Assign:
    var: Var
    value: Term                  # full width of var
    nb: bool = False             # nonblocking
    loc: str = ""                # source 'file:line', for the output's comments


@dc.dataclass(eq=False)
class If:
    cond: Term
    then: List["Stmt"] = dc.field(default_factory=list)
    orelse: List["Stmt"] = dc.field(default_factory=list)
    loc: str = ""
    # part of a process's edge update (Proc.edge_update and its copies after
    # each edge): it runs at the edge, so no engine adds an edge in it or
    # between it and its edge
    update: bool = False


@dc.dataclass(eq=False)
class Loop:
    """``while (pre) { body }`` / ``do { body } while (post)`` / forever."""
    body: List["Stmt"] = dc.field(default_factory=list)
    pre: Optional[Term] = None
    post: Optional[Term] = None
    attrs: Dict[str, object] = dc.field(default_factory=dict)   # directives (fw_ii, ...)
    # a loop whose body doesn't wait, with a static trip count: at most ``trip``
    # iterations. The front end keeps it as a loop for an engine to unroll,
    # fold or pipeline (proc.unroll.unroll_loops restores the unrolled form)
    trip: Optional[int] = None


@dc.dataclass(eq=False)
class Break:
    pass


@dc.dataclass(eq=False)
class Continue:
    pass


@dc.dataclass(eq=False)
class Await:
    cond: Optional[Term] = None  # None: the next clock edge
    initial: bool = False
    label: str = ""
    loc: str = ""
    # terms whose value the outside observes while the process waits here:
    # read by a continuous assignment to a net with
    # ``attrs["fw_observed_at_awaits"]``, which is observed only at the
    # awaits that list it (a put's data pin, valid only while the put waits)
    observe: List[Term] = dc.field(default_factory=list)


@dc.dataclass(eq=False)
class Region:
    """Code in one timing context: ``timed`` (program order is cycle order)
    or untimed (ordered only by its dependencies). A front end wraps a
    region round inlined code whose context differs from its caller's."""
    timed: bool
    body: List["Stmt"] = dc.field(default_factory=list)
    origin: str = ""             # e.g. the subroutine it came from
    # set on a timed region that untimed code entered through a call (the API
    # method, e.g. 'wb_proto_if.access'): to a scheduler, one event of unknown
    # latency that it must not split or move code into
    call: str = ""
    # set on a region that is one call from the process's own object to
    # another object (a port, an export, a channel): the call as the source
    # wrote it, so an emitter can write it back as a call (CallSite)
    site: Optional["CallSite"] = None


@dc.dataclass(eq=False)
class CallSite:
    """A call kept as a call: ``ret = recv.method(args...)``.

    ``recv`` is the receiver's path from the process's object in source
    syntax (``wb.t``; empty for the object itself). ``args`` has one entry per
    formal, in order: for an input, its value (a term over vars of the caller,
    evaluated at the call); for an output (``dirs`` ``out``/``inout``/``ref``),
    the var that holds what the call wrote, read after the region; ``None``
    for a defaulted argument. ``ret`` is the var holding the return value.
    The region's body is the call inlined; an engine that splits it drops
    the site."""
    recv: str
    method: str
    args: List[Optional[Term]] = dc.field(default_factory=list)
    dirs: List[str] = dc.field(default_factory=list)
    ret: Optional["Var"] = None


@dc.dataclass(eq=False)
class Par:
    """Timed code's ``fork ... join`` (``kind="all"``): every branch starts in
    the cycle the block is reached; what follows runs in the cycle the last
    branch finishes. ``proc.par.expand_par`` (run by the lowering) turns it
    into one process's code."""
    kind: str = "all"
    branches: List[List["Stmt"]] = dc.field(default_factory=list)
    loc: str = ""


@dc.dataclass(eq=False)
class Lock:
    """A hazard-lock operation on a resource, after PDL (fw-hdl's
    ``fw_resource``): ``reserve`` (``rw`` "r" or "w") records the order,
    ``block`` waits until the access is safe, ``release`` commits; ``access``
    marks a use of the state the resource guards (a call through a guarded
    port). ``key`` selects the part of the resource (an address or index);
    None is the whole resource, and on ``access`` any key.

    Without overlapping iterations a lock never waits: the lowering checks the
    operations' order (``proc.lockcheck``) and then erases them."""
    op: str
    res: str
    key: Optional[Term] = None
    rw: str = ""
    loc: str = ""


Stmt = Union[Assign, If, Loop, Break, Continue, Await, Region, Par, Lock]


@dc.dataclass(eq=False)
class Proc:
    name: str
    body: List[Stmt]
    priority: int = 0
    origin: str = ""
    # combinational: no awaits; the body runs whenever what it reads changes,
    # and every var it writes is a net with the body's final value. Each such
    # var must be written on every path before it is read (else: a latch)
    comb: bool = False
    # a process of class code: the object it runs on (as on Var.obj) and the
    # task whose loop it is ('<class>.<task>', the class that declares it)
    obj: str = ""
    task: str = ""
    # the timing context of the process's own code: False for untimed class
    # code, whose cycles an engine places (proc.sched); True for timed code
    # and for IR from a front end that has no untimed code
    timed: bool = True
    # statements every clock edge of the process runs right after it (the
    # crossings' update, proc.from_core): an engine that adds an edge
    # (sched.random.insert_edges) adds a copy of them after it too
    edge_update: List[Stmt] = dc.field(default_factory=list)


def copy_update(upd: List[Stmt]) -> List[Stmt]:
    """A fresh copy of a process's edge update (``Proc.edge_update``)."""
    return [dc.replace(u) if not isinstance(u, If)
            else If(u.cond, list(u.then), list(u.orelse), u.loc, True) for u in upd]


@dc.dataclass(eq=False)
class Conn:
    port: str
    var: Optional[Var] = None    # connected var (whole)
    term: Optional[Term] = None  # or an input expression
    direction: str = "in"


@dc.dataclass(eq=False)
class Instance:
    module: str
    name: str
    params: Dict[str, object] = dc.field(default_factory=dict)
    conns: List[Conn] = dc.field(default_factory=list)


@dc.dataclass(eq=False)
class Port:
    name: str
    w: int
    direction: str               # 'in' | 'out'
    var: Var


@dc.dataclass(eq=False)
class Design:
    name: str
    clock: Var
    reset: Optional[Var]
    ports: List[Port] = dc.field(default_factory=list)
    vars: List[Var] = dc.field(default_factory=list)
    procs: List[Proc] = dc.field(default_factory=list)
    assigns: List[Assign] = dc.field(default_factory=list)
    instances: List[Instance] = dc.field(default_factory=list)
    # set by an engine (proc.sched) on what it returns: its name. The design
    # is then timed; what's left to the lowering is to expand Par and drop
    # the call regions (sched.finish)
    scheduled: str = ""

    def var(self, name: str) -> Var:
        for v in self.vars:
            if v.name == name:
                return v
        raise KeyError(name)


def dump(d: Design) -> str:
    """A readable listing of a design (for debugging and golden tests)."""
    out: List[str] = [f"design {d.name}  clock={d.clock.name} reset={d.reset.name if d.reset else None}"]
    for v in d.vars:
        shown = {k: x for k, x in v.attrs.items() if not k.startswith("fw_fact_")}
        at = f"  {_attrs(shown)}" if shown else ""
        out.append(f"  {v.kind:4} {v.name}[{v.w}] = {v.init:#x}{at}    // {v.origin}")
    for a in d.assigns:
        out.append(f"  assign {a.var.name} = {a.value!r}")
    for i in d.instances:
        cs = ", ".join(f".{c.port}({c.var.name if c.var else c.term!r})" for c in i.conns)
        out.append(f"  {i.module} {i.name}({cs})")
    for p in d.procs:
        out.append(f"  proc {p.name} (priority {p.priority})")
        _dump_stmts(p.body, out, 4)
    return "\n".join(out)


def _dump_stmts(stmts: List[Stmt], out: List[str], ind: int) -> None:
    sp = " " * ind
    for s in stmts:
        if isinstance(s, Assign):
            out.append(f"{sp}{s.var.name} {'<=' if s.nb else '='} {s.value!r}")
        elif isinstance(s, If):
            out.append(f"{sp}if {s.cond!r}")
            _dump_stmts(s.then, out, ind + 2)
            if s.orelse:
                out.append(f"{sp}else")
                _dump_stmts(s.orelse, out, ind + 2)
        elif isinstance(s, Loop):
            at = f" {_attrs(s.attrs)}" if s.attrs else ""
            tr = f" trip={s.trip}" if s.trip is not None else ""
            out.append(f"{sp}loop pre={s.pre!r} post={s.post!r}{tr}{at}")
            _dump_stmts(s.body, out, ind + 2)
        elif isinstance(s, Await):
            what = "edge" if s.cond is None else f"until {s.cond!r}"
            out.append(f"{sp}await {what}{' INITIAL' if s.initial else ''}  {s.label}")
        elif isinstance(s, Region):
            call = f"  call {s.call}" if s.call else ""
            if s.site is not None:
                c = s.site
                args = ", ".join("-" if a is None else f"{d} {a!r}" if d != "in" else repr(a)
                                 for a, d in zip(c.args, c.dirs))
                ret = f"{c.ret.name} = " if c.ret is not None else ""
                call += f"  at {ret}{c.recv + '.' if c.recv else ''}{c.method}({args})"
            out.append(f"{sp}region {'timed' if s.timed else 'untimed'}  {s.origin}{call}")
            _dump_stmts(s.body, out, ind + 2)
        elif isinstance(s, Par):
            out.append(f"{sp}fork (join {s.kind})")
            for i, b in enumerate(s.branches):
                out.append(f"{sp}  branch {i}")
                _dump_stmts(b, out, ind + 4)
        elif isinstance(s, Lock):
            key = f"[{s.key!r}]" if s.key is not None else ""
            rw = f" {s.rw}" if s.rw else ""
            out.append(f"{sp}{s.op} {s.res}{key}{rw}")
        elif isinstance(s, Break):
            out.append(f"{sp}break")
        elif isinstance(s, Continue):
            out.append(f"{sp}continue")


def _attrs(a: Dict[str, object]) -> str:
    return "(* " + ", ".join(k if v is True else f"{k}={v!r}" for k, v in a.items()) + " *)"
