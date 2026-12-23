"""G-form guarded actions as a ``run()`` task (gpform-frontend-scoping.md §4).

zuspec-fe-sv maps a G-form module (one ``always_ff`` of guarded actions on
the non-blocking rv_if API) to a component with one step block
``ProcBlock(name='actions', kind=STEP)``: state declarations
(``StmtAnnAssign``), then one ``StmtIf`` per action with
``pragmas['fw_action']``; the reset branch is ``reset_body``; ``x <= v``
is a ``StmtAssign`` with ``pragmas['nonblocking']``; ``ch.has``,
``ch.item``, ``ch.room`` are argument-less calls
``ExprCall(ExprAttribute(ExprHierarchical([ch]), m))``, ``ch.load(v)`` and
``ch.pop()`` calls in statements.

:func:`guarded_to_task` rewrites that block into the task the run()
lowering takes (``ProcBlock(name='run', kind=TASK, lower=True)``)::

    <state decls>; <shadow decls x_n>; <snapshot / guard decls>
    <reset_body, as blocking assignments>
    forever {
        h_c = c.has; r_c = c.room; i_c = c.item;     // channel status, once
        x_n = x;                                     // for each x written by <=
        f_k = g_k;                                   // guards, on pre-state
        if (f_k) body_k;    // x <= v  ->  x_n = v; has/room/item -> h/r/i
        x = x_n;                                     // commit: last <= wins
        tick(this);
    }

That is the always_ff's semantics: each cycle every action whose guard
holds on the state before the edge fires, reads see the pre-state, and the
last non-blocking write wins. One pass of the loop is one cycle; a cycle
with no guard true does nothing but tick (the scoping note's idle
``while (!(g1||..||gn)) tick`` is the same cycles and is not emitted).
``load``/``pop`` stay where the action calls them: what they change is not
read again in the pass (the status reads are snapshots).

Errors (:class:`GuardedToTaskError`): a blocking write of a state variable
in an action; two non-blocking-API ops (``load``/``pop``) on one channel
in one action.
"""
from __future__ import annotations

import copy
import dataclasses as dc
from typing import Dict, List, Optional, Set

import zuspec.ir.core as ir
from zuspec.ir.core.data_type import DataTypeComponent, DataTypeInt
from zuspec.ir.core.proc_block import ProcBlock, ProcKind

STATUS = ("has", "room", "item")
OPS = ("load", "pop")


class GuardedToTaskError(Exception):
    pass


def note_buffered_puts(comp: DataTypeComponent) -> None:
    """Records on a P-form module's ``run`` block (ModuleMapper's) the ports
    it puts to, as ``fw_buffered_puts``: rv_if's put returns once the item is
    in the port's buffer, so task_design gives these ports depth 1 unless a
    depth is given. The put of a class component's std port returns when the
    item is taken; its block carries no such note."""
    for b in comp.proc_blocks:
        if b.kind == ProcKind.TASK:
            b.fw_buffered_puts = frozenset(c.path[0] for c in b.port_calls if c.method == "put")


def is_gform(comp: DataTypeComponent) -> bool:
    """*comp*, a module as ModuleMapper maps it, is in the G-form. The front
    end asks this of each module, and of modules only, before it merges the
    blocks into a class component, where the two kinds of run() look the same:
    so the P-form's note is made here (note_buffered_puts)."""
    note_buffered_puts(comp)
    return any(b.name == "actions" and b.kind == ProcKind.STEP
               and any(isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas for s in b.body)
               for b in comp.proc_blocks)


def guarded_to_task(comp: DataTypeComponent, precompute=None, compl=None,
                    opts=None) -> DataTypeComponent:
    """Replaces *comp*'s G-form ``actions`` step block with a ``run`` task
    (in place); returns *comp*. *precompute*: spec of actions to apply the
    precompute move to first (``"comp.action,.."``; default
    ``opts.precompute``, *opts* a ``proc.lower.LowerOptions``, else none).
    *compl*: spec of actions for the complement-counter move, applied after
    precompute (default ``opts.complement``, else none)."""
    from . import precompute as _pc
    if precompute is None:
        precompute = getattr(opts, "precompute", "") or ""
    if compl is None:
        compl = getattr(opts, "complement", "") or ""
    sel = _pc.actions_for(comp.name, precompute)
    csel = _pc.actions_for(comp.name, compl)
    for i, b in enumerate(comp.proc_blocks):
        if b.name == "actions" and b.kind == ProcKind.STEP:
            if sel and getattr(opts, "beat_len", False):
                # 17b: shift after min (passes.beatlen), before precompute
                from .beatlen import beat_len as _bl
                _bl(comp, b, sorted(sel))
            if sel:
                _pc.precompute(comp, b, sorted(sel))
            if csel:
                refused = []
                _pc.complement(comp, b, sorted(csel), refused=refused)
                for r in refused:
                    import logging
                    logging.getLogger(__name__).warning(
                        "complement refused in %s: %s", comp.name, r)
            comp.proc_blocks[i] = gform_task(comp, b)
            # 15.3b: channel-end contract: an Annotation(type_qname="fw_contract",
            # values={"kind": "fixed" | "elastic" | "0,1p,.."}) on the port's
            # api endpoint; ports without one are elastic
            comp.proc_blocks[i].fw_contract = {
                ep.name: a.values.get("kind", "elastic")
                for ep in (comp.api_endpoints or []) for a in (ep.annotations or [])
                if a.type_qname == "fw_contract"}
    return comp


def gform_task(comp: DataTypeComponent, blk: ProcBlock) -> ProcBlock:
    """The ``run`` task of G-form block *blk*, with the verdicts run lowering
    reads: may each put port drive its pins from state (no slot)? The loan
    check needs the actions. The task also keeps *blk* itself (``fw_gform``),
    for the split of a ``=0s`` port (split_puts): the depths are not known
    here."""
    from . import loans as _loans
    puts = sorted({c.func.value.elements[0].name for c in _loans._calls(blk.body, meth="load")})
    pfs = {p: _loans.put_from_state(blk, p) for p in puts}
    t = _task(comp, blk)
    # 14.3b: {port: None | reason}, for a depth `=0s` port
    t.fw_from_state = {p: r[3] for p, r in pfs.items()}
    # 15.2: `=0c`, the load may be under a condition
    t.fw_from_state_c = {p: _loans.put_from_state(blk, p, cond=True)[3] for p in puts}
    # 15.3b: the action that loads each put port (None: not one load site)
    t.fw_put_action = {p: r[0] for p, r in pfs.items()}
    t.fw_gform = copy.deepcopy(blk)
    return t


def split_puts(comp: DataTypeComponent, task: ProcBlock, ports) -> ProcBlock:
    """*task* (guarded_to_task's) with the loading action of each of *ports*
    split where something else waits on it (passes.putsplit); *task* itself
    when none is. A port that would need the split and cannot have it gets
    the reason as its from-state verdict."""
    from .putsplit import split_put
    blk = getattr(task, "fw_gform", None)
    if blk is None:
        return task
    new, bad = blk, {}
    for p in sorted(ports):
        new, why = split_put(new, p)
        if why:
            bad[p] = f"{why} (`=0t` keeps the put as written: its action waits until the item is taken)"
    if new is blk and not bad:
        return task
    if new is blk:
        out = copy.copy(task)
    else:
        # since *blk* was kept, the front end has qualified type names in the
        # task (cmd_t -> pkg::cmd_t), and run lowering may have put
        # attributes on its loop: both are carried over; nothing else may differ
        old = _task(comp, blk).body
        old[-1].annotations = task.body[-1].annotations
        refs: Dict[str, str] = {}
        if not _same_but_refs(old, task.body, refs):
            raise GuardedToTaskError(f"{comp.name}: the task was changed after guarded_to_task: "
                                     f"cannot split the put on {', '.join(sorted(ports))}")
        t = gform_task(comp, new)
        out = copy.copy(task)
        out.body = copy.deepcopy(t.body)
        _rename_refs(out.body, refs)
        out.body[-1].annotations = task.body[-1].annotations
        out.fw_from_state, out.fw_from_state_c = t.fw_from_state, t.fw_from_state_c
        out.fw_put_action, out.fw_gform = t.fw_put_action, t.fw_gform
    out.fw_from_state = {**out.fw_from_state, **bad}
    return out


# -- helpers ----------------------------------------------------------------

def _same_but_refs(a, b, refs: Dict[str, str]) -> bool:
    """*a* equals *b* but for the names of the types referred to; *refs*
    collects those, a's -> b's (one b name for each a name)."""
    if isinstance(a, ir.DataTypeRef) and isinstance(b, ir.DataTypeRef):
        return refs.setdefault(a.ref_name, b.ref_name) == b.ref_name
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same_but_refs(x, y, refs) for x, y in zip(a, b))
    if dc.is_dataclass(a) and not isinstance(a, type):
        return a is b or all(_same_but_refs(getattr(a, f.name), getattr(b, f.name), refs)
                             for f in dc.fields(a))
    return a == b


def _rename_refs(x, refs: Dict[str, str]) -> None:
    if isinstance(x, (list, tuple)):
        for y in x:
            _rename_refs(y, refs)
    elif isinstance(x, ir.DataTypeRef):
        x.ref_name = refs.get(x.ref_name, x.ref_name)
    elif dc.is_dataclass(x) and not isinstance(x, type):
        for f in dc.fields(x):
            _rename_refs(getattr(x, f.name), refs)


def _ref(n: str) -> ir.ExprRefLocal:
    return ir.ExprRefLocal(name=n)


def _decl(n: str, t) -> ir.StmtAnnAssign:
    return ir.StmtAnnAssign(target=_ref(n), annotation=ir.ExprRefUnresolved(name=""),
                            ir_type=copy.deepcopy(t))


def _asg(n: str, v) -> ir.StmtAssign:
    return ir.StmtAssign(targets=[_ref(n)], value=v)


def _chan_call(e):
    """``(channel, method)`` when *e* is a call on a channel port, else None."""
    if isinstance(e, ir.ExprCall) and isinstance(e.func, ir.ExprAttribute) \
            and isinstance(e.func.value, ir.ExprHierarchical) \
            and len(e.func.value.elements) == 1:
        return e.func.value.elements[0].name, e.func.attr
    return None


def _root(t) -> Optional[str]:
    """The variable a write target writes (``x``, ``x[i]``, ``x.f``)."""
    while not isinstance(t, ir.ExprRefLocal):
        v = getattr(t, "value", None)
        if v is None:
            return None
        t = v
    return t.name


def _set_root(t, n: str):
    if isinstance(t, ir.ExprRefLocal):
        return _ref(n)
    return dc.replace(t, value=_set_root(t.value, n))


def _map(x, f):
    """Rebuilds IR *x* bottom-up, replacing each node y by ``f(y)`` (None
    keeps it)."""
    if isinstance(x, list):
        return [_map(y, f) for y in x]
    if dc.is_dataclass(x) and not isinstance(x, (type, ir.DataType)):
        ch = {fl.name: _map(getattr(x, fl.name), f) for fl in dc.fields(x)
              if isinstance(getattr(x, fl.name), (list, ir.Expr, ir.Stmt))}
        y = dc.replace(x, **ch) if ch else x
        r = f(y)
        return y if r is None else r
    return x


def _visit(x, f):
    if isinstance(x, list):
        for y in x:
            _visit(y, f)
    elif dc.is_dataclass(x) and not isinstance(x, (type, ir.DataType)):
        f(x)
        for fl in dc.fields(x):
            _visit(getattr(x, fl.name), f)


# -- the rewrite ------------------------------------------------------------

def _task(comp: DataTypeComponent, blk: ProcBlock) -> ProcBlock:
    state = [s for s in blk.body if isinstance(s, ir.StmtAnnAssign)]
    acts = [s for s in blk.body if isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas]
    other = [s for s in blk.body if s not in state and s not in acts]
    if other:
        raise GuardedToTaskError(f"{comp.name}: actions block has statements that are "
                                 f"neither state declarations nor guarded actions")
    names = {s.target.name for s in state}
    types = {e.name: (e.api_params or {}).get("T") for e in comp.api_endpoints}

    # what the actions use
    status: Dict[str, Set[str]] = {}
    shadow: List[str] = []

    def scan(y):
        cm = _chan_call(y)
        if cm is not None and cm[1] in STATUS:
            if cm[1] == "item" and types.get(cm[0]) is None:
                raise GuardedToTaskError(f"{comp.name}: {cm[0]}.item: item type unknown")
            status.setdefault(cm[0], set()).add(cm[1])
        if isinstance(y, ir.StmtAssign):
            for t in y.targets:
                r = _root(t)
                if r in names:
                    if not y.pragmas.get("nonblocking"):
                        raise GuardedToTaskError(f"{comp.name}: blocking write of state "
                                                 f"variable '{r}' in an action")
                    if r not in shadow:
                        shadow.append(r)
    _visit(acts, scan)
    for a in acts:
        ops: Dict[str, str] = {}

        def op(y, a=a, ops=ops):
            cm = _chan_call(y)
            if cm is not None and cm[1] in OPS:
                if cm[0] in ops:
                    raise GuardedToTaskError(
                        f"{comp.name}: action '{a.pragmas['fw_action']}' does two ops on "
                        f"channel '{cm[0]}' ({ops[cm[0]]}, {cm[1]})")
                ops[cm[0]] = cm[1]
        _visit(a.body, op)

    shadow = [s.target.name for s in state if s.target.name in shadow]   # decl order
    taken = set(names)

    def fresh(n: str) -> str:
        while n in taken:
            n += "_"
        taken.add(n)
        return n

    snap = {(c, m): fresh(f"{c}_{m}") for c in sorted(status) for m in STATUS
            if m in status[c]}
    nxt = {x: fresh(f"{x}_n") for x in shadow}
    flags = [fresh(f"{a.pragmas['fw_action']}_f") for a in acts]
    stype = {s.target.name: s.ir_type for s in state}
    bit = DataTypeInt(bits=1, signed=False)

    def sub_status(y):
        cm = _chan_call(y)
        if cm is not None and cm in snap:
            return _ref(snap[cm])
        return None

    def sub_nb(y):
        if isinstance(y, ir.StmtAssign) and y.pragmas.get("nonblocking"):
            ts = [_set_root(t, nxt[_root(t)]) if _root(t) in nxt else t for t in y.targets]
            p = {k: v for k, v in y.pragmas.items() if k != "nonblocking"}
            return dc.replace(y, targets=ts, pragmas=p)
        return None

    decls = list(state) + [_decl(nxt[x], stype[x]) for x in shadow]
    decls += [_decl(n, types[c] if m == "item" else bit) for (c, m), n in snap.items()]
    decls += [_decl(f, bit) for f in flags]
    def blocking(y):
        if isinstance(y, ir.StmtAssign) and "nonblocking" in y.pragmas:
            return dc.replace(y, pragmas={k: v for k, v in y.pragmas.items()
                                          if k != "nonblocking"})
        return None
    reset = _map(copy.deepcopy(list(blk.reset_body or [])), blocking)
    loop: List[ir.Stmt] = []
    loop += [ir.StmtAssign(targets=[_ref(n)], value=ir.ExprCall(
        func=ir.ExprAttribute(value=ir.ExprHierarchical(elements=[
            ir.ExprHierarchicalElem(name=c)]), attr=m), args=[]))
        for (c, m), n in snap.items()]
    loop += [_asg(nxt[x], _ref(x)) for x in shadow]
    loop += [_asg(f, _map(copy.deepcopy(a.test), sub_status)) for f, a in zip(flags, acts)]
    for f, a in zip(flags, acts):
        body = _map(_map(copy.deepcopy(a.body), sub_status), sub_nb)
        loop.append(ir.StmtIf(test=_ref(f), body=body, orelse=[],
                              pragmas={"fw_action": a.pragmas["fw_action"]}))
    loop += [_asg(x, _ref(nxt[x])) for x in shadow]
    loop.append(ir.StmtExpr(expr=ir.ExprCall(func=_ref("tick"), args=[_ref("this")])))
    body = decls + reset + [ir.StmtWhile(test=ir.ExprConstant(value=True), body=loop, orelse=[])]
    return ProcBlock(name="run", kind=ProcKind.TASK, func="run", body=body, args=[],
                     writes=[], reads=[], xing_uses=[], port_calls=list(blk.port_calls),
                     lower=True)
