"""Loan-time analysis on a G-form ``actions`` block (Anvil's rule 2).

A lowering move that relies on a value holding over several cycles declares
a :class:`Loan`: the expression whose value must hold, the actions at which
the loan opens (the value is captured), and the actions that rely on it
later (users). :func:`check` accepts the loan or refuses it with a reason.

Write sites of the loaned value: non-blocking writes of any state variable
it reads (blocking definitions of locals expanded) and ``ch.pop()`` of any
channel whose held item it reads.

The loan is accepted when a set *H* of guard literals over 1-bit state
flags is inductive for "the literal is true => no write site has fired since
the last opener": each literal in *H* is false after reset; an action that
may make it true is an opener, or fires only under a literal of *H* and is
exclusive with every writer; each write site is exclusive with the literal
or sets it false on its own path. Openers must be exclusive with writers,
and every user must fire only under a literal of *H*. Exclusivity of two
guards is decided by enumerating their atoms (``a != b`` is ``!(a == b)``);
more than 16 atoms counts as not exclusive.

Not covered yet: handshake intervals (valid to acceptance) derived from the
channel protocol itself; a move must declare them as loans."""
from __future__ import annotations

import dataclasses as dc
import itertools
from typing import Dict, List, Optional, Set, Tuple

import zuspec.ir.core as ir

from .precompute import _key, _visit


@dc.dataclass
class Loan:
    what: str                 # for messages, e.g. "complement left: c"
    value: object             # IR expression whose value must hold
    openers: Set[str]         # actions where the value is captured
    users: Set[str]           # actions that rely on it afterwards


def _chan_item(y) -> Optional[str]:
    if isinstance(y, ir.ExprCall) and isinstance(y.func, ir.ExprAttribute) \
            and y.func.attr == "item" and isinstance(y.func.value, ir.ExprHierarchical) \
            and len(y.func.value.elements) == 1:
        return y.func.value.elements[0].name
    return None


def _pop(y) -> Optional[str]:
    if isinstance(y, ir.ExprCall) and isinstance(y.func, ir.ExprAttribute) \
            and y.func.attr == "pop" and isinstance(y.func.value, ir.ExprHierarchical) \
            and len(y.func.value.elements) == 1:
        return y.func.value.elements[0].name
    return None


def sources(blk, value, stype) -> Tuple[Set[str], Set[str]]:
    """(state variables, channels) whose value/held item *value* reads."""
    defs: Dict[str, list] = {}

    def f(y):
        if isinstance(y, ir.StmtAssign) and not y.pragmas.get("nonblocking") \
                and len(y.targets) == 1 and isinstance(y.targets[0], ir.ExprRefLocal):
            defs.setdefault(y.targets[0].name, []).append(y.value)
    _visit(blk.body, f)
    seen: Set[str] = set()
    chans: Set[str] = set()
    work = [value]
    while work:
        e = work.pop()
        rd: Set[str] = set()

        def g(z):
            if isinstance(z, ir.ExprRefLocal):
                rd.add(z.name)
            c = _chan_item(z)
            if c:
                chans.add(c)
        _visit(e, g)
        for n in rd - seen:
            seen.add(n)
            if n not in stype:
                work += defs.get(n, [])
    return {n for n in seen if n in stype}, chans


def _root(t):
    while not isinstance(t, ir.ExprRefLocal) and getattr(t, "value", None) is not None:
        t = t.value
    return t.name if isinstance(t, ir.ExprRefLocal) else None


def _sites(stmts, pred, anc=(), out=None):
    """(stmt, ancestor stmt lists) for each statement matching *pred*."""
    out = [] if out is None else out
    anc = anc + (stmts,)
    for st in stmts:
        if pred(st):
            out.append((st, anc))
        for fl in ("body", "orelse"):
            sub = getattr(st, fl, None)
            if isinstance(sub, list):
                _sites(sub, pred, anc, out)
    return out


# -- guard formulas ---------------------------------------------------------

def _norm(e, atoms):
    """Formula tree: ('and'|'or', [..]), ('not', f), ('atom', i), ('const', b)."""
    if isinstance(e, ir.ExprBool):
        return ("and" if e.op == ir.BoolOp.And else "or", [_norm(v, atoms) for v in e.values])
    if isinstance(e, ir.ExprUnary) and e.op == ir.UnaryOp.Not:
        return ("not", _norm(e.operand, atoms))
    if isinstance(e, ir.ExprConstant) and isinstance(e.value, (bool, int)):
        return ("const", bool(e.value))
    if isinstance(e, ir.ExprCompare) and len(e.ops) == 1 and e.ops[0] in (ir.CmpOp.Eq, ir.CmpOp.NotEq):
        k = ("eq", _key(e.left), _key(e.comparators[0]))
        a = ("atom", atoms.setdefault(k, len(atoms)))
        return a if e.ops[0] == ir.CmpOp.Eq else ("not", a)
    return ("atom", atoms.setdefault(_key(e), len(atoms)))


def _ev(f, v):
    t = f[0]
    if t == "and":
        return all(_ev(x, v) for x in f[1])
    if t == "or":
        return any(_ev(x, v) for x in f[1])
    if t == "not":
        return not _ev(f[1], v)
    if t == "const":
        return f[1]
    return v[f[1]]


def _sat(exprs) -> bool:
    """True unless the conjunction of *exprs* is shown unsatisfiable."""
    atoms: Dict = {}
    fs = [_norm(e, atoms) for e in exprs]
    if len(atoms) > 16:
        return True
    for v in itertools.product((False, True), repeat=len(atoms)):
        if all(_ev(f, v) for f in fs):
            return True
    return False


def _lit(f, pol):
    r = ir.ExprRefLocal(name=f)
    return r if pol else ir.ExprUnary(op=ir.UnaryOp.Not, operand=r)


# -- the check --------------------------------------------------------------

def check(blk, loan: Loan) -> Optional[str]:
    """None when *loan* holds in *blk*, else the reason it is refused."""
    state = [s for s in blk.body if isinstance(s, ir.StmtAnnAssign)]
    stype = {s.target.name for s in state}
    acts = {s.pragmas["fw_action"]: s for s in blk.body
            if isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas}
    regs, chans = sources(blk, loan.value, stype)

    def is_write(st):
        if isinstance(st, ir.StmtAssign) and st.pragmas.get("nonblocking"):
            return any(_root(t) in regs for t in st.targets)
        if isinstance(st, ir.StmtExpr):
            return _pop(st.expr) in chans
        return False
    wsites = [(a, anc) for a, s in acts.items() for _, anc in _sites(s.body, is_write)]
    if not wsites:
        return None
    writers = {a for a, _ in wsites}
    for o in loan.openers:
        if o in writers:
            return f"{loan.what}: opener {o} also changes the value"
        for w in writers:
            if _sat([acts[o].test, acts[w].test]):
                return f"{loan.what}: opener {o} may fire with writer {w}"

    # flags: 1-bit-ish state refs used as guard literals
    flags: Set[str] = set()
    for s in acts.values():
        _visit(s.test, lambda z: flags.add(z.name)
               if isinstance(z, ir.ExprRefLocal) and z.name in stype else None)

    def assigns(stmts, f):
        return _sites(stmts, lambda st: isinstance(st, ir.StmtAssign)
                      and st.pragmas.get("nonblocking") and len(st.targets) == 1
                      and isinstance(st.targets[0], ir.ExprRefLocal) and st.targets[0].name == f)

    def falsifies(st, pol):
        return isinstance(st.value, ir.ExprConstant) and isinstance(st.value.value, (bool, int)) \
            and bool(st.value.value) != pol

    H = {(f, p) for f in flags for p in (True, False)}
    changed = True
    while changed:
        changed = False
        for (f, p) in sorted(H):
            ok = any(falsifies(st, p) for st, anc in assigns(blk.reset_body or [], f)
                     if len(anc) == 1)
            for a, s in acts.items():
                if not ok:
                    break
                if any(not falsifies(st, p) for st, _ in assigns(s.body, f)) and a not in loan.openers:
                    ok = a not in writers \
                        and any(not _sat([s.test, ir.ExprUnary(op=ir.UnaryOp.Not, operand=_lit(*l))])
                                for l in H) \
                        and all(not _sat([s.test, acts[w].test]) for w in writers)
            for w, anc in wsites:
                if not ok:
                    break
                if _sat([acts[w].test, _lit(f, p)]):
                    ok = any(isinstance(st, ir.StmtAssign) and st.pragmas.get("nonblocking")
                             and len(st.targets) == 1 and isinstance(st.targets[0], ir.ExprRefLocal)
                             and st.targets[0].name == f and falsifies(st, p)
                             for lst in anc for st in lst)
            if not ok:
                H.discard((f, p))
                changed = True
    for u in sorted(loan.users):
        if not any(not _sat([acts[u].test, ir.ExprUnary(op=ir.UnaryOp.Not, operand=_lit(*l))])
                   for l in H):
            ws = ", ".join(sorted(writers))
            return f"{loan.what}: user {u} may fire after a write ({ws}) without a new opener"
    return None


# -- handshake interval: a put port driven from state (14.3b) ---------------

def _conj(e) -> list:
    if isinstance(e, ir.ExprBool) and e.op == ir.BoolOp.And:
        return [y for v in e.values for y in _conj(v)]
    return [e]


def _and(xs):
    if not xs:
        return ir.ExprConstant(value=True)
    return xs[0] if len(xs) == 1 else ir.ExprBool(op=ir.BoolOp.And, values=list(xs))


def _calls(e, port=None, meth=None) -> list:
    out = []

    def f(y):
        if isinstance(y, ir.ExprCall) and isinstance(y.func, ir.ExprAttribute) \
                and isinstance(y.func.value, ir.ExprHierarchical):
            c, m = y.func.value.elements[0].name, y.func.attr
            if (port is None or c == port) and (meth is None or m == meth):
                out.append(y)
    _visit(e, f)
    return out


def implied(blk, flag: str) -> list:
    """Guard atoms *a* with ``flag => a`` proven by induction: reset clears
    *flag*; each action setting it has *a* as a guard conjunct and does not
    write *a*'s sources; each action writing them is exclusive with the
    setters and clears *flag* on its own path or fires only while it is
    false. Returned as formulas ``!flag || a``."""
    state = [s for s in blk.body if isinstance(s, ir.StmtAnnAssign)]
    stype = {s.target.name for s in state}
    acts = {s.pragmas["fw_action"]: s for s in blk.body
            if isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas}

    def nb(st, n):
        return isinstance(st, ir.StmtAssign) and st.pragmas.get("nonblocking") \
            and any(_root(t) == n for t in st.targets)

    def const(st):
        v = st.value
        return bool(v.value) if isinstance(v, ir.ExprConstant) and isinstance(v.value, (bool, int)) else None
    if not any(len(anc) == 1 and const(st) is False
               for st, anc in _sites(blk.reset_body or [], lambda s: nb(s, flag))):
        return []
    setters = {}
    for a, s in acts.items():
        ws = [st for st, _ in _sites(s.body, lambda y: nb(y, flag))]
        if any(const(st) is None for st in ws):
            return []                          # flag <= expr: not tracked
        if any(const(st) for st in ws):
            setters[a] = s
    if not setters:
        return []
    keys = None
    for s in setters.values():
        k = {_key(c): c for c in _conj(s.test)}
        keys = k if keys is None else {x: v for x, v in keys.items() if x in k}
    out = []
    for atom in (keys or {}).values():
        if _calls(atom):
            continue
        regs, chans = sources(blk, atom, stype)
        if flag in regs or chans:
            continue

        def writes(st):
            return isinstance(st, ir.StmtAssign) and st.pragmas.get("nonblocking") \
                and any(_root(t) in regs for t in st.targets)
        ok = True
        for a, s in acts.items():
            if not _sites(s.body, writes):
                continue
            if a in setters or any(_sat([s.test, t.test]) for t in setters.values()):
                ok = False
            elif _sat([s.test, _lit(flag, True)]) and not any(
                    len(anc) == 1 and const(st) is False for st, anc in _sites(s.body, lambda y: nb(y, flag))):
                ok = False
            if not ok:
                break
        if ok:
            out.append(ir.ExprBool(op=ir.BoolOp.Or, values=[_lit(flag, False), atom]))
    return out


def put_from_state(blk, port: str, cond: bool = False):
    """14.3b: may put port *port* drive its pins straight from state, with
    no slot (valid = the loading action's guard without ``port.room()``,
    data = the loaded item, ready = room)? AXI: once valid, valid and data
    hold until the handshake. Declared as a :class:`Loan` (value: guard and
    item; opener: any action; user: the loading action) and checked over
    the interval: every other action that may fire while the guard holds
    writes none of its or the item's sources (flag invariants from
    :func:`implied`). Returns ``(action, guard, item, None)`` or
    ``(.., reason)``."""
    acts = {s.pragmas["fw_action"]: s for s in blk.body
            if isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas}
    loads = [(a, c) for a, s in acts.items() for c in _calls(s.body, port, "load")]
    if len(loads) != 1:
        return None, None, None, f"{port}: {len(loads)} load sites (want 1)"
    act, call = loads[0]
    s = acts[act]
    if _calls(s.body, port, "load") != [call] or not call.args:
        return act, None, None, f"{port}: load in {act} not a single item"
    path = _path(s.body, lambda y: isinstance(y, ir.StmtExpr) and y.expr is call)
    if path is None:
        return act, None, None, f"{port}: load in {act} is inside a loop"
    if path and not cond:
        return act, None, None, f"{port}: load in {act} is under a condition"
    state = [x for x in blk.body if isinstance(x, ir.StmtAnnAssign)]
    stype = {x.target.name for x in state}
    pc = [_expand(blk, t, stype) if pol else
          ir.ExprUnary(op=ir.UnaryOp.Not, operand=_expand(blk, t, stype)) for t, pol in path]
    for t in pc:
        rd = set()
        _visit(t, lambda z: rd.add(z.name) if isinstance(z, ir.ExprRefLocal) else None)
        if rd - stype:
            return act, None, None, (f"{port}: condition of the load in {act} reads "
                                     f"{sorted(rd - stype)[0]}, computed in it")
    cs = _conj(s.test)
    room = [c for c in cs if _calls(c, port, "room") and _key(c) == _key(_calls(c, port, "room")[0])]
    if room and pc and _sat([c for c in cs if not any(c is r for r in room)]
                            + [ir.ExprUnary(op=ir.UnaryOp.Not, operand=_and(pc))]):
        room = []                                  # waits for room also when it does not load
    if not room and pc:
        # 15.2: `(D || port.room())` with D false exactly when the load's condition holds
        for c in cs:
            if isinstance(c, ir.ExprBool) and c.op == ir.BoolOp.Or:
                rm = [v for v in c.values if _calls(v, port, "room")
                      and _key(v) == _key(_calls(v, port, "room")[0])]
                d = [v for v in c.values if not any(v is r for r in rm)]
                if len(rm) == 1 and d and not _calls(d, port):
                    dd = d[0] if len(d) == 1 else ir.ExprBool(op=ir.BoolOp.Or, values=d)
                    nd = ir.ExprUnary(op=ir.UnaryOp.Not, operand=dd)
                    ncond = ir.ExprUnary(op=ir.UnaryOp.Not, operand=_and(pc))
                    if not _sat(pc + [dd]) and not _sat([ncond, nd]):
                        room = [c]
                        break
        if not room:
            return act, None, None, (f"{port}: {act} guard does not wait for {port}.room() "
                                     "exactly when it loads (want `(!cond || room)`)")
    rest = [c for c in cs if not any(c is r for r in room)]
    if not room or _calls(rest, port):
        return act, None, None, f"{port}: {act} guard does not use {port}.room() as a conjunct"
    guard, item = _and(rest + pc), call.args[0]
    loan = Loan(what=f"{port} from state", value=[guard, item], openers=set(acts), users={act})
    inv = []
    for c in _conj(guard):
        if isinstance(c, ir.ExprRefLocal) and c.name in stype:
            inv += implied(blk, c.name)
    if not cond:
        if _calls([guard, item]):
            return act, guard, item, f"{port}: valid or item of {act} reads a channel or call"
    else:
        # 15.2: other channels may be read when only this action changes them:
        # a get's has/item until its pop, a put's room until its load
        for c, m in sorted(_reads(blk, loan.value, stype)):
            if c == port or m not in ("has", "item", "room"):
                return act, guard, item, f"{port}: valid or item of {act} reads {c}.{m}()"
            ch = "load" if m == "room" else "pop"
            oth = sorted(a for a, t in acts.items() if a != act and _calls(t.body, c, ch)
                         and _sat([t.test, guard] + inv))
            if oth:
                return act, guard, item, (f"{port}: valid or item of {act} reads {c}.{m}(), "
                                          f"which {oth[0]} may change ({c}.{ch}())")
    regs, chans = sources(blk, loan.value, stype)

    def changes(st):
        if isinstance(st, ir.StmtAssign) and st.pragmas.get("nonblocking"):
            return any(_root(t) in regs for t in st.targets)
        return isinstance(st, ir.StmtExpr) and _pop(st.expr) in chans
    for a, t in acts.items():
        if a in loan.users or not _sites(t.body, changes):
            continue
        if _sat([t.test, guard] + inv):
            return act, guard, item, (f"{loan.what}: {a} may change valid or the item while "
                                      f"{act} waits for room")
    return act, guard, item, None


def _path(stmts, pred):
    """[(test, polarity)] of the ifs around the first statement matching
    *pred*; None when it is inside any other compound statement or absent."""
    for st in stmts:
        if pred(st):
            return []
        if isinstance(st, ir.StmtIf):
            for fl, pol in (("body", True), ("orelse", False)):
                r = _path(getattr(st, fl, None) or [], pred)
                if r is not None:
                    return [(st.test, pol)] + r
        elif any(isinstance(getattr(st, fl, None), list) for fl in ("body", "orelse")):
            if any(_path(getattr(st, fl, None) or [], pred) is not None for fl in ("body", "orelse")):
                return None
    return None


def _reads(blk, value, stype) -> Set[Tuple[str, str]]:
    """(channel, method) of each call *value* reads, blocking definitions of
    locals expanded (as :func:`sources`)."""
    defs: Dict[str, list] = {}

    def f(y):
        if isinstance(y, ir.StmtAssign) and not y.pragmas.get("nonblocking") \
                and len(y.targets) == 1 and isinstance(y.targets[0], ir.ExprRefLocal):
            defs.setdefault(y.targets[0].name, []).append(y.value)
    _visit(blk.body, f)
    seen: Set[str] = set()
    out: Set[Tuple[str, str]] = set()
    work = [value]
    while work:
        e = work.pop()
        rd: Set[str] = set()
        _visit(e, lambda z: rd.add(z.name) if isinstance(z, ir.ExprRefLocal) else None)
        for c in _calls(e):
            out.add((c.func.value.elements[0].name, c.func.attr))
        for n in rd - seen:
            seen.add(n)
            if n not in stype:
                work += defs.get(n, [])
    return out


def _expand(blk, e, stype, depth=8):
    """*e* with each local that has exactly one blocking definition in *blk*
    replaced by that definition (15.2: a load's condition such as
    ``last = out_left == 0; if (last)``)."""
    from .precompute import _map
    defs: Dict[str, list] = {}

    def f(y):
        if isinstance(y, ir.StmtAssign) and not y.pragmas.get("nonblocking") \
                and len(y.targets) == 1 and isinstance(y.targets[0], ir.ExprRefLocal):
            defs.setdefault(y.targets[0].name, []).append(y.value)
    _visit(blk.body, f)
    for _ in range(depth):
        hit = [False]

        def g(z):
            if isinstance(z, ir.ExprRefLocal) and z.name not in stype \
                    and len(defs.get(z.name, [])) == 1:
                hit[0] = True
                return defs[z.name][0]
            return z
        e = _map(e, g)
        if not hit[0]:
            break
    return e
