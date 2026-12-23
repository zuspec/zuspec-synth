"""Split of a G-form put that drives its pins from state (depth ``=0s``).

``aw.load(item)`` with no buffer (loans.put_from_state) makes the loading
action wait for ``aw.ready``, and with it everything that follows from the
action: a write engine whose data beats start after its AW action never
offers W to a subordinate that takes W before AW. :func:`split_put` cuts
the loading action A of port ``c`` in two::

    A        : guard without c.room, && !p     body without the load and D;  p <= 1
    A_taken  : p && c.room                     c.load(item);  D;             p <= 0

``p`` (``<A>_pend``) is valid. D are the writes of A to what the item
reads, and to what those writes read (fixpoint): the item is held in its
own registers until it is taken, so no copy of it is made. Every other
action that writes such a register, or reads one whose write is delayed,
waits for ``!p``. The new block is then checked like any other from-state
put (loans.put_from_state: valid and item hold until taken).

Two questions are answered on an abstract model of the guards
(:class:`_Model`: 1-bit state exact where it is written with constants,
every other guard atom free, so it allows more than the hardware does):

* does anything wait on A? An action that loads another put port can fire
  while ``c`` does not take the item, and its guard reads something A
  changed. If not, the block stays as it is, and costs no flag;
* does an added wait hold back another put port the same way? Then the
  split is refused. A load for a *later* command does not count: where the
  waiting action works on an item it leaves in its channel, what follows
  the pop of that item is the next command's (a read engine whose next
  command waits for the read address before it).

Refused (block unchanged, reason returned) also when the item or D reads a
channel, when an action that writes the item's registers can fire together
with A (the item is read a cycle later than in the source), and when an
action that now waits conflicts with one that does not and could fire with
it (the source fires them together, on the same state)."""
from __future__ import annotations

import copy
import dataclasses as dc
import itertools
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import zuspec.ir.core as ir
from zuspec.ir.core.data_type import DataTypeInt

from .loans import _and, _calls, _conj, _ev, _norm, _path, _root, put_from_state
from .precompute import _key, _map, _nb, _ref, _visit

MAX_FREE = 14           # free guard atoms enumerated per flag state
MAX_FLAGS = 12


class SplitRefused(Exception):
    pass


def _state(blk) -> Dict[str, object]:
    return {s.target.name: s.ir_type for s in blk.body if isinstance(s, ir.StmtAnnAssign)}


def _acts(blk) -> Dict[str, ir.StmtIf]:
    return {s.pragmas["fw_action"]: s for s in blk.body
            if isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas}


def _names(x) -> Set[str]:
    out: Set[str] = set()
    _visit(x, lambda y: out.add(y.name) if isinstance(y, ir.ExprRefLocal) else None)
    return out


def _is_nb(s) -> bool:
    return isinstance(s, ir.StmtAssign) and bool(s.pragmas.get("nonblocking"))


def _writes(stmts, names) -> Set[str]:
    """State written by non-blocking assignments in *stmts*."""
    out: Set[str] = set()
    _visit(stmts, lambda y: out.update({_root(t) for t in y.targets} & names) if _is_nb(y) else None)
    return out


def _reads(stmts, names) -> Set[str]:
    """State read in *stmts* (an expression or statements): not the plain
    target of an assignment, but the index of an indexed one."""
    out: Set[str] = set()

    def go(x):
        if isinstance(x, list):
            for y in x:
                go(y)
        elif isinstance(x, ir.StmtAssign):
            go(x.value)
            for t in x.targets:
                if not isinstance(t, ir.ExprRefLocal):
                    out.update((_names(t) - {_root(t)}) & names)
        elif isinstance(x, ir.StmtAnnAssign):
            go(x.value)
        elif isinstance(x, ir.Stmt):
            for f in dc.fields(x):
                go(getattr(x, f.name))
        elif dc.is_dataclass(x) and not isinstance(x, (type, ir.DataType)):
            out.update(_names(x) & names)
    go(stmts)
    return out


def _chans(x, meths=("has", "item", "room", "pop", "load")) -> Set[Tuple[str, str]]:
    return {(c.func.value.elements[0].name, c.func.attr) for c in _calls(x)
            if c.func.attr in meths}


# -- the guard model --------------------------------------------------------

class _Model:
    """Which actions can fire, by the flags in the guards."""

    def __init__(self, blk):
        st = _state(blk)
        self.names = set(st)
        self.acts = _acts(blk)
        used = set().union(*(_names(a.test) for a in self.acts.values()))
        self.flags = [n for n, t in st.items() if n in used
                      and isinstance(t, DataTypeInt) and t.bits == 1]
        if len(self.flags) > MAX_FLAGS:
            raise SplitRefused(f"more than {MAX_FLAGS} flags in the guards")
        self.atoms: Dict = {}
        self.fid = {self.atoms.setdefault(_key(_ref(n)), len(self.atoms)): i
                    for i, n in enumerate(self.flags)}
        self.guard = {n: _norm(_map(a.test, self._flag_cmp), self.atoms)
                      for n, a in self.acts.items()}
        self.upd = {n: self._updates(a.body) for n, a in self.acts.items()}
        self.wr = {n: _writes(a.body, self.names) for n, a in self.acts.items()}
        self.memo: Dict = {}
        r = self._updates(blk.reset_body or [])
        self.start = {v for v in itertools.product((False, True), repeat=len(self.flags))
                      if all(r.get(i, {v[i]}) >= {v[i]} for i in range(len(v)))}

    def _flag_cmp(self, y):
        """``f == 1'b0`` as ``!f``"""
        if isinstance(y, ir.ExprCompare) and len(y.ops) == 1 \
                and y.ops[0] in (ir.CmpOp.Eq, ir.CmpOp.NotEq) \
                and isinstance(y.left, ir.ExprRefLocal) and y.left.name in self.flags \
                and isinstance(y.comparators[0], ir.ExprConstant) \
                and y.comparators[0].value in (0, 1):
            pol = bool(y.comparators[0].value) == (y.ops[0] == ir.CmpOp.Eq)
            return y.left if pol else ir.ExprUnary(op=ir.UnaryOp.Not, operand=y.left)
        return None

    def _updates(self, stmts) -> Dict[int, Set[Optional[bool]]]:
        """flag -> the values *stmts* may leave in it (None: as it was)"""
        out: Dict[int, Set[Optional[bool]]] = {}

        def go(ss, top):
            for s in ss:
                if isinstance(s, ir.StmtAssign):
                    for t in s.targets:
                        if _root(t) in self.flags:
                            i = self.flags.index(_root(t))
                            c = s.value.value if isinstance(s.value, ir.ExprConstant) \
                                and isinstance(t, ir.ExprRefLocal) else None
                            v = {bool(c)} if isinstance(c, (bool, int)) else {False, True}
                            out[i] = v if top else out.get(i, {None}) | v
                else:
                    for fl in ("body", "orelse"):
                        sub = getattr(s, fl, None)
                        if isinstance(sub, list):
                            go(sub, False)
        go(stmts, True)
        return out

    def _pe(self, f, v):
        """*f* with the flags *v* put in: True, False or what is left"""
        t = f[0]
        if t == "const":
            return f[1]
        if t == "atom":
            i = self.fid.get(f[1])
            return f if i is None else v[i]
        if t == "not":
            x = self._pe(f[1], v)
            return (not x) if isinstance(x, bool) else ("not", x)
        xs = [self._pe(x, v) for x in f[1]]
        z = t == "or"                               # the value that decides
        if any(x is z for x in xs):
            return z
        xs = [x for x in xs if not isinstance(x, bool)]
        return (t, xs) if xs else not z

    def fires(self, v, no_room: Optional[str] = None) -> Set[FrozenSet[str]]:
        """The sets of actions that can fire together in flag state *v*
        (*no_room*: a put port that has no room)."""
        k = (v, no_room)
        if k in self.memo:
            return self.memo[k]
        gs = {n: self._pe(g, v) for n, g in self.guard.items()}
        ids: Set[int] = set()

        def at(f):
            if f[0] == "atom":
                ids.add(f[1])
            elif f[0] == "not":
                at(f[1])
            elif f[0] in ("and", "or"):
                for x in f[1]:
                    at(x)
        for g in gs.values():
            if not isinstance(g, bool):
                at(g)
        off = {i for key, i in self.atoms.items() if i in ids and no_room is not None
               and key == self._room(no_room)}
        free = sorted(ids - off)
        if len(free) > MAX_FREE:
            raise SplitRefused(f"the guards have more than {MAX_FREE} conditions to try")
        out = set()
        for bits in itertools.product((False, True), repeat=len(free)):
            val = dict(zip(free, bits))
            val.update({i: False for i in off})
            out.add(frozenset(n for n, g in gs.items()
                              if (g if isinstance(g, bool) else _ev(g, val))))
        self.memo[k] = out
        return out

    @staticmethod
    def _room(port):
        return _key(ir.ExprCall(func=ir.ExprAttribute(value=ir.ExprHierarchical(
            elements=[ir.ExprHierarchicalElem(name=port)]), attr="room"), args=[]))

    def next(self, v, fired) -> Set[tuple]:
        cur = [{x} for x in v]
        for n in self.acts:                         # source order: the last write wins
            if n in fired:
                for i, u in self.upd[n].items():
                    cur[i] = set().union(*(cur[i] if x is None else {x} for x in u))
        return set(itertools.product(*cur))

    def closure(self, start, no_room=None, last=frozenset()) -> Set[tuple]:
        """States reachable from *start*; nothing follows an action in *last*."""
        seen, work = set(start), list(start)
        while work:
            v = work.pop()
            for s in self.fires(v, no_room):
                if s & last:
                    continue
                for w in self.next(v, s) - seen:
                    seen.add(w)
                    work.append(w)
        return seen

    def after(self, act, states, no_room=None) -> Set[tuple]:
        return {w for v in states for s in self.fires(v, no_room) if act in s
                for w in self.next(v, s)}

    def together(self, a, b, states, no_room=None) -> bool:
        return any(a in s and b in s for v in states for s in self.fires(v, no_room))

    def waits(self, act, port, states, one_cmd=False) -> Optional[Tuple[str, str]]:
        """(action, put port): the action loads another put port, can fire
        after *act* while *port* has no room, and its guard reads something
        *act* changed, directly or through actions that fire in between.
        With *one_cmd*, the pop of an item that *act* reads and leaves in its
        channel ends the command: what comes after it is not looked at."""
        body = self.acts[act].body
        cmd = ({c for c, _ in _chans(body, ("item",))}
               - {c for c, _ in _chans(body, ("pop",))})
        last = frozenset(n for n, a in self.acts.items() if one_cmd and n != act and any(
            isinstance(s, ir.StmtExpr) and _chans(s, ("pop",)) & {(c, "pop") for c in cmd}
            for s in a.body))
        for c, _ in sorted(_chans(body, ("load",))):
            if c != port:
                return act, c
        can = set()
        for v in self.closure(self.after(act, states), port, last):
            for s in self.fires(v, port):
                can |= s
        taint = self.wr[act] | {("ch", c) for c, _ in _chans(body, ("pop", "load")) if c != port}

        def hit(x):
            return bool((_reads(x, self.names) | {("ch", c) for c, m in _chans(x)
                                                  if m in ("has", "item", "room")}) & taint)
        grew = True
        while grew:
            grew = False
            for n in can - last:
                a = self.acts[n]
                w = self.wr[n] | {("ch", c) for c, _ in _chans(a.body, ("pop", "load"))}
                if not w <= taint and (hit(a.test) or hit(a.body)):
                    taint |= w
                    grew = True
        for n in self.acts:
            ld = sorted(c for c, _ in _chans(self.acts[n].body, ("load",)) if c != port)
            if n in can and ld and hit(self.acts[n].test):
                return n, ld[0]
        return None


# -- the rewrite ------------------------------------------------------------

def _slice(stmts, keep, names) -> Tuple[list, Set[str]]:
    """The statements *keep* selects, with the ifs around them and the
    definitions of the locals they read; and the state all of that reads."""
    need: Set[str] = set()                          # locals

    def cut(ss):
        out = []
        for s in ss:
            if isinstance(s, ir.StmtAnnAssign):
                if s.target.name in need:
                    out.append(s)
            elif isinstance(s, ir.StmtIf):
                b, e = cut(s.body), cut(s.orelse or [])
                if b or e:
                    out.append(dc.replace(s, body=b, orelse=e))
            elif isinstance(s, ir.StmtAssign) and not _is_nb(s):
                if {_root(t) for t in s.targets} & need:
                    out.append(s)
            elif keep(s):
                out.append(s)
        return out
    while True:
        got = cut(stmts)
        used = _names(got) - names
        if used <= need:
            return got, _reads(got, names)
        need |= used


def _check_stmts(act, stmts):
    for s in stmts:
        if isinstance(s, ir.StmtIf):
            _check_stmts(act, s.body)
            _check_stmts(act, s.orelse or [])
        elif not isinstance(s, (ir.StmtAssign, ir.StmtAnnAssign, ir.StmtExpr, ir.StmtPass)):
            raise SplitRefused(f"{act} has a {type(s).__name__}, which cannot be divided")


def split_put(blk, port: str):
    """``(block, None)``: the block with *port*'s loading action split (a new
    block; *blk* is not changed), or *blk* itself when nothing waits on that
    action; ``(blk, reason)`` when something does and it cannot be split."""
    try:
        return _split(blk, port), None
    except SplitRefused as e:
        return blk, f"{port}: {e}"


def _split(blk, port):
    names = set(_state(blk))
    acts = _acts(blk)
    sites = [(n, c) for n, a in acts.items() for c in _calls(a.body, port, "load")]
    if len(sites) != 1 or len(sites[0][1].args) != 1:
        return blk                                  # put_from_state has the reason
    act, call = sites[0]
    a = acts[act]
    is_load = lambda s: isinstance(s, ir.StmtExpr) and s.expr is call
    if _path(a.body, is_load) != []:
        return blk
    room = [c for c in _conj(a.test) if _key(c) == _Model._room(port)]
    if not room:
        return blk
    fields: List = []
    _visit([blk.body, blk.reset_body or []],
           lambda y: fields.append(y) if isinstance(y, ir.ExprRefField) else None)
    if fields:
        raise SplitRefused("the module's state is shared between threads")
    m = _Model(blk)
    reach = m.closure(m.start)
    w = m.waits(act, port, reach)
    if w is None:
        return blk
    if len(_calls([[x.test, x.body] for x in acts.values()], port)) != len(room) + 1:
        raise SplitRefused(f"{port} is also read outside the guard and the load of {act}")
    _check_stmts(act, a.body)

    # what waits with the item: the load, and the writes of what it reads
    delayed: Set[str] = set()

    def late(s):
        return is_load(s) or (_is_nb(s) and bool({_root(t) for t in s.targets} & delayed))
    while True:
        part, regs = _slice(a.body, late, names)
        d = _writes(part, names) | (_writes(a.body, names) & regs)
        if d == delayed:
            break
        delayed = d
    regs |= delayed
    ch = sorted(f"{c}.{x}" for c, x in _chans(part) if (c, x) != (port, "load"))
    if ch:
        raise SplitRefused(f"the item, or what {act} writes to its registers, uses {ch[0]}")
    now, _ = _slice(a.body, lambda s: not late(s), names)

    held = m.closure(m.after(act, reach), port)     # flag states while the item waits
    gated = []
    for n, x in acts.items():
        if n == act:
            continue
        over = m.wr[n] & regs
        if over and m.together(act, n, reach):
            raise SplitRefused(f"{n} may change {sorted(over)[0]}, which the item is read from, "
                               f"in the cycle {act} fires")
        rd = _reads([x.test, x.body], names) & delayed
        if not over and not rd:
            continue
        gated.append(n)
        if not any(n in s for v in held for s in m.fires(v, port)):
            continue
        c = m.waits(n, port, held, one_cmd=True)
        if c is not None:
            why = (f"it reads {sorted(rd)[0]}, which {act} may write only once {port} is taken" if rd else
                   f"it writes {sorted(over)[0]}, which the waiting item is read from")
            raise SplitRefused(
                f"{n} would have to wait for {port} ({why}), and so would the load of {c[1]}"
                + ("" if c[0] == n else f" in {c[0]}")
                + f"; precompute of {act} may remove this")
    for n in gated:
        # an action that waits must be one the source may also delay
        if acts[n].pragmas.get("fw_recompute"):
            continue
        env = {c for g in _conj(acts[n].test) for c, k in _chans(g, ("has", "room"))
               if _key(g) == _key(_calls(g, c, k)[0])}
        rn, wn = _reads([acts[n].test, acts[n].body], names), m.wr[n]
        for u in acts:
            if u in gated or u == act:
                continue
            ru = _reads([acts[u].test, acts[u].body], names)
            if not ((wn & (ru | m.wr[u])) | (rn & m.wr[u])):
                continue
            if env - {c for c, _ in _chans([acts[u].test, acts[u].body])}:
                continue                            # its channel may be late in the source too
            if m.together(n, u, held, port):
                raise SplitRefused(f"{n} would have to wait for {port}, but fires together with {u}, "
                                   "and one uses what the other writes")

    taken_names = names | set(acts) | set().union(*(_names(x) for x in acts.values()))

    def fresh(n):
        while n in taken_names:
            n += "_"
        taken_names.add(n)
        return n
    p, tk = fresh(f"{act}_pend"), fresh(f"{act}_taken")
    one, zero = ir.ExprConstant(value=1), ir.ExprConstant(value=0)
    idle = ir.ExprUnary(op=ir.UnaryOp.Not, operand=_ref(p))
    body = []
    for s in blk.body:
        n = s.pragmas.get("fw_action") if isinstance(s, ir.StmtIf) else None
        if n is None:
            body.append(copy.deepcopy(s))
        elif n == act:
            rest = [c for c in _conj(a.test) if not any(c is r for r in room)]
            body.append(dc.replace(s, test=copy.deepcopy(_and([idle] + rest)),
                                   body=copy.deepcopy(now) + [_nb(p, one)]))
            body.append(ir.StmtIf(test=copy.deepcopy(_and([_ref(p), room[0]])),
                                  body=copy.deepcopy(part) + [_nb(p, zero)], orelse=[],
                                  pragmas={"fw_action": tk}))
        elif n in gated:
            body.append(dc.replace(s, test=copy.deepcopy(_and([idle] + _conj(s.test))),
                                   body=copy.deepcopy(s.body)))
        else:
            body.append(copy.deepcopy(s))
    i0 = next(i for i, s in enumerate(body) if isinstance(s, ir.StmtIf))
    body.insert(i0, ir.StmtAnnAssign(target=_ref(p), annotation=ir.ExprRefUnresolved(name=""),
                                     ir_type=DataTypeInt(bits=1, signed=False)))
    new = dc.replace(blk, body=body,
                     reset_body=copy.deepcopy(list(blk.reset_body or [])) + [_nb(p, zero)])
    why = put_from_state(new, port)[3]
    if why:
        raise SplitRefused(f"after the split, {why}")
    return new
