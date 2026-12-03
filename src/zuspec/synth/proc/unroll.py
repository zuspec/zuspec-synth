"""Unroll the loops a front end kept as loops (``Loop.trip``).

A kept loop has no await in its body and runs at most ``trip`` iterations, all
in one cycle. Unrolling replaces it with straight-line code:

  ``while (pre) body``    ==  ``trip`` copies of ``if (pre) body``
  ``do body while (post)``  ==  ``body`` then ``trip - 1`` copies of ``if (post) body``

which holds because a copy whose guard is false changes nothing, so every later
guard is false too. Constants are propagated through the copies (a loop index
is a constant in each one), so guards on the index fold away. A guard that stays
dynamic (after a `break`) is if-converted into the copy's assignments rather than
kept as a branch, as unrolling in the front end does.

The as-written engine unrolls every kept loop (``pred`` true for all); an
engine that folds or pipelines a loop leaves it for its own lowering.

:func:`unroll_by` unrolls partially: a kept loop of ``trip`` iterations
becomes one of ``trip / k`` whose body is ``k`` copies, the first as written
and copy ``j > 0`` guarded by the loop's condition (``pre``, and ``post``),
by the same argument. Where the full unroll would fold every guard to true
(the loop runs exactly ``trip`` times, as a counted ``for`` does) the copies
are unguarded, so the body is straight-line code an engine can schedule
(B3.3b: the sdc engine picks ``k`` from the period).
"""
from __future__ import annotations

import dataclasses as dc
from typing import Callable, Dict, List, Optional

from . import ir as P
from . import term as T

Env = Dict[str, T.Term]          # var name -> its constant value here


def unroll_loops(d: P.Design, pred: Optional[Callable[[P.Loop], bool]] = None) -> P.Design:
    """A copy of ``d`` with every kept loop for which ``pred`` holds (all, by
    default) unrolled. Other statements are shared, not copied."""
    pred = pred or (lambda _l: True)
    procs = []
    changed = False
    for p in d.procs:
        if _has_kept(p.body, pred):
            procs.append(dc.replace(p, body=_Unroller(d, pred).stmts(p.body, {})))
            changed = True
        else:
            procs.append(p)
    return dc.replace(d, procs=procs) if changed else d


def unroll_by(d: P.Design, k: int, pred: Optional[Callable[[P.Loop], bool]] = None,
              made: Optional[Dict[int, P.Loop]] = None) -> P.Design:
    """A copy of ``d`` with every kept loop for which ``pred`` holds and whose
    trip count ``k`` divides unrolled by ``k`` (the module docstring). Other
    statements are shared; a loop body with a `continue` is refused (it would
    skip the copies after it). *made*, if given, maps ``id`` of each loop
    unrolled to the loop that replaces it."""
    if k < 1:
        raise ValueError("k must be at least 1")
    pred = pred or (lambda _l: True)
    sel = lambda l: k > 1 and l.trip % k == 0 and pred(l)
    procs = []
    changed = False
    for p in d.procs:
        if _has_kept(p.body, sel):
            procs.append(dc.replace(p, body=_Partial(d, sel, k, made).stmts(p.body, {})))
            changed = True
        else:
            procs.append(p)
    return dc.replace(d, procs=procs) if changed else d


def _has_kept(stmts, pred) -> bool:
    for s in stmts:
        if isinstance(s, P.Loop):
            if (s.trip is not None and pred(s)) or _has_kept(s.body, pred):
                return True
        elif isinstance(s, P.If):
            if _has_kept(s.then, pred) or _has_kept(s.orelse, pred):
                return True
        elif isinstance(s, P.Region):
            if _has_kept(s.body, pred):
                return True
        elif isinstance(s, P.Par):
            if any(_has_kept(b, pred) for b in s.branches):
                return True
    return False


class _Unroller:
    def __init__(self, d: P.Design, pred):
        self.pred = pred

    def _sub(self, t: Optional[T.Term], env: Env) -> Optional[T.Term]:
        if t is None or not env:
            return t
        m = {T.var(n, c.w): c for n, c in env.items()}
        return T.substitute(t, m)

    def stmts(self, stmts: List[P.Stmt], env: Env) -> List[P.Stmt]:
        """Copy ``stmts`` with constants propagated in kept-loop bodies, and
        kept loops unrolled. ``env`` is updated to the state after them."""
        out: List[P.Stmt] = []
        for s in stmts:
            self.stmt(s, env, out)
        return out

    def stmt(self, s, env: Env, out: List[P.Stmt]) -> None:
        if isinstance(s, P.Assign):
            v = self._sub(s.value, env)
            out.append(dc.replace(s, value=v) if v is not s.value else s)
            if not s.nb:                  # a nonblocking write is seen next cycle
                if v.is_const:
                    env[s.var.name] = v
                else:
                    env.pop(s.var.name, None)
            return
        if isinstance(s, P.If):
            c = self._sub(s.cond, env)
            if c.is_const:
                out.extend(self.stmts(s.then if c.val else s.orelse, env))
                return
            et, ee = dict(env), dict(env)
            then = self.stmts(s.then, et)
            orelse = self.stmts(s.orelse, ee)
            _join(env, et, ee)
            out.append(dc.replace(s, cond=c, then=then, orelse=orelse))
            return
        if isinstance(s, P.Region):
            out.append(dc.replace(s, body=self.stmts(s.body, env)))
            return
        if isinstance(s, P.Loop):
            if s.trip is not None and self.pred(s):
                self.unroll(s, env, out)
                return
            # a loop over cycles (or one left for an engine): its body runs
            # from an unknown state, so nothing it writes is known after it
            inner: Env = {}
            body = self.stmts(s.body, inner)
            for name in _written(s.body):
                env.pop(name, None)
            out.append(dc.replace(s, body=body))
            return
        if isinstance(s, P.Await):
            env.clear()                    # other processes' writes become visible
            out.append(s)
            return
        if isinstance(s, P.Par):
            # branches run over cycles from the same state
            out.append(dc.replace(s, branches=[self.stmts(b, dict(env)) for b in s.branches]))
            env.clear()
            return
        if isinstance(s, P.Lock) and s.key is not None:
            out.append(dc.replace(s, key=self._sub(s.key, env)))
            return
        out.append(s)                      # Break / Continue / Lock

    def unroll(self, s: P.Loop, env: Env, out: List[P.Stmt]) -> None:
        if _waits(s.body):
            raise ValueError("a loop with a trip count must not wait")
        for k in range(s.trip):
            # the guard of copy k: pre before every iteration, post after
            # every iteration but the last one run
            parts = [g for g in (s.pre, s.post if k > 0 else None) if g is not None]
            g = self._sub(T.and_(*parts), env) if parts else T.ONE
            if g.is_const:
                if not g.val:
                    return
                out.extend(self.stmts(s.body, env))
                continue
            eb = dict(env)
            body = self.stmts(s.body, eb)
            _join(env, eb, dict(env))
            out.extend(_if_convert(body, g))
        # the trip count bounds the loop: its guard after the last copy is false


class _Partial(_Unroller):
    """Constants propagated as :class:`_Unroller` does, to tell whether a
    loop runs exactly ``trip`` times; selected loops unrolled by ``k``."""
    def __init__(self, d: P.Design, pred, k: int, made=None):
        super().__init__(d, pred)
        self.k = k
        self.made = made if made is not None else {}

    def unroll(self, s: P.Loop, env: Env, out: List[P.Stmt]) -> None:
        if _waits(s.body):
            raise ValueError("a loop with a trip count must not wait")
        if _continues(s.body):
            raise ValueError("a partially unrolled loop must not continue")
        exact = self.exact(s, env)
        body: List[P.Stmt] = []
        for j in range(self.k):
            copy = _copy(s.body)
            parts = [g for g in (s.pre, s.post) if g is not None]
            if j == 0 or exact or not parts:
                body.extend(copy)
            else:
                body.append(P.If(cond=T.and_(*parts), then=copy, orelse=[]))
        for name in _written(s.body):      # the loop now runs from an unknown state
            env.pop(name, None)
        new = dc.replace(s, body=body, trip=s.trip // self.k)
        self.made[id(s)] = new
        out.append(new)

    def exact(self, s: P.Loop, env: Env) -> bool:
        """Every guard of the full unroll folds to true from ``env``."""
        e = dict(env)
        for j in range(s.trip):
            parts = [g for g in (s.pre, s.post if j > 0 else None) if g is not None]
            g = self._sub(T.and_(*parts), e) if parts else T.ONE
            if not (g.is_const and g.val):
                return False
            _Unroller(None, lambda _l: True).stmts(s.body, e)
        return True


def _copy(stmts: List[P.Stmt]) -> List[P.Stmt]:
    """Fresh statement objects (terms are shared)."""
    out: List[P.Stmt] = []
    for s in stmts:
        if isinstance(s, P.If):
            out.append(dc.replace(s, then=_copy(s.then), orelse=_copy(s.orelse)))
        elif isinstance(s, (P.Loop, P.Region)):
            out.append(dc.replace(s, body=_copy(s.body)))
        elif isinstance(s, P.Par):
            out.append(dc.replace(s, branches=[_copy(b) for b in s.branches]))
        else:
            out.append(dc.replace(s))
    return out


def _continues(stmts) -> bool:
    """A `continue` of this loop (not of a loop inside it)."""
    for s in stmts:
        if isinstance(s, P.Continue):
            return True
        if isinstance(s, P.If) and (_continues(s.then) or _continues(s.orelse)):
            return True
        if isinstance(s, P.Region) and _continues(s.body):
            return True
    return False


def _if_convert(stmts: List[P.Stmt], g: T.Term) -> List[P.Stmt]:
    """``if (g) stmts`` as straight-line guarded assignments,
    ``v = g ? value : v``, so a run of unrolled copies with dynamic guards
    (a `break`) adds no branches for the lowering to enumerate. A nonblocking
    write keeps the branch (its old value is not the var's current one)."""
    if any(_has_nb(s) for s in stmts):
        return [P.If(cond=g, then=stmts, orelse=[])]
    out: List[P.Stmt] = []
    for s in stmts:
        if isinstance(s, P.Assign):
            out.append(dc.replace(s, value=T.ite(g, s.value, T.var(s.var.name, s.var.w))))
        elif isinstance(s, P.If):
            out.extend(_if_convert(s.then, T.and_(g, s.cond)))
            out.extend(_if_convert(s.orelse, T.and_(g, T.not_(s.cond))))
        elif isinstance(s, P.Region):
            out.append(dc.replace(s, body=_if_convert(s.body, g)))
        else:                               # a loop left for an engine
            out.append(P.If(cond=g, then=[s], orelse=[]))
    return out


def _has_nb(s) -> bool:
    if isinstance(s, P.Assign):
        return s.nb
    if isinstance(s, P.If):
        return any(_has_nb(x) for x in s.then + s.orelse)
    if isinstance(s, (P.Loop, P.Region)):
        return any(_has_nb(x) for x in s.body)
    return False


def _join(env: Env, a: Env, b: Env) -> None:
    """env := the constants a and b agree on."""
    env.clear()
    for n, c in a.items():
        if b.get(n) is c:
            env[n] = c


def _written(stmts) -> set:
    out = set()
    for s in stmts:
        if isinstance(s, P.Assign):
            out.add(s.var.name)
        elif isinstance(s, P.If):
            out |= _written(s.then) | _written(s.orelse)
        elif isinstance(s, (P.Loop, P.Region)):
            out |= _written(s.body)
        elif isinstance(s, P.Par):
            for b in s.branches:
                out |= _written(b)
    return out


def _waits(stmts) -> bool:
    for s in stmts:
        if isinstance(s, P.Await):
            return True
        if isinstance(s, P.If) and (_waits(s.then) or _waits(s.orelse)):
            return True
        if isinstance(s, (P.Loop, P.Region)) and _waits(s.body):
            return True
        if isinstance(s, P.Par) and any(_waits(b) for b in s.branches):
            return True
    return False
