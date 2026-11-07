"""Hazard-lock checks (``Lock`` statements), after PDL, and their erasure.

Every path through a process must take each reservation through

    reserve(key, rw) -> block(key) -> [access] -> release(key)

with write releases on one resource in the order they were reserved, every
``access`` (a call through a port the resource guards) between a block and its
release, and nothing held at the end of a loop iteration (each loop body must
leave the lock state as it found it).

The check enumerates paths through the statement tree. A path carries the
conditions it took (as literals over the terms the ``If`` statements test), so
a reserve under ``c`` matched by a release under the same ``c`` passes, and
the impossible paths (``c`` then ``!c``) are dropped. A literal is forgotten
once the vars it reads may have changed: when this process writes one, and at
an edge for vars other code writes. Keys are compared syntactically
(conservative: two keys that differ as terms are two locks), and no solver is
used.

Without overlapping iterations (the as-written schedule) a lock never waits,
so after the check the lowering erases the operations (``erase_locks``).
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from . import ir as P
from . import term as T

MAX_PATHS = 4096

Entry = Tuple[str, Optional[T.Term], str, str, str]     # res, key, rw, phase, loc
Lit = Tuple[T.Term, bool]


@dc.dataclass(frozen=True)
class _Path:
    held: Tuple[Entry, ...] = ()
    lits: FrozenSet[Lit] = frozenset()
    exit: str = ""              # "", "break", "continue"
    # the branches taken, for messages only (literals are forgotten; this isn't)
    trail: Tuple[str, ...] = dc.field(default=(), compare=False)


def _error(msg: str):
    from .lower import LowerError
    return LowerError(msg)


def has_locks(stmts) -> bool:
    for s in stmts:
        if isinstance(s, P.Lock):
            return True
        if isinstance(s, P.If) and (has_locks(s.then) or has_locks(s.orelse)):
            return True
        if isinstance(s, (P.Loop, P.Region)) and has_locks(s.body):
            return True
        if isinstance(s, P.Par) and any(has_locks(b) for b in s.branches):
            return True
    return False


def check_locks(d: P.Design) -> None:
    """Raise LowerError at the first misuse of a lock in ``d``."""
    writers: Dict[str, Set[str]] = {}
    for p in d.procs:
        for v in _written(p.body):
            writers.setdefault(v, set()).add(p.name)
    for p in d.procs:
        if not has_locks(p.body):
            continue
        own = {v for v, ps in writers.items() if ps == {p.name}}
        _Checker(p.name, own).check(p.body)


def erase_locks(d: P.Design) -> P.Design:
    """A copy of ``d`` without ``Lock`` statements (``d`` itself if none)."""
    if not any(has_locks(p.body) for p in d.procs):
        return d
    return dc.replace(d, procs=[dc.replace(p, body=_erase(p.body)) for p in d.procs])


def _erase(stmts):
    out = []
    for s in stmts:
        if isinstance(s, P.Lock):
            continue
        if isinstance(s, P.If):
            s = dc.replace(s, then=_erase(s.then), orelse=_erase(s.orelse))
        elif isinstance(s, (P.Loop, P.Region)):
            s = dc.replace(s, body=_erase(s.body))
        elif isinstance(s, P.Par):
            s = dc.replace(s, branches=[_erase(b) for b in s.branches])
        out.append(s)
    return out


def _written(stmts, acc: Optional[Set[str]] = None) -> Set[str]:
    acc = set() if acc is None else acc
    for s in stmts:
        if isinstance(s, P.Assign):
            acc.add(s.var.name)
        elif isinstance(s, P.If):
            _written(s.then, acc)
            _written(s.orelse, acc)
        elif isinstance(s, (P.Loop, P.Region)):
            _written(s.body, acc)
        elif isinstance(s, P.Par):
            for b in s.branches:
                _written(b, acc)
    return acc


def _reads(t: T.Term) -> Set[str]:
    return {x.name for x in T.leaves(t) if x.op == "var"}


def _lit(c: T.Term, pol: bool) -> Lit:
    while c.op == "not" and c.w == 1:
        c, pol = c.args[0], not pol
    return c, pol


def _name(e: Entry) -> str:
    res, key = e[0], e[1]
    return f"{res}[{key!r}]" if key is not None else res


class _Checker:
    def __init__(self, proc: str, own: Set[str]):
        self.proc = proc
        self.own = own

    def fail(self, loc: str, msg: str):
        where = f"{loc}: " if loc else ""
        return _error(f"{where}{self.proc}: {msg}")

    def check(self, body: List[P.Stmt]) -> None:
        for p in self.stmts(body, [_Path()]):
            self.leaves_empty(p, "the process ends")

    def leaves_empty(self, p: _Path, when: str) -> None:
        if p.held:
            e = p.held[0]
            raise self.fail(e[4], f"{when} holding {_name(e)} on a path through this "
                                  f"code ({_cond(p)}); release it on every path")

    def stmts(self, stmts: List[P.Stmt], paths: List[_Path]) -> List[_Path]:
        for s in stmts:
            live = [p for p in paths if not p.exit]
            done = [p for p in paths if p.exit]
            if not live:
                break
            paths = done + self.stmt(s, live)
            if len(paths) > MAX_PATHS:
                raise self.fail(getattr(s, "loc", ""),
                                f"more than {MAX_PATHS} paths to check for locks")
        return paths

    def stmt(self, s, paths: List[_Path]) -> List[_Path]:
        if isinstance(s, P.Lock):
            return [self.lock(s, p) for p in paths]
        if isinstance(s, P.Assign):
            n = s.var.name
            return [_forget(p, lambda r: n in r) for p in paths]
        if isinstance(s, P.Await):
            outside = lambda r: bool(r - self.own)
            return [_forget(p, outside) for p in paths]
        if isinstance(s, P.If):
            if not (has_locks(s.then) or has_locks(s.orelse) or
                    _exits(s.then) or _exits(s.orelse)):
                w = _written(s.then + s.orelse)
                return [_forget(p, lambda r: bool(r & w)) for p in paths]
            out: List[_Path] = []
            for pol, body in ((True, s.then), (False, s.orelse)):
                lt = _lit(s.cond, pol)
                if lt[0].op == "const":
                    take = bool(lt[0].val) == lt[1]
                    if take:
                        out.extend(self.stmts(body, paths))
                    continue
                neg = (lt[0], not lt[1])
                say = f"{'' if lt[1] else '!'}{lt[0]!r}"
                sub = [dc.replace(p, lits=p.lits | {lt}, trail=(p.trail + (say,))[-4:])
                       for p in paths if neg not in p.lits]
                out.extend(self.stmts(body, sub))
            return _dedup(out)
        if isinstance(s, P.Region):
            return self.stmts(s.body, paths)
        if isinstance(s, P.Par):
            reserving = [i for i, b in enumerate(s.branches) if _reserves(b)]
            if len(reserving) > 1:
                raise self.fail(s.loc, f"fork branches {reserving[0]} and {reserving[1]} both "
                                       "reserve; reservations in parallel branches have no "
                                       "program order")
            for b in s.branches:
                paths = self.stmts(b, paths)
            return paths
        if isinstance(s, P.Loop):
            return self.loop(s, paths)
        if isinstance(s, P.Break):
            return [dc.replace(p, exit="break") for p in paths]
        if isinstance(s, P.Continue):
            return [dc.replace(p, exit="continue") for p in paths]
        return paths

    def loop(self, s: P.Loop, paths: List[_Path]) -> List[_Path]:
        w = _written(s.body)
        out: List[_Path] = []
        for p in paths:
            entry = _forget(p, lambda r: bool(r & w))
            if not has_locks(s.body):
                out.append(entry)
                continue
            for q in self.stmts(s.body, [entry]):
                if q.held != p.held:
                    extra = [e for e in q.held if e not in p.held]
                    gone = [e for e in p.held if e not in q.held]
                    if extra:
                        e = extra[0]
                        raise self.fail(e[4], f"an iteration of the loop ends holding "
                                              f"{_name(e)} ({_cond(q)}); a loop body must "
                                              "release what it reserves")
                    e = gone[0] if gone else p.held[0]
                    raise self.fail(s.loc if hasattr(s, "loc") else "",
                                    f"a loop body releases {_name(e)}, reserved before the "
                                    "loop; a loop body must leave the locks as it found them")
            out.append(entry)
        return _dedup(out)

    def lock(self, s: P.Lock, p: _Path) -> _Path:
        held = list(p.held)
        i = next((k for k, e in enumerate(held) if e[0] == s.res and e[1] == s.key), None)
        e = held[i] if i is not None else None
        name = _name((s.res, s.key, "", "", ""))
        if s.op == "reserve":
            if e is not None:
                raise self.fail(s.loc, f"reserves {name} twice in one iteration "
                                       f"(first at {e[4] or '?'})")
            held.append((s.res, s.key, s.rw or "w", "reserved", s.loc))
        elif s.op == "block":
            if e is None:
                raise self.fail(s.loc, f"blocks on {name} without reserving it ({_cond(p)})")
            if e[3] == "blocked":
                raise self.fail(s.loc, f"blocks on {name} twice")
            held[i] = e[:3] + ("blocked", e[4])
        elif s.op == "release":
            if e is None:
                raise self.fail(s.loc, f"releases {name} without reserving it ({_cond(p)})")
            if e[3] != "blocked":
                raise self.fail(s.loc, f"releases {name} before blocking on it")
            if e[2] == "w":
                older = next((x for x in held[:i] if x[0] == s.res and x[2] == "w"), None)
                if older is not None:
                    raise self.fail(s.loc, f"releases the write lock {name} before "
                                           f"{_name(older)}, reserved earlier; write "
                                           "releases go in program order")
            del held[i]
        elif s.op == "access":
            if s.key is None:
                ok = any(x[0] == s.res and x[3] == "blocked" for x in held)
            else:
                ok = e is not None and e[3] == "blocked"
            if not ok:
                raise self.fail(s.loc, f"accesses {name} outside an acquire "
                                       f"(reserve and block, then release after) ({_cond(p)})")
        else:
            raise self.fail(s.loc, f"unknown lock operation {s.op}")
        return dc.replace(p, held=tuple(held))


def _reserves(stmts) -> bool:
    for s in stmts:
        if isinstance(s, P.Lock) and s.op == "reserve":
            return True
        if isinstance(s, P.If) and (_reserves(s.then) or _reserves(s.orelse)):
            return True
        if isinstance(s, (P.Loop, P.Region)) and _reserves(s.body):
            return True
        if isinstance(s, P.Par) and any(_reserves(b) for b in s.branches):
            return True
    return False


def _exits(stmts) -> bool:
    """A break or continue of the enclosing loop."""
    for s in stmts:
        if isinstance(s, (P.Break, P.Continue)):
            return True
        if isinstance(s, P.If) and (_exits(s.then) or _exits(s.orelse)):
            return True
        if isinstance(s, P.Region) and _exits(s.body):
            return True
    return False


def _forget(p: _Path, gone) -> _Path:
    keep = frozenset(l for l in p.lits if not gone(_reads(l[0])))
    return p if keep == p.lits else dc.replace(p, lits=keep)


def _dedup(paths: List[_Path]) -> List[_Path]:
    seen, out = set(), []
    for p in paths:
        k = (p.held, p.lits, p.exit)
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def _cond(p: _Path) -> str:
    if not p.trail:
        return "on every path"
    return "on the path taking " + ", then ".join(p.trail)
