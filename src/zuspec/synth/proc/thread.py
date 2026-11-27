"""Thread a test into the branch before it, where the branch decides it.

``if (c) A else B; if (v) S`` is ``if (c) {A; if (v) S} else {B; if (v) S}``
(the second ``if`` is copied to the end of each arm). Where ``v``'s value is
known at the end of an arm, its test there is dropped: ``S`` is written
inline, or not at all. An arm that ends in an ``if`` is threaded the same
way, so the test goes down as far as it is decided. This is jump threading on
the process's structured code.

What it is for: code that returns early by setting a flag (``ret = 1``, and
every later statement under ``if (!ret)``), and then tests a flag set on the
same paths (``if (trapped) ...``). Without threading, both a schedule's delay
estimate and the netlist see the test's arm read the values the paths before
it merged, e.g. ``order`` through two increments where every path makes one.
Threaded, each path's code reads its own values.

What is known at an arm's end is found by walking the code symbolically, as
the delay engine does (each var's value as a term over the values at the
start of the walk), with what the conditions of the arms entered imply (a
condition is 1 in its ``then``, 0 in its ``else``; an ``and`` that is 1, or
an ``or`` that is 0, gives each of its operands). A test is decided where
its term simplifies to a constant. Terms are hash-consed, so two flags set
under the same conditions get the same term and decide each other.

A var another process writes, a net, an input or a var with a nonblocking
write may change wherever a schedule puts a clock edge, so each read of one
is a new unknown. A loop or ``fork`` makes what its body writes unknown
after it.

A test is threaded only when its ``if`` is untimed code with no waits,
loops, ``fork``, ``break``/``continue`` or call regions, when that decides it
on every path (no copy of the test is left), and when its arms end up
written at most *max_copies* times in all. (Threading a test decided on some
paths only measured worse on fw_picorv32: a test after a ``case``, decided in
one arm, copied the code after the ``case`` into that arm, and the netlist
grew by about 150 LUT4 for no shorter path.)
"""
from __future__ import annotations

import dataclasses as dc
import itertools
from typing import Dict, List, Optional, Set, Tuple

from . import ir as P
from . import term as T


def thread_tests(d: P.Design, report: Optional[List[str]] = None,
                 max_copies: int = 2) -> P.Design:
    """Rewrite ``d`` in place (each process's code) and return it."""
    report = report if report is not None else []
    writers: Dict[str, Set[int]] = {}
    nb: Set[str] = set()
    for i, p in enumerate(d.procs):
        for s in _assigns(p.body):
            writers.setdefault(s.var.name, set()).add(i)
            if s.nb:
                nb.add(s.var.name)
    for a in d.assigns:
        writers.setdefault(a.var.name, set()).add(-1)
    for i, p in enumerate(d.procs):
        if p.comb:
            continue
        stable = {v.name for v in d.vars
                  if v.kind == "reg" and writers.get(v.name, {i}) == {i} and v.name not in nb}
        _Thread(p, stable, max_copies, report).run()
    return d


def _assigns(ss: List[P.Stmt]):
    for s in ss:
        if isinstance(s, P.Assign):
            yield s
        elif isinstance(s, P.If):
            yield from _assigns(s.then)
            yield from _assigns(s.orelse)
        elif isinstance(s, (P.Loop, P.Region)):
            yield from _assigns(s.body)
        elif isinstance(s, P.Par):
            for b in s.branches:
                yield from _assigns(b)


@dc.dataclass
class _St:
    """What the walk knows: each var assigned since the start, as a term
    over the values at the start; and terms known to be constants."""
    env: Dict[str, T.Term] = dc.field(default_factory=dict)
    facts: Dict[T.Term, T.Term] = dc.field(default_factory=dict)

    def copy(self) -> "_St":
        return _St(dict(self.env), dict(self.facts))


class _Thread:
    def __init__(self, p: P.Proc, stable: Set[str], max_copies: int, report: List[str]):
        self.p, self.stable, self.max_copies, self.report = p, stable, max_copies, report
        self._fresh = itertools.count()

    def run(self) -> None:
        self.p.body = self._list(self.p.body, _St(), True)[0]

    # ------------------------------------------------------------ values
    def _unknown(self, w: int) -> T.Term:
        return T.var(f"\0thread{next(self._fresh)}", w)

    def _eval(self, t: T.Term, st: _St) -> T.Term:
        m = {}
        for x in T.leaves(t):
            if x.name not in self.stable:
                m[x] = self._unknown(x.w)
            elif x.name in st.env:
                m[x] = st.env[x.name]
        r = T.substitute(t, m) if m else t
        return T.substitute(r, st.facts) if st.facts else r

    def _learn(self, st: _St, c: T.Term, val: int) -> None:
        if c.op == "const":
            return
        st.facts[c] = T.const(val, 1)
        if c.op == "not":
            self._learn(st, c.args[0], 1 - val)
        elif c.w == 1 and ((c.op == "and" and val) or (c.op == "or" and not val)):
            for a in c.args:
                self._learn(st, a, val)

    def _cur(self, name: str, w: int, st: _St) -> T.Term:
        """The var's value in *st*, simplified by what *st* knows."""
        return self._eval(T.var(name, w), st)

    def _forget(self, ss: List[P.Stmt], st: _St) -> None:
        for s in _assigns(ss):
            st.env[s.var.name] = self._unknown(s.var.w)

    # ------------------------------------------------------------ the walk
    def _list(self, ss: List[P.Stmt], st: _St, xf: bool) -> Tuple[List[P.Stmt], _St]:
        """Walk *ss* from *st*; with *xf*, thread the tests in it (and in the
        code it contains). Returns the statements and the state at the end."""
        out: List[P.Stmt] = []
        before: Optional[_St] = None          # the state before out[-1]
        for s in ss:
            if xf and isinstance(s, P.If) and out and isinstance(out[-1], P.If) \
                    and self._movable(s):
                r = self._push(out[-1], before, s)
                if r is not None:
                    out[-1] = r
                    st = self._stmt(r, before.copy(), False)[1]
                    continue
            before = st.copy()
            s, st = self._stmt(s, st, xf)
            out.append(s)
        return out, st

    def _stmt(self, s: P.Stmt, st: _St, xf: bool) -> Tuple[P.Stmt, _St]:
        if isinstance(s, P.Assign):
            if not s.nb:
                st.env[s.var.name] = self._eval(s.value, st)
            return s, st
        if isinstance(s, P.If):
            c = self._eval(s.cond, st)
            if c.op == "const":
                arm = s.then if c.val else s.orelse
                arm, st = self._list(arm, st, xf)
                if xf:
                    s = dc.replace(s, then=arm) if c.val else dc.replace(s, orelse=arm)
                return s, st
            t, e = st.copy(), st.copy()
            self._learn(t, c, 1)
            self._learn(e, c, 0)
            then, t = self._list(s.then, t, xf)
            orelse, e = self._list(s.orelse, e, xf)
            if xf:
                s = dc.replace(s, then=then, orelse=orelse)
            return s, self._merge(st, c, t, e)
        if isinstance(s, P.Region):
            body, st = self._list(s.body, st, xf)
            return (dc.replace(s, body=body) if xf else s), st
        if isinstance(s, P.Loop):
            if xf:
                s = dc.replace(s, body=self._list(s.body, _St(), True)[0])
            self._forget(s.body, st)
            return s, st
        if isinstance(s, P.Par):
            for b in s.branches:
                self._forget(b, st)
            return s, st
        return s, st                  # Await, Break, Continue, Lock

    def _merge(self, pre: _St, c: T.Term, t: _St, e: _St) -> _St:
        out = _St(dict(pre.env), {k: v for k, v in t.facts.items() if e.facts.get(k) is v})
        widths = {}
        for s in (t, e):
            for n, v in s.env.items():
                widths[n] = v.w
        for n, w in widths.items():
            a, b = self._cur(n, w, t), self._cur(n, w, e)
            out.env[n] = a if a is b else T.ite(c, a, b)
        return out

    # ------------------------------------------------------------ threading
    def _movable(self, y: P.If) -> bool:
        def ok(ss):
            for s in ss:
                if isinstance(s, (P.Await, P.Loop, P.Par, P.Break, P.Continue, P.Lock)):
                    return False
                if isinstance(s, P.Region) and (s.timed or s.call or not ok(s.body)):
                    return False
                if isinstance(s, P.If) and not (ok(s.then) and ok(s.orelse)):
                    return False
            return True
        return ok(y.then) and ok(y.orelse)

    def _push(self, x: P.If, st: _St, y: P.If) -> Optional[P.If]:
        """*x* with *y* threaded into its arms, or None where that leaves *y*
        undecided on some path or copies its arms more than ``max_copies``
        times."""
        if self._eval(y.cond, self._stmt(x, st.copy(), False)[1]).op == "const":
            return None                     # decided after x: not this pass's job
        r = self._into(x, st, y)
        if r is None or r[1] > self.max_copies:
            return None
        nx, copies = r
        self.report.append(
            f"{self.p.name}: {y.loc or '?'}: a test threaded into the branch before it "
            f"({x.loc or '?'}): its arms written {copies} time{'s' * (copies != 1)}")
        return nx

    def _into(self, x: P.If, st: _St, y: P.If) -> Optional[Tuple[P.If, int]]:
        """*x* with *y* decided at the end of each of its paths, and the
        copies of *y*'s arms that takes; None if some path leaves it open."""
        c = self._eval(x.cond, st)
        if c.op == "const":
            return None
        arms, copies = [], 0
        for ss, val in ((x.then, 1), (x.orelse, 0)):
            a = st.copy()
            self._learn(a, c, val)
            r = self._onto(ss, a, y)
            if r is None:
                return None
            arms.append(r[0])
            copies += r[1]
        return dc.replace(x, then=arms[0], orelse=arms[1]), copies

    def _onto(self, ss: List[P.Stmt], st: _St, y: P.If) -> Optional[Tuple[List[P.Stmt], int]]:
        """*ss* followed by *y*, decided: (statements, copies of y's arms)."""
        pre = st.copy()
        for s in ss[:-1]:
            pre = self._stmt(s, pre, False)[1]
        end = self._stmt(ss[-1], pre.copy(), False)[1] if ss else pre
        v = self._eval(y.cond, end)
        if v.op == "const":
            arm = y.then if v.val else y.orelse
            return list(ss) + _copy_list(arm), int(bool(arm))
        if ss and isinstance(ss[-1], P.If):
            r = self._into(ss[-1], pre, y)
            if r is not None:
                return list(ss[:-1]) + [r[0]], r[1]
        return None


def _copy_list(ss: List[P.Stmt]) -> List[P.Stmt]:
    return [_copy(s) for s in ss]


def _copy(s: P.Stmt) -> P.Stmt:
    """A copy of the statement tree; vars and terms are shared."""
    if isinstance(s, P.If):
        return dc.replace(s, then=_copy_list(s.then), orelse=_copy_list(s.orelse))
    if isinstance(s, (P.Loop, P.Region)):
        r = dc.replace(s, body=_copy_list(s.body))
        if isinstance(s, P.Region) and s.site is not None:
            r.site = dc.replace(s.site, args=list(s.site.args), dirs=list(s.site.dirs))
        return r
    if isinstance(s, P.Par):
        return dc.replace(s, branches=[_copy_list(b) for b in s.branches])
    return dc.replace(s)
