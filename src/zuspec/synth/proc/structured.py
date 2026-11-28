"""Write a lowered netlist with each clocked process in its source's structure.

The flat emitter (:mod:`zuspec.synth.proc.emit`) writes one next-state term
per register. This one writes each clocked process as two blocks:

  - ``always @*``: the next state and the next value of every var the process
    writes, as the process's own code: a ``case`` on the state, and in each
    state the code of one cycle (from its await to the awaits the cycle ends
    at) as nested ``if``/``else``;
  - ``always @(posedge clock)``: the registers, reset or loaded from those
    next values.

The cycle code of a state is a DAG (``CycleExec``'s program points: a CFG node
and the conditional waits already passed). Each branch is written with its
arms running to the branch's immediate post-dominator, and the code after
that join is written once. Code reached from two arms without being their
join is written in both (counted in the report line).

With ``share_tails`` the states of a process are one DAG instead: a dispatch
on the state leads to each state's code, and code that several states' cycles
reach (the rest of a subroutine, the common end of every instruction) is
written once, after the arms of the dispatch, reading the temps whichever
state's code set (one mux per var at the join, instead of the tail's logic
once per state). Values a state fixes are written as constants only where
every state that reaches the code fixes them to the same value.

Every var a process writes has a temp (``<var>__n``), assigned the var's
register value first: reads of the var after a blocking write read the temp,
which is the IR's blocking semantics. A var with only nonblocking writes is
read from its register. Process-private vars with no register are block-local
(default 0, as in the flat lowering).

The netlist optimizer's results come in as register substitutions
(:meth:`Netlist.register_values`): a register it removed is declared a
``wire`` with its replacement, and only the bits it kept are flops. Bits that
several processes write take their next value from the flat netlist's per-bit
resolution. Combinational processes, continuous assigns, outputs and
instances are written as in the flat emitter.
"""
from __future__ import annotations

import sys
from typing import Dict, List, Optional, Set, Tuple

from . import ir as P
from . import term as T
from .emit import _Emitter, _id, _rng, mem_decl, mem_index, mem_lines, mem_read
from .lower import CycleExec, LowerError, Netlist, Node, ProcInfo, max_per_cycle

_EXIT = "exit"


class _Region:
    """The cycle code of one state, as a DAG with a sink."""

    def __init__(self, ex: CycleExec, start: Optional[Node],
                 states: Optional[List[Tuple[Node, T.Term]]] = None):
        """The region of state *start*; or, with *states* (each state's
        await and the condition that the process is in it), of all of them
        at once: a dispatch on the state (a chain of branches, the last
        state the default) leads to each state's entry, and code that
        several states reach is one part of the graph (``entry``: per state,
        its entry key)."""
        self.ex = ex
        self.byid = {n.id: n for n in ex.cfg.nodes}
        # key -> (kind, payload, successors)
        #   ('assign', Node, [k]) | ('branch', cond, [t, f])
        #   | ('exit', await Node or None (the end: stay), [])
        self.g: Dict[tuple, tuple] = {}
        if states is None:
            self.root = self._entry(start)
        else:
            self.entry = [self._entry(s) for s, _c in states]
            nxt = self.entry[-1]
            for i in reversed(range(len(states) - 1)):
                k = ("state", i)
                self.g[k] = ("branch", states[i][1], [self.entry[i], nxt])
                nxt = k
            self.root = nxt
        self._build()
        self._ipdom()

    def _entry(self, start: Node) -> tuple:
        if start.cond is None:
            return self._key(start.next, frozenset())
        # a wait whose condition holds continues in the same cycle
        k = ("wait", start.id)
        self.g[k] = ("branch", start.cond,
                     [self._key(start.next, frozenset([start.id])), self._exit(start)])
        return k

    def _exit(self, node: Optional[Node]) -> tuple:
        k = (_EXIT, node.id if node is not None else "end")
        self.g.setdefault(k, ("exit", node, []))
        return k

    def _key(self, node: Node, passed: frozenset) -> tuple:
        while node.kind == "nop":          # loop heads, break, continue
            node = node.next
        if node.kind == "end":
            return self._exit(None)
        if node.kind == "await" and (node.cond is None or node.id in passed):
            return self._exit(node)        # the cycle ends here
        return self.ex._key(node, passed)

    def _build(self) -> None:
        todo = [self.root]
        done: Set[tuple] = set()
        while todo:
            k = todo.pop()
            if k in done:
                continue
            done.add(k)
            e = self.g.get(k)
            if e is None:
                node, passed = self.byid[k[0]], k[1]
                if node.kind == "assign":
                    e = ("assign", node, [self._key(node.next, passed)])
                elif node.kind == "branch":
                    e = ("branch", node.cond, [self._key(node.next, passed),
                                               self._key(node.alt, passed)])
                elif node.kind == "await":       # a conditional wait not yet passed
                    e = ("branch", node.cond,
                         [self._key(node.next, passed | {node.id}), self._exit(node)])
                else:
                    raise LowerError(f"bad node {node.kind}")
                self.g[k] = e
            todo.extend(x for x in e[2] if x not in done)

    def _ipdom(self) -> None:
        order: List[tuple] = []
        seen: Set[tuple] = set()
        stack = [(self.root, False)]
        while stack:
            k, done = stack.pop()
            if done:
                order.append(k)
                continue
            if k in seen:
                continue
            seen.add(k)
            stack.append((k, True))
            for s in self.g[k][2]:
                if s not in seen:
                    stack.append((s, False))
        # order: postorder (successors first); number = position, sink = -1
        num = {k: i for i, k in enumerate(order)}
        sink = None
        self.ipdom: Dict[tuple, Optional[tuple]] = {}
        for k in order:
            succ = self.g[k][2]
            if not succ:
                self.ipdom[k] = sink
                continue
            cur = succ[0]
            for s in succ[1:]:
                a, b = cur, s
                while a != b:
                    na = -1 if a is None else num[a]
                    nb = -1 if b is None else num[b]
                    if na > nb:
                        a = self.ipdom[a]
                    else:
                        b = self.ipdom[b]
                cur = a
            self.ipdom[k] = cur
        self.order = order
        self.pos = num


class _ProcWriter:
    """The always blocks of one clocked process."""

    def __init__(self, sw: "_Structured", pi: ProcInfo, share_tails: bool = False):
        self.sw = sw
        self.pi = pi
        self.share_tails = share_tails and bool(pi.state_var)
        # share_tails: region key -> the states whose cycles reach it
        self.origins: Optional[Dict[tuple, frozenset]] = None
        self.name = pi.proc.name
        self.lines: List[str] = []
        self.temps: List[Tuple[str, int]] = []     # expression temps
        self.n_temp = 0
        self.emitted = 0
        self.subst: Dict[T.Term, T.Term] = {}      # known reads of the state written
        self.ex = CycleExec(pi.cfg, pi.qref, self.name, pi.dead)
        self._byid = {n.id: n for n in pi.cfg.nodes}
        # vars this process writes, by kind of write
        blocking: Set[P.Var] = set()
        nonblocking: Set[P.Var] = set()
        for n in pi.cfg.nodes:
            if n.kind == "assign" and n.var not in pi.dead:
                (nonblocking if n.nb else blocking).add(n.var)
        mixed = blocking & nonblocking
        if mixed:
            raise LowerError(f"process {self.name}: {sorted(v.name for v in mixed)} have "
                             f"blocking and nonblocking writes (not supported by "
                             f"structured emission)")
        # memories this process writes: their write port, set in the block
        # (enable, element number, data), and written at the clock edge
        self.port_of: Dict[str, Tuple[str, str, str]] = {}
        for v in sorted(blocking, key=lambda v: v.name):
            m = sw.mems.get(v.name)
            if m is not None:
                self.port_of[v.name] = (sw.alloc(m.we, 1), sw.alloc(m.wa, sw.wa_w[m.name]),
                                        sw.alloc(m.wd, m.ew))
        self.written = sorted((blocking | nonblocking) - {sw.byname[n] for n in self.port_of},
                              key=lambda v: v.name)
        self.blocking = blocking
        self.temp_of: Dict[str, str] = {}
        for v in self.written:
            if v.kind != "reg":
                raise LowerError(f"process {self.name} writes {v.name}, which is a {v.kind}")
            own = sw.nl.writers.get(v.name, [])
            base = v.name if own == [self.name] or not own else f"{v.name}__{self.name}"
            self.temp_of[v.name] = sw.alloc(base + "__n", v.w)
        self.dead = sorted(pi.dead, key=lambda v: v.name)
        for v in self.dead:
            sw.declare_reg(v.name, v.w)
        if pi.state_var:
            self.state_n = sw.alloc(pi.state_var + "__n", pi.state_w)
        self._encode_values()
        self._encode_offsets()

    def _encode_values(self) -> None:
        """Value selectors. A var written only by nonblocking writes is not
        read back in the block, so its assignments can be moved: when it is
        loaded with a few distinct values at more places than there are
        values, each place sets a narrow selector instead, and one ``case`` on
        the selector after the process's code picks the value. The decision
        tree then runs on the selector, not on the full width (a wide counter
        reloaded in many states would otherwise get one wide mux per level).
        Only values that read no temp of the block qualify (they mean the
        same after the code as where they were written)."""
        self.sel_of: Dict[str, Tuple[str, Dict[T.Term, int]]] = {}
        # what reads a temp of this block (not a register) can change
        mine = {v.name for v in self.blocking} | {v.name for v in self.dead}
        sites: Dict[P.Var, List[T.Term]] = {}
        for n in self.pi.cfg.nodes:
            if n.kind == "assign" and n.nb and n.var not in self.pi.dead:
                sites.setdefault(n.var, []).append(n.value)
        for v, vals in sites.items():
            distinct = list(dict.fromkeys(vals))
            k = len(distinct)
            sw_ = k.bit_length()
            if len(vals) <= k or sw_ >= v.w:
                continue
            if any(x.name in mine for t in distinct for x in T.leaves(t)):
                continue
            sel = self.sw.alloc(v.name + "__sel", sw_)
            self.sel_of[v.name] = (sel, {t: i + 1 for i, t in enumerate(distinct)})

    def _encode_offsets(self) -> None:
        """Offset accumulators. A var whose every write is ``v = v + c``
        (``c`` a constant) is, at any point of a cycle, its register value
        plus what the cycle has added so far. When it is incremented at
        several places, each place adds to a narrow per-cycle offset instead,
        and the var's next value is the register plus the offset, written
        once after the process's code. Reads of the var within the cycle read
        ``register + offset``. The joins then merge offsets as narrow as the
        largest sum a cycle can add, not the full width, and there is one
        full-width adder for the next value instead of one per place (a wide
        counter bumped in many paths would otherwise get a chain of adders
        with a full-width mux at every join between them).

        It applies when there are at least two increments and no more reads
        than increments (each read with a different offset is an adder of
        its own), and the offset is narrower than the var."""
        self.off_of: Dict[str, Tuple[str, str, int]] = {}
        incs: Dict[P.Var, List[Node]] = {}
        other: Set[P.Var] = set()
        for n in self.pi.cfg.nodes:
            if n.kind == "assign" and n.var in self.blocking and not n.nb:
                if _increment(n) is None:
                    other.add(n.var)
                else:
                    incs.setdefault(n.var, []).append(n)
        reads: Dict[str, int] = {}
        for n in self.pi.cfg.nodes:
            ts = []
            if n.kind == "assign":
                if n.var in incs and n.var not in other:
                    continue                        # its own read
                ts.append(n.value)
            elif n.kind == "branch" and n.cond is not None:
                ts.append(n.cond)
            elif n.kind == "await" and n.cond is not None:
                ts.append(n.cond)
            for t in ts:
                for x in T.leaves(t):
                    if x.op == "var":
                        reads[x.name] = reads.get(x.name, 0) + 1
        for v, ns in sorted(incs.items(), key=lambda kv: kv[0].name):
            if v in other or len(ns) < 2 or reads.get(v.name, 0) > len(ns):
                continue
            most = self._max_added(v)
            dw = max(1, most.bit_length())
            if dw >= v.w:
                continue
            d = self.sw.alloc(v.name + "__off", dw)
            text = f"({_id(v.name)} + {{{v.w - dw}'h0, {d}}})"
            self.off_of[v.name] = (d, text, dw)

    def _max_added(self, v: P.Var) -> int:
        """A bound on what one cycle of the process adds to *v*: the largest
        sum of *v*'s increments over the code one cycle runs
        (:func:`max_per_cycle`)."""
        return max_per_cycle(self.pi.cfg, lambda n: _increment(n)
                             if n.kind == "assign" and n.var is v else 0)

    # -- names ------------------------------------------------------------
    def rd(self, name: str) -> str:
        off = self.off_of.get(name)
        if off is not None:
            return off[1]
        t = self.temp_of.get(name)
        if t is not None and self.sw.byname[name] in self.blocking:
            return t
        return _id(name)

    def state_const(self, i: int) -> str:
        return self.sw.state_names[(self.name, i)]

    # -- expressions -----------------------------------------------------
    def expr(self, t: T.Term, pre: List[str], ind: str) -> str:
        if self.subst:
            t = T.substitute(t, self.subst)
        counts: Dict[T.Term, int] = {}
        stack = [t]
        while stack:
            x = stack.pop()
            c = counts.get(x, 0)
            counts[x] = c + 1
            if c == 0:
                stack.extend(x.args)
        memo: Dict[T.Term, str] = {}
        old = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old, 100000))
        try:
            return self._ex(t, counts, memo, pre, ind)
        finally:
            sys.setrecursionlimit(old)

    def _temp(self, t: T.Term, text: str, pre: List[str], ind: str) -> str:
        self.n_temp += 1
        nm = self.sw.alloc(f"{self.name}__t{self.n_temp}", t.w)
        self.temps.append((nm, t.w))
        pre.append(f"{ind}{nm} = {text};")
        return nm

    def _ex(self, t: T.Term, counts, memo, pre, ind) -> str:
        r = memo.get(t)
        if r is not None:
            return r
        op = t.op
        if op == "const":
            return f"{t.w}'h{t.val:x}"
        if op == "var":
            return self.rd(t.name)
        a0 = t.args[0] if t.args else None
        if op == "aread":
            m = self.sw.mems.get(a0.name) if a0.op == "var" else None
            if m is None:
                raise LowerError(f"structured emission: aread on {T.to_str(a0, 2)}, "
                                 "which is not a memory")
            i, guard = mem_index(m, t.args[1])
            it = self._ex(i, counts, memo, pre, ind)
            if not _is_name(it):                   # read twice below
                it = self._temp(i, it, pre, ind)
            s = mem_read(m, it, guard, i.w)
            port = self.port_of.get(a0.name)
            if port is not None:
                # what this cycle has written so far is not in the memory yet
                we, wa, wd = port
                hit = f"{we} && {wa} == {it}"
                if guard:                       # a write out of range is dropped
                    hit += f" && {it} < {i.w}'d{m.n}"
                s = f"(({hit}) ? {wd} : {s})"
            if counts.get(t, 0) > 1:
                s = self._temp(t, s, pre, ind)
            memo[t] = s
            return s
        if op == "slice" and a0.op in ("var", "const") and \
                not (a0.op == "var" and a0.name in self.off_of):
            if a0.op == "const":
                return f"{t.w}'h{(a0.val >> t.val) & ((1 << t.w) - 1):x}"
            b = self.rd(a0.name)
            if a0.w == 1:
                return b
            if t.w == 1:
                return f"{b}[{t.val}]"
            return f"{b}[{t.val + t.w - 1}:{t.val}]"
        a = [self._ex(x, counts, memo, pre, ind) for x in t.args]
        if op == "slice":
            base = a[0]
            if not _is_name(base):
                base = self._temp(a0, base, pre, ind)
            s = base if a0.w == 1 else (f"{base}[{t.val}]" if t.w == 1
                                        else f"{base}[{t.val + t.w - 1}:{t.val}]")
        elif op == "concat":
            s = "{" + ", ".join(a) + "}"
        elif op == "not":
            s = f"~{a[0]}"
        elif op in ("and", "or", "xor"):
            s = "(" + f" {dict(zip(('and', 'or', 'xor'), '&|^'))[op]} ".join(a) + ")"
        elif op in ("add", "sub", "mul"):
            s = f"({a[0]} {dict(add='+', sub='-', mul='*')[op]} {a[1]})"
        elif op == "eq":
            s = f"({a[0]} == {a[1]})"
        elif op == "ult":
            s = f"({a[0]} < {a[1]})"
        elif op == "slt":
            s = f"($signed({a[0]}) < $signed({a[1]}))"
        elif op == "ite":
            s = f"({a[0]} ? {a[1]} : {a[2]})"
        elif op == "shl":
            s = f"({a[0]} << {a[1]})"
        elif op == "lshr":
            s = f"({a[0]} >> {a[1]})"
        elif op == "ashr":
            # $unsigned(): its argument is self-determined, so the shift
            # stays arithmetic in any context
            s = f"$unsigned($signed({a[0]}) >>> {a[1]})"
        elif op == "redor":
            s = f"(|{a[0]})"
        elif op == "redand":
            s = f"(&{a[0]})"
        elif op == "redxor":
            s = f"(^{a[0]})"
        else:
            raise LowerError(f"structured emission: operator {op}")
        if counts.get(t, 0) > 1 and op not in ("not",):
            s = self._temp(t, s, pre, ind)
        memo[t] = s
        return s

    # -- statements ------------------------------------------------------
    def byid_loc(self, k):
        """The CFG node of a region key (None for a wait at the state's start
        or an exit)."""
        if isinstance(k[0], int):
            return self._byid.get(k[0])
        if k[0] == "wait":
            return self._byid.get(k[1])
        return None

    def region(self, i: int, start: Node, ind: str) -> List[str]:
        rg = _Region(self.ex, start)
        self._liveness(rg)
        self.subst = self._known_reads(rg, start)
        items: list = []
        try:
            self._walk(rg, rg.root, None, i, items)
        finally:
            self.subst = {}
        out: List[str] = []
        _print(items, ind, out)
        return out

    def _known_reads(self, rg: _Region, start: Node) -> Dict[T.Term, T.Term]:
        wr = {pay.var for kind, pay, _s in rg.g.values() if kind == "assign"}
        return self._known_subst(start, wr)

    def _known_subst(self, start: Node, wr: Set[P.Var]) -> Dict[T.Term, T.Term]:
        """Reads the state starting at *start* can write as constants: vars
        whose value the state fixes (ProcInfo.known). A var with nonblocking
        writes is read from its register all cycle; one with blocking writes
        only where this cycle (assigning *wr*) does not write it."""
        known = self.pi.known.get(start.id)
        if not known:
            return {}
        return {self.pi.qref[v]: t for v, t in known.items()
                if v.name not in self.off_of and not (v in self.blocking and v in wr)}

    # -- all states in one region (share_tails) ---------------------------
    def merged_region(self, ind: str) -> List[str]:
        pi = self.pi
        sv = T.var(pi.state_var, pi.state_w)
        conds = [T.bool_(T.slice_(sv, i, 1)) if pi.onehot
                 else T.eq(sv, T.const(pi.codes[i], pi.state_w))
                 for i in range(len(pi.states))]
        rg = _Region(self.ex, None, list(zip(pi.states, conds)))
        self._liveness(rg)
        self._origins(rg)
        items: list = []
        try:
            self._walk(rg, rg.root, None, -1, items)
        finally:
            self.subst = {}
            self.origins = None
        out: List[str] = []
        _print(items, ind, out)
        return out

    def _origins(self, rg: _Region) -> None:
        """Per region key, the states whose cycle reaches it (past the
        branches their known values decide, as the per-state walk goes), and
        per state its known reads."""
        def reach(k0, subst) -> Set[tuple]:
            seen: Set[tuple] = set()
            todo = [k0]
            while todo:
                k = todo.pop()
                if k in seen:
                    continue
                seen.add(k)
                kind, pay, succ = rg.g[k]
                if kind == "branch" and subst:
                    c = T.bool_(T.substitute(pay, subst))
                    if c.is_const:
                        todo.append(succ[0] if c.val else succ[1])
                        continue
                todo.extend(succ)
            return seen
        n = len(self.pi.states)
        org: Dict[tuple, Set[int]] = {}
        self.state_subst: List[Dict[T.Term, T.Term]] = []
        for i, e in enumerate(rg.entry):
            wr = {rg.g[k][1].var for k in reach(e, None) if rg.g[k][0] == "assign"}
            sub = self._known_subst(self.pi.states[i], wr)
            self.state_subst.append(sub)
            for k in reach(e, sub):
                org.setdefault(k, set()).add(i)
        for i in range(n - 1):
            org[("state", i)] = set(range(i, n))
        self.origins = {k: frozenset(v) for k, v in org.items()}
        self._subst_memo: Dict[frozenset, Dict[T.Term, T.Term]] = {}

    def _subst_at(self, k) -> Dict[T.Term, T.Term]:
        """The known reads every state reaching *k* agrees on."""
        o = self.origins.get(k)
        if not o:
            return {}
        r = self._subst_memo.get(o)
        if r is None:
            subs = [self.state_subst[i] for i in o]
            r = {q: t for q, t in subs[0].items() if all(s.get(q) is t for s in subs[1:])}
            self._subst_memo[o] = r
        return r

    def _liveness(self, rg: _Region) -> None:
        """Which private vars are read later in the cycle, per region node. A
        write to a private var nothing reads afterwards is not written (no
        private var survives the cycle, so none is live at an exit)."""
        local = {v.name for v in self.dead}
        uses: Dict[T.Term, Set[str]] = {}

        def used(t: T.Term) -> Set[str]:
            u = uses.get(t)
            if u is None:
                u = {x.name for x in T.leaves(t) if x.name in local}
                uses[t] = u
            return u
        live: Dict[tuple, frozenset] = {}
        for k in rg.order:                  # successors first
            kind, pay, succ = rg.g[k]
            if kind == "exit":
                live[k] = frozenset()
            elif kind == "assign":
                out = live[succ[0]]
                if pay.var.name in local:
                    live[k] = (out - {pay.var.name}) | used(pay.value) \
                        if pay.var.name in out else out
                else:
                    live[k] = out | used(pay.value)
            else:
                live[k] = live[succ[0]] | live[succ[1]] | used(pay)
        self.live = live

    def _walk(self, rg: _Region, k, stop, i: int, out: list,
              guards: Optional[Dict[tuple, str]] = None) -> None:
        """The region from *k* to *stop* as a statement tree: ('s', text) |
        ('if', cond text, then items, else items, (selector text, width,
        value) when the condition compares a selector with a constant).
        *guards* are the guarded joins of enclosing branches: a path that
        reaches one sets its flag and ends here; the code after the join is
        written once, under the flag (see :meth:`_join`)."""
        guards = guards or {}
        while k is not None and k != stop:
            if k in guards:
                out.append(("s", f"{guards[k]} = 1'b1;", ""))
                return
            kind, pay, succ = rg.g[k]
            self.emitted += 1
            if self.origins is not None:
                self.subst = self._subst_at(k)
            if kind == "exit":
                if pay is not None and self.pi.state_var:
                    j = next((jj for jj, s in enumerate(self.pi.states) if s is pay), None)
                    if j is None:
                        if self.pi.known:
                            # a path the state's known values rule out (the
                            # lowering found no feasible path to the await)
                            return
                        raise LowerError(f"process {self.name}: exit to an unreachable await")
                    if (j != i if self.origins is None
                            else self.origins.get(k) != frozenset([j])):
                        out.append(("s", f"{self.state_n} = {self.state_const(j)};", ""))
                return
            if kind == "assign":
                node = pay
                if node.var in self.pi.dead and node.var.name not in self.live[succ[0]]:
                    k = succ[0]                 # a dead store
                    continue
                off = self.off_of.get(node.var.name)
                if off is not None:
                    d, _text, dw = off
                    out.append(("s", f"{d} = ({d} + {dw}'h{_increment(node):x});", node.loc))
                    k = succ[0]
                    continue
                port = self.port_of.get(node.var.name)
                if port is not None:
                    # v = awrite(v, i, x): the memory's write port
                    pre = []
                    _q, ix, x = node.value.args
                    # the port is as wide as the netlist found the element
                    # numbers need to be (high bits zero at every write)
                    ti = self.expr(T.zext(ix, self.sw.width_of(port[1])), pre, "")
                    tx = self.expr(x, pre, "")
                    out.extend(("s", y, node.loc) for y in pre)
                    out.extend(("s", y, node.loc) for y in (
                        f"{port[0]} = 1'b1;", f"{port[1]} = {ti};", f"{port[2]} = {tx};"))
                    k = succ[0]
                    continue
                enc = self.sel_of.get(node.var.name)
                if enc is None:
                    pre: List[str] = []
                    val = self.expr(node.value, pre, "")
                    out.extend(("s", x, node.loc) for x in pre)
                if enc is not None:
                    sel, codes = enc
                    out.append(("s", f"{sel} = {codes[node.value]};", node.loc))
                    k = succ[0]
                    continue
                lhs = (_id(node.var.name) if node.var in self.pi.dead
                       else self.temp_of[node.var.name])
                out.append(("s", f"{lhs} = {val};", node.loc))
                k = succ[0]
                continue
            # branch
            j = rg.ipdom[k]
            pre = []
            cond = T.bool_(T.substitute(pay, self.subst) if self.subst else pay)
            if cond.is_const:
                # decided by values the state fixes: only the arm taken
                self._walk(rg, succ[0] if cond.val else succ[1], stop, i, out, guards)
                return
            if self.origins is not None:
                # an arm no state's cycle takes (each decides the branch)
                taken = [x for x in succ if self.origins.get(x)]
                if len(taken) == 1:
                    self._walk(rg, taken[0], stop, i, out, guards)
                    return
            c = self.expr(cond, pre, "")
            loc = getattr(self.byid_loc(k), "loc", "")
            out.extend(("s", x, loc) for x in pre)
            sel = None
            m = _eq_const(cond)
            if m is not None:
                p2: List[str] = []
                st = self.expr(m[0], p2, "")
                if not p2:
                    sel = (st, m[0].w, m[1])
            then: list = []
            els: list = []
            if guards or j is None:
                g = self._join(rg, succ, j, stop, guards)
                if g is not None:
                    # arms end at the join g (or at an exit); the code from
                    # g on is written once, after them, under g's flag
                    inner = dict(guards)
                    new = g not in inner
                    if new:
                        self.n_temp += 1
                        flag = self.sw.alloc(f"{self.name}__j{self.n_temp}", 1)
                        self.temps.append((flag, 1))
                        inner[g] = flag
                    self._walk(rg, succ[0], stop, i, then, inner)
                    self._walk(rg, succ[1], stop, i, els, inner)
                    if then or els:
                        out.append(("if", c, then, els, sel, loc))
                    if new:
                        tail: list = []
                        self._walk(rg, g, stop, i, tail, guards)
                        if tail:
                            out.append(("if", inner[g], tail, [], None, ""))
                    return
            self._walk(rg, succ[0], j, i, then, guards)
            self._walk(rg, succ[1], j, i, els, guards)
            if then or els:
                out.append(("if", c, then, els, sel, loc))
            k = j

    def _join(self, rg: _Region, succ, j, stop, guards) -> Optional[tuple]:
        """Where to join a branch's arms when its immediate post-dominator
        *j* cannot be used: there is none (some arm ends the cycle at a wait
        the others pass), or an enclosing guarded join comes first on some
        path. The join is the arms' earliest common successor (an enclosing
        guarded join counts); None when they share none. Arms that do not
        reach it end at exits or at enclosing joins, so writing the code from
        it once, under a flag the arms set, keeps every path's statements in
        order (a structural rule: no knowledge of the design)."""
        def live(x):
            # past dead stores: the writer emits nothing for them
            while x is not None and x not in guards and x != j and x != stop:
                kind, pay, sc = rg.g[x]
                if not (kind == "assign" and pay.var in self.pi.dead
                        and pay.var.name not in self.live[sc[0]]):
                    break
                x = sc[0]
            return x

        def reach(s) -> Set[tuple]:
            seen: Set[tuple] = set()
            todo = [s]
            while todo:
                x = live(todo.pop())
                if x is None or x in seen or x == stop:
                    continue
                kind = rg.g[x][0]
                if kind == "exit":
                    continue
                seen.add(x)
                if x not in guards and x != j:
                    todo.extend(rg.g[x][2])
            return seen
        r0, r1 = reach(succ[0]), reach(succ[1])
        if j is not None and not any(g in r0 or g in r1 for g in guards):
            return None                     # j is a proper join: use it
        common = r0 & r1
        if not common:
            return None
        pos = rg.pos
        return max(common, key=lambda x: pos[x])   # earliest: postorder is reversed

    def comb_block(self) -> List[str]:
        pi = self.pi
        body: List[str] = []
        if self.share_tails:
            body.extend(self.merged_region(" " * 8))
        elif pi.state_var:
            body.append(f"        case ({_id(pi.state_var)})")
            n = len(pi.states)
            for i, s in enumerate(pi.states):
                lbl = _await_note(s)
                item = "default" if i == n - 1 else self.state_const(i)
                if pi.onehot and i != n - 1:
                    item = f"{_id(pi.state_var)}[{i}]"
                code = self.region(i, s, " " * 16)
                note = f"  // {self.state_const(i)}" if i == n - 1 else ""
                body.append(f"            {item}: begin{note}  // {lbl}")
                body.extend(code)
                body.append("            end")
            body.append("        endcase")
            if pi.onehot:
                body[0] = "        case (1'b1)"
        else:
            body.extend(self.region(0, pi.states[0], " " * 8))
        for name, (sel, codes) in self.sel_of.items():
            w = self.sw.byname[name].w
            pre: List[str] = []
            arms = [(c, self.expr(t, pre, "")) for t, c in codes.items()]
            body.extend(f"        {x}" for x in pre)
            body.append(f"        case ({sel})  // the value {name} was given")
            for c, val in arms:
                body.append(f"            {self.sw.width_of(sel)}'d{c}: {self.temp_of[name]} = {val};")
            body.append("            default: ;")
            body.append("        endcase")
        for name, (d, text, _dw) in self.off_of.items():
            body.append(f"        {self.temp_of[name]} = {text};  // {name} plus what the cycle added")
        out = [f"    // process {self.name}" + (f" ({pi.proc.origin})" if pi.proc.origin else ""),
               "    always @* begin"]
        if pi.state_var:
            out.append(f"        {self.state_n} = {_id(pi.state_var)};")
        for v in self.written:
            out.append(f"        {self.temp_of[v.name]} = {_id(v.name)};")
        for v in self.dead:
            out.append(f"        {_id(v.name)} = {v.w}'h0;")
        for nm, w in self.temps:
            out.append(f"        {nm} = {w}'h0;")
        for sel, _codes in self.sel_of.values():
            out.append(f"        {sel} = {self.sw.width_of(sel)}'d0;")
        for d, _text, dw in self.off_of.values():
            out.append(f"        {d} = {dw}'h0;")
        for we, wa, wd in self.port_of.values():
            out.append(f"        {we} = 1'b0;")
            out.append(f"        {wa} = {self.sw.width_of(wa)}'bx;")
            out.append(f"        {wd} = {self.sw.width_of(wd)}'bx;")
        out.extend(body)
        out.append("    end")
        return out


def _await_note(s: Node) -> str:
    """Where a state's await is: its source line, and the call path it was
    reached through."""
    path = s.label.rpartition("@")[0] if "@" in s.label else s.label
    parts = [x for x in (s.loc, path) if x]
    return ", ".join(parts) if parts else f"await {s.id}"


def _increment(n: Node) -> Optional[int]:
    """c when assign node *n* is ``v = v + c`` (c a constant), else None."""
    t = n.value
    if t is None or t.op != "add":
        return None
    a, b = t.args
    if b.op == "var" and a.op == "const":
        a, b = b, a
    if a.op == "var" and a.name == n.var.name and b.op == "const":
        return b.val
    return None


def _eq_const(t: T.Term):
    """(selector, value) when *t* compares a term with a constant."""
    if t.op == "eq":
        a, b = t.args
        if b.op == "const" and a.op != "const":
            return a, b.val
        if a.op == "const" and b.op != "const":
            return b, a.val
    return None


def _print(items: list, ind: str, out: List[str], last: Optional[list] = None) -> None:
    """Print a statement tree. A line whose source line differs from the
    previous one's gets a ``// file:line`` comment."""
    last = last if last is not None else [""]

    def src(loc: str) -> str:
        if not loc or loc == last[0]:
            return ""
        last[0] = loc
        return f"  // {loc}"
    for it in items:
        if it[0] == "s":
            out.append(ind + it[1] + src(it[2]))
            continue
        _, c, then, els, sel, loc = it
        # a chain of compares of one selector with constants: a case
        arms = []
        cur = it
        while cur is not None and cur[4] is not None and cur[2] \
                and (not arms or cur[4][0] == arms[0][0][0]):
            arms.append((cur[4], cur[2]))
            nxt = cur[3]
            if len(nxt) == 1 and nxt[0][0] == "if":
                cur = nxt[0]
            else:
                cur = None
                rest = nxt
                break
        else:
            rest = [cur] if cur is not None else []
        if len(arms) >= 3:
            st, w, _v = arms[0][0]
            out.append(f"{ind}case ({st}){src(loc)}")
            seen = set()
            for (_s, _w, v), body in arms:
                if v in seen:
                    continue                    # the first arm wins, as in the if chain
                seen.add(v)
                out.append(f"{ind}    {w}'h{v:x}: begin")
                _print(body, ind + "        ", out, last)
                out.append(f"{ind}    end")
            if rest:
                out.append(f"{ind}    default: begin")
                _print(rest, ind + "        ", out, last)
                out.append(f"{ind}    end")
            out.append(f"{ind}endcase")
            continue
        if not then:
            out.append(f"{ind}if (!{_paren(c)}) begin{src(loc)}")
            _print(els, ind + "    ", out, last)
            out.append(f"{ind}end")
            continue
        out.append(f"{ind}if ({_strip(c)}) begin{src(loc)}")
        _print(then, ind + "    ", out, last)
        while len(els) == 1 and els[0][0] == "if" and els[0][2]:
            e = els[0]
            out.append(f"{ind}end else if ({_strip(e[1])}) begin{src(e[5])}")
            _print(e[2], ind + "    ", out, last)
            els = e[3]
        if els:
            out.append(f"{ind}end else begin")
            _print(els, ind + "    ", out, last)
        out.append(f"{ind}end")


def _is_name(s: str) -> bool:
    return all(c.isalnum() or c == "_" for c in s) and not s[0].isdigit()


def _strip(c: str) -> str:
    return c[1:-1] if c.startswith("(") and c.endswith(")") and _balanced(c[1:-1]) else c


def _paren(c: str) -> str:
    return c if _is_name(c) or (c.startswith("(") and _balanced(c[1:-1])) else f"({c})"


def _balanced(s: str) -> bool:
    d = 0
    for ch in s:
        if ch == "(":
            d += 1
        elif ch == ")":
            d -= 1
            if d < 0:
                return False
    return d == 0


class _Structured:
    def __init__(self, nl: Netlist):
        self.nl = nl
        self.used: Set[str] = set()
        self.decls: List[str] = []
        self.byname: Dict[str, P.Var] = {}
        for pi in nl.procs:
            for v in pi.qref:
                self.byname[v.name] = v
        self.used |= {_id(n) for n in self.byname}
        self.used |= {_id(n) for n, _ in nl.inputs} | {_id(n) for n, _ in nl.outputs}
        # a memory's write port is set in its writer's block, not wired
        self.mems = {m.name: m for m in nl.mems}
        self.mem_wires = {n for m in nl.mems for n in (m.we, m.wa, m.wd)}
        self.wa_w = {m.name: t.w for m in nl.mems for n, t in nl.wires if n == m.wa}
        self.used |= {_id(n) for n, _ in nl.wires if n not in self.mem_wires}
        self.used |= {_id(n) for n, _ in nl.nets}
        self.used |= set(nl.reg_shapes)
        self.state_names: Dict[Tuple[str, int], str] = {}
        self.widths: Dict[str, int] = {}

    def alloc(self, base: str, w: int, declare: bool = True) -> str:
        nm = _id(base)
        k = 1
        while nm in self.used:
            k += 1
            nm = _id(f"{base}{k}")
        self.used.add(nm)
        if declare:
            self.declare_reg(nm, w)
        return nm

    def width_of(self, nm: str) -> int:
        return self.widths[nm]

    def declare_reg(self, nm: str, w: int) -> None:
        self.widths[_id(nm)] = w
        self.decls.append(f"    reg {_rng(w)}{_id(nm)};")


def emit_structured(nl: Netlist, share_tails: bool = False) -> str:
    """*share_tails*: each clocked process's states as one region, code that
    several states reach written once (module docstring)."""
    if not nl.procs and nl.regs:
        raise LowerError("structured emission needs the lowering's process info")
    s = _Structured(nl)
    e = _Emitter(nl)
    vals = nl.register_values()
    # state constants
    params: List[str] = []
    for pi in nl.procs:
        if not pi.state_var:
            continue
        for i, st in enumerate(pi.states):
            nm = _id(f"{pi.proc.name}__S{i}")
            s.used.add(nm)
            s.state_names[(pi.proc.name, i)] = nm
            params.append(f"    localparam {_rng(pi.state_w)}{nm} = {pi.state_w}'h{pi.codes[i]:x};"
                          f"    // {_await_note(st)}")
    writers = [_ProcWriter(s, pi, share_tails) for pi in nl.procs]
    by_proc = {w.name: w for w in writers}
    blocks: List[str] = []
    for w in writers:
        blocks.extend(w.comb_block())
    # registers
    clk = _id(nl.clock)
    rst = _id(nl.reset) if nl.reset else None
    live = {r.name: r for r in nl.regs}
    reg_decls: List[str] = []
    wire_decls: List[str] = []
    ffs: Dict[str, List[Tuple[str, str, str]]] = {}   # block -> (lhs, init, next)
    inits: List[str] = []
    dup = []
    state_of = {pi.state_var: pi for pi in nl.procs if pi.state_var}
    for name, (w, init) in nl.reg_shapes.items():
        val = vals.get(name)
        q = T.var(name, w)
        if val is None:
            ff, flop = _id(name), list(range(w))
        else:
            # flop bits are the var's own bits in its value
            flop = [b for b in range(w) if T.slice_(val, b, 1) is T.slice_(q, b, 1)]
            ff = s.alloc(name + "__ff", w, declare=False) if flop else None
            if ff:
                val = T.substitute(val, {q: T.var(ff, w)})
            wire_decls.append((name, w, val))
        if ff is None:
            continue
        wr = nl.writers.get(name, [])
        if name in state_of:
            pi = state_of[name]
            blk = pi.proc.name
            tmp = by_proc[blk].state_n
        elif len(wr) == 1 and wr[0] in by_proc and name in by_proc[wr[0]].temp_of:
            blk = wr[0]
            tmp = by_proc[blk].temp_of[name]
        else:
            # several writers: the flat netlist's per-bit resolution
            r = live.get(name)
            nxt_t = r.next if r is not None else nl.next_by_source(name)
            if nxt_t is None:
                raise LowerError(f"internal: {name} has flops but no next value")
            blk, tmp = "(several writers)", None
            dup.append(name)
        reg_decls.append(f"    reg {_rng(w)}{ff};")
        for hi, lo in _ranges_of(flop):
            bw = hi - lo + 1
            full = bw == w
            sl = "" if full else (f"[{hi}]" if hi == lo else f"[{hi}:{lo}]")
            iv = f"{bw}'h{(init >> lo) & ((1 << bw) - 1):x}"
            nx = (tmp + sl) if tmp is not None else e.ref(T.slice_(nxt_t, lo, bw))
            ffs.setdefault(blk, []).append((f"{ff}{sl}", iv, nx))
            inits.append(f"    initial {ff}{sl} = {iv};")
    out: List[str] = []
    ports = [_id(n) for n, _ in nl.inputs] + [_id(n) for n, _ in nl.outputs]
    out.append(f"// Generated by zuspec.synth.proc (structured) from the process lowering of {nl.name}.")
    for r in nl.report:
        out.append(f"//   {r}")
    out.append(f"module {_id(nl.name)} (")
    out.append(",\n".join(f"    {p}" for p in ports))
    out.append(");")
    for n, w in nl.inputs:
        out.append(f"    input  wire {_rng(w)}{_id(n)};")
    for n, t in nl.outputs:
        out.append(f"    output wire {_rng(t.w)}{_id(n)};")
    out.extend(params)
    out.extend(reg_decls)
    out.extend(mem_decl(m) for m in nl.mems)
    out.extend(s.decls)
    ports_set = {n for n, _ in nl.inputs} | {n for n, _ in nl.outputs}
    # private vars with no register are the processes' own (the flat
    # netlist ties them to a constant, unread)
    local = {v.name for pi in nl.procs for v in pi.dead}
    nl_wires = [(n, t) for n, t in nl.wires if n not in local and n not in s.mem_wires]
    for n, w, _v in wire_decls:
        out.append(f"    wire {_rng(w)}{_id(n)};")
    for n, t in nl_wires:
        if n in ports_set:
            continue
        out.append(f"    wire {_rng(t.w)}{_id(n)};")
    for n, w in nl.nets:
        if n in ports_set:
            continue
        out.append(f"    wire {_rng(w)}{_id(n)};")
    body: List[str] = []
    for n, w, v in wire_decls:
        body.append(f"    assign {_id(n)} = {e.ref(v)};")
    for n, t in nl_wires:
        body.append(f"    assign {_id(n)} = {e.ref(t)};")
    for n, t in nl.outputs:
        if t.op == "var" and _id(t.name) == _id(n):
            continue
        body.append(f"    assign {_id(n)} = {e.ref(t)};")
    body.extend(blocks)
    for blk, items in ffs.items():
        body.append(f"    always @(posedge {clk}) begin  // registers of {blk}")
        if rst:
            body.append(f"        if ({rst}) begin")
            body.extend(f"            {lhs} <= {iv};" for lhs, iv, _n in items)
            body.append("        end else begin")
            body.extend(f"            {lhs} <= {nx};" for lhs, _iv, nx in items)
            body.append("        end")
        else:
            body.extend(f"        {lhs} <= {nx};" for lhs, _iv, nx in items)
        body.append("    end")
    if rst and inits:
        # as the flat emitter: the initial value is for simulation before the
        # first reset only
        body.append("`ifndef SYNTHESIS")
        body.extend(inits)
        body.append("`endif")
    else:
        body.extend(inits)
    for m in nl.mems:
        w = by_proc.get(m.writer)
        if w is None or m.name not in w.port_of:
            raise LowerError(f"internal: memory {m.name} has no writer block")
        we, wa, wd = w.port_of[m.name]
        body.extend(mem_lines(m, we, wa, wd, s.wa_w[m.name], clk, rst))
    for inst in nl.instances:
        params_ = ""
        if inst.params:
            params_ = " #(" + ", ".join(f".{k}({v})" for k, v in inst.params.items()) + ")"
        conns = []
        for c in inst.conns:
            if c.var is not None:
                conns.append(f".{c.port}({_id(c.var.name)})")
            elif c.term is not None:
                conns.append(f".{c.port}({e.ref(c.term)})")
            else:
                conns.append(f".{c.port}()")
        body.append(f"    {inst.module}{params_} {_id(inst.name)} (" + ", ".join(conns) + ");")
    dupl = sum(w.emitted for w in writers)
    out.append(f"    // structured: {len(writers)} processes, {dupl} region nodes written, "
               f"{len(dup)} registers with several writers")
    out.extend(e.lines)
    out.extend(body)
    out.append("endmodule")
    return "\n".join(out) + "\n"


def _ranges_of(bits: List[int]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for b in sorted(bits):
        if out and out[-1][0] == b - 1:
            out[-1] = (b, out[-1][1])
        else:
            out.append((b, b))
    return list(reversed(out))
