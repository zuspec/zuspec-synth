"""Loop pipelining with an initiation interval (synthesis-algorithms-plan "### C1").

A loop with ``attrs["fw_ii"]`` is a stream loop: a forever loop whose body
is a get's wait, straight-line code, and a put's wait::

    loop                            (* fw_ii=1 *)
      loop pre=<no item>            the get's wait (an await, then the
        A...; await edge; S...      queue's per-cycle code S)
      <ops>                         assignments only (kept loops unrolled)
      loop post=<put pending>       the put's wait
        await edge; S...

:func:`pipeline_loops` gives each op a stage (``sdc.build`` + ``min_regs``:
the period's delays, at ``fw_latency`` stages if given, else the fewest), and
rewrites the loop so that one pass is one cycle: stage ``k`` works on the item
accepted ``k`` cycles before (when nothing stalls), its live values in stage
registers ``<proc>_pl<k>_<var>`` with a valid bit ``<proc>_pl<k>_v``. Ops
that touch the get's vars are in stage 0; those that touch the put's (what
its wait reads), in the last. One global enable moves every stage: it is low
while the last stage holds an item and the put is still pending (C2 replaces
it with per-stage stalls). With ``fw_ii`` > 1 a counter lets stage 0 accept
every ``ii``-th cycle.

A get with no queue gets a buffer (:meth:`_Pipe.direct_get`); ``fw_in``
picks it: ``bypass`` (default) one entry, filled and read by stage 0 in the
same cycle (a mux from the pins into stage 0); ``skid`` two entries, filled
after stage 0 takes, so stage 0 reads only a register and ready is a flop
(one more cycle of latency, the same rate).

``fw_out`` picks the put side: ``queue`` (default) the put's own entry, so
the enable is low while it is pending (combinational from the put's ready);
``skid`` a second entry behind it, so the enable is a register (that entry
empty) and the put's ready only steers where the last stage's item goes.

``fw_stall`` picks how the stages stall: ``global`` (default) one enable
for all; ``valid`` one per stage, ``en_k = !v_{k+1} | en_{k+1}`` (the last's
is the global one), so a stage moves into a bubble ahead of it while the
stages past the bubble wait, and bubbles collapse; ``skid:<k>/<k>...`` as
valid, with a second entry between stage k and k+1 at each listed k, so
``en_k`` is a register (that entry empty) and the enable chain is cut there;
``none`` no enable at all, every stage moves every cycle (a get with no item
makes a bubble), for a scheduled region whose consumer is always ready: the
loop must also carry ``fw_static=1`` (the caller's word that the put never
blocks; an item it cannot take is lost), and ``fw_out=skid`` is refused;
``credit`` as ``none`` (no per-stage enable), but the put side gets a FIFO of
``fw_credit_depth`` entries (default L+1, L the last stage) behind the put's
own, and stage 0 takes an item only while fewer than that many are in the
stages and the FIFO (a credit counter: up on accept, down when an item moves
into the put), so nothing is lost when the put blocks; ``fw_out=skid`` is
refused (the FIFO is the skid).

``fw_policy=auto`` (with none of the three set) picks them: skids on both
sides where the loop's shape allows (else the default for that side) and one
global enable (:data:`AUTO_TRIES`).

Not handled (a clear error): a value carried from one pass to the next (a var
read before the body writes it, and written), awaits or ifs among the ops, a
loop of another shape.
"""
from __future__ import annotations

import dataclasses as dc
import os
from typing import Dict, List, Optional, Set, Tuple

from . import ir as P
from . import term as T
from .delay import DelayModel
from .permfold import fold_permutations
from .sched import sdc
from .unroll import unroll_loops


class PipelineError(Exception):
    pass


@dc.dataclass
class Stages:
    """What :func:`pipeline_loops` did to one loop: per op its stage, and
    per stage boundary the vars its registers hold."""
    proc: str
    ii: int
    stage: List[int]                 # per op of the body, its stage
    live: List[List[str]]            # live[k]: vars in stage k+1's registers

    @property
    def depth(self) -> int:
        return len(self.live) + 1


def pipeline_loops(d: P.Design, model: Optional[DelayModel] = None,
                   period: Optional[float] = None,
                   report: Optional[List[Stages]] = None) -> P.Design:
    """A copy of ``d`` with each ``fw_ii`` loop at the top of a process body
    pipelined (module docstring). *period*: the clock in ns (the model's
    wire, setup and margin are taken off); None: no delay limit."""
    flat = [_unwrap_timed(p) for p in d.procs]
    if not any(_ii_loops(p.body) for p in flat):
        return d
    d = dc.replace(d, procs=flat)
    model = model or DelayModel.load("unit")
    if period is None:
        budget = float("inf")
    else:
        scale = 1000.0 if model.units == "ps" else 1.0
        budget = period * scale - (model.wire + model.setup + model.margin)
    new_vars: List[P.Var] = []
    procs = []
    for pi, p in enumerate(d.procs):
        idx = _ii_loops(p.body)
        if not idx:
            procs.append(p)
            continue
        if len(idx) > 1 or idx[0] != len(p.body) - 1:
            raise PipelineError(f"{p.name}: a fw_ii loop must be the last statement of the "
                                "process body, and the only one")
        body = list(p.body)
        loop, st = _run_pipe(d, pi, p, body[-1], model, budget, new_vars)
        body[-1] = loop
        procs.append(dc.replace(p, body=body))
        if report is not None:
            report.append(st)
    return dc.replace(d, procs=procs, vars=list(d.vars) + new_vars)


# fw_policy=auto: the (fw_in, fw_out) pairs tried in order, all with one
# global enable. Measured on DES rpc0-pl9 (ECP5 -6): skid/skid/global 142 MHz,
# 4817 LUT4; per-stage stalls (valid) 97 MHz, +950 LUT4; skid:4/9 131 MHz,
# +350 LUT4. Skids make ready and the enable registers; per-stage stalls only
# add an enable ripple and area, and help only when bubbles are common.
AUTO_TRIES = (("skid", "skid"), ("bypass", "skid"), ("skid", "queue"), ("bypass", "queue"))


def _run_pipe(d, pi, p, loop, model, budget, new_vars):
    pol = loop.attrs.get("fw_policy")
    if pol is None:
        return _Pipe(d, pi, p, loop, model, budget, new_vars).run()
    if pol != "auto":
        raise PipelineError(f"{p.name}: fw_ii loop: fw_policy={pol!r}: needs auto")
    set_ = sorted(k for k in ("fw_in", "fw_out", "fw_stall") if k in loop.attrs)
    if set_:
        raise PipelineError(f"{p.name}: fw_ii loop: fw_policy=auto with {', '.join(set_)}")
    for i, (fin, fout) in enumerate(AUTO_TRIES):
        attrs = {**loop.attrs, "fw_in": fin, "fw_out": fout, "fw_stall": "global"}
        nv: List[P.Var] = []
        try:
            r = _Pipe(d, pi, p, dc.replace(loop, attrs=attrs), model, budget, nv).run()
        except PipelineError:
            if i == len(AUTO_TRIES) - 1:
                raise
            continue
        new_vars.extend(nv)
        return r


def _unwrap_timed(p: P.Proc) -> P.Proc:
    """*p* with its timed regions (at the top of the body and in loops) replaced by
    their bodies, when there is then a fw_ii loop at the top; else *p* itself. A front
    end wraps a get / put in a timed ``P.Region``; inside a timed process such a
    region adds nothing, and the pipeliner wants the bare wait loops."""
    if not p.timed:
        return p

    def flat(body):
        out = []
        for s in body:
            if isinstance(s, P.Region) and s.timed:
                out += flat(s.body)
            elif isinstance(s, P.Loop):
                out.append(dc.replace(s, body=flat(s.body)))
            else:
                out.append(s)
        return out
    body = flat(p.body)
    return dc.replace(p, body=body) if _ii_loops(body) else p


def _ii_loops(body: List[P.Stmt]) -> List[int]:
    return [i for i, s in enumerate(body) if isinstance(s, P.Loop) and "fw_ii" in s.attrs]


def _waits(stmts) -> bool:
    for s in stmts:
        if isinstance(s, P.Await):
            return True
        for sub in ((s.then, s.orelse) if isinstance(s, P.If) else
                    (s.body,) if isinstance(s, (P.Loop, P.Region)) else
                    tuple(s.branches) if isinstance(s, P.Par) else ()):
            if _waits(sub):
                return True
    return False


def _leaves(t: Optional[T.Term]) -> Set[str]:
    return {x.name for x in T.leaves(t)} if t is not None else set()


def _stmt_vars(stmts) -> Set[str]:
    """Vars the statements read or write."""
    out: Set[str] = set()
    for s in stmts:
        if isinstance(s, P.Assign):
            out |= {s.var.name} | _leaves(s.value)
        elif isinstance(s, P.If):
            out |= _leaves(s.cond) | _stmt_vars(s.then) | _stmt_vars(s.orelse)
        elif isinstance(s, P.Loop):
            out |= _leaves(s.pre) | _leaves(s.post) | _stmt_vars(s.body)
        elif isinstance(s, P.Await):
            out |= _leaves(s.cond)
    return out


def _written(stmts) -> Set[str]:
    out: Set[str] = set()
    for s in stmts:
        if isinstance(s, P.Assign):
            out.add(s.var.name)
        elif isinstance(s, P.If):
            out |= _written(s.then) | _written(s.orelse)
        elif isinstance(s, P.Loop):
            out |= _written(s.body)
    return out


class _Pipe:
    def __init__(self, d, pi, proc, loop, model, budget, new_vars):
        self.d, self.pi, self.p, self.loop = d, pi, proc, loop
        self.model, self.budget, self.new_vars = model, budget, new_vars
        self.names = {v.name for v in d.vars}
        self.fill: List[P.Stmt] = []        # fw_in=skid: the get buffer's fill
        self.out_skid = None                # fw_out=skid: (put's flag writes, data copies)

    def err(self, msg: str) -> PipelineError:
        return PipelineError(f"{self.p.name}: fw_ii loop: {msg}")

    def var(self, name: str, w: int, origin: str) -> P.Var:
        n, k = name, 1
        while n in self.names:
            n, k = f"{name}_{k}", k + 1
        self.names.add(n)
        v = P.Var(n, w, "reg", 0, origin)
        self.new_vars.append(v)
        return v

    def run(self) -> Tuple[P.Loop, Stages]:
        loop = self.loop
        ii = loop.attrs["fw_ii"]
        if not isinstance(ii, int) or ii < 1:
            raise self.err(f"fw_ii={ii!r}: needs an integer >= 1")
        if loop.pre is not None or loop.post is not None or loop.trip is not None:
            raise self.err("not a forever loop")
        body = self.direct_get(loop.body)
        if loop.attrs.get("fw_in", "bypass") != "bypass" and not self.fill:
            raise self.err(f"fw_in={loop.attrs['fw_in']!r}: only for a get with no queue")
        have = {v.name for v in self.d.vars}
        self.d = dc.replace(self.d, vars=list(self.d.vars) +
                            [v for v in self.new_vars if v.name not in have])
        if len(body) < 2 or not all(isinstance(s, P.Loop) and _waits(s.body)
                                    for s in (body[0], body[-1])):
            raise self.err("the body must start with a get's wait and end with a put's wait")
        get, put = body[0], body[-1]
        if get.pre is None or get.post is not None or put.post is None or put.pre is not None:
            raise self.err("the get's wait must be 'while (no item)', the put's "
                           "'do ... while (pending)'")
        ga = [k for k, s in enumerate(get.body) if isinstance(s, P.Await)]
        if len(ga) != 1 or get.body[ga[0]].cond is not None:
            raise self.err("the get's wait must have one 'await edge'")
        pre_await, snoop = get.body[:ga[0]], get.body[ga[0] + 1:]
        if _waits(snoop) or _waits(pre_await):
            raise self.err("the get's wait must have one 'await edge'")
        # the ops, kept loops unrolled
        mid = P.Design(self.d.name, self.d.clock, self.d.reset, vars=self.d.vars,
                       procs=[P.Proc(self.p.name, list(body[1:-1]))])
        ops = unroll_loops(mid).procs[0].body
        bad = [s for s in ops if not isinstance(s, P.Assign)]
        if bad:
            raise self.err(f"only assignments between the get and the put (have a "
                           f"{type(bad[0]).__name__}; awaits, ifs and loops with no "
                           "static trip are not pipelined)")
        if any(a.nb for a in ops):
            raise self.err("a nonblocking write between the get and the put")
        if os.environ.get("ZSP_PERMFOLD", "1") != "0":
            # C3.3: permutation chains (key rotations) read one snapshot, so the
            # stages carry it rather than each stage's rotated value
            snaps: List[P.Var] = []

            def snap(name: str, w: int) -> P.Var:
                snaps.append(self.var(name, w, f"pipeline: snapshot of {name[:-5]}"))
                return snaps[-1]
            ops, _ = fold_permutations(ops, snap)
            self.d = dc.replace(self.d, vars=list(self.d.vars) + snaps)
        # the put's: what its wait reads; the get's: what its wait reads or
        # writes, and the rest of what the queues' per-cycle code writes
        put_vars = _leaves(put.post)
        get_vars = _stmt_vars([P.Loop(body=pre_await, pre=get.pre)]) | \
            (_written(snoop) - put_vars)
        stage = self.schedule(ops, get_vars, put_vars, loop.attrs.get("fw_latency"))
        L = max(stage) if stage else 0
        # what the design's continuous assigns read (a put's data read straight
        # from a var) must hold the last stage's value at the await
        observed = set().union(set(), *(_leaves(a.value) for a in self.d.assigns))
        # ... and only that: an earlier stage writing it (the next item's) would
        # show through while the put waits, so the stages write a copy, which
        # the last stage moves into it
        mine = sorted(observed & {a.var.name for a in ops} - get_vars - put_vars)
        out = loop.attrs.get("fw_out", "queue")
        if out not in ("queue", "skid"):
            raise self.err(f"fw_out={out!r}: needs queue or skid")
        credit = loop.attrs.get("fw_stall") == "credit"
        if credit and out == "skid":
            raise self.err("fw_stall='credit' with fw_out=skid: the credit FIFO is "
                           "the put-side buffer; leave fw_out unset")
        buffered = out == "skid" or credit
        ren: Dict[str, P.Var] = {}
        if (L > 0 or buffered) and mine:
            ren = {x: self.var(f"{self.p.name}_pl_w_{x}", self.d.var(x).w,
                               f"pipeline: {x} before the last stage") for x in mine}
            sub = {T.var(x, v.w): T.var(v.name, v.w) for x, v in ren.items()}
            ops = [dc.replace(a, var=ren.get(a.var.name, a.var),
                              value=T.substitute(a.value, sub)) for a in ops]
            if not buffered:
                ops += [P.Assign(self.d.var(x), T.var(v.name, v.w)) for x, v in ren.items()]
                stage = list(stage) + [L] * len(ren)
            self.d = dc.replace(self.d, vars=list(self.d.vars) + list(ren.values()))
        if buffered:
            # the put's flag writes move to the output skid / credit FIFO
            # (rewrite); its data stay in the copies, live to the last stage
            put_ops = [a for a in ops if a.var.name in put_vars]
            if not put_ops or any(not _leaves(a.value) <= put_vars for a in put_ops):
                raise self.err(f"{'fw_stall=credit' if credit else 'fw_out=skid'}: the "
                               "put's flags must be set from constants")
            keep = [j for j, a in enumerate(ops) if a.var.name not in put_vars]
            ops, stage = [ops[j] for j in keep], [stage[j] for j in keep]
            self.out_skid = (put_ops, ren)
            observed = observed | {v.name for v in ren.values()}
        live =self.liveness(ops, stage, L, get_vars | put_vars, observed - get_vars - put_vars)
        return self.rewrite(ii, get, pre_await, snoop, put, ops, stage, live, L), \
            Stages(self.p.name, ii, stage, [[v.name for v in lv] for lv in live])

    def direct_get(self, body: List[P.Stmt]) -> List[P.Stmt]:
        """A get with no queue (from_core's when the queue is folded away)::

            w = 1; loop post=<no item> { await edge; S }; x = <in>...; w = 0

        (``w`` the ready register) as the queued form :meth:`run` takes: a
        1-deep buffer ``<proc>_pl_qv`` / ``<proc>_pl_q_<in>`` that S fills
        when ready and valid, emptied (and ready raised) as stage 0 takes it,
        so the get keeps one item a cycle while the pipeline moves."""
        k = 0
        while k < len(body) and isinstance(body[k], P.Assign) and not body[k].nb:
            k += 1
        if not (0 < k < len(body) and isinstance(body[k], P.Loop) and body[k].pre is None
                and body[k].post is not None and body[k].trip is None):
            return body
        g0, wait = body[:k], body[k]
        if not (isinstance(wait.body[0], P.Await) and wait.body[0].cond is None
                and not _waits(wait.body[1:])):
            return body
        def is_k(t, v):
            return t.op == "const" and t.val == v
        ready = {a.var.name for a in g0 if is_k(a.value, 1)}
        j = k + 1
        g1 = []
        while j < len(body) and isinstance(body[j], P.Assign) and not body[j].nb:
            g1.append(body[j])
            j += 1
        drop = [a for a in g1 if a.var.name in ready and is_k(a.value, 0)]
        if len(ready) != 1 or len(drop) != 1:
            return body
        w = self.d.var(next(iter(ready)))
        ins = sorted(x for x in set().union(*(_leaves(a.value) for a in g1))
                     if self.d.var(x).kind == "in")
        qv = self.var(f"{self.p.name}_pl_qv", 1, "pipeline: get buffer full")
        qs = {x: self.var(f"{self.p.name}_pl_q_{x}", self.d.var(x).w,
                          f"pipeline: get buffer of {x}") for x in ins}
        sub = {T.var(x, qs[x].w): T.var(qs[x].name, qs[x].w) for x in ins}
        fire = T.land(T.var(w.name, 1), T.lnot(wait.post))
        take = [dc.replace(a, value=T.substitute(a.value, sub)) for a in g1 if a is not drop[0]]
        mode = self.loop.attrs.get("fw_in", "bypass")
        if mode == "skid":
            # 2 entries, filled after stage 0 takes (rewrite puts the fill
            # after the stages): stage 0 reads only q0's register, and ready
            # (w) is a register, low only with both full
            qv1 = self.var(f"{self.p.name}_pl_qv1", 1, "pipeline: get skid entry full")
            q1 = {x: self.var(f"{self.p.name}_pl_q1_{x}", self.d.var(x).w,
                              f"pipeline: get skid entry of {x}") for x in ins}
            v0, v1 = T.var(qv.name, 1), T.var(qv1.name, 1)
            one, zero = T.const(1, 1), T.const(0, 1)
            self.fill = [
                P.If(T.land(T.lnot(v0), v1),          # taken: q1 moves up
                     [P.Assign(qv, one), P.Assign(qv1, zero)] +
                     [P.Assign(qs[x], T.var(q1[x].name, q1[x].w)) for x in ins]),
                P.If(fire, [P.If(v0, [P.Assign(qv1, one)] +
                                 [P.Assign(q1[x], T.var(x, q1[x].w)) for x in ins],
                                 [P.Assign(qv, one)] +
                                 [P.Assign(qs[x], T.var(x, qs[x].w)) for x in ins])]),
                P.Assign(w, T.lnot(v1))]
            snoop = list(wait.body[1:])
            g0 = [a for a in g0 if a.var.name != w.name]
            take += [P.Assign(qv, zero)]
        elif mode == "bypass":
            snoop = list(wait.body[1:]) + [P.If(fire, [P.Assign(qv, T.const(1, 1)),
                                                       P.Assign(w, T.const(0, 1))] +
                                                [P.Assign(qs[x], T.var(x, qs[x].w)) for x in ins])]
            take += [P.Assign(qv, T.const(0, 1)), P.Assign(w, T.const(1, 1))]
        else:
            raise self.err(f"fw_in={mode!r}: needs bypass or skid")
        get = P.Loop(pre=T.lnot(T.var(qv.name, 1)),
                     body=list(g0) + [P.Await(None)] + snoop + self.fill)
        return [get] + take + list(body[j:])

    def schedule(self, ops, get_vars, put_vars, latency) -> List[int]:
        if not ops:
            return []
        r = sdc.Region(self.pi, (), 0, list(ops))
        # a handshake flag read only by an assign (a get's ready, a put's
        # valid) is pinned to stage 0 or the last below, not kept in program
        # order with every op as sdc does with what is seen outside
        hs = get_vars | put_vars
        assigns = [a for a in self.d.assigns if not _leaves(a.value) <= hs]
        d = dc.replace(self.d, assigns=assigns,
                       procs=[dc.replace(q, timed=False, body=list(ops)) if k == self.pi
                              else q for k, q in enumerate(self.d.procs)])
        sdc.build(d, r, self.model, self.budget)
        for j, a in enumerate(ops):
            touched = {a.var.name} | _leaves(a.value)
            if touched & get_vars:
                r.edges.append(sdc.Edge(sdc.START, j, 0, f"{sdc._n(a)} uses the get: stage 0"))
            if touched & put_vars:
                r.edges.append(sdc.Edge(j, sdc.END, 0, f"{sdc._n(a)} uses the put: last stage"))
        if latency is not None:
            r.edges.append(sdc.Edge(sdc.END, sdc.START, -int(latency),
                                    f"fw_latency {latency}"))
        try:
            s = sdc.min_regs(r, None if latency is None else int(latency))
        except sdc.Infeasible as e:
            raise self.err(str(e)) from None
        return [s[j] for j in range(len(ops))]

    def liveness(self, ops, stage, L, port_vars, observed) -> List[List[P.Var]]:
        """live[k]: vars written in stages <= k and read in a later stage, or
        *observed* (the registers between stage k and k+1)."""
        written: Dict[str, int] = {}             # var -> stage of its last write so far
        live: List[Dict[str, P.Var]] = [dict() for _ in range(L)]
        wset = {a.var.name for a in ops}
        for j, a in enumerate(ops):
            for x in sorted(_leaves(a.value)):
                if x in written:
                    for k in range(written[x], stage[j]):
                        live[k][x] = self.d.var(x)
                elif x in wset and x not in port_vars:
                    raise self.err(f"{x} is read before the body writes it, and written: "
                                   "a value carried to the next pass (not pipelined yet)")
            written[a.var.name] = stage[j]
        for x in sorted(observed & set(written)):
            for k in range(written[x], L):
                live[k][x] = self.d.var(x)
        return [list(lv.values()) for lv in live]

    def rewrite(self, ii, get, pre_await, snoop, put, ops, stage, live, L) -> P.Loop:
        pn = self.p.name
        stall = self.loop.attrs.get("fw_stall", "global")
        skids: Set[int] = set()
        if isinstance(stall, str) and stall.startswith("skid:"):
            try:
                skids = {int(x) for x in stall[5:].replace(",", "/").split("/")}
            except ValueError:
                skids = {-1}
            if not skids or any(not 0 <= k < L for k in skids):
                raise self.err(f"fw_stall={stall!r}: needs skid:<k>/<k>... with 0 <= k < "
                               f"{L} (the boundaries after stages 0..{L - 1})")
            stall = "valid"
        elif stall == "none":
            # no stall: every stage moves every cycle; an item the put cannot
            # take is overwritten, so only where nothing downstream blocks
            if not self.loop.attrs.get("fw_static"):
                raise self.err("fw_stall='none': the put can block and would lose items; "
                               "set fw_static=1 when its consumer is always ready "
                               "(a scheduled region)")
            if self.out_skid is not None:
                raise self.err("fw_stall='none' with fw_out=skid: nothing stalls, "
                               "so there is nothing for the skid to hold")
        elif stall not in ("global", "valid", "credit"):
            raise self.err(f"fw_stall={stall!r}: needs global, valid, none, credit or "
                           "skid:<k>/...")
        free_run = stall in ("none", "credit")
        en = (None if free_run else
              self.var(f"{pn}_pl_en", 1, "pipeline: global enable"))
        v0 = self.var(f"{pn}_pl_v0", 1, "pipeline: stage 0 has an item")
        valid = [v0] + [self.var(f"{pn}_pl{k}_v", 1, f"pipeline: stage {k} valid")
                        for k in range(1, L + 1)]
        regs = [{v.name: self.var(f"{pn}_pl{k + 1}_{v.name}", v.w,
                                  f"pipeline: {v.name} into stage {k + 1}")
                 for v in lv} for k, lv in enumerate(live)]
        cyc: List[P.Stmt] = []
        has = T.lnot(get.pre)
        if ii > 1:
            w = max(1, (ii - 1).bit_length())
            c = self.var(f"{pn}_pl_c", w, f"pipeline: ii {ii} phase")
            has = T.land(has, T.eq(T.var(c.name, w), T.const(0, w)))
        take: List[P.Stmt] = []
        if stall == "credit":
            D = self.loop.attrs.get("fw_credit_depth", L + 1)
            if not isinstance(D, int) or D < 1:
                raise self.err(f"fw_credit_depth={D!r}: needs an integer >= 1")
            cw = D.bit_length()
            used = self.var(f"{pn}_pl_used", cw, "pipeline: items in the stages and credit FIFO")
            cnt = self.var(f"{pn}_pl_fc", cw, "pipeline: credit FIFO entries full")
            uv, cv_ = T.var(used.name, cw), T.var(cnt.name, cw)
            has = T.land(has, T.ult(uv, T.const(D, cw)))
            take = [P.Assign(used, T.add(uv, T.const(1, cw)))]
        cyc.append(P.Assign(v0, has))
        vL = T.var(valid[L].name, 1)
        place: List[P.Stmt] = []
        if stall == "none":
            pass
        elif stall == "credit":
            # the put's own entry first; behind it a collapsing FIFO (entry 0
            # the head). Before the stages the head moves into a drained put;
            # the last stage puts its item straight into the put if that is
            # free, else at the FIFO's tail. Either move into the put returns
            # a credit
            put_ops, ren = self.out_skid
            fe = [{x: self.var(f"{pn}_pl_f{i}_{x}", v.w, f"pipeline: credit FIFO entry {i} of {x}")
                   for x, v in ren.items()} for i in range(D)]
            dec = P.Assign(used, T.sub(uv, T.const(1, cw)))
            pop = list(put_ops) + [P.Assign(self.d.var(x), T.var(fe[0][x].name, fe[0][x].w))
                                   for x in ren]
            for i in range(D - 1):
                pop += [P.Assign(fe[i][x], T.var(fe[i + 1][x].name, fe[i + 1][x].w)) for x in ren]
            pop += [P.Assign(cnt, T.sub(cv_, T.const(1, cw))), dec]
            cyc.append(P.If(T.land(T.lnot(put.post), T.ne(cv_, T.const(0, cw))), pop))
            push = [P.If(T.eq(cv_, T.const(i, cw)),
                         [P.Assign(fe[i][x], T.var(v.name, v.w)) for x, v in ren.items()])
                    for i in range(D)]
            place = [P.If(put.post, push + [P.Assign(cnt, T.add(cv_, T.const(1, cw)))],
                          list(put_ops) +
                          [P.Assign(self.d.var(x), T.var(v.name, v.w)) for x, v in ren.items()] +
                          [dec])]
        elif self.out_skid is None:
            cyc.append(P.Assign(en, T.lnot(T.land(vL, put.post))))
        else:
            # fw_out=skid: a second output entry (ov1, the data's _o1 copies)
            # behind the put's own (its flags, the observed data); the stages
            # move while that entry is free at the cycle start, so en is a
            # register, not the put's ready. Before the stages the entry moves
            # up into a drained put; the last stage puts its item into
            # whichever is free, right after its ops (earlier stages write
            # the same copies)
            put_ops, ren = self.out_skid
            ov1 = self.var(f"{pn}_pl_ov1", 1, "pipeline: output skid entry full")
            o1 = {x: self.var(f"{pn}_pl_o1_{x}", v.w, f"pipeline: output skid entry of {x}")
                  for x, v in ren.items()}
            ov = T.var(ov1.name, 1)
            cyc.append(P.Assign(en, T.lnot(ov)))
            cyc.append(P.If(T.land(T.lnot(put.post), ov),
                            list(put_ops) + [P.Assign(ov1, T.const(0, 1))] +
                            [P.Assign(self.d.var(x), T.var(o1[x].name, o1[x].w)) for x in ren]))
            place = [P.If(put.post,
                          [P.Assign(ov1, T.const(1, 1))] +
                          [P.Assign(o1[x], T.var(v.name, v.w)) for x, v in ren.items()],
                          list(put_ops) +
                          [P.Assign(self.d.var(x), T.var(v.name, v.w)) for x, v in ren.items()])]
        # fw_stall=valid: stage k moves when the stage after it is empty or
        # moves (en_L is the global one)
        ens = [en] * (L + 1)
        skid_at: Dict[int, Tuple[P.Var, Dict[str, P.Var], P.Var]] = {}
        if stall == "valid":
            ens = [self.var(f"{pn}_pl_en{k}", 1, f"pipeline: stage {k} enable")
                   for k in range(L)] + [en]
            for k in reversed(range(L)):
                free = T.lor(T.lnot(T.var(valid[k + 1].name, 1)), T.var(ens[k + 1].name, 1))
                if k not in skids:
                    cyc.append(P.Assign(ens[k], free))
                    continue
                # skid:k: a second entry between stage k and k+1; stage k
                # moves while it is empty (en_k a register, the ripple from
                # downstream stops here). The item goes into the first entry
                # if that one frees this cycle, else into the second; a full
                # second entry moves up when the first frees
                sv = self.var(f"{pn}_pl{k + 1}_sv", 1, f"pipeline: stage {k + 1} skid entry full")
                sr = {v.name: self.var(f"{pn}_pl{k + 1}_s_{v.name}", v.w,
                                       f"pipeline: {v.name} into stage {k + 1}, skid entry")
                      for v in live[k]}
                fr = self.var(f"{pn}_pl{k + 1}_free", 1, f"pipeline: stage {k + 1} entry frees")
                cyc.append(P.Assign(fr, free))
                cyc.append(P.Assign(ens[k], T.lnot(T.var(sv.name, 1))))
                cyc.append(P.If(T.land(T.var(sv.name, 1), T.var(fr.name, 1)),
                                [P.Assign(valid[k + 1], T.const(1, 1), nb=True),
                                 P.Assign(sv, T.const(0, 1), nb=True)] +
                                [P.Assign(regs[k][x], T.var(r.name, r.w), nb=True)
                                 for x, r in sr.items()]))
                skid_at[k] = (sv, sr, fr)
        moves: List[P.Stmt] = []
        # stages in order: the last one's values are left in the vars, where
        # the continuous assigns see them (the stage registers are written
        # nonblocking, so the order does not change what moves)
        for k in range(L + 1):
            seg: List[P.Stmt] = []
            if k > 0:
                seg += [P.Assign(v, T.var(regs[k - 1][v.name].name, v.w)) for v in live[k - 1]]
            if k == 0:
                seg += take
            seg += [ops[j] for j in range(len(ops)) if stage[j] == k]
            vk = T.var(valid[k].name, 1)
            to_next = [P.Assign(valid[k + 1], vk, nb=True)] if k < L else []
            if k < L:
                seg += [P.Assign(regs[k][v.name], T.var(v.name, v.w), nb=True) for v in live[k]]
                if k in skid_at:
                    sv, sr, fr = skid_at[k]
                    nxt = seg[len(seg) - len(live[k]):]
                    seg[len(seg) - len(live[k]):] = [P.If(
                        T.var(fr.name, 1), nxt,
                        [P.Assign(sr[v.name], T.var(v.name, v.w), nb=True) for v in live[k]])]
                    to_next = [P.If(T.var(fr.name, 1), to_next, [P.Assign(sv, vk, nb=True)])]
            else:
                seg += place
            # stage 0 idle: the get's wait code, only if it has no item (at
            # ii > 1 it also idles off-phase with one waiting: a get that
            # raised its ready then would take a second over it)
            # (with credit, also when it is out of credits)
            idle = (list(pre_await) if (ii == 1 and stall != "credit") or not pre_await
                    else [P.If(get.pre, list(pre_await))])
            mk = [P.If(vk, seg, idle if k == 0 else [])] + to_next
            if ii > 1 and (k == L if stall in ("global", "none", "credit") else k == 0):
                cv = T.var(c.name, c.w)
                mk.append(P.Assign(c, T.ite(T.eq(cv, T.const(ii - 1, c.w)), T.const(0, c.w),
                                            T.add(cv, T.const(1, c.w)))))
            if stall == "valid":
                cyc.append(P.If(T.var(ens[k].name, 1), mk))
            else:
                moves += mk
        if stall == "global":
            cyc.append(P.If(T.var(en.name, 1), moves))
        elif free_run:
            cyc += moves
        # the one await is where the put's data is observed now
        obs = [o for w in (get, put) for s in w.body if isinstance(s, P.Await)
               for o in s.observe]
        # fw_in=skid: the get buffer fills after stage 0 has taken from it
        rest = [s for s in snoop if not any(s is f for f in self.fill)]
        body = cyc + self.fill + [P.Await(None, label="pipeline", observe=obs)] + rest
        attrs = dict(self.loop.attrs)
        attrs["fw_pipelined"] = L + 1
        return P.Loop(body=body, attrs=attrs)
