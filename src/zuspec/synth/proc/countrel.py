"""One count per stream: a count read only as ``r != 0`` is replaced by a
declared predicate over the other counts and a small hold register.

Two counts of one stream (axi_dma wr_eng: AXIS beats left ``in_left`` beside
bytes left ``left`` and W beats left ``out_left``; rd_data: R beats left beside
AXIS beats left) differ by a per-command amount. When the extra count is read
only as ``r != 0`` (``r == 0``, ``|r``), it can go: a hold register ``e``
(``flag``) takes a declared per-command value (``load``) whenever ``r`` is
loaded and keeps it otherwise, and every ``r != 0`` reads a declared
predicate ``nz`` over the surviving registers and ``e``.

The relation between ``r`` and the other counts is usually inductive over
several registers (``in_left == W beats left - e`` where the W beats left is
itself a function of ``left``, ``out_left`` and alignment), so no syntactic
rule proves it. The pass proves the rewrite instead (with the declared ``value`` of the
dropped count as a hint): :func:`~.seqequiv.prove`
(signal correspondence, unbounded) on the netlist before and after. Anything
short of "equal" refuses the rewrite with the prover's reason, and the
netlist is returned unchanged. So a wrong declaration can cost a missed
optimization, never a wrong design.

Which arms load ``r``: ``r``'s next value is a selection tree; an arm that
does not read ``r`` is a load (``e`` takes ``load`` there), an arm that
reads ``r`` (hold, decrement) keeps ``e``.

Entry point: :func:`count_relation` (on a lowered Netlist). fw-hdl-gpform
17.2 (prototype: glib16 wr_eng.sv / rd_data.sv, 16.2b).
"""
from __future__ import annotations

import dataclasses as dc
from typing import List, Optional, Tuple

from . import term as T


@dc.dataclass
class CountRel:
    """Declaration: drop count ``reg``; ``r != 0`` reads ``nz``.

    ``flag``/``flag_w``/``flag_init``: the hold register ``e`` (a new name);
    ``load``: e's value where ``reg`` is loaded (a term over the netlist's
    signals as they are in that cycle, e.g. the command fields);
    ``nz``: a 1-bit term over the netlist's registers and ``T.var(flag, flag_w)``.
    """
    reg: str
    flag: str
    flag_w: int
    load: T.Term
    nz: T.Term
    flag_init: int = 0
    # the relation itself, ``reg == value`` (a term of reg's width over the
    # rewritten netlist's signals): a proof hint only. It is a wire of the
    # netlist the prover sees, so signal correspondence can put it in one
    # class with the dropped register; without it the prover rarely finds
    # the multi-register invariant that makes ``nz`` inductive.
    value: Optional[T.Term] = None
    # other registers that go with the count, each read as a declared term
    # over the rewritten netlist (rd_data ``in_act``: a lagging ``in_left !=
    # 0``, read as ``!(out_left == 0 && e)``); proved with the rest
    drop: dict = dc.field(default_factory=dict)
    # the environment's contract, for the proof only: input name -> the input
    # as the environment delivers it (a term over the inputs), substituted on
    # both sides of the proof (rd_data: in_cycles is a function of the other
    # command fields, as rd_addr computes them; wr_eng: a descriptor's len is
    # never 0, which the original does not handle either). ``assume_note``
    # names it in the report, so the producer's side can be checked.
    assume: dict = dc.field(default_factory=dict)
    assume_note: str = ""
    # where ``e`` takes ``load`` (a 1-bit term, this cycle's signals); by
    # default, the arms of reg's next (an ite tree) that do not read reg. Give
    # it when lowering has split reg's next into bit slices (wr_eng: a concat
    # of per-slice ite trees, none of whose top-level arms is free of reg, so
    # the default never loads)
    when: Optional[T.Term] = None
    # strengthening for a full proof by k-induction: (name, 1-bit term) pairs
    # over the original netlist's registers and ``flag``, which with "every
    # register both sides keep is equal" make the equivalence inductive
    # (signal correspondence and abc pdr do not find them for the axi_dma
    # counts: 17.2c). Proved with the rest; tried first when ``sby_dir`` is set
    invariants: list = dc.field(default_factory=list)
    kind_depth: int = 3


def _hold_tree(t: T.Term, rv: T.Term, ev: T.Term, load: T.Term) -> T.Term:
    if t.op == "ite":
        return T.ite(t.args[0], _hold_tree(t.args[1], rv, ev, load),
                     _hold_tree(t.args[2], rv, ev, load))
    return ev if rv in T.leaves(t) else load


def _reads(ts) -> set:
    out = set()
    for t in ts:
        out |= {x.name for x in T.leaves(t) if x.op == "var"}
    return out


def rewrite(nl, rel: CountRel):
    """(after netlist, None) or (None, reason): the rewrite, unproved."""
    by = {r.name: r for r in nl.regs}
    r = by.get(rel.reg)
    if r is None:
        return None, f"{rel.reg}: no such register"
    names = set(by) | {n for n, _ in nl.wires} | {n for n, _ in nl.outputs} | \
        {n for n, _ in nl.inputs}
    if rel.flag in names:
        return None, f"{rel.flag}: name taken"
    if rel.nz.w != 1 or rel.load.w != rel.flag_w:
        return None, "nz must be 1 bit, load flag_w bits"
    rv = T.var(r.name, r.w)
    ev = T.var(rel.flag, rel.flag_w)
    z = T.const(0, r.w)
    m = {T.eq(rv, z): T.not_(rel.nz), T.ne(rv, z): rel.nz, T.redor(rv): rel.nz}
    for dn, dt in rel.drop.items():
        if dn not in by:
            return None, f"{dn}: no such register"
        if dt.w != by[dn].w:
            return None, f"{dn}: declared term is {dt.w} bits, register {by[dn].w}"
        m[T.var(dn, by[dn].w)] = dt
    memo: dict = {}
    f = lambda t: T.substitute(t, m, memo)   # noqa: E731
    gone = {rel.reg} | set(rel.drop)
    regs = [dc.replace(x, next=f(x.next)) for x in nl.regs if x.name not in gone]
    wires = [(n, f(t)) for n, t in nl.wires]
    outputs = [(n, f(t)) for n, t in nl.outputs]
    left = gone & _reads([x.next for x in regs] + [t for _, t in wires] +
                             [t for _, t in outputs])
    if left:
        return None, f"{', '.join(sorted(left))} is read other than as declared"
    if rel.when is not None and rel.when.w != 1:
        return None, "when must be 1 bit"
    # ``when`` may read reg as declared (e.g. a register's next): it is read
    # after the substitution, like the rest of the netlist
    if gone & _reads([rel.load, rel.nz] + list(rel.drop.values()) +
                     ([f(rel.when)] if rel.when is not None else [])):
        return None, f"the declaration reads {rel.reg}"
    regs.append(type(r)(rel.flag, rel.flag_w, rel.flag_init,
                        f(_hold_tree(r.next, rv, ev, rel.load) if rel.when is None
                          else T.ite(rel.when, rel.load, ev)),
                        origin=f"count {rel.reg} replaced (17.2)"))
    shapes = {k: v for k, v in nl.reg_shapes.items() if k not in gone}
    shapes[rel.flag] = (rel.flag_w, rel.flag_init)
    after = dc.replace(nl, regs=regs, wires=wires, outputs=outputs, reg_shapes=shapes,
                       report=list(nl.report))
    return after, None


def _assume(nl, m: dict):
    """nl with each input in ``m`` read as its contracted value."""
    if not m:
        return nl
    ins = dict(nl.inputs)
    sub = {T.var(n, ins[n]): t for n, t in m.items()}
    memo: dict = {}
    f = lambda t: T.substitute(t, sub, memo)   # noqa: E731
    return dc.replace(nl, regs=[dc.replace(x, next=f(x.next)) for x in nl.regs],
                      wires=[(n, f(t)) for n, t in nl.wires],
                      outputs=[(n, f(t)) for n, t in nl.outputs])


def count_relation(nl, rels: List[CountRel], *, report: Optional[List[str]] = None,
                   sby_dir: Optional[str] = None, sby_timeout_s: Optional[float] = 300.0,
                   bounded_k: Optional[int] = None, **prove_kw) -> Tuple[object, List[str]]:
    """Apply each declaration in turn, keeping it only if proved equal.
    Returns (netlist, notes): one note per declaration, "<reg>: replaced by
    <flag>" or "<reg>: refused: <reason>". When signal correspondence
    leaves the rewrite "unknown" and ``sby_dir`` is given, SymbiYosys
    (abc pdr, unbounded) is asked too; its PASS is a proof.
    A declaration with ``invariants`` is proved by k-induction (sby smtbmc)
    when ``sby_dir`` is given, before anything else; if that fails it is
    refused (or, with ``bounded_k``, falls back to the bounded check).
    ``bounded_k``: instead of a proof, a bounded check of k cycles from reset
    (for exploration only: the full proofs of the axi_dma declarations take
    longer than an emit; the note then says "bounded k=<k>, not proved")."""
    import os
    from .seqequiv import prove, prove_sby
    notes = []
    for rel in rels:
        after, why = rewrite(nl, rel)
        bad = [n for n in rel.assume if n not in dict(nl.inputs)]
        if after is not None and (bad or (rel.assume and nl.instances)):
            after, why = None, f"assume: {', '.join(bad) or 'instances'} not supported"
        if after is not None:
            sfx = f" (assumes {rel.assume_note or ', '.join(rel.assume)})" if rel.assume else ""
            pb, pa = _assume(nl, rel.assume), _assume(after, rel.assume)
            chk = pa
            if rel.value is not None:
                chk = dc.replace(pa, wires=list(pa.wires) + [(f"{rel.reg}__rel", rel.value)])
            if rel.invariants and sby_dir is not None:
                st, secs = prove_sby(pb, pa, os.path.join(sby_dir, rel.reg + "_kind"),
                                     engine="smtbmc boolector", depth=rel.kind_depth,
                                     strengthen=rel.invariants, keep_equal=True,
                                     timeout_s=sby_timeout_s)
                if st == "PASS":
                    nl = after
                    notes.append(f"{rel.reg}: replaced by {rel.flag} (k-induction depth "
                                 f"{rel.kind_depth}, {len(rel.invariants)} invariants, {secs:.0f} s){sfx}")
                    continue
                kind = f"k-induction: {st} ({secs:.0f} s)"
                if not bounded_k:
                    notes.append(f"{rel.reg}: refused: {kind}")
                    continue
            if bounded_k:
                from .equiv import check_bounded
                res = check_bounded(pb, pa, k=bounded_k)
                if res.status == "equal":
                    nl = after
                    notes.append(f"{rel.reg}: replaced by {rel.flag} (bounded k={bounded_k}, not proved){sfx}")
                    continue
                notes.append(f"{rel.reg}: refused: bounded k={bounded_k}: {res.status}: {res.describe(False)}")
                continue
            res = prove(pb, chk, **prove_kw)
            if res.status == "equal":
                nl = after
                notes.append(f"{rel.reg}: replaced by {rel.flag}{sfx}")
                continue
            why = f"{res.status}: {res.describe(False)}"
            if res.status == "unknown" and sby_dir is not None:
                st, secs = prove_sby(pb, pa, os.path.join(sby_dir, rel.reg),
                                     timeout_s=sby_timeout_s)
                if st == "PASS":
                    nl = after
                    notes.append(f"{rel.reg}: replaced by {rel.flag} (sby pdr, {secs:.0f} s){sfx}")
                    continue
                why += f"; sby: {st} ({secs:.0f} s)"
        notes.append(f"{rel.reg}: refused: {why}")
    if report is not None:
        report.extend("count relation: " + n for n in notes)
    return nl, notes
