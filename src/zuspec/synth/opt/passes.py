"""The optimizer's netlist passes: sequential constants, register
correspondence, bit-level cone of influence, constant-register removal, and
the helpers they share (substitution over the whole netlist, the observable
roots and the needed-bit masks). They run on the optimization IR
(:class:`~zuspec.synth.proc.lower.Netlist` and its tables) from the pass
manager; their order is :mod:`zuspec.synth.opt.pipeline`."""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

from ..proc import term as T

if TYPE_CHECKING:
    from ..proc.lower import Netlist, Reg


def _check_defined(nl: Netlist) -> None:
    """Every signal a term reads is a register, an input, a wire or a net
    (a pass that removes a register must leave no reference to it)."""
    known = ({r.name for r in nl.regs} | {n for n, _ in nl.inputs} | {n for n, _ in nl.wires}
             | {n for n, _ in nl.nets} | {m.name for m in nl.mems})
    terms = [r.next for r in nl.regs] + [t for _, t in nl.wires] + [t for _, t in nl.outputs]
    terms += [c.term for i in nl.instances for c in i.conns if c.term is not None]
    seen: Set[T.Term] = set()
    for t in terms:
        for x in T.leaves(t):
            if x not in seen:
                seen.add(x)
                if x.name not in known:
                    from ..proc.lower import LowerError
                    raise LowerError(f"internal: {x.name} is read but no longer defined")


def _reg_corr(nl: Netlist) -> bool:
    """Register correspondence by partition refinement (van Eijk): start from
    classes of register bits with the same reset value; substitute each class
    by its representative in every next-state term and split classes whose
    members' next-state bits differ; repeat until stable. What is left is an
    inductive invariant (equal after reset, and equal next whenever equal
    now), so each bit can be replaced by its representative. Next-state terms
    are compared structurally (hash-consed), which is sound and cheap."""
    regs = [r for r in nl.regs if not _is_const_reg(r)]
    outs = {t.name for _, t in nl.outputs if t.op == "var"}
    # representatives: registers that are outputs first (they stay anyway)
    regs.sort(key=lambda r: r.name not in outs)
    # bits already constant (next is the reset value) take no part
    bits = []
    for r in regs:
        for b in range(r.w):
            nb = T.slice_(r.next, b, 1)
            if not (nb.is_const and nb.val == (r.init >> b) & 1):
                bits.append((r, b))
    cls: Dict[Tuple[str, int], int] = {(r.name, b): (r.init >> b) & 1 for r, b in bits}
    n_cls = len(set(cls.values()))
    while True:
        rep: Dict[int, Tuple[Reg, int]] = {}
        for r, b in bits:
            rep.setdefault(cls[(r.name, b)], (r, b))
        m = _corr_map(regs, cls, rep)
        memo: Dict[T.Term, T.Term] = {}
        ids: Dict[tuple, int] = {}
        new: Dict[Tuple[str, int], int] = {}
        for r in regs:
            sn = T.substitute(r.next, m, memo) if m else r.next
            for b in range(r.w):
                if (r.name, b) in cls:
                    key = (cls[(r.name, b)], T.slice_(sn, b, 1))
                    new[(r.name, b)] = ids.setdefault(key, len(ids))
        if len(ids) == n_cls:
            break
        cls, n_cls = new, len(ids)
    # merged bits of registers that are not outputs
    gone = [(r, b) for r, b in bits if rep[cls[(r.name, b)]] != (r, b) and r.name not in outs]
    if not gone or not m:
        return False
    _subst_all(nl, m)
    # what was merged is referenced nowhere now: tie it to its reset value
    by = {}
    for r, b in gone:
        by.setdefault(r.name, set()).add(b)
    for r in regs:
        bs = by.get(r.name)
        if bs:
            parts = [T.const((r.init >> b) & 1, 1) if b in bs else T.slice_(r.next, b, 1)
                     for b in range(r.w)]
            r.next = T.concat(*reversed(parts))
    from ..proc.lower import _ranges
    pairs: Dict[Tuple[str, str], List[int]] = {}
    for r, b in gone:
        rr, _rb = rep[cls[(r.name, b)]]
        pairs.setdefault((r.name, rr.name), []).append(b)
    nl.report.append(f"register correspondence: {len(gone)} register bits equal to others: "
                     + ", ".join(f"{a}[{_ranges(bs)}] = {b_}" for (a, b_), bs in pairs.items()))
    return True


def _corr_map(regs, cls, rep) -> Dict[T.Term, T.Term]:
    m: Dict[T.Term, T.Term] = {}
    for r in regs:
        q = T.var(r.name, r.w)
        parts = []
        moved = False
        for b in range(r.w):
            k = cls.get((r.name, b))
            rr, rb = rep[k] if k is not None else (r, b)
            if rr is not r or rb != b:
                moved = True
            parts.append(T.slice_(T.var(rr.name, rr.w), rb, 1))
        if moved:
            m[q] = T.concat(*reversed(parts))
    return m


def _is_const_reg(r: Reg) -> bool:
    return r.next.is_const and r.next.val == r.init


def _drop_const_regs(nl: Netlist) -> None:
    """Remove registers whose next value is their reset value. An output that
    is such a register (outputs keep the register var) becomes the constant."""
    gone = {r.name: T.const(r.init, r.w) for r in nl.regs if _is_const_reg(r)}
    if not gone:
        return
    nl.regs = [r for r in nl.regs if r.name not in gone]
    # a register _coi made constant can still be read by bits nothing
    # needs (bit 10 of an add whose operand's bit 12 is the register): the
    # reads become its constant, so no term reads a register that is gone
    _subst_all(nl, {T.var(n, c.w): c for n, c in gone.items()})
    nl.outputs = [(n, gone[t.name] if t.op == "var" and t.name in gone else t)
                  for n, t in nl.outputs]


def _subst_all(nl: Netlist, m: Dict[T.Term, T.Term]) -> None:
    nl.record_subst(m)
    memo: Dict[T.Term, T.Term] = {}
    for r in nl.regs:
        r.next = T.substitute(r.next, m, memo)
    if nl.trace:
        tr: Dict[T.Term, list] = {}
        for t, ss in nl.trace.items():
            tr.setdefault(T.substitute(t, m, memo), []).extend(ss)
        nl.trace = tr
    # an output that is a register stays the register (it keeps its constant
    # bits itself); anything else is rewritten
    nl.outputs = [(n, t if t.op == "var" else T.substitute(t, m, memo)) for n, t in nl.outputs]
    nl.wires = [(n, T.substitute(t, m, memo)) for n, t in nl.wires]
    for inst in nl.instances:
        for c in inst.conns:
            if c.term is not None:
                c.term = T.substitute(c.term, m, memo)


def _seq_const(nl: Netlist) -> bool:
    m: Dict[T.Term, T.Term] = {}
    for r in nl.regs:
        if _is_const_reg(r):
            continue
        q = T.var(r.name, r.w)
        bits = []
        any_const = False
        for i in range(r.w):
            qb = T.slice_(q, i, 1)
            ib = (r.init >> i) & 1
            nb = T.slice_(r.next, i, 1)
            if nb.is_const and nb.val == ib:
                # made constant in an earlier round: substituted, but no news
                # (counting it kept optimize()'s fixpoint from converging)
                bits.append(T.const(ib, 1))
            elif _only_self_or(nb, qb, ib):
                bits.append(T.const(ib, 1))
                any_const = True
            else:
                bits.append(qb)
        if any_const:
            m[q] = T.concat(*reversed(bits))
    if not m:
        return False
    _subst_all(nl, m)
    for r in nl.regs:
        if T.var(r.name, r.w) in m:
            val = m[T.var(r.name, r.w)]
            # constant bits of the register keep their reset value
            r.next = T.concat(*[
                T.const((r.init >> i) & 1, 1) if T.slice_(val, i, 1).is_const
                else T.slice_(r.next, i, 1) for i in reversed(range(r.w))])
    return True


def _only_self_or(t: T.Term, qb: T.Term, ib: int) -> bool:
    """Every leaf of the if-then-else tree *t* is the register bit or the
    constant *ib*."""
    stack = [t]
    while stack:
        x = stack.pop()
        if x is qb:
            continue
        if x.is_const:
            if x.val != ib:
                return False
            continue
        if x.op == "ite":
            stack.append(x.args[1])
            stack.append(x.args[2])
            continue
        if x.op in ("and", "or") and x.w == 1:
            # 1-bit and/or of the bit with conditions: ib=0 & and-form keeps 0, etc.
            if x.op == "and" and ib == 0 and any(a is qb for a in x.args):
                continue
            if x.op == "or" and ib == 1 and any(a is qb for a in x.args):
                continue
        return False
    return True


def _roots(nl: Netlist) -> List[T.Term]:
    """What is observable: outputs, continuous assignments, instance inputs."""
    roots = [t for _n, t in nl.outputs] + [t for _n, t in nl.wires]
    for inst in nl.instances:
        for c in inst.conns:
            if c.var is not None:
                roots.append(T.var(c.var.name, c.var.w))
            if c.term is not None:
                roots.append(c.term)
    return roots


def _needed(nexts: Dict[str, T.Term], roots: List[T.Term]) -> Dict[str, int]:
    """Bit-level cone of influence: per register (name -> next term), the
    mask of its bits that the roots depend on, through any chain of
    registers."""
    regs = nexts
    need: Dict[str, int] = {}          # reg name -> needed bit mask
    work: List[Tuple[str, int]] = []

    def mark_term(t: T.Term, bitmask: Optional[int] = None) -> None:
        """Mark the register bits *t* (or the given bits of it) depends on."""
        stack = [(t, (1 << t.w) - 1 if bitmask is None else bitmask)]
        seen = set()
        while stack:
            x, bm = stack.pop()
            if bm == 0 or (x, bm) in seen:
                continue
            seen.add((x, bm))
            op = x.op
            if op == "const":
                continue
            if op == "var":
                if x.name in regs:
                    old = need.get(x.name, 0)
                    new = old | bm
                    if new != old:
                        need[x.name] = new
                        work.append((x.name, new & ~old))
                continue
            if op == "slice":
                stack.append((x.args[0], bm << x.val))
            elif op == "concat":
                pos = x.w
                for a in x.args:
                    pos -= a.w
                    stack.append((a, (bm >> pos) & ((1 << a.w) - 1)))
            elif op in ("and", "or", "xor", "not"):
                for a in x.args:
                    stack.append((a, bm))
            elif op == "ite":
                stack.append((x.args[0], 1))
                stack.append((x.args[1], bm))
                stack.append((x.args[2], bm))
            elif op in ("add", "sub"):
                hi = bm.bit_length()
                low = (1 << hi) - 1
                for a in x.args:
                    stack.append((a, low))
            else:
                for a in x.args:
                    stack.append((a, (1 << a.w) - 1))

    for t in roots:
        mark_term(t)
    while work:
        name, bm = work.pop()
        mark_term(regs[name], bm)
    return need


def _coi(nl: Netlist) -> bool:
    regs = {r.name: r for r in nl.regs if not _is_const_reg(r)}
    need = _needed({n: r.next for n, r in regs.items()}, _roots(nl))
    changed = False
    for name, r in regs.items():
        nb = need.get(name, 0)
        full = (1 << r.w) - 1
        if nb == full:
            continue
        # dead bits hold their reset value
        parts = []
        for i in reversed(range(r.w)):
            if (nb >> i) & 1:
                parts.append(T.slice_(r.next, i, 1))
            else:
                parts.append(T.const((r.init >> i) & 1, 1))
        nn = T.concat(*parts)
        if nn is not r.next:
            r.next = nn
            changed = True
    return changed
