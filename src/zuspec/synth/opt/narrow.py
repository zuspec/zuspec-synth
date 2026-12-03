"""Narrowing (A3): operations computed on fewer bits.

:func:`narrow_ops` rewrites arithmetic and compares whose operands (or
result) need fewer bits than their width, from the shared analyses
(``opt.analysis``: known bits and ranges) and from structure (an operand
that is a sign extension):

- ``add``/``sub``/``mul``/``ite`` whose result has its high bits known zero
  become the narrow operation, zero-extended (``T.slice_`` pushes the slice
  into the operands);
- ``add``/``sub``/``mul`` whose operands are sign copies above ``s`` bits
  (a sign extension, a small constant, or a value whose high bits are zero)
  become the operation on ``max(s)+1`` bits (``sa+sb`` for ``mul``),
  sign-extended;
- ``eq``/``ult``/``slt`` on operands whose high bits are zero, or sign
  copies, compare only the low bits;
- ``(x + k1) + k2`` becomes ``x + (k1+k2)``, also through a zero extension
  of ``x + k1`` that cannot wrap; ``add``/``sub`` whose operands have low bits
  known zero (``{x, 00} + 4``) add only the high bits.

A rewrite is made only when it is strictly narrower, so the pass reaches a
fixpoint. No solver.

:func:`narrow_regs` finds registers whose high bits stay zero (a counter that
wraps below a power of two): by induction over the analyses, assuming every
register below ``2**b`` and checking each next value stays below.

:func:`narrow_tables` turns a select or compare that reads one narrow var
through wider arithmetic (a constant table read at ``i - 1``, or
``i + 1 == 15``) into a constant table on that var's known bits, so the
arithmetic ahead of it goes.
"""
from __future__ import annotations

from typing import Dict, List

from ..proc import term as T

ARITH = ("add", "sub", "mul")
CMP = ("eq", "ult", "slt")


def _bc(t: T.Term, bc) -> int:
    """Unsigned significant bits (at least 1)."""
    if t.op == "const":
        return max(1, t.val.bit_length())
    return max(1, min(bc.get(t), t.w))


def _sw(t: T.Term, bc) -> int:
    """Signed significant bits: *t* is the sign extension of its low
    ``_sw`` bits."""
    w = t.w
    if t.op == "const":
        v = T._sv(t)
        return min(w, (v.bit_length() if v >= 0 else (~v).bit_length()) + 1)
    n = min(w, _bc(t, bc) + 1)
    if t.op == "concat":
        x = t.args[-1]
        if x.w < w and T.sext(x, w) is t:
            n = min(n, x.w)
    return n


def _low0(t: T.Term) -> int:
    """Low bits of *t* known zero from its structure."""
    if t.op == "const":
        v = t.val
        return t.w if v == 0 else min(t.w, (v & -v).bit_length() - 1)
    if t.op == "concat":
        n = 0
        for a in reversed(t.args):            # LSB part first
            z = _low0(a)
            n += z
            if z < a.w:
                break
        return n
    if t.op in ("add", "sub"):
        return min(_low0(a) for a in t.args)
    return 0


def _plus_const(t: T.Term):
    """``(x, k)`` if *t* is ``x + k`` (k a constant), else None."""
    if t.op == "add":
        a, c = t.args
        if c.op == "const":
            return a, c.val
        if a.op == "const":
            return c, a.val
    return None


def _chain(t: T.Term, bc):
    """``(x + k1) + k2`` -> ``x + (k1+k2)``; also through a zero extension
    of ``x + k1`` when that inner add cannot wrap."""
    p = _plus_const(t)
    if p is None:
        return None
    y, k2 = p
    w = t.w
    q = _plus_const(y)
    if q is not None:
        x, k1 = q
        return T.add(x, T.const(k1 + k2, w))
    if y.op == "concat" and len(y.args) == 2 and y.args[0].op == "const" \
            and y.args[0].val == 0:
        inner = y.args[1]
        q = _plus_const(inner)
        if q is not None:
            x, k1 = q
            if (1 << _bc(x, bc)) - 1 + k1 < (1 << inner.w):
                return T.add(T.zext(x, w), T.const(k1 + k2, w))
    return None


def _narrow(t: T.Term, bc) -> T.Term:
    op, w = t.op, t.w
    if op == "add":
        r = _chain(t, bc)
        if r is not None:
            return r
    if op in ("add", "sub"):
        # low bits zero in both operands: no carry, add the high bits only
        a, c = t.args
        z = min(_low0(a), _low0(c))
        if 0 < z < w:
            return T.concat(T._arith(op, T.slice_(a, z, w - z), T.slice_(c, z, w - z)),
                            T.const(0, z))
    if op in ARITH or op == "ite":
        best = t
        b = _bc(t, bc)
        if b < w:
            s = T.slice_(t, 0, b)
            if s.op != "slice":
                best = T.zext(s, w)
        if op in ARITH:
            a, c = t.args
            sa, sc = _sw(a, bc), _sw(c, bc)
            n = sa + sc if op == "mul" else max(sa, sc) + 1
            if n < min(w, b) or (n < w and best is t):
                best = T.sext(T._arith(op, T.slice_(a, 0, n), T.slice_(c, 0, n)), w)
        return best
    if op in CMP:
        a, c = t.args
        aw = a.w
        k = max(_bc(a, bc), _bc(c, bc))
        n = max(_sw(a, bc), _sw(c, bc))
        if op == "slt":
            # high bits zero: both non-negative, so an unsigned compare
            if k < aw and k < n:
                return T.ult(T.slice_(a, 0, k), T.slice_(c, 0, k))
            if n < aw:
                return T.slt(T.slice_(a, 0, n), T.slice_(c, 0, n))
            return t
        # eq, ult: zero- and sign-extension both keep them
        m = min(k, n)
        if m < aw:
            f = T.eq if op == "eq" else T.ult
            return f(T.slice_(a, 0, m), T.slice_(c, 0, m))
    return t


_ARMS = object()      # key in narrow_term's memo: per-arm contexts, shared by all levels
ARM_CONTEXTS = 256    # most arm contexts per narrow_term run (big netlists)


def _arm_var(x: T.Term, bc):
    """The var whose value *x* is: the var, or its low bits when the rest
    are known zero. None otherwise."""
    if x.op == "var":
        return x
    if x.op == "slice" and x.val == 0 and x.args[0].op == "var" and _bc(x.args[0], bc) <= x.w:
        return x.args[0]
    return None


def _arm_ctx(bc, memo, v: T.Term, lo: int, hi: int):
    """``(BitCount, memo)`` for an arm where var *v* is in ``[lo, hi]``:
    the seeds of *bc* with *v*'s tightened. None if the arm is never taken
    or there are too many contexts."""
    from .analysis import BitCount, Union, kb_top, refine
    arms = memo.setdefault(_ARMS, {})
    key = (id(bc), v.name, lo, hi)
    r = arms.get(key)
    if r is not None:
        return r[1:]
    if len(arms) >= ARM_CONTEXTS:
        return None
    seeds = dict(bc.union.seeds)
    kb, iv = seeds.get(v.name) or (None, None)
    iv = (0, (1 << v.w) - 1) if iv is None else iv
    lo, hi = max(lo, iv[0]), min(hi, iv[1])
    if lo > hi:
        return None
    seeds[v.name] = refine(kb if kb is not None else kb_top(v.w), (lo, hi), v.w)
    abc = BitCount(Union(seeds))
    am = {_ARMS: arms}
    arms[key] = (bc, abc, am)             # bc kept alive: its id is in the key
    return abc, am


def _in_arms(t: T.Term, bc, memo) -> T.Term:
    """``ite(c, a, b)`` with each arm narrowed by what the select tells of
    a value (:func:`_cond_bound`): where ``x == K`` holds, ``x`` is ``K``;
    where a var (or its known low bits) is bounded, the arm is narrowed
    under that bound; another bounded term is read as its low bits,
    zero-extended, when that is narrower. A second run changes nothing."""
    c, arms = t.args[0], list(t.args[1:])
    for i, taken in ((0, True), (1, False)):
        cb = _cond_bound(c, taken)
        if cb is None:
            continue
        x, (lo, hi) = cb
        if lo > hi:
            continue
        if lo == hi:
            arms[i] = T.substitute(arms[i], {x: T.const(lo, x.w)})
            continue
        v = _arm_var(x, bc)
        if v is not None:
            ctx = _arm_ctx(bc, memo, v, lo, hi)
            if ctx is not None:
                arms[i] = narrow_term(arms[i], ctx[0], ctx[1])
            continue
        k = max(1, hi.bit_length())
        if k < _bc(x, bc):
            arms[i] = T.substitute(arms[i], {x: T.zext(T.slice_(x, 0, k), x.w)})
    if all(a is b for a, b in zip(arms, t.args[1:])):
        return t
    return T.ite(c, arms[0], arms[1])


def narrow_term(t: T.Term, bc, memo: Dict[T.Term, T.Term]) -> T.Term:
    """*t* with every operation narrowed, bottom-up (iterative: deep terms).
    *bc*: a ``BitCount`` (opt.analysis) for the netlist's seeds. In a select's
    arms, the select's bound on a value narrows it too (:func:`_in_arms`)."""
    r = memo.get(t)
    if r is not None:
        return r
    stack = [(t, False)]
    while stack:
        u, done = stack.pop()
        if u in memo:
            continue
        if not done:
            if u.op == "ite":
                # arms first in the select's context, before a rebuild
                # turns the select into and/or bits
                v = _in_arms(u, bc, memo)
                if v is not u:
                    memo[u] = narrow_term(v, bc, memo)
                    continue
            stack.append((u, True))
            stack.extend((x, False) for x in u.args if x not in memo)
            continue
        args = [memo[x] for x in u.args]
        v = T.rebuild(u, args) if any(x is not y for x, y in zip(args, u.args)) else u
        if v is not u:
            # rebuilding simplifies (a slice pushed into an ite, ...) and
            # can make terms not seen yet: narrow those too
            r = narrow_term(v, bc, memo)
        else:
            r = _narrow(v, bc) if v.args else v
            if r is not v:
                # likewise the rewrite's new terms; each round is strictly
                # narrower, so this ends
                r = narrow_term(r, bc, memo)
        memo[u] = r
        memo.setdefault(r, r)
    return memo[t]


def _terms(nl) -> List[T.Term]:
    ts = [r.next for r in nl.regs]
    ts += [t for _n, t in nl.outputs if t.op != "var"]
    ts += [t for _n, t in nl.wires]
    ts += list(nl.trace or ())
    for inst in nl.instances:
        ts += [c.term for c in inst.conns if c.term is not None]
    return ts


def narrow_ops(nl, ctx) -> bool:
    """Narrow every operation of *nl* (see the module); True if any changed."""
    from . import passes as P
    from .analysis import AnalysisManager
    am = ctx.analyses if ctx is not None and ctx.analyses is not None else AnalysisManager(nl)
    bc = am.bit_count
    memo: Dict[T.Term, T.Term] = {}
    m = {}
    for t in _terms(nl):
        u = narrow_term(t, bc, memo)
        if u is not t:
            m[t] = u
    if not m:
        return False
    P._subst_all(nl, m)
    return True


def _cond_bound(c: T.Term, taken: bool):
    """``(x, interval)`` that the 1-bit select *c* gives a non-constant term
    ``x`` in its then (*taken*) or else arm: ``x < K``, ``K < x``,
    ``x == K`` (then arm only) and their ``not``. None if nothing."""
    while c.op == "not":
        c, taken = c.args[0], not taken
    if c.op not in ("ult", "eq") or len(c.args) != 2:
        return None
    a, k = c.args
    flip = False
    if a.op == "const" and k.op != "const":
        a, k, flip = k, a, True
    if a.op == "const" or k.op != "const":
        return None
    m, K = (1 << a.w) - 1, k.val
    if c.op == "eq":
        return (a, (K, K)) if taken else None
    if not flip:                          # x < K
        return (a, (0, K - 1) if taken else (K, m)) if (K > 0 or not taken) else None
    return (a, (K + 1, m) if taken else (0, K))   # K < x


def _cond_iv(c: T.Term, hyp, taken: bool):
    """:func:`_cond_bound` for a register var: ``(var name, interval)``."""
    cb = _cond_bound(c, taken)
    if cb is None or cb[0].op != "var" or cb[0].name not in hyp:
        return None
    return cb[0].name, cb[1]


def _arm_bits(t: T.Term, hyp, path: tuple, bcs) -> int:
    """Unsigned bits of *t* under *hyp*, looking through the ``ite`` tree at
    its top (and through ``concat``): in each arm the select's bound on a
    register var holds (``path``: those bounds so far)."""
    from .analysis import BitCount, Union
    if t.op == "concat":                  # e.g. split into bits by seq_const
        out, pos = 1, 0
        for a in reversed(t.args):
            if not (a.op == "const" and a.val == 0):
                out = max(out, pos + _arm_bits(a, hyp, path, bcs))
            pos += a.w
        return out
    if t.op == "ite":
        out = 0
        for arm, taken in ((t.args[1], True), (t.args[2], False)):
            ci = _cond_iv(t.args[0], hyp, taken)
            p = path
            if ci is not None:
                name, (lo, hi) = ci
                kb, iv = hyp[name]
                for n2, iv2 in path:
                    if n2 == name:
                        iv = (max(iv[0], iv2[0]), min(iv[1], iv2[1]))
                lo, hi = max(lo, iv[0]), min(hi, iv[1])
                if lo > hi:
                    continue                  # arm never taken
                p = path + ((name, (lo, hi)),)
            out = max(out, _arm_bits(arm, hyp, p, bcs))
        return max(1, out)
    key = tuple(sorted(set(path)))
    bc = bcs.get(key)
    if bc is None:
        h = dict(hyp)
        for name, (lo, hi) in path:
            kb, iv = h[name]
            iv = (max(iv[0], lo), min(iv[1], hi))
            if iv[0] > iv[1]:
                return 1
            h[name] = (kb, iv)            # Union refines it at the var
        bc = bcs[key] = BitCount(Union(h))
    return _bc(t, bc)


def reg_bits(nl, seeds) -> Dict[str, int]:
    """Per register, bits ``b`` it never leaves: an inductive invariant
    ``reg < 2**b`` for all registers at once. Start at the reset value's
    bits; while a next value can exceed its hypothesis (``BitCount`` under
    all hypotheses), raise that register's to it. Each round raises one at
    least, so this ends; what is left holds at reset and is kept by every
    step. *seeds*: the analyses' facts (``AnalysisManager.seeds``)."""
    from .analysis import BitCount, Union, refine
    regs = [r for r in nl.regs if r.w > 1]
    b = {r.name: max(1, r.init.bit_length()) for r in regs}
    while True:
        hyp = dict(seeds)
        for r in regs:
            n, w = b[r.name], r.w
            k, iv = (((1 << w) - 1) ^ ((1 << n) - 1), 0), (0, (1 << n) - 1)
            s = seeds.get(r.name)
            if s is not None:              # a fact and the hypothesis: both hold
                k0, i0 = s
                if k0 is not None and not (k0[1] & k[0]):
                    k = (k[0] | k0[0], k0[1])
                if i0 is not None and max(iv[0], i0[0]) <= min(iv[1], i0[1]):
                    iv = (max(iv[0], i0[0]), min(iv[1], i0[1]))
            hyp[r.name] = refine(k, iv, w)
        bcs: Dict[tuple, object] = {}
        grew = False
        for r in regs:
            n = _arm_bits(r.next, hyp, (), bcs)
            if n > b[r.name]:
                b[r.name] = min(n, r.w)
                grew = True
        if not grew:
            return {r.name: b[r.name] for r in regs if b[r.name] < r.w}


def narrow_regs(nl, ctx) -> bool:
    """Registers whose high bits never leave zero (:func:`reg_bits`): every
    read becomes the zero-extended low bits and the next value drops its
    high bits, so ``seq_const`` and ``coi`` see them constant. The register
    keeps its width (its facts and outputs stay valid). True if any
    changed."""
    from . import passes as P
    from .analysis import AnalysisManager
    am = ctx.analyses if ctx is not None and ctx.analyses is not None else AnalysisManager(nl)
    bits = reg_bits(nl, am.seeds())
    m, keep = {}, {}
    for r in nl.regs:
        n = bits.get(r.name)
        if n is None or P._is_const_reg(r):
            continue
        hi = T.slice_(r.next, n, r.w - n)
        if hi.is_const and hi.val == 0:
            continue                       # seq_const has these bits already
        q = T.var(r.name, r.w)
        m[q] = T.zext(T.slice_(q, 0, n), r.w)
        keep[r.name] = n
    if not m:
        return False
    P._subst_all(nl, m)
    for r in nl.regs:
        if r.name in keep:
            r.next = T.zext(T.slice_(r.next, 0, keep[r.name]), r.w)
    return True


# ------------------------------------------------------------ tables (A3.4)
TABLE_BITS = 6       # most known bits of the variable a table is read on
TABLE_CELLS = 128    # most entries times result bits in one table
WORD = ARITH + ("shl", "lshr", "ashr")
_MANY = object()     # support of more than one var


def _cones(roots: List[T.Term]):
    """Per term: its one var (None: none, ``_MANY``: several) and the widest
    word operation (add/sub/mul/shift) in its cone. Iterative: deep terms."""
    sup: Dict[T.Term, object] = {}
    aw: Dict[T.Term, int] = {}
    stack = [(t, False) for t in roots]
    while stack:
        u, done = stack.pop()
        if u in sup:
            continue
        if not done:
            stack.append((u, True))
            stack.extend((x, False) for x in u.args if x not in sup)
            continue
        if u.op == "var":
            s = u
        else:
            s = None
            for x in u.args:
                sx = sup[x]
                if sx is None or sx is s:
                    continue
                s = sx if s is None else _MANY
                if s is _MANY:
                    break
        sup[u] = s
        aw[u] = max([u.w if u.op in WORD else 0] + [aw[x] for x in u.args])
    return sup, aw


def _table(u: T.Term, x: T.Term, k: int) -> T.Term:
    """*u* (a function of var *x* alone, *x* below ``2**k``) as a constant
    table on ``x[0:k]``; None if a value does not fold to a constant."""
    vals = []
    for j in range(1 << k):
        c = T.substitute(u, {x: T.const(j, x.w)})
        if not c.is_const:
            return None
        vals.append(c.val)
    idx = T.slice_(x, 0, k)
    if u.w == 1:
        hits = [j for j, v in enumerate(vals) if v]
        if len(hits) == 1:
            return T.eq(idx, T.const(hits[0], k))
        miss = [j for j, v in enumerate(vals) if not v]
        if len(miss) == 1:
            return T.not_(T.eq(idx, T.const(miss[0], k)))
    a = T.const(sum(v << (j * u.w) for j, v in enumerate(vals)), u.w << k)
    return T._expand_read(a, idx, u.w)


def table_terms(roots: List[T.Term], bc) -> Dict[T.Term, T.Term]:
    """The largest selects and compares that read one narrow var through
    wider word operations (a table read at ``i - 1``, ``x + 1 == 15``),
    each mapped to a constant table on that var's known bits."""
    sup, aw = _cones(roots)
    m: Dict[T.Term, T.Term] = {}
    seen = set()
    stack = list(roots)
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        x = sup[u]
        if x is _MANY:
            stack.extend(u.args)
            continue
        if x is None or u.op not in ("ite", "eq", "ult", "slt") or aw[u] <= u.w:
            stack.extend(u.args)
            continue
        k = _bc(x, bc)
        if k > TABLE_BITS or (u.w << k) > TABLE_CELLS:
            continue                       # the var's whole cone stays as is
        r = _table(u, x, k)
        if r is not None and r is not u:
            m[u] = r
    return m


def narrow_tables(nl, ctx) -> bool:
    """Selects and compares that are functions of one narrow var through
    wider arithmetic (:func:`table_terms`) become constant tables on that
    var: the arithmetic ahead of them goes. True if any changed."""
    from . import passes as P
    from .analysis import AnalysisManager
    am = ctx.analyses if ctx is not None and ctx.analyses is not None else AnalysisManager(nl)
    m = table_terms(_terms(nl), am.bit_count)
    if not m:
        return False
    P._subst_all(nl, m)
    return True
