"""Carry-select adds (sdc option ``csel=<minw>``; batch 7 T2 part 2).

Each ``add`` (and ``sub``, as a + ~b + 1) of width >= minw is split at half width and the high half is
computed both ways, the low half's carry picking one:

    lo = zext(a_lo) + zext(b_lo)          (w/2 + 1 bits; c = its top bit)
    hi = a_hi + b_hi;  hi1 = ({a_hi, 1} + {b_hi, 1}) >> 1   (hi + 1, beside hi)
    a + b = {c ? hi1 : hi, lo[w/2-1:0]}

The two high adds run beside the low one, so the chain is about half a
carry chain plus a select, for one more half-width adder and a mux. Unlike
carry-save (:mod:`.csa`) this keeps a sum in plain form, so it applies to a
sum read on every pass (``addr += step; put addr``) and costs no cycle.
Applied once per add (the halves are not split again).
"""
from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional

from .. import ir as P
from .. import term as T


@dc.dataclass
class CselReport:
    # (process, add width) per add split
    done: List[tuple] = dc.field(default_factory=list)


def _split(a: T.Term, b: T.Term, cin: bool = False) -> T.Term:
    w = a.w
    k = w // 2
    h = w - k
    al, bl = T.slice_(a, 0, k), T.slice_(b, 0, k)
    if cin:
        # carry-in 1 the same way as hi1: a 1 below each low half
        one = T.const(1, 1)
        lo = T.slice_(T.add(T.zext(T.concat(al, one), k + 2), T.zext(T.concat(bl, one), k + 2)), 1, k + 1)
    else:
        lo = T.add(T.zext(al, k + 1), T.zext(bl, k + 1))
    c = T.slice_(lo, k, 1)
    ah, bh = T.slice_(a, k, h), T.slice_(b, k, h)
    hi = T.add(ah, bh)
    # hi + 1 beside hi, not after it: a carry-in of 1 below the low bit
    one = T.const(1, 1)
    hi1 = T.slice_(T.add(T.concat(ah, one), T.concat(bh, one)), 1, h)
    return T.concat(T.ite(c, hi1, hi), T.slice_(lo, 0, k))


def _term(t: T.Term, minw: int, memo: Dict[T.Term, T.Term], hits: List[int]) -> T.Term:
    r = memo.get(t)
    if r is not None:
        return r
    if not t.args:
        r = t
    else:
        args = [_term(x, minw, memo, hits) for x in t.args]
        if t.op == "add" and t.w >= minw and t.w >= 2:
            r = _split(args[0], args[1])
            hits.append(t.w)
        elif t.op == "sub" and t.w >= minw and t.w >= 2 and args[0].w == args[1].w == t.w:
            # a - b = a + ~b + 1 (T1 1.4: wr e.len = d.len - left)
            r = _split(args[0], T.not_(args[1]), cin=True)
            hits.append(t.w)
        elif any(x is not y for x, y in zip(args, t.args)):
            r = T.rebuild(t, args)
        else:
            r = t
    memo[t] = r
    return r


def carry_select(d: P.Design, minw: int, rep: Optional[CselReport] = None) -> P.Design:
    """``d`` with each add of width >= ``minw`` in carry-select form."""
    memo: Dict[T.Term, T.Term] = {}

    def tm(t: Optional[T.Term], hits: List[int]) -> Optional[T.Term]:
        return None if t is None else _term(t, minw, memo, hits)

    def stmts(xs: List[P.Stmt], hits: List[int]) -> List[P.Stmt]:
        out = []
        for s in xs:
            if isinstance(s, P.Assign):
                s = dc.replace(s, value=tm(s.value, hits))
            elif isinstance(s, P.If):
                s = dc.replace(s, cond=tm(s.cond, hits), then=stmts(s.then, hits),
                               orelse=stmts(s.orelse, hits))
            elif isinstance(s, P.Loop):
                s = dc.replace(s, pre=tm(s.pre, hits), post=tm(s.post, hits),
                               body=stmts(s.body, hits))
            elif isinstance(s, P.Region):
                site = s.site
                if site is not None:
                    site = dc.replace(site, args=[tm(x, hits) for x in site.args])
                s = dc.replace(s, body=stmts(s.body, hits), site=site)
            elif isinstance(s, P.Par):
                s = dc.replace(s, branches=[stmts(b, hits) for b in s.branches])
            out.append(s)
        return out

    procs = []
    for p in d.procs:
        if p.comb:
            procs.append(p)
            continue
        hits: List[int] = []
        procs.append(dc.replace(p, body=stmts(p.body, hits)))
        if rep is not None:
            rep.done += [(p.name, w) for w in hits]
    return dc.replace(d, procs=procs)
