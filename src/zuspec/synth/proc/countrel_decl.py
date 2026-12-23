"""Count-relation declarations for known components (from_core fix 17a).

:func:`apply` runs inside :func:`~.lower.lower` (``LowerOptions.count_rel`` =
the component name) before the counter passes (10s/11a/13c/13a/13s/16c), so
the counts are still whole registers. Each entry of :data:`DECLS` builds the
:class:`~.countrel.CountRel` list from the netlist itself (register and input
widths), so one entry serves every parameterization; a declaration that does
not fit (a name missing, a width off) is skipped with a note, and one that is
wrong is refused by the proof. fw-hdl-gpform 17.2b (prototype: glib16).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

from . import term as T
from .countrel import CountRel, count_relation


def _log2(n: int) -> int:
    return max(n.bit_length() - 1, 0)


class _View:
    def __init__(self, nl):
        self.nl = nl
        self.regs = {r.name: r for r in nl.regs}
        self.ins = dict(nl.inputs)

    def r(self, n):
        return T.var(n, self.regs[n].w)

    def nxt(self, n):
        """register n's next value (as a term over this cycle's signals)."""
        return self.regs[n].next

    def field(self, bus: str, layout, name: str) -> T.Term:
        """``name`` of a packed struct (layout: (field, width) MSB first) on input ``bus``."""
        lo = sum(w for _, w in layout)
        for f, w in layout:
            lo -= w
            if f == name:
                return T.slice_(T.var(bus, self.ins[bus]), lo, w)
        raise KeyError(name)

    def with_field(self, bus: str, layout, name: str, val: T.Term, base=None) -> T.Term:
        """input ``bus`` (or ``base``, a term of its width) with field ``name`` replaced by ``val``."""
        bw = self.ins[bus]
        lo = sum(w for _, w in layout)
        for f, w in layout:
            lo -= w
            if f == name:
                mask = ((1 << w) - 1) << lo
                b = T.var(bus, bw) if base is None else base
                return T.or_(T.and_(b, T.const(((1 << bw) - 1) ^ mask, bw)),
                             T.shl(T.zext(val, bw), T.const(lo, bw)))
        raise KeyError(name)


def _rd_data(v: _View) -> List[CountRel]:
    # rd_data.sv: in_left (R beats after the next one) and in_act (an R beat
    # left) go; extra = the last AXIS beat has no R beat; in the main loop
    # in_act == !(out_left == 0 && extra) (glib16 rd_data.sv)
    dw = v.ins["r_data"] - 2
    ow = _log2(dw // 8)
    ccw = 20 - ow + 1
    lay = [("offset", ow), ("last_cycle_offset", ow), ("in_cycles", ccw),
           ("out_cycles", ccw), ("bubble", 1), ("tag", 8), ("id", 8), ("dest", 8), ("user", 1)]
    if sum(w for _, w in lay) != v.ins["cmd_data"]:
        raise KeyError(f"cmd_data is {v.ins['cmd_data']} bits, layout {sum(w for _, w in lay)}")
    e = T.var("run_extra", 1)
    unal = "run_bub" in v.regs
    if unal:
        # aligned builds (UNAL=0) may keep bub as a register stuck at 0:
        # bub <= UNAL && c.bubble never loads, so treat it as absent
        nb = T.substitute(v.nxt("run_bub"), {v.r("run_bub"): T.const(0, 1)})
        unal = not (v.regs["run_bub"].init == 0 and nb.is_const and nb.val == 0)
    if unal:
        lco = v.field("cmd_data", lay, "last_cycle_offset")
        load = T.and_(v.field("cmd_data", lay, "bubble"),
                      T.ult(T.sub(lco, T.const(1, ow)), v.field("cmd_data", lay, "offset")))
        bub = v.r("run_bub")
    else:
        load = T.const(0, 1)
        bub = T.const(0, 1)
    ol0 = T.eq(v.r("run_out_left"), T.const(0, v.regs["run_out_left"].w))
    main = T.not_(T.and_(ol0, e))
    # contract (rd_addr): in_cycles = out_cycles + bubble - extra, i.e. R beats
    # = AXIS beats + bubble beat - (last AXIS beat without an R beat); rd_addr
    # computes both from one len and offset (len != 0, len < 2**LEN_W, so
    # out_cycles' top bit is 0 and the sum does not wrap)
    oc = T.and_(v.field("cmd_data", lay, "out_cycles"), T.const((1 << (ccw - 1)) - 1, ccw))
    if unal:
        inc = T.sub(T.add(oc, T.zext(v.field("cmd_data", lay, "bubble"), ccw)), T.zext(load, ccw))
    else:
        inc = oc
    cmd = v.with_field("cmd_data", lay, "in_cycles", inc,
                       v.with_field("cmd_data", lay, "out_cycles", oc))
    cmd = T.ite(T.var("cmd_valid", 1), cmd,
                T.var("cmd_data", v.ins["cmd_data"]))
    # strengthening for k-induction (17.2c; proved with the rest): in the
    # main loop the R count and the AXIS count agree up to extra and bub
    run, il, ia, ol = v.r("run_run"), v.r("run_in_left"), v.r("run_in_act"), v.r("run_out_left")
    ilw, olw = v.regs["run_in_left"].w, v.regs["run_out_left"].w
    imp = lambda c, t: T.or_(T.not_(c), t)   # noqa: E731
    if unal:
        b = v.r("run_bub")
        ol1 = T.zext(ol, ilw) if olw < ilw else ol
        inv = [("bub", imp(T.and_(run, b), T.and_(ia, T.eq(il, T.sub(T.add(ol1, T.const(1, ilw)),
                                                                        T.zext(e, ilw)))))),
               ("act", imp(T.and_(run, T.not_(b)), T.eq(ia, main))),
               ("cnt", imp(T.and_(run, T.not_(b), ia), T.eq(T.add(il, T.zext(e, ilw)), ol1))),
               ("olmsb", T.eq(T.slice_(ol, olw - 1, 1), T.const(0, 1)))]
    else:
        inv = [("act", imp(run, ia)), ("cnt", imp(run, T.eq(il, ol))), ("noextra", T.not_(e))]
        if "run_bub" in v.regs:
            inv.append(("nobub", T.not_(v.r("run_bub"))))
    return [CountRel(reg="run_in_left", flag="run_extra", flag_w=1, load=load, invariants=inv,
                     nz=main,   # unread once in_act goes
                     drop={"run_in_act": T.or_(bub, main)},
                     assume={"cmd_data": cmd},
                     assume_note="rd_addr: in_cycles = out_cycles + bubble - extra")]


def _wr_eng(v: _View) -> List[CountRel]:
    # wr_eng.sv: in_left (AXIS beats still to take) goes; extra = one more W
    # beat than AXIS beats, from the descriptor's offset and length
    # (glib16 wr_eng.sv); in_left != 0 == !(extra && left == 0 && out_left == 0)
    ow = _log2(v.regs["run_fmask"].w)
    w1 = ow + 1     # addr's low bits are d_off (0 when aligned: ADDR_MASK)
    off = T.zext(T.slice_(v.nxt("run_addr"), 0, ow), w1)
    lm1 = T.zext(T.slice_(T.sub(v.nxt("run_left"), T.const(1, v.regs["run_left"].w)), 0, ow), w1)
    load = T.ult(T.const((1 << ow) - 1, w1), T.add(off, lm1))
    e = T.var("run_extra", 1)
    z = lambda n: T.eq(v.r(n), T.const(0, v.regs[n].w))   # noqa: E731
    # contract: 0 < len <= 2**LEN_W - STRB (0 is illegal and the original
    # hangs; above, its AXIS beat count (len + STRB - 1) >> BS overflows)
    dw, lw = v.ins["desc_data"], v.regs["run_left"].w
    lay = [("addr", dw - lw - 8), ("len", lw), ("tag", 8)]
    ln = v.field("desc_data", lay, "len")
    top = T.const((1 << lw) - (1 << ow), lw)
    ln2 = T.ite(T.eq(ln, T.const(0, lw)), T.const(1, lw), T.ite(T.ult(top, ln), top, ln))
    desc = v.with_field("desc_data", lay, "len", ln2)
    # in_left is loaded only by start (run rises); its next is a concat of
    # per-slice ite trees after lowering, so the load is given explicitly
    start = T.and_(T.not_(v.r("run_run")), v.nxt("run_run"))
    # strengthening for k-induction (17.2c): while the descriptor runs,
    # in_left + extra = W beats still to write = the burst in flight
    # (bon: out_left + 1) + ceil((addr[ow-1:0] + left) / STRB); and the
    # registered AW issue (issue_aw_pv: q_b bytes, q_len + 1 beats) is a
    # burst of left that ends on a beat boundary or takes all of left
    ww = lw + 2
    zx = lambda t: T.zext(t, ww)   # noqa: E731
    imp = lambda c, t: T.or_(T.not_(c), t)   # noqa: E731
    run, left = v.r("run_run"), v.r("run_left")
    ao = zx(T.slice_(v.r("run_addr"), 0, ow))
    # aw=0s (passes.putsplit): while the put is pending, left has moved on to
    # the next burst and addr has not, so count from the address after it
    pend = v.r("run_issue_aw_pend") if {"run_issue_aw_pend", "run_issue_aw_q_b"} <= set(v.regs) else None
    if pend is not None:
        ao = T.ite(pend, zx(T.slice_(T.add(ao, zx(v.r("run_issue_aw_q_b"))), 0, ow)), ao)
    wb = T.add(T.ite(v.r("run_bon"), T.add(zx(v.r("run_out_left")), T.const(1, ww)), T.const(0, ww)),
               T.ite(z("run_left"), T.const(0, ww),
                     T.lshr(T.add(T.add(ao, zx(left)), T.const((1 << ow) - 1, ww)), T.const(ow, ww))))
    il = T.add(zx(v.r("run_in_left")), zx(e))
    inv = [("cnt", imp(T.and_(run, T.not_(v.r("run_ended"))),
                       T.ite(T.eq(wb, T.const(0, ww)), z("run_in_left"), T.eq(il, wb)))),
           ("bon", imp(T.not_(run), T.not_(v.r("run_bon"))))]
    if pend is not None and {"run_desc_hv", "run_desc_h_len"} <= set(v.regs):
        # desc=0h:len: start waits for the pending put, with the length held
        hl = v.r("run_desc_h_len")
        inv.append(("held", imp(v.r("run_desc_hv"), T.and_(T.ne(hl, T.const(0, lw)), T.not_(T.ult(top, hl))))))
    if "run_issue_aw_pv" in v.regs:
        pv, qb = v.r("run_issue_aw_pv"), v.r("run_issue_aw_q_b")
        if pend is not None:
            inv += [("pend", T.not_(T.and_(pv, pend))),
                    ("pend_end", imp(pend, T.or_(z("run_left"), T.eq(ao, T.const(0, ww)))))]
        inv += [("qb", imp(pv, T.and_(T.not_(T.ult(left, qb)), T.ne(qb, T.const(0, lw))))),
                ("qlen", imp(pv, T.eq(T.add(zx(v.r("run_issue_aw_q_len")), T.const(1, ww)),
                                      T.lshr(T.add(T.add(ao, zx(qb)), T.const((1 << ow) - 1, ww)),
                                             T.const(ow, ww))))),
                ("qend", imp(pv, T.or_(T.eq(qb, left),
                                       T.eq(T.slice_(T.add(ao, zx(qb)), 0, ow), T.const(0, ow)))))]
    return [CountRel(reg="run_in_left", flag="run_extra", flag_w=1, load=load, when=start, invariants=inv,
                     nz=T.not_(T.and_(e, z("run_left"), z("run_out_left"))),
                     assume={"desc_data": desc}, assume_note="descriptor 0 < len <= 2**LEN_W - STRB")]


DECLS: Dict[str, Callable[[_View], List[CountRel]]] = {
    "rd_data": _rd_data,
    "wr_eng": _wr_eng,
}


def apply(comp: str, nl, report: Optional[List[str]] = None, sby_dir: Optional[str] = None,
          bounded_k: Optional[int] = None):
    """``nl`` with the declarations for component ``comp`` applied (each only
    if proved); notes go to ``report`` as "count relation: ..."."""
    key = next((k for k in DECLS if k == comp or comp.endswith("." + k)), None)
    if key is None:
        return nl
    try:
        rels = DECLS[key](_View(nl))
    except KeyError as ex:
        if report is not None:
            report.append(f"count relation: {comp}: declaration does not fit: {ex}")
        return nl
    nl, _ = count_relation(nl, rels, report=report, sby_dir=sby_dir, bounded_k=bounded_k)
    return nl
