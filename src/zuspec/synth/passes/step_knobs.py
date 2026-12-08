"""Lowering knobs on step blocks: rewrites of a component's ``step()`` body
chosen by the flow, not by the source, so one description lowers to
several area/period points.

``apply_step_knobs(ctxt, spec)`` takes ``"<knob>=<target>;..."``:

``prep_ahead=<block>.<local>``
    The statement ``C`` that computes local ``<local>`` (the one statement
    holding every assignment to it, and nothing else) is computed a cycle
    early into a new register ``<local>_pre``, from the start-of-cycle
    values of the registers it reads; where ``C`` was, ``<local> =
    <local>_pre``. A second register ``<local>_pre_valid`` is 1 after a
    cycle in which none of those registers (or a local that is copied back
    into one, ``decl l = r`` ... ``r = l``) was written, and the statement
    list holding ``C`` runs only when it is 1 (one stall cycle after such a
    write; in it, the assignments of that list that do not depend on
    ``<local>`` and set a local declared with a constant default, such as
    a next-state local, still run). So the rewrite never changes a value; it can only add cycles,
    none when the block already leaves a cycle between a write and the next
    use (axi_dma: ARVALID is set by the issue, START issues only when it is
    clear).

    Required, else ``ValueError``: ``C`` reads only registers of the block,
    constants and locals declared once at the top of the body with a value
    and never assigned after; ``<local>`` is read only after ``C`` in the
    list holding it; that list is the body of an ``if``.

``prep_ahead=<block>.<local>,per_branch``
    As above, but the derived registers are assigned in each branch of the
    prep, right after that branch sets ``<local>_nx``: adds before the mux,
    not after it.

``prep_ahead=<block>.<local>,per_branch,fold``
    As ``per_branch``; where a branch sets ``<local>_nx = K1 - x`` with x a
    top local declared ``r & C`` (C <= K1 < 2^bits), its derived values are
    folded: ``r + nx`` -> ``(r | C) + (K1 - C)``, ``y - nx`` -> ``(y - K1) + x``,
    ``T'(nx) - K2`` -> ``T'((K1 - K2) - x)`` (and ``T'(nx) + y - K2``).
    Equal values (see ``_fold_nx``), one adder fewer in series.

``carry_select=<block>.<target>,k=<K>[,lo=<S>]``
    The one assignment ``<target> = a + b`` (or ``a - b``) in the block,
    ``<target>`` a field or local of width ``W`` (a prep register such as
    ``tr_pre_rd_addr`` is named as the field ``prep_ahead`` made, so list
    ``prep_ahead`` first), becomes a carry-select adder: bits ``[S-1:0]``
    ripple, bits ``[K-1:S]`` are computed for carry-in 0 and 1 in
    parallel, bits ``[W-1:K]`` are ``a[W-1:K]`` or ``a[W-1:K] +/- 1``, and
    the carries pick. Only bits ``[K-1:S]`` and ``[S-1:0]`` read ``b``, so
    when ``b`` is late (computed in the same cycle) its path is S + (K-S)
    bits of carry, not W. User-asserted: ``b < 2**K`` (the bits of ``b``
    above ``K`` are not read). Default ``S = K // 2``.

``delay_write=<block>.<field>``
    The one ``if (c) begin ... end`` (no else) holding the writes to field
    ``<field>`` (an array element or the field) runs a cycle late: at its
    place, the ``if`` captured the cycle before replays, then ``c`` and each
    right-hand side that reads anything but the fields this ``if`` writes are
    captured into new registers ``<field>_dly_we`` / ``<field>_dly_<i>``.
    Right-hand sides and indices that read only those fields (a write
    pointer, ``p = p + 1``) are evaluated at the replay, as before. So the
    writes land in the same order with the same values, one cycle later;
    every reader of the fields sees them a cycle later (user-asserted: that
    extra cycle is allowed, e.g. a status FIFO). Takes the late source of a
    value (the adder) off the write-port decode and the memory's fan-out.
    Required, else ``ValueError``: the fields the ``if`` writes are written
    nowhere else in the block; indices read only those fields.
"""
import copy
import dataclasses as dc
from typing import Dict, List, Optional, Set, Tuple

import zuspec.ir.core as ir

_SKIP = ("loc", "doc", "doc_trailing", "provenance", "annotations", "anchor")


def parse_spec(spec: Optional[str]) -> List[Tuple[str, str]]:
    out = []
    for kv in (spec or "").split(";"):
        kv = kv.strip()
        if not kv or kv == "None":  # a flow parameter left empty can arrive as 'None'
            continue
        if "=" not in kv:
            raise ValueError(f"step_knobs: {kv!r}: expected <knob>=<target>")
        k, v = kv.split("=", 1)
        out.append((k.strip(), v.strip()))
    return out


def apply_step_knobs(ctxt: ir.Context, spec: Optional[str]) -> List[str]:
    """Apply the knobs in ``spec`` to every component that has the named
    block; returns one line per rewrite. A knob no component matches is an
    error (a misspelt target must not pass silently)."""
    done = []
    for knob, target in parse_spec(spec):
        if knob == "carry_select":
            done.extend(_carry_select_knob(ctxt, target))
            continue
        if knob == "delay_write":
            done.extend(_delay_write_knob(ctxt, target))
            continue
        if knob != "prep_ahead":
            raise ValueError(f"step_knobs: unknown knob {knob!r}")
        target, _, popt = target.partition(",")
        if popt not in ("", "per_branch", "per_branch,fold"):
            raise ValueError(f"step_knobs: prep_ahead={target!r}: unknown option {popt!r}")
        blk, _, local = target.partition(".")
        if not local:
            raise ValueError(f"step_knobs: prep_ahead={target!r}: expected <block>.<local>")
        hit = False
        for name, t in ctxt.type_m.items():
            for pb in getattr(t, "proc_blocks", None) or []:
                if pb.name == blk and pb.kind == ir.ProcKind.STEP and _has_local(pb.body, local):
                    prep_ahead(t, pb, local, per_branch=popt.startswith("per_branch"),
                               fold=popt.endswith(",fold"))
                    done.append(f"prep_ahead {name}.{blk}.{local}")
                    hit = True
        if not hit:
            raise ValueError(f"step_knobs: prep_ahead={target!r}: no step block "
                             f"{blk!r} declares local {local!r}")
    return done


# --- IR walking ----------------------------------------------------------

def _children(o):
    if isinstance(o, list):
        for x in o:
            yield x
        return
    if not dc.is_dataclass(o):
        return
    for f in dc.fields(o):
        if f.name in _SKIP:
            continue
        v = getattr(o, f.name)
        if isinstance(v, list):
            for x in v:
                if isinstance(x, ir.Base):
                    yield x
        elif isinstance(v, ir.Base):
            yield v


def _walk(o):
    yield o
    for c in _children(o):
        yield from _walk(c)


def _stmt_lists(stmts: List[ir.Stmt]):
    """Every statement list under (and including) ``stmts``."""
    yield stmts
    for s in stmts:
        for f in ("body", "orelse"):
            v = getattr(s, f, None)
            if isinstance(v, list):
                yield from _stmt_lists(v)


def _targets(s) -> List[ir.Expr]:
    if isinstance(s, ir.StmtAssign):
        return list(s.targets)
    if isinstance(s, (ir.StmtAugAssign, ir.StmtAnnAssign)):
        return [s.target]
    return []


def _tname(e, comp) -> Optional[str]:
    if isinstance(e, ir.ExprRefLocal):
        return e.name
    if isinstance(e, ir.ExprRefField) and isinstance(e.base, ir.TypeExprRefSelf):
        return comp.fields[e.index].name
    return None


def _assigns(stmts, comp):
    """(statement, list holding it, target name) of every assignment."""
    for lst in _stmt_lists(stmts):
        for s in lst:
            for t in _targets(s):
                yield s, lst, _tname(t, comp)


def _has_local(body, local) -> bool:
    return any(isinstance(s, ir.StmtAnnAssign) and isinstance(s.target, ir.ExprRefLocal)
               and s.target.name == local for lst in _stmt_lists(body) for s in lst)


def _reads(o, comp) -> Set[str]:
    """Names read by statement(s) ``o`` (assignment targets excluded)."""
    out = set()
    def expr(e):
        for x in _walk(e):
            n = _tname(x, comp) if isinstance(x, (ir.ExprRefLocal, ir.ExprRefField)) else None
            if n:
                out.add(n)
    for s in _walk(o):
        if isinstance(s, ir.Stmt):
            for f in dc.fields(s):
                if f.name in _SKIP or f.name in ("targets", "target", "body", "orelse"):
                    continue
                v = getattr(s, f.name)
                if isinstance(v, ir.Expr):
                    expr(v)
    return out


def _contains(outer, inner) -> bool:
    return any(x is inner for x in _walk(outer))


def _parent_if(body, lst):
    for l2 in _stmt_lists(body):
        for s in l2:
            if isinstance(s, ir.StmtIf) and s.body is lst:
                return s
    return None


# --- prep ahead ------------------------------------------------------------

def _new_field(comp, name, dt) -> ir.ExprRefField:
    names = {f.name for f in comp.fields}
    if name in names:
        raise ValueError(f"prep_ahead: field {name!r} already exists")
    comp.fields.append(ir.Field(name=name, datatype=dt))
    return ir.ExprRefField(base=ir.TypeExprRefSelf(), index=len(comp.fields) - 1)


def prep_ahead(comp, pb, local: str, per_branch: bool = False, fold: bool = False):
    body = pb.body
    asg = [(s, lst) for s, lst, n in _assigns(body, comp)
           if n == local and not isinstance(s, ir.StmtAnnAssign)]
    if not asg:
        raise ValueError(f"prep_ahead: {local!r} is never assigned")
    # C: the outermost statement holding every assignment of the local and
    # assigning nothing else
    cand = None
    for lst in _stmt_lists(body):
        for s in lst:
            if all(_contains(s, a) for a, _ in asg) and \
               all(n == local for _, _, n in _assigns([s], comp)):
                cand = (s, lst)
                break
        if cand:
            break
    if cand is None:
        raise ValueError(f"prep_ahead: no single statement computes {local!r} alone")
    C, L = cand
    parent = _parent_if(body, L)
    if parent is None:
        raise ValueError(f"prep_ahead: the statement computing {local!r} is not in an if body")
    # local read only after C in L
    ci = next(i for i, s in enumerate(L) if s is C)
    for lst in _stmt_lists(body):
        for s in lst:
            if s is C or _contains(C, s) or not isinstance(s, ir.Stmt):
                continue
            if local in _reads_direct(s, comp) and not any(
                    _contains(x, s) for x in L[ci + 1:]):
                raise ValueError(f"prep_ahead: {local!r} is read outside the statements after its computation")
    # leaves of C: top-level-declared locals (once, never reassigned) are
    # replaced by their registers; the rest must be registers of the block
    top_decl: Dict[str, Tuple[int, ir.StmtAnnAssign]] = {}
    for i, s in enumerate(body):
        if isinstance(s, ir.StmtAnnAssign) and isinstance(s.target, ir.ExprRefLocal):
            top_decl[s.target.name] = (i, s)
    written = {}
    for s, lst, n in _assigns(body, comp):
        written.setdefault(n, []).append(s)
    regs = set(pb.state) | {p[0] for p in pb.writes if p}
    V: Set[str] = set()
    last_decl = -1
    todo, seen = list(_reads(C, comp)), set()
    while todo:
        n = todo.pop()
        if n in seen or n == local:
            continue
        seen.add(n)
        if n in top_decl:
            i, d = top_decl[n]
            if d.value is None or len(written.get(n, [])) != 1:
                raise ValueError(f"prep_ahead: {local!r} reads local {n!r}, which is not "
                                 "declared once with a value and left alone")
            last_decl = max(last_decl, i)
            todo.extend(_reads(d, comp))
        elif n in regs:
            V.add(n)
        elif any(f.name == n for f in comp.fields):
            raise ValueError(f"prep_ahead: {local!r} reads {n!r}, not a register of block {pb.name!r}")
        else:
            raise ValueError(f"prep_ahead: {local!r} reads local {n!r} not declared at the top of the body")
    # the prep copy goes after the last leaf declaration: nothing before it may
    # write V
    for s in body[:last_decl + 1]:
        for x in _walk(s):
            if isinstance(x, ir.Stmt) and any(_tname(t, comp) in V for t in _targets(x)):
                raise ValueError(f"prep_ahead: a register {local!r} reads is written before its leaves are declared")
    # aliases: decl l = r (r in V) with a top-level copy back r = l
    alias: Dict[str, str] = {}
    copyback = set()
    for n, (i, d) in top_decl.items():
        if _tname(d.value, comp) in V if isinstance(d.value, (ir.ExprRefField, ir.ExprRefLocal)) else False:
            r = _tname(d.value, comp)
            for s in body:
                if isinstance(s, ir.StmtAssign) and len(s.targets) == 1 and \
                   _tname(s.targets[0], comp) == r and _tname(s.value, comp) == n:
                    alias[n] = r
                    copyback.add(id(s))
    decl_t = next(s for lst in _stmt_lists(body) for s in lst
                  if isinstance(s, ir.StmtAnnAssign) and isinstance(s.target, ir.ExprRefLocal)
                  and s.target.name == local).ir_type
    pre = _new_field(comp, local + "_pre", copy.deepcopy(decl_t))
    vld = _new_field(comp, local + "_pre_valid", ir.DataTypeInt(bits=1, signed=False))
    one = lambda v: ir.ExprConstant(value=v, width=1)
    clr = lambda: ir.StmtAssign(targets=[copy.deepcopy(vld)], value=one(0))
    # every write of V (or an alias) clears valid, right after the write
    for lst in list(_stmt_lists(body)):
        i = 0
        while i < len(lst):
            s = lst[i]
            if id(s) not in copyback and not isinstance(s, ir.StmtAnnAssign) and \
               any((_tname(t, comp) in V) or (_tname(t, comp) in alias) for t in _targets(s)):
                lst.insert(i + 1, clr())
                i += 1
            i += 1
    # the prep: a copy of C into local <local>_nx, from start-of-cycle values,
    # then <local>_pre = <local>_nx
    nx = local + "_nx"
    prep = copy.deepcopy(C)
    for x in _walk(prep):
        if isinstance(x, ir.StmtAssign):
            x.targets = [ir.ExprRefLocal(name=nx) if _tname(t, comp) == local else t for t in x.targets]
    ins = last_decl + 1
    ci = next(i for i, s in enumerate(L) if s is C)
    # derived values: an assignment after C whose value reads the local and
    # otherwise only V and the leaves above (e.g. `addr = addr_v + tr`) is
    # prepped too, into <local>_pre_<target>, so the use is a register and
    # not an add on one (the add on the prepped register is a full carry
    # chain; on C's own expression synthesis could often fold it)
    def _ok(n):
        if n in (local,) or n in V:
            return True
        if n in top_decl and n in seen and top_decl[n][0] <= last_decl:
            return True
        return False
    derived = []
    for lst in _stmt_lists(L[ci + 1:]):
        for s in lst:
            if isinstance(s, ir.StmtAssign) and len(s.targets) == 1 and \
               not isinstance(s.value, (ir.ExprRefLocal, ir.ExprRefField, ir.ExprConstant)):
                r = _reads(s, comp)
                if local in r and all(_ok(n) for n in r):
                    derived.append(s)
    extra = []
    for s in derived:
        tn = _tname(s.targets[0], comp)
        tdecl = next((d for l2 in _stmt_lists(body) for d in l2
                      if isinstance(d, ir.StmtAnnAssign) and isinstance(d.target, ir.ExprRefLocal)
                      and d.target.name == tn), None)
        if tdecl is not None:
            dt = tdecl.ir_type
        elif isinstance(s.targets[0], ir.ExprRefField):
            dt = comp.fields[s.targets[0].index].datatype
        else:
            continue
        k, fname = 0, f"{local}_pre_{tn}"
        while any(f.name == fname for f in comp.fields):
            k += 1
            fname = f"{local}_pre_{tn}{k}"
        fd = _new_field(comp, fname, copy.deepcopy(dt))
        v = copy.deepcopy(s.value)
        for x in _walk(v):
            if isinstance(x, ir.ExprRefLocal) and x.name == local:
                x.name = nx
        extra.append(ir.StmtAssign(targets=[copy.deepcopy(fd)], value=v))
        s.value = copy.deepcopy(fd)
        pb.writes = list(pb.writes) + [[fname]]
    body[ins:ins] = [ir.StmtAnnAssign(target=ir.ExprRefLocal(name=nx), annotation=None,
                                      value=None, ir_type=copy.deepcopy(decl_t)),
                     ir.StmtAssign(targets=[copy.deepcopy(vld)], value=one(1)), prep,
                     ir.StmtAssign(targets=[copy.deepcopy(pre)], value=ir.ExprRefLocal(name=nx))] + \
        ([] if per_branch else extra)
    if per_branch:
        # the derived sums go after each assignment of <local>_nx in the
        # prep, so each branch adds on its own value (which synthesis can
        # fold, e.g. addr + (4096 - addr[11:0])) and the mux comes after
        for lst in list(_stmt_lists([prep])):
            i = 0
            while i < len(lst):
                if any(_tname(t, comp) == nx for t in _targets(lst[i])):
                    cp = copy.deepcopy(extra)
                    if fold and isinstance(lst[i], ir.StmtAssign):
                        for e in cp:
                            e.value = _fold_nx(e.value, nx, lst[i].value, decl_t, top_decl, comp)
                    lst[i + 1:i + 1] = cp
                    i += len(cp)
                i += 1
    # the use: C becomes local = <local>_pre; L runs only when valid
    L[ci] = ir.StmtAssign(targets=[ir.ExprRefLocal(name=local)], value=copy.deepcopy(pre))
    inner = list(L)
    # in a stall cycle the plain assignments of L that do not depend on the
    # local and set a local declared with a constant default still run
    # (e.g. `n_state = <this state>`, whose default is another state); a
    # local whose default is a register expression already means "nothing
    # happens", and register writes wait for valid
    cdecl = {s.target.name for lst in _stmt_lists(body) for s in lst
             if isinstance(s, ir.StmtAnnAssign) and isinstance(s.target, ir.ExprRefLocal)
             and (s.value is None or isinstance(s.value, ir.ExprConstant))}
    dep, stall = {local} | {_tname(s.targets[0], comp) for s in derived}, []
    for s in inner:
        if _reads(s, comp) & dep:
            dep |= {n for _, _, n in _assigns([s], comp)}
        elif isinstance(s, ir.StmtAssign) and all(
                isinstance(t, ir.ExprRefLocal) and t.name in cdecl for t in s.targets):
            stall.append(copy.deepcopy(s))
    L[:] = [ir.StmtIf(test=copy.deepcopy(vld), body=inner, orelse=stall)]
    pb.reset_body = list(pb.reset_body or []) + [clr()]
    pb.writes = list(pb.writes) + [[local + "_pre"], [local + "_pre_valid"]]
    return V


def _fold_nx(e, nx, v, nx_t, top_decl, comp=None):
    """In a per-branch derived value ``e``, where this branch set
    ``nx = K1 - x`` with x a top local declared ``... & C``: rewrite
    ``T'(nx) - K2`` to ``T'((K1-K2) - x)`` and ``T'(nx) + y - K2`` to
    ``T'(((K1-K2) - x) + y)`` (one subtract fewer in series); with x =
    ``r & C``, ``r + nx`` to ``(r | C) + (K1-C)`` and ``y - nx`` to
    ``(y - K1) + x`` (exact integer identities). Sound when nx
    holds K1 - x exactly (C <= K1 < 2^bits(nx)) and T is no narrower than
    nx; then both sides are equal mod 2^T. Anything else is left alone."""
    C_ = lambda o: o.value if isinstance(o, ir.ExprConstant) and isinstance(o.value, int) else None
    if not (isinstance(v, ir.ExprBin) and v.op == ir.BinOp.Sub and C_(v.lhs) is not None
            and isinstance(v.rhs, ir.ExprRefLocal) and v.rhs.name in top_decl
            and isinstance(nx_t, ir.DataTypeInt)):
        return e
    K1, x = C_(v.lhs), v.rhs
    d = top_decl[x.name][1].value
    if not (isinstance(d, ir.ExprBin) and d.op == ir.BinOp.BitAnd):
        return e
    C = C_(d.rhs) if C_(d.rhs) is not None else C_(d.lhs)
    if C is None or C < 0 or C > K1 or K1 >= (1 << nx_t.bits):
        return e

    def is_nx(o):
        # T'(nx), T at least as wide as nx; returns T
        if isinstance(o, ir.ExprCast) and isinstance(o.value, ir.ExprRefLocal) and \
           o.value.name == nx and isinstance(o.target_type, ir.DataTypeInt) and \
           o.target_type.bits >= nx_t.bits:
            return o.target_type
        return None

    src = d.lhs if C_(d.rhs) is not None else d.rhs
    src = src.value if isinstance(src, ir.ExprCast) else src
    src = _tname(src, comp) if isinstance(src, (ir.ExprRefLocal, ir.ExprRefField)) else None
    K = lambda n: ir.ExprConstant(value=n, width=32)
    is_l = lambda o, n: isinstance(o, ir.ExprRefLocal) and o.name == n

    def rw(o):
        # r + nx with x = r & C: r + K1 - (r & C) = (r | C) + (K1 - C)
        if isinstance(o, ir.ExprBin) and o.op == ir.BinOp.Add and src is not None:
            for a, b in ((o.lhs, o.rhs), (o.rhs, o.lhs)):
                if is_l(b, nx) and isinstance(a, (ir.ExprRefLocal, ir.ExprRefField)) \
                   and _tname(a, comp) == src:
                    return ir.ExprBin(lhs=ir.ExprBin(lhs=copy.deepcopy(a), op=ir.BinOp.BitOr, rhs=K(C)),
                                      op=ir.BinOp.Add, rhs=K(K1 - C))
        # y - nx = (y - K1) + x
        if isinstance(o, ir.ExprBin) and o.op == ir.BinOp.Sub and is_l(o.rhs, nx):
            return ir.ExprBin(lhs=ir.ExprBin(lhs=rw(o.lhs), op=ir.BinOp.Sub, rhs=K(K1)),
                              op=ir.BinOp.Add, rhs=copy.deepcopy(x))
        if isinstance(o, ir.ExprBin) and o.op == ir.BinOp.Sub and C_(o.rhs) is not None \
           and C_(o.rhs) <= K1 - C:
            K2, a = C_(o.rhs), o.lhs
            T = is_nx(a)
            if T is not None:
                base = ir.ExprBin(lhs=ir.ExprConstant(value=K1 - K2, width=T.bits),
                                  op=ir.BinOp.Sub, rhs=copy.deepcopy(x))
                return ir.ExprCast(target_type=copy.deepcopy(T), value=base)
            if isinstance(a, ir.ExprBin) and a.op == ir.BinOp.Add:
                T = is_nx(a.lhs)
                if T is not None:
                    base = ir.ExprBin(lhs=ir.ExprConstant(value=K1 - K2, width=T.bits),
                                      op=ir.BinOp.Sub, rhs=copy.deepcopy(x))
                    return ir.ExprCast(target_type=copy.deepcopy(T),
                                       value=ir.ExprBin(lhs=base, op=ir.BinOp.Add, rhs=a.rhs))
        for f in dc.fields(o) if dc.is_dataclass(o) else []:
            c = getattr(o, f.name)
            if isinstance(c, ir.Expr):
                setattr(o, f.name, rw(c))
        return o
    return rw(e)


def _reads_direct(s, comp) -> Set[str]:
    """Names read by ``s`` itself, not by statements nested in it."""
    out = set()
    for f in dc.fields(s):
        if f.name in _SKIP or f.name in ("targets", "target", "body", "orelse"):
            continue
        v = getattr(s, f.name)
        if isinstance(v, ir.Expr):
            for x in _walk(v):
                if isinstance(x, (ir.ExprRefLocal, ir.ExprRefField)):
                    n = _tname(x, comp)
                    if n:
                        out.add(n)
    return out


# --- carry_select ----------------------------------------------------------

def _carry_select_knob(ctxt, target: str) -> List[str]:
    parts = [p.strip() for p in target.split(",")]
    blk, _, tgt = parts[0].partition(".")
    opts = {}
    for p in parts[1:]:
        k, _, v = p.partition("=")
        if k not in ("k", "lo") or not v.isdigit():
            raise ValueError(f"step_knobs: carry_select={target!r}: expected k=<bits>[,lo=<bits>]")
        opts[k] = int(v)
    if not tgt or "k" not in opts:
        raise ValueError(f"step_knobs: carry_select={target!r}: expected <block>.<target>,k=<bits>")
    done = []
    for name, t in ctxt.type_m.items():
        for pb in getattr(t, "proc_blocks", None) or []:
            if pb.name == blk and pb.kind == ir.ProcKind.STEP and \
               any(n == tgt for _, _, n in _assigns(pb.body, t)):
                carry_select(t, pb, tgt, opts["k"], opts.get("lo"))
                done.append(f"carry_select {name}.{blk}.{tgt}")
    if not done:
        raise ValueError(f"step_knobs: carry_select={target!r}: no step block "
                         f"{blk!r} assigns {tgt!r}")
    return done


def _width(comp, body, e) -> int:
    if isinstance(e, ir.ExprRefField):
        dt = comp.fields[e.index].datatype
    else:
        dt = next(s.ir_type for lst in _stmt_lists(body) for s in lst
                  if isinstance(s, ir.StmtAnnAssign) and isinstance(s.target, ir.ExprRefLocal)
                  and s.target.name == e.name)
    if not isinstance(dt, ir.DataTypeInt):
        raise ValueError(f"carry_select: target is not an integer")
    return dt.bits


def carry_select(comp, pb, tgt: str, k: int, s: Optional[int] = None):
    body = pb.body
    hits = [(st, lst) for st, lst, n in _assigns(body, comp) if n == tgt]
    if len(hits) != 1 or not isinstance(hits[0][0], ir.StmtAssign) or len(hits[0][0].targets) != 1:
        raise ValueError(f"carry_select: {tgt!r} must be assigned by exactly one plain assignment")
    st, lst = hits[0]
    v = st.value
    if not (isinstance(v, ir.ExprBin) and v.op in (ir.BinOp.Add, ir.BinOp.Sub)):
        raise ValueError(f"carry_select: {tgt!r} is not assigned a + b or a - b")
    W = _width(comp, body, st.targets[0])
    k = min(k, W)
    s = k // 2 if s is None else s
    if not 0 < s < k:
        raise ValueError(f"carry_select: {tgt!r}: need 0 < lo < k <= width ({s}, {k}, {W})")
    op = v.op
    B = lambda l, o, r: ir.ExprBin(lhs=l, op=o, rhs=r)
    C = lambda x: ir.ExprConstant(value=x, width=0)
    a = lambda: copy.deepcopy(v.lhs)
    b = lambda: copy.deepcopy(v.rhs)
    L = lambda n: ir.ExprRefLocal(name=f"{tgt}_cs_{n}")
    m = k - s
    Ms, Mm = (1 << s) - 1, (1 << m) - 1
    decls, code = [], []

    def local(n, bits, val):
        decls.append(ir.StmtAnnAssign(target=L(n), annotation=None, value=None,
                                      ir_type=ir.DataTypeInt(bits=bits, signed=False)))
        code.append(ir.StmtAssign(targets=[L(n)], value=val))
    # low S bits (+ carry/borrow in bit S)
    local("lo", s + 1, B(B(a(), ir.BinOp.BitAnd, C(Ms)), op, B(b(), ir.BinOp.BitAnd, C(Ms))))
    # bits [K-1:S] for carry 0 and 1 (+ carry out in bit K-S)
    mid = lambda: B(B(B(a(), ir.BinOp.RShift, C(s)), ir.BinOp.BitAnd, C(Mm)), op,
                    B(B(b(), ir.BinOp.RShift, C(s)), ir.BinOp.BitAnd, C(Mm)))
    local("m0", m + 1, mid())
    local("m1", m + 1, B(mid(), op, C(1)))
    decls.append(ir.StmtAnnAssign(target=L("m"), annotation=None, value=None,
                                  ir_type=ir.DataTypeInt(bits=m + 1, signed=False)))
    code.append(ir.StmtIf(test=B(B(L("lo"), ir.BinOp.RShift, C(s)), ir.BinOp.BitAnd, C(1)),
                          body=[ir.StmtAssign(targets=[L("m")], value=L("m1"))],
                          orelse=[ir.StmtAssign(targets=[L("m")], value=L("m0"))]))
    low = B(B(B(L("m"), ir.BinOp.BitAnd, C(Mm)), ir.BinOp.LShift, C(s)), ir.BinOp.BitOr,
            B(L("lo"), ir.BinOp.BitAnd, C(Ms)))
    tgt_e = st.targets[0]
    if k == W:
        new = [ir.StmtAssign(targets=[copy.deepcopy(tgt_e)], value=low)]
    else:
        # bits [W-1:K]: a's, or a's +/- 1
        local("h0", W - k, B(a(), ir.BinOp.RShift, C(k)))
        local("h1", W - k, B(B(a(), ir.BinOp.RShift, C(k)), op, C(1)))
        decls.append(ir.StmtAnnAssign(target=L("h"), annotation=None, value=None,
                                      ir_type=ir.DataTypeInt(bits=W - k, signed=False)))
        code.append(ir.StmtIf(test=B(B(L("m"), ir.BinOp.RShift, C(m)), ir.BinOp.BitAnd, C(1)),
                              body=[ir.StmtAssign(targets=[L("h")], value=L("h1"))],
                              orelse=[ir.StmtAssign(targets=[L("h")], value=L("h0"))]))
        new = [ir.StmtAssign(targets=[copy.deepcopy(tgt_e)],
                             value=B(B(L("h"), ir.BinOp.LShift, C(k)), ir.BinOp.BitOr, low))]
    i = next(j for j, x in enumerate(lst) if x is st)
    lst[i:i + 1] = code + new
    body[0:0] = decls


# --- delay write -----------------------------------------------------------

def _base_field(e, comp) -> Optional[str]:
    """Field written by target ``e`` (``f`` or ``f[i]``), else None."""
    while isinstance(e, ir.ExprSubscript):
        e = e.value
    if isinstance(e, ir.ExprRefField) and isinstance(e.base, ir.TypeExprRefSelf):
        return comp.fields[e.index].name
    return None


def _delay_write_knob(ctxt, target: str) -> List[str]:
    blk, _, fld = target.partition(".")
    if not fld or "," in fld:
        raise ValueError(f"step_knobs: delay_write={target!r}: expected <block>.<field>")
    done = []
    for name, t in ctxt.type_m.items():
        for pb in getattr(t, "proc_blocks", None) or []:
            if pb.name == blk and pb.kind == ir.ProcKind.STEP and any(
                    _base_field(x, t) == fld for lst in _stmt_lists(pb.body)
                    for s in lst for x in _targets(s)):
                delay_write(t, pb, fld)
                done.append(f"delay_write {name}.{blk}.{fld}")
    if not done:
        raise ValueError(f"step_knobs: delay_write={target!r}: no step block "
                         f"{blk!r} writes field {fld!r}")
    return done


def delay_write(comp, pb, fld: str):
    body = pb.body
    hits = [(s, lst) for lst in _stmt_lists(body) for s in lst if isinstance(s, ir.StmtIf)
            and any(_base_field(x, comp) == fld for st in s.body for x in _targets(st))]
    if len(hits) != 1:
        raise ValueError(f"delay_write: {fld!r} must be written directly in exactly one if")
    S, lst = hits[0]
    if S.orelse or not all(isinstance(st, ir.StmtAssign) and len(st.targets) == 1
                           for st in S.body):
        raise ValueError(f"delay_write: the if writing {fld!r} must be plain assignments, no else")
    owned = {_base_field(st.targets[0], comp) for st in S.body}
    if None in owned:
        raise ValueError(f"delay_write: the if writing {fld!r} also sets a local")
    for st, _, n in _assigns(body, comp):
        if not _contains(S, st) and any(_base_field(x, comp) in owned for x in _targets(st)):
            raise ValueError(f"delay_write: {_base_field(_targets(st)[0], comp)!r} is "
                             f"written outside the delayed if")
    fdt = {f.name: f.datatype for f in comp.fields}
    pre = fld + "_dly"
    L = lambda n: ir.ExprRefLocal(name=f"{pre}_{n}_nx")
    decls, cap, upd = [], [], []

    def reg(n, dt, val):
        r = _new_field(comp, f"{pre}_{n}", copy.deepcopy(dt))
        decls.append(ir.StmtAnnAssign(target=L(n), annotation=None, value=None,
                                      ir_type=copy.deepcopy(dt)))
        cap.append(ir.StmtAssign(targets=[L(n)], value=val))
        upd.append(ir.StmtAssign(targets=[r], value=L(n)))
        pb.writes = list(pb.writes) + [[f"{pre}_{n}"]]
        return r

    u1 = ir.DataTypeInt(bits=1, signed=False)
    we = reg("we", u1, S.test)
    replay = []
    for i, st in enumerate(S.body):
        tgt = st.targets[0]
        for x in _walk(tgt):
            if isinstance(x, ir.ExprSubscript) and not _reads(
                    ir.StmtExpr(expr=x.slice), comp) <= owned:
                raise ValueError(f"delay_write: an index of {fld!r}'s if reads a value "
                                 f"it does not write")
        v = st.value
        if not _reads(ir.StmtExpr(expr=v), comp) <= owned:
            dt = fdt[_base_field(tgt, comp)]
            if isinstance(tgt, ir.ExprSubscript):
                dt = dt.element_type
            if not isinstance(dt, ir.DataTypeInt):
                raise ValueError(f"delay_write: target {i} of {fld!r}'s if is not an integer")
            v = reg(str(i), dt, v)
        replay.append(ir.StmtAssign(targets=[tgt], value=copy.deepcopy(v)))
    k = next(j for j, x in enumerate(lst) if x is S)
    # capture (start-of-cycle values), replay last cycle's writes, then load
    lst[k:k + 1] = cap + [ir.StmtIf(test=copy.deepcopy(we), body=replay, orelse=[])] + upd
    body[0:0] = decls
    pb.reset_body = list(pb.reset_body or []) + [
        ir.StmtAssign(targets=[copy.deepcopy(we)], value=ir.ExprConstant(value=0, width=1))]
