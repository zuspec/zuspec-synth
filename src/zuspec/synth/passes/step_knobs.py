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
        if knob != "prep_ahead":
            raise ValueError(f"step_knobs: unknown knob {knob!r}")
        blk, _, local = target.partition(".")
        if not local:
            raise ValueError(f"step_knobs: prep_ahead={target!r}: expected <block>.<local>")
        hit = False
        for name, t in ctxt.type_m.items():
            for pb in getattr(t, "proc_blocks", None) or []:
                if pb.name == blk and pb.kind == ir.ProcKind.STEP and _has_local(pb.body, local):
                    prep_ahead(t, pb, local)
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


def prep_ahead(comp, pb, local: str):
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
                     ir.StmtAssign(targets=[copy.deepcopy(pre)], value=ir.ExprRefLocal(name=nx))] + extra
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
