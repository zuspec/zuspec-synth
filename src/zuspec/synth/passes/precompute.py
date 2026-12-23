"""Precompute move on a G-form ``actions`` block (batch 13.3, fix "13r").

An action A whose body first computes block locals from state only, e.g.::

    if (run && left != 0 && ar.room) begin : issue_ar
        b = burst_of(addr, left);
        ar.load('{addr: addr, len: 8'((b + off(addr) - 1) >> BS)});
        addr <= addr + b; left <= left - b;
    end

gets those values one cycle earlier, in registers, from a new action P
placed first in the block::

    if (!v && left != 0) begin : issue_ar_pre     // A's conjuncts on S only
        q_b <= burst_of(addr, left); q_len <= ...; v <= 1;
    end
    if (v && run && left != 0 && ar.room) begin : issue_ar
        ar.load('{addr: addr, len: q_len}); addr <= addr + q_b; ...; v <= 0;
    end

``v`` means "the q registers equal their expressions on the current state":
every action that writes a state variable the expressions read (A
included) clears it, and since P is first, a same-cycle clear wins (last
non-blocking write wins). Reset clears it. So A fires only when its
values are current; the cost is one cycle per change of those variables.

Precomputed: top-level ``x = e`` of a local declared in A when ``e``
reads only state variables, earlier precomputed locals and module
functions; then each field of a ``ch.load('{...})`` struct argument that
reads a precomputed local and is otherwise precomputable (its type from an
enclosing cast or the channel's item struct).

Selection: :func:`parse_spec` of ``"comp.action,comp.action"``, from
``LowerOptions.precompute`` through
:func:`zuspec.synth.passes.guarded_to_task.guarded_to_task`.
"""
from __future__ import annotations

import copy
import dataclasses as dc
from typing import Dict, List, Optional, Set

import zuspec.ir.core as ir
from zuspec.ir.core.data_type import DataTypeComponent, DataTypeInt
from zuspec.ir.core.proc_block import ProcBlock


def parse_spec(spec) -> Dict[str, Set[str]]:
    if isinstance(spec, dict):
        return spec
    out: Dict[str, Set[str]] = {}
    for it in (spec or "").replace(";", ",").split(","):
        it = it.strip()
        if it:
            c, _, a = it.rpartition(".")
            out.setdefault(c, set()).add(a)
    return out


def actions_for(comp_name: str, spec) -> Set[str]:
    sel: Set[str] = set()
    for c, acts in parse_spec(spec).items():
        if comp_name == c or comp_name.startswith(c + "_"):
            sel |= acts
    return sel


def _ref(n):
    return ir.ExprRefLocal(name=n)


def _nb(n, v):
    return ir.StmtAssign(targets=[_ref(n)], value=v, pragmas={"nonblocking": True})


def _visit(x, f):
    if isinstance(x, list):
        for y in x:
            _visit(y, f)
    elif dc.is_dataclass(x) and not isinstance(x, (type, ir.DataType)):
        f(x)
        for fl in dc.fields(x):
            _visit(getattr(x, fl.name), f)


def _map(x, f):
    if isinstance(x, list):
        return [_map(y, f) for y in x]
    if dc.is_dataclass(x) and not isinstance(x, (type, ir.DataType)):
        ch = {fl.name: _map(getattr(x, fl.name), f) for fl in dc.fields(x)
              if isinstance(getattr(x, fl.name), (list, ir.Expr, ir.Stmt))}
        y = dc.replace(x, **ch) if ch else x
        r = f(y)
        return y if r is None else r
    return x


def _reads(e) -> Optional[Set[str]]:
    """Local names *e* reads (function names excluded); None when it reads
    a channel or anything other than locals and constants."""
    out: Set[str] = set()
    bad = []
    funcs = set()

    def f(y):
        if isinstance(y, ir.ExprCall):
            if isinstance(y.func, ir.ExprRefLocal):
                funcs.add(id(y.func))
            else:
                bad.append(y)
        elif isinstance(y, (ir.ExprHierarchical, ir.ExprAttribute)):
            bad.append(y)
        elif isinstance(y, ir.ExprRefLocal) and id(y) not in funcs:
            out.add(y.name)
    _visit(e, f)
    return None if bad else out


def _conj(e) -> List:
    if isinstance(e, ir.ExprBool) and e.op == ir.BoolOp.And:
        return [c for v in e.values for c in _conj(v)]
    return [e]


def _and(xs):
    return xs[0] if len(xs) == 1 else ir.ExprBool(op=ir.BoolOp.And, values=list(xs))


def _nb_roots(stmts) -> Set[str]:
    out: Set[str] = set()

    def f(y):
        if isinstance(y, ir.StmtAssign) and y.pragmas.get("nonblocking"):
            for t in y.targets:
                while not isinstance(t, ir.ExprRefLocal) and getattr(t, "value", None) is not None:
                    t = t.value
                if isinstance(t, ir.ExprRefLocal):
                    out.add(t.name)
    _visit(stmts, f)
    return out


def _load_call(s):
    if isinstance(s, ir.StmtExpr) and isinstance(s.expr, ir.ExprCall) \
            and isinstance(s.expr.func, ir.ExprAttribute) and s.expr.func.attr == "load" \
            and isinstance(s.expr.func.value, ir.ExprHierarchical) \
            and len(s.expr.func.value.elements) == 1 and len(s.expr.args) == 1:
        return s.expr.func.value.elements[0].name, s.expr.args[0]
    return None


def _field_type(comp, ch, fname):
    for e in comp.api_endpoints:
        if e.name == ch:
            t = (e.api_params or {}).get("T")
            for f in getattr(t, "fields", None) or []:
                if getattr(f, "name", None) == fname:
                    return getattr(f, "datatype", None) or getattr(f, "ir_type", None)
    return None


def precompute(comp: DataTypeComponent, blk: ProcBlock, actions) -> List[str]:
    """Applies the move to the named *actions* of G-form block *blk* (in
    place). Returns the actions changed."""
    done = []
    for name in list(actions):
        if _one(comp, blk, name):
            done.append(name)
    return done


def _one(comp, blk, name) -> bool:
    state = [s for s in blk.body if isinstance(s, ir.StmtAnnAssign)]
    acts = [s for s in blk.body if isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas]
    a = next((s for s in acts if s.pragmas["fw_action"] == name), None)
    if a is None:
        return False
    names = {s.target.name for s in state}
    taken = set(names) | {s.pragmas["fw_action"] for s in acts}

    def fresh(n):
        while n in taken:
            n += "_"
        taken.add(n)
        return n

    ldecl = {s.target.name: s.ir_type for s in a.body if isinstance(s, ir.StmtAnnAssign)}
    # locals written more than once in A are not candidates
    wcount: Dict[str, int] = {}

    def cnt(y):
        if isinstance(y, ir.StmtAssign) and not y.pragmas.get("nonblocking"):
            for t in y.targets:
                if isinstance(t, ir.ExprRefLocal):
                    wcount[t.name] = wcount.get(t.name, 0) + 1
    _visit(a.body, cnt)
    q: Dict[str, str] = {}             # local -> q reg
    qtype: Dict[str, object] = {}
    qexpr: Dict[str, object] = {}
    S: Set[str] = set()
    drop = []
    for s in a.body:
        if isinstance(s, ir.StmtAssign) and not s.pragmas.get("nonblocking") \
                and len(s.targets) == 1 and isinstance(s.targets[0], ir.ExprRefLocal):
            x = s.targets[0].name
            r = _reads(s.value)
            if x in ldecl and x not in names and wcount.get(x) == 1 and r is not None \
                    and r <= names | set(q):
                q[x] = fresh(f"{name}_q_{x}")
                qtype[x] = ldecl[x]
                qexpr[x] = s.value
                S |= r & names
                drop.append(s)
    if not q:
        return False
    # load fields reading precomputed locals
    fld: Dict[int, str] = {}           # id(field) -> q reg
    for s in a.body:
        lc = _load_call(s)
        if lc is None or not isinstance(lc[1], ir.ExprStructLiteral):
            continue
        for f in lc[1].fields:
            r = _reads(f.value)
            if r is None or not (r & set(q)) or not (r <= names | set(q)):
                continue
            t = f.value.target_type if isinstance(f.value, ir.ExprCast) else \
                _field_type(comp, lc[0], f.name)
            if t is None:
                continue
            n = fresh(f"{name}_q_{lc[0]}_{f.name}")
            fld[id(f)] = n
            qtype[n] = t
            qexpr[n] = f.value
            S |= r & names

    def subq(y):
        if isinstance(y, ir.ExprRefLocal) and y.name in q:
            return _ref(q[y.name])
        return None

    v = fresh(f"{name}_pv")
    # P computes the locals as A did (blocking, in order), then registers them
    pre_body = [copy.deepcopy(s) for s in a.body
                if isinstance(s, ir.StmtAnnAssign) and s.target.name in q]
    pre_body += [copy.deepcopy(d) for d in drop]
    for x, e in qexpr.items():
        pre_body.append(_nb(q[x], _ref(x)) if x in q else _nb(x, copy.deepcopy(e)))
    pre_body.append(_nb(v, ir.ExprConstant(value=1)))
    # P's guard: A's conjuncts on the variables the values read (e.g. left != 0).
    # Others (run, !bon) are not needed: a later write of S clears v anyway, so
    # P may run ahead, e.g. during the previous burst's beats.
    gs = [c for c in _conj(a.test) if _reads(c) is not None and _reads(c) and _reads(c) <= S]
    neg_v = ir.ExprUnary(op=ir.UnaryOp.Not, operand=_ref(v))
    pre = ir.StmtIf(test=_and([neg_v] + copy.deepcopy(gs)), body=pre_body, orelse=[],
                    # fw_recompute: may fire at any later cycle (writers of S clear v)
                    pragmas={"fw_action": fresh(f"{name}_pre"), "fw_recompute": True})
    # A: guard && v; locals -> q; load fields -> q
    body = [s for s in a.body if not any(s is d for d in drop)
            and not (isinstance(s, ir.StmtAnnAssign) and s.target.name in q)]
    for s in body:
        lc = _load_call(s)
        if lc is not None and isinstance(lc[1], ir.ExprStructLiteral):
            for f in lc[1].fields:
                if id(f) in fld:
                    f.value = _ref(fld[id(f)])
    body = _map(body, subq)
    a.test = _and([_ref(v)] + _conj(a.test))
    a.body = body
    # writers of S clear v (appended: after P's set, last write wins)
    for b in acts:
        if _nb_roots(b.body) & S:
            b.body = list(b.body) + [_nb(v, ir.ExprConstant(value=0))]
    blk.reset_body = list(blk.reset_body or []) + [_nb(v, ir.ExprConstant(value=0))]
    # declarations, then P first among the actions
    bit = DataTypeInt(bits=1, signed=False)
    decls = [ir.StmtAnnAssign(target=_ref(v), annotation=ir.ExprRefUnresolved(name=""), ir_type=bit)]
    for x in qexpr:
        decls.append(ir.StmtAnnAssign(target=_ref(q.get(x, x)), annotation=ir.ExprRefUnresolved(name=""),
                                      ir_type=copy.deepcopy(qtype[x])))
    i0 = next(i for i, s in enumerate(blk.body) if any(s is x for x in acts))
    blk.body = blk.body[:i0] + decls + [pre] + blk.body[i0:]
    return True


# -- complement counter (13.3b) ---------------------------------------------


def _key(e):
    """Structural key of an expression (locations ignored)."""
    if isinstance(e, list):
        return tuple(_key(y) for y in e)
    if dc.is_dataclass(e) and not isinstance(e, type):
        return (type(e).__name__,) + tuple(
            (f.name, _key(getattr(e, f.name))) for f in dc.fields(e)
            if f.name not in ("loc", "srcinfo", "provenance", "doc", "doc_trailing"))
    if isinstance(e, dict):
        return tuple(sorted((k, repr(v)) for k, v in e.items()))
    return e


def complement(comp: DataTypeComponent, blk: ProcBlock, actions,
               refused: Optional[List[str]] = None) -> List[str]:
    """Complement-counter move on G-form block *blk* (in place).

    In the named *actions*, an expression ``c - s`` (``s`` a state variable,
    ``c`` any expression not reading ``s``) is replaced by a new register
    ``D`` when every write of ``s`` in the block is non-blocking and either
    ``s <= c`` (then ``D <= 0``) or ``s <= s - k`` (then ``D <= D + k``).
    Valid when ``c`` keeps its value while ``s`` counts down from it (e.g.
    ``c`` is a field of a channel's held item, popped only after the count);
    the spec selects where that holds. Checked here by the loan-time
    analysis (``loans.check``): the loan of ``c`` opens at each ``s <= c``
    action and is used by the selected actions; writes of state ``c`` reads
    and pops of channels whose item it reads must not fall inside it. Reset sets ``D`` to 0. Returns the ``"action:s"``
    pairs replaced; refused candidates are appended to *refused* as
    ``"s: reason"``."""
    state = [s for s in blk.body if isinstance(s, ir.StmtAnnAssign)]
    stype = {s.target.name: s.ir_type for s in state}
    acts = [s for s in blk.body if isinstance(s, ir.StmtIf) and "fw_action" in s.pragmas]
    taken = set(stype) | {s.pragmas["fw_action"] for s in acts}
    sel = [a for a in acts if a.pragmas["fw_action"] in set(actions)]
    # candidates: (s, key(c)) -> c
    cands: Dict[tuple, object] = {}

    def find(y):
        if isinstance(y, ir.ExprBin) and y.op == ir.BinOp.Sub \
                and isinstance(y.rhs, ir.ExprRefLocal) and y.rhs.name in stype:
            rd = set()
            _visit(y.lhs, lambda z: rd.add(z.name) if isinstance(z, ir.ExprRefLocal) else None)
            if y.rhs.name not in rd:
                cands.setdefault((y.rhs.name, _key(y.lhs)), y.lhs)
    _visit([a.body for a in sel], find)
    done = []
    from . import loans as _loans
    for (s, kc), c in cands.items():
        ok = [True]
        n_init = [0]

        def chk(y):
            if isinstance(y, ir.StmtAssign) and any(
                    isinstance(t, ir.ExprRefLocal) and t.name == s for t in y.targets):
                v = y.value
                if not y.pragmas.get("nonblocking") or len(y.targets) != 1:
                    ok[0] = False
                elif _key(v) == kc:
                    n_init[0] += 1
                elif not (isinstance(v, ir.ExprBin) and v.op == ir.BinOp.Sub
                          and isinstance(v.lhs, ir.ExprRefLocal) and v.lhs.name == s):
                    ok[0] = False
        _visit([a.body for a in acts], chk)
        if not ok[0] or not n_init[0]:
            if refused is not None:
                refused.append(f"{s}: " + ("a write of s is not `s <= c` or `s <= s - k`"
                                           if not ok[0] else "no `s <= c` write"))
            continue
        uses, opens = set(), set()
        for a in sel:
            _visit(a.body, lambda y: uses.add(a.pragmas["fw_action"])
                   if isinstance(y, ir.ExprBin) and y.op == ir.BinOp.Sub and isinstance(y.rhs, ir.ExprRefLocal)
                   and y.rhs.name == s and _key(y.lhs) == kc else None)
        for a in acts:
            _visit(a.body, lambda y: opens.add(a.pragmas["fw_action"])
                   if isinstance(y, ir.StmtAssign) and isinstance(y.targets[0], ir.ExprRefLocal)
                   and y.targets[0].name == s and _key(y.value) == kc else None)
        why = _loans.check(blk, _loans.Loan(what=f"{s}", value=c, openers=opens, users=uses))
        if why:
            if refused is not None:
                refused.append(why)
            continue
        d = f"{s}_cmp"
        while d in taken:
            d += "_"
        taken.add(d)

        def ins(stmts):
            out = []
            for st in stmts:
                for fl in ("body", "orelse"):
                    if isinstance(getattr(st, fl, None), list):
                        setattr(st, fl, ins(getattr(st, fl)))
                out.append(st)
                if isinstance(st, ir.StmtAssign) and isinstance(st.targets[0], ir.ExprRefLocal) \
                        and st.targets[0].name == s:
                    if _key(st.value) == kc:
                        out.append(_nb(d, ir.ExprConstant(value=0)))
                    else:
                        out.append(_nb(d, ir.ExprBin(op=ir.BinOp.Add, lhs=_ref(d),
                                                     rhs=copy.deepcopy(st.value.rhs))))
            return out
        for a in acts:
            a.body = ins(a.body)

        def rep(y):
            if isinstance(y, ir.ExprBin) and y.op == ir.BinOp.Sub \
                    and isinstance(y.rhs, ir.ExprRefLocal) and y.rhs.name == s \
                    and _key(y.lhs) == kc:
                return _ref(d)
            return None
        for a in sel:
            a.body = _map(a.body, rep)
        blk.reset_body = list(blk.reset_body or []) + [_nb(d, ir.ExprConstant(value=0))]
        i0 = next(i for i, x in enumerate(blk.body) if isinstance(x, ir.StmtIf) and "fw_action" in x.pragmas)
        blk.body = blk.body[:i0] + [ir.StmtAnnAssign(target=_ref(d), annotation=ir.ExprRefUnresolved(name=""),
                                                     ir_type=copy.deepcopy(stype[s]))] + blk.body[i0:]
        done += [f"{a.pragmas['fw_action']}:{s}" for a in sel]
    return done
