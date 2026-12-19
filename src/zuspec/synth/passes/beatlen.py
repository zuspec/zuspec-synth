"""Shift after min (fix "17b", ``LowerOptions.beat_len``; fw-hdl-gpform 17.4b).

In a G-form action, a local set from a module function that returns a
minimum, and a value derived from it by a monotone step::

    b = burst_of(addr, left);          // b = min(64 - off, left, to_4k)
    ar.load('{.., len: 8'((b + off(addr) - 1) >> BS)});

computes the byte count, then adds and shifts it: a min chain followed by
an adder on the issue path. Since ``g(x) = (x + c - 1) >> S`` is monotone
(no wrap: the arithmetic is the 32-bit context of the unsized ``1``),
``g(min(t..)) == min(g(t)..)`` whenever every ``t + c >= 1``. The move
rewrites the derived value to the min of the shifted terms, the terms
computed side by side from the function's inlined body, and binds a load
field to a new local first (``l = min(..); ar.load('{.., len: l})``), so
the precompute move (13r) registers it.

Each rewrite is proved on bit vectors (:mod:`zuspec.synth.solve`): old
value == new value under the action's guard conjuncts that read state only
(e.g. ``left != 0``); a rewrite that does not prove is not made.

Entry point: :func:`beat_len` on a G-form ``actions`` block, from
:func:`zuspec.synth.passes.guarded_to_task.guarded_to_task` before
precompute, for the actions named in ``LowerOptions.precompute``.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional

import zuspec.ir.core as ir

from .precompute import _map, _reads, _load_call, _conj


class _No(Exception):
    pass


def _bits(t) -> int:
    w = getattr(t, "bits", None)
    if not isinstance(w, int) or w <= 0:
        raise _No(f"width of {t!r}")
    return w


def _funcs(comp) -> Dict[str, object]:
    out = {}
    for f in list(getattr(comp, "proc_funcs", None) or []) + list(getattr(comp, "functions", None) or []):
        out.setdefault(getattr(f, "name", None), f)
    return out


def _min_terms(fn) -> Optional[tuple]:
    """(params, straight-line local defs, min terms) when *fn* is
    ``locals = ..; r = t0; if (t1 < r) r = t1; ..; return r``."""
    params = [a.arg for a in getattr(fn.args, "args", [])]
    defs: Dict[str, object] = {}
    terms: List[object] = []
    r = None
    for s in fn.body:
        if isinstance(s, ir.StmtAnnAssign):
            continue
        if isinstance(s, ir.StmtAssign) and len(s.targets) == 1 \
                and isinstance(s.targets[0], ir.ExprRefLocal) and not terms:
            n = s.targets[0].name
            if n in defs:
                return None
            defs[n] = s.value
            continue
        if isinstance(s, ir.StmtIf) and not s.orelse and len(s.body) == 1 \
                and isinstance(s.test, ir.ExprCompare) and s.test.ops == [ir.CmpOp.Lt]:
            a = s.body[0]
            t = s.test.left
            c = s.test.comparators[0]
            if not (isinstance(a, ir.StmtAssign) and len(a.targets) == 1
                    and isinstance(a.targets[0], ir.ExprRefLocal)
                    and isinstance(c, ir.ExprRefLocal) and c.name == a.targets[0].name
                    and _key(a.value) == _key(t)):
                return None
            if r is None:
                r = c.name
                if r not in defs:
                    return None
                terms.append(defs.pop(r))
            elif c.name != r:
                return None
            terms.append(t)
            continue
        if isinstance(s, ir.StmtReturn) and r is not None and isinstance(s.value, ir.ExprRefLocal) \
                and s.value.name == r:
            return params, defs, terms
        return None
    return None


def _key(e):
    from .precompute import _key as k
    return k(e)


def _subst(e, m: Dict[str, object]):
    def f(y):
        if isinstance(y, ir.ExprRefLocal) and y.name in m:
            return copy.deepcopy(m[y.name])
        return None
    return _map(copy.deepcopy(e), f)


def _inline_terms(fn, args, mt):
    params, defs, terms = mt
    env = dict(zip(params, args))
    full = {}
    for n, v in defs.items():
        full[n] = _subst(v, {**env, **full})
    return [_subst(t, {**env, **full}) for t in terms]


def _derived(e, b):
    """``cast_T((b + c - 1) >> S)`` -> (T, c, one, S) when *e* has that shape."""
    if not isinstance(e, ir.ExprCast):
        return None
    x = e.value
    if not (isinstance(x, ir.ExprBin) and x.op == ir.BinOp.RShift
            and isinstance(x.rhs, ir.ExprConstant)):
        return None
    s = x.lhs
    if not (isinstance(s, ir.ExprBin) and s.op == ir.BinOp.Sub
            and isinstance(s.rhs, ir.ExprConstant) and s.rhs.value == 1):
        return None
    a = s.lhs
    if not (isinstance(a, ir.ExprBin) and a.op == ir.BinOp.Add
            and isinstance(a.lhs, ir.ExprRefLocal) and a.lhs.name == b):
        return None
    return e.target_type, a.rhs, s.rhs, x.rhs


def _g(t, c, one, S):
    return ir.ExprBin(lhs=ir.ExprBin(lhs=ir.ExprBin(lhs=t, op=ir.BinOp.Add, rhs=copy.deepcopy(c)),
                                     op=ir.BinOp.Sub, rhs=copy.deepcopy(one)),
                      op=ir.BinOp.RShift, rhs=copy.deepcopy(S))


def _minexp(gs):
    m = gs[0]
    for g in gs[1:]:
        m = ir.ExprIfExp(test=ir.ExprCompare(left=g, ops=[ir.CmpOp.Lt], comparators=[m]),
                         body=copy.deepcopy(g), orelse=copy.deepcopy(m))
    return m


# --- bit-vector meaning of the expressions (SV widths: max of operands,
#     unsized constants 32 bits) --------------------------------------------

def _tm(e, env, funcs):
    from ..proc import term as T
    if isinstance(e, ir.ExprRefLocal):
        if e.name not in env:
            raise _No(f"ref {e.name}")
        return env[e.name]
    if isinstance(e, ir.ExprConstant):
        if not isinstance(e.value, int):
            raise _No("const")
        w = e.width or 32
        return T.const(e.value & ((1 << w) - 1), w)
    if isinstance(e, ir.ExprCast):
        return T.resize(_tm(e.value, env, funcs), _bits(e.target_type))
    if isinstance(e, ir.ExprPartSelect) and isinstance(e.base, ir.ExprConstant):
        v = _tm(e.value, env, funcs)
        return T.slice_(v, e.base.value, e.width)
    if isinstance(e, ir.ExprConcat):
        return T.concat(*[_tm(v, env, funcs) for v in e.values])
    if isinstance(e, ir.ExprBin):
        a = _tm(e.lhs, env, funcs)
        b = _tm(e.rhs, env, funcs)
        if e.op in (ir.BinOp.RShift, ir.BinOp.LShift):
            n = T.resize(b, a.w)
            return T.lshr(a, n) if e.op == ir.BinOp.RShift else T.shl(a, n)
        w = max(a.w, b.w)
        a, b = T.zext(a, w), T.zext(b, w)
        op = {ir.BinOp.Add: T.add, ir.BinOp.Sub: T.sub, ir.BinOp.BitAnd: T.and_,
              ir.BinOp.BitOr: T.or_}.get(e.op)
        if op is None:
            raise _No(f"op {e.op}")
        return op(a, b)
    if isinstance(e, ir.ExprCompare) and len(e.ops) == 1:
        a = _tm(e.left, env, funcs)
        b = _tm(e.comparators[0], env, funcs)
        w = max(a.w, b.w)
        a, b = T.zext(a, w), T.zext(b, w)
        f = {ir.CmpOp.Lt: T.ult, ir.CmpOp.LtE: T.ule, ir.CmpOp.Eq: T.eq, ir.CmpOp.NotEq: T.ne,
             ir.CmpOp.Gt: lambda x, y: T.ult(y, x), ir.CmpOp.GtE: lambda x, y: T.ule(y, x)}.get(e.ops[0])
        if f is None:
            raise _No("cmp")
        return f(a, b)
    if isinstance(e, ir.ExprIfExp):
        c = _tm(e.test, env, funcs)
        x = _tm(e.body, env, funcs)
        y = _tm(e.orelse, env, funcs)
        w = max(x.w, y.w)
        return T.ite(T.bool_(c), T.zext(x, w), T.zext(y, w))
    if isinstance(e, ir.ExprCall) and isinstance(e.func, ir.ExprRefLocal) and e.func.name in funcs:
        return _call(funcs[e.func.name], [_tm(a, env, funcs) for a in e.args], funcs)
    raise _No(type(e).__name__)


def _call(fn, args, funcs):
    from ..proc import term as T
    env = {}
    for a, v in zip(fn.args.args, args):
        env[a.arg] = T.resize(v, _bits(a.datatype))
    decl = {}
    for s in fn.body:
        if isinstance(s, ir.StmtAnnAssign):
            decl[s.target.name] = _bits(s.ir_type)
        elif isinstance(s, ir.StmtAssign):
            n = s.targets[0].name
            env[n] = T.resize(_tm(s.value, env, funcs), decl.get(n, 32))
        elif isinstance(s, ir.StmtIf) and not s.orelse and len(s.body) == 1:
            n = s.body[0].targets[0].name
            v = T.resize(_tm(s.body[0].value, env, funcs), decl.get(n, 32))
            env[n] = T.ite(T.bool_(_tm(s.test, env, funcs)), v, env[n])
        elif isinstance(s, ir.StmtReturn):
            return T.resize(_tm(s.value, env, funcs), _bits(fn.returns)) \
                if getattr(fn.returns, "bits", None) else _tm(s.value, env, funcs)
        else:
            raise _No(type(s).__name__)
    raise _No("no return")


def _proved(old, new, env, funcs, guard) -> bool:
    from ..proc import term as T
    from ..solve import Session
    o = _tm(old, env, funcs)
    n = _tm(new, env, funcs)
    hyps = []
    for g in guard:
        try:
            hyps.append(T.bool_(_tm(g, env, funcs)))
        except _No:
            pass
    s = Session(timeout_s=20.0)
    s.add(*hyps)
    return s.prove(T.eq(o, T.resize(n, o.w))).unsat


def beat_len(comp, blk, actions, report: Optional[List[str]] = None) -> List[str]:
    """Applies the move to the named *actions* of G-form block *blk* (in
    place); returns the descriptions of the rewrites made."""
    from ..proc import term as T
    funcs = _funcs(comp)
    state = {s.target.name: s.ir_type for s in blk.body if isinstance(s, ir.StmtAnnAssign)}
    done: List[str] = []
    for a in blk.body:
        if not (isinstance(a, ir.StmtIf) and a.pragmas.get("fw_action") in set(actions)):
            continue
        name = a.pragmas["fw_action"]
        env = {}
        for n, t in state.items():
            try:
                env[n] = T.var(n, _bits(t))
            except _No:
                pass
        guard = [c for c in _conj(a.test) if (_reads(c) or set()) <= set(env) and _reads(c) is not None]
        ldecl = {s.target.name: s.ir_type for s in a.body if isinstance(s, ir.StmtAnnAssign)}
        taken = set(state) | set(ldecl)
        new_body = []
        decls = []
        defs: Dict[str, tuple] = {}     # local -> (fn, args, terms)
        for s in a.body:
            if isinstance(s, ir.StmtAssign) and not s.pragmas.get("nonblocking") \
                    and len(s.targets) == 1 and isinstance(s.targets[0], ir.ExprRefLocal) \
                    and isinstance(s.value, ir.ExprCall) and isinstance(s.value.func, ir.ExprRefLocal) \
                    and s.value.func.name in funcs and (_reads(s.value) or set()) <= set(env):
                fn = funcs[s.value.func.name]
                mt = _min_terms(fn)
                if mt is not None:
                    defs[s.targets[0].name] = (s.value, _inline_terms(fn, s.value.args, mt))
                new_body.append(s)
                continue
            pre = []

            def rw(e):
                for b, (call, terms) in defs.items():
                    d = _derived(e, b)
                    if d is None:
                        continue
                    tt, c, one, S = d
                    if not (_reads(c) or set()) <= set(env):
                        continue
                    try:
                        # first as written; if a term's sum can wrap (b + c - 1
                        # past the term's width), retry with each term one bit wider
                        for wide in (0, 1):
                            gs = []
                            for t in terms:
                                t = copy.deepcopy(t)
                                if wide:
                                    t = ir.ExprCast(target_type=ir.DataTypeInt(
                                        bits=_tm(t, env, funcs).w + 1, signed=False), value=t)
                                gs.append(_g(t, c, one, S))
                            new = ir.ExprCast(target_type=tt, value=_minexp(gs))
                            ok = _proved(_subst(e, {b: call}), new, env, funcs, guard)
                            if ok:
                                break
                    except _No as x:
                        if report is not None:
                            report.append(f"beat_len {comp.name}.{name}: not modelled ({x})")
                        return None
                    if not ok:
                        if report is not None:
                            report.append(f"beat_len {comp.name}.{name}: not proved")
                        return None
                    return new
                return None

            if isinstance(s, ir.StmtAssign) and not s.pragmas.get("nonblocking") \
                    and len(s.targets) == 1 and isinstance(s.targets[0], ir.ExprRefLocal):
                n = rw(s.value)
                if n is not None:
                    s = copy.copy(s)
                    s.value = n
                    done.append(f"{comp.name}.{name}: {s.targets[0].name}")
            lc = _load_call(s)
            if lc is not None and isinstance(lc[1], ir.ExprStructLiteral):
                for f in lc[1].fields:
                    n = rw(f.value)
                    if n is None:
                        continue
                    ln = f"{lc[0]}_{f.name}_l"
                    while ln in taken:
                        ln += "_"
                    taken.add(ln)
                    decls.append(ir.StmtAnnAssign(target=ir.ExprRefLocal(name=ln),
                                                annotation=ir.ExprRefUnresolved(name=""),
                                                ir_type=n.target_type))
                    pre.append(ir.StmtAssign(targets=[ir.ExprRefLocal(name=ln)], value=n))
                    f.value = ir.ExprRefLocal(name=ln)
                    done.append(f"{comp.name}.{name}: {lc[0]}.{f.name}")
            new_body.extend(pre)
            new_body.append(s)
        a.body[:] = decls + new_body
    if report is not None:
        report.extend(f"beat_len {d}" for d in done)
    return done
