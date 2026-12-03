"""Word-level simplification (A2): rewrite rules the smart constructors of
``proc/term.py`` do not apply, run bottom-up over every term of a netlist.

The constructors already fold constants, merge slices and concatenations,
push slices and selects through concatenations, and turn a 1-bit select into
and/or. The rules here look one level further:

  ``ite_chain``  a select chain whose arms repeat collapses to one select:
                 ite(c1, x, ite(c2, x, y))  ->  ite(c1 | c2, x, y)
                 ite(c1, ite(c2, x, y), y)  ->  ite(c1 & c2, x, y)
                 (and the forms with the inner arms swapped)
  ``ite_lift``   a select of two operations that differ in one operand selects
                 the operand:  ite(c, x + a, x + b)  ->  x + ite(c, a, b)
  ``eq_fold``    compares through not, xor/add with a constant, and
                 concatenations cut the same way; a select with one constant
                 arm compared with a constant
  ``ult_const``  x < 2^k is "the bits above k are 0"; a compare whose
                 operand has known-zero top bits drops them
  ``sel_bits``   ite(c, x, 0) -> x & {w{c}}, and the forms with 0 / all-ones

Only ``DEFAULT`` (``ite_chain``) runs unless asked: on the DES corpus the
others saved nothing (ite_lift, ult_const), were noise (eq_fold) or cost LUTs
(sel_bits). Pick rules with opts ``simplify_rules`` or ``$ZSP_SIMPLIFY_RULES``
(comma list, or ``all``). ``$ZSP_SIMPLIFY=0`` turns the pass off.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional

from ..proc import term as T

Rule = Callable[[T.Term], T.Term]


# ------------------------------------------------------------- ite_chain
def _ite_chain(u: T.Term) -> T.Term:
    if u.op != "ite" or u.w == 1:
        return u
    c, a, b = u.args
    if b.op == "ite":
        c2, x, y = b.args
        if x is a:                     # ite(c, a, ite(c2, a, y))
            return T.ite(T.or_(c, c2), a, y)
        if y is a:                     # ite(c, a, ite(c2, x, a))
            return T.ite(T.or_(c, T.not_(c2)), a, x)
    if a.op == "ite":
        c2, x, y = a.args
        if y is b:                     # ite(c, ite(c2, x, b), b)
            return T.ite(T.and_(c, c2), x, b)
        if x is b:                     # ite(c, ite(c2, b, y), b)
            return T.ite(T.and_(c, T.not_(c2)), y, b)
    return u


# -------------------------------------------------------------- ite_lift
_LIFT_BIN = {"add", "sub", "mul", "eq", "ult", "slt", "shl", "lshr", "ashr"}
_LIFT_NARY = {"and", "or", "xor"}


def _ite_lift(u: T.Term) -> T.Term:
    if u.op != "ite":
        return u
    c, a, b = u.args
    if a.op != b.op or a.op not in _LIFT_BIN | _LIFT_NARY or len(a.args) != 2 \
            or len(b.args) != 2:
        return u
    if a.op in _LIFT_BIN:
        (a0, a1), (b0, b1) = a.args, b.args
        commut = a.op in ("add", "mul", "eq")
        if a0 is b0 and a1.w == b1.w:
            return T.rebuild(a, [a0, T.ite(c, a1, b1)])
        if a1 is b1 and a0.w == b0.w:
            return T.rebuild(a, [T.ite(c, a0, b0), a1])
        if commut and a0 is b1:
            return T.rebuild(a, [a0, T.ite(c, a1, b0)])
        if commut and a1 is b0:
            return T.rebuild(a, [a1, T.ite(c, a0, b1)])
        return u
    # and/or/xor of two: one shared operand
    sa, sb = set(a.args), set(b.args)
    common = sa & sb
    if len(common) != 1:
        return u
    x = next(iter(common))
    (ra,), (rb,) = sa - common, sb - common
    return T._bitwise(a.op, [x, T.ite(c, ra, rb)])


# --------------------------------------------------------------- eq_fold
def _eq_fold(u: T.Term) -> T.Term:
    if u.op != "eq":
        return u
    a, b = u.args
    if b.op != "const" and a.op == "const":
        a, b = b, a
    if a.op == "not" and b.op == "not":
        return T.eq(a.args[0], b.args[0])
    if b.op != "const":
        if a.op == "concat" and b.op == "concat" and T._cuts(a) == T._cuts(b):
            return T.and_(*[T.eq(x, y) for x, y in zip(a.args, b.args)])
        return u
    k = b.val
    if a.op == "not":
        return T.eq(a.args[0], T.const(~k, a.w))
    if a.op == "xor" and any(x.op == "const" for x in a.args):
        kx = next(x for x in a.args if x.op == "const")
        rest = [x for x in a.args if x is not kx]
        return T.eq(T.xor(*rest), T.const(k ^ kx.val, a.w))
    if a.op in ("add", "sub") and a.args[1].op == "const":
        k1 = a.args[1].val
        return T.eq(a.args[0], T.const(k - k1 if a.op == "add" else k + k1, a.w))
    if a.op == "add" and a.args[0].op == "const":
        return T.eq(a.args[1], T.const(k - a.args[0].val, a.w))
    if a.op == "ite":
        c, x, y = a.args
        if x.op == "const" or y.op == "const":
            return T.ite(c, T.eq(x, b), T.eq(y, b))
    return u


# ------------------------------------------------------------- ult_const
def _zero_top(t: T.Term) -> int:
    """How many top bits of *t* are a constant 0."""
    if t.op == "const":
        return t.w - t.val.bit_length()
    if t.op == "concat" and t.args[0].op == "const":
        return _zero_top(t.args[0])
    return 0


def _ult_const(u: T.Term) -> T.Term:
    if u.op != "ult":
        return u
    a, b = u.args
    w = a.w
    z = min(_zero_top(a), _zero_top(b))
    if 0 < z < w:                      # drop the common zero top bits
        return T.ult(T.slice_(a, 0, w - z), T.slice_(b, 0, w - z))
    if b.op == "const" and b.val and b.val & (b.val - 1) == 0:
        k = b.val.bit_length() - 1     # a < 2^k: a's bits from k up are 0
        return T.not_(T.redor(T.slice_(a, k, w - k)))
    if a.op == "const" and (a.val + 1) & a.val == 0 and a.val < T._m(w):
        k = a.val.bit_length()         # 2^k - 1 < b: some bit of b from k up is 1
        return T.redor(T.slice_(b, k, w - k))
    return u


# -------------------------------------------------------------- sel_bits
def _sel_bits(u: T.Term) -> T.Term:
    if u.op != "ite" or u.w == 1:
        return u
    c, a, b = u.args
    w = u.w

    def rep(x):
        return T.concat(*([x] * w))
    zero, ones = T.const(0, w), T.ones(w)
    if b is zero:
        return T.and_(a, rep(c))
    if a is zero:
        return T.and_(b, rep(T.not_(c)))
    if a is ones:
        return T.or_(b, rep(c))
    if b is ones:
        return T.or_(a, rep(T.not_(c)))
    return u


RULES: Dict[str, Rule] = {
    "ite_chain": _ite_chain,
    "ite_lift": _ite_lift,
    "eq_fold": _eq_fold,
    "ult_const": _ult_const,
    "sel_bits": _sel_bits,
}

# Rules run by default: those that saved LUTs on the DES corpus (A2.5). The
# others are kept for measuring and for designs where they may win.
DEFAULT: List[str] = ["ite_chain"]


def rules_for(opts: Optional[dict] = None) -> List[Rule]:
    """The rules to run: opts ``simplify_rules`` (a list of names, or "all"),
    else ``$ZSP_SIMPLIFY_RULES``, else ``DEFAULT``."""
    names = (opts or {}).get("simplify_rules")
    if names is None:
        env = os.environ.get("ZSP_SIMPLIFY_RULES")
        names = [n for n in env.split(",") if n] if env is not None else list(DEFAULT)
    if names == "all" or names == ["all"]:
        names = list(RULES)
    bad = [n for n in names if n not in RULES]
    if bad:
        raise ValueError(f"unknown simplify rule(s) {bad}; known: {list(RULES)}")
    return [RULES[n] for n in names]


def _apply(u: T.Term, rules: List[Rule]) -> T.Term:
    for r in rules:
        v = r(u)
        if v is not u:
            return v
    return u


def simplify_term(t: T.Term, rules: List[Rule], memo: Dict[T.Term, T.Term]) -> T.Term:
    """*t* with *rules* applied bottom-up to a fixpoint (iterative: deep
    terms). A rewrite's result is simplified again; every rule makes the term
    strictly smaller in selects or operations, so this ends."""
    r = memo.get(t)
    if r is not None:
        return r
    stack = [(t, False)]
    while stack:
        u, done = stack.pop()
        if u in memo:
            continue
        if not done:
            stack.append((u, True))
            stack.extend((x, False) for x in u.args if x not in memo)
            continue
        args = [memo[x] for x in u.args]
        v = T.rebuild(u, args) if any(x is not y for x, y in zip(args, u.args)) else u
        if v is not u:
            r = simplify_term(v, rules, memo)
        else:
            r = _apply(v, rules) if v.args else v
            if r is not v:
                r = simplify_term(r, rules, memo)
        memo[u] = r
        memo.setdefault(r, r)
    return memo[t]


def enabled(nl, ctx) -> bool:
    # opts "simplify" (default on); $ZSP_SIMPLIFY=0 turns it off for a whole run
    if ctx is not None and ctx.opts.get("simplify", True) is False:
        return False
    return os.environ.get("ZSP_SIMPLIFY", "1") != "0"


def simplify(nl, ctx) -> bool:
    """Apply the simplification rules to every term of *nl*; True if any
    changed."""
    from . import passes as P
    from .narrow import _terms
    rules = rules_for(ctx.opts if ctx is not None else None)
    if not rules:
        return False
    memo: Dict[T.Term, T.Term] = {}
    m = {}
    for t in _terms(nl):
        u = simplify_term(t, rules, memo)
        if u is not t:
            m[t] = u
    if not m:
        return False
    P._subst_all(nl, m)
    return True
