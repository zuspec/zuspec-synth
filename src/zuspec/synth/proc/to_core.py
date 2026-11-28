"""Timed process IR -> Zuspec core IR (``zuspec.ir.core``): a process of class
code as the body of the task it runs, for emitting the schedule as source
(proc.emit_src).

The input is an engine's output (proc.sched): timed statements, ``Par``, and
call regions (``Region.site``). The mapping:

  - ``Assign`` -> ``StmtAssign`` (``pragmas["nonblocking"]`` for ``<=``);
  - ``If`` -> ``StmtIf``; ``Loop`` -> ``StmtWhile`` (``pre``, or forever) or
    ``StmtRepeatWhile`` (``post``: do-while); ``Break``/``Continue``;
  - ``Await(None)`` -> ``tick(1)``, the component's own edge;
    ``Await(cond)`` -> ``while (!cond) tick(1)``;
  - a call region -> the call, ``ret = recv.method(args)``; a region without
    a site -> its body;
  - ``Par`` -> ``StmtFork``.

Terms become expressions with SV's sizing in mind: every operator's operands
have the term's width, so context-determined sizing never widens them; a
slice of anything but a var is a sized cast of a shift; a signed operator's
result is made unsigned again, so it can't turn its context signed. A var that
isn't flat (a packed array of vectors) is read as ``{x}``.

Vars are named through ``names``: a var -> an expression (a field of the
object, a task local). A var it doesn't name is an error (``EmitError``).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

from zuspec.ir.core import expr as E
from zuspec.ir.core import stmt as S

from . import ir as P
from . import term as T


class EmitError(Exception):
    pass


Namer = Callable[[str], Optional[E.Expr]]   # var name -> its expression


def tick(n: int = 1) -> S.Stmt:
    return S.StmtExpr(expr=E.ExprCall(func=E.ExprAttribute(value=E.TypeExprRefSelf(),
                                                           attr="tick"),
                                      args=[E.ExprConstant(value=n)]))


class ToCore:
    """``names``: var name -> its expression; ``flat``: whether a var's bits
    can be part-selected by position (not a packed array of vectors)."""
    def __init__(self, names: Namer, flat: Optional[Callable[[str], bool]] = None):
        self.names = names
        self.flat = flat or (lambda name: True)

    # ================================================================ stmts
    def stmts(self, stmts: List[P.Stmt]) -> List[S.Stmt]:
        out: List[S.Stmt] = []
        for s in stmts:
            out.extend(self.stmt(s))
        return out

    def stmt(self, s: P.Stmt) -> List[S.Stmt]:
        if isinstance(s, P.Assign):
            st = S.StmtAssign(targets=[self.var(s.var.name)], value=self.term(s.value))
            if s.nb:
                st.pragmas["nonblocking"] = True
            return [st]
        if isinstance(s, P.If):
            return [S.StmtIf(test=self.cond(s.cond), body=self.stmts(s.then),
                             orelse=self.stmts(s.orelse))]
        if isinstance(s, P.Loop):
            if s.trip is not None:
                raise EmitError("a kept loop reached the emitter (the engine places loops)")
            body = self.stmts(s.body)
            if s.pre is not None and s.post is not None:
                body.append(S.StmtIf(test=self._not(self.cond(s.post)), body=[S.StmtBreak()]))
            if s.pre is not None:
                return [S.StmtWhile(test=self.cond(s.pre), body=body)]
            if s.post is not None:
                return [S.StmtRepeatWhile(condition=self.cond(s.post), body=body)]
            return [S.StmtWhile(test=E.ExprConstant(value=1), body=body)]
        if isinstance(s, P.Break):
            return [S.StmtBreak()]
        if isinstance(s, P.Continue):
            return [S.StmtContinue()]
        if isinstance(s, P.Await):
            if s.cond is None:
                return [tick(1)]
            return [S.StmtWhile(test=self._not(self.cond(s.cond)), body=[tick(1)])]
        if isinstance(s, P.Region):
            if s.site is None:
                return self.stmts(s.body)
            return [self.call(s.site)]
        if isinstance(s, P.Par):
            return [S.StmtFork(branches=[self.stmts(b) for b in s.branches], join=s.kind)]
        if isinstance(s, P.Lock):
            raise EmitError(f"a lock on {s.res} reached the emitter (the engine erases "
                            "or realizes locks)")
        raise EmitError(f"unsupported statement {type(s).__name__}")

    def call(self, c: P.CallSite) -> S.Stmt:
        if c.recv is None:
            raise EmitError(f"call to {c.method}: its receiver has no path from the object")
        func: E.Expr = E.TypeExprRefSelf()
        for part in c.recv.split(".") if c.recv else []:
            func = E.ExprAttribute(value=func, attr=part)
        func = E.ExprAttribute(value=func, attr=c.method)
        args: List[E.Expr] = []
        for a, d in zip(c.args, c.dirs):
            if a is None:
                args.append(E.ExprRefUnresolved(name=""))
            elif d == "in":
                args.append(self.term(a))
            else:
                args.append(self.var(a.name))
        while args and isinstance(args[-1], E.ExprRefUnresolved) and not args[-1].name:
            args.pop()                     # trailing defaulted arguments
        call = E.ExprCall(func=func, args=args)
        if c.ret is not None:
            return S.StmtAssign(targets=[self.var(c.ret.name)], value=call)
        return S.StmtExpr(expr=call)

    # ================================================================ terms
    def var(self, name: str) -> E.Expr:
        x = self.names(name)
        if x is None:
            raise EmitError(f"{name}: no name for it in the emitted source (not a field of "
                            "the process's object or a local)")
        return x

    def cond(self, t: T.Term) -> E.Expr:
        if t.w != 1:
            t = T.redor(t)
        return self.term(t)

    def _not(self, x: E.Expr) -> E.Expr:
        return E.ExprUnary(op=E.UnaryOp.Not, operand=x)

    def term(self, t: T.Term) -> E.Expr:
        op = t.op
        if op == "const":
            return E.ExprConstant(value=t.val, width=t.w)
        if op == "var":
            if not self.flat(t.name):
                # a packed array of vectors: {x} is its bits as one vector
                # (Verilator sizes `32'(x >> n)` wrongly on the array itself)
                return E.ExprConcat(values=[self.var(t.name)])
            return self.var(t.name)
        if op == "slice":
            base = t.args[0]
            if base.op == "var" and (t.w == base.w or self.flat(base.name)):
                if t.w == base.w:
                    return self.var(base.name)
                hi = t.val + t.w - 1
                return E.ExprSubscript(value=self.var(base.name),
                                       slice=E.ExprSlice(lower=E.ExprConstant(value=t.val),
                                                         upper=E.ExprConstant(value=hi),
                                                         is_bit_slice=True))
            x = self.term(base)
            if t.val:
                x = E.ExprBin(lhs=x, op=E.BinOp.RShift, rhs=E.ExprConstant(value=t.val))
            return E.ExprCast(target_type=str(t.w), value=x)
        if op == "concat":
            return E.ExprConcat(values=[self.term(a) for a in t.args])
        if op == "not":
            return E.ExprUnary(op=E.UnaryOp.Invert, operand=self.term(t.args[0]))
        if op in _NARY:
            x = self.term(t.args[0])
            for a in t.args[1:]:
                x = E.ExprBin(lhs=x, op=_NARY[op], rhs=self.term(a))
            return x
        if op in _BIN:
            return E.ExprBin(lhs=self.term(t.args[0]), op=_BIN[op], rhs=self.term(t.args[1]))
        if op == "slt":
            return E.ExprBin(lhs=E.ExprSigned(value=self.term(t.args[0])), op=E.BinOp.Lt,
                             rhs=E.ExprSigned(value=self.term(t.args[1])))
        if op == "ashr":
            x = E.ExprBin(lhs=E.ExprSigned(value=self.term(t.args[0])), op=E.BinOp.ARShift,
                          rhs=self.term(t.args[1]))
            return E.ExprCall(func=E.ExprRefUnresolved(name="$unsigned"), args=[x])
        if op == "ite":
            return E.ExprIfExp(test=self.term(t.args[0]), body=self.term(t.args[1]),
                               orelse=self.term(t.args[2]))
        if op in _RED:
            return E.ExprUnary(op=_RED[op], operand=self.term(t.args[0]))
        if op in ("aread", "awrite"):
            # a word-level array access (kept for a storage binding): its
            # logic form, as the front end writes it for any other array
            return self.term(T.expand_arrays(t))
        raise EmitError(f"unsupported term operator {op}")


_NARY = {"and": E.BinOp.BitAnd, "or": E.BinOp.BitOr, "xor": E.BinOp.BitXor,
         "add": E.BinOp.Add, "mul": E.BinOp.Mult}
_BIN = {"sub": E.BinOp.Sub, "eq": E.BinOp.Eq, "ult": E.BinOp.Lt,
        "shl": E.BinOp.LShift, "lshr": E.BinOp.RShift}
_RED = {"redor": E.UnaryOp.OrReduce, "redand": E.UnaryOp.AndReduce,
        "redxor": E.UnaryOp.XorReduce}


def proc_body(p: P.Proc, names: Namer,
              flat: Optional[Callable[[str], bool]] = None) -> List[S.Stmt]:
    """``p``'s body as core statements."""
    return ToCore(names, flat).stmts(p.body)
