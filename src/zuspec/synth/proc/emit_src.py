"""Emit a schedule as source: each process of class code as the task it runs,
in a class that extends the source class and drops in for it.

The input is an engine's output (proc.sched, before ``finish``). A process
with ``Proc.task`` = ``<cls>.<task>`` on object ``Proc.obj`` becomes

    (* fw_timed *)
    class <cls>_sched extends <cls>;
        function new(<ctor args>); super.new(<names>); endfunction
        virtual task <task>();
            <locals>
            <fields the process writes> = <their values where it starts>;
            <the body: proc.to_core>
        endtask
    endclass

through Zuspec core IR (proc.to_core) and zuspec-be-sv. Each edge the
schedule has is a ``tick(1)`` (the component's own), each call region the
call the source made, each ``Par`` a fork. Fields of the object keep their
names; every other var the body names is a task local, with the prefix the
locals share dropped where that stays unique.

The process starts where it first waits, with every var at its ``init``. The
emitted task runs from its top, so it first sets the fields the process
writes to those values. It then runs the code before its first edge again;
that code must give the same state when run from there (it does when it only
sets things from fields, as a loop's head usually does). The round trip
(read the source back, lower it, compare) checks this.
"""
from __future__ import annotations

import dataclasses as dc
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from zuspec.be.sv.ir.core_to_sv import translate_stmts
from zuspec.be.sv.ir.stmt import SVVarDecl, SVStmtRaw
from zuspec.be.sv.ir.sv import SVArg, SVClass, SVFunctionDecl, SVTaskDecl
from zuspec.be.sv.ir.sv_emit import SVEmitter
from zuspec.ir.core import expr as E
from zuspec.ir.core import stmt as S

from . import ir as P
from .to_core import EmitError, ToCore


@dc.dataclass
class Ctor:
    """The source class's constructor: ``args`` as (SV type, name)."""
    args: List[Tuple[str, str]] = dc.field(default_factory=list)


def emit_class(d: P.Design, proc: str, *, ctor: Optional[Ctor] = None,
               name: Optional[str] = None, header: str = "") -> str:
    """The schedule of process ``proc`` of ``d`` as an SV class (text)."""
    p = next((x for x in d.procs if x.name == proc), None)
    if p is None:
        raise EmitError(f"no process {proc}")
    if not p.task or not p.obj:
        raise EmitError(f"{proc}: not a process of class code (no task)")
    cls, task = p.task.rsplit(".", 1)
    vars_ = {v.name: v for v in d.vars}
    fields = {v.name: v for v in d.vars if v.obj == p.obj and v.member}
    body_p = _prune(p.body, set(fields))
    used = _used(body_p)
    for n in sorted(used):
        v = vars_.get(n)
        if v is None:
            raise EmitError(f"{proc}: {n} is not a var of the design")
        if n not in fields and not _is_local(v):
            raise EmitError(f"{proc}: {n} ({v.origin}) is neither a field of {p.obj} nor "
                            "a local: the emitted source can't name it")
    locs = sorted(n for n in used if n not in fields)
    lname = _local_names(locs, {v.member for v in fields.values()})

    def names(n: str) -> Optional[E.Expr]:
        if n in fields:
            return E.ExprAttribute(value=E.TypeExprRefSelf(), attr=fields[n].member)
        if n in lname:
            return E.ExprRefLocal(name=lname[n])
        return None

    conv = ToCore(names, lambda n: fields[n].flat if n in fields else True)
    body = conv.stmts(body_p)
    pro: List[S.Stmt] = []
    for n in sorted(_written(body_p) & set(fields), key=lambda n: fields[n].member):
        v = fields[n]
        pro.append(S.StmtAssign(targets=[names(n)],
                                value=E.ExprConstant(value=v.init, width=v.w)))
    sv_body = [SVVarDecl(name=lname[n], dtype=_bits(vars_[n].w),
                         init=E.ExprConstant(value=vars_[n].init, width=vars_[n].w))
               for n in locs]
    if pro:
        sv_body.append(SVStmtRaw(text="// the state where the process starts"))
    sv_body += translate_stmts(pro + body)
    out = SVClass(name=name or f"{cls}_sched", extends_name=cls)
    if ctor is not None:
        out.functions.append(SVFunctionDecl(
            name="new", return_type="", args=[SVArg(name=a, dtype=t) for t, a in ctor.args],
            body_lines=[f"super.new({', '.join(a for _, a in ctor.args)});"]))
    out.tasks.append(SVTaskDecl(name=task, is_virtual=True, body=sv_body))
    text = SVEmitter().emit_class(out)
    return (header + "(* fw_timed *)\n" + text + "\n")


def _bits(w: int) -> str:
    return "bit" if w == 1 else f"bit [{w - 1}:0]"


def _is_local(v: P.Var) -> bool:
    return v.origin.startswith("local ") or v.origin == "temporary"


_SV_KEYWORDS = {"begin", "end", "fork", "join", "task", "function", "class", "if", "else",
                "case", "for", "while", "do", "repeat", "forever", "return", "break",
                "continue", "input", "output", "inout", "ref", "bit", "logic", "reg",
                "wire", "int", "new", "this", "super", "null", "default", "assign",
                "initial", "always", "module", "package", "import", "export", "type",
                "string", "byte", "shortint", "longint", "integer", "time", "real",
                "event", "wait", "disable", "release", "force", "and", "or", "not",
                "xor", "buf", "edge", "posedge", "negedge", "local", "static",
                "virtual", "const", "var", "void", "struct", "union", "enum", "packed",
                "signed", "unsigned", "rand", "randc", "constraint", "inside", "with",
                "dist", "solve", "before", "foreach", "unique", "priority", "tick"}


def _local_names(locs: Sequence[str], taken: Set[str]) -> Dict[str, str]:
    """Shorter names for the locals: drop the prefix (up to an ``_``) they all
    share, when every shortened name stays unique, a legal identifier, and
    clear of the fields and SV keywords."""
    if len(locs) < 2:
        return {n: n for n in locs}
    pre = locs[0]
    for n in locs[1:]:
        while not n.startswith(pre):
            pre = pre[:-1]
    pre = pre[:pre.rfind("_") + 1] if "_" in pre else ""
    short = {n: n[len(pre):] for n in locs}
    vals = list(short.values())
    ok = (pre and len(set(vals)) == len(vals) and
          all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s) and s not in taken and
              s not in _SV_KEYWORDS for s in vals))
    return short if ok else {n: n for n in locs}


def _prune(body: List[P.Stmt], keep: Set[str]) -> List[P.Stmt]:
    """``body`` without assignments to locals nothing reads (the front end
    resets a callee's locals after the call; once the call is a call, those
    locals are the callee's own). ``keep``: vars always kept (fields)."""
    while True:
        read = _read(body) | keep
        out = _drop(body, read)
        if _count(out) == _count(body):
            return out
        body = out


def _drop(stmts: List[P.Stmt], read: Set[str]) -> List[P.Stmt]:
    out: List[P.Stmt] = []
    for s in stmts:
        if isinstance(s, P.Assign) and s.var.name not in read:
            continue
        if isinstance(s, P.If):
            s = dc.replace(s, then=_drop(s.then, read), orelse=_drop(s.orelse, read))
        elif isinstance(s, P.Loop):
            s = dc.replace(s, body=_drop(s.body, read))
        elif isinstance(s, P.Region) and s.site is None:
            s = dc.replace(s, body=_drop(s.body, read))
        elif isinstance(s, P.Par):
            s = dc.replace(s, branches=[_drop(b, read) for b in s.branches])
        out.append(s)
    return out


def _count(stmts: List[P.Stmt]) -> int:
    n = 0
    for s in stmts:
        n += 1
        if isinstance(s, P.If):
            n += _count(s.then) + _count(s.orelse)
        elif isinstance(s, P.Loop):
            n += _count(s.body)
        elif isinstance(s, P.Region) and s.site is None:
            n += _count(s.body)
        elif isinstance(s, P.Par):
            n += sum(_count(b) for b in s.branches)
    return n


def _read(stmts: List[P.Stmt]) -> Set[str]:
    """Names of the vars the emitted body reads (a call region: its inputs;
    its outputs count as read, the call writes them)."""
    return _used(stmts, writes=False)


def _used(stmts: List[P.Stmt], acc: Optional[Set[str]] = None,
          writes: bool = True) -> Set[str]:
    """Names of the vars the emitted body names (a call region: its site
    only, not its inlined body)."""
    from . import term as T
    acc = set() if acc is None else acc

    def t(x):
        if x is not None:
            acc.update(l.name for l in T.leaves(x) if l.op == "var")
    for s in stmts:
        if isinstance(s, P.Assign):
            if writes:
                acc.add(s.var.name)
            t(s.value)
        elif isinstance(s, P.If):
            t(s.cond)
            _used(s.then, acc, writes)
            _used(s.orelse, acc, writes)
        elif isinstance(s, P.Loop):
            t(s.pre)
            t(s.post)
            _used(s.body, acc, writes)
        elif isinstance(s, P.Await):
            t(s.cond)
        elif isinstance(s, P.Region):
            if s.site is None:
                _used(s.body, acc, writes)
            else:
                for a in s.site.args:
                    t(a)
                if s.site.ret is not None:
                    acc.add(s.site.ret.name)
        elif isinstance(s, P.Par):
            for b in s.branches:
                _used(b, acc, writes)
    return acc


def _written(stmts: List[P.Stmt], acc: Optional[Set[str]] = None) -> Set[str]:
    """Names of the vars the emitted body writes."""
    acc = set() if acc is None else acc
    for s in stmts:
        if isinstance(s, P.Assign):
            acc.add(s.var.name)
        elif isinstance(s, P.If):
            _written(s.then, acc)
            _written(s.orelse, acc)
        elif isinstance(s, P.Loop):
            _written(s.body, acc)
        elif isinstance(s, P.Region):
            if s.site is None:
                _written(s.body, acc)
            else:
                acc.update(a.name for a, d in zip(s.site.args, s.site.dirs)
                           if a is not None and d != "in")
                if s.site.ret is not None:
                    acc.add(s.site.ret.name)
        elif isinstance(s, P.Par):
            for b in s.branches:
                _written(b, acc)
    return acc
