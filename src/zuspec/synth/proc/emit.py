"""Write a lowered :class:`~zuspec.synth.proc.lower.Netlist` as Verilog-2005.

Every operator node of the term DAG becomes one ``wire`` (shared subterms are
written once); registers are one ``always @(posedge clock)`` each with a
synchronous, active-high reset. Plain Verilog keeps the result readable by any
tool (Yosys, Verilator, iverilog) without a SystemVerilog front end.
"""
from __future__ import annotations

from typing import Dict, List, Set

from . import term as T
from .lower import Netlist


def _id(name: str) -> str:
    s = "".join(c if (c.isalnum() or c == "_") else "_" for c in name)
    if not s or s[0].isdigit():
        s = "_" + s
    return s


def _rng(w: int) -> str:
    return f"[{w - 1}:0] " if w > 1 else ""


# ---------------------------------------------------------------- memories
def mem_index(m, i: T.Term):
    """Element number *i* of memory *m* as written: (term, whether it can be
    out of range). Constant-zero high bits are dropped."""
    lw = max(1, (m.n - 1).bit_length())
    if i.w > lw:
        hi = T.slice_(i, lw, i.w - lw)
        if hi.is_const and hi.val == 0:
            i = T.slice_(i, 0, lw)
    return i, (1 << i.w) > m.n


def mem_read(m, it: str, guard: bool, iw: int) -> str:
    """The read of element *it* of memory *m* (0 out of range)."""
    rd = f"{_id(m.name)}[{it}]"
    return f"(({it} < {iw}'d{m.n}) ? {rd} : {m.ew}'h0)" if guard else rd


def mem_decl(m) -> str:
    return f"    reg {_rng(m.ew)}{_id(m.name)} [0:{m.n - 1}];    // {m.origin or 'memory'}; no reset"


def mem_lines(m, we: str, wa: str, wd: str, wa_w: int, clk: str,
              rst) -> List[str]:
    """A memory's write port and (simulation only) contents."""
    nm = _id(m.name)
    en = we if rst is None else f"!{rst} && {we}"
    if (1 << wa_w) > m.n:
        en += f" && {wa} < {wa_w}'d{m.n}"
    out = [f"    always @(posedge {clk}) if ({en}) {nm}[{wa}] <= {wd};",
           "`ifndef SYNTHESIS"]
    if m.init == 0:
        out.append(f"    initial begin : {nm}__init integer k; for (k = 0; k < {m.n}; "
                   f"k = k + 1) {nm}[k] = {m.ew}'h0; end")
    else:
        mk = (1 << m.ew) - 1
        out.append(f"    initial begin : {nm}__init")
        out += [f"        {nm}[{e}] = {m.ew}'h{(m.init >> (e * m.ew)) & mk:x};"
                for e in range(m.n)]
        out.append("    end")
    out.append("`endif")
    return out


class _Emitter:
    def __init__(self, nl: Netlist):
        self.nl = nl
        self.names: Dict[T.Term, str] = {}
        self.lines: List[str] = []
        self.n = 0
        self.known: Set[str] = set()
        self.mems = {m.name: m for m in nl.mems}

    def ref(self, t: T.Term) -> str:
        if t.op == "const":
            return f"{t.w}'h{t.val:x}"
        if t.op == "var":
            return _id(t.name)
        if t.op == "slice" and t.args[0].op == "var":
            # a slice of a signal is written in place, not as its own wire
            b = t.args[0]
            if b.w == 1:
                return _id(b.name)
            if t.w == 1:
                return f"{_id(b.name)}[{t.val}]"
            return f"{_id(b.name)}[{t.val + t.w - 1}:{t.val}]"
        nm = self.names.get(t)
        if nm is not None:
            return nm
        # children first (iterative, deep terms)
        stack = [(t, False)]
        while stack:
            x, done = stack.pop()
            if x.op in ("const", "var") or x in self.names:
                continue
            if done:
                self._emit_node(x)
            else:
                stack.append((x, True))
                for a in x.args:
                    if a.op not in ("const", "var") and a not in self.names:
                        stack.append((a, False))
        return self.names[t]

    def _emit_node(self, t: T.Term) -> None:
        op = t.op
        if op == "aread":
            m = self.mems.get(t.args[0].name) if t.args[0].op == "var" else None
            if m is None:
                raise ValueError(f"aread on {T.to_str(t.args[0], 2)}, which is not a memory")
            i, guard = mem_index(m, t.args[1])
            self._wire(t, mem_read(m, self.ref(i), guard, i.w))
            return
        a = [self.ref(x) for x in t.args]
        if op == "slice":
            base = t.args[0]
            if base.op == "const":
                expr = f"{t.w}'h{(base.val >> t.val) & ((1 << t.w) - 1):x}"
            elif base.w == 1:
                expr = a[0]
            elif t.w == 1:
                expr = f"{a[0]}[{t.val}]"
            else:
                expr = f"{a[0]}[{t.val + t.w - 1}:{t.val}]"
        elif op == "concat":
            expr = "{" + ", ".join(a) + "}"
        elif op == "not":
            expr = f"~{a[0]}"
        elif op in ("and", "or", "xor"):
            expr = f" {dict(zip(('and', 'or', 'xor'), '&|^'))[op]} ".join(a)
        elif op == "add":
            expr = f"{a[0]} + {a[1]}"
        elif op == "sub":
            expr = f"{a[0]} - {a[1]}"
        elif op == "mul":
            expr = f"{a[0]} * {a[1]}"
        elif op == "eq":
            expr = f"{a[0]} == {a[1]}"
        elif op == "ult":
            expr = f"{a[0]} < {a[1]}"
        elif op == "slt":
            expr = f"$signed({a[0]}) < $signed({a[1]})"
        elif op == "ite":
            expr = f"{a[0]} ? {a[1]} : {a[2]}"
        elif op == "shl":
            expr = f"{a[0]} << {a[1]}"
        elif op == "lshr":
            expr = f"{a[0]} >> {a[1]}"
        elif op == "ashr":
            expr = f"$signed({a[0]}) >>> {a[1]}"
        elif op == "redor":
            expr = f"|{a[0]}"
        elif op == "redand":
            expr = f"&{a[0]}"
        elif op == "redxor":
            expr = f"^{a[0]}"
        else:
            raise ValueError(op)
        self._wire(t, expr)

    def _wire(self, t: T.Term, expr: str) -> None:
        self.n += 1
        nm = f"_t{self.n}"
        self.names[t] = nm
        self.lines.append(f"    wire {_rng(t.w)}{nm} = {expr};")


def emit_verilog(nl: Netlist) -> str:
    e = _Emitter(nl)
    out: List[str] = []
    ports = [_id(n) for n, _ in nl.inputs] + [_id(n) for n, _ in nl.outputs]
    out.append(f"// Generated by zuspec.synth.proc from the process lowering of {nl.name}.")
    for r in nl.report:
        out.append(f"//   {r}")
    out.append(f"module {_id(nl.name)} (")
    out.append(",\n".join(f"    {p}" for p in ports))
    out.append(");")
    for n, w in nl.inputs:
        out.append(f"    input  wire {_rng(w)}{_id(n)};")
    for n, t in nl.outputs:
        out.append(f"    output wire {_rng(t.w)}{_id(n)};")
    for r in nl.regs:
        # a process state register keeps the encoding the lowering chose
        attr = '(* fsm_encoding = "none" *) ' if r.origin.startswith("state of ") else ""
        out.append(f"    {attr}reg {_rng(r.w)}{_id(r.name)};    // {r.origin}")
    out.extend(mem_decl(m) for m in nl.mems)
    ports_set = {n for n, _ in nl.inputs} | {n for n, _ in nl.outputs}
    regs_set = {r.name for r in nl.regs}
    for n, t in nl.wires:
        if n in ports_set or n in regs_set:
            continue
        out.append(f"    wire {_rng(t.w)}{_id(n)};")
    for n, w in nl.nets:
        if n in ports_set or n in regs_set:
            continue
        out.append(f"    wire {_rng(w)}{_id(n)};")
    body: List[str] = []
    for n, t in nl.wires:
        body.append(f"    assign {_id(n)} = {e.ref(t)};")
    for n, t in nl.outputs:
        if t.op == "var" and _id(t.name) == _id(n):
            continue
        body.append(f"    assign {_id(n)} = {e.ref(t)};")
    rst = _id(nl.reset) if nl.reset else None
    clk = _id(nl.clock)
    inits: List[str] = []
    for r in nl.regs:
        nxt = e.ref(r.next)
        init = f"{r.w}'h{r.init:x}"
        if rst:
            body.append(f"    always @(posedge {clk}) {_id(r.name)} <= {rst} ? {init} : {nxt};")
            inits.append(f"    initial {_id(r.name)} = {init};")
        else:
            body.append(f"    always @(posedge {clk}) {_id(r.name)} <= {nxt};")
            body.append(f"    initial {_id(r.name)} = {init};")
    if inits:
        # with a reset the initial value only helps simulation before the
        # first reset; synthesis does not get it, so a state register stays
        # an FSM candidate (Yosys skips registers with an initial value)
        body.append("`ifndef SYNTHESIS")
        body.extend(inits)
        body.append("`endif")
    wires = dict(nl.wires)
    for m in nl.mems:
        body += mem_lines(m, _id(m.we), _id(m.wa), _id(m.wd), wires[m.wa].w, clk, rst)
    for inst in nl.instances:
        params = ""
        if inst.params:
            params = " #(" + ", ".join(f".{k}({v})" for k, v in inst.params.items()) + ")"
        conns = []
        for c in inst.conns:
            if c.var is not None:
                conns.append(f".{c.port}({_id(c.var.name)})")
            elif c.term is not None:
                conns.append(f".{c.port}({e.ref(c.term)})")
            else:
                conns.append(f".{c.port}()")
        body.append(f"    {inst.module}{params} {_id(inst.name)} (" + ", ".join(conns) + ");")
    out.extend(e.lines)
    out.extend(body)
    out.append("endmodule")
    return "\n".join(out) + "\n"
