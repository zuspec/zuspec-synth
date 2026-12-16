"""Name synthesis/STA registers in G-form terms (module instance, process, channel, state).

Works on text only: the emitted SV of a G-form design (fw-hdl-fe-sv ``from_core`` emit, one dir per
engine), the flattened gate netlist yosys writes, and an OpenSTA ``report_checks`` report.

Emit naming this relies on (from_core): every register of a generated module is ``<proc>_<x>``
(``<proc>`` = the process, ``run`` for a ``run()`` loop):

- ``<proc>__state``         the process's loop state (1 bit for a single-state loop: "started").
- ``<proc>_<port>_m<k>``    slot ``k`` of the FIFO on non-blocking port ``<port>``; its bits are
                            the port's struct type (``<port>_data``), MSB first.
- ``<proc>_<port>_rp/_wp``  that FIFO's read / write pointer.
- ``<proc>_<var>``          state variable ``<var>`` of the G-form module (kept across cycles).

What synthesis does to these names (yosys ``synth -flatten``): hierarchy becomes a dotted prefix
(``axi_dma_wr_inst.u_eng.u.e.run_addr``), bit selects stay (``[11]``), flops are renamed to
``_<n>_`` cells (map back through their Q net: :func:`flop_q_map`), and identical flops are merged
(``opt_merge``: one survivor keeps its name; :func:`no_flop` lists the registers that lost theirs).

Entry points (stable, also for Track B): :func:`load_emit`, :func:`flop_q_map`, :func:`gname`,
:func:`name_paths`, :func:`no_flop`.
"""
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_MOD = re.compile(r"^\s*module\s+(\w+)\s*(?:import\s+[\w:*,\s]+;\s*)*(?:#\s*\((?:[^()]|\([^()]*\))*\)\s*)?\((.*?)\);", re.S | re.M)
_PORT = re.compile(r"(input|output)\s+(?:logic|(?:\w+::)?(\w+))\s*(?:\[[^\]]*\])?\s*(\w+)")
_INST = re.compile(r"^\s*(\w+)\s*(?:#\s*\((?:[^()]|\([^()]*\))*\))?\s*(\w+)\s*\((.*?)\);", re.S | re.M)
_CONN = re.compile(r"\.(\w+)\s*\(\s*([\w.]*)\s*\)")
_REG = re.compile(r"^\s*(\w+)\s*<=", re.M)
_STRUCT = re.compile(r"typedef\s+struct\s+packed\s*\{(.*?)\}\s*(\w+)\s*;", re.S)
_FIELD = re.compile(r"(?:bit|logic)\s*(?:\[(\d+):(\d+)\])?\s*(\w+)\s*;")
_KW = {"module", "if", "else", "begin", "end", "always_ff", "always_comb", "assign", "case", "for"}


@dataclass
class Module:
    name: str
    ports: Dict[str, Optional[str]] = field(default_factory=dict)   # port -> struct type (None: logic)
    regs: List[str] = field(default_factory=list)                     # registers (LHS of <=)
    insts: Dict[str, Tuple[str, Dict[str, str]]] = field(default_factory=dict)  # inst -> (module, {port: net})


def parse_structs(text: str) -> Dict[str, List[Tuple[str, int]]]:
    """``typedef struct packed`` -> {type: [(field, width)]}, MSB first."""
    out = {}
    for body, name in _STRUCT.findall(text):
        out[name] = [(f, int(h) - int(l) + 1 if h else 1) for h, l, f in _FIELD.findall(body)]
    return out


def parse_modules(text: str) -> Dict[str, Module]:
    mods = {}
    starts = [m.start() for m in re.finditer(r"^\s*module\b", text, re.M)] + [len(text)]
    for a, b in zip(starts, starts[1:]):
        chunk = text[a:b]
        m = _MOD.search(chunk)
        if not m:
            continue
        mod = Module(m.group(1))
        for _, typ, p in _PORT.findall(m.group(2)):
            mod.ports[p] = typ or None
        body = chunk[m.end():]
        seen = set()
        for r in _REG.findall(body):
            if r not in seen:
                seen.add(r); mod.regs.append(r)
        for im in _INST.finditer(body):
            if im.group(1) in _KW or im.group(2) in _KW or "." not in im.group(3):
                continue
            mod.insts[im.group(2)] = (im.group(1), dict(_CONN.findall(im.group(3))))
        mods[mod.name] = mod
    return mods


def load_emit(*dirs: str) -> Tuple[Dict[str, Module], Dict[str, List[Tuple[str, int]]]]:
    """All modules and packed structs of the ``.sv``/``.v`` files in ``dirs``."""
    mods, structs = {}, {}
    for d in dirs:
        for f in sorted(os.listdir(d)):
            if f.endswith((".sv", ".v")):
                t = open(os.path.join(d, f)).read()
                mods.update(parse_modules(t)); structs.update(parse_structs(t))
    return mods, structs


def flop_q_map(netlist: str, ff_cell: str = r"\w*df\w*") -> Dict[str, str]:
    """Gate netlist -> {flop cell: Q net} (``\\a.b.c [3]`` -> ``a.b.c[3]``)."""
    out = {}
    for m in re.finditer(r"^\s*(" + ff_cell + r")\s+(\S+)\s*\((.*?)\);", netlist, re.S | re.M):
        q = re.search(r"\.QN?\(\s*\\?([^ )\[]+)\s*(\[\d+\])?", m.group(3))
        if q:
            out[m.group(2)] = q.group(1) + (q.group(2) or "")
    return out


@dataclass
class GName:
    net: str                 # synthesized Q net (or register name)
    inst: str = ""           # hierarchical instance path (synthesis prefix)
    module: str = ""         # emitted module of the leaf instance
    proc: str = ""
    kind: str = "?"          # loop-state | slot | rp | wp | state | ?
    name: str = ""           # state var, or port for slot/rp/wp
    channel: str = ""        # G-form channel of the port (net in the parent), if known
    slot: Optional[int] = None
    bit: Optional[int] = None
    field: str = ""          # struct field of a slot bit

    def __str__(self):
        leaf = self.inst.rsplit(".", 1)[-1] if self.inst else "?"
        where = "%s(%s).%s" % (leaf, self.module or "?", self.proc or "?")
        b = "" if self.bit is None else "[%d]" % self.bit
        if self.kind == "loop-state":
            return "%s loop state" % where
        if self.kind == "slot":
            ch = " ch %s" % self.channel if self.channel else ""
            return "%s port %s%s slot %d%s%s" % (where, self.name, ch, self.slot, b,
                                                 " .%s" % self.field if self.field else "")
        if self.kind in ("rp", "wp"):
            return "%s port %s FIFO %s" % (where, self.name, self.kind)
        if self.kind == "state":
            return "%s state %s%s" % (where, self.name, b)
        return self.net


def _field_of(bit: int, fields: List[Tuple[str, int]]) -> str:
    hi = sum(w for _, w in fields) - 1
    for f, w in fields:
        if hi - w < bit <= hi:
            return "%s[%d]" % (f, bit - (hi - w + 1)) if w > 1 else f
        hi -= w
    return ""


def gname(net: str, mods: Dict[str, Module], structs: Dict[str, List[Tuple[str, int]]],
          roots: Dict[str, str]) -> GName:
    """Name one register net. ``roots``: {synthesis hierarchy prefix: emitted top module},
    e.g. ``{"axi_dma_wr_inst.u_eng": "wr_eng_top"}``; instances below are followed through the emit."""
    g = GName(net)
    m = re.match(r"^(.*?)(?:\[(\d+)\])?$", net.replace("\\", "").replace(" ", ""))
    path, g.bit = m.group(1), (int(m.group(2)) if m.group(2) else None)
    root = max((r for r in roots if path.startswith(r + ".")), key=len, default=None)
    if root is None:
        return g
    comps = path[len(root) + 1:].split(".")
    mod, parent, inst = roots[root], None, root
    for c in comps[:-1]:
        if mod not in mods or c not in mods[mod].insts:
            return g
        parent, (mod, conns) = mods[mod], mods[mod].insts[c]
        inst += "." + c
    g.inst, g.module, reg = inst, mod, comps[-1]
    md = mods.get(mod)
    pm = re.match(r"^([A-Za-z0-9]+)_(.*)$", reg)
    if not md or not pm:
        return g
    g.proc, rest = pm.group(1), pm.group(2)
    ports = {p[:-5] for p in md.ports if p.endswith("_data")}
    if rest == "_state":
        g.kind = "loop-state"; return g
    sm = re.match(r"^(\w+)_(m(\d+)|rp|wp)$", rest)
    if sm and sm.group(1) in ports:
        g.name = sm.group(1)
        if parent is not None:
            g.channel = conns.get(g.name + "_data", "")
        if sm.group(3) is not None:
            g.kind, g.slot = "slot", int(sm.group(3))
            typ = md.ports.get(g.name + "_data")
            if g.bit is not None and typ in structs:
                g.field = _field_of(g.bit, structs[typ])
        else:
            g.kind = sm.group(2)
        return g
    g.kind, g.name = "state", rest
    return g


def gform_channels(text: str) -> Dict[Tuple[str, str], str]:
    """G-form top source -> {(instance, port): channel} from ``inst (.port(chan), ...)``."""
    out = {}
    for md in parse_modules(text).values():
        for inst, (_, conns) in md.insts.items():
            for p, n in conns.items():
                out[(inst, p)] = n
    return out


def name_paths(paths: List[dict], cells: Dict[str, str], mods, structs, roots) -> List[dict]:
    """Add ``start_g``/``end_g`` (:class:`GName`) to parsed STA paths (cells: :func:`flop_q_map`)."""
    out = []
    for p in paths:
        q = dict(p)
        for k in ("start", "end"):
            c = p[k].split("/")[0]
            q[k + "_net"] = cells.get(c, c)
            q[k + "_g"] = gname(q[k + "_net"], mods, structs, roots)
        out.append(q)
    return out


def no_flop(cells: Dict[str, str], mods, roots) -> List[str]:
    """Emitted registers (``<inst path>.<reg>``) that no flop's Q net carries: merged with an
    identical flop (yosys opt_merge), constant, or unused (removed)."""
    have = {re.sub(r"\[\d+\]$", "", n) for n in cells.values()}
    out = []

    def walk(prefix, mod):
        md = mods.get(mod)
        if md is None:
            return
        for r in md.regs:
            if prefix + "." + r not in have:
                out.append(prefix + "." + r)
        for i, (m, _) in md.insts.items():
            walk(prefix + "." + i, m)
    for r, m in roots.items():
        walk(r, m)
    return out


_TOK = re.compile(r"\bbegin\b(?:\s*:\s*(\w+))?|\bend\b|(\w+)\s*(?:\[[^\]]*\])?\s*<=|(\w+)\s*\.\s*(load|put|push|pop|get)\s*\(")


def gform_actions(text: str) -> Dict[str, List[str]]:
    """G-form module source -> {state var or port: [named blocks (actions) that write it]}.
    A state var is written by ``var <= ..``; a port by ``port.load/put/push(..)`` (``pop``/``get``
    count as the action reading it, keyed ``port.pop``). Unnamed blocks inherit the enclosing name."""
    out: Dict[str, List[str]] = {}
    stack: List[Optional[str]] = []
    for m in _TOK.finditer(re.sub(r"//[^\n]*", "", text)):
        s = m.group(0)
        if s.startswith("begin"):
            stack.append(m.group(1) or (stack[-1] if stack else None))
        elif s == "end":
            if stack:
                stack.pop()
        else:
            key = m.group(2) or (m.group(3) + (".pop" if m.group(4) in ("pop", "get") else ""))
            lab = stack[-1] if stack else None
            if lab and lab not in out.setdefault(key, []):
                out[key].append(lab)
    return out
