"""Perturbed copies of an explorer design, for noise measurement.

A perturbation must not change what the design does, only how the tools see
it. Given ``<flow>/designs/<d>/`` and a seed N (N >= 1), write
``<flow>/designs/<d>__p<N>/`` with:

- comments removed;
- internal names (reg/wire/integer/genvar/localparam/function/instance
  names) renamed to seeded random names; ports are kept;
- every module renamed ``<name>__p<N>`` (the top becomes the copy's name, as
  the rung flow requires: top module = design directory name);
- module order shuffled, and each run of adjacent independent items
  (``assign ...;`` and ``always ... begin ... end``) shuffled;
- constraint jitter: ``clk_io_pct`` in ``constraint.sdc`` scaled by a seeded
  factor in [1-j, 1+j]; and a seeded clock-period factor in the same range,
  written to ``perturb.json`` for the caller to apply to the period it
  evaluates at (the period is a flow parameter, not part of the copy);
- ``tb/`` copied with the module names mapped, so ``tb/run.sh`` still works.

``perturb.json`` records the seed, the base design, the factors and the
name maps. The parser is a token scanner for the plain Verilog-2005 subset
the explorer designs use; it refuses (ValueError) what it does not handle
(compiler directives, escaped identifiers). The line-scoped directives
`resetall, `timescale and `default_nettype are kept verbatim, like comments.

CLI: python -m zuspec.synth.explore.perturb --flow DIR --design D --seed N [N ...]
"""
import argparse
import json
import os
import random
import re
import shutil
from typing import Dict, List, Set, Tuple

_TOK = re.compile(r"""
   (?P<ws>\s+)
 | (?P<lc>//[^\n]*|`(?:resetall|timescale|default_nettype)\b[^\n]*)
 | (?P<bc>/\*.*?\*/)
 | (?P<str>"(?:\\.|[^"\\])*")
 | (?P<num>(?:\d[\d_]*)?\s*'[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ_?]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)
 | (?P<sys>\$[A-Za-z_][A-Za-z0-9_$]*)
 | (?P<dir>`[A-Za-z_]\w*)
 | (?P<esc>\\\S+)
 | (?P<id>[A-Za-z_][A-Za-z0-9_$]*)
 | (?P<op><<<|>>>|<<|>>|<=|>=|==|!=|&&|\|\||\*\*|[^\s])
""", re.S | re.X)

_DECL = {"reg", "wire", "integer", "genvar", "localparam", "logic"}
_PORT = {"input", "output", "inout"}
_SKIP = {"signed", "unsigned", "automatic"}
_OPEN = {"begin": "end", "case": "endcase", "casez": "endcase", "casex": "endcase",
         "function": "endfunction", "task": "endtask", "generate": "endgenerate",
         "fork": "join"}
_CLOSE = set(_OPEN.values())
_BR = {"(": ")", "[": "]", "{": "}"}


def tokenize(text: str) -> List[Tuple[str, str]]:
    out, pos = [], 0
    while pos < len(text):
        m = _TOK.match(text, pos)
        if m is None:
            raise ValueError("cannot tokenize at %r" % text[pos:pos + 20])
        kind = m.lastgroup
        if kind in ("dir", "esc"):
            raise ValueError("perturb: unsupported %r" % m.group())
        out.append((kind, m.group()))
        pos = m.end()
    return out


def _sig(toks, i):
    """Index of the next significant token at or after i."""
    while i < len(toks) and toks[i][0] == "ws":
        i += 1
    return i


def _skip_bracket(toks, i):
    """toks[i] opens a bracket; return the index after its match."""
    stack = []
    while i < len(toks):
        v = toks[i][1]
        if toks[i][0] == "op" and v in _BR:
            stack.append(_BR[v])
        elif toks[i][0] == "op" and stack and v == stack[-1]:
            stack.pop()
            if not stack:
                return i + 1
        i += 1
    raise ValueError("unbalanced bracket")


def _modules(toks) -> List[Tuple[int, int, str]]:
    """(start, end-exclusive, name) of each module, end after 'endmodule'."""
    mods, i = [], 0
    while i < len(toks):
        if toks[i] == ("id", "module"):
            j = _sig(toks, i + 1)
            name = toks[j][1]
            k = j
            while toks[k] != ("id", "endmodule"):
                k += 1
            mods.append((i, k + 1, name))
            i = k + 1
        else:
            i += 1
    return mods


def _declared(toks, lo, hi, modnames: Set[str]) -> Tuple[List[str], Set[str]]:
    """Names declared in toks[lo:hi] (one module) to rename, and its ports."""
    names: List[str] = []
    ports: Set[str] = set()

    def read_list(i, into):
        # after a declaration keyword: [signed] [range] name [dims] [= expr] {, name ...}
        while True:
            i = _sig(toks, i)
            while toks[i][0] == "id" and toks[i][1] in _SKIP | _DECL:
                i = _sig(toks, i + 1)
            if toks[i] == ("op", "["):
                i = _sig(toks, _skip_bracket(toks, i))
            if toks[i][0] != "id" or toks[i][1] in _PORT:
                return i
            into.append(toks[i][1])
            i = _sig(toks, i + 1)
            while toks[i] == ("op", "["):
                i = _sig(toks, _skip_bracket(toks, i))
            if toks[i] == ("op", "="):
                depth = 0
                while True:
                    i += 1
                    v = toks[i][1] if toks[i][0] == "op" else None
                    if v in _BR:
                        depth += 1
                    elif v in (")", "]", "}"):
                        if depth == 0:
                            return i
                        depth -= 1
                    elif v in (",", ";") and depth == 0:
                        break
            if toks[i] != ("op", ","):
                return i
            i += 1

    i = lo
    while i < hi:
        t = toks[i]
        prev = toks[_prev_sig(toks, i)] if i > lo else ("", "")
        if t[0] == "id" and t[1] in _PORT:
            plist: List[str] = []
            i = read_list(i + 1, plist)
            ports.update(plist)
            continue
        if t[0] == "id" and t[1] in _DECL:
            i = read_list(i + 1, names)
            continue
        if t[0] == "id" and t[1] in ("function", "task"):
            j = _sig(toks, i + 1)
            while toks[j][1] in _SKIP or toks[j][1] in ("reg", "integer"):
                j = _sig(toks, j + 1)
            if toks[j] == ("op", "["):
                j = _sig(toks, _skip_bracket(toks, j))
            names.append(toks[j][1])
            i = j + 1
            continue
        if t[0] == "id" and t[1] in modnames and prev[1] not in ("module",):
            # instance: Mod [#(...)] inst (
            j = _sig(toks, i + 1)
            if toks[j] == ("op", "#"):
                j = _sig(toks, _skip_bracket(toks, _sig(toks, j + 1)))
            if toks[j][0] == "id":
                names.append(toks[j][1])
                i = j + 1
                continue
        i += 1
    seen, uniq = set(), []
    for n in names:
        if n not in seen and n not in ports and n not in modnames:
            seen.add(n)
            uniq.append(n)
    return uniq, ports


def _prev_sig(toks, i):
    i -= 1
    while i > 0 and toks[i][0] == "ws":
        i -= 1
    return i


def _items(toks, lo, hi):
    """Split a module body toks[lo:hi] into items: (start, end, permutable).
    Leading whitespace belongs to the item."""
    items, i = [], lo
    while i < hi:
        start = i
        i = _sig(toks, i)
        if i >= hi:
            items.append((start, hi, False))
            break
        first = toks[i][1]
        perm = False
        if first == "always":
            j = _sig(toks, i + 1)
            if toks[j] == ("op", "@"):
                j = _sig(toks, j + 1)
                j = _sig(toks, _skip_bracket(toks, j) if toks[j] == ("op", "(") else j + 1)
                perm = toks[j] == ("id", "begin")
        elif first == "assign":
            perm = True
        # scan to the item end
        depth, j = 0, i
        while j < hi:
            k, v = toks[j]
            if k == "op" and v in _BR:
                j = _skip_bracket(toks, j)
                continue
            if k == "id" and v in _OPEN:
                depth += 1
            elif k == "id" and v in _CLOSE:
                depth -= 1
                if depth == 0:
                    n = _sig(toks, j + 1)
                    if n >= hi or toks[n][1] != "else":
                        j += 1
                        break
            elif k == "op" and v == ";" and depth == 0:
                j += 1
                break
            j += 1
        items.append((start, j, perm))
        i = j
    return items


def perturb_text(text: str, rng: random.Random, suffix: str,
                 rename: bool = True, reorder: bool = True,
                 other_mods: Set[str] = frozenset()
                 ) -> Tuple[str, Dict[str, str], Dict[str, Dict[str, str]]]:
    """Return (new text, module-name map, {module: internal-name map}).

    ``other_mods``: modules defined in the design's other files; references
    to them are renamed too (the returned map holds only this file's)."""
    toks = [t for t in tokenize(text) if t[0] not in ("lc", "bc")]
    mods = _modules(toks)
    own = {m[2] for m in mods}
    modnames = own | set(other_mods)
    modmap = {m: m + suffix for m in modnames}
    used = {t[1] for t in toks if t[0] == "id"}
    pieces = []
    namemaps: Dict[str, Dict[str, str]] = {}
    for lo, hi, name in mods:
        names, _ports = _declared(toks, lo, hi, modnames)
        nm: Dict[str, str] = {}
        if rename:
            for n in names:
                while True:
                    new = "n" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789")
                                        for _ in range(7))
                    if new not in used:
                        break
                used.add(new)
                nm[n] = new
        namemaps[name] = nm
        out = []
        for i in range(lo, hi):
            k, v = toks[i]
            if k == "id":
                after_dot = i > 0 and toks[_prev_sig(toks, i)] == ("op", ".")
                if v in modmap:
                    v = modmap[v]
                elif v in nm and not after_dot:
                    v = nm[v]
            out.append((k, v))
        # reorder runs of permutable items inside the module body
        if reorder:
            semi = next(i for i, t in enumerate(out) if t == ("op", ";"))
            end = len(out) - 1  # 'endmodule'
            items = _items(out, semi + 1, end)
            body: List[List[Tuple[str, str]]] = []
            run: List[List[Tuple[str, str]]] = []
            for s, e, p in items:
                seg = out[s:e]
                if p:
                    run.append(seg)
                    continue
                rng.shuffle(run)
                body.extend(run)
                run = []
                body.append(seg)
            rng.shuffle(run)
            body.extend(run)
            out = out[:semi + 1] + [t for seg in body for t in seg] + out[end:]
        pieces.append("".join(v for _, v in out))
    if reorder:
        rng.shuffle(pieces)
    pre = "".join(v for _, v in toks[:mods[0][0]]) if mods else ""
    return (pre + "\n\n".join(pieces) + "\n",
            {m: modmap[m] for m in own}, namemaps)


def _jitter_sdc(sdc: str, design: str, new: str, factor: float) -> str:
    sdc = re.sub(r"(current_design\s+)%s\b" % re.escape(design), r"\g<1>" + new, sdc)

    def sub(m):
        return "%s%.4f" % (m.group(1), float(m.group(2)) * factor)
    return re.sub(r"(set\s+clk_io_pct\s+)([0-9.]+)", sub, sdc)


def perturb(flow_dir: str, design: str, seed: int, jitter: float = 0.05,
            rename: bool = True, reorder: bool = True, force: bool = False) -> str:
    """Write designs/<design>__p<seed>/ and return its name."""
    if seed < 1:
        raise ValueError("seed must be >= 1 (0 is the unperturbed design)")
    if "__p" in design:
        raise ValueError("%s is already a perturbed copy" % design)
    src = os.path.join(flow_dir, "designs", design)
    suffix = "__p%d" % seed
    new = design + suffix
    dst = os.path.join(flow_dir, "designs", new)
    if os.path.exists(dst):
        if not force:
            raise FileExistsError(dst)
        shutil.rmtree(dst)
    rng = random.Random("%s:%d" % (design, seed))
    io_f = 1.0 + rng.uniform(-jitter, jitter)
    period_f = 1.0 + rng.uniform(-jitter, jitter)
    os.makedirs(dst)
    vfiles = sorted(n for n in os.listdir(src) if n.endswith((".v", ".sv")))
    modmap: Dict[str, str] = {}
    namemaps: Dict[str, Dict[str, str]] = {}
    allmods: Set[str] = set()
    for n in vfiles:
        with open(os.path.join(src, n)) as f:
            allmods |= {m[2] for m in _modules(
                [t for t in tokenize(f.read()) if t[0] not in ("lc", "bc")])}
    for n in vfiles:
        with open(os.path.join(src, n)) as f:
            text, mm, nms = perturb_text(f.read(), rng, suffix, rename, reorder,
                                         allmods)
        modmap.update(mm)
        namemaps.update(nms)
        base, ext = os.path.splitext(n)
        out = (new + ext) if base == design else n
        with open(os.path.join(dst, out), "w") as f:
            f.write(text)
    if design not in modmap:
        raise ValueError("no module %s in %s" % (design, src))
    with open(os.path.join(src, "constraint.sdc")) as f:
        sdc = _jitter_sdc(f.read(), design, new, io_f)
    with open(os.path.join(dst, "constraint.sdc"), "w") as f:
        f.write(sdc)
    tb = os.path.join(src, "tb")
    if os.path.isdir(tb):
        shutil.copytree(tb, os.path.join(dst, "tb"))
        for n in os.listdir(os.path.join(dst, "tb")):
            p = os.path.join(dst, "tb", n)
            if n.endswith((".v", ".sv")):
                with open(p) as f:
                    t = f.read()
                for old, nn in modmap.items():
                    t = re.sub(r"\b%s\b" % re.escape(old), nn, t)
                with open(p, "w") as f:
                    f.write(t)
    vj = os.path.join(src, "variant.json")
    if os.path.isfile(vj):
        shutil.copy(vj, os.path.join(dst, "variant.json"))
    with open(os.path.join(dst, "perturb.json"), "w") as f:
        json.dump({"base": design, "seed": seed, "jitter": jitter,
                   "clk_io_pct_factor": io_f, "period_factor": period_f,
                   "rename": rename, "reorder": reorder,
                   "modules": modmap, "names": namemaps}, f, indent=1)
    return new


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m zuspec.synth.explore.perturb")
    ap.add_argument("--flow", required=True, help="rung flow dir (designs/)")
    ap.add_argument("--design", required=True)
    ap.add_argument("--seed", type=int, nargs="+", required=True)
    ap.add_argument("--jitter", type=float, default=0.05,
                    help="relative constraint jitter (default 0.05)")
    ap.add_argument("--no-rename", action="store_true")
    ap.add_argument("--no-reorder", action="store_true")
    ap.add_argument("-f", "--force", action="store_true", help="replace an existing copy")
    a = ap.parse_args(argv)
    for s in a.seed:
        n = perturb(a.flow, a.design, s, a.jitter, not a.no_rename,
                    not a.no_reorder, a.force)
        with open(os.path.join(a.flow, "designs", n, "perturb.json")) as f:
            pj = json.load(f)
        print("%s period_factor=%.4f clk_io_pct_factor=%.4f"
              % (n, pj["period_factor"], pj["clk_io_pct_factor"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
