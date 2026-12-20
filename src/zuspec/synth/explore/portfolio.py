"""Structural variants of a design, generated from its IR (fw-hdl-gpform batch 19.2).

A variant is a named list of descriptor option strings -- the same strings the design descriptors already take
(``split:<inst>[:<spec>]``, ``fix:<id>``, ``pre:<inst>.<action>``, ``depth:<module>.<port>=<n>``) -- so the
option loop runs a variant by prefixing its options; there is no separate emit path.

Detectors (each design-agnostic; each returns [] where it does not apply):

- D1 split   (passes.split): an engine whose actions fall into > 1 independent streams -> ``split:<inst>``;
  else one whose streams only share state one writes and others read -> ``split:<inst>:threads``.
- D2 passes  (proved source rewrites): 17b (passes.beatlen) when ``beat_len`` rewrites some action of a
  deep copy of the engine -> ``fix:17b pre:<module>.<actions>``; 17a (proc.countrel) when the engine's module has
  count-relation declarations (proc.countrel_decl.DECLS; the proof itself runs at emit). Both -> one more
  variant with both.
- D3 overlap: each channel between two engine instances of a top -> consumer end ``depth:<cons>.<port>=0``
  (data bypass) and producer end ``depth:<prod>.<port>=2`` (issue runs ahead by two items).
- D4 boundary overlap (19.2c): the same two moves on an engine's channel ends that reach the top's pins (a channel
  with one engine end): get end ``=0``, put end ``=2``.  Only when D1-D3 list fewer than ``MIN_VARIANTS`` (a
  fallback: these are the option loop's own rate moves, so a design that already has 3 structural variants does
  not need them as portfolio entries), and never for a (module, port) D3 already lists.

The source comes from the manifest: ``source.path`` (or its ``src/``), ``source.top`` (one module or a list),
``source.include`` (extra files) and ``source.defines``.

CLI: ``python -m zuspec.synth.explore.portfolio variants <manifest> [--json] [--check [--out <dir>] [--only <name>..]]``
(repo root).  ``--check`` runs the manifest's ``tests.variant`` gate once per variant (``{out}`` = ``<dir>/<name>``,
``{options}`` = the options, space-joined); exit 0 = pass, exit 3 = refused (the emitter or the gate cannot take the
options: the variant is dropped, not failed), anything else = fail.  Logs: ``<dir>/<name>.log``.
"""
import copy
import dataclasses as dc
import json
import os
import sys
from typing import Dict, List, Optional, Tuple


@dc.dataclass
class Variant:
    name: str
    options: List[str]
    detector: str
    why: str
    kind: str = "arch"


@dc.dataclass
class Engine:
    inst: str          # instance name in its top
    module: str        # module (definition) name
    top: str
    comp: object       # DataTypeComponent, or None when the module does not map
    err: str = ""


@dc.dataclass
class Channel:
    top: str
    name: str
    prod: Tuple[str, str]   # (instance, port)
    cons: Tuple[str, str]


def _root(manifest_path: str) -> str:
    """Repo root: manifests sit in <root>/explore/bench (paths in them are root-relative)."""
    d = os.path.dirname(os.path.abspath(manifest_path))
    while d != "/" and not os.path.isdir(os.path.join(d, "explore", "bench")):
        d = os.path.dirname(d)
    return d if d != "/" else os.getcwd()


def source_files(m: dict, root: str) -> List[str]:
    s = m["source"]
    p = os.path.join(root, s["path"])
    if os.path.isdir(os.path.join(p, "src")):
        p = os.path.join(p, "src")
    own = sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".sv") and f != "tb.sv")
    return [os.path.join(root, f) for f in s.get("include", [])] + own


def tops(m: dict) -> List[str]:
    t = m["source"].get("top")
    if t is None:
        raise ValueError("manifest %s: source.top is not set" % m.get("design"))
    return [t] if isinstance(t, str) else list(t)


def compile_sources(files: List[str], defines: Optional[dict] = None):
    import pyslang
    c = pyslang.ast.Compilation()
    pre = "".join("`define %s %s\n" % (k, v) for k, v in (defines or {}).items())
    for f in files:
        with open(f) as fh:
            c.addSyntaxTree(pyslang.syntax.SyntaxTree.fromText(pre + fh.read(), os.path.basename(f), f))
    return c


def load(m: dict, root: str, boundary: Optional[List[Channel]] = None):
    """(engines, channels) of every top of manifest *m*.  Channels with only one engine end (the top's pins) are
    appended to *boundary* when given, with the missing end None."""
    import pyslang
    from fw.hdl.fe.sv.pform import top_instance, _simple_type
    from zuspec.fe.sv.module_mapper import ModuleMapper
    c = compile_sources(source_files(m, root), m["source"].get("defines"))
    engines: List[Engine] = []
    chans: List[Channel] = []
    for top in tops(m):
        ti = top_instance(c, top)
        ends: Dict[str, Dict[str, Tuple[str, str]]] = {}
        for x in ti.body:
            if x.kind != pyslang.ast.SymbolKind.Instance:
                continue
            if x.definition.definitionKind != pyslang.ast.DefinitionKind.Module:
                continue
            for pc in x.portConnections:
                a, mp = pc.ifaceConn
                if a is not None and mp is not None:
                    ends.setdefault(a.name, {})[mp.name] = (x.name, pc.port.name)
            mm = ModuleMapper(_simple_type)
            comp, err = None, ""
            try:
                comp = mm.map(x)
                if mm.reporter.errors:
                    err = "; ".join(e.message for e in mm.reporter.errors[:2])
            except Exception as e:   # a module the mapper cannot take is not an engine variants can touch
                err = "%s: %s" % (type(e).__name__, e)
            engines.append(Engine(x.name, x.definition.name, top, comp, err))
        for n, e in ends.items():
            if "prod" in e and "cons" in e:
                chans.append(Channel(top, n, e["prod"], e["cons"]))
            elif boundary is not None:
                boundary.append(Channel(top, n, e.get("prod"), e.get("cons")))
    return engines, chans


# ---- detectors ---------------------------------------------------------------------------------------------

def _gform(comp) -> bool:
    from zuspec.synth.passes import split as sp
    try:
        return bool(sp._acts(sp._blk(comp)))
    except Exception:
        return False


def d1_split(engines: List[Engine]) -> List[Variant]:
    from zuspec.synth.passes import split as sp
    out = []
    for e in engines:
        if e.comp is None or not _gform(e.comp):
            continue
        s = sp.streams(e.comp)
        if len(s) > 1:
            out.append(Variant("split_" + e.inst, ["split:" + e.inst], "D1",
                               "%d independent streams: %s" % (len(s), " | ".join(",".join(g) for g in s))))
            continue
        t = sp.thread_streams(e.comp)
        if len(t) > 1:
            out.append(Variant("threads_" + e.inst, ["split:%s:threads" % e.inst], "D1",
                               "%d threads (state written by one, read by others): %s"
                               % (len(t), " | ".join(",".join(g) for g in t))))
    return out


def beat_len_actions(comp) -> Tuple[List[str], List[str]]:
    """(actions 17b rewrites, its descriptions), on a deep copy of *comp*."""
    from zuspec.synth.passes import split as sp
    from zuspec.synth.passes.beatlen import beat_len
    c = copy.deepcopy(comp)
    blk = sp._blk(c)
    acts = [a.pragmas["fw_action"] for a in sp._acts(blk)]
    hit, rep = [], []
    for a in acts:
        try:
            done = beat_len(c, blk, [a])
        except Exception:
            continue
        if done:
            hit.append(a)
            rep += done
    return hit, rep


def d2_passes(engines: List[Engine]) -> List[Variant]:
    from zuspec.synth.proc.countrel_decl import DECLS
    b17, a17 = [], []
    for e in engines:
        if e.comp is None or not _gform(e.comp):
            continue
        hit, rep = beat_len_actions(e.comp)
        if hit:
            b17.append((e, hit, rep))
        if e.module in DECLS:
            a17.append(e)
    out = []
    pre = ["pre:%s.%s" % (e.module, a) for e, hit, _ in b17 for a in hit]   # precompute selects by module
    if b17:
        out.append(Variant("p17b", ["fix:17b"] + pre, "D2",
                           "beat_len rewrites " + ", ".join("%s.%s" % (e.module, a) for e, h, _ in b17 for a in h)))
    if a17:
        out.append(Variant("p17a", ["fix:17a"], "D2",
                           "count-relation declarations for " + ", ".join(e.module for e in a17)
                           + " (proved or refused at emit)"))
    if b17 and a17:
        out.append(Variant("p17ab", ["fix:17a", "fix:17b"] + pre, "D2", "17a + 17b (glib17-equivalent)"))
    return out


def d3_overlap(engines: List[Engine], chans: List[Channel]) -> List[Variant]:
    mod = {(e.top, e.inst): e.module for e in engines}
    out = []
    for c in chans:
        cm, pm = mod.get((c.top, c.cons[0])), mod.get((c.top, c.prod[0]))
        if cm is None or pm is None:
            continue
        out.append(Variant("bypass_%s_%s" % (cm, c.cons[1]), ["depth:%s.%s=0" % (cm, c.cons[1])], "D3",
                           "channel %s %s.%s -> %s.%s: consumer takes the item the cycle it is put"
                           % (c.name, pm, c.prod[1], cm, c.cons[1])))
        out.append(Variant("ahead_%s_%s" % (pm, c.prod[1]), ["depth:%s.%s=2" % (pm, c.prod[1])], "D3",
                           "channel %s %s.%s -> %s.%s: producer runs two items ahead"
                           % (c.name, pm, c.prod[1], cm, c.cons[1])))
    return out


def d4_boundary(engines: List[Engine], chans: List[Channel], ends: List[Channel]) -> List[Variant]:
    mod = {(e.top, e.inst): e.module for e in engines}
    seen = {k for c in chans for k in ((mod.get((c.top, c.cons[0])), c.cons[1]), (mod.get((c.top, c.prod[0])), c.prod[1]))}
    out = []
    for c in ends:
        for end, n, d, what in ((c.cons, "bypass", 0, "takes the item the cycle the pins offer it"),
                                (c.prod, "ahead", 2, "runs two items ahead of the pins' ready")):
            m = mod.get((c.top, end[0])) if end else None
            if m is None or (m, end[1]) in seen:
                continue
            seen.add((m, end[1]))
            out.append(Variant("%s_%s_%s" % (n, m, end[1]), ["depth:%s.%s=%d" % (m, end[1], d)], "D4",
                               "top channel %s at %s.%s: engine %s" % (c.name, m, end[1], what)))
    return out


MIN_VARIANTS = 3


def variants(manifest_path: str) -> Tuple[List[Variant], List[Engine]]:
    from .manifest import load as mload
    m = mload(manifest_path)
    ends: List[Channel] = []
    engines, chans = load(m, _root(manifest_path), ends)
    vs = d1_split(engines) + d2_passes(engines) + d3_overlap(engines, chans)
    if len(vs) < MIN_VARIANTS:
        vs += d4_boundary(engines, chans, ends)
    return vs, engines


REFUSED = 3   # gate exit code: the options cannot be emitted / gated (variant dropped)


def check(manifest_path: str, vs: List[Variant], out: str, log=print) -> Dict[str, str]:
    """Run tests.variant per variant; returns {name: 'pass' | 'refused: ..' | 'fail: ..'}."""
    import shlex
    import subprocess
    from .manifest import load as mload
    m = mload(manifest_path)
    tpl = (m.get("tests") or {}).get("variant")
    if not tpl:
        raise ValueError("%s: no tests.variant gate" % manifest_path)
    root = _root(manifest_path)
    os.makedirs(out, exist_ok=True)
    res = {}
    for v in vs:
        od = os.path.join(os.path.abspath(out), v.name)
        cmd = tpl.format(out=shlex.quote(od), options=" ".join(shlex.quote(o) for o in v.options))
        lp = os.path.join(os.path.abspath(out), v.name + ".log")
        with open(lp, "w") as f:
            f.write("$ %s\n" % cmd); f.flush()
            rc = subprocess.run(["bash", "-c", cmd], cwd=root, stdout=f, stderr=subprocess.STDOUT).returncode
        tail = [l.strip() for l in open(lp) if l.strip()][-1:] or [""]
        res[v.name] = "pass" if rc == 0 else ("refused: " if rc == REFUSED else "fail: ") + tail[0][:100]
        with open(lp, "a") as f:   # 19.4: the verdict, for readers of the log (portfolio_loop)
            f.write("# gate: %s\n" % res[v.name].split(":")[0])
        log("%-28s %s" % (v.name, res[v.name]), flush=True)
    return res


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if not a or a[0] != "variants" or len(a) < 2:
        print("usage: python -m zuspec.synth.explore.portfolio variants <manifest> [--json] "
              "[--check [--out <dir>] [--only <name>..]]", file=sys.stderr)
        return 2
    vs, engines = variants(a[1])
    if "--check" in a:
        out = a[a.index("--out") + 1] if "--out" in a else os.path.join("/tmp", "portfolio",
                                                                        os.path.basename(a[1]).split(".")[0])
        if "--only" in a:
            keep = set(a[a.index("--only") + 1:]) - {"--json", "--check", "--out", out}
            vs = [v for v in vs if v.name in keep]
        res = check(a[1], vs, out)
        n = {k: sum(1 for r in res.values() if r.startswith(k)) for k in ("pass", "refused", "fail")}
        print("# %d variants: %d pass, %d refused, %d fail" % (len(vs), n["pass"], n["refused"], n["fail"]))
        return 1 if n["fail"] else 0
    if "--json" in a:
        print(json.dumps([dc.asdict(v) for v in vs], indent=1))
        return 0
    for e in engines:
        print("# engine %s.%s (%s)%s" % (e.top, e.inst, e.module,
                                          "" if e.comp is not None and _gform(e.comp)
                                          else " not a G-form engine" + (": " + e.err if e.err else "")))
    for v in vs:
        print("%-28s %-3s %-60s %s" % (v.name, v.detector, " ".join(v.options), v.why))
    print("# %d variants" % len(vs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
