"""Benchmark manifests (protocol v1, fw-hdl docs/design/bench-protocol.md).

One small YAML (or JSON) file per design names what a benchmark run needs; the move table is derived from the
design's emit, never written here.

    design: axi_dma
    protocol: v1
    platform: sky130hd                     # optional, default sky130hd
    source: {path: <G/P-form source dir>, fixes: [17a, 17b]}   # original source + passes; no hand-edited variant
      # optional (19.2, explore.portfolio reads them): top: <module> | [<module>..]; include: [<extra .sv file>..]
      # (interfaces, generated packages); defines: {NAME: value}
    reference: {name: A2gr, path: <hand RTL dir>, points: [{area: 19380, t70: 3.84, protocol: v1}]}  # points optional
    tests: {bench: <cmd or path>, heldout: <...>, li: <...>}  # bench required; heldout / li where the design has them
      # optional (19.2b): variant: "<gate command with {out} and {options}>" -- explore.portfolio --check runs it per
      # variant from the repo root ({options} = the variant's option strings, space-joined); pass = exit 0
    t_star: [3.86, 3.94, 4.0]              # ns per item, ascending
    run: {cmd: "<loop command, {t_star} replaced>", env: {K: V}, hand: false}   # optional; explore.bench runs it
    front:                                 # best known point per T* (optional; T* without one = none met)
      - {t_star: 3.86, tag: gr839eca_3p15, area: 16124, t70: 3.827, protocol: pre-v1}
    loop:                                  # optional: data the design's loop descriptor reads (18.2d)
      {name: refine_axi, points: <points.jsonl>, table_dir: <dir>, run_dir: <dir>, target: 4.0,
       cyc_bound: 1.2, target_floor: 2.5, target_step: 0.05, try_order: [<end>..], pre_order: [<end>..],
       start: [<option>..]}       # start: options run.cmd always starts from (19.4b; default none)

`validate(m)` returns a list of error strings (empty = valid); `load(path)` reads and validates (ValueError).
CLI: `python -m zuspec.synth.explore.manifest <file>...` prints errors, exit 1 if any.
"""
import json
import os
import sys

PROTOCOL = "v1"          # current scoring protocol; explore.loop stores it in every point
PROTOCOLS = ("v1",)      # protocols a manifest may declare
FRONT_PROTOCOLS = PROTOCOLS + ("pre-v1",)   # a front point may predate v1 (marked, not comparable)
KEYS = {"design", "protocol", "platform", "source", "reference", "tests", "t_star", "front", "run", "loop"}
LOOP_STR = ("name", "points", "table_dir", "run_dir")       # loop: string keys
LOOP_NUM = ("target", "cyc_bound", "target_floor", "target_step")
LOOP_LIST = ("try_order", "pre_order", "start")
REQUIRED = ("design", "protocol", "source", "reference", "tests", "t_star")


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate(m):
    e = []
    if not isinstance(m, dict):
        return ["manifest is not a mapping"]
    e += ["unknown key %r" % k for k in sorted(set(m) - KEYS)]
    e += ["missing key %r" % k for k in REQUIRED if k not in m]
    if "design" in m and not (isinstance(m["design"], str) and m["design"]):
        e.append("design: not a name")
    if "protocol" in m and m["protocol"] not in PROTOCOLS:
        e.append("protocol: %r not one of %s" % (m["protocol"], ", ".join(PROTOCOLS)))
    if "platform" in m and not isinstance(m["platform"], str):
        e.append("platform: not a name")
    s = m.get("source")
    if s is not None:
        if not isinstance(s, dict) or not isinstance(s.get("path"), str):
            e.append("source: needs path")
        else:
            e += ["source: unknown key %r" % k for k in sorted(set(s) - {"path", "fixes", "note", "top", "include",
                                                                        "defines"})]
            if not isinstance(s.get("fixes", []), list):
                e.append("source.fixes: not a list")
            t = s.get("top")
            if t is not None and not (isinstance(t, str) and t or isinstance(t, list) and t
                                      and all(isinstance(x, str) and x for x in t)):
                e.append("source.top: not a module name or a list of them")
            if not (isinstance(s.get("include", []), list) and all(isinstance(x, str) for x in s.get("include", []))):
                e.append("source.include: not a list of paths")
            if not isinstance(s.get("defines", {}), dict):
                e.append("source.defines: not a mapping")
    r = m.get("reference")
    if r is not None and (not isinstance(r, dict) or not isinstance(r.get("name"), str)
                          or not isinstance(r.get("path"), str)):
        e.append("reference: needs name and path")
    elif r is not None:
        for i, p in enumerate(r.get("points") or []):
            if not (isinstance(p, dict) and _num(p.get("area")) and _num(p.get("t70"))
                    and p.get("protocol", "v1") in FRONT_PROTOCOLS):
                e.append("reference.points[%d]: needs area, t70 (and protocol v1|pre-v1)" % i)
    u = m.get("run")
    if u is not None:
        if not isinstance(u, dict) or not isinstance(u.get("cmd"), str) or "{t_star}" not in u["cmd"]:
            e.append("run: needs cmd containing {t_star}")
        else:
            e += ["run: unknown key %r" % k for k in sorted(set(u) - {"cmd", "env", "hand"})]
            if not isinstance(u.get("env", {}), dict):
                e.append("run.env: not a mapping")
            if not isinstance(u.get("hand", False), bool):
                e.append("run.hand: not true/false")
    lp = m.get("loop")
    if lp is not None:
        if not isinstance(lp, dict):
            e.append("loop: not a mapping")
        else:
            e += ["loop: unknown key %r" % k for k in sorted(set(lp) - set(LOOP_STR + LOOP_NUM + LOOP_LIST))]
            e += ["loop.%s: not a string" % k for k in LOOP_STR if k in lp and not isinstance(lp[k], str)]
            e += ["loop.%s: not a positive number" % k for k in LOOP_NUM
                  if k in lp and not (_num(lp[k]) and lp[k] > 0)]
            e += ["loop.%s: not a list of names" % k for k in LOOP_LIST
                  if k in lp and not (isinstance(lp[k], list) and all(isinstance(x, str) for x in lp[k]))]
    t = m.get("tests")
    if t is not None:
        if not isinstance(t, dict) or not isinstance(t.get("bench"), str):
            e.append("tests: needs bench")
        else:
            e += ["tests: unknown key %r" % k for k in sorted(set(t) - {"bench", "heldout", "li", "variant"})]
            v = t.get("variant")
            if v is not None and not (isinstance(v, str) and "{out}" in v and "{options}" in v):
                e.append("tests.variant: needs a command with {out} and {options}")
    ts = m.get("t_star")
    if ts is not None:
        if not isinstance(ts, list) or not ts or not all(_num(x) and x > 0 for x in ts):
            e.append("t_star: needs a list of positive numbers")
            ts = None
        elif ts != sorted(set(ts)):
            e.append("t_star: not ascending / has duplicates")
    seen = set()
    for i, p in enumerate(m.get("front") or []):
        w = "front[%d]" % i
        if not isinstance(p, dict):
            e.append(w + ": not a mapping"); continue
        e += ["%s: unknown key %r" % (w, k) for k in sorted(set(p) - {"t_star", "tag", "area", "t70", "protocol", "opts"})]
        for k in ("t_star", "area", "t70"):
            if not (_num(p.get(k)) and p[k] > 0):
                e.append("%s: %s not a positive number" % (w, k))
        if not isinstance(p.get("tag"), str):
            e.append(w + ": needs tag")
        if p.get("protocol") not in FRONT_PROTOCOLS:
            e.append("%s: protocol %r not one of %s" % (w, p.get("protocol"), ", ".join(FRONT_PROTOCOLS)))
        if _num(p.get("t_star")):
            if ts and p["t_star"] not in ts:
                e.append("%s: t_star %s not in t_star list" % (w, p["t_star"]))
            if p["t_star"] in seen:
                e.append("%s: second point for t_star %s" % (w, p["t_star"]))
            seen.add(p["t_star"])
            if _num(p.get("t70")) and p["t70"] > p["t_star"]:
                e.append("%s: t70 %s misses t_star %s" % (w, p["t70"], p["t_star"]))
    return e


def read(path):
    with open(path) as f:
        txt = f.read()
    if path.endswith(".json"):
        return json.loads(txt)
    import yaml
    return yaml.safe_load(txt)


def load(path):
    m = read(path)
    e = validate(m)
    if e:
        raise ValueError("%s: %s" % (path, "; ".join(e)))
    m.setdefault("platform", "sky130hd")
    m.setdefault("front", [])
    m["_dir"] = os.path.dirname(os.path.abspath(path))
    return m


def loop_config(path, root=None):
    """The manifest's `loop:` section for a loop descriptor: relative paths resolved against `root` (default: the
    repo root = two levels above the manifest's directory, explore/bench/<d>.yaml), lists as tuples."""
    m = load(path)
    root = root or os.path.normpath(os.path.join(m["_dir"], "..", ".."))
    c = dict(m.get("loop") or {})
    for k in ("points", "table_dir", "run_dir"):
        if k in c and not os.path.isabs(c[k]):
            c[k] = os.path.join(root, c[k])
    for k in LOOP_LIST:
        if k in c:
            c[k] = tuple(c[k])
    c["design"], c["platform"] = m["design"], m["platform"]
    return c


def main(argv=None):
    bad = 0
    for p in (argv if argv is not None else sys.argv[1:]):
        e = validate(read(p))
        print("%s: %s" % (p, "ok" if not e else "; ".join(e)))
        bad += bool(e)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
