"""Parameter option spaces for exploration (phase 1).

A design that has options carries ``designs/<d>/space.json``::

    {"params": {
        "ARCH":  {"domain": ["ripple", "ks"], "kind": "implementation"},
        "WIDTH": {"domain": [16, 32, 64], "kind": "functional"},
        "STAGES": {"domain": [0, 1, 2], "kind": "implementation",
                   "latency": true}},
     "legal": ["not (ARCH == 'ripple' and STAGES > 0)"]}

- ``kind`` is ``functional`` (fixed by the system: widths, port counts) or
  ``implementation`` (free to choose). ``latency`` marks a parameter that
  changes latency or interface behaviour (default false).
- ``legal`` is a list of Python expressions over the parameter names; a
  point is legal when all are true. Points that fail to elaborate are
  illegal too; they are recorded, not raised.
- ``derived`` (optional) maps a name to a Python expression over the
  parameter names, e.g. ``{"bits_per_cycle": "DW", "latency": "2 + STAGES"}``:
  figures a comparison needs besides area and timing (throughput per cycle,
  latency). Each copy's ``variant.json`` carries their values.

A configuration becomes a design of its own, ``designs/<d>__v<h>/`` (``h``:
8 hex digits of the choices' hash): the base RTL with the top module renamed
to the copy's name and its parameter defaults set to the choices, the SDC's
``current_design`` renamed, ``tb/`` copied with ``P_<NAME>`` macros defined
at the top of each testbench file, and ``variant.json`` (base, choices,
space hash). The copy is an ordinary design: the evaluator, the noise driver
and the perturber run on it unchanged.
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .db import canonical_json

KINDS = ("functional", "implementation")


_DERIVED_BUILTINS = {"min": min, "max": max, "abs": abs, "int": int,
                     "float": float, "round": round, "sum": sum, "len": len}

# Every "derived" figure is a capability (what a variant can do: latency_cycles,
# throughput, bits_per_cycle, ..); evaluate stores them with the variant (DB)
# and in qor.json "capability".
def capability(derived: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return dict(derived or {})


class Space:
    def __init__(self, design: str, doc: Dict[str, Any]):
        self.design = design
        self.doc = doc
        params = doc.get("params")
        if not isinstance(params, dict) or not params:
            raise ValueError("%s: space has no params" % design)
        for n, p in params.items():
            if not re.match(r"^[A-Za-z_]\w*$", n):
                raise ValueError("%s: bad parameter name %r" % (design, n))
            if not p.get("domain"):
                raise ValueError("%s: %s has an empty domain" % (design, n))
            if p.get("kind") not in KINDS:
                raise ValueError("%s: %s kind must be one of %s"
                                 % (design, n, ", ".join(KINDS)))
        self.params: Dict[str, Dict[str, Any]] = params
        self.legal: List[str] = list(doc.get("legal", []))
        self._legal_code = [compile(e, "<legal>", "eval") for e in self.legal]
        self.derived_exprs: Dict[str, str] = dict(doc.get("derived", {}))
        self._derived_code = {n: compile(e, "<derived>", "eval")
                              for n, e in self.derived_exprs.items()}
        self.sha256 = hashlib.sha256(canonical_json(doc).encode()).hexdigest()

    @classmethod
    def load(cls, flow_dir: str, design: str) -> "Space":
        with open(os.path.join(flow_dir, "designs", design, "space.json")) as f:
            return cls(design, json.load(f))

    def names(self, kind: Optional[str] = None) -> List[str]:
        return [n for n, p in self.params.items() if kind is None or p["kind"] == kind]

    def is_legal(self, choices: Dict[str, Any]) -> bool:
        env = dict(choices)
        return all(eval(c, {"__builtins__": {}}, env) for c in self._legal_code)

    def derived(self, choices: Dict[str, Any]) -> Dict[str, Any]:
        # choices are globals so generator expressions can see them
        env = dict(choices)
        env["__builtins__"] = _DERIVED_BUILTINS
        return {n: eval(c, env) for n, c in self._derived_code.items()}

    def points(self, fixed: Optional[Dict[str, Any]] = None) -> Iterator[Dict[str, Any]]:
        """Every legal choice vector (by the ``legal`` rules), in domain order.
        ``fixed`` pins some parameters to one value."""
        fixed = fixed or {}
        for n, v in fixed.items():
            if n not in self.params:
                raise ValueError("%s: no parameter %s" % (self.design, n))
        names = list(self.params)
        doms = [[fixed[n]] if n in fixed else self.params[n]["domain"] for n in names]
        for vals in itertools.product(*doms):
            ch = dict(zip(names, vals))
            if self.is_legal(ch):
                yield ch


def variant_name(design: str, choices: Dict[str, Any]) -> str:
    h = hashlib.sha256(canonical_json(choices).encode()).hexdigest()[:8]
    return "%s__v%s" % (design, h)


def _vlit(v: Any) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return '"%s"' % v
    raise ValueError("unsupported parameter value %r" % (v,))


def set_top(text: str, top: str, new: str, choices: Dict[str, Any]) -> str:
    """Rename module ``top`` to ``new`` and set its parameter defaults."""
    m = re.search(r"\bmodule\s+%s\b" % re.escape(top), text)
    if not m:
        raise ValueError("no module %s" % top)
    end = text.find("endmodule", m.end())
    end = len(text) if end < 0 else end
    body = text[m.end():end]
    for n, v in choices.items():
        pat = re.compile(r"(\bparameter\s+(?:\w+\s+)?(?:\[[^\]]*\]\s*)?%s\s*=\s*)"
                         r"([^,;)\n]+?)(\s*(?:,|;|\)|\n|//))" % re.escape(n))
        body, k = pat.subn(lambda mm: mm.group(1) + _vlit(v) + mm.group(3), body, count=1)
        if k != 1:
            raise ValueError("module %s has no parameter %s" % (top, n))
    return text[:m.start()] + "module " + new + body + text[end:]


def emit_variant(flow_dir: str, design: str, choices: Dict[str, Any],
                 space: Optional[Space] = None, force: bool = False) -> str:
    """Write designs/<design>__v<h>/ for ``choices``; return its name."""
    if "__v" in design or "__p" in design:
        raise ValueError("%s is already a copy" % design)
    space = space or Space.load(flow_dir, design)
    for n in choices:
        if n not in space.params:
            raise ValueError("%s: no parameter %s" % (design, n))
    new = variant_name(design, choices)
    src = os.path.join(flow_dir, "designs", design)
    dst = os.path.join(flow_dir, "designs", new)
    if os.path.exists(dst):
        if not force:
            return new
        shutil.rmtree(dst)
    os.makedirs(dst + ".tmp", exist_ok=True)
    tmp = dst + ".tmp"
    try:
        found = False
        for n in sorted(os.listdir(src)):
            p = os.path.join(src, n)
            if not n.endswith((".v", ".sv", ".svh", ".vh")) or not os.path.isfile(p):
                continue
            with open(p) as f:
                text = f.read()
            base, ext = os.path.splitext(n)
            if base == design:
                text = set_top(text, design, new, choices)
                n = new + ext
                found = True
            with open(os.path.join(tmp, n), "w") as f:
                f.write(text)
        if not found:
            raise ValueError("no %s.v in %s" % (design, src))
        with open(os.path.join(src, "constraint.sdc")) as f:
            sdc = re.sub(r"\b%s\b" % re.escape(design), new, f.read())
        with open(os.path.join(tmp, "constraint.sdc"), "w") as f:
            f.write(sdc)
        tb = os.path.join(src, "tb")
        if os.path.isdir(tb):
            shutil.copytree(tb, os.path.join(tmp, "tb"))
            defs = "".join("`define P_%s %s\n" % (n, _vlit(v)) for n, v in choices.items())
            for n in os.listdir(os.path.join(tmp, "tb")):
                if n.endswith((".v", ".sv")):
                    p = os.path.join(tmp, "tb", n)
                    with open(p) as f:
                        t = f.read()
                    with open(p, "w") as f:
                        f.write(defs + t)
        with open(os.path.join(tmp, "variant.json"), "w") as f:
            doc = {"base": design, "choices": choices, "space_sha256": space.sha256}
            if space.derived_exprs:
                doc["derived"] = space.derived(choices)
            json.dump(doc, f, indent=1, sort_keys=True)
        os.rename(tmp, dst)
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
    return new


def elaborate(flow_dir: str, name: str) -> Tuple[bool, str]:
    """Elaborate designs/<name>/ with iverilog; (ok, message)."""
    d = os.path.join(flow_dir, "designs", name)
    files = sorted(os.path.join(d, n) for n in os.listdir(d) if n.endswith((".v", ".sv")))
    with tempfile.TemporaryDirectory() as t:
        r = subprocess.run(["iverilog", "-g2012", "-s", name, "-o", os.path.join(t, "a")]
                           + files, capture_output=True, text=True)
    msg = (r.stdout + r.stderr).strip()
    return r.returncode == 0, msg[-2000:]


def read_variant(flow_dir: str, name: str) -> Optional[Dict[str, Any]]:
    """variant.json of a design copy (or of its perturbed copy), else None."""
    p = os.path.join(flow_dir, "designs", name, "variant.json")
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        return json.load(f)


def refresh_capability(flow_dir: str, design: str, sp: "Space",
                       db_path: Optional[str] = None) -> int:
    """Recompute 'derived' for every existing copy of ``design`` and store
    the capability subset on its DB variant rows. The copies' space_sha256
    is left as emitted, so cached evaluations still join to their rows."""
    ddir = os.path.join(flow_dir, "designs")
    n_files = 0
    for n in sorted(os.listdir(ddir)):
        if not n.startswith(design + "__v"):
            continue
        p = os.path.join(ddir, n, "variant.json")
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            doc = json.load(f)
        doc["derived"] = sp.derived(doc["choices"])
        with open(p, "w") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
        n_files += 1
    n_rows = 0
    if db_path:
        from .db import ExploreDB
        with ExploreDB(db_path) as db:
            rows = db.conn.execute(
                "SELECT v.id, v.choices, d.name FROM variant v JOIN design d "
                "ON d.id = v.design_id").fetchall()
            for r in rows:
                if not r["name"].startswith(design + "__v"):
                    continue
                ch = json.loads(r["choices"])
                if set(ch) != set(sp.params):
                    continue
                cap = capability(sp.derived(ch))
                db.conn.execute("UPDATE variant SET capability=? WHERE id=?",
                                (canonical_json(cap), r["id"]))
                n_rows += 1
            db.conn.commit()
    print("%s: derived refreshed in %d copies, capability on %d DB variants"
          % (design, n_files, n_rows))
    return 0


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m zuspec.synth.explore.space")
    ap.add_argument("--flow", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--db", help="record the space and illegal points here")
    ap.add_argument("--fix", nargs="*", default=[], metavar="NAME=VALUE",
                    help="pin parameters (JSON values)")
    ap.add_argument("--emit", action="store_true", help="write the variant copies")
    ap.add_argument("-f", "--force", action="store_true")
    ap.add_argument("--capability", action="store_true",
                    help="refresh 'derived' in existing copies (and their perturbed "
                         "copies) from space.json, and the capability of their DB "
                         "variant rows (with --db); RTL and names are unchanged")
    a = ap.parse_args(argv)
    sp = Space.load(a.flow, a.design)
    if a.capability:
        return refresh_capability(a.flow, a.design, sp, a.db)
    fixed = {}
    for kv in a.fix:
        k, v = kv.split("=", 1)
        try:
            fixed[k] = json.loads(v)
        except ValueError:
            fixed[k] = v
    db = None
    if a.db:
        from .db import ExploreDB
        db = ExploreDB(a.db)
        db.add_space(a.design, sp.sha256, sp.doc)
    n_ok = n_bad = 0
    for ch in sp.points(fixed):
        name = variant_name(a.design, ch)
        status = ""
        if a.emit:
            name = emit_variant(a.flow, a.design, ch, sp, a.force)
            ok, msg = elaborate(a.flow, name)
            status = "ok" if ok else "ILLEGAL"
            if ok:
                n_ok += 1
            else:
                n_bad += 1
                if db is not None:
                    db.add_illegal(sp.sha256, ch, "elaborate", msg)
        print("%-24s %-7s %s" % (name, status, canonical_json(ch)))
    if a.emit:
        print("%d legal, %d failed to elaborate" % (n_ok, n_bad))
    if db is not None:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
