"""Draft a liberty techlib from an OpenROAD-flow-scripts platform (``config.mk``).

Reads the plain assignments of ``config.mk`` (``=``, ``:=``, ``?=``, ``+=``,
``export``, backslash continuations); ``ifeq``/``ifdef`` blocks are skipped, so
only the platform's defaults are seen. The draft is for a person to review:
the header says which fields are guesses.
"""
import os
import re

import yaml

_ASSIGN = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(\?=|:=|\+=|=)\s*(.*)$")
_REF = re.compile(r"\$[({]([A-Za-z_][A-Za-z0-9_]*)[)}]")
_CORNER = re.compile(r"(?<![a-z])(tt|ss|ff|sf|fs|typ|typical|slow|fast|worst|best)(?![a-z])",
                     re.I)


def parse_config_mk(path, variables=None):
    """``{name: value}`` of the unconditional assignments in ``path``, with
    ``$(VAR)`` references to known names substituted (others stay as is)."""
    out = dict(variables or {})
    lines, cur = [], ""
    with open(path) as fp:
        for line in fp:
            line = line.split("#", 1)[0].rstrip()
            if line.endswith("\\"):
                cur += line[:-1] + " "
                continue
            lines.append(cur + line)
            cur = ""
    lines.append(cur)
    depth = 0
    for line in lines:
        s = line.strip()
        word = s.split(None, 1)[0] if s else ""
        if word in ("ifeq", "ifneq", "ifdef", "ifndef"):
            depth += 1
            continue
        if word == "endif":
            depth = max(depth - 1, 0)
            continue
        if depth or not s:
            continue
        m = _ASSIGN.match(s)
        if not m:
            continue
        name, op, val = m.group(1), m.group(2), " ".join(m.group(3).split())
        val = _REF.sub(lambda r: out.get(r.group(1), r.group(0)), val)
        if op == "?=" and name in out:
            continue
        if op == "+=" and out.get(name):
            val = f"{out[name]} {val}".strip()
        out[name] = val
    return out


def _corner_name(lib_file):
    m = _CORNER.search(os.path.basename(lib_file))
    return m.group(1).lower() if m else "typ"


def draft(platform_dir):
    """``(yaml_text, lib_dict)``: a draft ``flow: liberty`` techlib for the
    ORFS platform in ``platform_dir``."""
    platform_dir = os.path.abspath(platform_dir)
    cfg = os.path.join(platform_dir, "config.mk")
    if not os.path.isfile(cfg):
        raise ValueError(f"{platform_dir}: no config.mk")
    v = parse_config_mk(cfg, {"PLATFORM_DIR": platform_dir})

    def rel(p):
        return os.path.relpath(p, platform_dir) if p.startswith(platform_dir + os.sep) else p

    def cell_port(key):
        parts = v.get(key, "").split()
        return f"{parts[0]}/{parts[1]}" if len(parts) >= 2 else None

    # unset make variables ($(ADDITIONAL_LIBS) etc.) expand to nothing
    libs = [p for p in v.get("LIB_FILES", "").split() if "$(" not in p]
    if not libs:
        raise ValueError(f"{cfg}: no LIB_FILES")
    root = platform_dir
    pk = os.environ.get("IVPM_PACKAGES")
    if pk and platform_dir.startswith(os.path.abspath(pk) + os.sep):
        root = "${IVPM_PACKAGES}/" + os.path.relpath(platform_dir, os.path.abspath(pk))
    corner = _corner_name(libs[0])
    name = v.get("PLATFORM") or os.path.basename(platform_dir)
    lib = {"format": "zuspec.techlib", "version": 1, "name": name,
           "description": f"{name} (drafted from ORFS {rel(cfg)})",
           "flow": "liberty", "kind": "asic", "pdk_root": root,
           "corners": {corner: {"liberty": [rel(p) for p in libs]}},
           "default_corner": corner}
    guessed = []
    if v.get("DONT_USE_CELLS"):
        lib["dont_use"] = v["DONT_USE_CELLS"].split()
    tie = {k: cell_port(f"TIE{k.upper()}_CELL_AND_PORT") for k in ("hi", "lo")}
    if any(tie.values()):
        lib["tie"] = {k: c for k, c in tie.items() if c}
    if v.get("ABC_DRIVER_CELL"):
        lib["driver_cell"] = v["ABC_DRIVER_CELL"].split()[0]
    if cell_port("MIN_BUF_CELL_AND_PORTS"):
        lib["load_cell"] = cell_port("MIN_BUF_CELL_AND_PORTS")
        guessed.append("load_cell (MIN_BUF_CELL_AND_PORTS's input)")
    if v.get("ADDER_MAP_FILE"):
        lib["adder_map"] = rel(v["ADDER_MAP_FILE"])
    some_cell = lib.get("driver_cell") or (lib.get("tie") or {}).get("hi", "")
    if "__" in some_cell:
        lib["area_ref"] = some_cell.split("__")[0] + "__nand2_1"
        guessed.append("area_ref (the library's 2-input NAND, drive 1)")
    lib["area_units"] = "nand2"
    place = {}
    if v.get("TECH_LEF"):
        place["tech_lef"] = rel(v["TECH_LEF"])
    if v.get("SC_LEF"):
        place["cell_lef"] = [rel(p) for p in v["SC_LEF"].split()]
    if v.get("PLACE_SITE"):
        place["site"] = v["PLACE_SITE"]
    if v.get("SET_RC_TCL"):
        place["rc"] = rel(v["SET_RC_TCL"])
    if place:
        lib["placement"] = place
    lib["abc_period_ps"] = 1000
    guessed.append("abc_period_ps (synthesis target period)")
    if "area_ref" not in lib:
        guessed.append("area_ref: not set; add the library's 2-input NAND cell")
    guessed.append("reg_cell: not set; add the library's plain D flip-flop "
                   "(register area)")
    head = [f"# Drafted by zsp-charact techlib-from-orfs from {cfg}",
            "# Only the platform's default (unconditional) settings were read;",
            "# other corners: add an entry under corners with its liberty files.",
            "# Check these guesses:"] + [f"#   {g}" for g in guessed]
    return "\n".join(head) + "\n" + yaml.safe_dump(lib, sort_keys=False, width=100), lib
