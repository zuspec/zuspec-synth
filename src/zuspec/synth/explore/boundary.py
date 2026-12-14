"""Boundary timing (item 1.8): worst slack per path group on the placed (F3)
design: in2reg, reg2reg, reg2out, in2out.

For each point of a sweep result that reached F3, run the F3 rung on the
unperturbed configuration at its F3 median period, then a self-contained
OpenROAD script on ``rungs.place/results/3_place.{odb,sdc}`` (liberty,
platform setRC.tcl, ``estimate_parasitics -placement``, as liborfs' F3
report does). Not cached: the shared rundir means it must not run while a
sweep runs.

Min period per group = P - slack / f, where f is the share of the period the
group gets after the SDC's input/output delays (read from 3_place.sdc):
reg2reg 1, in2reg 1 - in/P, reg2out 1 - out/P, in2out 1 - (in + out)/P.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

from . import evaluate as _ev

GROUPS = {
    "in2reg": ("[all_inputs -no_clocks]", "[all_registers -data_pins]"),
    "reg2reg": ("[all_registers -clock_pins]", "[all_registers -data_pins]"),
    "reg2out": ("[all_registers -clock_pins]", "[all_outputs]"),
    "in2out": ("[all_inputs -no_clocks]", "[all_outputs]"),
}


def _platform_dir(flow_dir: str, pdk: str) -> str:
    t = _ev.PDK_TASK[pdk]
    ex = os.path.join(flow_dir, "rundir", "%s.%s" % (_ev.PKG, t),
                      "%s.%s.exec_data.json" % (_ev.PKG, t))
    with open(ex) as f:
        return json.load(f)["output"]["output"][0]["basedir"]


def sdc_budget(sdc: str) -> Dict[str, float]:
    """Period, input and output delay (library time unit) from a written SDC."""
    txt = open(sdc).read()
    per = float(re.search(r"create_clock\s.*-period\s+([\d.eE+-]+)", txt).group(1))
    m_in = re.search(r"set_input_delay\s+([\d.eE+-]+)", txt)
    m_out = re.search(r"set_output_delay\s+([\d.eE+-]+)", txt)
    return {"period": per, "in": float(m_in.group(1)) if m_in else 0.0,
            "out": float(m_out.group(1)) if m_out else 0.0}


def _tcl(libs: List[str], odb: str, sdc: str, setrc: str) -> str:
    s = "".join("read_liberty %s\n" % x for x in libs)
    s += "read_db %s\nread_sdc %s\n" % (odb, sdc)
    if os.path.isfile(setrc):
        s += "source %s\n" % setrc
    s += "estimate_parasitics -placement\n"
    s += "puts \"BND unit [sta::unit_scale time]\"\n"
    for g, (fr, to) in GROUPS.items():
        s += ("set ps [find_timing_paths -path_delay max -group_path_count 1 "
              "-from %s -to %s]\n" % (fr, to))
        s += ("if {[llength $ps]} {puts \"BND %s [get_property [lindex $ps 0] slack]\"}"
              " else {puts \"BND %s none\"}\n" % (g, g))
    return s


def boundary(flow_dir: str, design: str, pdk: str, period: int,
             core_utilization: int = 40) -> Dict[str, Any]:
    flow_dir = os.path.abspath(flow_dir)
    log = os.path.join(flow_dir, "rundir", "explore_boundary.log")
    extra = ["-D", "%s.core_utilization=%d" % (_ev.PKG, core_utilization),
             "-D", "%s.design=%s" % (_ev.PKG, design)]
    rc = _ev._dfm(flow_dir, _ev.RUNG_TASK["F3"], pdk, period, extra, True, log)
    res = os.path.join(flow_dir, "rundir", "%s.place" % _ev.PKG, "results")
    odb, sdc = os.path.join(res, "3_place.odb"), os.path.join(res, "3_place.sdc")
    if rc != 0 or not os.path.isfile(odb):
        raise RuntimeError("F3 run failed for %s (log %s)" % (design, log))
    first = open(sdc).read()
    if ("current_design %s\n" % design) not in first:
        raise RuntimeError("3_place.sdc is not for %s" % design)
    libs = _ev.platform_liberty(flow_dir, pdk, log)
    setrc = os.path.join(_platform_dir(flow_dir, pdk), "setRC.tcl")
    with tempfile.TemporaryDirectory() as td:
        tcl = os.path.join(td, "bnd.tcl")
        with open(tcl, "w") as f:
            f.write(_tcl(libs, odb, sdc, setrc))
        out = subprocess.run(["openroad", "-no_init", "-exit", tcl], cwd=td,
                             capture_output=True, text=True)
    with open(log, "a") as f:
        f.write(out.stdout + out.stderr)
    vals = dict(l.split()[1:3] for l in out.stdout.splitlines()
                if l.startswith("BND ") and len(l.split()) >= 3)
    if "unit" not in vals:
        raise RuntimeError("openroad gave no result for %s (log %s)" % (design, log))
    to_ps = float(vals["unit"]) / 1e-12
    b = sdc_budget(sdc)
    P = b["period"]
    frac = {"reg2reg": 1.0, "in2reg": 1 - b["in"] / P,
            "reg2out": 1 - b["out"] / P, "in2out": 1 - (b["in"] + b["out"]) / P}
    groups: Dict[str, Optional[Dict[str, float]]] = {}
    for g in GROUPS:
        v = vals.get(g, "none")
        if v == "none":
            groups[g] = None
            continue
        sl = float(v)
        groups[g] = {"slack_ps": sl * to_ps,
                     "min_period_ps": (P - sl / frac[g]) * to_ps}
    return {"design": design, "pdk": pdk, "period_ps": P * to_ps,
            "groups": groups}


def run_sweep(flow_dir: str, sweep_json: str) -> List[Dict[str, Any]]:
    d = json.load(open(sweep_json))
    rows = []
    for p in d["points"]:
        if "F3" not in p:
            continue
        r = boundary(flow_dir, p["name"], d["pdk"], int(round(p["F3"]["period"])),
                     d.get("util", 40))
        r["choices"] = p["choices"]
        r["f3_period_ps"] = p["F3"]["period"]
        rows.append(r)
        print("  %s %s" % (p["name"], json.dumps(r["groups"])), file=sys.stderr)
    return rows


def table(rows: List[Dict[str, Any]]) -> str:
    out = ["| config | F3 period ps | " + " | ".join(
        "%s slack / min ps" % g for g in GROUPS) + " | limiting |",
        "|---|---|" + "---|" * len(GROUPS) + "---|"]
    for r in rows:
        cfg = " ".join("%s=%s" % kv for kv in sorted(r["choices"].items()))
        cells, worst = [], None
        for g in GROUPS:
            v = r["groups"][g]
            if v is None:
                cells.append("-")
                continue
            cells.append("%.0f / %.0f" % (v["slack_ps"], v["min_period_ps"]))
            if worst is None or v["min_period_ps"] > r["groups"][worst]["min_period_ps"]:
                worst = g
        out.append("| %s | %.0f | %s | %s |" % (cfg, r["period_ps"], " | ".join(cells), worst))
    return "\n".join(out)


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--flow", required=True)
    ap.add_argument("--sweep", nargs="+", required=True, help="sweep --json outputs")
    ap.add_argument("--json", help="write all rows here")
    a = ap.parse_args(argv)
    allrows = []
    for s in a.sweep:
        rows = run_sweep(a.flow, s)
        allrows += rows
        d = json.load(open(s))
        print("\n### %s %s @%s ps (sweep period)\n" % (d["design"], d["pdk"], d["period_ps"]))
        print(table(rows))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(allrows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
