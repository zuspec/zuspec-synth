"""CLI: ``python -m zuspec.synth.proc.charact`` (see the package docstring)."""
import argparse
import json
import os
import shutil
import sys
import tempfile

from . import (__doc__ as _doc, ASIC_PDKS, asic_fit, asic_measure, asic_pdk, fit,
               measure, select)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m zuspec.synth.proc.charact",
                                 description=_doc.split("\n\n")[0])
    ap.add_argument("-j", type=int, default=8, help="parallel jobs (default 8)")
    ap.add_argument("--target", default="ecp5", choices=["ecp5"] + sorted(ASIC_PDKS),
                    help="ecp5 (default; yosys + nextpnr-ecp5) or an ASIC library "
                         "(yosys + OpenROAD/OpenSTA)")
    ap.add_argument("--speed", type=int, default=6, help="ecp5: speed grade")
    ap.add_argument("--seeds", default="1,2,3", help="ecp5: nextpnr seeds")
    ap.add_argument("--period", type=float, default=6.0,
                    help="ASIC: clock period in ns for abc -D and repair_timing (default 6)")
    ap.add_argument("--no-buffer", action="store_true",
                    help="ASIC: plain OpenSTA, no OpenROAD repair_design/repair_timing")
    ap.add_argument("--ops", default="", help="op:x,op,... (default: every op and size)")
    ap.add_argument("-w", default="", help="work dir (default $TMPDIR/zsp-charact-s<speed>, "
                    "ASIC: $TMPDIR/zsp-charact-<target>)")
    ap.add_argument("-o", default=".", help="output dir for the JSON files")
    a = ap.parse_args(argv)
    if a.target != "ecp5":
        return _asic(a)
    for tool in ("yosys", "nextpnr-ecp5"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not on PATH")
    seeds = [int(s) for s in a.seeds.split(",")]
    try:
        jobs = select(a.ops)
    except ValueError as e:
        sys.exit(str(e))
    work = a.w or os.path.join(tempfile.gettempdir(), f"zsp-charact-s{a.speed}")
    rows = measure(jobs, work, a.speed, seeds, j=a.j,
                   log=lambda m: print(m, flush=True))
    if not rows:
        sys.exit(f"no design placed and routed (logs under {work})")
    os.makedirs(a.o, exist_ok=True)
    with open(os.path.join(a.o, f"measure-s{a.speed}.json"), "w") as fp:
        json.dump({"speed": a.speed, "seeds": seeds, "rows": rows}, fp, indent=1)
    model = fit(rows, a.speed, seeds)
    with open(os.path.join(a.o, f"ecp5-s{a.speed}.json"), "w") as fp:
        json.dump(model, fp, indent=1)
    print(f"clk_to_q {model['clk_to_q']} ps, wire {model['wire']}, setup {model['setup']}")
    for key in sorted(rows, key=lambda k: (k.split(':')[0], int(k.split(':')[1]))):
        r = rows[key]
        print(f"{key:12s} op {r['op_ns']:6.3f} ns  LUT4 {r['lut4']:5d} CCU2C {r['ccu2c']:3d}"
              f"{'' if r['to_y'] else '  (critical path not into y_q)'}")
    return 0


def _asic(a):
    buffered = not a.no_buffer
    for tool in ("yosys", "openroad" if buffered else "sta"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not on PATH")
    _, lib, _, _ = asic_pdk(a.target)
    if not os.path.isfile(lib):
        sys.exit(f"liberty not found: {lib} (is $IVPM_PACKAGES set?)")
    try:
        jobs = select(a.ops)
    except ValueError as e:
        sys.exit(str(e))
    work = a.w or os.path.join(tempfile.gettempdir(), f"zsp-charact-{a.target}")
    rows = asic_measure(jobs, work, a.target, a.period, buffered, j=a.j,
                        log=lambda m: print(m, flush=True))
    if not rows:
        sys.exit(f"no design timed (logs under {work})")
    os.makedirs(a.o, exist_ok=True)
    with open(os.path.join(a.o, f"measure-{a.target}.json"), "w") as fp:
        json.dump({"target": a.target, "period": a.period, "buffered": buffered,
                   "rows": rows}, fp, indent=1)
    model = asic_fit(rows, a.target, a.period, buffered)
    with open(os.path.join(a.o, f"{model['name']}.json"), "w") as fp:
        json.dump(model, fp, indent=1)
    print(f"clk_to_q {model['clk_to_q']} ps, setup {model['setup']}")
    for key in sorted(rows, key=lambda k: (k.split(':')[0], int(k.split(':')[1]))):
        r = rows[key]
        print(f"{key:12s} op {r['op_ns']:6.3f} ns  area {r['area']:8.1f} um2  "
              f"cells on path {r['cells']:3d}  Q {r['runs'][0]['clk_to_q']:.3f} ns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
