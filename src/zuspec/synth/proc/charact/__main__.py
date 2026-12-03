"""CLI: ``python -m zuspec.synth.proc.charact`` (see the package docstring)."""
import argparse
import json
import os
import shutil
import sys
import tempfile

from . import __doc__ as _doc, fit, measure, select


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m zuspec.synth.proc.charact",
                                 description=_doc.split("\n\n")[0])
    ap.add_argument("-j", type=int, default=8, help="parallel jobs (default 8)")
    ap.add_argument("--speed", type=int, default=6)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--ops", default="", help="op:x,op,... (default: every op and size)")
    ap.add_argument("-w", default="", help="work dir (default $TMPDIR/zsp-charact-s<speed>)")
    ap.add_argument("-o", default=".", help="output dir for the JSON files")
    a = ap.parse_args(argv)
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


if __name__ == "__main__":
    sys.exit(main())
