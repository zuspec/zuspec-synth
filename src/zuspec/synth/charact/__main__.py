"""CLI: ``python -m zuspec.synth.charact`` (see the package docstring)."""
import argparse
import json
import os
import sys

from . import __doc__ as _doc, techlib
from .. import charact


def run(a):
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else None
    try:
        model, rows, _ = charact.run_corner(a.techlib, a.corner, tier=a.tier, ops=a.ops,
                                            seeds=seeds, work=a.w or None, out=a.o, j=a.j,
                                            reuse=a.reuse, log=lambda m: print(m, flush=True))
    except ValueError as e:
        sys.exit(str(e))
    print(f"clk_to_q {model['clk_to_q']} ps, wire {model['wire']}, setup {model['setup']}")
    for key in sorted(rows, key=lambda k: (k.split(':')[0], int(k.split(':')[1]))):
        r = rows[key]
        print(f"{key:12s} op {r['op_ns']:6.3f} ns  area {r['area']:7g}"
              f"{'' if r['sink_ok'] else '  (critical path not into y_q)'}")
    return 0


def list_(a):
    from ..proc.delay import model_names
    print("techlibs:")
    for n, src in techlib.names():
        print(f"  {n}  ({src})")
    print("delay models:")
    for n, src in model_names():
        print(f"  {n}  ({src})")
    return 0


def from_orfs(a):
    from . import orfs
    try:
        text, _ = orfs.draft(a.platform_dir)
    except ValueError as e:
        sys.exit(str(e))
    if a.o:
        with open(a.o, "w") as fp:
            fp.write(text)
    else:
        sys.stdout.write(text)
    return 0


def check(a):
    from . import util
    bad = 0
    for spec in a.models:
        probs = util.check(spec)
        bad += any(lv == "error" for lv, _ in probs)
        print(f"{spec}:" + ("" if probs else " ok"))
        for lv, text in probs:
            print(f"  {lv}: {text}")
    return 1 if bad else 0


def compare(a):
    from . import util
    try:
        rows, only = util.compare(a.a, a.b)
    except (OSError, ValueError) as e:
        sys.exit(str(e))
    print(f"{a.b} / {a.a}")
    print(f"{'op':10s} {'x':>6s} {'delay':>7s} {'area':>7s}")
    for op, x, d, ar in rows:
        print(f"{op:10s} {'' if x is None else f'{x:g}':>6s} "
              f"{'' if d is None else f'{d:7.3f}':>7s} {'' if ar is None else f'{ar:7.3f}':>7s}")
    if only:
        print("in one model only: " + ", ".join(only))
    return 0


def backtest(a):
    from . import util
    result = {}
    if a.flow_result:
        with open(a.flow_result) as fp:
            result = json.load(fp)
    for k in ("period_ns", "area_um2"):
        if getattr(a, k) is not None:
            result[k] = getattr(a, k)
    try:
        r = util.backtest(a.model, a.netlist, result, cycles=a.cycles)
    except (OSError, ValueError) as e:
        sys.exit(str(e))
    if a.json:
        print(json.dumps(r, indent=1))
        return 0
    print(f"model {r['model']}: {r['ff']} register bits, worst endpoint {r['worst']}")
    for k in ("period_ns", "area", "area_um2"):
        v = r[k]
        line = f"  {k:10s} model {v['model']:g}"
        if "measured" in v:
            line += f"  measured {v['measured']:g}"
            if v["error"] is not None:
                line += f"  error {v['error'] * 100:+.1f}%"
        print(line + (f" {v['units']}" if k == "area" else ""))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m zuspec.synth.charact",
                                 description=_doc.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="characterize one corner of a techlib")
    r.add_argument("--techlib", required=True, help="techlib name or YAML path (see list)")
    r.add_argument("--corner", default=None, help="default: the techlib's default_corner")
    r.add_argument("--tier", choices=("synth", "place"), default=None,
                   help="timing tier for ASIC flows (default: the techlib's, else place)")
    r.add_argument("-j", type=int, default=8, help="parallel jobs (default 8)")
    r.add_argument("--seeds", default="", help="default: the techlib's seeds")
    r.add_argument("--ops", default="", help="op:x,op,... (default: every op and size)")
    r.add_argument("-w", default="", help="work dir (default $TMPDIR/zsp-charact-<lib>-<corner>)")
    r.add_argument("-o", default=".", help="output dir for the JSON files")
    r.add_argument("--reuse", action="store_true",
                   help="read existing tool outputs in the work dir instead of rerunning")
    r.set_defaults(fn=run)
    sub.add_parser("list", help="techlibs and delay models, with where each comes from"
                   ).set_defaults(fn=list_)
    t = sub.add_parser("techlib-from-orfs",
                       help="draft a liberty techlib YAML from an ORFS platform's config.mk")
    t.add_argument("platform_dir", help="ORFS platform directory (holds config.mk)")
    t.add_argument("-o", default="", help="output YAML (default: stdout)")
    t.set_defaults(fn=from_orfs)
    c = sub.add_parser("check", help="schema, units, monotonic points and provenance of models")
    c.add_argument("models", nargs="+", help="model names or JSON paths")
    c.set_defaults(fn=check)
    c = sub.add_parser("compare", help="per-op delay and area ratios of model B over model A")
    c.add_argument("a", help="model A (name or path)")
    c.add_argument("b", help="model B (name or path)")
    c.set_defaults(fn=compare)
    b = sub.add_parser("backtest", help="a model's estimate of a netlist vs a measured result")
    b.add_argument("--model", required=True, help="model name or JSON path")
    b.add_argument("--netlist", required=True,
                   help="pickled zuspec.synth.proc.lower.Netlist (e.g. captured from run lowering)")
    b.add_argument("--flow-result", default="",
                   help="JSON with period_ns and/or area_um2 (or area in model units)")
    b.add_argument("--period-ns", type=float, default=None, help="measured period (ns)")
    b.add_argument("--area-um2", type=float, default=None, help="measured area (um2)")
    b.add_argument("--cycles", type=int, default=None, help="cycles per item (rate only)")
    b.add_argument("--json", action="store_true", help="print the result as JSON")
    b.set_defaults(fn=backtest)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
