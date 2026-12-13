"""CLI: ``python -m zuspec.synth.proc.charact`` (see the package docstring)."""
import argparse
import os
import sys
import tempfile

from ...charact.__main__ import main as _main
from . import TECHLIB, __doc__ as _doc


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m zuspec.synth.proc.charact",
                                 description=_doc.split("\n\n")[0])
    ap.add_argument("-j", type=int, default=8, help="parallel jobs (default 8)")
    ap.add_argument("--target", default="ecp5",
                    help="ecp5 (default) or a techlib name, e.g. sky130hd (its default corner; "
                         "was the ASIC flow of this module, now zuspec.synth.charact's liberty target)")
    ap.add_argument("--speed", type=int, default=6, help="ecp5: speed grade")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--ops", default="", help="op:x,op,... (default: every op and size)")
    ap.add_argument("-w", default="", help="work dir (default $TMPDIR/zsp-charact-s<speed>)")
    ap.add_argument("-o", default=".", help="output dir for the JSON files")
    a = ap.parse_args(argv)
    if a.target == "ecp5":
        sel, tag = ["--techlib", TECHLIB, "--corner", f"s{a.speed}"], f"s{a.speed}"
    else:
        sel, tag = ["--techlib", a.target], a.target
    work = a.w or os.path.join(tempfile.gettempdir(), f"zsp-charact-{tag}")
    seeds = ["--seeds", a.seeds] if a.target == "ecp5" else []
    return _main(["run", *sel, "-j", str(a.j), *seeds, "--ops", a.ops, "-w", work, "-o", a.o])


if __name__ == "__main__":
    sys.exit(main())
