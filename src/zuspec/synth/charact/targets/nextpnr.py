"""FPGA flow: yosys ``synth`` (techlib) + ``nextpnr-<arch> --report``.

Techlib keys: ``arch``, ``synth`` (yosys command, ``{top}``), ``pnr_args``
(device and package; ``{speed}`` etc. from the corner), ``freq_mhz``,
``area_cells`` ({cell: weight}), ``fold_cell`` and ``ff_prefix`` (the fold's
registers are the flops beyond the shift chain and ``y_q``, one ``fold_cell``
each), ``lut_k``.
"""
import glob
import json
import os
import re
import subprocess

from .. import report
from .base import Target


def _run(cmd, log, cwd):
    with open(log, "w") as fp:
        return subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, cwd=cwd).returncode


class NextpnrTarget(Target):

    def __init__(self, lib, corner):
        super().__init__(lib, corner)
        self.tools = ("yosys", f"nextpnr-{lib['arch']}")

    def synth(self, d, reuse=False):
        if reuse and os.path.isfile(os.path.join(d, "stat.json")):
            return 0
        cmd = self.lib["synth"].format(top="char_top")
        return _run(["yosys", "-p", f"read_verilog -sv char.sv; {cmd}; "
                     "tee -q -o stat.json stat -json; write_json net.json"],
                    os.path.join(d, "synth.log"), d)

    def time(self, d, seed, reuse=False):
        tag = f"{self.corner['name']}_seed{seed}"
        rep = f"{tag}.json"
        if not (reuse and os.path.isfile(os.path.join(d, rep))):
            args = [a.format(**self.corner) for a in self.lib.get("pnr_args", [])]
            st = _run([self.tools[1], *args, "--seed", str(seed),
                       "--freq", str(self.lib.get("freq_mhz", 400)), "--threads", "1",
                       "--json", "net.json", "--report", rep, "--detailed-timing-report",
                       "--timing-allow-fail"],
                      os.path.join(d, f"{tag}.log"), d)
            if st != 0:
                return None
        with open(os.path.join(d, rep)) as fp:
            return report.nextpnr(json.load(fp), seed)

    def versions(self, work):
        out = {}
        for log in sorted(glob.glob(os.path.join(work, "*", "synth.log")))[:1]:
            with open(log) as fp:
                m = re.search(r"\bYosys (\d\S*)", fp.read())
            if m:
                out["yosys"] = m.group(1)
        return out

    def area(self, d, ins, wy):
        with open(os.path.join(d, "stat.json")) as fp:
            st = json.load(fp)
        top = st.get("design") or next(iter(st["modules"].values()))
        cells = dict(top.get("num_cells_by_type", {}))
        ffs = sum(n for t, n in cells.items() if t.startswith(self.lib["ff_prefix"]))
        fold = ffs - sum(ins) - wy
        area = 0
        for t, w in self.lib["area_cells"].items():
            n = cells.get(t, 0)
            if t == self.lib.get("fold_cell"):
                n = max(0, n - fold)
            area += w * n
        cells["fold"] = fold
        return area, cells
