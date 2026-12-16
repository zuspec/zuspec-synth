"""ORFS flow: synthesis by the OpenROAD-flow-scripts scripts (as run by
dv-flow-liborfs), OpenSTA on the netlist.

The operator designs go through the same yosys/ABC scripts as a full ORFS
synthesis (``extract_fa`` + the platform's adder map, ``abc_speed.script``
with the clock period passed to ABC as ``-D``), so the model matches what the
flow builds. Synthesis runs a dv-flow project (``orfs.flow_dir``) whose task
``orfs.synth_task`` (default ``synth``) takes the parameters ``design`` and
``clock_period_ps`` and reads ``designs/<design>/*.v`` and
``designs/<design>/constraint.sdc``; ``orfs.pdk_override`` (e.g.
``rungs.pdk=rungs.pdk_asap7``) selects another platform. The project's run
directory is shared, so synthesis runs one design at a time.

ORFS flattens the design, so the operator's area is the netlist's
combinational area less that of the XOR fold after ``y_q``, which is measured
once per result width on a design whose ``y_q`` is a plain copy of its
operands. Timing is :class:`.liberty.LibertyTarget`'s, tier ``synth``.

Techlib keys beyond the liberty flow's: ``orfs`` (``flow_dir``,
``synth_task``, ``package``, ``pdk_override``, ``results``, ``reports``),
``abc_period_ps`` (the clock period given to the flow).
"""
import os
import re
import shutil
import subprocess
import threading

from .. import techlib
from ..ops import ORFS_EXTRA
from .liberty import LibertyTarget, _run

_SDC = """current_design {name}
set clk_period [expr {{{period} / 1000.0}}]
if {{[info commands ::sta::unit_scale] ne ""}} {{
  set clk_period [expr {{{period} * 1e-12 / [::sta::unit_scale time]}}]
}}
create_clock -name core_clock -period $clk_period [get_ports clk]
set_input_delay [expr $clk_period * 0.2] -clock core_clock [all_inputs -no_clocks]
set_output_delay [expr $clk_period * 0.2] -clock core_clock [all_outputs]
"""
_LOCK = threading.Lock()
_STAT_TOTAL = re.compile(r"Chip area for (?:top )?module '\\?([^']+)':\s*([\d.]+)")
_STAT_SEQ = re.compile(r"of which used for sequential elements:\s*([\d.]+)")


class OrfsTarget(LibertyTarget):
    #: mux1 plus the 3.2b grid (asymmetric mul, carry-in, accumulator adds, fused chains)
    extra_ops = ORFS_EXTRA

    def __init__(self, lib, corner):
        lib = dict(lib)
        lib["tier"] = "synth"
        corner = dict(corner)
        corner["tier"] = "synth"
        super().__init__(lib, corner)
        o = lib.get("orfs") or {}
        if not o.get("flow_dir"):
            raise ValueError(f"{lib['name']}: flow orfs needs orfs.flow_dir")
        self.flow_dir = techlib.path({"_path": lib["_path"]}, o["flow_dir"]) \
            if not os.path.isabs(o["flow_dir"]) else o["flow_dir"]
        self.task = o.get("synth_task", "synth")
        self.pkg = o.get("package", "rungs")
        self.override = o.get("pdk_override")
        self.period = int(lib.get("abc_period_ps", 1000))
        self.tools = ("dfm", "sta")
        self._fold = {}

    # -- synthesis ---------------------------------------------------------

    def _flow(self, name, text, out):
        """Synthesize module text ``text`` as design ``name``; copy netlist and
        stat report to ``out``; the exit status."""
        dd = os.path.join(self.flow_dir, "designs", name)
        with _LOCK:
            os.makedirs(dd, exist_ok=True)
            with open(os.path.join(dd, f"{name}.v"), "w") as fp:
                fp.write(text)
            with open(os.path.join(dd, "constraint.sdc"), "w") as fp:
                fp.write(_SDC.format(name=name, period=self.period))
            cmd = ["dfm", "run", self.task, "-D", f"{self.pkg}.design={name}",
                   "-D", f"{self.pkg}.clock_period_ps={self.period}"]
            if self.override:
                cmd[3:3] = ["--override", self.override]
            st = _run(cmd, os.path.join(out, "synth.log"), self.flow_dir)
            rd = os.path.join(self.flow_dir, "rundir", f"{self.pkg}.{self.task}")
            try:
                if st == 0:
                    with open(os.path.join(rd, "results", "1_2_yosys.v")) as fp:
                        net = fp.read()
                    if not re.search(rf"^module {re.escape(name)}\b", net, re.M):
                        return 1        # a stale netlist: the flow did not run
                    with open(os.path.join(out, "net.v"), "w") as fp:
                        fp.write(re.sub(rf"^module {re.escape(name)}\b", "module char_top",
                                        net, flags=re.M))
                    shutil.copy(os.path.join(rd, "reports", "synth_stat.txt"),
                                os.path.join(out, "stat.txt"))
                    for f in ("abc_run.script",):
                        p = os.path.join(rd, "objects", f)
                        if os.path.isfile(p):
                            shutil.copy(p, out)
            finally:
                shutil.rmtree(dd, ignore_errors=True)
            return st

    def synth(self, d, reuse=False):
        if reuse and all(os.path.isfile(os.path.join(d, f)) for f in ("stat.txt", "net.v")):
            return 0
        with open(os.path.join(d, "char.sv")) as fp:
            text = fp.read()
        name = "zc_" + re.sub(r"\W", "_", os.path.basename(os.path.abspath(d)))
        text = re.sub(r"^module char_top\b", f"module {name}", text, flags=re.M)
        return self._flow(name, text, d)

    # -- area --------------------------------------------------------------

    @staticmethod
    def stat(d):
        """``(total, sequential, {cell: count})`` (µm²) from ``d/stat.txt``."""
        with open(os.path.join(d, "stat.txt")) as fp:
            text = fp.read()
        tot = float(_STAT_TOTAL.findall(text)[-1][1])
        m = _STAT_SEQ.search(text)
        seq = float(m.group(1)) if m else 0.0
        cells = {}
        for n, a, c in re.findall(r"^\s+(\d+)\s+([\d.]+)\s+(\S+)\s*$", text, re.M):
            cells[c] = int(n)
        return tot, seq, cells

    def fold_area(self, d, wy):
        """The combinational area (µm²) of the fold after a ``wy``-bit ``y_q``."""
        if wy not in self._fold:
            from ..ops import design
            work = os.path.join(os.path.dirname(os.path.abspath(d)), f"_fold_{wy}")
            os.makedirs(work, exist_ok=True)
            # an add whose result is a copy of the operand bits: only the fold
            text = design("add", wy)[0]
            text = re.sub(r"y_q <= [^;]+;", "y_q <= i0;", text)
            text = text.replace("module char_top", f"module zc_fold_{wy}")
            if not os.path.isfile(os.path.join(work, "stat.txt")):
                if self._flow(f"zc_fold_{wy}", text, work) != 0:
                    raise RuntimeError(f"fold design {wy} failed ({work}/synth.log)")
            tot, seq, _ = self.stat(work)
            self._fold[wy] = tot - seq
        return self._fold[wy]

    def area(self, d, ins, wy):
        tot, seq, cells = self.stat(d)
        area = max(0.0, tot - seq - self.fold_area(d, wy))
        ref = self.ref_area()
        if ref:
            area = area / ref
        return round(area, 3), cells

    def versions(self, work):
        out = super().versions(work)
        out["flow"] = "orfs"
        return out
