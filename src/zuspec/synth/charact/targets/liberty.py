"""ASIC flow: yosys + ``abc -liberty`` synthesis, OpenSTA timing.

Synthesis splits the operator's logic (everything between the ``src``
registers and ``y_q``) into its own module, ``op_core``, before mapping, so
its area is ``op_core``'s cell area in the ``stat -liberty`` report and the
fold never counts. ABC maps for minimum delay (``-D abc_period_ps``).

Timing tiers (the techlib's or the run's ``tier``):

- ``place`` (default): OpenROAD floorplan + global placement +
  ``estimate_parasitics -placement``, then STA; needs the techlib's
  ``placement`` (LEFs, site, RC script; ``rc_env``, set as ``::env`` before it,
  for ORFS scripts that read e.g. ``CORNER``; a corner's ``rc_env`` adds to it).
- ``synth``: OpenSTA on the netlist, zero wire load.

Techlib keys: the corner's ``liberty`` files, ``dont_use``, ``tie``,
``driver_cell``, ``load_cell``, ``adder_map`` (applied with
``use_adder_map: true``), ``prefix_adder`` (a yosys ``+/choices`` carry map,
e.g. ``kogge-stone``; default ripple), ``abc_period_ps``, ``placement``; files are found with :func:`..techlib.path`. Areas are in
µm², or in ``area_ref`` cells when that names a cell of the library.
"""
import glob
import json
import os
import re
import subprocess

from .. import report, techlib
from .base import Target

PERIOD_NS = 100.0


def _run(cmd, log, cwd):
    with open(log, "w") as fp:
        return subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, cwd=cwd).returncode


def _cell_pin(spec):
    cell, _, pin = spec.partition("/")
    return cell, pin


class LibertyTarget(Target):
    # cells are per bit: a 1-bit select costs far less than MUX_W bits sharing one select
    extra_ops = ("mux1",)

    def __init__(self, lib, corner):
        super().__init__(lib, corner)
        self.tier = corner.get("tier") or lib.get("tier") or "place"
        if self.tier not in ("synth", "place"):
            raise ValueError(f"{lib['name']}: tier {self.tier!r} (synth or place)")
        if self.tier == "place" and not lib.get("placement"):
            raise ValueError(f"{lib['name']}: tier place needs the techlib's placement")
        self.tools = ("yosys", "openroad" if self.tier == "place" else "sta")
        self.libs = [techlib.path(lib, p) for p in corner.get("liberty") or []]
        if not self.libs:
            raise ValueError(f"{lib['name']}: corner {corner['name']} has no liberty files")

    # -- synthesis ---------------------------------------------------------

    def synth_script(self):
        """The yosys script that maps ``char.sv`` to ``net.v`` and ``stat.json``."""
        lib = self.lib
        libs = " ".join(f"-liberty {p}" for p in self.libs)
        du = " ".join(f"-dont_use {c}" for c in lib.get("dont_use", []))
        lines = [
            "read_verilog -sv char.sv",
            "hierarchy -top char_top",
            "proc; opt_clean",
            # the operator: the cone into y_q's flops, stopping at flops
            "select -set yq w:y_q %ci1:+$dff[Q] c:* %i",
            "select -set op @yq %ci1:+$dff[D] %ci*:-$dff @yq %d c:* %i",
            "submod -name op_core @op",
            "synth -top char_top -run :fine",
        ]
        if lib.get("prefix_adder"):
            # e.g. kogge-stone: a yosys +/choices map for the carry ($lcu) cells
            lines.append(f"techmap -map +/choices/{lib['prefix_adder']}.v -map +/techmap.v")
        lines.append("synth -top char_top -run fine:check")
        if lib.get("adder_map") and lib.get("use_adder_map"):
            # as ORFS: full adders found in the gate netlist -> the library's
            lines += ["extract_fa", f"techmap -map {techlib.path(lib, lib['adder_map'])}",
                      "techmap", "opt -fast -purge"]
        lines += [
            f"dfflibmap {libs} {du}".rstrip(),
            f"abc -D {lib.get('abc_period_ps', 1000)} {libs} {du}".rstrip(),
        ]
        tie = lib.get("tie") or {}
        if tie:
            hc, hp = _cell_pin(tie["hi"])
            lc, lp = _cell_pin(tie["lo"])
            lines.append(f"hilomap -singleton -hicell {hc} {hp} -locell {lc} {lp}")
        lines += ["setundef -zero", "opt_clean -purge",
                  f"tee -q -o stat.json stat {libs} -json",
                  "write_verilog -noattr -noexpr -nohex -nodec net.v"]
        return "\n".join(lines) + "\n"

    def synth(self, d, reuse=False):
        if reuse and all(os.path.isfile(os.path.join(d, f)) for f in ("stat.json", "net.v")):
            return 0
        with open(os.path.join(d, "synth.ys"), "w") as fp:
            fp.write(self.synth_script())
        return _run(["yosys", "-s", "synth.ys"], os.path.join(d, "synth.log"), d)

    # -- timing ------------------------------------------------------------

    def sta_script(self, seed):
        """The OpenSTA (tier synth) or OpenROAD (tier place) script."""
        lib = self.lib
        lines = []
        if self.tier == "place":
            pl = lib["placement"]
            lines.append(f"read_lef {techlib.path(lib, pl['tech_lef'])}")
            lines += [f"read_lef {techlib.path(lib, p)}" for p in pl.get("cell_lef", [])]
        lines += [f"read_liberty {p}" for p in self.libs]
        # commands and reports in ns whatever the library's unit (asap7: ps)
        lines += ["set_cmd_units -time ns", "read_verilog net.v", "link_design char_top",
                  f"create_clock -name clk -period {PERIOD_NS} [get_ports clk]"]
        if lib.get("driver_cell"):
            lines.append(f"set_driving_cell -lib_cell {lib['driver_cell']} [get_ports din]")
        if lib.get("load_cell"):
            c, p = _cell_pin(lib["load_cell"])
            lines.append(f"set_load [get_property [lindex [get_lib_pins */{c}/{p}] 0] "
                         "capacitance] [get_ports dout]")
        if self.tier == "place":
            pl = lib["placement"]
            env = {**(pl.get("rc_env") or {}), **(self.corner.get("rc_env") or {})}
            lines += [f"initialize_floorplan -utilization 30 -aspect_ratio 1 "
                      f"-core_space 2 -site {pl['site']}"]
            lines += [f"set ::env({k}) {{{v}}}" for k, v in sorted(env.items())]
            lines += [
                      f"source {techlib.path(lib, pl['rc'])}" if pl.get("rc") else "",
                      f"global_placement -skip_io -random_seed {seed}",
                      "estimate_parasitics -placement",
                      # buffer high-fanout nets (mux selects) as ORFS's
                      # resize step does; the buffers count in the op path
                      "repair_design",
                      "estimate_parasitics -placement"]
        lines += [
            "proc zsp_drivers {nets} { get_cells -of_objects "
            '[get_pins -of_objects [get_nets -quiet $nets] -filter "direction == output"] }',
            # a 1-bit y_q drives dout directly and takes its name
            "set yq [zsp_drivers {y_q*}]",
            "if {[llength $yq] == 0} { set yq [zsp_drivers dout] }",
            "set names {}; foreach c $yq { lappend names [get_full_name $c] }",
            'puts "zsp-yq: [lsort $names]"',
            "report_checks -path_delay max -to $yq -fields {input_pin} -digits 4",
        ]
        return "\n".join(l for l in lines if l) + "\n"

    def time(self, d, seed, reuse=False):
        tag = f"{self.corner['name']}_{self.tier}_seed{seed}"
        rep = os.path.join(d, f"{tag}.log")
        if not (reuse and os.path.isfile(rep)):
            tcl = f"{tag}.tcl"
            with open(os.path.join(d, tcl), "w") as fp:
                fp.write(self.sta_script(seed))
            exe = self.tools[1]
            cmd = [exe, "-no_init", "-exit", tcl]
            if _run(cmd, rep, d) != 0:
                return None
        with open(rep) as fp:
            return report.sta_text(fp.read(), seed)

    # -- provenance and area -----------------------------------------------

    def versions(self, work):
        out = {}
        pats = {"yosys": (r"\bYosys (\d\S*)", "synth.log"),
                "opensta": (r"\bOpenSTA (\d\S*)", "*_seed*.log"),
                "openroad": (r"\bOpenROAD (v?\d\S*)", "*_seed*.log")}
        for tool, (pat, name) in pats.items():
            for log in sorted(glob.glob(os.path.join(work, "*", name)))[:1]:
                with open(log, errors="replace") as fp:
                    m = re.search(pat, fp.read())
                if m:
                    out[tool] = m.group(1)
        out["tier"] = self.tier
        out["abc_period_ps"] = self.lib.get("abc_period_ps", 1000)
        return out

    def area(self, d, ins, wy):
        with open(os.path.join(d, "stat.json")) as fp:
            st = json.load(fp)
        mods = {k.lstrip("\\"): v for k, v in st["modules"].items()}
        op = mods.get("op_core") or {}
        area = op.get("area", 0.0)
        cells = dict(op.get("num_cells_by_type", {}))
        ref = self.ref_area()
        if ref:
            area = area / ref
        return round(area, 3), cells

    def cell_area(self, cell):
        """The area of ``cell``, from the first of the corner's liberty files that has it."""
        for path in self.libs:
            area = report.liberty_area(path, cell)
            if area is not None:
                return area
        return None

    def ref_area(self):
        """The area of the techlib's ``area_ref`` cell, read from the liberty files."""
        ref = self.lib.get("area_ref")
        if not isinstance(ref, str):
            return None
        return self.cell_area(ref)

    def reg_area(self):
        """One register bit: the techlib's ``reg_cell`` (a plain D flip-flop)
        in ``area_ref`` cells, or None when it names none."""
        cell, ref = self.lib.get("reg_cell"), self.ref_area()
        area = self.cell_area(cell) if isinstance(cell, str) else None
        if not area or not ref:
            return None
        return round(area / ref, 3)
