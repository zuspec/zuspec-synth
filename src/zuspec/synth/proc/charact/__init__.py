"""Operator characterization for the delay model (:mod:`..delay`): ECP5 or sky130hd.

For each (operator, size), a small register-to-register design: a serial shift
chain feeds the operand registers, the operator drives one result register
`y_q`, and a pipelined XOR fold (one LUT per stage) takes `y_q` to a pin. yosys
`synth_lattice -family ecp5` and nextpnr-ecp5 (`--report`) run on it for
several seeds. From the critical path into `y_q`:

    op delay = total - clk-to-q - setup - routing out of the source register
               - routing into y_q

LUT4 packing: `lut_k` 4, `lut_delay` the 2-input and/or/xor (one LUT).

The model is then: a path is clk-to-q + one `wire` hop before every operator
and one into the end register + the op delays + setup. `wire` is the median of
the two outer routing hops over every run. Routing inside an operator (a carry
chain, the levels of a wide mux) stays in its op delay. In a large design the
hops are longer; `wire` is the parameter to calibrate.

Ported from fw-picorv32 `syn/char/characterize.py`; adds `table` (a fixed
pseudo-random truth table of k inputs, by inputs) and wider XOR trees.

Usage::

    python -m zuspec.synth.proc.charact [-j 8] [--speed 6] [--seeds 1,2,3]
        [--ops add:8,table,...] [-w workdir] [-o outdir]

Writes <out>/measure-s<speed>.json (every run) and <out>/ecp5-s<speed>.json
(the model data, the format of :class:`..delay.DelayModel`). The work
directory (yosys/nextpnr output) defaults to $TMPDIR/zsp-charact-s<speed>.

ASIC (``--target sky130hd``): the same designs without the XOR fold (y_q drives
the output port), synthesized as the fw-hdl ASIC flow does (yosys ``synth
-flatten``, ``dfflibmap`` and ``abc -D <period> -liberty`` on the sky130hd tt
1.8V liberty), then OpenROAD ``repair_design`` + ``repair_timing -setup`` with
no placement (``--no-buffer``: plain OpenSTA) and the worst path into y_q::

    op delay = arrival at y_q/D - clk_to_q

``clk_to_q`` and ``setup`` are the medians of the dfxtp's on those paths (so
the extra Q delay of a heavily loaded source, e.g. a select bit driving a
32-bit mux, is the operator's: its inputs are that load); wire
0 (no placement: the liberty wire-load model is inside the op delays); lut_k
0; area the operator's cells in um^2. Needs $IVPM_PACKAGES (the PDK) and
yosys, openroad/sta on PATH::

    python -m zuspec.synth.proc.charact --target sky130hd [--period 6] [--no-buffer]
        [--ops ...] [-w workdir] [-o outdir]

writes <out>/measure-sky130hd.json and <out>/sky130hd-tt.json.
"""
import concurrent.futures as cf
import json
import os
import random
import statistics
import subprocess

# (op, x values). x is the width, or the fan-in for bitwise/reductions, or the
# number of inputs for mux and table.
OPS = [
    ("add", [8, 16, 32, 64]),
    ("sub", [8, 16, 32, 64]),
    ("eq", [8, 16, 32]),
    ("ult", [8, 16, 32]),
    ("slt", [8, 16, 32]),
    ("and", [2, 4, 8]),
    ("or", [2, 4, 8]),
    ("xor", [2, 4, 8, 16, 32]),
    ("mux", [2, 4, 8, 16, 32]),
    ("table", [3, 4, 5, 6]),
    ("shl", [8, 16, 32]),
    ("lshr", [8, 16, 32]),
    ("ashr", [8, 16, 32]),
    ("redor", [8, 16, 32, 64]),
    ("redand", [8, 16, 32, 64]),
    ("redxor", [8, 16, 32, 64]),
    ("mul", [8, 16, 32]),
]
# the operators whose x is a fan-in; their data words are this wide
FANIN_W = 8
MUX_W = 32
# a table drives this many output bits, each its own function of the k inputs
TABLE_W = 8
TABLE_SEED = 0x5eed


def _clog2(n):
    return max(1, (n - 1).bit_length())


def _tables(k):
    """TABLE_W fixed truth tables of k inputs (2**k bits each), none constant."""
    rng = random.Random(TABLE_SEED + k)
    full = (1 << (1 << k)) - 1
    out = []
    while len(out) < TABLE_W:
        t = rng.getrandbits(1 << k)
        if 0 < t < full:
            out.append(t)
    return out


def design(op, x, fold=True):
    """SV source for one characterization design: (text, operand widths, y width).

    With ``fold`` (FPGA: few pins) a pipelined XOR fold takes y_q to one pin;
    without (ASIC) y_q drives the output port ``dout`` directly."""
    pre = []
    if op in ("add", "sub", "mul"):
        ins, wy = [x, x], x
        sv = {"add": "+", "sub": "-", "mul": "*"}[op]
        expr = f"i0 {sv} i1"
    elif op in ("eq", "ult"):
        ins, wy = [x, x], 1
        expr = "i0 == i1" if op == "eq" else "i0 < i1"
    elif op == "slt":
        ins, wy = [x, x], 1
        expr = "$signed(i0) < $signed(i1)"
    elif op in ("and", "or", "xor"):
        ins, wy = [FANIN_W] * x, FANIN_W
        sv = {"and": "&", "or": "|", "xor": "^"}[op]
        expr = f" {sv} ".join(f"i{k}" for k in range(x))
    elif op == "mux":
        sw = _clog2(x)
        ins, wy = [MUX_W] * x + [sw], MUX_W
        # a balanced tree of 2:1 selects on the select bits, as the lowering builds
        def tree(lo, n, bit):
            if n == 1:
                return f"i{lo}"
            h = n // 2
            return f"(i{x}[{bit}] ? {tree(lo + h, n - h, bit - 1)} : {tree(lo, h, bit - 1)})"
        expr = tree(0, x, sw - 1)
    elif op == "table":
        ins, wy = [x], TABLE_W
        n = 1 << x
        for j, t in enumerate(_tables(x)):
            pre.append(f"  localparam [{n - 1}:0] T{j} = {n}'h{t:x};")
        expr = "{" + ", ".join(f"T{j}[i0]" for j in reversed(range(TABLE_W))) + "}"
    elif op in ("shl", "lshr", "ashr"):
        ins, wy = [x, _clog2(x)], x
        expr = {"shl": "i0 << i1", "lshr": "i0 >> i1",
                "ashr": "$unsigned($signed(i0) >>> i1)"}[op]
    elif op in ("redor", "redand", "redxor"):
        ins, wy = [x], 1
        expr = {"redor": "|i0", "redand": "&i0", "redxor": "^i0"}[op]
    else:
        raise ValueError(op)
    nin = sum(ins)
    dout = "dout" if fold else f"[{wy - 1}:0] dout"
    lines = [f"module char_top(input clk, input din, output {dout});"] + pre
    if nin > 1:
        lines += [f"  reg [{nin - 1}:0] src;",
                  f"  always @(posedge clk) src <= {{src[{nin - 2}:0], din}};"]
    else:
        lines += ["  reg [0:0] src;", "  always @(posedge clk) src <= din;"]
    pos = 0
    for k, w in enumerate(ins):
        lines.append(f"  wire [{w - 1}:0] i{k} = src[{pos + w - 1}:{pos}];")
        pos += w
    lines.append(f"  reg [{wy - 1}:0] y_q;")
    lines.append(f"  always @(posedge clk) y_q <= {expr};")
    if not fold:
        lines += ["  assign dout = y_q;", "endmodule"]
        return "\n".join(lines) + "\n", ins, wy
    # pipelined XOR fold, 4 bits per LUT per stage
    cur, n, st = "y_q", wy, 0
    while n > 1:
        m = (n + 3) // 4
        lines.append(f"  reg [{m - 1}:0] f{st};")
        lines.append("  always @(posedge clk) begin")
        for j in range(m):
            hi = min(n, 4 * j + 4) - 1
            lines.append(f"    f{st}[{j}] <= ^{cur}[{hi}:{4 * j}];")
        lines.append("  end")
        cur, n, st = f"f{st}", m, st + 1
    lines.append(f"  assign dout = {cur}[0];")
    lines.append("endmodule")
    return "\n".join(lines) + "\n", ins, wy


def select(spec=""):
    """The (op, x) jobs for ``spec``: 'op:x,op,...' (an op alone: all its sizes)."""
    if not spec:
        return [(op, x) for op, xs in OPS for x in xs]
    known = dict(OPS)
    jobs = []
    for item in spec.split(","):
        op, _, x = item.strip().partition(":")
        if op not in known:
            raise ValueError(f"unknown op {op!r} (known: {', '.join(known)})")
        jobs += [(op, int(x))] if x else [(op, v) for v in known[op]]
    return jobs


def _key(key):
    op, x = key.split(":")
    return op, int(x)


def _run(cmd, log, cwd):
    with open(log, "w") as fp:
        return subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, cwd=cwd).returncode


def synth(work, op, x):
    d = os.path.join(work, f"{op}_{x}")
    os.makedirs(d, exist_ok=True)
    text, _, _ = design(op, x)
    with open(os.path.join(d, "char.sv"), "w") as fp:
        fp.write(text)
    st = _run(["yosys", "-p", "read_verilog -sv char.sv; synth_lattice -top char_top "
               "-family ecp5; tee -q -o stat.json stat -json; write_json net.json"],
              os.path.join(d, "synth.log"), d)
    return d, st


def pnr(d, speed, seed):
    rep = f"s{speed}_seed{seed}.json"
    st = _run(["nextpnr-ecp5", "--85k", "--package", "CABGA381", "--speed", str(speed),
               "--seed", str(seed), "--freq", "400", "--threads", "1", "--json", "net.json",
               "--report", rep, "--detailed-timing-report", "--timing-allow-fail",
               "--lpf-allow-unconstrained"],
              os.path.join(d, f"s{speed}_seed{seed}.log"), d)
    if st != 0:
        return None
    with open(os.path.join(d, rep)) as fp:
        r = json.load(fp)
    for cp in r.get("critical_paths", []):
        segs = cp.get("path", [])
        if not segs:
            continue
        sink = segs[-1].get("to", {}).get("cell", "")
        tot = sum(s.get("delay", 0.0) for s in segs)
        by = {}
        for s in segs:
            by[s["type"]] = by.get(s["type"], 0.0) + s.get("delay", 0.0)
        last_route = next((s.get("delay", 0.0) for s in reversed(segs)
                           if s["type"] == "routing"), 0.0)
        first_route = next((s.get("delay", 0.0) for s in segs
                            if s["type"] == "routing"), 0.0)
        return {"seed": seed, "sink": sink, "to_y": "y_q" in sink, "total": tot,
                "clk_to_q": by.get("clk-to-q", 0.0), "setup": by.get("setup", 0.0),
                "logic": by.get("logic", 0.0), "routing": by.get("routing", 0.0),
                "last_route": last_route, "first_route": first_route,
                "luts": sum(1 for s in segs if s["type"] == "logic")}
    return None


def measure(jobs, work, speed, seeds, j=8, log=print):
    """Synthesize and place-and-route every job; rows per 'op:x' (see :func:`fit`)."""
    os.makedirs(work, exist_ok=True)
    meas, built = {}, {}
    with cf.ThreadPoolExecutor(max_workers=j) as ex:
        for (op, x), (d, st) in zip(jobs, ex.map(lambda jb: synth(work, *jb), jobs)):
            if st != 0:
                log(f"synth failed: {op} {x} ({d}/synth.log)")
                continue
            built[(op, x)] = d
        runs = [(k, d, s) for k, d in built.items() for s in seeds]
        for (k, d, s), r in zip(runs, ex.map(lambda t: pnr(t[1], speed, t[2]), runs)):
            meas.setdefault(f"{k[0]}:{k[1]}", []).append(r)
            if r is None:
                log(f"pnr failed: {k} seed {s}")
    rows = {}
    for key, rs in meas.items():
        ok = [r for r in rs if r]
        if not ok:
            continue
        d = built[_key(key)]
        with open(os.path.join(d, "stat.json")) as fp:
            st = json.load(fp)
        design_ = st.get("design") or next(iter(st["modules"].values()))
        cells = design_.get("num_cells_by_type", {})
        _, ins, wy = design(*_key(key))
        rows[key] = {
            "runs": ok,
            "op_ns": statistics.median(r["total"] - r["clk_to_q"] - r["setup"] - r["last_route"]
                                       - r["first_route"] for r in ok),
            "to_y": all(r["to_y"] for r in ok),
            "lut4": cells.get("LUT4", 0), "ccu2c": cells.get("CCU2C", 0),
            "pfumx": cells.get("PFUMX", 0), "l6mux": cells.get("L6MUX21", 0),
            "mult": cells.get("MULT18X18D", 0),
            # the fold: one LUT per fold register (FFs beyond the shift chain and y_q)
            "fold": sum(n for t, n in cells.items() if t.startswith("TRELLIS_FF"))
                    - sum(ins) - wy,
        }
    return rows


def fit(rows, speed, seeds):
    """The DelayModel dict (delay in ps, area in LUT4 equivalents) from ``rows``."""
    allr = [r for v in rows.values() for r in v["runs"]]
    c2q = statistics.median(r["clk_to_q"] for r in allr)
    setup = statistics.median(r["setup"] for r in allr)
    route = statistics.median([r["last_route"] for r in allr] + [r["first_route"] for r in allr])

    # CCU2C = 2 LUT4s, PFUMX/L6MUX free; the shift chain and y_q have no LUTs and
    # the fold is not the operator's
    def area(r):
        return max(0, r["lut4"] - r["fold"]) + 2 * r["ccu2c"]
    model_ops = _fit_ops(rows, lambda r: round(1000 * max(0.0, r["op_ns"])), area)
    bitwise = [r["op_ns"] for k, r in rows.items() if k.startswith(("and:", "or:", "xor:"))]
    return {
        "name": f"ecp5-s{speed}",
        "units": "ps",
        "comment": ("ECP5 LFE5U-85F speed %d, seeds %s; zuspec.synth.proc.charact. "
                    "Op delays exclude the routing hop into the operator ('wire'). "
                    "'ite' is by mux inputs, 'table' by inputs (%d outputs). "
                    "Tree-shaped ops interpolate on log2(x), carry chains, mul and "
                    "tables on x." % (speed, ",".join(map(str, seeds)), TABLE_W)),
        "clk_to_q": round(1000 * c2q),
        "setup": round(1000 * setup),
        "wire": round(1000 * route),
        # LUT packing of bitwise/select cones (zuspec.synth.proc.timing): a cone
        # with at most lut_k inputs per output bit is one LUT of lut_delay
        "lut_k": 4,
        "lut_delay": round(1000 * min(bitwise)) if bitwise else 0,
        "margin": 0,
        "ops": model_ops,
    }


def _fit_ops(rows, delay, area):
    """The model's "ops": per op, points [x, delay(row), area(row)] over its sizes."""
    model_ops = {}
    for op, xs in OPS:
        pts = []
        for x in xs:
            r = rows.get(f"{op}:{x}")
            if r is None:
                continue
            pts.append([x, delay(r), area(r)])
        if op in ("and", "or", "xor"):
            # wider fan-ins: the reduction of that many bits (same logic per bit)
            have = {p[0] for p in pts}
            pts += [[x, delay(rows[f"red{op}:{x}"]), 0]
                    for x in (16, 32, 64) if x not in have and f"red{op}:{x}" in rows]
            pts.sort()
        if not pts:
            continue
        # noise (routing, sizing) can make a larger size measure faster: never model it so
        for p, q in zip(pts, pts[1:]):
            q[1] = max(q[1], p[1])
        key = "ite" if op == "mux" else op
        by = ("fanin" if op in ("and", "or", "xor", "redor", "redand", "redxor")
              else "inputs" if op in ("mux", "table") else "width")
        model_ops[key] = {"by": by, "points": pts}
        # trees (shifters, selects, reductions, eq) grow with log2 of their
        # size; carry chains (add, sub, ult, slt), mul and tables linearly
        if op not in ("add", "sub", "ult", "slt", "mul", "table"):
            model_ops[key]["scale"] = "log2"
    return model_ops


# ---------------------------------------------------------------- ASIC (sky130hd)
# The fw-hdl ASIC flow (fw-hdl analysis/flows/verilog_axi/ref_reports.sh and
# the buffered STA after it): yosys `synth -flatten`, dfflibmap + abc -D on the
# liberty, then OpenROAD repair_design/repair_timing with no placement (zero
# wire RC) and OpenSTA. Paths: the worst path into a y_q register.
ASIC_PDKS = {
    # name: (pdk dir under $IVPM_PACKAGES, liberty, tie cell, dont_use)
    "sky130hd": ("openroad-pdk-sky130/sky130hd", "lib/sky130_fd_sc_hd__tt_025C_1v80.lib",
                 "sky130_fd_sc_hd__conb_1",
                 "sky130_fd_sc_hd__probe_* sky130_fd_sc_hd__lpflow_* "
                 "sky130_fd_sc_hd__clkdlybuf4s* sky130_fd_sc_hd__clkbuf_16"),
}


def asic_pdk(target, packages=None):
    """(pdk dir, liberty path, tie cell, dont_use) of ``target`` under $IVPM_PACKAGES."""
    packages = packages or os.environ.get("IVPM_PACKAGES", "")
    sub, lib, tie, dont = ASIC_PDKS[target]
    k = os.path.join(packages, sub)
    return k, os.path.join(k, lib), tie, dont


def asic_synth(work, op, x, target, period_ns):
    """yosys on the fold-less design, the flow's recipe; (dir, status)."""
    d = os.path.join(work, f"{op}_{x}")
    os.makedirs(d, exist_ok=True)
    text, _, _ = design(op, x, fold=False)
    with open(os.path.join(d, "char.sv"), "w") as fp:
        fp.write(text)
    _, lib, tie, _ = asic_pdk(target)
    st = _run(["yosys", "-p",
               f"read_verilog -sv char.sv; synth -flatten -top char_top; "
               f"dfflibmap -liberty {lib}; abc -D {round(period_ns * 1000)} -liberty {lib}; "
               f"opt_clean; setundef -zero; "
               f"hilomap -singleton -hicell {tie} HI -locell {tie} LO; "
               f"write_verilog -noattr net.v; tee -q -o stat.json stat -json -liberty {lib}"],
              os.path.join(d, "synth.log"), d)
    return d, st


_SDC = """set clk_period {per}
create_clock -name core_clock -period $clk_period [get_ports clk]
create_clock -name vclk_core_clock -period $clk_period
set_input_delay [expr {{$clk_period * 0.2}}] -clock vclk_core_clock [all_inputs -no_clocks]
set_output_delay [expr {{$clk_period * 0.2}}] -clock vclk_core_clock [all_outputs]
"""

# the y_q registers (by the net on their Q), picked before any repair renames nets
_ENDS = """set yq {}
foreach c [all_registers -cells] {
  foreach p [get_pins -of_objects $c -filter "direction==output"] {
    set n [get_nets -of_objects $p]
    if {$n ne "" && [string match "y_q*" [get_full_name $n]]} { lappend yq $c }
  }
}
"""


def asic_sta(d, target, period_ns, buffered=True):
    """STA of the worst path into y_q: a run row, or None."""
    k, lib, _, dont = asic_pdk(target)
    with open(os.path.join(d, "char.sdc"), "w") as fp:
        fp.write(_SDC.format(per=period_ns))
    tcl = []
    if buffered:
        tcl += [f"read_lef {k}/lef/sky130_fd_sc_hd.tlef",
                f"read_lef {k}/lef/sky130_fd_sc_hd_merged.lef"]
    tcl += [f"read_liberty {lib}", "read_verilog net.v", "link_design char_top",
            "read_sdc char.sdc", _ENDS]
    if buffered:
        tcl += [f"source {k}/setRC.tcl", f"set_dont_use {{{dont}}}",
                "set_max_fanout 16 [current_design]", "repair_design",
                "repair_timing -setup -skip_pin_swap"]
    tcl += ["set ends {}",
            "foreach c $yq { lappend ends [get_pins -of_objects $c -filter \"direction==input\"] }",
            "report_checks -to [concat {*}$ends] -path_delay max -format json > sta.json",
            "report_checks -to [concat {*}$ends] -path_delay max > sta.txt",
            "exit"]
    with open(os.path.join(d, "sta.tcl"), "w") as fp:
        fp.write("\n".join(tcl) + "\n")
    tool = "openroad" if buffered else "sta"
    st = _run([tool, "-no_init", "-no_splash", "-exit", "sta.tcl"],
              os.path.join(d, "sta.log"), d)
    js = os.path.join(d, "sta.json")
    if st != 0 or not os.path.isfile(js):
        return None
    with open(js) as fp:
        chk = json.load(fp)["checks"][0]
    src = chk["source_path"]
    q, dd = src[0]["arrival"], src[-1]["arrival"]
    cells = {p["instance"] for p in src[1:-1]}
    return {"total": 1e9 * dd, "clk_to_q": 1e9 * q, "setup": 1e9 * chk.get("margin", 0.0),
            "start": chk["startpoint"], "end": chk["endpoint"],
            "to_y": True, "cells": len(cells),
            "drive": src[0]["cell"]}


def asic_measure(jobs, work, target, period_ns, buffered=True, j=8, log=print):
    """Synthesize and time every job; rows per 'op:x' (see :func:`asic_fit`)."""
    os.makedirs(work, exist_ok=True)
    rows = {}

    def one(jb):
        d, st = asic_synth(work, *jb, target, period_ns)
        if st != 0:
            return jb, d, "synth", None
        r = asic_sta(d, target, period_ns, buffered)
        return jb, d, "sta", r
    with cf.ThreadPoolExecutor(max_workers=j) as ex:
        for (op, x), d, stage, r in ex.map(one, jobs):
            if r is None:
                log(f"{stage} failed: {op} {x} ({d})")
                continue
            with open(os.path.join(d, "stat.json")) as fp:
                st = json.load(fp)
            dsg = st.get("design") or next(iter(st["modules"].values()))
            rows[f"{op}:{x}"] = {
                "runs": [r],
                "op_ns": r["total"] - r["clk_to_q"],
                "to_y": True,
                # area of the operator: everything but the registers (um^2)
                "area": float(dsg.get("area", 0.0)) - float(dsg.get("sequential_area", 0.0)),
                "cells": r["cells"],
            }
    return rows


def asic_fit(rows, target, period_ns, buffered=True):
    """The DelayModel dict (delay in ps, area in um^2) from :func:`asic_measure` rows."""
    allr = [r for v in rows.values() for r in v["runs"]]
    c2q = statistics.median(r["clk_to_q"] for r in allr)
    setup = statistics.median(r["setup"] for r in allr)
    # the operator's delay from a nominally loaded register: the extra Q delay
    # of its loaded source is the operator's input load
    model_ops = _fit_ops(rows, lambda r: round(1000 * max(0.0, r["runs"][0]["total"] - c2q)),
                         lambda r: round(max(0.0, r["area"]), 1))
    how = ("OpenROAD repair_design + repair_timing -setup (no placement: liberty wire-load "
           "model, no RC estimate), "
           "then OpenSTA" if buffered else "OpenSTA, unbuffered (no repair)")
    return {
        "name": f"{target}-tt",
        "units": "ps",
        "comment": ("%s tt 1.8V 25C (sky130_fd_sc_hd__tt_025C_1v80), zuspec.synth.proc.charact "
                    "--target %s: yosys synth -flatten, dfflibmap, abc -D %d -liberty; %s at "
                    "a %g ns clock. Op delay = arrival at the y_q D pin - clk_to_q, so the "
                    "extra Q delay of a source loaded by the operator (a select bit, a shift "
                    "amount) is in the op; clk_to_q and setup are the medians of the dfxtp's "
                    "on those paths. No placement: wire 0 (the liberty wire-load model is in "
                    "the op delays). Small sizes are noisy (abc picks other structures; "
                    "delays are made monotone in x). "
                    "No LUTs: lut_k 0. Area: um^2 of the operator's cells (yosys stat "
                    "-liberty, before buffering). 'ite' is by mux inputs (%d-bit words), "
                    "'table' by inputs (%d outputs). Tree-shaped ops interpolate on log2(x), "
                    "carry chains, mul and tables on x."
                    % (target, target, round(period_ns * 1000), how, period_ns, MUX_W, TABLE_W)),
        "clk_to_q": round(1000 * c2q),
        "setup": round(1000 * setup),
        "wire": 0,
        "lut_k": 0,
        "lut_delay": 0,
        "margin": 0,
        "ops": model_ops,
    }
