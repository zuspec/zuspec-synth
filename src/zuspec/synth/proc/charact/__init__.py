"""ECP5 operator characterization for the delay model (:mod:`..delay`).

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


def design(op, x):
    """SV source for one characterization design: (text, operand widths, y width)."""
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
    lines = ["module char_top(input clk, input din, output dout);"] + pre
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
    model_ops = {}
    for op, xs in OPS:
        pts = []
        for x in xs:
            r = rows.get(f"{op}:{x}")
            if r is None:
                continue
            pts.append([x, round(1000 * max(0.0, r["op_ns"])), area(r)])
        if op in ("and", "or", "xor"):
            # wider fan-ins: the reduction of that many bits (same logic per bit)
            have = {p[0] for p in pts}
            pts += [[x, round(1000 * max(0.0, rows[f"red{op}:{x}"]["op_ns"])), 0]
                    for x in (16, 32, 64) if x not in have and f"red{op}:{x}" in rows]
            pts.sort()
        if not pts:
            continue
        # routing noise can make a larger size measure faster: never model it so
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
