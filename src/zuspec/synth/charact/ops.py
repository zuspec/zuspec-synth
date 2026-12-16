"""The characterization designs, the same on every target.

For each (operator, size), a small register-to-register design: a serial shift
chain feeds the operand registers, the operator drives one result register
`y_q`, and a pipelined XOR fold takes `y_q` to a pin. A target times the path
into `y_q`; the fold is not the operator's.
"""
import random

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
# ops a target measures only when it asks for them (Target.extra_ops):
# mux1 is mux with 1-bit data, for a width-aware select cost
EXTRA_OPS = [
    ("mux1", [2, 4, 8, 16, 32]),
    # asymmetric multiply, full product: mul<n> is x bits times n bits
    ("mul4", [16, 32]),
    ("mul8", [16, 32]),
    ("mul16", [32]),
    # add/sub with a carry-in bit
    ("addc", [8, 16, 32, 64]),
    ("subc", [8, 16, 32, 64]),
    # more add widths (accumulators); the fit merges them into 'add' (MERGE)
    ("addw", [20, 24, 40, 48]),
    # fused chains: a*b+c (x bits), (a+b) < c, acc + a * n-bit slice (x bits)
    ("mac", [8, 16, 32]),
    ("addult", [8, 16, 32]),
    ("pp4", [16, 32]),
    ("pp8", [16, 32]),
]
# extra ops whose points belong to another model op
MERGE = {"addw": "add"}
# the extra ops the full-synthesis (orfs) target measures
ORFS_EXTRA = tuple(op for op, _ in EXTRA_OPS)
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
    if op in ("add", "sub", "mul", "addw"):
        ins, wy = [x, x], x
        sv = {"add": "+", "sub": "-", "mul": "*", "addw": "+"}[op]
        expr = f"i0 {sv} i1"
    elif op in ("mul4", "mul8", "mul16"):
        n = int(op[3:])
        ins, wy = [x, n], x + n
        expr = f"{{{n}'d0, i0}} * {{{x}'d0, i1}}"
    elif op in ("addc", "subc"):
        ins, wy = [x, x, 1], x
        expr = "i0 + i1 + {%d'd0, i2}" % (x - 1) if op == "addc" else \
            "i0 - i1 - {%d'd0, i2}" % (x - 1)
    elif op == "mac":
        ins, wy = [x, x, x], x
        expr = "i0 * i1 + i2"
    elif op == "addult":
        ins, wy = [x, x, x], 1
        expr = "(i0 + i1) < i2"
    elif op in ("pp4", "pp8"):
        n = int(op[2:])
        ins, wy = [x, n, x], x
        expr = f"i2 + i0 * {{{x - n}'d0, i1}}"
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
    elif op in ("mux", "mux1"):
        sw, dw = _clog2(x), MUX_W if op == "mux" else 1
        ins, wy = [dw] * x + [sw], dw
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


def select(spec="", extra=()):
    """The (op, x) jobs for ``spec``: 'op:x,op,...' (an op alone: all its sizes).

    ``extra`` names :data:`EXTRA_OPS` that the default (empty) spec includes."""
    ops = OPS + [(op, xs) for op, xs in EXTRA_OPS if op in extra]
    if not spec:
        return [(op, x) for op, xs in ops for x in xs]
    known = dict(OPS + EXTRA_OPS)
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
