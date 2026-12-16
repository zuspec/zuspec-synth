"""Measured rows -> the :class:`zuspec.synth.proc.delay.DelayModel` dict."""
import statistics

from ..proc.delay import FORMAT, VERSION
from .ops import EXTRA_OPS, MERGE, OPS, TABLE_W


# extra ops that grow linearly with x (carry chains, multipliers)
LINEAR_EXTRA = ("mul4", "mul8", "mul16", "addc", "subc", "mac", "addult", "pp4", "pp8")


def fit(rows, lib, corner, seeds, provenance=None, distribution="public", area_ref=None,
        reg_area=None):
    """The version 2 model (delay in ps, area in the techlib's unit) from
    :func:`..measure` rows; ``provenance`` is copied in as is. ``area_ref``:
    the unit cell's area (µm²) when the techlib names a cell; ``reg_area``:
    one register bit in area units (else the techlib's ``reg_area``)."""
    allr = [r for v in rows.values() for r in v["runs"]]
    c2q = statistics.median(r["clk_to_q"] for r in allr)
    setup = statistics.median(r["setup"] for r in allr)
    route = statistics.median([r["wire_out"] for r in allr] + [r["wire_in"] for r in allr])
    asic = lib.get("kind") == "asic"

    def op_ps(r):
        ns = r["op_ns"]
        if asic:
            # an ASIC launch flop slowed by the op's input load (unbuffered
            # select fan-out) is the op's cost, not the register's
            ns += statistics.median(max(0.0, x["clk_to_q"] - c2q) for x in r["runs"])
        return round(1000 * max(0.0, ns))

    model_ops = {}
    for op, xs in OPS + EXTRA_OPS:
        if op in MERGE:
            continue
        pts = []
        srcs = [(op, xs)] + [(m, mx) for m, mx in EXTRA_OPS if MERGE.get(m) == op]
        for o, oxs in srcs:
            for x in oxs:
                r = rows.get(f"{o}:{x}")
                if r is None:
                    continue
                pts.append([x, op_ps(r), r["area"]])
        pts.sort()
        if op in ("and", "or", "xor"):
            # wider fan-ins: the reduction of that many bits (same logic per bit)
            have = {p[0] for p in pts}
            pts += [[x, op_ps(rows[f"red{op}:{x}"]), 0]
                    for x in (16, 32, 64) if x not in have and f"red{op}:{x}" in rows]
            pts.sort()
        if not pts:
            continue
        # routing noise can make a larger size measure faster: never model it so
        for p, q in zip(pts, pts[1:]):
            q[1] = max(q[1], p[1])
        key = {"mux": "ite", "mux1": "ite1"}.get(op, op)
        by = ("fanin" if op in ("and", "or", "xor", "redor", "redand", "redxor")
              else "inputs" if op in ("mux", "mux1", "table") else "width")
        model_ops[key] = {"by": by, "points": pts}
        # trees (shifters, selects, reductions, eq) grow with log2 of their
        # size; carry chains (add, sub, ult, slt), mul and tables linearly
        if op not in ("add", "sub", "ult", "slt", "mul", "table") + LINEAR_EXTRA:
            model_ops[key]["scale"] = "log2"
    lut_k = lib.get("lut_k", 0)
    bitwise = [r["op_ns"] for k, r in rows.items() if k.startswith(("and:", "or:", "xor:"))]
    desc = lib.get("description", lib["name"]).format(**corner)
    return {
        "format": FORMAT, "version": VERSION,
        "name": corner["model"],
        "target": {"kind": lib.get("kind", "fpga" if lut_k else "asic"),
                   "techlib": lib["name"], "corner": corner["name"]},
        "units": "ps",
        "area_units": lib.get("area_units", "lut4"),
        "area_ref": area_ref if area_ref is not None else lib.get("area_ref", 1),
        "comment": ("%s, seeds %s. "
                    "Op delays exclude the routing hop into the operator ('wire'). "
                    "'ite' is by mux inputs, 'table' by inputs (%d outputs). "
                    "Tree-shaped ops interpolate on log2(x), carry chains, mul and "
                    "tables on x." % (desc, ",".join(map(str, seeds)), TABLE_W)),
        "clk_to_q": round(1000 * c2q),
        "setup": round(1000 * setup),
        "wire": round(1000 * route),
        # LUT packing of bitwise/select cones (zuspec.synth.proc.timing): a cone
        # with at most lut_k inputs per output bit is one LUT of lut_delay
        "lut_k": lut_k,
        "lut_delay": round(1000 * min(bitwise)) if lut_k and bitwise else 0,
        "margin": 0,
        "reg": {"area": reg_area if reg_area is not None else lib.get("reg_area", 0)},
        "ops": model_ops,
        "provenance": dict(provenance or {}),
        "distribution": distribution,
    }
