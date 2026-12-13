"""Checks on fitted delay models: ``check``, ``compare`` and ``backtest``.

The CLI subcommands of the same names (``python -m zuspec.synth.charact``) print
what these return.
"""
import json
import os
import pickle

from ..proc.delay import DelayModel

SCHEMA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schemas",
                      "delay-model.json")
UNITS = {"ps": 1.0, "ns": 1000.0}


def _load_dict(spec):
    """The JSON dict of a model given by path or name."""
    from ..proc.delay import BUILTIN, find
    if spec in BUILTIN:
        return dict(BUILTIN[spec])
    with open(find(spec)) as fp:
        return json.load(fp)


def check(spec):
    """Problems with model *spec* (name or path): a list of (level, text),
    level 'error' or 'warn'. Empty when the model is clean."""
    out = []
    try:
        d = _load_dict(spec)
    except (OSError, ValueError) as e:
        return [("error", str(e))]
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
        out.append(("warn", "jsonschema not installed: schema not checked"))
    if jsonschema is not None and "format" in d:
        with open(SCHEMA) as fp:
            v = jsonschema.Draft202012Validator(json.load(fp))
        for err in sorted(v.iter_errors(d), key=lambda e: list(e.absolute_path)):
            at = "/".join(str(p) for p in err.absolute_path) or "(top)"
            out.append(("error", f"schema: {at}: {err.message}"))
    try:
        m = DelayModel.from_dict(d)
    except (ValueError, KeyError, TypeError, IndexError) as e:
        return out + [("error", f"does not load: {e}")]
    if m.version < 2:
        out.append(("warn", "version 1 file: no target, area units or provenance"))
    elif not m.provenance:
        out.append(("warn", "no provenance (tool versions, seeds, date)"))
    if m.units not in UNITS:
        out.append(("error", f"units {m.units!r}: expected one of {sorted(UNITS)}"))
    if m.area_units != "lut4" and m.lut_k:
        out.append(("warn", f"area in {m.area_units} but lut_k {m.lut_k}"))
    if m.area_units not in ("lut4", "lut6") and m.area_ref == 1.0:
        out.append(("warn", f"area_ref 1 with area units {m.area_units}: um2 unknown"))
    for k in ("clk_to_q", "setup", "wire", "margin"):
        if getattr(m, k) < 0:
            out.append(("error", f"{k} is negative"))
    for op, tab in sorted(m.ops.items()):
        xs = [p[0] for p in tab.points]
        if len(set(xs)) != len(xs):
            out.append(("error", f"{op}: repeated {tab.by} {xs}"))
        if any(p[1] < 0 or p[2] < 0 for p in tab.points):
            out.append(("error", f"{op}: negative delay or area"))
        for (x0, d0, a0), (x1, d1, a1) in zip(tab.points, tab.points[1:]):
            if d1 < d0:
                out.append(("warn", f"{op}: delay falls {d0:g} -> {d1:g} "
                                    f"from {tab.by} {x0:g} to {x1:g}"))
            if 0 < a1 < a0:     # 0: not measured (fit.py's borrowed reduction points)
                out.append(("warn", f"{op}: area falls {a0:g} -> {a1:g} "
                                    f"from {tab.by} {x0:g} to {x1:g}"))
    return out


def compare(a, b):
    """Rows (op, x, delay ratio, area ratio) of model *b* over model *a*
    (names or paths) at every point either fits, for ops both have; delays
    in the same time unit, areas in um2 when the area units differ. The
    first rows are the scalars (clk_to_q, setup, wire, reg) with x None."""
    ma, mb = DelayModel.load(a), DelayModel.load(b)
    ta, tb = UNITS.get(ma.units, 1.0), UNITS.get(mb.units, 1.0)
    um = ma.area_units != mb.area_units
    ra, rb = (ma.area_ref, mb.area_ref) if um else (1.0, 1.0)

    def ratio(x, y):
        return y / x if x else (1.0 if not y else float("inf"))

    rows = [(k, None, ratio(getattr(ma, k) * ta, getattr(mb, k) * tb), None)
            for k in ("clk_to_q", "setup", "wire")]
    rows.append(("reg", None, None, ratio(ma.reg_area * ra, mb.reg_area * rb)))
    for op in sorted(set(ma.ops) & set(mb.ops)):
        for x in sorted({p[0] for p in ma.ops[op].points + mb.ops[op].points}):
            da, aa = ma.op(op, x)
            db, ab = mb.op(op, x)
            rows.append((op, x, ratio(da * ta, db * tb), ratio(aa * ra, ab * rb)))
    only = sorted(set(ma.ops) ^ set(mb.ops))
    return rows, only


def backtest(model, netlist, result, cycles=None):
    """The model's estimate of *netlist* (a pickled ``proc.lower.Netlist``,
    by path) against a measured *result* dict: ``period_ns`` and ``area_um2``
    (or ``area`` in the model's area units), each optional. Inputs are left
    out of the paths, as routed reports do. Returns a dict of model value,
    measured value and error (model / measured - 1) per quantity."""
    from ..proc.shape import Shape, estimate
    m = DelayModel.load(model)
    with open(netlist, "rb") as fp:
        nl = pickle.load(fp)
    shape = Shape(name="backtest", cycles=cycles) if cycles else None
    e = estimate(nl, m, shape, input_delay=float("-inf"))
    out = {"model": m.name, "worst": e.worst, "ff": e.ff,
           "period_ns": {"model": e.period_ns},
           "area": {"model": e.area, "units": m.area_units},
           "area_um2": {"model": round(e.area * m.area_ref, 1)}}
    for key, got in (("period_ns", result.get("period_ns")), ("area", result.get("area")),
                     ("area_um2", result.get("area_um2"))):
        if got is not None:
            out[key]["measured"] = float(got)
            out[key]["error"] = round(out[key]["model"] / float(got) - 1, 4) if got else None
    return out
