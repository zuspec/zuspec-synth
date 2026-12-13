"""Delay models for the process lowering's timing analysis (:mod:`.timing`).

A :class:`DelayModel` gives, for a :class:`~.term.Term` operator and its size,
a delay and an area. It is data, not code: a dict (or a JSON file) of this
form::

    {
      "name": "ecp5-s6-seed",
      "units": "ps",
      "clk_to_q": 525,          # register clock-to-output
      "setup": 0,               # register setup
      "wire": 823,              # one routing hop: before every operator and
                                # into the end register
      "margin": 0,              # added to every path
      "lut_k": 4,               # LUT packing (optional, 0 = off): a cone of
      "lut_delay": 236,         # bitwise/select ops with at most lut_k inputs
                                # per output bit costs one wire + lut_delay
      "ops": {
        "add": {"by": "width", "points": [[8, 1063, 11], [32, 1915, 43]]},
        "ite": {"by": "inputs", "scale": "log2", "points": [[2, 236, 1], ...]},
        ...
      }
    }

Each ``points`` entry is ``[x, delay, area]``; a lookup interpolates linearly
between points (on log2(x) when ``scale`` is ``log2``) and extrapolates from
the last two. ``by`` says what x is:

- ``width``: the operand width (add, sub, mul, shifts, comparisons: eq, ult, slt);
- ``fanin``: inputs per output bit (and, or, xor: the number of operands;
  redor, redand, redxor: the operand width);
- ``inputs``: data inputs of a select (``ite``): a tree of k 2:1 selects is 2^k.

An ``ite`` table is measured with :data:`ITE_W`-bit data. An optional ``ite1``
table (ASIC models) is the same select with 1-bit data; with it, an ``ite`` of
data width w interpolates between the two on log2(w), as the select's fan-out
to w cells, not the mux itself, dominates a wide select.

Operators with no entry, and the structural ones (const, var, slice, concat,
not), cost nothing. A path is: clk-to-q, then ``wire`` + op delay per operator,
then ``wire`` + setup into the end register, plus ``margin``.

Format version 2 (written by :mod:`zuspec.synth.charact`) adds, all optional::

      "format": "zuspec.delay-model", "version": 2,
      "target": {"kind": "fpga", "techlib": "ecp5-85k", "corner": "s6"},
      "area_units": "lut4",     # the unit of every area (v1: lut4)
      "area_ref": 1,            # area of the unit cell (a NAND2 for an ASIC)
      "reg": {"area": 0},       # area of one register bit (FPGA: free in the slice)
      "gate": {"area": [[2, 3.75], ...], "delay": [[2, 60], ...]},
                                # bitwise cone cost per output bit by fan-in
                                # (lut_k == 0 targets)
      "provenance": {...},      # tool versions, seeds, date, ...
      "distribution": "public"  # 'private' for a non-built-in library

A file without ``format`` is version 1 and loads as before. The JSON Schema is
``zuspec/synth/charact/schemas/delay-model.json``.

Built-in models: ``unit`` (every operator one level, for tests), ``aig`` (logic
depth in AND levels, for targets with no fitted model) and, from
``models/<name>.json`` beside this module, ``sky130hd-tt``, ``sky130hs-tt``,
``gf180-tt``, ``ihp-sg13g2-typ``, ``nangate45-typical``, ``asap7-tt`` (ASIC standard cells) and ``ecp5-s6`` and ``ecp5-s8`` (ECP5
LFE5U-85F at speed 6 and 8, fitted by :mod:`zuspec.synth.charact`:
``python -m zuspec.synth.charact run --techlib ecp5-85k``). Other models are loaded from their
file, or by name from a directory in ``$ZSP_DELAY_MODEL_PATH`` or a package
registering entry-point group ``zuspec.synth.delay_models`` (see :func:`find`;
:func:`model_names` lists them all).
"""
from __future__ import annotations

import dataclasses as dc
import json
import math
import os
from typing import Dict, List, Optional, Tuple

# operators that are wiring only
# data width of the selects an 'ite' table was measured with (charact.ops.MUX_W)
ITE_W = 32

FREE_OPS = frozenset(("const", "var", "slice", "concat", "not"))
# operator -> what x is when the model doesn't say
_DEFAULT_BY = {
    "and": "fanin", "or": "fanin", "xor": "fanin",
    "redor": "fanin", "redand": "fanin", "redxor": "fanin",
    "ite": "inputs",
}
FORMAT = "zuspec.delay-model"
VERSION = 2       # the newest format version this module reads


@dc.dataclass
class OpTable:
    by: str
    points: List[Tuple[float, float, float]]     # (x, delay, area), x ascending
    scale: str = "linear"                         # 'linear' | 'log2'

    def lookup(self, x: float) -> Tuple[float, float]:
        pts = self.points
        if len(pts) == 1:
            return pts[0][1], pts[0][2]
        f = (lambda v: math.log2(max(v, 1))) if self.scale == "log2" else (lambda v: v)
        fx = f(x)
        i = 0
        while i < len(pts) - 2 and fx > f(pts[i + 1][0]):
            i += 1
        (x0, d0, a0), (x1, d1, a1) = pts[i], pts[i + 1]
        if fx <= f(x0):
            return d0, a0
        t = (fx - f(x0)) / (f(x1) - f(x0))
        return max(0.0, d0 + t * (d1 - d0)), max(0.0, a0 + t * (a1 - a0))


@dc.dataclass
class DelayModel:
    name: str
    clk_to_q: float
    setup: float
    wire: float
    margin: float
    ops: Dict[str, OpTable]
    units: str = "ps"
    lut_k: int = 0
    lut_delay: float = 0.0
    # format version 2 (defaults: what a version 1 file means)
    version: int = 1
    target: Dict[str, str] = dc.field(default_factory=dict)
    area_units: str = "lut4"
    area_ref: float = 1.0
    reg_area: float = 0.0
    gate: Optional[OpTable] = None            # by fan-in: (k, delay, area)
    provenance: Dict = dc.field(default_factory=dict)
    distribution: str = "public"
    # no LUTs, ripple adders (sky130 flow, batch 7 T1): an add/sub ripples
    # from its operands' LSBs at its delay / width per bit, so adds in series
    # (and the bitwise logic between them) overlap bit by bit (proc.timing)
    ripple: bool = False

    def op(self, op: str, x: float, w: Optional[float] = None) -> Tuple[float, float]:
        """(delay, area) of operator *op* at size *x* (see the module doc).

        *w*, the data width, refines an ``ite`` when the model has ``ite1``."""
        if op in FREE_OPS:
            return 0.0, 0.0
        tab = self.ops.get(op)
        if tab is None:
            return 0.0, 0.0
        d, a = tab.lookup(x)
        one = self.ops.get("ite1") if op == "ite" and w is not None else None
        if one is not None and w < ITE_W:
            t = math.log2(max(w, 1.0)) / math.log2(ITE_W)
            d1, a1 = one.lookup(x)
            d, a = d1 + t * (d - d1), a1 + (max(w, 1.0) - 1) / (ITE_W - 1) * (a - a1)
        return d, a

    def by(self, op: str) -> str:
        tab = self.ops.get(op)
        return tab.by if tab is not None else _DEFAULT_BY.get(op, "width")

    def with_(self, **kw) -> "DelayModel":
        """A copy with some scalars changed (wire, margin, ...)."""
        return dc.replace(self, **kw)

    # ------------------------------------------------------------ loading
    @classmethod
    def from_dict(cls, d: dict) -> "DelayModel":
        """The model of a version 1 or 2 dict (see the module doc)."""
        name = d.get("name", "?")
        version = 1
        if "format" in d or "version" in d:
            if d.get("format") != FORMAT:
                raise ValueError(f"delay model {name}: format {d.get('format')!r}, "
                                 f"expected {FORMAT!r}")
            version = d.get("version")
            if not isinstance(version, int) or not 2 <= version <= VERSION:
                raise ValueError(f"delay model {name}: version {version!r} not supported "
                                 f"(this zuspec-synth reads 1..{VERSION})")
        ops = {}
        for op, e in d.get("ops", {}).items():
            pts = sorted((float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)
                         for p in e["points"])
            if not pts:
                raise ValueError(f"delay model {name}: {op} has no points")
            ops[op] = OpTable(e.get("by", _DEFAULT_BY.get(op, "width")), pts,
                              e.get("scale", "linear"))
        gate = None
        if d.get("gate"):
            dl = OpTable("fanin", sorted((float(k), float(v), 0.0)
                                         for k, v in d["gate"].get("delay", [])))
            ar = OpTable("fanin", sorted((float(k), 0.0, float(v))
                                         for k, v in d["gate"].get("area", [])))
            if not dl.points or not ar.points:
                raise ValueError(f"delay model {name}: gate needs delay and area points")
            ks = sorted({p[0] for p in dl.points} | {p[0] for p in ar.points})
            gate = OpTable("fanin", [(k, dl.lookup(k)[0], ar.lookup(k)[1]) for k in ks])
        return cls(name=name, clk_to_q=float(d.get("clk_to_q", 0)),
                   setup=float(d.get("setup", 0)), wire=float(d.get("wire", 0)),
                   margin=float(d.get("margin", 0)), ops=ops, units=d.get("units", "ps"),
                   lut_k=int(d.get("lut_k", 0)), lut_delay=float(d.get("lut_delay", 0)),
                   version=version, target=dict(d.get("target", {})),
                   area_units=d.get("area_units", "lut4"),
                   area_ref=float(d.get("area_ref", 1.0)),
                   reg_area=float(d.get("reg", {}).get("area", 0)), gate=gate,
                   provenance=dict(d.get("provenance", {})),
                   distribution=d.get("distribution", "public"),
                   ripple=bool(d.get("ripple", 0)))

    @classmethod
    def load(cls, spec: str) -> "DelayModel":
        """A model by name or a JSON file by path (see :func:`find`)."""
        if spec in BUILTIN:
            return cls.from_dict(BUILTIN[spec])
        with open(find(spec)) as fp:
            return cls.from_dict(json.load(fp))


def _unit() -> dict:
    """Every operator is one level of logic, whatever its size."""
    one = {"points": [[1, 1, 1]]}
    ops = {op: dict(one, by=_DEFAULT_BY.get(op, "width"))
           for op in ("and", "or", "xor", "add", "sub", "mul", "eq", "ult", "slt",
                      "ite", "shl", "lshr", "ashr", "redor", "redand", "redxor")}
    return {"name": "unit", "units": "levels", "clk_to_q": 0, "setup": 0, "wire": 0,
            "margin": 0, "ops": ops}


def _aig() -> dict:
    """Logic depth in two-input AND levels, for targets with no fitted model.

    Delay is the depth of a balanced AIG (an XOR or a 2:1 select is two
    levels; adders and compares are parallel-prefix); area is AND nodes, per
    output bit for the bitwise ops, select and table, else for the whole
    operator. An estimate to rank paths, not a target's timing.
    """
    def lg(n):
        return max(1, (int(n) - 1).bit_length())
    xs = [2, 4, 8, 16, 32, 64]
    form = {   # op: (delay(x), area(x))
        "and": (lg, lambda n: n - 1), "or": (lg, lambda n: n - 1),
        "xor": (lambda n: 2 * lg(n), lambda n: 3 * (n - 1)),
        "redand": (lg, lambda n: n - 1), "redor": (lg, lambda n: n - 1),
        "redxor": (lambda n: 2 * lg(n), lambda n: 3 * (n - 1)),
        "ite": (lambda n: 2 * lg(n), lambda n: 3 * (n - 1)),
        "add": (lambda w: 2 * lg(w) + 2, lambda w: 7 * w),
        "sub": (lambda w: 2 * lg(w) + 2, lambda w: 7 * w),
        "ult": (lambda w: 2 * lg(w) + 2, lambda w: 4 * w),
        "slt": (lambda w: 2 * lg(w) + 2, lambda w: 4 * w),
        "eq": (lambda w: lg(w) + 2, lambda w: 4 * w - 1),
        "shl": (lambda w: 2 * lg(w), lambda w: 3 * w * lg(w)),
        "lshr": (lambda w: 2 * lg(w), lambda w: 3 * w * lg(w)),
        "ashr": (lambda w: 2 * lg(w), lambda w: 3 * w * lg(w)),
        "mul": (lambda w: 6 * lg(w) + 2, lambda w: 8 * w * w),
    }
    ops = {op: {"by": _DEFAULT_BY.get(op, "width"), "scale": "log2",
                "points": [[x, d(x), a(x)] for x in xs]}
           for op, (d, a) in form.items()}
    # a k-input table: a Shannon tree of 2:1 selects
    ops["table"] = {"by": "inputs", "points": [[k, 2 * (k - 1), 3 * (2 ** (k - 1) - 1)]
                                               for k in range(2, 9)]}
    return {"name": "aig", "units": "levels", "clk_to_q": 0, "setup": 0, "wire": 0,
            "margin": 0, "ops": ops}


BUILTIN: Dict[str, dict] = {"unit": _unit(), "aig": _aig()}

# fitted target models, loaded by name (see :mod:`.charact`)
_MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


ENV_PATH = "ZSP_DELAY_MODEL_PATH"
EP_GROUP = "zuspec.synth.delay_models"


def builtin_names() -> List[str]:
    """The models shipped with zuspec-synth."""
    fitted = sorted(f[:-5] for f in os.listdir(_MODELS) if f.endswith(".json")) \
        if os.path.isdir(_MODELS) else []
    return list(BUILTIN) + fitted


def _dir_models(d: str) -> Dict[str, str]:
    if not os.path.isdir(d):
        return {}
    return {f[:-5]: os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".json")}


def _ep_models() -> List[Tuple[str, Dict[str, str]]]:
    """(entry point, {name: path}) for each entry point in :data:`EP_GROUP`.
    An entry point loads a directory, a ``{name: path}`` mapping, or a
    callable returning either."""
    from importlib import metadata
    out = []
    for ep in metadata.entry_points(group=EP_GROUP):
        v = ep.load()
        if callable(v):
            v = v()
        if isinstance(v, dict):
            out.append((ep.name, {str(k): os.fspath(p) for k, p in v.items()}))
        else:
            out.append((ep.name, _dir_models(os.fspath(v))))
    return out


def _sources() -> List[Tuple[str, Dict[str, str]]]:
    """(source, {name: path}) in resolution order after the built-ins."""
    env = [(f"{ENV_PATH}:{d}", _dir_models(d))
           for d in os.environ.get(ENV_PATH, "").split(os.pathsep) if d]
    return env + [(f"entry point {n}", m) for n, m in _ep_models()]


def find(spec: str) -> str:
    """The JSON file of model *spec*. First hit wins: a built-in
    (``models/<name>.json``), an existing file path, ``<spec>.json`` in a
    directory of ``$ZSP_DELAY_MODEL_PATH`` (os.pathsep list), then the
    models of entry-point group ``zuspec.synth.delay_models``. A name can't
    shadow a built-in; give a path to load a file of the same name."""
    fitted = os.path.join(_MODELS, f"{spec}.json")
    if os.sep not in spec and os.path.isfile(fitted):
        return fitted
    if os.path.isfile(spec):
        return spec
    if os.sep not in spec:
        for _, models in _sources():
            if spec in models:
                return models[spec]
    raise ValueError(f"delay model {spec!r}: not a built-in ({', '.join(builtin_names())}), "
                     f"not a file, and not in ${ENV_PATH} or entry-point group {EP_GROUP}")


def model_names() -> List[Tuple[str, str]]:
    """(name, source) of every model :meth:`DelayModel.load` finds by name,
    in resolution order; a name shadowed by an earlier source is left out."""
    out = [(n, "built-in") for n in builtin_names()]
    seen = {n for n, _ in out}
    for src, models in _sources():
        for n in models:
            if n not in seen:
                seen.add(n)
                out.append((n, src))
    return out
