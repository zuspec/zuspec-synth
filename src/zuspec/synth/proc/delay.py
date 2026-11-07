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

Operators with no entry, and the structural ones (const, var, slice, concat,
not), cost nothing. A path is: clk-to-q, then ``wire`` + op delay per operator,
then ``wire`` + setup into the end register, plus ``margin``.

Built-in models: ``unit`` (every operator one level, for tests). Target models
come from characterization (for ECP5: fw-picorv32's ``syn/char/characterize.py``)
and are loaded from their file with :meth:`DelayModel.load`.
"""
from __future__ import annotations

import dataclasses as dc
import json
import math
import os
from typing import Dict, List, Optional, Tuple

# operators that are wiring only
FREE_OPS = frozenset(("const", "var", "slice", "concat", "not"))
# operator -> what x is when the model doesn't say
_DEFAULT_BY = {
    "and": "fanin", "or": "fanin", "xor": "fanin",
    "redor": "fanin", "redand": "fanin", "redxor": "fanin",
    "ite": "inputs",
}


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

    def op(self, op: str, x: float) -> Tuple[float, float]:
        """(delay, area) of operator *op* at size *x* (see the module doc)."""
        if op in FREE_OPS:
            return 0.0, 0.0
        tab = self.ops.get(op)
        if tab is None:
            return 0.0, 0.0
        return tab.lookup(x)

    def by(self, op: str) -> str:
        tab = self.ops.get(op)
        return tab.by if tab is not None else _DEFAULT_BY.get(op, "width")

    def with_(self, **kw) -> "DelayModel":
        """A copy with some scalars changed (wire, margin, ...)."""
        return dc.replace(self, **kw)

    # ------------------------------------------------------------ loading
    @classmethod
    def from_dict(cls, d: dict) -> "DelayModel":
        ops = {}
        for name, e in d.get("ops", {}).items():
            pts = sorted((float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)
                         for p in e["points"])
            if not pts:
                raise ValueError(f"delay model {d.get('name')}: {name} has no points")
            ops[name] = OpTable(e.get("by", _DEFAULT_BY.get(name, "width")), pts,
                                e.get("scale", "linear"))
        return cls(name=d.get("name", "?"), clk_to_q=float(d.get("clk_to_q", 0)),
                   setup=float(d.get("setup", 0)), wire=float(d.get("wire", 0)),
                   margin=float(d.get("margin", 0)), ops=ops, units=d.get("units", "ps"),
                   lut_k=int(d.get("lut_k", 0)), lut_delay=float(d.get("lut_delay", 0)))

    @classmethod
    def load(cls, spec: str) -> "DelayModel":
        """A built-in model by name, or a JSON file by path."""
        if spec in BUILTIN:
            return cls.from_dict(BUILTIN[spec])
        if not os.path.isfile(spec):
            raise ValueError(f"delay model {spec!r}: not a built-in "
                             f"({', '.join(BUILTIN)}) and not a file")
        with open(spec) as fp:
            return cls.from_dict(json.load(fp))


def _unit() -> dict:
    """Every operator is one level of logic, whatever its size."""
    one = {"points": [[1, 1, 1]]}
    ops = {op: dict(one, by=_DEFAULT_BY.get(op, "width"))
           for op in ("and", "or", "xor", "add", "sub", "mul", "eq", "ult", "slt",
                      "ite", "shl", "lshr", "ashr", "redor", "redand", "redxor")}
    return {"name": "unit", "units": "levels", "clk_to_q": 0, "setup": 0, "wire": 0,
            "margin": 0, "ops": ops}


BUILTIN: Dict[str, dict] = {"unit": _unit()}
