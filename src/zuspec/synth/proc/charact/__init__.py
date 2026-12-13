"""ECP5 characterization, kept for existing callers: now
:mod:`zuspec.synth.charact` with the built-in techlib ``ecp5-85k``
(corner ``s<speed>``).

Usage::

    python -m zuspec.synth.proc.charact [-j 8] [--speed 6] [--seeds 1,2,3]
        [--ops add:8,table,...] [-w workdir] [-o outdir]

Writes <out>/measure-s<speed>.json and <out>/ecp5-s<speed>.json.
"""
from ...charact import measure as _measure, targets as _targets, techlib as _techlib
from ...charact.fit import fit as _fit
from ...charact.ops import OPS, TABLE_W, _tables, design, select  # noqa: F401

TECHLIB = "ecp5-85k"


def _corner(speed):
    lib = _techlib.load(TECHLIB)
    return lib, _techlib.corner(lib, f"s{speed}")


def measure(jobs, work, speed, seeds, j=8, log=print):
    lib, c = _corner(speed)
    return _measure(_targets.get(lib["flow"])(lib, c), jobs, work, seeds, j=j, log=log)


def fit(rows, speed, seeds):
    return _fit(rows, *_corner(speed), seeds)
