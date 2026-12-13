"""Operator characterization for the delay model (:mod:`zuspec.synth.proc.delay`).

A techlib (:mod:`.techlib`) names a library, its corners, and the flow
(:mod:`.targets`) that measures it. For each (operator, size) the flow builds
and times the design of :func:`.ops.design`; from the critical path into
`y_q`::

    op delay = total - clk-to-q - setup - wire out of the source register
               - wire into y_q

The model (:func:`.fit.fit`) is then: a path is clk-to-q + one `wire` hop
before every operator and one into the end register + the op delays + setup.
`wire` is the median of the two outer hops over every run. Routing inside an
operator (a carry chain, the levels of a wide mux) stays in its op delay. In a
large design the hops are longer; `wire` is the parameter to calibrate.

Usage::

    python -m zuspec.synth.charact run --techlib ecp5-85k --corner s6
        [-j 8] [--seeds 1,2,3] [--ops add:8,table,...] [-w workdir] [-o outdir]

Writes <out>/measure-<corner>.json (every run) and <out>/<model>.json.
"""
import concurrent.futures as cf
import datetime
import hashlib
import os
import statistics
import tempfile

from . import techlib, targets
from .fit import fit
from .ops import OPS, design, select, _key


def measure(target, jobs, work, seeds, j=8, reuse=False, log=print):
    """Build and time every job on ``target``; rows per 'op:x' (see :func:`.fit.fit`)."""
    os.makedirs(work, exist_ok=True)

    def synth(job):
        d = os.path.join(work, "%s_%d" % job)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "char.sv"), "w") as fp:
            fp.write(design(*job)[0])
        return d, target.synth(d, reuse)
    meas, built = {}, {}
    with cf.ThreadPoolExecutor(max_workers=j) as ex:
        for (op, x), (d, st) in zip(jobs, ex.map(synth, jobs)):
            if st != 0:
                log(f"synth failed: {op} {x} ({d}/synth.log)")
                continue
            built[(op, x)] = d
        runs = [(k, d, s) for k, d in built.items() for s in seeds]
        for (k, d, s), r in zip(runs, ex.map(lambda t: target.time(t[1], t[2], reuse), runs)):
            meas.setdefault(f"{k[0]}:{k[1]}", []).append(r)
            if r is None:
                log(f"timing failed: {k} seed {s}")
    rows = {}
    for key, rs in meas.items():
        ok = [r for r in rs if r]
        if not ok:
            continue
        _, ins, wy = design(*_key(key))
        area, cells = target.area(built[_key(key)], ins, wy)
        rows[key] = {
            "runs": ok,
            "op_ns": statistics.median(r["total"] - r["clk_to_q"] - r["setup"] - r["wire_out"]
                                       - r["wire_in"] for r in ok),
            "sink_ok": all(r["sink_ok"] for r in ok),
            "area": area, "cells": cells,
        }
    return rows


def characterize(lib, corner=None, ops="", seeds=None, work=None, j=8, reuse=False, log=print):
    """``(model, rows)`` for one corner of ``lib`` (a techlib dict, path or name)."""
    if not isinstance(lib, dict):
        lib = techlib.load(lib)
    c = techlib.corner(lib, corner)
    seeds = list(seeds or lib.get("seeds") or [1])
    target = targets.get(lib["flow"])(lib, c)
    work = work or os.path.join(tempfile.gettempdir(),
                                f"zsp-charact-{lib['name']}-{c['name']}")
    rows = measure(target, select(ops, getattr(target, "extra_ops", ())), work, seeds, j=j, reuse=reuse, log=log)
    if not rows:
        return None, rows
    return fit(rows, lib, c, seeds, provenance(lib, c, target, work, seeds),
               "public" if techlib.is_builtin(lib) else "private",
               getattr(target, "ref_area", lambda: None)(),
               getattr(target, "reg_area", lambda: None)()), rows


def run_corner(lib, corner=None, tier=None, ops="", seeds=None, work=None, out=".", j=8,
               reuse=False, log=print):
    """Characterize one corner and write ``<out>/measure-<corner>.json`` and
    ``<out>/<model>.json``; ``(model, rows, [the two paths])``.

    ``tier`` overrides the library's and every corner's own tier. Raises
    ValueError for a bad techlib/corner, a tool not on PATH (unless ``reuse``)
    or when no design was measured."""
    import json
    import shutil
    if not isinstance(lib, dict):
        lib = techlib.load(lib)
    if tier:
        if tier not in ("synth", "place"):
            raise ValueError(f"tier {tier!r}: expected synth or place")
        lib["tier"] = tier
        for c in lib["corners"].values():
            if c:
                c["tier"] = tier
    c = techlib.corner(lib, corner)
    target = targets.get(lib["flow"])
    if not reuse:
        for tool in target(lib, c).tools:
            if shutil.which(tool) is None:
                raise ValueError(f"{tool} not on PATH")
    model, rows = characterize(lib, c["name"], ops=ops, seeds=seeds, work=work, j=j,
                               reuse=reuse, log=log)
    if not rows:
        raise ValueError(f"no design was measured (logs under {work or 'the work dir'})")
    os.makedirs(out, exist_ok=True)
    paths = [os.path.join(out, f"measure-{c['name']}.json"),
             os.path.join(out, f"{model['name']}.json")]
    with open(paths[0], "w") as fp:
        json.dump({"techlib": lib["name"], "corner": c["name"],
                   "seeds": seeds or lib.get("seeds"), "rows": rows}, fp, indent=1)
    with open(paths[1], "w") as fp:
        json.dump(model, fp, indent=1)
    return model, rows, paths


def _version():
    from ..__version__ import VERSION
    return VERSION


def provenance(lib, corner, target, work, seeds):
    """Where a model came from: this package, the flow's tools, the techlib, the run."""
    prov = {"tool": f"zuspec.synth.charact {_version()}", "flow": lib["flow"]}
    prov.update(target.versions(work))
    prov["techlib"] = lib["name"]
    if lib.get("_path"):
        with open(lib["_path"], "rb") as fp:
            prov["techlib_sha256"] = hashlib.sha256(fp.read()).hexdigest()
    prov["corner"] = {k: v for k, v in corner.items() if k not in ("name", "model")}
    prov["seeds"] = list(seeds)
    prov["date"] = datetime.date.today().isoformat()
    return prov
