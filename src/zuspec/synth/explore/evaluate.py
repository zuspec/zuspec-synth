"""Evaluate one design at one rung through the exploration database.

The evaluation key (``db.eval_key``) is computed before any tool runs, from
the RTL and SDC files, the platform's liberty files, tool versions and a
hash of the evaluation flow. A hit returns the stored result; a miss runs
the rung flow (``examples/explore/rungs/flow.dv``) with dfm, imports its
qor.json and returns that.

The dfm run directory is shared between PDKs. A qor.json whose run record
does not match the key (``db.check_record``) is not trusted: the run is
repeated once with ``dfm run -f``, and if it still disagrees the evaluation
fails with ValueError.

CLI::

    python -m zuspec.synth.explore.evaluate --db explore/db/explore.sqlite \\
        --flow examples/explore/rungs --design gcd --rung F2 \\
        --pdk asap7 --period 400
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from .db import ExploreDB, eval_key, sha256_rtl

# Rung -> dfm task in the rung flow.
RUNG_TASK = {"F1": "f1", "F2": "f2", "F3": "f3", "F4": "f4"}
# PDK -> rung-flow platform task (selected with --override rungs.pdk=...).
PDK_TASK = {"sky130hd": "pdk", "asap7": "pdk_asap7"}
PKG = "rungs"
# Wall-clock limit per dfm run, seconds (None: no limit). A run that hits it
# is killed (whole process group) and stored with status "timeout"; the
# cache then returns that row, so raise the limit and use rerun to retry.
TIMEOUT_S: Optional[float] = None
TIMED_OUT = "timeout"

_EMPTY = hashlib.sha256().hexdigest()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_flow(paths: List[str]) -> str:
    """Hash files and source trees (relative path + contents; skips
    __pycache__ and .pyc)."""
    h = hashlib.sha256()
    for root in paths:
        if os.path.isfile(root):
            entries = [(os.path.basename(root), root)]
        else:
            entries = []
            for d, dirs, files in os.walk(root):
                dirs[:] = sorted(x for x in dirs if x != "__pycache__")
                for n in files:
                    if n.endswith(".pyc"):
                        continue
                    p = os.path.join(d, n)
                    entries.append((os.path.relpath(p, root), p))
        for rel, p in sorted(entries):
            h.update(rel.encode() + b"\0")
            h.update(_sha256_file(p).encode())
    return h.hexdigest()


def _first_line(cmd: List[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return ((out.stdout or out.stderr).strip().splitlines() or ["unknown"])[0]
    except Exception as e:
        return "unknown (%s)" % e


def tool_versions(fidelity: str) -> Dict[str, str]:
    v = {"yosys": _first_line(["yosys", "-V"])}
    if fidelity != "F1":
        v["openroad"] = _first_line(["openroad", "-version"])
    return v


def _dfm(flow_dir: str, task: str, pdk: str, period: int, extra: List[str],
         force: bool, log: str) -> int:
    cmd = ["dfm", "run", task]
    if force:
        cmd.append("-f")
    if PDK_TASK[pdk] != "pdk":
        cmd += ["--override", "%s.pdk=%s.%s" % (PKG, PKG, PDK_TASK[pdk])]
    cmd += ["-D", "%s.clock_period_ps=%d" % (PKG, period)] + extra
    with open(log, "a") as f:
        f.write("$ %s\n" % " ".join(cmd))
        f.flush()
        pr = subprocess.Popen(cmd, cwd=flow_dir, stdout=f,
                              stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return pr.wait(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pr.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            pr.wait()
            f.write("# killed: timeout %s s\n" % TIMEOUT_S)
            return TIMED_OUT


def platform_liberty(flow_dir: str, pdk: str, log: str) -> List[str]:
    """Liberty files the platform reads: run the (tool-free) platform task
    and read its config.mk, as the orfs tasks do."""
    from dv_flow.liborfs.orfs_util import parse_platform_config
    t = PDK_TASK[pdk]
    with open(log, "a") as f:
        subprocess.run(["dfm", "run", t], cwd=flow_dir, stdout=f,
                       stderr=subprocess.STDOUT, check=True)
    ex = os.path.join(flow_dir, "rundir", "%s.%s" % (PKG, t),
                      "%s.%s.exec_data.json" % (PKG, t))
    with open(ex) as f:
        base = json.load(f)["output"]["output"][0]["basedir"]
    return [x for x in parse_platform_config(base).get("LIB_FILES", "").split() if x]


def key_inputs(flow_dir: str, design: str, fidelity: str, pdk: str,
               clock_period_ps: int, core_utilization: int = 40,
               seed: int = 0, log: str = os.devnull) -> Dict[str, Any]:
    """Evaluation key inputs, computed without running any EDA tool."""
    import dv_flow.liborfs as liborfs
    if fidelity not in RUNG_TASK:
        raise ValueError("unknown rung %r (have %s)" % (fidelity, ", ".join(RUNG_TASK)))
    ddir = os.path.join(flow_dir, "designs", design)
    rtl = sha256_rtl([ddir])
    cons: Dict[str, Any] = {"clock_period_ps": clock_period_ps, "sdc_sha256": ""}
    knobs: Dict[str, Any] = {}
    if fidelity == "F1":
        platform, lib_sha = "generic", _EMPTY
    else:
        platform = pdk
        libs = platform_liberty(flow_dir, pdk, log)
        h = hashlib.sha256()
        for p in libs:
            with open(p, "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk)
        lib_sha = h.hexdigest()
        cons["sdc_sha256"] = _sha256_file(os.path.join(ddir, "constraint.sdc"))
        if fidelity in ("F3", "F4"):
            knobs["core_utilization"] = core_utilization
    flow = sha256_flow([os.path.join(flow_dir, "flow.dv"),
                        os.path.dirname(liborfs.__file__)])
    return {"rtl_sha256": rtl, "fidelity": fidelity, "platform": platform,
            "liberty_sha256": lib_sha, "constraints": cons, "knobs": knobs,
            "tools": tool_versions(fidelity), "flow_sha256": flow,
            "seed": int(seed)}


def evaluate(db: ExploreDB, flow_dir: str, design: str, fidelity: str,
             pdk: str = "sky130hd", clock_period_ps: int = 1100,
             core_utilization: int = 40, seed: int = 0,
             choices: Optional[Dict[str, Any]] = None,
             rerun: bool = False) -> Tuple[Dict[str, Any], bool]:
    """Return (evaluation, hit). hit is True when no tool ran."""
    flow_dir = os.path.abspath(flow_dir)
    log = os.path.join(flow_dir, "rundir", "explore_evaluate.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    inputs = key_inputs(flow_dir, design, fidelity, pdk, clock_period_ps,
                        core_utilization, seed, log)
    key = eval_key(inputs)
    if not rerun:
        hit = db.lookup(key)
        if hit is not None:
            return hit, True
    extra = []
    if fidelity in ("F3", "F4"):
        extra = ["-D", "%s.core_utilization=%d" % (PKG, core_utilization)]
    extra += ["-D", "%s.design=%s" % (PKG, design)]
    task = RUNG_TASK[fidelity]
    qpath = os.path.join(flow_dir, "rundir", "%s.%s" % (PKG, task), "qor.json")
    did = db.design(design)
    space_sha = ""
    from .space import read_variant, capability
    vj = read_variant(flow_dir, design)
    cap = capability((vj or {}).get("derived"))
    if choices is None and vj is not None:
        choices, space_sha = vj["choices"], vj["space_sha256"]
    vid = db.variant(did, inputs["rtl_sha256"],
                     choices if choices is not None else {"rtl": inputs["rtl_sha256"][:16]},
                     space_sha, capability=cap or None)
    last_err: Optional[Exception] = None
    for force in (False, True):
        t0 = time.monotonic()
        rc = _dfm(flow_dir, task, pdk, clock_period_ps, extra, force, log)
        dt = time.monotonic() - t0
        if rc == TIMED_OUT:
            qor = {"schema": "qor/v0", "design": design, "status": TIMED_OUT,
                   "failed_stage": task, "timeout_s": TIMEOUT_S,
                   "platform": inputs["platform"]}
            if cap:
                qor["capability"] = cap
            db.add_evaluation(vid, inputs, qor, runtime_s=dt, replace=rerun,
                              check=False)
            return db.lookup(key), False
        if not os.path.isfile(qpath):
            last_err = ValueError("no %s after dfm run (log %s)" % (qpath, log))
            continue
        with open(qpath) as f:
            qor = json.load(f)
        if cap:
            qor["capability"] = cap
        try:
            db.add_evaluation(vid, inputs, qor, runtime_s=dt, replace=rerun)
        except ValueError as e:
            last_err = e
            continue
        return db.lookup(key), False
    raise ValueError("evaluation %s %s %s failed: %s" % (design, fidelity, pdk, last_err))


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m zuspec.synth.explore.evaluate")
    ap.add_argument("--db", required=True)
    ap.add_argument("--flow", required=True, help="rung flow dir (flow.dv, designs/)")
    ap.add_argument("--design", required=True)
    ap.add_argument("--rung", required=True, nargs="+", choices=sorted(RUNG_TASK))
    ap.add_argument("--pdk", default="sky130hd", choices=sorted(PDK_TASK))
    ap.add_argument("--period", type=int, required=True, help="clock period, ps")
    ap.add_argument("--util", type=int, default=40, help="F3 core utilization, %%")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rerun", action="store_true", help="run tools even on a hit")
    ap.add_argument("--timeout-s", type=float, default=None,
                    help="wall-clock limit per tool run; stored as status timeout")
    a = ap.parse_args(argv)
    global TIMEOUT_S
    TIMEOUT_S = a.timeout_s
    with ExploreDB(a.db) as db:
        for r in a.rung:
            t0 = time.monotonic()
            e, hit = evaluate(db, a.flow, a.design, r, a.pdk, a.period,
                              a.util, a.seed, rerun=a.rerun)
            print("%s %-3s %-9s %-6s area=%s wns=%s depth=%s key=%s (%.1f s)"
                  % ("hit " if hit else "run ", r, e["platform"], e["status"],
                     e["cell_area_um2"], e["wns_ps"], e["logic_depth"],
                     e["key"][:12], time.monotonic() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
