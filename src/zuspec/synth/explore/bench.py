"""Benchmark runner (protocol v1, fw-hdl docs/design/bench-protocol.md).

    python -m zuspec.synth.explore.bench run <manifest> [--t-star X ...] [--out DIR] [--root DIR] [--dry-run]
    python -m zuspec.synth.explore.bench table <out dir>      # re-print results.md from results.json
    python -m zuspec.synth.explore.bench front <out dir>      # v1 front lines for the manifest, from results.json

`run --check [--tol 0.01]` is the regression mode: exit 1 (and print which T*) when a T*'s "any run" area exceeds
the manifest front's area * (1 + tol), or the T* is not met while the front has a point for it.  Front points of
another protocol (pre-v1) are only reported as "not comparable", never fail.

For each T* of the manifest, `run` executes the manifest's `run.cmd` ({t_star} replaced; `run.env` added; cwd =
--root, default the current directory) with POINTS=<out>/<design>_t<T*>.points.jsonl, so the loop
(explore.loop.record) logs every distinct point it scores this run, once, into a fresh file.  The best point of a
T* = least area among this run's points with check pass, protocol v1 and T70 <= T*.  Results go to
<out>/results.json and <out>/results.md (default out: explore/bench/results/<design>), loop logs to
<out>/<design>_t<T*>.log.

Columns: best tag/options, area, T70, delta vs the manifest front (pre-v1 fronts are marked "*": different
protocol), "any run" = least-area point
of all T* runs in <out> that meets this T* (a looser T*'s loop may end above a tighter one's), delta vs the best reference point with T70 <= T*, points scored (distinct points the loop scored or
took from its cache), tool time (wall seconds of the loop command), hand step (manifest run.hand: the run
uses a hand-edited source variant or other manual step).

`run --portfolio <gates dir> [--pf-args "<extra portfolio_loop run args>"]` runs the architecture portfolio
(explore.portfolio_loop run <manifest> --t-star T --gates <dir> --out <out>/pf_t<T> --resume) instead of run.cmd;
every inner run's points (<out>/pf_t<T>/*.points.jsonl) are collected into <design>_t<T>.points.jsonl, tool s is the
portfolio's total (reused inner runs included), and the row records the winning variant and synthesis count.
With --resume a long portfolio can be advanced by repeated direct portfolio_loop calls, then summarised here.
"""
import glob
import json
import os
import subprocess
import sys
import time

from zuspec.synth.explore import manifest as M


def best_point(points, t_star):
    ok = [p for p in points if p.get("check") == "pass" and p.get("protocol") == M.PROTOCOL
          and p.get("t70") is not None and p.get("area") is not None and p["t70"] <= t_star]
    return min(ok, key=lambda p: (p["area"], p["t70"], len(p.get("opts") or ()))) if ok else None


def read_points(path):
    pts = []
    if os.path.exists(path):
        for l in open(path):
            try: pts.append(json.loads(l))
            except ValueError: pass
    return pts


def _delta(a, b):
    return None if a is None or not b else round(100.0 * (a - b) / b, 2)


def row(m, t_star, points, secs, rc):
    b = best_point(points, t_star)
    fr = next((p for p in m.get("front") or [] if p["t_star"] == t_star), None)
    refs = [p for p in (m["reference"].get("points") or []) if p["t70"] <= t_star]
    ref = min(refs, key=lambda p: p["area"]) if refs else None
    area = b["area"] if b else None
    return {"t_star": t_star, "met": b is not None, "tag": b and b.get("tag"), "opts": b and b.get("opts"),
            "area": area, "t70": b and b.get("t70"),
            "front": fr and {"tag": fr["tag"], "area": fr["area"], "t70": fr["t70"], "protocol": fr["protocol"]},
            "d_front_pct": _delta(area, fr and fr["area"]),
            "ref": ref, "d_ref_pct": _delta(area, ref and ref["area"]),
            "points": len(points), "tool_s": round(secs, 1), "rc": rc,
            "hand": bool((m.get("run") or {}).get("hand", False))}


def _f(x, fmt="%s"):
    return "-" if x is None else fmt % x


def table(res):
    m = res["manifest"]
    out = ["# %s benchmark, protocol %s (%s)" % (res["design"], res["protocol"], res["platform"]), "",
           "Manifest %s.  Delta = (area - other) / other; front marked * is pre-v1 (other protocol)." % m, "",
           "| T* | met | point | options | area | T70 | any run | front | d front | ref | d ref | points | tool s | hand | rc |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        fr, ref = r["front"], r["ref"]
        a = r.get("any")
        out.append("| %g | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %d | %s | %s | %s |" % (
            r["t_star"], "yes" if r["met"] else "no", _f(r["tag"]), " ".join(r["opts"] or []) or "-",
            _f(r["area"], "%g"), _f(r["t70"], "%.3f"),
            "-" if not a else "%g @ %.3f" % (a["area"], a["t70"]) + ("" if a["tag"] == r["tag"] else " " + a["tag"]),
            "-" if not fr else "%g @ %.3f%s" % (fr["area"], fr["t70"], "*" if fr["protocol"] != M.PROTOCOL else ""),
            _f(r["d_front_pct"], "%+.1f%%"),
            "-" if not ref else "%g @ %.3f" % (ref["area"], ref["t70"]), _f(r["d_ref_pct"], "%+.1f%%"),
            r["points"], _f(r["tool_s"], "%.0f"), "yes" if r["hand"] else "no", r["rc"]))
    pl = ["- T* %g: portfolio winner %s, syntheses %s%s" % (r["t_star"], r["portfolio"]["winner"],
          r["portfolio"]["syntheses"], (" (" + r["portfolio"]["note"] + ")") if r["portfolio"].get("note") else "")
          for r in res["rows"] if r.get("portfolio")]
    if pl:
        out += ["", "Portfolio (explore.portfolio_loop) rows:"] + pl
    return "\n".join(out)


def portfolio_cmd(path, t, gates, pfo, extra=""):
    return "%s -u -m zuspec.synth.explore.portfolio_loop run %s --t-star %g --gates %s --out %s --resume%s" % (
        sys.executable, os.path.abspath(path), t, os.path.abspath(gates), pfo, (" " + extra) if extra else "")


def collect_points(pfo):
    """Distinct points of every inner run in a portfolio out dir, in file order."""
    seen, pts = set(), []
    for f in sorted(glob.glob(os.path.join(pfo, "*.points.jsonl"))):
        for p in read_points(f):
            k = json.dumps(p, sort_keys=True, default=str)
            if k not in seen:
                seen.add(k); pts.append(p)
    return pts


def run(path, t_stars=None, out=None, root=None, dry=False, log=print, portfolio=None, pf_args=""):
    m = M.load(path)
    if not m.get("run"):
        raise ValueError("%s: no run section" % path)
    root = os.path.abspath(root or os.getcwd())
    out = os.path.abspath(out or os.path.join(root, "explore", "bench", "results", m["design"]))
    ts = [t for t in m["t_star"] if not t_stars or t in t_stars]
    if t_stars and set(t_stars) - set(ts):
        raise ValueError("T* %s not in manifest t_star %s" % (sorted(set(t_stars) - set(ts)), m["t_star"]))
    os.makedirs(out, exist_ok=True)
    rows = []
    for t in ts:
        cmd = m["run"]["cmd"].replace("{t_star}", "%g" % t)
        pf = os.path.join(out, "%s_t%g.points.jsonl" % (m["design"], t))
        pfo = os.path.join(out, "pf_t%g" % t)
        if portfolio:
            cmd = portfolio_cmd(path, t, portfolio, pfo, pf_args)
        lf = os.path.join(out, "%s_t%g.log" % (m["design"], t))
        env = dict(os.environ, **{k: str(v) for k, v in (m["run"].get("env") or {}).items()}, POINTS=pf)
        log("T* %g: %s  (POINTS=%s, log %s)" % (t, cmd, pf, lf))
        if dry:
            continue
        if os.path.exists(pf):
            os.remove(pf)        # fresh file: every point this run scores is logged once
        t0 = time.time()
        with open(lf, "w") as lfh:
            rc = subprocess.call(cmd, shell=True, cwd=root, env=env, stdout=lfh, stderr=subprocess.STDOUT)
        secs = time.time() - t0
        if portfolio:
            pts = collect_points(pfo)
            with open(pf, "w") as fh:
                for p in pts:
                    fh.write(json.dumps(p, default=str) + "\n")
            pj = os.path.join(pfo, "portfolio.json")
            pres = json.load(open(pj)) if rc == 0 and os.path.exists(pj) else {}
            secs = pres.get("seconds", secs)
        r = row(m, t, read_points(pf), secs, rc)
        if portfolio:
            r["portfolio"] = {"winner": pres.get("winner"), "syntheses": pres.get("syntheses"), "note": pres.get("note")}
        log("  -> %s area %s T70 %s (%d points, %.0f s, rc %d)" % (
            r["tag"], r["area"], r["t70"] and "%.3f" % r["t70"], r["points"], r["tool_s"], rc))
        rows.append(r)
    if dry:
        return None
    res = {"design": m["design"], "protocol": M.PROTOCOL, "platform": m["platform"], "manifest": os.path.abspath(path),
           "rows": rows}
    old = os.path.join(out, "results.json")
    if os.path.exists(old):   # keep rows of T* not rerun this time
        prev = json.load(open(old))
        if prev.get("protocol") == res["protocol"]:
            done = {r["t_star"] for r in rows}
            res["rows"] = sorted([r for r in prev["rows"] if r["t_star"] not in done] + rows, key=lambda r: r["t_star"])
    allp = [q for r in res["rows"] for q in read_points(os.path.join(out, "%s_t%g.points.jsonl" % (m["design"], r["t_star"])))]
    for r in res["rows"]:   # a point found by another T*'s run may meet this T* with less area
        b = best_point(allp, r["t_star"])
        r["any"] = b and {"tag": b.get("tag"), "area": b["area"], "t70": b["t70"]}
    json.dump(res, open(old, "w"), indent=1)
    txt = table(res)
    open(os.path.join(out, "results.md"), "w").write(txt + "\n")
    log(txt)
    return res


def check(res, m, tol=0.01):
    """Compare each row's "any run" point with the manifest front; returns (failures, notes) as text lines."""
    fails, notes = [], []
    front = {p["t_star"]: p for p in m.get("front") or []}
    for r in res["rows"]:
        t, fr, a = r["t_star"], front.get(r["t_star"]), r.get("any")
        if fr is None:
            notes.append("T* %g: no front point" % t)
        elif fr.get("protocol") != M.PROTOCOL:
            notes.append("T* %g: front %s is protocol %s, not comparable" % (t, fr["tag"], fr.get("protocol")))
        elif a is None:
            fails.append("T* %g: not met (front %s %g @ %.3f)" % (t, fr["tag"], fr["area"], fr["t70"]))
        elif a["area"] > fr["area"] * (1 + tol):
            fails.append("T* %g: area %g (%s) > front %g (%s) * (1 + %g)" % (t, a["area"], a["tag"], fr["area"], fr["tag"], tol))
        else:
            notes.append("T* %g: ok, %g @ %.3f vs front %g" % (t, a["area"], a["t70"], fr["area"]))
    return fails, notes


def front_lines(res):
    return ["  - {t_star: %g, tag: %s, area: %g, t70: %.3f, protocol: %s}" % (
        r["t_star"], r["any"]["tag"], r["any"]["area"], r["any"]["t70"], res["protocol"])
        for r in res["rows"] if r.get("any")]


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if a[:1] == ["table"] and len(a) == 2:
        print(table(json.load(open(os.path.join(a[1], "results.json")))))
        return 0
    if a[:1] == ["front"] and len(a) == 2:
        print("\n".join(front_lines(json.load(open(os.path.join(a[1], "results.json"))))))
        return 0
    if a[:1] != ["run"] or len(a) < 2:
        print(__doc__); return 2
    opts = {"--t-star": [], "--out": None, "--root": None, "--portfolio": None, "--pf-args": ""}
    path, i, dry, chk, tol = None, 1, False, False, 0.01
    while i < len(a):
        if a[i] == "--dry-run": dry = True
        elif a[i] == "--check": chk = True
        elif a[i] == "--tol": tol = float(a[i + 1]); i += 1
        elif a[i] == "--t-star": opts["--t-star"].append(float(a[i + 1])); i += 1
        elif a[i] in ("--out", "--root", "--portfolio", "--pf-args"): opts[a[i]] = a[i + 1]; i += 1
        else: path = a[i]
        i += 1
    res = run(path, opts["--t-star"] or None, opts["--out"], opts["--root"], dry,
              portfolio=opts["--portfolio"], pf_args=opts["--pf-args"])
    if dry:
        return 0
    rc = 0 if all(r["rc"] == 0 for r in res["rows"]) else 1
    if chk:
        fails, notes = check(res, M.load(path), tol)
        for l in notes: print("check: " + l)
        for l in fails: print("check FAIL: " + l)
        print("check: %s" % ("FAIL" if fails else "pass"))
        rc = rc or (1 if fails else 0)
    return rc


if __name__ == "__main__":
    sys.exit(main())
