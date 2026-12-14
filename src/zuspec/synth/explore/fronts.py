"""Pareto fronts and target picks from sweep JSONs (phase-1 item 1.9).

For each sweep JSON (see ``sweep.py``) and each functional group:

* an SVG plot of area vs time (period / bits_per_cycle), F3 medians where
  present (filled, with replicate min..max bars), F2-only points hollow, the
  strict F3 front joined by a line;
* the best configuration for three targets, on F3 medians (F3 is run for
  every point within the F2 band of the front, so every candidate has F3):

  - ``area``: min area;
  - ``freq``: min time;
  - ``balanced``: min area x time.

  Other configurations whose score is within the design's own F3 band of the
  best are listed as ties (area band for ``area``, time band for ``freq``,
  both combined for ``balanced``).

  python -m zuspec.synth.explore.fronts --out explore/results/phase1 \
      explore/results/sweep/addN_sky130hd_1500.json [..] [--json picks.json]
"""
import argparse
import json
import os
import statistics
from typing import Any, Dict, List, Optional

TARGETS = ("area", "balanced", "freq")


def _group(p) -> str:
    return p.get("group", "{}")


def _short(p, fixed: Dict[str, Any]) -> str:
    """Config label without the group's functional parameters."""
    ch = p.get("choices", {})
    s = ",".join("%s=%s" % (k, v) for k, v in ch.items() if k not in fixed)
    return s or p["name"]


def _score(s: Dict[str, float], target: str) -> float:
    if target == "area":
        return s["area"]
    if target == "freq":
        return s["time"]
    return s["area"] * s["time"]


def _tol(band: Dict[str, float], target: str) -> float:
    bt, ba = band["time"] / 100.0, band["area"] / 100.0
    if target == "area":
        return ba
    if target == "freq":
        return bt
    return (1 + bt) * (1 + ba) - 1


def picks(points: List[Dict[str, Any]], fid: str, band: Dict[str, float]) -> Dict[str, Any]:
    """Best point per target on ``fid`` medians, with ties within the band."""
    cand = [p for p in points if p.get(fid) and p[fid].get("time") is not None
            and p[fid].get("area") is not None]
    out = {}
    if not cand:
        return out
    for t in TARGETS:
        cand.sort(key=lambda p: _score(p[fid], t))
        best = cand[0]
        lim = _score(best[fid], t) * (1 + _tol(band, t))
        ties = [p for p in cand[1:] if _score(p[fid], t) <= lim]
        out[t] = {"best": best, "ties": ties}
    return out


def _front(points, fid):
    pts = sorted([p for p in points if p.get(fid)], key=lambda p: (p[fid]["time"], p[fid]["area"]))
    fr, amin = [], float("inf")
    for p in pts:
        if p[fid]["area"] < amin:
            fr.append(p)
            amin = p[fid]["area"]
    return fr


def _rng(p, fid, key, bpc):
    rows = p.get(fid + "_rows") or []
    v = [r[key] / (bpc if key == "min_period_ps" else 1.0) for r in rows if r.get(key) is not None]
    return (min(v), max(v)) if v else None


def svg(points, fixed, title: str) -> str:
    """Area (y) vs time (x) scatter as standalone SVG."""
    W, H, L, R, T, B = 640, 440, 80, 20, 40, 60
    xs, ys = [], []
    for p in points:
        fid = "F3" if p.get("F3") else "F2"
        bpc = p.get("bits_per_cycle", 1.0) or 1.0
        rx = _rng(p, fid, "min_period_ps", bpc) or (p[fid]["time"],) * 2
        ry = _rng(p, fid, "area_um2", 1) or (p[fid]["area"],) * 2
        xs += list(rx)
        ys += list(ry)
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    dx, dy = (x1 - x0) or x1 * 0.1 or 1, (y1 - y0) or y1 * 0.1 or 1
    x0, x1, y0, y1 = x0 - 0.08 * dx, x1 + 0.08 * dx, y0 - 0.08 * dy, y1 + 0.08 * dy
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    Y = lambda v: H - B - (v - y0) / (y1 - y0) * (H - T - B)
    o = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="sans-serif" font-size="11">' % (W, H),
         '<rect width="100%" height="100%" fill="white"/>',
         '<text x="%d" y="20" font-size="14">%s</text>' % (L, title),
         '<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="black"/>' % (L, T, W - L - R, H - T - B)]
    for i in range(5):
        xv = x0 + (x1 - x0) * i / 4
        yv = y0 + (y1 - y0) * i / 4
        o.append('<text x="%.1f" y="%d" text-anchor="middle">%.0f</text>' % (X(xv), H - B + 15, xv))
        o.append('<text x="%d" y="%.1f" text-anchor="end">%.0f</text>' % (L - 4, Y(yv) + 4, yv))
    o.append('<text x="%d" y="%d" text-anchor="middle">time = period / bits_per_cycle (ps)</text>' % ((W + L) // 2, H - 20))
    o.append('<text x="15" y="%d" transform="rotate(-90 15 %d)" text-anchor="middle">area (um2)</text>' % ((H) // 2, H // 2))
    fr = _front(points, "F3")
    if len(fr) > 1:
        o.append('<polyline fill="none" stroke="red" stroke-width="1.5" points="%s"/>' %
                 " ".join("%.1f,%.1f" % (X(p["F3"]["time"]), Y(p["F3"]["area"])) for p in fr))
    for p in points:
        fid = "F3" if p.get("F3") else "F2"
        bpc = p.get("bits_per_cycle", 1.0) or 1.0
        x, y = X(p[fid]["time"]), Y(p[fid]["area"])
        rx = _rng(p, fid, "min_period_ps", bpc)
        ry = _rng(p, fid, "area_um2", 1)
        col = "blue" if fid == "F3" else "gray"
        if rx:
            o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s"/>' % (X(rx[0]), y, X(rx[1]), y, col))
        if ry:
            o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s"/>' % (x, Y(ry[0]), x, Y(ry[1]), col))
        o.append('<circle cx="%.1f" cy="%.1f" r="3.5" fill="%s" stroke="%s"/>' % (x, y, col if fid == "F3" else "white", col))
        o.append('<text x="%.1f" y="%.1f" font-size="8" fill="%s">%s</text>' % (x + 5, y - 4, col, _short(p, fixed)))
    o.append('<text x="%d" y="%d" font-size="9">filled blue: F3 median, bars = replicate min..max; hollow gray: F2 only; red: F3 front</text>' % (L, T - 6))
    o.append("</svg>")
    return "\n".join(o)


def analyse(path: str, out_dir: Optional[str]) -> List[Dict[str, Any]]:
    d = json.load(open(path))
    band = d.get("band_F3_pct") or d["band_F2_pct"]
    groups: Dict[str, List] = {}
    for p in d["points"]:
        if p.get("F2"):
            groups.setdefault(_group(p), []).append(p)
    res = []
    for g, pts in sorted(groups.items(), key=lambda kv: (len(kv[0]), kv[0])):
        fixed = json.loads(g)
        gs = "".join("_%s%s" % (k, v) for k, v in fixed.items())
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            fn = os.path.join(out_dir, "%s%s_%s.svg" % (d["design"], gs, d["pdk"]))
            with open(fn, "w") as f:
                f.write(svg(pts, fixed, "%s %s %s @%d ps" % (d["design"], g if fixed else "", d["pdk"], d["period_ps"])))
        pk3 = picks(pts, "F3", band)
        pk2 = picks(pts, "F2", d["band_F2_pct"])
        row = {"design": d["design"], "pdk": d["pdk"], "period_ps": d["period_ps"], "group": fixed,
               "band_F3_pct": band, "n": len(pts), "n_F3": sum(1 for p in pts if p.get("F3"))}
        for t in TARGETS:
            if t not in pk3:
                continue
            b = pk3[t]["best"]
            row[t] = {"best": _short(b, fixed), "time": b["F3"]["time"], "area": b["F3"]["area"],
                      "ties": [_short(p, fixed) for p in pk3[t]["ties"]],
                      "F2_best": _short(pk2[t]["best"], fixed) if t in pk2 else None}
        res.append(row)
    return res


def table(rows: List[Dict[str, Any]]) -> str:
    lines = ["| design | group | node | target | best (F3) | time ps | area um2 | ties within band | F2 pick if different |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = ",".join("%s=%s" % kv for kv in r["group"].items()) or "-"
        for t in TARGETS:
            if t not in r:
                continue
            x = r[t]
            lines.append("| %s | %s | %s | %s | %s | %.0f | %.0f | %s | %s |" % (
                r["design"], g, r["pdk"], t, x["best"], x["time"], x["area"],
                "; ".join(x["ties"]) or "-",
                x["F2_best"] if x["F2_best"] != x["best"] else ""))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sweeps", nargs="+")
    ap.add_argument("--out", help="directory for SVG plots")
    ap.add_argument("--json", help="write picks here")
    a = ap.parse_args(argv)
    rows = []
    for s in a.sweeps:
        rows += analyse(s, a.out)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    print(table(rows))


if __name__ == "__main__":
    main()
