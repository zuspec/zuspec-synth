"""Width scaling: fit area and period vs a functional width (phase-1 item 1.10).

For each sweep point the configuration minus the width parameter (e.g.
``ARCH=ks``) is a *family*. On the training sweeps each family's F2 medians
are fitted against the width, and the fit predicts the held-out sweeps.

Two models per family and metric:

* ``prior``: ``y = a*f(W) + b`` with ``f`` chosen from the structure (ripple
  period ~ W, prefix-adder period ~ log2 W, Kogge-Stone area ~ W log2 W,
  multiplier area ~ W^2, ...; see ``PRIOR``);
* ``pow``: ``y = c * W^k`` (log-log least squares), no structural knowledge.

Errors are reported against the design's own F2 band (``band_F2_pct`` of the
training sweep: ``time`` band for period, ``area`` band for area). The pick
check asks, for each held-out width, whether the family with the lowest
predicted area / period is the measured best or ties it within the band.

  python -m zuspec.synth.explore.widthfit --param WIDTH \
      --train explore/results/sweep/addN_sky130hd_1500.json \
      --held explore/results/sweep/addN_sky130hd_1500_w24.json [..] [--json f]
"""
import argparse
import json
import math
import statistics
from typing import Any, Callable, Dict, List, Tuple

BASIS: Dict[str, Callable[[float], float]] = {
    "W": lambda w: w,
    "log2W": lambda w: math.log2(w),
    "WlogW": lambda w: w * math.log2(w),
    "W^2": lambda w: w * w,
}

# (design, ARCH or "*", metric) -> basis. Metric is "area" or "period".
PRIOR: Dict[Tuple[str, str, str], str] = {
    ("addN", "ripple", "area"): "W",
    ("addN", "ripple", "period"): "W",
    ("addN", "sklansky", "area"): "WlogW",
    ("addN", "sklansky", "period"): "log2W",
    ("addN", "ks", "area"): "WlogW",
    ("addN", "ks", "period"): "log2W",
    ("addN", "bk", "area"): "W",
    ("addN", "bk", "period"): "log2W",
    ("mulN", "*", "area"): "W^2",
    ("mulN", "array", "period"): "W",
    ("mulN", "wallace", "period"): "log2W",
}

METRICS = ("area", "period")


def prior_basis(design: str, choices: Dict[str, Any], metric: str) -> str:
    arch = str(choices.get("ARCH", "*"))
    for key in ((design, arch, metric), (design, "*", metric)):
        if key in PRIOR:
            return PRIOR[key]
    return "W"


def fit_affine(xs: List[float], ys: List[float]) -> Tuple[float, float]:
    """Least-squares y = a*x + b (exact for two points)."""
    n = len(xs)
    if n == 1:
        return 0.0, ys[0]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return a, my - a * mx


def predict(model: str, ws: List[float], ys: List[float], w: float) -> float:
    if model == "pow":
        a, b = fit_affine([math.log(x) for x in ws], [math.log(y) for y in ys])
        return math.exp(b) * w ** a
    f = BASIS[model]
    a, b = fit_affine([f(x) for x in ws], ys)
    return a * f(w) + b


def _base_design(name: str) -> str:
    return name.split("__")[0]


def _family(choices: Dict[str, Any], param: str) -> str:
    return ",".join("%s=%s" % (k, v) for k, v in sorted(choices.items()) if k != param)


def _load(paths: List[str]):
    pts = []
    meta = {}
    for p in paths:
        d = json.load(open(p))
        key = (d["design"], d["pdk"])
        meta.setdefault(key, d)
        for pt in d["points"]:
            if pt.get("F2"):
                pts.append((key, pt))
    return pts, meta


def analyse(train: List[str], held: List[str], param: str = "WIDTH") -> Dict[str, Any]:
    tr, meta = _load(train)
    he, _ = _load(held)
    held_w = {(key, float(pt["choices"][param])) for key, pt in he}
    fam: Dict[Tuple, Dict[float, Dict[str, float]]] = {}
    for key, pt in tr:
        if (key, float(pt["choices"][param])) in held_w:
            continue  # never train on a held-out width

        f = (key, _family(pt["choices"], param))
        fam.setdefault(f, {})[float(pt["choices"][param])] = pt["F2"]
    rows = []
    for key, pt in he:
        ch = pt["choices"]
        f = (key, _family(ch, param))
        if f not in fam or key not in meta:
            continue
        w = float(ch[param])
        tw = sorted(fam[f])
        band = meta[key].get("band_F2_pct", {})
        for m in METRICS:
            ys = [fam[f][x][m] for x in tw]
            meas = pt["F2"][m]
            pb = prior_basis(key[0], ch, m)
            bd = band.get("time" if m == "period" else "area", 0.0)
            r = {"design": key[0], "pdk": key[1], "family": f[1], param: w,
                 "metric": m, "measured": meas, "train_widths": tw,
                 "prior_model": pb, "band_pct": bd,
                 "interp": tw[0] < w < tw[-1]}
            for mod, lab in ((pb, "prior"), ("pow", "pow")):
                pr = predict(mod, tw, ys, w)
                e = 100.0 * (pr - meas) / meas
                r[lab] = pr
                r[lab + "_err_pct"] = e
                r[lab + "_in_band"] = abs(e) <= max(bd, 1.0)
            rows.append(r)
    return {"param": param, "rows": rows, "picks": pick_check(rows, param),
            "summary": summary(rows)}


def pick_check(rows: List[Dict[str, Any]], param: str) -> List[Dict[str, Any]]:
    """Per (design, pdk, width, metric): predicted best family vs measured."""
    grp: Dict[Tuple, List[Dict[str, Any]]] = {}
    for r in rows:
        grp.setdefault((r["design"], r["pdk"], r[param], r["metric"]), []).append(r)
    out = []
    for (d, p, w, m), rs in sorted(grp.items()):
        best_meas = min(r["measured"] for r in rs)
        tol = 1.0 + max(rs[0]["band_pct"], 1.0) / 100.0
        ties = sorted(r["family"] for r in rs if r["measured"] <= best_meas * tol)
        res = {"design": d, "pdk": p, param: w, "metric": m, "measured_best": ties}
        for lab in ("prior", "pow"):
            pb = min(rs, key=lambda r: r[lab])["family"]
            res[lab + "_pick"] = pb
            res[lab + "_ok"] = pb in ties
        out.append(res)
    return out


def summary(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grp: Dict[Tuple, List[Dict[str, Any]]] = {}
    for r in rows:
        grp.setdefault((r["design"], r["pdk"], r["metric"]), []).append(r)
    out = []
    for (d, p, m), rs in sorted(grp.items()):
        s = {"design": d, "pdk": p, "metric": m, "n": len(rs), "band_pct": rs[0]["band_pct"]}
        for lab in ("prior", "pow"):
            errs = [abs(r[lab + "_err_pct"]) for r in rs]
            s[lab + "_median_abs_err"] = statistics.median(errs)
            s[lab + "_max_abs_err"] = max(errs)
            s[lab + "_in_band"] = sum(1 for r in rs if r[lab + "_in_band"])
        out.append(s)
    return out


def markdown(res: Dict[str, Any]) -> str:
    param = res["param"]
    L = ["| design | pdk | metric | n | band % | prior med/max err % | in band | pow med/max err % | in band |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in res["summary"]:
        L.append("| %s | %s | %s | %d | %.1f | %.1f / %.1f | %d | %.1f / %.1f | %d |" % (
            s["design"], s["pdk"], s["metric"], s["n"], s["band_pct"],
            s["prior_median_abs_err"], s["prior_max_abs_err"], s["prior_in_band"],
            s["pow_median_abs_err"], s["pow_max_abs_err"], s["pow_in_band"]))
    L += ["", "| design | pdk | %s | metric | measured best (ties) | prior pick | pow pick |" % param,
          "|---|---|---|---|---|---|---|"]
    for p in res["picks"]:
        L.append("| %s | %s | %g | %s | %s | %s%s | %s%s |" % (
            p["design"], p["pdk"], p[param], p["metric"], " / ".join(p["measured_best"]),
            p["prior_pick"], "" if p["prior_ok"] else " (wrong)",
            p["pow_pick"], "" if p["pow_ok"] else " (wrong)"))
    L += ["", "| design | pdk | family | %s | metric | measured | prior (model) err %% | pow err %% |" % param,
          "|---|---|---|---|---|---|---|---|"]
    for r in sorted(res["rows"], key=lambda r: (r["design"], r["pdk"], r["metric"], r["family"], r[param])):
        L.append("| %s | %s | %s | %g%s | %s | %.0f | %+.1f (%s) | %+.1f |" % (
            r["design"], r["pdk"], r["family"], r[param], "" if r["interp"] else " (ext)",
            r["metric"], r["measured"], r["prior_err_pct"], r["prior_model"], r["pow_err_pct"]))
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--held", nargs="+", required=True)
    ap.add_argument("--param", default="WIDTH")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = analyse(a.train, a.held, a.param)
    if a.json:
        with open(a.json, "w") as fp:
            json.dump(res, fp, indent=1)
    print(markdown(res))


if __name__ == "__main__":
    main()
