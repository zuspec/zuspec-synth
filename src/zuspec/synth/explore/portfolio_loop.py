"""Portfolio outer loop over the structural variants of explore.portfolio (fw-hdl-gpform batch 19.4).

19.4a1 (this part): rank and prune.  Per design and T*:

- cycles of each variant come from its equivalence-gate log (``portfolio variants <m> --check --out D``:
  ``D/<name>.log``), against the as-written design's cycles (the ``_plain`` gate: the same gate with no options,
  run here when its log is missing).  Gate log formats read: ``cycles ref CYCLES a g|emit CYCLES b`` (held
  blocks: b), ``gate same n/n cycles cycles=x cycles=y ..`` (axi_dma matrix: sum), ``got n cyc c (plain got n
  cyc p)`` (pc2: c, and p is the plain count).
- predicted cyc_p70 = base cyc_p70 x cycles(variant) / cycles(plain); base = the design's as-written point
  (no options) in its known points (manifest ``loop.points`` and ``explore/bench/results/<design>/*.points.jsonl``).
- predicted area from the 18.4 model (explore.predict) where it has seen the variant's options, else the base area
  (the row says which options it had no data for).
- prune: a variant whose cycles cannot meet T* at the design's best known period even with the inner loop's
  best known cycle gain is dropped: floor = best known cyc_p70 x min(1, cycles(variant) / cycles(plain)) x best
  known period > T*.  (The plain cyc_p70 alone would drop everything on pc2: its rate moves, inner-loop moves,
  take 2.08 -> ~1.4 cyc/item while the depth variants leave the gate's cycles unchanged.)
- order: kept before pruned, then predicted area, cyc_p70, name (seed-free: a rerun gives the same order).

CLI (repo root): ``python -m zuspec.synth.explore.portfolio_loop rank <manifest> --t-star X --gates <dir> [--json]``

19.4a2: successive halving (``run``).  The kept rows of rank (none kept: the one with the lowest T70 floor) plus
the as-written design (round 0 only unless it is kept: the attribution baseline) each run the manifest's inner
loop (``run.cmd``) with budget b0 iterations; each round keeps ceil(n/2) by score (T* met: area, then T70;
unmet after met, by T70; then name) and doubles b; the next round starts from the variant's best point's options.
Rounds stop at one survivor or b > b_max; a lone survivor whose last budget was < b_max gets one run at b_max.
Inner-loop call: ``{t_star}`` replaced; options and budget go as positional start options + ``--max-iter b``
appended, or, when the command names ``$VOPTS`` (shell loops such as cyc141b.sh), in env VOPTS / MI.  Env:
run.env, POINTS=<out>/<variant>_r<k>.points.jsonl, SYNTH_COUNT=1 (the loop prints "syntheses N, screened M").

CLI: ``python -m zuspec.synth.explore.portfolio_loop run <manifest> --t-star X --gates <dir> --out <dir>
[--b0 2] [--b-max 12] [--screen] [--no-perturb]`` -> <out>/portfolio.json, <out>/portfolio.md.

19.4a3: perturbation.  A run that keeps nothing beyond its start (its best point's options are the start, or it
is no better than the variant's best before it) gets one iterated-local-search step before the round ranks it:
from the start options, candidates are swap 1 (one move -> another known move on the same target, e.g.
cstate:prod.o -> slot1:prod.o; known = the design's points and every point the portfolio has seen) then drop 2
(pairs in sorted order); a candidate already started is skipped; with a predict.Model, candidates predicted to
miss T* are dropped and the rest ordered predicted-met (by predicted area) before unknown.  The first candidate
runs once at the same b (files <variant>_r<k>p.*).  The as-written design now stays in every round by default
(``--plain-once``: round 0 only, the 19.4a2 rule) and b0 defaults to 4 (pc2 T* 1.15: b0 2 cut the as-written
line, which needs ~8 iterations, at b 4 and picked area 211; b0 4 reaches 197, the plain loop's point).
"""
import glob
import math
import shlex
import subprocess
import time
import json
import os
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

PLAIN = "_plain"

_HELD = re.compile(r"cycles ref CYCLES (\d+) (?:g|emit|src) CYCLES (\d+)")
_MATRIX = re.compile(r"gate same \d+/\d+ cycles((?: cycles=\d+)+)")
_PC2 = re.compile(r"got \d+ cyc (\d+) \(plain got \d+ cyc (\d+)\)")


def gate_cycles(log_path: str) -> Tuple[Optional[int], Optional[int]]:
    """(variant cycles, plain cycles if the log states them) from one gate log; (None, None) if unread."""
    if not os.path.exists(log_path):
        return None, None
    cyc, plain = None, None
    for l in open(log_path):
        m = _HELD.search(l)
        if m:
            cyc = int(m.group(2))
            continue
        m = _MATRIX.search(l)
        if m:
            cyc = sum(int(x) for x in re.findall(r"cycles=(\d+)", m.group(1)))
            continue
        m = _PC2.search(l)
        if m:
            cyc, plain = (cyc or 0) + int(m.group(1)), (plain or 0) + int(m.group(2))
    return cyc, plain


def design_points(m: dict, root: str) -> List[Dict[str, Any]]:
    """Known points of the design: loop.points and the bench results' point files (passing, v1-or-unmarked)."""
    files = []
    lp = (m.get("loop") or {}).get("points")
    if lp:
        files.append(lp if os.path.isabs(lp) else os.path.join(root, lp))
    files += sorted(glob.glob(os.path.join(root, "explore", "bench", "results", m["design"], "*.points.jsonl")))
    pts = []
    for f in files:
        if not os.path.exists(f):
            continue
        for l in open(f):
            try:
                p = json.loads(l)
            except ValueError:
                continue
            if p.get("check") == "pass" and all(p.get(k) is not None for k in ("area", "period", "cyc_p70")):
                pts.append(p)
    return pts


def base_point(pts: List[Dict[str, Any]], target: Optional[float] = None,
               start: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    """The as-written point (no options, or exactly the manifest's loop.start options when the inner loop always
    starts from those); at the loop target when there is one, else the smallest area."""
    st = sorted(start or [])
    plain = [p for p in pts if sorted(p.get("opts") or []) == st]
    at = [p for p in plain if target is not None and p.get("target") == target]
    c = at or plain
    return min(c, key=lambda p: (p["area"], p["period"])) if c else None


def best_period(pts: List[Dict[str, Any]]) -> Optional[float]:
    return min((p["period"] for p in pts), default=None)


def _order(r: Dict[str, Any]):
    """Kept first, then predicted area (own-design model), simulated cycles, pooled area (sign only), name."""
    big = float("inf")
    a = r.get("area_pred", big)
    return (not r["keep"], a, r.get("cyc_p70") or big, r.get("area_pooled", a), r["name"])


def rank(vs, cycles: Dict[str, Optional[int]], plain_cyc: Optional[int], base: Dict[str, Any],
         period: float, t_star: float, model=None, best_cyc: Optional[float] = None,
         pooled=None) -> List[Dict[str, Any]]:
    """Rows (one per variant name in vs, plus the as-written design) ordered kept-first, then predicted area.

    ``pooled`` (a pool.PoolModel trained on other designs) is used where ``model`` is None or has seen none of a
    variant's options: its area goes to ``area_pooled`` (``area_src`` "pooled") and orders rows only after simulated
    cycles, since across designs only the sign of the area change carries over (predictability.md, Batch 19.5)."""
    rows = []
    for v in [(PLAIN, [])] + [(x.name, list(x.options)) for x in vs]:
        name, opts = v
        c = plain_cyc if name == PLAIN else cycles.get(name)
        r: Dict[str, Any] = {"name": name, "options": opts, "cycles": c}
        if c is None or not plain_cyc:
            r.update(cyc_p70=None, keep=False, why="no gate cycles")
            rows.append(r)
            continue
        r["cyc_p70"] = base["cyc_p70"] * c / plain_cyc
        bc = min(best_cyc, base["cyc_p70"]) if best_cyc is not None else base["cyc_p70"]
        r["cyc_floor"] = bc * min(1.0, c / plain_cyc)
        r["t70_floor"] = r["cyc_floor"] * period
        area, missing, src = base["area"], list(opts), "base"
        if model is not None and opts:
            p = model.predict(base, opts)
            area, missing = p["area"], p["missing"]
            src = "model" if len(missing) < len(opts) else "base"
        r["area_pred"], r["area_missing"] = area, missing
        if pooled is not None and opts and src == "base":
            q = pooled.predict(base, opts)
            if len(q["missing"]) < len(opts):
                r["area_pooled"], r["area_missing"], src = q["area"], q["missing"], "pooled"
        r["area_src"] = src
        r["keep"] = r["t70_floor"] <= t_star
        r["why"] = ("" if r["keep"] else "cycles miss T*: floor %.3f cyc x best period %.3f = %.2f > %g"
                    % (r["cyc_floor"], period, r["t70_floor"], t_star))
        rows.append(r)
    rows.sort(key=_order)
    return rows


def rank_design(manifest_path: str, t_star: float, gates: str, log=print) -> List[Dict[str, Any]]:
    """Variants of the manifest's design (explore.portfolio), gated (logs under ``gates``; the ones missing are run),
    ranked for T*."""
    from . import portfolio as P
    from .manifest import load as mload
    m = mload(manifest_path)
    root = P._root(manifest_path)
    vs, _ = P.variants(manifest_path)
    todo = [v for v in [P.Variant(PLAIN, [], "-", "as written")] + vs
            if not os.path.exists(os.path.join(gates, v.name + ".log"))]
    res = P.check(manifest_path, todo, gates, log=log) if todo else {}
    cycles, plain = {}, None
    for v in vs:
        lp = os.path.join(gates, v.name + ".log")
        st = res.get(v.name) or _status(lp)
        c, p = gate_cycles(lp)
        cycles[v.name] = c if st == "pass" else None
        plain = plain or p
    pc, pp = gate_cycles(os.path.join(gates, PLAIN + ".log"))
    plain = pc or pp or plain
    pts = design_points(m, root)
    base = base_point(pts, (m.get("loop") or {}).get("target"), (m.get("loop") or {}).get("start"))
    if base is None:
        raise ValueError("%s: no as-written point in the design's points" % manifest_path)
    model = None
    lp = (m.get("loop") or {}).get("points")
    if lp:
        from . import predict as PR
        f = lp if os.path.isabs(lp) else os.path.join(root, lp)
        if os.path.exists(f):
            model = PR.Model(PR.load(f))
    rows = rank(vs, cycles, plain, base, best_period(pts), t_star, model,
                best_cyc=min(p["cyc_p70"] for p in pts), pooled=pooled_model(root, m["design"]))
    return drop_in_start(rows, (m.get("loop") or {}).get("start"))


def pooled_model(root: str, design: str):
    """pool.PoolModel over the pooled snapshot (pool.SNAPSHOT), trained on every design but ``design``; None when the
    snapshot is missing or has no other design."""
    from . import pool as PO
    f = os.path.join(root, PO.SNAPSHOT)
    if not os.path.exists(f):
        return None
    pts = PO.load_sources([("*", f)])
    train = sorted({k[0] for k in pts} - {design})
    return PO.PoolModel(pts, train) if train else None


def drop_in_start(rows: List[Dict[str, Any]], start: Optional[List[str]]) -> List[Dict[str, Any]]:
    """Variants whose options the inner loop's start (manifest loop.start) already holds are the as-written run
    under another name: not kept."""
    st = set(start or [])
    if not st:
        return rows
    for r in rows:
        if r["name"] != PLAIN and r["keep"] and set(r["options"]) <= st:
            r["keep"], r["why"] = False, "in loop.start (same as as written)"
    rows.sort(key=_order)
    return rows


def _status(log_path: str) -> str:
    """Verdict of an existing gate log: the ``# gate: <v>`` line check() appends; logs from before that line
    existed count as pass when they state cycles (failing and refused gates stop before the cycles line)."""
    if not os.path.exists(log_path):
        return "missing"
    for l in open(log_path):
        if l.startswith("# gate: "):
            return l.split()[2]
    return "pass" if gate_cycles(log_path)[0] is not None else "fail"


def table(rows: List[Dict[str, Any]]) -> str:
    out = ["| variant | cycles | cyc_p70 | cyc floor | T70 floor | area (pred) | area (pooled) | kept | options / why |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda k, fmt: (fmt % r[k]) if r.get(k) is not None else "-"
        out.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s%s |" % (
            r["name"], f("cycles", "%d"), f("cyc_p70", "%.3f"), f("cyc_floor", "%.3f"), f("t70_floor", "%.2f"), f("area_pred", "%.0f"),
            f("area_pooled", "%.0f"),
            "yes" if r["keep"] else "no", " ".join(r["options"]) or "(as written)",
            ("; " + r["why"]) if r.get("why") else ""))
    return "\n".join(out)


_SYN = re.compile(r"syntheses (\d+), screened (\d+)")


def _read_points(path: str) -> List[Dict[str, Any]]:
    from .bench import read_points
    return read_points(path)


def score(pts: List[Dict[str, Any]], t_star: float) -> Tuple:
    """Sort key of a variant's points for T* (lower = better): met (area, t70) before unmet (t70)."""
    from .bench import best_point
    b = best_point(pts, t_star)
    if b is not None:
        return (0, b["area"], b["t70"])
    from .manifest import PROTOCOL
    t = [p["t70"] for p in pts if p.get("check") == "pass" and p.get("protocol") == PROTOCOL and p.get("t70") is not None]
    return (1, min(t), 0.0) if t else (2, 0.0, 0.0)


def best_of(pts: List[Dict[str, Any]], t_star: float) -> Optional[Dict[str, Any]]:
    """Best point for T* (met: least area; else least t70)."""
    from .bench import best_point
    b = best_point(pts, t_star)
    if b is not None:
        return b
    from .manifest import PROTOCOL
    ok = [p for p in pts if p.get("check") == "pass" and p.get("protocol") == PROTOCOL and p.get("t70") is not None]
    return min(ok, key=lambda p: (p["t70"], p.get("area") or 0, len(p.get("opts") or ()))) if ok else None


def inner_cmd(m: dict, t_star: float, opts: List[str], b: int) -> Tuple[str, Dict[str, str]]:
    """Shell command + extra env of one inner-loop run (see module doc)."""
    cmd = m["run"]["cmd"].replace("{t_star}", "%g" % t_star)
    env = {k: str(v) for k, v in (m["run"].get("env") or {}).items()}
    if "VOPTS" in cmd:
        have = set(w.strip('"\'') for w in re.split(r'[\s="]+', cmd))   # options the command already passes
        env.update(VOPTS=" ".join(o for o in opts if o not in have), MI=str(b))
        if "NIT" in cmd:          # replay drivers (axi cyc141b.sh): one fresh synthesis per iteration
            env["NIT"] = str(b)
    else:
        cmd += "".join(" " + shlex.quote(o) for o in opts) + " --max-iter %d" % b
    return cmd, env


def _finished(lf: str, pf: str, cmd: str, extra: Dict[str, str]):
    """(syntheses, seconds) of a finished earlier inner run with the same command, else None."""
    if not (os.path.exists(lf) and os.path.exists(pf)):
        return None
    lines = open(lf).read().splitlines()
    if lines[:2] != ["# cmd: %s" % cmd, "# env: %s" % json.dumps(extra)]:
        return None
    mo, secs = None, 0.0
    for l in lines:
        mo = _SYN.search(l) or mo
        if l.startswith("# secs: "):
            secs = float(l.split()[2])
    return (int(mo.group(1)), secs) if mo else None


def make_runner(m: dict, root: str, t_star: float, out: str, screen: bool = False, log=print, resume: bool = False):
    """run_one(name, opts, b, k) -> (points, syntheses, seconds) for the manifest's inner loop.
    resume: reuse an earlier finished run in <out> with the same command (logs end in 'syntheses N')."""
    def run_one(name, opts, b, k):
        pf = os.path.join(out, "%s_r%s.points.jsonl" % (name, k))
        lf = os.path.join(out, "%s_r%s.log" % (name, k))
        cmd, extra = inner_cmd(m, t_star, opts, b)
        done = _finished(lf, pf, cmd, extra) if resume else None
        if done is not None:
            log("round %s %s b=%d: reused %s" % (k, name, b, lf))
            return _read_points(pf), done[0], done[1]
        if os.path.exists(pf):
            os.remove(pf)
        env = dict(os.environ, **extra, POINTS=os.path.abspath(pf), SYNTH_COUNT="1")
        if screen:
            sp = (m.get("loop") or {}).get("points")
            env["SCREEN"] = "1"
            if sp:
                env["SCREEN_POINTS"] = sp if os.path.isabs(sp) else os.path.join(root, sp)
        log("round %s %s b=%d: %s" % (k, name, b, cmd))
        t0 = time.time()
        with open(lf, "w") as fh:
            fh.write("# cmd: %s\n# env: %s\n" % (cmd, json.dumps(extra)))
            fh.flush()
            rc = subprocess.call(cmd, shell=True, cwd=root, env=env, stdout=fh, stderr=subprocess.STDOUT)
        secs = time.time() - t0
        with open(lf, "a") as fh:
            fh.write("# secs: %.1f rc %d\n" % (secs, rc))
        mo = None
        for l in open(lf):
            mo = _SYN.search(l) or mo
        if rc != 0:
            log("  %s round %s: exit %d (log %s)" % (name, k, rc, lf))
        return _read_points(pf), (int(mo.group(1)) if mo else None), secs
    return run_one


def _target(move: str) -> str:
    """What a move acts on: 'cstate:prod.o' -> 'prod.o', 'depth:cons.i=0' -> 'cons.i'."""
    return move.split(":", 1)[-1].split("=", 1)[0]


def stagnant(pts: List[Dict[str, Any]], start: List[str], prev: Optional[Dict[str, Any]], t_star: float) -> bool:
    """True when a run kept nothing beyond its start: no point, best point's options = start, or no better than
    the variant's best before the run (prev)."""
    b = best_of(pts, t_star)
    if b is None or sorted(b.get("opts") or []) == sorted(start):
        return True
    return prev is not None and score([prev], t_star) <= score([b], t_star)


def perturb_candidates(start: List[str], pool: List[str], tried: List[List[str]], model=None,
                       base: Optional[Dict[str, Any]] = None, t_star: Optional[float] = None) -> List[List[str]]:
    """ILS candidates from start (see module doc 19.4a3), in the order they would be tried."""
    import itertools
    st0 = sorted(set(start))
    seen = set(tuple(sorted(t)) for t in tried) | {tuple(st0)}
    out: List[List[str]] = []
    for m in st0:
        for m2 in sorted(set(pool)):
            if m2 != m and m2 not in st0 and _target(m2) == _target(m):
                out.append(sorted([x for x in st0 if x != m] + [m2]))
    for a, b in itertools.combinations(st0, 2):
        out.append([x for x in st0 if x not in (a, b)])
    res, keys = [], set()
    for c in out:
        t = tuple(c)
        if t in seen or t in keys or len({_target(x) for x in c}) != len(c):
            continue
        keys.add(t)
        res.append(c)
    if model is None or base is None or t_star is None:
        return res
    met, unk = [], []
    for i, c in enumerate(res):
        p = model.predict(base, c)
        if p["missing"]:
            unk.append((i, c))
        elif p["t70"] <= t_star:
            met.append((p["area"], i, c))
    return [c for _, _, c in sorted(met)] + [c for _, c in unk]


def halving(entries: List[Tuple[str, List[str]]], run_one, t_star: float, b0: int = 2, b_max: int = 12,
            plain_once: bool = True, perturb: Optional[Callable[..., List[List[str]]]] = None,
            pool: Optional[List[str]] = None, log=print) -> Dict[str, Any]:
    """Successive halving over entries [(name, start options)] (the first may be PLAIN: with plain_once it runs in
    round 0 only).  Returns {"rounds": [...], "variants": {name: {...}}, "winner": name}."""
    V: Dict[str, Dict[str, Any]] = {n: {"name": n, "options": list(o), "points": [], "runs": [], "syntheses": 0,
                                        "seconds": 0.0} for n, o in entries}
    alive = [n for n, _ in entries]
    rounds, b, k = [], b0, 0

    known = set(pool or [])

    def run(n, start, b, k, tag):
        v = V[n]
        pts, syn, secs = run_one(n, start, b, tag)
        v["points"] += pts
        v["syntheses"] += syn or 0
        v["seconds"] += secs
        v["runs"].append({"round": k, "b": b, "start": start, "syntheses": syn, "seconds": round(secs, 1),
                          "score": list(score(pts, t_star))} if tag == k else
                         {"round": k, "b": b, "start": start, "syntheses": syn, "seconds": round(secs, 1),
                          "score": list(score(pts, t_star)), "perturb": True})
        for p in pts:
            known.update(p.get("opts") or [])
        return pts

    def one(n, b, k):
        v = V[n]
        bp = best_of(v["points"], t_star)
        start = list(bp["opts"]) if bp else v["options"]
        pts = run(n, start, b, k, k)
        if perturb is None or not stagnant(pts, start, bp, t_star):
            return
        tried = [r["start"] for r in v["runs"]]
        cs = perturb(start, sorted(known), tried)
        if cs:
            log("  %s round %d: kept nothing; perturb %s -> %s" % (n, k, " ".join(start), " ".join(cs[0])))
            run(n, cs[0], b, k, "%dp" % k)

    while True:
        for n in alive:
            one(n, b, k)
        ranked = sorted(alive, key=lambda n: (score(V[n]["points"], t_star), n))
        cand = [n for n in ranked if not (plain_once and n == PLAIN and k == 0 and len(ranked) > 1)]
        keep = cand[:max(1, math.ceil(len(cand) / 2.0))] if len(cand) > 1 else cand
        rounds.append({"round": k, "b": b, "ran": list(alive), "order": ranked, "kept": keep})
        log("round %d (b=%d): order %s, kept %s" % (k, b, " ".join(ranked), " ".join(keep)))
        alive, b, k = keep, b * 2, k + 1
        if len(alive) <= 1 or b > b_max:
            break
    if len(alive) == 1 and rounds[-1]["b"] < b_max:
        one(alive[0], b_max, k)
        rounds.append({"round": k, "b": b_max, "ran": list(alive), "order": list(alive), "kept": list(alive)})
    win = sorted(alive, key=lambda n: (score(V[n]["points"], t_star), n))[0]
    for v in V.values():
        v["best"] = best_of(v["points"], t_star)
        v["met"] = bool(v["best"] and v["best"]["t70"] <= t_star)
        del v["points"]
    return {"rounds": rounds, "variants": V, "winner": win, "syntheses": sum(v["syntheses"] for v in V.values()),
            "seconds": round(sum(v["seconds"] for v in V.values()), 1)}


def run_design(manifest_path: str, t_star: float, gates: str, out: str, b0: int = 4, b_max: int = 12,
               screen: bool = False, perturb: bool = True, keep_plain: bool = True, log=print,
               resume: bool = False) -> Dict[str, Any]:
    from . import portfolio as P
    from .manifest import load as mload
    m = mload(manifest_path)
    if not m.get("run"):
        raise ValueError("%s: no run.cmd" % manifest_path)
    root = P._root(manifest_path)
    os.makedirs(out, exist_ok=True)
    rows = rank_design(manifest_path, t_star, gates, log=log)
    kept = [r for r in rows if r["keep"]]
    note = ""
    if not kept:
        fl = [r for r in rows if r.get("t70_floor") is not None]
        kept = [min(fl, key=lambda r: (r["t70_floor"], r["name"]))] if fl else []
        note = "none met floor"
    entries = [(PLAIN, [])] + [(r["name"], r["options"]) for r in kept if r["name"] != PLAIN]
    plain_kept = keep_plain or any(r["name"] == PLAIN and r["keep"] for r in rows)
    pf = None
    if perturb:
        pts = design_points(m, root)
        base = base_point(pts, (m.get("loop") or {}).get("target"), (m.get("loop") or {}).get("start"))
        model = None
        lp = (m.get("loop") or {}).get("points")
        if lp:
            from . import predict as PR
            f = lp if os.path.isabs(lp) else os.path.join(root, lp)
            model = PR.Model(PR.load(f)) if os.path.exists(f) else None
        pool = sorted({o for p in pts for o in (p.get("opts") or [])})
        pf = lambda start, known, tried: perturb_candidates(start, list(known) + pool, tried, model, base, t_star)
    res = halving(entries, make_runner(m, root, t_star, out, screen, log, resume), t_star, b0, b_max,
                  plain_once=not plain_kept, perturb=pf, log=log)
    res.update(design=m.get("design"), t_star=t_star, rank=rows, note=note, b0=b0, b_max=b_max,
               perturb=perturb, keep_plain=plain_kept)
    json.dump(res, open(os.path.join(out, "portfolio.json"), "w"), indent=1, default=str)
    open(os.path.join(out, "portfolio.md"), "w").write(run_table(res) + "\n")
    return res


def run_table(res: Dict[str, Any]) -> str:
    out = ["T* %g, winner %s, syntheses %d, tool %.0f s%s" % (res["t_star"], res["winner"], res["syntheses"],
           res["seconds"], (" (" + res["note"] + ")") if res.get("note") else ""),
           "", "| variant | rounds (b) | syntheses | s | met | best area | best t70 | best opts |", "|---|---|---|---|---|---|---|---|"]
    for n, v in res["variants"].items():
        bp = v.get("best") or {}
        out.append("| %s | %s | %d | %.0f | %s | %s | %s | %s |" % (
            n, ",".join(str(r["b"]) + ("p" if r.get("perturb") else "") for r in v["runs"]), v["syntheses"], v["seconds"], "yes" if v["met"] else "no",
            bp.get("area", "-"), bp.get("t70", "-"), " ".join(bp.get("opts") or [])))
    return "\n".join(out)


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) < 2 or a[0] not in ("rank", "run") or "--t-star" not in a or "--gates" not in a \
            or (a[0] == "run" and "--out" not in a):
        print("usage: python -m zuspec.synth.explore.portfolio_loop rank <manifest> --t-star X --gates <dir> [--json]\n"
              "       python -m zuspec.synth.explore.portfolio_loop run <manifest> --t-star X --gates <dir> --out <dir> "
              "[--b0 4] [--b-max 12] [--screen] [--no-perturb] [--plain-once] [--resume]", file=sys.stderr)
        return 2
    val = lambda f, d: a[a.index(f) + 1] if f in a else d
    if a[0] == "run":
        res = run_design(a[1], float(val("--t-star", 0)), val("--gates", ""), val("--out", ""),
                         int(val("--b0", 4)), int(val("--b-max", 12)), "--screen" in a,
                         perturb="--no-perturb" not in a, keep_plain="--plain-once" not in a,
                         resume="--resume" in a)
        print(run_table(res))
        return 0
    rows = rank_design(a[1], float(a[a.index("--t-star") + 1]), a[a.index("--gates") + 1])
    print(json.dumps(rows, indent=1) if "--json" in a else table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
