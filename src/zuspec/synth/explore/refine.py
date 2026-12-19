"""Refinement loop v0: synthesis worst paths drive pipeline-cut moves.

The loop works on a *cut space*: a pipelined datapath whose register
boundaries are numbered 0..T, with an input register before boundary 0
(boundary -1) and an output register after T (boundary T + 1). A
configuration is the sorted tuple of boundaries that hold a register.

Each iteration:

1. evaluate the current cuts (caller's ``evaluate(cuts)``: emit RTL, run F2,
   return achieved period, area and the OpenSTA ``report_checks`` text);
2. parse the worst path (:func:`parse_worst_path`) and map its start and end
   registers to boundaries with the caller's ``boundary_of(name)``; the worst
   stage is the segment between them;
3. propose moves that shorten that stage (:func:`moves`): pull its end cut
   back or push its start cut forward, half-way first, then one boundary;
   optionally add a stage at its midpoint;
4. equivalence-check each candidate (caller's ``check(cuts)``, e.g. a
   self-checking tb), evaluate it, and keep it only if the period improves by
   more than the noise band (monotone: the best never gets worse).

The loop stops when no move of the worst stage helps, or after ``max_iter``
evaluations. Every evaluation is recorded in the returned history, so the
caller can count iterations per decision.

Retiming stays off in the flow: the loop, not ABC, decides where registers go.
"""
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

Cuts = Tuple[int, ...]

_START = re.compile(r"^Startpoint:\s*(\S+)")
_END = re.compile(r"^Endpoint:\s*(\S+)")
_ARR = re.compile(r"^\s*(-?[\d.]+)\s+data arrival time")
_SLK = re.compile(r"^\s*(-?[\d.]+)\s+slack\b")


def parse_paths(text: str, n: Optional[int] = None) -> List[Dict[str, Any]]:
    """All (or the first ``n``) paths of an OpenSTA ``report_checks`` report, in report order,
    each {start, end, arrival, slack}. A path without its slack line is dropped."""
    out: List[Dict[str, Any]] = []
    for chunk in re.split(r"(?m)^(?=Startpoint:)", text):
        p = parse_worst_path(chunk)
        if p is not None:
            out.append(p)
            if n is not None and len(out) >= n:
                break
    return out


def path_group(name: str) -> str:
    """18.3: endpoint group of a (G-form or netlist) path end: bit indices and the ``{actions}`` suffix
    dropped, e.g. ``wr e(wr_eng).run state addr[14] {start,issue_aw}`` -> ``wr e(wr_eng).run state addr``."""
    return re.sub(r"\s*\{[^}]*\}\s*$", "", re.sub(r"\[\d+\]", "", name)).strip()


def group_paths(paths: Sequence[Dict[str, Any]], n: int = 20) -> List[List[Any]]:
    """18.3: the top ``n`` endpoint groups of a path list ({start, end, arrival, slack}, any order), worst
    slack first: [[group, arrival_ns, slack_ns, paths in group, start group of its worst path], ...].
    arrival / slack are those of the group's worst-slack path."""
    g: Dict[str, List[Any]] = {}
    for p in paths:
        k = path_group(p["end"])
        if k not in g:
            g[k] = [k, p["arrival"], p["slack"], 0, path_group(p["start"])]
        elif p["slack"] < g[k][2]:
            g[k][1:3] = [p["arrival"], p["slack"]]; g[k][4] = path_group(p["start"])
        g[k][3] += 1
    return sorted(g.values(), key=lambda r: (r[2], -r[1], r[0]))[:n]


def parse_worst_path(text: str) -> Optional[Dict[str, Any]]:
    """First path of an OpenSTA ``report_checks -path_delay max`` (the worst).

    Returns {start, end, arrival, slack} (times in the report's unit) or None.
    Register names keep the flop-suffix synthesis adds (``q[3]$_DFF_P_``);
    use :func:`reg_base` to strip it.
    """
    cur: Dict[str, Any] = {}
    for ln in text.splitlines():
        m = _START.match(ln)
        if m and "start" not in cur:
            cur["start"] = m.group(1)
            continue
        m = _END.match(ln)
        if m and "start" in cur and "end" not in cur:
            cur["end"] = m.group(1)
            continue
        m = _ARR.match(ln)
        if m and "end" in cur and "arrival" not in cur:
            cur["arrival"] = float(m.group(1))
            continue
        m = _SLK.match(ln)
        if m and "arrival" in cur:
            cur["slack"] = float(m.group(1))
            return cur
    return None


def reg_base(name: str) -> str:
    """Strip yosys flop suffixes and bit selects: ``a.b[3].q[7]$_SDFF_PP0_`` -> ``a.b[3].q``."""
    name = name.split("$", 1)[0]
    name = name.replace("\\", "")
    return re.sub(r"\[\d+\]$", "", name)


@dataclass
class Step:
    it: int
    cuts: Cuts
    move: str
    period: Optional[float]
    area: Optional[float]
    stage: Optional[Tuple[int, int]]
    worst: Optional[Dict[str, Any]]
    kept: bool
    check: str = ""


@dataclass
class Result:
    best: Cuts
    best_period: float
    history: List[Step] = field(default_factory=list)

    def table(self) -> str:
        rows = ["| it | move | cuts | check | period | area | worst stage (start -> end) | kept |",
                "|---|---|---|---|---|---|---|---|"]
        for s in self.history:
            w = s.worst or {}
            ws = "%s..%s (%s -> %s)" % (s.stage[0], s.stage[1], reg_base(w.get("start", "?")),
                                        reg_base(w.get("end", "?"))) if s.stage else "-"
            rows.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
                s.it, s.move, list(s.cuts), s.check or "-",
                "%.0f" % s.period if s.period is not None else "-",
                "%.0f" % s.area if s.area is not None else "-", ws, "yes" if s.kept else "no"))
        return "\n".join(rows)


def moves(cuts: Cuts, stage: Tuple[int, int], T: int, allow_add: bool = False) -> List[Tuple[str, Cuts]]:
    """Candidate cut sets that shorten the stage between boundaries stage[0] and stage[1].

    stage[0] = -1 is the input register, stage[1] = T + 1 the output register;
    those do not move. A moved cut stays strictly between its neighbours.
    """
    s, e = stage
    cs = list(cuts)
    out: List[Tuple[str, Cuts]] = []
    seen = set()

    def add(name, new):
        t = tuple(sorted(new))
        if t != tuple(cuts) and t not in seen and len(set(t)) == len(t) \
                and all(0 <= b <= T for b in t):
            seen.add(t)
            out.append((name, t))

    mid = (s + e) // 2
    if e in cs:                                   # pull the end cut back
        i = cs.index(e)
        lo = cs[i - 1] if i > 0 else -1
        for tgt in (max(mid, lo + 1), e - 1):
            if lo < tgt < e:
                add("end %d->%d" % (e, tgt), cs[:i] + [tgt] + cs[i + 1:])
    if s in cs:                                   # push the start cut forward
        i = cs.index(s)
        hi = cs[i + 1] if i + 1 < len(cs) else T + 1
        for tgt in (min(mid + 1, hi - 1), s + 1):
            if s < tgt < hi:
                add("start %d->%d" % (s, tgt), cs[:i] + [tgt] + cs[i + 1:])
    if allow_add and s + 1 < e:
        m = max(s + 1, min(mid, e - 1, T))
        if m not in cs and 0 <= m <= T:
            add("add %d" % m, cs + [m])
    return out


def is_tail(cuts: Cuts, stage: Optional[Tuple[int, int]], T: int, allow_add: bool = False) -> bool:
    """True if the worst stage cannot be shortened by any cut move (unmapped, or no candidate)."""
    return stage is None or not moves(cuts, stage, T, allow_add)


def refine(evaluate: Callable[[Cuts], Dict[str, Any]],
           boundary_of: Callable[[str], Optional[int]],
           cuts0: Sequence[int], T: int,
           check: Optional[Callable[[Cuts], str]] = None,
           noise: float = 0.03, max_iter: int = 8,
           allow_add: bool = False,
           log: Optional[Callable[[str], None]] = None,
           cut_noise: Optional[float] = None,
           lookahead: int = 0) -> Result:
    """Run the loop from ``cuts0``.

    evaluate(cuts) -> {period, area, report}  (report: OpenSTA text)
    boundary_of(reg_name) -> boundary in -1..T+1, or None if not a cut register
    check(cuts) -> "PASS" or a failure string (candidate rejected unless PASS)
    noise: relative band; a move is kept only if period < best * (1 - noise).

    Loop v1 (batch 10.3), both off by default (= v0):
    cut_noise: band used unless the worst paths of both the best and the candidate are in an
      uncuttable tail (``is_tail``); tail-vs-tail comparisons keep ``noise``. Tail noise is
      ~10 %, cut-stage noise is small, so a 3 % band for both drops real gains.
    lookahead: when no move of the best placement is kept, restart from up to this many
      evaluated-but-dropped placements (best period first) and try their moves: a two-cut move
      that the one-cut neighbourhood cannot reach. A result is kept only if it beats the best.
    """
    cache: Dict[Cuts, Dict[str, Any]] = {}

    def ev(c: Cuts) -> Dict[str, Any]:
        if c not in cache:
            r = evaluate(c)
            r["worst"] = parse_worst_path(r.get("report", "") or "")
            r["stage"] = None
            if r["worst"]:
                a = boundary_of(r["worst"]["start"])
                b = boundary_of(r["worst"]["end"])
                if a is not None and b is not None:
                    r["stage"] = (a, b)
            cache[c] = r
        return cache[c]

    def band(a: Cuts, b: Cuts) -> float:
        if cut_noise is None:
            return noise
        if is_tail(a, cache[a]["stage"], T, allow_add) and is_tail(b, cache[b]["stage"], T, allow_add):
            return noise
        return cut_noise

    cur = tuple(sorted(cuts0))
    r = ev(cur)
    res = Result(cur, r["period"])
    it = 0
    res.history.append(Step(it, cur, "start", r["period"], r.get("area"), r["stage"], r["worst"], True,
                            check(cur) if check else ""))
    tried = set([cur])
    dropped: List[Cuts] = []
    used = set()
    restarts = 0
    while it < max_iter:
        r = cache[res.best]
        if r["stage"] is None:
            if log:
                log("worst path does not map to boundaries: %s" % r["worst"])
            break
        bases = [(res.best, "")]
        improved = False
        while bases and not improved and it < max_iter:
            base, pre = bases.pop(0)
            rb = cache[base]
            if rb["stage"] is None:
                continue
            for name, cand in moves(base, rb["stage"], T, allow_add):
                if cand in tried:
                    continue
                tried.add(cand)
                name = pre + name
                ck = check(cand) if check else ""
                if check and not ck.startswith("PASS"):
                    res.history.append(Step(it, cand, name, None, None, None, None, False, ck))
                    continue
                it += 1
                rc = ev(cand)
                keep = rc["period"] < res.best_period * (1.0 - band(res.best, cand))
                res.history.append(Step(it, cand, name, rc["period"], rc.get("area"), rc["stage"],
                                        rc["worst"], keep, ck))
                if log:
                    log("it %d %s %s -> %.0f (%s)" % (it, name, list(cand), rc["period"],
                                                      "keep" if keep else "drop"))
                if keep:
                    res.best, res.best_period = cand, rc["period"]
                    improved = True
                    break
                dropped.append(cand)
                if it >= max_iter:
                    break
            if not improved and not bases and restarts < lookahead:
                # restart from the best dropped placement not yet used as a base
                for c in sorted(dropped, key=lambda c: cache[c]["period"]):
                    if c not in used:
                        used.add(c)
                        restarts += 1
                        bases.append((c, "via %s: " % list(c)))
                        if log:
                            log("restart from %s (%.0f)" % (list(c), cache[c]["period"]))
                        break
        if not improved:
            break
    return res


# ---------------------------------------------------------------------------
# Loop v1, option moves (batch 10.3b): lowering options instead of cuts.
#
# A configuration is a sorted tuple of option tokens (e.g. "fix:9a",
# "bypass:c", "depth:wr_sts.ent=0").  The caller's ``evaluate(opts)`` returns
# ``{"period", "area", "feats", "check"}``; ``feats`` are what the move table's
# triggers read (worst-path G-form names, area by instance / kind, ...), and
# ``check`` is "pass" or a failure text (equivalence / held-out bench).
#
# Keep rule (:func:`keep_option`), candidate c against the best b:
#   period move: c.period < b.period * (1 - noise) and
#                c.area <= b.area * (1 + area_band)
#   area move:   c.area < b.area * (1 - area_noise) and
#                (c.period <= b.period * (1 + noise) or the worst path's
#                 G-form start/end registers are the same as b's)
# The second clause of the area move: when the worst path is the same
# registers (its logic is untouched by the move), a period change is placement
# / synthesis variance, not the move's effect (seen in 10.1: 5.58 -> 6.54 ns
# on an unchanged path).  Candidates are tried in table order; the first kept
# one becomes the best (first improvement), then triggers are re-read.
# ---------------------------------------------------------------------------
Opts = Tuple[str, ...]


@dataclass
class OptionMove:
    name: str                                   # option token added by the move
    fires: Callable[[Dict[str, Any]], bool]     # trigger on the best's feats
    why: str = ""


@dataclass
class OptStep:
    it: int
    opts: Opts
    move: str
    period: Optional[float]
    area: Optional[float]
    worst: str
    check: str
    kept: bool
    rule: str = ""
    t70: Optional[float] = None


@dataclass
class OptResult:
    best: Opts
    best_period: float
    best_area: float
    history: List[OptStep] = field(default_factory=list)

    def table(self) -> str:
        t = any(s.t70 is not None for s in self.history)    # T70 column only when the caller scores it
        rows = ["| it | move | options | check | period |%s area | worst path (G-form) | kept |" % (" T70 |" if t else ""),
                "|---|---|---|---|---|---|---|---|" + ("---|" if t else "")]
        for s in self.history:
            rows.append("| %d | %s | %s | %s | %s |%s %s | %s | %s |" % (
                s.it, s.move, " ".join(s.opts) or "(none)", s.check or "-",
                "%.2f" % s.period if s.period is not None else "-",
                (" %.2f |" % s.t70 if s.t70 is not None else " - |") if t else "",
                "%.0f" % s.area if s.area is not None else "-", s.worst or "-",
                ("yes (%s)" % s.rule) if s.kept else ("no (%s)" % s.rule if s.rule else "no")))
        return "\n".join(rows)


def worst_key(feats: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """(start, end) of the worst path, bit selects dropped."""
    w = (feats or {}).get("worst") or []
    if not w:
        return None
    s, e = w[0]
    return (re.sub(r"\[\d+\]", "", s), re.sub(r"\[\d+\]", "", e))


def keep_option(b: Dict[str, Any], c: Dict[str, Any], noise: float = 0.03,
                area_noise: float = 0.005, area_band: float = 0.05) -> Tuple[bool, str]:
    """Keep rule of the option loop; returns (keep, which clause)."""
    if c.get("check", "pass") != "pass" or c.get("period") is None:
        return False, "check"
    bp, ba, cp, ca = b["period"], b["area"], c["period"], c["area"]
    if cp < bp * (1 - noise) and ca <= ba * (1 + area_band):
        return True, "period"
    if ca < ba * (1 - area_noise):
        if cp <= bp * (1 + noise):
            return True, "area"
        wb, wc = worst_key(b.get("feats")), worst_key(c.get("feats"))
        if wb is not None and wb == wc:
            return True, "area, same worst path"
        return False, "period worse"
    return False, "no gain"


def keep_option_t70(b: Dict[str, Any], c: Dict[str, Any], noise: float = 0.01,
                    area_noise: float = 0.005, area_band: float = 0.05) -> Tuple[bool, str]:
    """Keep rule on time per item (``t70`` = period x clocks per item at p70; batch 12).

      T70 move:  c.t70 < b.t70 * (1 - noise) and c.area <= b.area * (1 + area_band)
      area move: c.area < b.area * (1 - area_noise) and c.t70 <= b.t70 * (1 + noise)
    Pass it as ``refine_options(..., keep=keep_option_t70)``; ``evaluate`` must return ``t70``.
    """
    if c.get("check", "pass") != "pass" or c.get("t70") is None:
        return False, "check"
    bt, ba, ct, ca = b["t70"], b["area"], c["t70"], c["area"]
    if ct < bt * (1 - noise) and ca <= ba * (1 + area_band):
        return True, "T70"
    if ca < ba * (1 - area_noise):
        if ct <= bt * (1 + noise):
            return True, "area"
        return False, "T70 worse"
    return False, "no gain"


def keep_threshold(t_star: float, b: Dict[str, Any], c: Dict[str, Any], noise: float = 0.01,
                   area_noise: float = 0.005, area_band: float = 0.05,
                   infeasible: Optional[Callable[..., Tuple[bool, str]]] = None) -> Tuple[bool, str]:
    """Keep rule for "least area that meets T70 <= t_star" (batch 14; opt-in).

      b infeasible (b.t70 > t_star):
        c feasible             -> keep ("meets T*"), whatever its area
        c infeasible           -> ``infeasible(b, c, ...)`` (default :func:`keep_option_t70`)
      b feasible:
        c infeasible           -> drop ("misses T*")
        c feasible             -> keep iff c.area < b.area * (1 - area_noise) ("area"); no T70 bonus
    Use it as ``refine_options(..., keep=make_keep_threshold(t_star))``.
    """
    if c.get("check", "pass") != "pass" or c.get("t70") is None or c.get("area") is None:
        return False, "check"
    bf, cf = b["t70"] <= t_star, c["t70"] <= t_star
    if not bf:
        if cf:
            return True, "meets T*"
        return (infeasible or keep_option_t70)(b, c, noise, area_noise, area_band)
    if not cf:
        return False, "misses T*"
    if c["area"] < b["area"] * (1 - area_noise):
        return True, "area"
    return False, "no gain"


def make_keep_threshold(t_star: float, infeasible: Optional[Callable[..., Tuple[bool, str]]] = None
                        ) -> Callable[..., Tuple[bool, str]]:
    """``keep_threshold`` bound to ``t_star``, with the ``refine_options`` keep signature."""
    def keep(b, c, noise=0.01, area_noise=0.005, area_band=0.05):
        return keep_threshold(t_star, b, c, noise, area_noise, area_band, infeasible)
    keep.__name__ = "keep_threshold_%g" % t_star
    return keep


def threshold_best(points: Sequence[Dict[str, Any]], t_star: float) -> Optional[Dict[str, Any]]:
    """Best of a set of scored points under T*: least area among T70 <= t_star (ties: smaller T70);
    if none meets it, least T70 (ties: smaller area).  Points that fail their check are ignored."""
    ok = [p for p in points if p.get("check", "pass") == "pass" and p.get("t70") is not None
          and p.get("area") is not None]
    feas = [p for p in ok if p["t70"] <= t_star]
    if feas:
        return min(feas, key=lambda p: (p["area"], p["t70"]))
    return min(ok, key=lambda p: (p["t70"], p["area"])) if ok else None


def threshold_target(t_star: float, cyc_p70: float, floor: float = 2.5, step: float = 0.05) -> float:
    """Synthesis period target a threshold asks for: t_star / cyc_p70 rounded down to ``step``, at least
    ``floor`` (batch 14: abc area-recovers what the threshold does not need)."""
    import math
    t = math.floor(t_star / cyc_p70 / step + 1e-9) * step
    return round(max(floor, t), 4)


DROP = "drop:"


SWAP = "swap:"   # 17.5: ``swap:<old>><new>`` replaces option old by new (two kinds of one channel end)


def move_label(name: str) -> str:
    """History label of a move: ``+opt`` adds, ``-opt`` drops, ``old>new`` swaps."""
    if name.startswith(SWAP):
        return name[len(SWAP):]
    return "-" + name[len(DROP):] if name.startswith(DROP) else "+" + name


def option_moves(opts: Opts, feats: Dict[str, Any],
                 table: Sequence[OptionMove]) -> List[Tuple[str, Opts]]:
    """Moves whose trigger fires on ``feats``, in table order.

    A move named ``<opt>`` adds ``opt`` (skipped when it is on already); a move named ``drop:<opt>``
    removes ``opt`` (skipped when it is off; batch 14: a looser threshold need not keep every option).
    A move named ``swap:<old>><new>`` replaces ``old`` by ``new`` (skipped unless old is on and new off)."""
    out = []
    for m in table:
        if m.name.startswith(SWAP):
            old, new = m.name[len(SWAP):].split(">", 1)
            if old not in opts or new in opts:
                continue
            try:
                fire = m.fires(feats or {})
            except (KeyError, TypeError, ValueError):
                fire = False
            if fire:
                out.append((m.name, tuple(sorted((set(opts) - {old}) | {new}))))
            continue
        drop = m.name.startswith(DROP)
        tok = m.name[len(DROP):] if drop else m.name
        if (tok not in opts) if drop else (tok in opts):
            continue
        try:
            fire = m.fires(feats or {})
        except (KeyError, TypeError, ValueError):
            fire = False
        if fire:
            o = set(opts) - {tok} if drop else set(opts) | {tok}
            out.append((m.name, tuple(sorted(o))))
    return out


def refine_options(evaluate: Callable[[Opts], Dict[str, Any]], opts0: Sequence[str],
                   table: Sequence[OptionMove], noise: float = 0.03, area_noise: float = 0.005,
                   area_band: float = 0.05, max_iter: int = 12,
                   log: Optional[Callable[[str], None]] = None,
                   keep: Callable[..., Tuple[bool, str]] = keep_option,
                   screen: Optional[Callable[..., Optional[str]]] = None,
                   batch: Optional[Callable[..., List[List[Tuple[str, Opts]]]]] = None) -> OptResult:
    """Greedy first-improvement loop over lowering options (see the block comment above).
    ``screen(b, o, name)`` (18.5a, optional): a reason string skips candidate ``o`` unsynthesized.
    ``batch(b, cands)`` (18.5c, optional): groups (lists of >= 2 ``(name, opts)`` candidates) whose union is
    evaluated in one synthesis before the single moves; a union that is not kept is split in half and the halves
    tried the same way (a half of one move is left to the normal single-move pass)."""
    cache: Dict[Opts, Dict[str, Any]] = {}

    def ev(o: Opts) -> Dict[str, Any]:
        if o not in cache:
            cache[o] = evaluate(o)
        return cache[o]

    def wstr(r):
        k = worst_key(r.get("feats"))
        return "%s -> %s" % k if k else ""

    best = tuple(sorted(opts0))
    r0 = ev(best)
    res = OptResult(best, r0["period"], r0["area"])
    res.history.append(OptStep(0, best, "start", r0["period"], r0["area"], wstr(r0),
                               r0.get("check", "pass"), True, "start", r0.get("t70")))
    it = 0
    tried = set([best])

    def try_group(b, g) -> bool:
        nonlocal it, best
        if len(g) < 2 or it >= max_iter:
            return False
        u = tuple(sorted(set().union(*(set(o) for _, o in g))))
        if u in tried:
            return False
        tried.add(u)
        it += 1
        c = ev(u)
        label = "&".join(move_label(n) for n, _ in g)
        k, rule = keep(b, c, noise, area_noise, area_band)
        res.history.append(OptStep(it, u, label, c.get("period"), c.get("area"), wstr(c),
                                   c.get("check", "pass"), k, rule, c.get("t70")))
        if log:
            log("it %d %s: %s %s -> %s (batch %d)" % (it, label, c.get("period"), c.get("area"), rule, len(g)))
        if k:
            best = tuple(sorted(c.get("opts_kept", u)))
            tried.add(best)
            cache[best] = c
            res.best, res.best_period, res.best_area = best, c["period"], c["area"]
            return True
        h = len(g) // 2
        return try_group(b, g[:h]) or try_group(b, g[h:])

    while it < max_iter:
        b = ev(best)
        kept = False
        if batch:
            cands = [(n, o) for n, o in option_moves(best, b.get("feats"), table) if o not in tried]
            for g in batch(b, cands) or []:
                if try_group(b, g):
                    kept = True
                    break
            if kept:
                continue
        for name, o in option_moves(best, b.get("feats"), table):
            if o in tried:
                continue
            tried.add(o)
            # 18.5a: opt-in screening; a skipped candidate is not synthesized and does not count as an iteration
            why = screen(b, o, name) if screen and o not in cache else None
            if why:
                res.history.append(OptStep(it, o, move_label(name), None, None, "", "screened", False,
                                           "screened: " + why, None))
                if log:
                    log("skip %s: %s" % (move_label(name), why))
                continue
            it += 1
            c = ev(o)
            k, rule = keep(b, c, noise, area_noise, area_band)
            res.history.append(OptStep(it, o, move_label(name), c.get("period"), c.get("area"), wstr(c),
                                       c.get("check", "pass"), k, rule, c.get("t70")))
            if log:
                log("it %d %s: %s %s -> %s" % (it, move_label(name), c.get("period"), c.get("area"), rule))
            if k:
                # a keep rule may replace the candidate by another option set it evaluated
                # (e.g. the union with an earlier near miss): c["opts_kept"]
                best, kept = tuple(sorted(c.get("opts_kept", o))), True
                tried.add(best)
                cache[best] = c
                res.best, res.best_period, res.best_area = best, c["period"], c["area"]
                break
            if it >= max_iter:
                break
        if not kept:
            break
    return res
