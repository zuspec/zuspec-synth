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


def refine(evaluate: Callable[[Cuts], Dict[str, Any]],
           boundary_of: Callable[[str], Optional[int]],
           cuts0: Sequence[int], T: int,
           check: Optional[Callable[[Cuts], str]] = None,
           noise: float = 0.03, max_iter: int = 8,
           allow_add: bool = False,
           log: Optional[Callable[[str], None]] = None) -> Result:
    """Run the loop from ``cuts0``.

    evaluate(cuts) -> {period, area, report}  (report: OpenSTA text)
    boundary_of(reg_name) -> boundary in -1..T+1, or None if not a cut register
    check(cuts) -> "PASS" or a failure string (candidate rejected unless PASS)
    noise: relative band; a move is kept only if period < best * (1 - noise).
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

    cur = tuple(sorted(cuts0))
    r = ev(cur)
    res = Result(cur, r["period"])
    it = 0
    res.history.append(Step(it, cur, "start", r["period"], r.get("area"), r["stage"], r["worst"], True,
                            check(cur) if check else ""))
    tried = set([cur])
    while it < max_iter:
        r = cache[res.best]
        if r["stage"] is None:
            if log:
                log("worst path does not map to boundaries: %s" % r["worst"])
            break
        improved = False
        for name, cand in moves(res.best, r["stage"], T, allow_add):
            if cand in tried:
                continue
            tried.add(cand)
            ck = check(cand) if check else ""
            if check and not ck.startswith("PASS"):
                res.history.append(Step(it, cand, name, None, None, None, None, False, ck))
                continue
            it += 1
            rc = ev(cand)
            keep = rc["period"] < res.best_period * (1.0 - noise)
            res.history.append(Step(it, cand, name, rc["period"], rc.get("area"), rc["stage"],
                                    rc["worst"], keep, ck))
            if log:
                log("it %d %s %s -> %.0f (%s)" % (it, name, list(cand), rc["period"],
                                                  "keep" if keep else "drop"))
            if keep:
                res.best, res.best_period = cand, rc["period"]
                improved = True
                break
            if it >= max_iter:
                break
        if not improved:
            break
    return res
