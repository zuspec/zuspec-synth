"""19.5: pool loop points of several designs and predict a move's effect from its class.

The 18.4 table (:mod:`.predict`) is per move name, so it cannot predict a design it has not seen
(``rate:rd_addr.desc>ar`` exists only in axi_dma). Here a move is reduced to a *kind* that every
design has (``depth=0``, ``depth=2``, ``cstate``, ``rate``, ``fix:13a`` ...), and the effect of a kind is the
median % change over all (base, base+move) contexts of the training designs.

Points are keyed (design, variant, opts, target): the portfolio's inner runs (19.4) start from a
structural variant, so the same opts on two variants are two different designs points. The variant
comes from the inner run's file name (``<variant>_r<round>[p].points.jsonl``); its *variant kind* is the
name's first word (``ahead``, ``bypass``, ``split`` ...; ``plain`` for the unmodified source).

``python -m zuspec.synth.explore.pool loo [<label>=<file or dir>...] [--dump <out.jsonl>]`` prints the
leave-one-design-out table: each design's contexts predicted from the other designs only, against the
within-design per-move model (18.4, LOO over contexts) and against predicting "no change".
"""
from __future__ import annotations

import collections
import glob
import json
import os
import re
import statistics as st
import sys
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

from .predict import pct, q

METRICS = ("area", "cyc_p70", "period")
SIGN_MIN = 1.0      # pp: contexts whose actual change is smaller do not count for sign agreement
PKey = Tuple[str, str, FrozenSet[str], float]          # design, variant, opts, target

# Default sources (repo-relative files kept in the tree; /tmp run dirs of batch 19.4 if present).
DEFAULT_SOURCES = [
    ("axi_dma", "explore/results/phase4/runs18/axi_points.jsonl"),
    ("pc2", "explore/results/phase4/runs18/pc2_points.jsonl"),
    ("axi_adapter_rd", "/tmp/b18/adrd_res_run2"),
    ("axi_adapter_rd", "/tmp/b19/pl/adrd_137"),
    ("axi_ram", "/tmp/b19/pl/ram_24"),
    ("pc2", "/tmp/b19/pl/pc2_115c"),
    ("pc2", "/tmp/b19/pl/pc2_115b"),
    ("axi_dma", "/tmp/b19/pl/dma_48"),
]

# The pooled snapshot written by ``loo --dump`` (19.5a), kept in the tree: the source the portfolio ranker uses.
SNAPSHOT = "explore/results/phase4/runs19/pool_points.jsonl"

_RUN = re.compile(r"^(?P<v>.+)_r\d+p?\.points\.jsonl$")


def variant_of(path: str) -> str:
    m = _RUN.match(os.path.basename(path))
    return m.group("v") if m else "_plain"


# Variant kinds that are only an option on the plain source (``ahead X`` = ``depth:X=2``, ``bypass X`` =
# ``depth:X=0``): their points are plain points (same pkey), so they are pooled under ``_plain``.
OPTION_KINDS = ("plain", "ahead", "bypass")


def variant_kind(v: str) -> str:
    return "plain" if v in ("", "_plain") else v.split("_")[0]


def kind(move: str) -> str:
    """Design-independent move kind."""
    c, _, body = move.partition(":")
    if c == "depth":
        val = body.partition("=")[2].split(":")[0]
        return f"depth={val}"
    if c == "rate":
        return "rate:all" if body == "all" else "rate"
    if c == "fix":
        return move
    return c


def load_sources(sources: Iterable[Tuple[str, str]]) -> Dict[PKey, Dict[str, Any]]:
    """Passing points of all sources; a directory contributes its ``*.points.jsonl`` files. Label ``*`` keeps each
    record's own ``design`` field (records without one are skipped), e.g. for the pooled snapshot (``--dump``)."""
    pts: Dict[PKey, Dict[str, Any]] = {}
    for label, src in sources:
        files = sorted(glob.glob(os.path.join(src, "*.points.jsonl"))) if os.path.isdir(src) else \
            ([src] if os.path.exists(src) else [])
        for f in files:
            v = variant_of(f)
            for line in open(f):
                try:
                    p = json.loads(line)
                except ValueError:
                    continue
                if p.get("check") != "pass" or p.get("target") is None:
                    continue
                if any(p.get(m) is None for m in METRICS):
                    continue
                vv = p.get("variant", v)
                if variant_kind(vv) in OPTION_KINDS:
                    vv = "_plain"
                d = p.get("design") if label == "*" else label
                if not d:
                    continue
                p = dict(p, design=d, variant=vv)
                pts[(d, p["variant"], frozenset(p["opts"]), float(p["target"]))] = p
    return pts


Ctx = collections.namedtuple("Ctx", "design move kind vkind base after")


def contexts(pts: Dict[PKey, Dict[str, Any]]) -> List[Ctx]:
    out = []
    for k in pts:
        d, v, s, t = k
        for m in s:
            b = (d, v, s - {m}, t)
            if b in pts:
                out.append(Ctx(d, m, kind(m), variant_kind(v), b, k))
    return out


def variant_contexts(pts: Dict[PKey, Dict[str, Any]]) -> List[Tuple[str, str, PKey, PKey]]:
    """(design, variant kind, plain key, variant key): same opts and target, plain vs variant."""
    out = []
    for k in pts:
        d, v, s, t = k
        if v != "_plain" and (d, "_plain", s, t) in pts:
            out.append((d, variant_kind(v), (d, "_plain", s, t), k))
    return out


def deltas(pts, c) -> Dict[str, float]:
    return {m: pct(pts[c.base][m], pts[c.after][m]) for m in METRICS}


class PoolModel:
    """Median % effect per move kind (and per (kind, variant kind) when seen), from training designs."""

    def __init__(self, pts: Dict[PKey, Dict[str, Any]], train: Optional[Iterable[str]] = None):
        tr = set(train) if train is not None else None
        self.pts = pts
        self.ctx = [c for c in contexts(pts) if tr is None or c.design in tr]
        self.by_kind: Dict[str, List[Dict[str, float]]] = collections.defaultdict(list)
        self.by_kv: Dict[Tuple[str, str], List[Dict[str, float]]] = collections.defaultdict(list)
        for c in self.ctx:
            d = deltas(pts, c)
            self.by_kind[c.kind].append(d)
            self.by_kv[(c.kind, c.vkind)].append(d)

    def effect(self, move: str, vkind: str = "plain", min_n: int = 2) -> Optional[Dict[str, float]]:
        k = kind(move)
        ds = self.by_kv.get((k, vkind)) or []
        if len(ds) < min_n:
            ds = self.by_kind.get(k) or []
        if len(ds) < min_n:
            return None
        e = {m: st.median(x[m] for x in ds) for m in METRICS}
        e["n"] = len(ds)
        return e

    def predict(self, base: Dict[str, Any], moves: Iterable[str], vkind: str = "plain") -> Dict[str, Any]:
        """Additive % for area/cycles; period combined like predict.overlap (better-of / worse-of)."""
        from .predict import overlap
        es, missing = {}, []
        for m in sorted(set(moves)):
            e = self.effect(m, vkind)
            (es.__setitem__(m, e) if e else missing.append(m))
        r: Dict[str, Any] = {"missing": missing}
        for k in ("area", "cyc_p70"):
            r[k] = base[k] * (1 + sum(e[k] for e in es.values()) / 100.0)
        dp = 0.0
        for e in es.values():
            dp = overlap(dp, e["period"]) if dp else e["period"]
        r["period"] = base["period"] * (1 + dp / 100.0)
        r["t70"] = r["period"] * r["cyc_p70"]
        return r


def lodo(pts: Dict[PKey, Dict[str, Any]]) -> Dict[str, Any]:
    """Leave-one-design-out |error| pp per design and metric, for: pooled (other designs only),
    own (18.4-style per-move median, LOO over this design's contexts), zero (no change)."""
    allc = contexts(pts)
    designs = sorted({c.design for c in allc})
    res: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    by_kind_err: Dict[str, Dict[str, List[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    cover: Dict[str, Tuple[int, int, int]] = {}
    for d in designs:
        pm = PoolModel(pts, train=[x for x in designs if x != d])
        mine = [c for c in allc if c.design == d]
        own = collections.defaultdict(list)
        for c in mine:
            own[c.move].append(c)
        e = {s: collections.defaultdict(list) for s in ("pooled", "own", "zero", "sign")}
        npool = nown = 0
        for c in mine:
            act = deltas(pts, c)
            for m in METRICS:
                e["zero"][m].append(abs(act[m]))
            pe = pm.effect(c.move, c.vkind)
            if pe:
                npool += 1
                for m in METRICS:
                    e["pooled"][m].append(abs(act[m] - pe[m]))
                    by_kind_err[c.kind][m].append(abs(act[m] - pe[m]))
                    if abs(act[m]) >= SIGN_MIN:     # screening needs the direction: same sign?
                        e["sign"][m].append(1.0 if act[m] * pe[m] > 0 else 0.0)
            others = [o for o in own[c.move] if o.after != c.after]
            if others:
                nown += 1
                for m in METRICS:
                    e["own"][m].append(abs(act[m] - st.median(deltas(pts, o)[m] for o in others)))
        res[d] = e
        cover[d] = (len(mine), npool, nown)
    return {"err": res, "cover": cover, "by_kind": by_kind_err}


def report(pts: Dict[PKey, Dict[str, Any]]) -> str:
    out = []
    designs = collections.Counter(k[0] for k in pts)
    variants = collections.Counter((k[0], variant_kind(k[1])) for k in pts)
    out.append("points per design: " + ", ".join(f"{d} {n}" for d, n in sorted(designs.items())))
    out.append("points per (design, variant kind): " + ", ".join(f"{d}/{v} {n}" for (d, v), n in sorted(variants.items())))
    r = lodo(pts)
    out.append("\n## Leave-one-design-out, single moves: |error| pp, median / p90 (n contexts)")
    out.append(f"{'design':15s} {'ctx':>4s} {'pool':>4s} {'own':>4s} {'model':7s} " +
               " ".join(f"{m:>14s}" for m in METRICS))
    for d, e in r["err"].items():
        n, npool, nown = r["cover"][d]
        for s in ("pooled", "own", "zero"):
            cells = [f"{q(e[s][m], .5):6.2f}/{q(e[s][m], .9):6.2f}" if e[s][m] else f"{'-':>13s}" for m in METRICS]
            out.append(f"{d:15s} {n:4d} {npool:4d} {nown:4d} {s:7s} " + " ".join(f"{c:>14s}" for c in cells))
        sg = [f"{100 * st.mean(e['sign'][m]):5.0f}% of {len(e['sign'][m]):3d}" if e["sign"][m] else f"{'-':>13s}"
              for m in METRICS]
        out.append(f"{d:15s} {'':14s} {'sign ok':7s} " + " ".join(f"{c:>14s}" for c in sg))
    out.append("\n## Pooled LODO error by move kind (all held-out designs): n, p50/p90 pp")
    out.append(f"{'kind':14s} {'n':>4s} " + " ".join(f"{m:>14s}" for m in METRICS))
    for k, e in sorted(r["by_kind"].items(), key=lambda x: -len(x[1]["area"])):
        out.append(f"{k:14s} {len(e['area']):4d} " + " ".join(f"{q(e[m], .5):6.2f}/{q(e[m], .9):6.2f}" for m in METRICS))
    vc = variant_contexts(pts)
    out.append(f"\n## Variant vs plain at equal opts and target: {len(vc)} pairs")
    by = collections.defaultdict(list)
    for d, vk, kp, kv in vc:
        by[(d, vk)].append({m: pct(pts[kp][m], pts[kv][m]) for m in METRICS})
    for (d, vk), ds in sorted(by.items()):
        out.append(f"  {d:15s} {vk:8s} n={len(ds):3d} " +
                   " ".join(f"{m} {st.median(x[m] for x in ds):+6.2f}%" for m in METRICS))
    return "\n".join(out)


def _parse_sources(args: List[str]) -> List[Tuple[str, str]]:
    srcs = []
    for a in args:
        lab, _, path = a.partition("=")
        srcs.append((lab, path))
    return srcs or DEFAULT_SOURCES


def main(argv: List[str]) -> int:
    if not argv or argv[0] != "loo":
        print(__doc__)
        return 2
    args = argv[1:]
    dump = None
    if "--dump" in args:
        i = args.index("--dump")
        dump = args[i + 1]
        del args[i:i + 2]
    pts = load_sources(_parse_sources(args))
    if dump:
        with open(dump, "w") as f:
            for p in pts.values():
                f.write(json.dumps(p) + "\n")
    print(report(pts))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
