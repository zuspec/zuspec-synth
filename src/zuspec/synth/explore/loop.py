"""Lowering-option search loop, design-independent (moved from fw-hdl phase4 loop_core.py, batch 17.3a).

A design is a descriptor D (a module or object) with: RD, KNOWN, DESIGN, EMITS, PAIRS, NAME, TABLE_DIR,
POINTS (default points file), flags(opts), evaluate(opts, target), feats, topo(d), end_list(), speed_moves(),
area_moves(), port_paths(r), TRY_ORDER, PRE_ORDER; optional path_groups(r, n) (18.3), TARGET_FLOOR / TARGET_STEP (threshold_target
floor / step, default 2.5 / 0.05) and CYC_BOUND (default 1.2).  use(D) binds it; main(D) runs the loop.
Mutable loop state (PRUNE, ASK, _HELD, REFUSED_MOVES, _AMIN) lives here; PAIRS / KNOWN live in the descriptor.
Flags (--target --t70-max --max-iter --near --f155 --speed-first --period --band5 --auto) are read from
sys.argv at import, as the fw-hdl driver did.  `POINTS=<file>` env overrides D.POINTS.
"""
import os, re, sys
import json
from zuspec.synth.explore.refine import (OptionMove, keep_option, keep_option_t70, make_keep_threshold,
                                         refine_options, threshold_target)

D = None   # the bound descriptor (use())


class Descriptor:
    """17.3b: optional parts of the descriptor contract, with their defaults.  A descriptor may subclass this
    or be any module / object; the loop reads the optional names with getattr and these same defaults.
    Required: RD, KNOWN ({(): plain run name, ...}), DESIGN, EMITS, PAIRS (list, rate_moves fills it), NAME,
    TABLE_DIR, POINTS, flags(opts), evaluate(opts, target) -> result dict, feats(run dir), topo(run dir)."""
    TARGET_FLOOR = 2.5      # threshold_target floor (ns)
    TARGET_STEP = 0.05      # threshold_target step (ns)
    CYC_BOUND = 1.2         # cyc_p70 above this = clock-bound (rate moves fire)
    TRY_ORDER = ()
    PRE_ORDER = ()

    def speed_moves(self):
        return []

    def area_moves(self):
        return []

    def end_list(self):
        return {"put": {}, "contract": {}}

    def port_paths(self, r):
        return None


def _tt(t_star, cyc):
    """16.4c: threshold_target with the descriptor's floor / step (axi defaults 2.5 / 0.05)."""
    return threshold_target(t_star, cyc, getattr(D, "TARGET_FLOOR", 2.5), getattr(D, "TARGET_STEP", 0.05))


def use(desc):
    global D
    D = desc
    return desc


def share(f, insts):
    return sum(v for k, v in f["inst"].items() if k in insts) / f["total"]


def make_table(d, speed_first=False):
    """Move table (order = try order) for the design whose plain run is d. Triggers read the best's
    worst paths and area attribution (D.feats); depth/bypass moves come from D.topo(d); fix/retiming/source
    moves are the descriptor's (D.speed_moves, D.area_moves)."""
    ch = [c for c in D.topo(d) if len(c["ends"]) == 2 and sum(e[3] for e in c["ends"]) == 1]
    byp = sorted({g.split(".", 1)[1] for c in D.topo(d) for g in c["thru"]})
    thru = {b: tuple(g for c in D.topo(d) for g in c["thru"] if g.split(".", 1)[1] == b) for b in byp}
    speed = D.speed_moves()
    area = [OptionMove("bypass:" + b, lambda f, t=thru[b]: share(f, t) > 0.05,
                       "pass-through instances %s hold > 5 %% of the area" % "/".join(thru[b])) for b in byp]
    area += D.area_moves()
    # 15.3: every buffer choice (depth 0 / 1 / 1p / 0s / 0c of a channel end) is one realization move class
    rm = realize_moves(d, ch)
    speed += rm["pin"]; speed[3:3] = rm["rate"]; area += rm["area"] + rm["prune"] + PRUNE
    drops = drop_moves(speed) if T_STAR else []   # 14.4: after the area moves (they shrink at the same T70)
    return speed + area + drops if speed_first else speed[:1] + area + drops + speed[1:]



def drop_moves(speed):
    """14.2: with --t70-max, once the best meets T* (feats t70 <= T*), try dropping each speed move's option
    (drop:<opt>; zuspec-synth option_moves) so a looser threshold can give back the area a speed fix costs.
    Only speed-class options: fix:* that cut paths, pre:/compl: retiming; not rate:* (the cyc_p70 structure),
    src:*, pin depth:*=1, nor area options (bypass/fix:10c/depth:*=0/norate).  Order: reverse speed-table order
    (the later, more specific fixes first; guess: garea cannot attribute a fix to instances)."""
    ok = [m.name for m in speed if not m.name.startswith(("rate:", "shared:", "src:", "depth:"))]
    return [OptionMove("drop:" + n, lambda f: f.get("t70") is not None and f["t70"] <= T_STAR,
                       "best meets T* %g: try without %s" % (T_STAR, n)) for n in ok[::-1]]


# 15.3: channel realization as one move class.  A channel end <mod>.<port> is realized as one of the kinds
# below; each kind is a row of REAL (data, not code): its option spelling (the legacy names, so cached runs keep
# their tags), the ends it applies to, the move class it joins and its trigger.  The contract of an end bounds
# the kinds it may take: "elastic" (default: any), "fixed" (none: the loop never re-buffers it) or a list of
# kinds "0,1p" (a range).  15.3b: contracts, put actions and the 0s/0c verdicts are the emitter's
# (`gform_emit.py --list-ends`: zuspec-synth guarded_to_task fw_put_action / fw_from_state(_c) / fw_contract,
# the last from a `fw_contract` pragma on the port field), read once per source + fixes (end_list).



def _ordered(mps, order):
    return sorted(mps, key=lambda m: (order.index(m) if m in order else len(order), m))
_o = lambda f: f.get("opts", ())
REAL = [  # (kind, option, ends, class, trigger(f, end), why); order = try order within the class
    ("0", "depth:%(mp)s=0", "chan-get", "area", lambda f, e: e["k"] <= f["slots"],
     "channel %(chan)s holds a slot at both ends"),
    # 14.3c: the engine reads the pin until it pops; the threshold rejects it when the pin's fields reach a worst path
    ("0", "depth:%(mp)s=0", "pin-get", "area", lambda f, e: e["k"] <= f["slots"], "pin get port %(mp)s holds a slot"),
    # 11.3: a worst path at a top pin goes through an unbuffered engine port on a pin channel: buffer that port
    ("1", "depth:%(mp)s=1", "pin", "pin", lambda f, e: e["mq"] in e["pin_port"](f),
     "a worst path starts/ends at the pin of unbuffered port %(mp)s"),
    # 14.3b: a put whose action is precomputed (pre:) reads registers that hold until acceptance: no slot
    ("0s", "state:%(mp)s", "pre-put", "prune", lambda f, e: e["pre"] in _o(f),
     "%(pre)s is on: %(mp)s driven from state, no slot (area)"),
    # 14.3: a full-rate pair's put as one slot (room = not full or ready) instead of 2 entries
    ("1p", "slot1:%(mp)s", "pair-put", "prune", lambda f, e: "rate:all" in _o(f) and "norate:" + e["mo"] not in _o(f)
     and "state:" + e["mp"] not in _o(f), "rate:all is on: %(mp)s as one full-rate slot, not 2 entries (area)"),
    # 17.5: a clock-bound design with no stream pair (pc2): any put as one full-rate slot (rate class)
    ("1p", "slot1:%(mp)s", "put-1p", "rate", lambda f, e: f.get("cyc", 0) > getattr(D, "CYC_BOUND", CYC_BOUND),
     "cyc_p70 > CB, no stream pair: %(mp)s as one full-rate slot, not 2 entries"),
    # 15.2: conditional from-state put (loans.put_from_state cond=True): the load under ifs, no slot
    ("0c", "cstate:%(mp)s", "put-0c", "prune", lambda f, e: not any(x + e["mp"] in _o(f) for x in ("state:", "cstate:")),
     "%(mp)s driven from state under its action's guard, no slot (area)"),
]


def realize_moves(d, ch):
    """15.3: the realization moves of design d by class: {"rate", "pin", "area", "prune"} (rate = rate_moves)."""
    out = {"rate": rate_moves(d, ch), "pin": [], "area": [], "prune": []}
    pins = sorted({(e[2], e[1]) for c in D.topo(d) if len(c["ends"]) == 1 for e in c["ends"]})

    def pin_port(f, n=3):
        hit = set()
        for s, e in f["worst"][:n]:
            for x in (s, e):
                if " " in x: continue                 # a named register, not a pin
                m = [(len(q), mo, q) for mo, q in pins if re.search(r"%s_?(valid|ready)$" % re.escape(q), x)]
                if m: hit.add(max(m)[1:])
        return hit
    ends = {"chan-get": [], "pin-get": [], "pin": [], "pre-put": [], "pair-put": [], "put-0c": [], "put-1p": []}
    for c in sorted(ch, key=lambda c: [e[0] for e in c["ends"]], reverse=True):
        cons = [e for e in c["ends"] if e[3]][0]
        ends["chan-get"].append({"mp": "%s.%s" % (cons[2], cons[1]), "k": frozenset((e[0], e[1]) for e in c["ends"]),
                                 "chan": "/".join(sorted("%s.%s" % (e[0], e[1]) for e in c["ends"]))})
    for c in D.topo(d):
        if len(c["ends"]) == 1 and c["ends"][0][3]:
            e = c["ends"][0]; ends["pin-get"].append({"mp": "%s.%s" % (e[2], e[1]), "k": frozenset([(e[0], e[1])])})
    ends["pin"] = [{"mp": "%s.%s" % mq, "mq": mq, "pin_port": pin_port} for mq in pins]
    el = D.end_list(); mods = {e[2] for c in D.topo(d) for e in c["ends"]}
    puts = {mp: v for mp, v in el["put"].items() if mp.split(".")[0] in mods and v[0] != "None"}  # bypassed: no end
    ends["pre-put"] = [{"mp": mp, "pre": "pre:%s.%s" % (mp.split(".")[0], puts[mp][0])}
                       for mp in _ordered(puts, D.PRE_ORDER)]
    ends["pair-put"] = [{"mp": "%s.%s" % (mo, pr.split(">")[1]), "mo": mo} for pr in D.PAIRS for mo in [pr.split(".")[0]]]
    # 17.5: only when rate_moves found no stream pair (axi has pairs: its tables are unchanged)
    ends["put-1p"] = [] if D.PAIRS else [{"mp": mp} for mp in _ordered(puts, D.TRY_ORDER)]
    ends["put-0c"] = [{"mp": mp} for mp in _ordered(puts, D.TRY_ORDER) if puts[mp][2] == "ACCEPT"]  # refused: none
    # 15.3b: the kinds of one end are exclusive: a kind is not tried while another kind of the same end is on
    # (cstate:rd_data.axis on top of slot1:rd_data.axis was a no-op: the emitter keeps the last one)
    kinds = {}
    for kind, opt, where, cls, trig, why in REAL:
        for e in ends[where]: kinds.setdefault(e["mp"], set()).add(opt % e)
    for kind, opt, where, cls, trig, why in REAL:
        for e in ends[where]:
            ct = el["contract"].get(e["mp"], "elastic")
            if ct == "fixed" or (ct != "elastic" and kind not in ct.split(",")): continue
            o = opt % e; other = tuple(kinds[e["mp"]] - {o})
            out[cls].append(OptionMove(o, lambda f, e=e, t=trig, x=other: t(f, e) and not any(y in _o(f) for y in x),
                                       why % e))
            # 17.5: a kept kind of this end blocks the full-rate slot; while the best misses T*, swap it in
            if where == "put-1p" and T_STAR:
                for y in sorted(other):
                    out[cls].append(OptionMove("swap:%s>%s" % (y, o),
                                               lambda f: f.get("t70") is not None and f["t70"] > T_STAR,
                                               "best misses T* %g: %s instead of %s" % (T_STAR, o, y)))
    return out

PRUNE = []        # 12.2: norate:<mod> area moves (appended to the area moves)
CYC_BOUND = 1.2   # 12.2: cyc_p70 above this = clock-bound (g11d 1.68; g12x 1.16 = per-descriptor channels left)


def rate_moves(d, ch):
    """12.2: full-rate moves for a clock-bound design (cyc_p70 > CB).  Per module with a pin get and a
    pin put: the widest of each is its item stream (guess-level binding: widths from the emit's structs;
    axi_dma -> rd_data r>axis, wr_eng axis>w).  rate:<mod>.<get>><put> = get depth 0 + put depth 2 (the
    shared 2-entry form of 12.1 across the module); then each side alone; then shared: on joined channels."""
    from zuspec.synth.explore.gnames import load_emit
    CB = getattr(D, "CYC_BOUND", CYC_BOUND)   # 16.4c: per descriptor (pc2 1.4)
    wid = {}
    for e in D.EMITS:
        mods, st = load_emit(os.path.join(d, e))
        for m, md in mods.items():
            for q, t in md.ports.items():
                if q.endswith("_data") and t: wid[(m, q[:-5])] = sum(x for _, x in st.get(t, []))
    pins = {(e[2], e[1], e[3]) for c in D.topo(d) if len(c["ends"]) == 1 for e in c["ends"]}
    pair = []
    for mo in sorted({p[0] for p in pins}):
        g = max(((wid.get((mo, q), 0), q) for m, q, i in pins if m == mo and i), default=None)
        p = max(((wid.get((mo, q), 0), q) for m, q, i in pins if m == mo and not i), default=None)
        if g and p: pair.append((min(g[0], p[0]), mo, g[1], p[1]))
    pair.sort(reverse=True)
    D.PAIRS[:] = ["%s.%s>%s" % (mo, g, p) for _, mo, g, p in pair]
    cb = lambda f: f.get("cyc", 0) > CB
    # a stream pair alone may not move clocks while another stream still limits the rate (12.2: rd_data alone
    # leaves cyc_p70 1.678): first all pairs at once, then area moves that drop one pair each.
    mv = [OptionMove("rate:all", cb, "cyc_p70 > %.1f: full-rate on every stream pair (%s)" % (CB, ", ".join(D.PAIRS)))]
    PRUNE[:] = [OptionMove("norate:" + mo, lambda f: "rate:all" in f.get("opts", ()),
                           "rate:all is on: drop the %s.%s>%s pair (area)" % (mo, g, p)) for _, mo, g, p in pair[::-1]]
    # 14.4b: one pair's rate moves are no-ops while rate:all is on (T* 4.8: 9 identical 23613 evals after
    # slot1:wr_eng.w raised cyc_p70 past 1.2), unless that pair was dropped (norate:<mo>)
    cbp = lambda mo: (lambda f: cb(f) and ("rate:all" not in f.get("opts", ()) or "norate:" + mo in f.get("opts", ())))
    mv += [OptionMove("rate:%s.%s>%s" % (mo, g, p), cbp(mo), "cyc_p70 > %.1f: full-rate stream %s.%s -> %s.%s "
                     "(get depth 0, put depth 2)" % (CB, mo, g, mo, p)) for _, mo, g, p in pair]
    mv += [OptionMove("rate:%s.%s>" % (mo, g), cbp(mo), "cyc_p70 > %.1f: get %s.%s depth 0" % (CB, mo, g))
           for _, mo, g, p in pair]
    mv += [OptionMove("rate:%s.>%s" % (mo, p), cbp(mo), "cyc_p70 > %.1f: put %s.%s depth 2" % (CB, mo, p))
           for _, mo, g, p in pair]
    for c in ch:
        cons = [e for e in c["ends"] if e[3]][0]
        mv.append(OptionMove("shared:%s.%s" % (cons[2], cons[1]), cb,
                             "cyc_p70 > %.1f: one shared 2-entry buffer on %s.%s" % (CB, cons[2], cons[1])))
    return mv



SPEED_FIRST = False   # configure()
# 12.0: objective is time per item (T70) then area (keep_option_t70); `--period` = the batch 9-11 period rule.
PERIOD_RULE = False   # configure()

def keep_t70_ap(b, c, noise=0.01, area_noise=0.005, area_band=0.05):
    """12.2: keep_option_t70 with the area band widened to the T70 gain (area may grow by as much as time per
    item shrinks: area x T70 does not get worse).  `--band5` = the fixed 5 % band of 12.0."""
    g = 1 - c["t70"] / b["t70"] if c.get("t70") and b.get("t70") else 0
    return keep_option_t70(b, c, noise, area_noise, max(area_band, g))


# 14.1: `--t70-max <ns>` = threshold objective (least area with T70 <= T*; zuspec-synth keep_threshold); until met,
# keep_t70_ap.  Every evaluation is appended to runs14/points.jsonl (tag, options, flags, area, T70, period,
# cyc_p70, scored target, and the target T*/cyc_p70 the threshold asks for).  Scoring: 14.1b below.
T_STAR = None   # configure()
POINTS = os.environ.get("POINTS")   # else D.POINTS (record())
# 18.1: scoring protocol of every recorded point (fw-hdl docs/design/bench-protocol.md; explore.manifest.PROTOCOL).
# Points recorded before 18.1 have no "protocol" field (pre-v1: I/O 0.2, no I/O 0.4 gate).
from zuspec.synth.explore.manifest import PROTOCOL


def record(opts, r):
    SYNTH["n"] += 1   # 18.5a: every D.evaluate result passes here once
    cyc = (r.get("feats") or {}).get("cyc")
    pt = {"tag": r.get("tag"), "design": D.DESIGN, "opts": list(opts), "flags": D.flags(opts), "area": r.get("area"),
          "t70": r.get("t70"), "period": r.get("period"), "cyc_p70": cyc, "target": r.get("target"),
          "check": r.get("check"), "t_star": T_STAR, "pkey": point_key(D.flags(opts)), "protocol": PROTOCOL,
          "target_ask": _tt(T_STAR, cyc) if T_STAR and cyc else None}
    pf = POINTS or D.POINTS
    # 18.0d: one line per distinct (design, opts, target, T*, protocol); cache hits are not logged again.
    k = _pkey(pt)
    if pf not in _SEEN:
        _SEEN[pf] = set()
        if os.path.exists(pf):
            for l in open(pf):
                try: _SEEN[pf].add(_pkey(json.loads(l)))
                except ValueError: pass
    if k in _SEEN[pf]: return
    _SEEN[pf].add(k)
    # 18.3: optional D.path_groups(r, n) -> top-n endpoint groups (refine.group_paths rows, G-form names);
    # a descriptor without it (or a run without timing) records "paths": None.
    pg = getattr(D, "path_groups", None)
    pt["paths"] = pg(r, 20) if pg and r.get("dir") else None
    os.makedirs(os.path.dirname(pf), exist_ok=True)
    with open(pf, "a") as f: f.write(json.dumps(pt) + "\n")


_SEEN = {}   # points file -> keys already in it


def point_key(flags):
    """18.0b: two option sets are one design point iff their tool flags are equal (descriptors normalize
    flags so that overridden settings drop out).  Canonical label of a point = its shortest option set
    (then lexicographic) among those seen; explore/results/phase4/runs18/canon_points.py maps old files."""
    import hashlib
    return hashlib.md5(json.dumps(list(flags)).encode()).hexdigest()[:10]


def _pkey(pt):
    return (pt.get("design"), tuple(pt.get("opts") or ()), pt.get("target"), pt.get("t_star"), pt.get("protocol"),
            pt.get("area"), pt.get("t70"), pt.get("check"))


# 14.1b: with --t70-max every point is scored at ASK = threshold_target(T*, cyc_p70) instead of --target: the
# start point is scored once at --target for its cyc_p70 (cycles per item do not depend on the target), then at
# ASK.  When a kept point's cyc_p70 is > 2 % off the cyc ASK came from, ASK is re-derived and the kept point is
# rescored at it (keep_rederive; also when its own ask is tighter), so the next comparisons are all at one target.
ASK = {"target": None, "cyc": None}


def evaluate_rec(opts):
    if T_STAR and ASK["target"] is None:
        r0 = D.evaluate(opts); record(opts, r0)
        cyc = (r0.get("feats") or {}).get("cyc")
        if cyc:
            ASK.update(target=_tt(T_STAR, cyc), cyc=cyc)
            print("ask target %.2f ns (T* %g / cyc_p70 %.3f)" % (ASK["target"], T_STAR, cyc))
    r = D.evaluate(opts, ASK["target"]) if T_STAR and ASK["target"] is not None else D.evaluate(opts)
    record(opts, r); return r


def keep_rederive(keep):
    def k(b, c, *a):
        ok, rule = keep(b, c, *a)
        cyc = (c.get("feats") or {}).get("cyc")
        nt = _tt(T_STAR, cyc) if cyc else None
        # > 2 % drift (exploration.md), or any drift that needs a tighter target: g133f at 4.15 (cyc 1.156 ->
        # 1.160) closed at 4.15 but T70 4.814 missed T* 4.8 by the rounding of the ask.
        if ok and cyc and ASK["cyc"] and (abs(cyc / ASK["cyc"] - 1) > 0.02 or nt < ASK["target"]):
            ASK["cyc"] = cyc
            if nt != ASK["target"]:
                print("ask target %.2f -> %.2f ns (kept cyc_p70 %.3f)" % (ASK["target"], nt, cyc))
                ASK["target"] = nt
                r = evaluate_rec(c["feats"]["opts"]); c.clear(); c.update(r)
        # 14.4b: a move that adds cycles per item (cyc_p70 > best's by > 2 %) misses T* at the best's ask only by
        # those cycles when it closed at that ask: retry it at its own ask T*/cyc_p70 and judge it there (T* 4.8:
        # slot1:wr_eng.w cyc 1.175 -> 1.217 missed at 4.05, T70 4.49 at 3.7).  Kept -> ASK follows it.
        bcyc = (b.get("feats") or {}).get("cyc")
        if (not ok and rule == "misses T*" and cyc and bcyc and cyc > bcyc * 1.02 and nt < c.get("target", 0)
                and c.get("period") and c["period"] <= c["target"] * 1.03):
            print("retry at own ask %.2f ns (cyc_p70 %.3f > best %.3f)" % (nt, cyc, bcyc))
            r = D.evaluate(c["feats"]["opts"], nt); record(c["feats"]["opts"], r)
            ok2, rule2 = keep(b, r, *a)
            if ok2:
                print("ask target %.2f -> %.2f ns (kept at own ask, cyc_p70 %.3f)" % (ASK["target"], nt, cyc))
                ASK.update(target=nt, cyc=cyc); c.clear(); c.update(r)
                return ok2, rule2 + " at own ask"
            return ok2, rule2 + " (also at own ask %.2f)" % nt
        return ok, rule
    k.__name__ = keep.__name__
    return k


# 15.1: `--near` = a move rejected as "misses T*" only by synthesis noise is held and retried combined with the
# next such move from the same best (15.0: rejected realization moves never had their port in the worst 40 STA
# paths; their misses came from engine arithmetic paths that moved with the netlist; the union gr9ee96b closed).
# Noise test: the candidate closed within NEAR_NS of its ask (period - target in (0, NEAR_NS]), has less area than
# best, and the move's port (mod + port/action name) is on none of its run's worst paths (gpaths.py, 40 paths).
# Prediction for such a move = best's period (it does not touch the worst path); its error is logged.
NEAR = False   # configure()
NEAR_NS = 0.25
_HELD = {}                     # best opts -> [candidate opts held as near misses]


def move_opts(b, c):
    return sorted(set(c["feats"]["opts"]) - set(b["feats"]["opts"])) + \
        ["-" + o for o in sorted(set(b["feats"]["opts"]) - set(c["feats"]["opts"]))]



def on_paths(mv, lines):
    """Does a move's port appear in any path line?  mv like depth:rd_data.axis=0, state:rd_addr.ar, -pre:x.y."""
    m = re.search(r":(\w+)\.(\w+)", mv)
    if not m: return True       # rate:all etc.: no single port; never treated as noise
    mod, port = m.groups()
    if not re.match(r"-?(pre|compl):", mv):  # a port move: the {actions} that write a register are not its port
        lines = [re.sub(r"\{[^}]*\}", "", l) for l in lines]
    return any("(%s)" % mod in l and re.search(r"\b%s\b|_%s\b|_%s_" % (port, port, port), l) for l in lines)


def keep_near(keep):
    def k(b, c, *a):
        ok, rule = keep(b, c, *a)
        if ok or rule != "misses T*" or not (c.get("period") and c.get("target") and b.get("period")):
            return ok, rule
        miss = c["period"] - c["target"]
        if not (0 < miss <= NEAR_NS) or c["area"] >= b["area"]:
            return ok, rule
        mv = move_opts(b, c); lines = D.port_paths(c)
        if lines is None or any(on_paths(x, lines) for x in mv):
            return ok, rule + " (port on worst paths)" if lines else rule
        print("near %s: miss %.2f ns, port off worst paths; pred %.2f err %+.2f" %
              (",".join(mv), miss, b["period"], c["period"] - b["period"]))
        held = _HELD.setdefault(tuple(sorted(b["feats"]["opts"])), [])
        if held:
            u = tuple(sorted(set(c["feats"]["opts"]) | set(held[-1])))
            print("near pair %s + %s" % (",".join(mv), ",".join(sorted(set(held[-1]) - set(b["feats"]["opts"])))))
            r = evaluate_rec(u); ok2, rule2 = keep(b, r, *a)
            cyc = (r.get("feats") or {}).get("cyc"); nt = _tt(T_STAR, cyc) if cyc else None
            if (not ok2 and rule2.startswith("misses T*") and nt and r.get("period") and nt < r["target"]
                    and r["period"] <= r["target"]):  # the pair closed; T70 missed by its cycles: its own ask
                print("near pair retry at own ask %.2f ns (cyc_p70 %.3f)" % (nt, cyc))
                r = D.evaluate(u, nt); record(u, r); ok2, rule2 = keep(b, r, *a)
                if ok2: ASK.update(target=nt, cyc=cyc)
            held.append(tuple(c["feats"]["opts"]))
            if ok2:
                c.clear(); c.update(r); c["opts_kept"] = u
                return ok2, rule2 + " (near pair)"
            return ok, rule + " (near pair also: %s)" % rule2
        held.append(tuple(c["feats"]["opts"]))
        return ok, rule + " (near, held)"
    k.__name__ = keep.__name__
    return k


# 15.5: `--f155` = three loop fixes (off = the 15.1 loop, replays unchanged):
#  (a) refused end: a move whose emit is refused ("check", e.g. shared:rd_data.cmd "not the consumer end of a
#      joined channel", cstate:rd_data.sts FW-E-EMIT-DEPTH) is not offered again (15.1: re-listed every iteration);
#  (b) drop at same cost: a drop move (fewer options) that still meets T* with area <= best x 1.005 (the keep rule's
#      area noise; the 1 % first tried kept -pre:rd_addr.issue_ar at +0.7 % on T* 4.8 and lost the -fix:13s win)
#      and period not worse than best by > 1 % is labelled "no gain (droppable)", not kept: keeping one (tried on
#      T* 4.8: -fix:10s) re-offers every move on the new option set, ~10 fresh evals (~35 min) for no area gain;
#  (c) period stall: a move with less area that misses T* because it did not close its ask by <= STALL_NS is
#      rescored once at ask - 0.05 (synthesis works harder; 15.1 near events missed by +0.08..+0.27).
F155 = False   # configure()
STALL_NS = 0.10
REFUSED_MOVES = set()
_AMIN = [None]


def keep_f155(keep):
    def k(b, c, *a):
        ok, rule = keep(b, c, *a)
        bo = set(b["feats"]["opts"])
        if rule == "check" and c.get("period") is None and "emit refused" in (c.get("check") or ""):
            mv = set(c.get("opts") or ()) - bo
            if len(mv) == 1:
                REFUSED_MOVES.update(mv); print("refused end %s: not offered again" % ",".join(mv))
            return ok, rule
        if c.get("period") is None:
            return ok, rule
        if _AMIN[0] is None or b["area"] < _AMIN[0]: _AMIN[0] = b["area"]
        co = set(c["feats"]["opts"])
        if (not ok and rule == "no gain" and co < bo and c["area"] <= min(_AMIN[0], b["area"]) * 1.005
                and c["period"] <= b["period"] * 1.01):
            return False, "no gain (droppable)"
        miss = c["period"] - c.get("target", 0)
        if (not ok and rule.startswith("misses T*")
                and not rule.startswith("misses T* (also at own ask") and 0 < miss <= STALL_NS
                and c["area"] < b["area"]):
            nt = round(c["target"] - 0.05, 2)
            print("stall retry at ask %.2f ns (missed %.2f by %.2f)" % (nt, c["target"], miss))
            r = D.evaluate(c["feats"]["opts"], nt); record(c["feats"]["opts"], r)
            ok2, rule2 = keep(b, r, *a)
            if ok2:
                c.clear(); c.update(r); return ok2, rule2 + " at ask -0.05"
            return ok, rule + " (also at ask %.2f: %s)" % (nt, rule2)
        return ok, rule
    k.__name__ = keep.__name__
    return k



# 18.5a: `--screen` (or env SCREEN=1) = skip a candidate the 18.4 model (explore/predict.py) says cannot gain:
# only when best already meets T* (threshold loop) and the candidate only adds moves the model has seen, none in
# UNPREDICTABLE, without channel-end overrides: skipped iff its predicted area minus its area band (p90 LOO pp of
# the worst move class) is still >= best's area x (1 - 0.005) (keep_threshold's area noise), or predicted T70 minus
# its band still misses T* while cycles per item do not grow (no own-ask retry possible), or
# it adds > 2 % cycles per item with no predicted area gain (point estimate: the own ask only costs area).  Training points =
# env SCREEN_POINTS (default: the points file); a candidate's own points (any target) are excluded (leave-one-out).
# SCREEN_BAND=<x> scales the bands (default 1).  Never accepts: a skipped candidate is only not synthesized.  SYNTH counts evaluations (D.evaluate calls).
SCREEN = False   # configure()
UNPREDICTABLE = ("fix:11a",)   # 18.4c: pairs with fix:11a miss by 15-20 pp
SYNTH = {"n": 0, "skip": 0}
_MODEL = [None]


def screen_model():
    if _MODEL[0] is None:
        from zuspec.synth.explore import predict as P
        pf = os.environ.get("SCREEN_POINTS") or POINTS or D.POINTS
        m = P.Model(P.load(pf)); m.loo(); _MODEL[0] = m
        print("screen: model from %s (%d points, %d moves)" % (pf, len(m.pts), len(m.by_move)))
    return _MODEL[0]


def screen(b, o, name):
    if not (T_STAR and b.get("t70") is not None and b["t70"] <= T_STAR and b.get("area")):
        return None
    bo = set(b["feats"]["opts"]); co = set(o)
    if not bo <= co:
        return None   # drop / swap: not predicted
    mv = sorted(co - bo)
    if not mv or any(m in UNPREDICTABLE for m in mv):
        return None
    cyc = (b.get("feats") or {}).get("cyc")
    if not (cyc and b.get("period")):
        return None
    m = screen_model()
    base = {"opts": sorted(bo), "area": b["area"], "cyc_p70": cyc, "period": b["period"]}
    ex = [k for k in m.pts if k[0] == frozenset(co)]
    r = m.predict(base, mv, exclude=ex)
    if os.environ.get("SCREEN_DEBUG") == "1":
        print("screen %s: pred cyc %.3f/%.3f area %.0f t70 %.3f band %s missing %s overrides %s (best %.0f %.3f)" % (
            ",".join(mv), r["cyc_p70"], cyc, r["area"], r["t70"], {k: round(v, 1) for k, v in (r.get("band") or {}).items()},
            r["missing"], r["overrides"], b["area"], b["t70"]))
    if r["missing"] or r["overrides"] or not r.get("band"):
        return None
    k = float(os.environ.get("SCREEN_BAND", "1"))   # band scale (1 = p90 LOO band)
    ba = r["band"]["area"] * k; bt = r["band"]["t70"] * k
    if ba != ba or bt != bt:   # nan: class without LOO data
        return None
    a_lo = r["area"] * (1 - ba / 100.0); t_lo = r["t70"] * (1 - bt / 100.0)
    if a_lo >= b["area"] * (1 - 0.005):
        why = "pred area %.0f (band %.1f%%) >= best %.0f" % (r["area"], ba, b["area"])
    elif t_lo > T_STAR and r["cyc_p70"] <= cyc * 1.02:
        why = "pred T70 %.3f (band %.1f%%) > T* %g" % (r["t70"], bt, T_STAR)
    elif r["cyc_p70"] > cyc * 1.02 and r["area"] >= b["area"] * (1 - 0.005):
        # adds cycles: can only meet T* at a tighter own ask, which costs area; no area gain predicted even before
        why = "pred cyc_p70 +%.1f%% and area %.0f >= best %.0f" % (100 * (r["cyc_p70"] / cyc - 1), r["area"], b["area"])
    else:
        return None
    SYNTH["skip"] += 1
    return why


# 18.5c: `--batch` (or env BATCH=1) = before the single moves from a best that meets T*, evaluate the union of
# the pending add-one-move candidates the model expects to gain, in one synthesis (refine_options batch=).
# Member: predicted area < best x (1 - 0.005), predicted T70 x (1 + band) <= T*, cycles per item not up > 2 %.
# Disjoint: one member per module (the `<mod>` of `<kind>:<mod>.<port>`; moves without one, e.g. rate:all or
# fix:*, are never batched).  Union: predicted T70 x (1 + band) <= T* again.  A miss is split in halves (refine).
BATCH = False   # configure()


def batch(b, cands):
    if not (T_STAR and b.get("t70") is not None and b["t70"] <= T_STAR and b.get("area")):
        return []
    cyc = (b.get("feats") or {}).get("cyc")
    if not (cyc and b.get("period")):
        return []
    bo = set(b["feats"]["opts"])
    m = screen_model()
    base = {"opts": sorted(bo), "area": b["area"], "cyc_p70": cyc, "period": b["period"]}
    k = float(os.environ.get("SCREEN_BAND", "1"))

    def ok(r):
        if r["missing"] or r["overrides"] or not r.get("band"):
            return False
        bt = r["band"]["t70"] * k
        return (bt == bt and r["area"] < b["area"] * (1 - 0.005) and r["t70"] * (1 + bt / 100.0) <= T_STAR
                and r["cyc_p70"] <= cyc * 1.02)

    g, mods, mvs, ex = [], set(), [], []
    for name, o in cands:
        co = set(o)
        if not bo <= co:
            continue
        mv = sorted(co - bo)
        if len(mv) != 1 or mv[0] in UNPREDICTABLE:
            continue
        mm = re.search(r":(\w+)\.\w+", mv[0])
        if not mm or mm.group(1) in mods:
            continue
        e = [p for p in m.pts if p[0] == frozenset(co)]
        r = m.predict(base, mv, exclude=e)
        if os.environ.get("SCREEN_DEBUG") == "1":
            print("batch? %s: pred area %.0f t70 %.3f cyc %.3f band %s -> %s" % (
                mv[0], r["area"], r["t70"], r["cyc_p70"], r.get("band"), ok(r)))
        if not ok(r):
            continue
        ru = m.predict(base, mvs + mv, exclude=ex + e)
        if mvs and not ok(ru):
            continue
        g.append((name, o)); mods.add(mm.group(1)); mvs += mv; ex += e
    if len(g) < 2:
        return []
    print("batch: %s" % " ".join(mvs))
    return [g]


START_FLAGS = ("--design", "--target", "--t70-max", "--max-iter")   # flags that take a value


ARGV = []


def configure(argv):
    """17.3b: loop flags from a command line (argv[0] = program).  Called at import with sys.argv (as the fw-hdl
    driver did) and again by main(desc, argv) when argv is given."""
    global ARGV, SPEED_FIRST, PERIOD_RULE, T_STAR, NEAR, F155, SCREEN, BATCH
    ARGV = list(argv)
    SCREEN = "--screen" in ARGV or os.environ.get("SCREEN") == "1"
    BATCH = "--batch" in ARGV or os.environ.get("BATCH") == "1"
    SPEED_FIRST = "--speed-first" in ARGV
    PERIOD_RULE = "--period" in ARGV
    T_STAR = float(ARGV[ARGV.index("--t70-max") + 1]) if "--t70-max" in ARGV else None
    NEAR = "--near" in ARGV
    F155 = "--f155" in ARGV


configure(sys.argv)


def start_opts():
    return tuple(a for i, a in enumerate(ARGV[1:], 1) if not a.startswith("--") and ARGV[i - 1] not in START_FLAGS)


def main(desc, argv=None):
    """The loop (was refine_axi.py __main__): table from D's plain run, start options from argv
    (default: the sys.argv read at import)."""
    if argv is not None:
        configure(argv)
    use(desc)
    TABLE = make_table(os.path.join(D.RD, D.KNOWN[()]), SPEED_FIRST)
    if F155:  # 15.5a: refused moves are skipped at the trigger
        TABLE = [OptionMove(m.name, lambda f, m=m: m.name not in REFUSED_MOVES and m.fires(f), m.why) for m in TABLE]
    # 11.0 (seeds_axi.json): the score flow is deterministic (no placement); +-0.2 ns target jitter moves the
    # period <= 0.2 % and the area <= 0.6 %, so 1 % period noise (5x margin) replaces the 3 % default.
    for m in TABLE: print("move", m.name, "-", m.why)
    res = refine_options(evaluate_rec, start_opts(), TABLE,
                         noise=0.01, log=print, max_iter=int(ARGV[ARGV.index("--max-iter") + 1]) if "--max-iter" in ARGV else
                         20 if T_STAR else 12,   # 14.3: room for drop:/area moves; 14.4b: --max-iter
                         keep=(keep_f155 if F155 else lambda f: f)((keep_near if NEAR else lambda f: f)(keep_rederive(make_keep_threshold(T_STAR, keep_t70_ap)))) if T_STAR else
                         keep_option if PERIOD_RULE else
                         keep_option_t70 if "--band5" in ARGV else keep_t70_ap,
                         screen=screen if SCREEN else None, batch=batch if BATCH else None)
    if SCREEN or BATCH or os.environ.get("SYNTH_COUNT") == "1":   # off: replay outputs unchanged
        print("syntheses %d, screened %d" % (SYNTH["n"], SYNTH["skip"]))
    txt = res.table()
    print(txt); open(os.path.join(D.TABLE_DIR, "%s%s%s.md" % (D.NAME, "_sf" if SPEED_FIRST else "", "_period" if PERIOD_RULE else "")
                                  + ("_t%g" % T_STAR if T_STAR else "")), "w").write(txt + "\n")
    return res
