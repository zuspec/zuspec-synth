"""19.3a: generic triggers for the G-form lowering fix moves (9a, 10s, 11a, 13c, 13a, 13s; area 10c).

The triggers read only the worst-path features every descriptor builds (``f["worst"]``: (start, end) name pairs,
worst first) in the G-form naming convention shared by gpaths.py and the held-out descriptors:

    "<proc> state <reg>[<bit>] ..."   a state register of process <proc>
    "... loop state ..."              the reset-prefix loop state

and the area breakdown ``f["kind"]["FIFO slots"] = (seq, comb)``.  Each worst pair is classified into path-group
features (``group_kinds``), named by the operator kind the fix acts on:

    loop_state    path starts/ends at the reset-prefix loop state (run__state mux on loop-carried reads)   -> 9a
    self_update   loop-carried update of one register x -> x (x <= x - sel(..))                           -> 10s
    state_state   state -> state in one process (add/compare with a bounded operand)                       -> 13a
    sel_add       state y -> state x in one process, y != x (x <= x + sel(y..): select before add)         -> 11a
    carry_chain   x[low < 4] -> x[high >= 4] of one register (counter carry chain)                         -> 13c
    zero_test     x[low < 8] -> x or x_cmp [high >= 8] (counter zero test / x_cmp + q chain)               -> 13s

Which pairs are looked at is part of each trigger (9a/10s: the worst path only; the rest: the worst three).
"""
import re

from zuspec.synth.explore.refine import OptionMove

_BIT = re.compile(r" state (\w+)\[(\d+)\]")


def _reg(x):
    return re.sub(r"\[\d+\].*", "", x)


def group_kinds(s, e):
    """Path-group features (see module doc) of one worst path start s -> end e."""
    k = set()
    if "loop state" in s or "loop state" in e:
        k.add("loop_state")
    if " state " in s and re.sub(r"\[\d+\]", "", s) == re.sub(r"\[\d+\]", "", e):
        k.add("self_update")
    if " state " in s and " state " in e and s.split(" state ")[0] == e.split(" state ")[0]:
        k.add("state_state")
        if _reg(s) != _reg(e):
            k.add("sel_add")
    ms, me = _BIT.search(s), _BIT.search(e)
    if ms and me:
        lo, hi = int(ms.group(2)), int(me.group(2))
        if ms.group(1) == me.group(1) and lo < 4 <= hi:
            k.add("carry_chain")
        if re.sub("_cmp$", "", me.group(1)) == ms.group(1) and lo < 8 <= hi:
            k.add("zero_test")
    return k


def worst_has(f, kind, n=3):
    """True when one of the n worst paths of features f has path-group feature kind."""
    return any(kind in group_kinds(s, e) for s, e in (f.get("worst") or [])[:n])


def speed_fix_moves():
    """The lowering fix moves of the speed class, in the 16.4a try order (9a, 10s, 11a, 13c, 13a, 13s)."""
    return [
        OptionMove("fix:9a", lambda f: worst_has(f, "loop_state", 1),
                   "worst path starts/ends at the reset-prefix loop state (run__state mux on loop-carried reads)"),
        OptionMove("fix:10s", lambda f: worst_has(f, "self_update", 1),
                   "worst path is a loop-carried state update x -> x (x <= x - sel(..))"),
        OptionMove("fix:11a", lambda f: worst_has(f, "sel_add"),
                   "a worst path runs state y -> state x in one process (x <= x + sel(y..)): add over select"),
        # 13.1: chunked down counters (zuspec-synth proc.chunkcnt)
        OptionMove("fix:13c", lambda f: worst_has(f, "carry_chain"),
                   "a worst path is a carry chain x[low] -> x[high] of one state register (a counter)"),
        # 13.2: range-split adders + narrowing (zuspec-synth proc.rangesplit)
        OptionMove("fix:13a", lambda f: worst_has(f, "state_state"),
                   "a worst path runs state -> state in one process: split adds/compares with a bounded operand"),
        # 13.6 (13.3c): chunked-counter split after the range split
        OptionMove("fix:13s", lambda f: {"fix:13a", "fix:13c"} <= set(f.get("opts", ())) and worst_has(f, "zero_test"),
                   "a counter carry chain x[low] -> x(_cmp)[high] is worst with 13a/13c on: flag-register split"),
    ]


def area_fix_moves():
    """10c: FIFO slots map no enable flops when their comb (load mux) exceeds half their flops."""
    def slots_comb(f):
        sq, cb = (f.get("kind") or {}).get("FIFO slots", (0.0, 0.0))
        return cb > 0.5 * sq
    return [OptionMove("fix:10c", slots_comb,
                       "FIFO slot comb (load mux) > half the slot flops: slots map no enable flops")]
