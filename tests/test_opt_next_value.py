"""Next-value merging (opt/arms.py, A5a): hand cases, random ite trees
checked equal by the solver, and the pass in the pipeline under
``verify_passes``.

Seed count for random trees: ``ZS_ARMS_SEEDS`` (default 200).
"""
import os
import random

from zuspec.synth.opt.arms import dag_size, merge_arms, merge_next, merge_tree
from zuspec.synth.proc import term as T
from zuspec.synth.proc.equiv import check_terms

SEEDS = int(os.environ.get("ZS_ARMS_SEEDS", "200"))

A, B, C = (T.var(n, 1) for n in "abc")
Q8 = T.var("q", 8)
X8 = T.var("x", 8)
Y8 = T.var("y", 8)


def equal(a, b):
    r = check_terms(a, b, ())
    assert r.status == "equal", (r, a, b)


def arms(t):
    """The values of an ite chain's arms, in order."""
    out = []
    while t.op == "ite":
        out.append(t.args[1])
        t = t.args[2]
    return out + [t]


def test_merge_load_or_step():
    """The DES ``cd`` shape: a load at two depths, a hold at two depths."""
    t = T.ite(A, X8, T.ite(B, T.ite(C, Q8, X8), T.ite(C, Q8, T.const(0, 8))))
    u, n = merge_tree(t, Q8)
    assert n == 2
    assert arms(u) == [X8, T.const(0, 8), Q8]
    equal(t, u)


def test_hold_is_the_default():
    t = T.ite(A, Q8, T.ite(B, X8, T.ite(C, Q8, X8)))
    u, n = merge_tree(t, Q8)
    assert n == 2 and arms(u) == [X8, Q8]
    equal(t, u)


def test_distinct_arms_unchanged():
    t = T.ite(A, X8, T.ite(B, Y8, Q8))
    assert merge_tree(t, Q8) == (t, 0)
    assert merge_tree(X8, Q8) == (X8, 0)


def test_merge_per_concat_part():
    """T.ite splits a register where its arms differ: each part merges with
    its own slice of the register as the hold."""
    hi = T.ite(A, T.slice_(X8, 4, 4), T.ite(B, T.slice_(Q8, 4, 4), T.slice_(X8, 4, 4)))
    lo = T.ite(A, T.slice_(Y8, 0, 4), T.slice_(Q8, 0, 4))
    t = T.concat(hi, lo)
    u, n = merge_next(t, Q8)
    assert n == 1
    equal(t, u)
    assert merge_next(u, Q8)[1] == 0


def _rand(rng, depth):
    leaves = [X8, Y8, Q8, T.const(0, 8)]
    conds = [A, B, C, T.not_(A), T.and_(B, C)]
    if depth == 0:
        return rng.choice(leaves)
    return T.ite(rng.choice(conds), _rand(rng, depth - 1), _rand(rng, rng.randint(0, depth - 1)))


def test_random_trees_equal():
    for seed in range(SEEDS):
        rng = random.Random(seed)
        t = _rand(rng, rng.randint(1, 4))
        u, n = merge_tree(t, Q8)
        equal(t, u)
        assert merge_tree(u, Q8)[1] == 0, seed


def test_merge_never_grows():
    """Each arm's condition shares the tree's nodes, and a merge that would
    add nodes (beyond the hold's clock-enable mux) is not made."""
    grew = 0
    for seed in range(SEEDS):
        rng = random.Random(seed)
        t = _rand(rng, rng.randint(1, 5))
        u, n = merge_tree(t, Q8)
        if n:
            assert dag_size(u) - 8 <= dag_size(t), (seed, t, u)
    # a shared condition tree: the merged form reuses its nodes
    s = T.ite(T.and_(A, B), X8, T.ite(T.or_(B, C), Y8, T.ite(C, X8, Q8)))
    u, n = merge_tree(s, Q8)
    assert dag_size(u) - 8 <= dag_size(s)
    equal(s, u)


def test_merge_arms_counts_shared_nodes():
    """A merge whose old tree other logic still builds saves nothing there,
    so it is not made if its new nodes outnumber what it frees."""
    from zuspec.synth.proc.lower import Netlist, Reg
    t = T.ite(A, X8, T.ite(B, Q8, T.ite(C, X8, Q8)))
    assert merge_tree(t, Q8)[1] == 2           # alone, it merges
    nl = Netlist("n", [("a", 1), ("b", 1), ("c", 1), ("x", 8)],
                 [("o", t)], [Reg("q", 8, 0, t)], [], [], "clk", None)
    from types import SimpleNamespace
    merge_arms(nl, SimpleNamespace(state={"after_seqcorr": True}))  # guarded
    assert nl.regs[0].next is t
    merge_arms(nl, None)                       # before seqcorr: unguarded,
    assert nl.regs[0].next is t                # but o builds the same tree
    import zuspec.synth.opt.arms as arms_mod
    old, arms_mod.SHARE = arms_mod.SHARE, False
    try:
        merge_arms(nl, None)
    finally:
        arms_mod.SHARE = old
    assert nl.regs[0].next is not t


def test_merge_keeps_shared_inner_select():
    """An inner select other logic reads too is a leaf of the merge (A2.3):
    flattening it would build its mux twice."""
    from types import SimpleNamespace
    from zuspec.synth.proc.lower import Netlist, Reg
    s = T.ite(B, X8, Y8)                       # shared: output o reads it
    t = T.ite(A, s, T.ite(C, X8, Q8))
    assert merge_tree(t, Q8)[1] == 1           # alone: s flattens, x merges
    nl = Netlist("n", [("a", 1), ("b", 1), ("c", 1), ("x", 8), ("y", 8)],
                 [("o", s)], [Reg("q", 8, 0, t)], [], [], "clk", None)
    merge_arms(nl, SimpleNamespace(state={}))
    assert nl.regs[0].next is t                # s kept whole: nothing to merge


def test_pipeline_runs_merge_arms_checked():
    """In the default pipeline, checked equivalent as it runs (raises
    otherwise), and the register's next value ends in a hold."""
    from zuspec.synth.opt.pipeline import default_manager, optimize
    from zuspec.synth.proc.lower import LowerOptions, Netlist, Reg
    assert "merge_arms" in default_manager().passes
    en, x = T.var("en", 1), T.var("x", 8)
    q = T.var("r", 8)
    nxt = T.ite(A, x, T.ite(en, T.ite(B, q, x), q))
    nl = Netlist("n", [("a", 1), ("b", 1), ("en", 1), ("x", 8)], [("o", q)],
                 [Reg("r", 8, 0, nxt)], [], [], "clk", None)
    optimize(nl, LowerOptions(verify_passes=True))
    r = nl.regs[0]
    assert arms(r.next) == [x, q]


def _fsm_netlist(onehot=False):
    """One process ``p`` with three states. ``r`` is read by an output in
    state 1 only; ``s`` through a wire on an output observed in state 2 only;
    ``r`` reads itself (its hold) in every state."""
    from zuspec.synth.proc.lower import Fact, Fsm, Netlist, Reg
    sw = 3 if onehot else 2
    codes = [1, 2, 4] if onehot else [0, 1, 2]
    st = T.var("st", sw)

    def at(i):
        return T.slice_(st, i, 1) if onehot else T.eq(st, T.const(codes[i], sw))
    r, s, x = T.var("r", 8), T.var("s", 8), T.var("x", 8)
    w = T.var("w", 8)
    nl = Netlist("n", [("x", 8)],
                 [("o", T.ite(at(1), r, T.const(0, 8))), ("o2", w)],
                 [Reg("r", 8, 0, T.ite(at(0), x, r)),
                  Reg("s", 8, 0, T.ite(at(1), x, s)),
                  Reg("st", sw, codes[0], T.ite(at(0), T.const(codes[1], sw),
                                                T.ite(at(1), T.const(codes[2], sw),
                                                      T.const(codes[0], sw))))],
                 [("w", T.add(s, T.const(1, 8)))], [], "clk", None)
    nl.fsms = [Fsm("p", "st", sw, codes, ["p@a", "p@b", "p@c"],
                   "onehot" if onehot else "binary")]
    nl.facts = [Fact("observe", "o2", [("p", 2)])]
    return nl


def test_read_states():
    from zuspec.synth.opt.arms import read_states
    for onehot in (False, True):
        rs = read_states(_fsm_netlist(onehot))
        assert rs["r"] == {("p", 1)}, (onehot, rs)
        # s is read through w only by o2, observed in state 2
        assert rs["s"] == {("p", 2)}
        # the state register is a constant once cofactored on its own code
        assert rs["st"] == set()


def test_read_states_observed_wire_only():
    """A wire with an observe fact counts only in its states."""
    from zuspec.synth.opt.arms import read_states
    nl = _fsm_netlist()
    nl.outputs = [o for o in nl.outputs if o[0] != "o2"]
    nl.facts = [nl.facts[0].__class__("observe", "w", [("p", 2)])]
    assert read_states(nl)["s"] == {("p", 2)}


def test_read_states_no_state_register():
    """An FSM whose state register is gone reads everything everywhere."""
    from zuspec.synth.opt.arms import read_states
    nl = _fsm_netlist()
    nl.fsms[0].state_reg = None
    assert read_states(nl)["r"] == {("p", 0), ("p", 1), ("p", 2)}


def test_read_states_liveness_through_registers():
    """A read by another register's next value counts only where that
    register is read in a successor state (st: 0 -> 1 -> 2 -> 0)."""
    from zuspec.synth.opt.arms import read_states
    from zuspec.synth.proc.lower import Reg
    st = T.var("st", 2)
    u, r = T.var("u", 8), T.var("r", 8)

    def at(i):
        return T.eq(st, T.const(i, 2))
    # r loads x in state 0 and holds (reads itself) in 1 and 2.
    # u read in 1: r needed in 0 (for u), so also in 2 (its hold into 0)
    # and 1 (its hold into 2). u read in 2: r needed in 1 only (state 0
    # loads x, so the hold in 2 is dead)
    for out_state, want in ((1, {0, 1, 2}), (2, {1})):
        nl = _fsm_netlist()
        nl.outputs = [("o", T.ite(at(out_state), u, T.const(0, 8)))]
        nl.facts = []
        nl.regs.append(Reg("u", 8, 0, r))
        rs = read_states(nl)
        assert rs["u"] == {("p", out_state)}, rs
        assert rs["r"] == {("p", k) for k in want}, rs


def _load_always(onehot=False):
    """_fsm_netlist with r and s loading x every cycle."""
    nl = _fsm_netlist(onehot)
    x = T.var("x", 8)
    for r in nl.regs:
        if r.name in ("r", "s"):
            r.next = x
    return nl


def test_hold_unread():
    """r is read in state 1 only, s (through o2) in state 2: each loads only
    in the cycle before, and holds otherwise; checked in the observe windows."""
    import copy
    from zuspec.synth.opt.arms import hold_unread
    from zuspec.synth.proc.equiv import check_bounded
    for onehot in (False, True):
        nl = _load_always(onehot)
        before = copy.deepcopy(nl)
        assert hold_unread(nl, None)
        regs = {r.name: r for r in nl.regs}
        assert regs["r"].next.op == "ite" and regs["r"].next.args[1] == T.var("r", 8)
        assert regs["st"].next == {r.name: r for r in before.regs}["st"].next
        assert check_bounded(before, nl, 8, observe=True).status == "equal"
        # outside its window o2 (s + 1) changes: only the windowed check passes
        assert check_bounded(before, nl, 8).status == "differ"
        # once is enough
        assert not hold_unread(nl, None)


def test_hold_unread_wrong_hold_differs():
    """Holding r also before state 1 (where o reads it) is caught."""
    import copy
    from zuspec.synth.proc.equiv import check_bounded
    nl = _load_always()
    before = copy.deepcopy(nl)
    r = [r for r in nl.regs if r.name == "r"][0]
    st = [r for r in nl.regs if r.name == "st"][0]
    r.next = T.ite(T.eq(st.next, T.const(1, 2)), T.var("r", 8), r.next)
    assert check_bounded(before, nl, 8, observe=True).status == "differ"


def test_pipeline_runs_hold_unread_checked():
    """First in the default pipeline, checked as it runs; ZSP_HOLD_UNREAD=0
    turns it off."""
    from zuspec.synth.opt.pipeline import default_manager, optimize
    from zuspec.synth.proc.lower import LowerOptions
    assert "hold_unread" in default_manager().passes
    nl = _load_always()
    optimize(nl, LowerOptions(verify_passes=True))
    assert any(l.startswith("verify hold_unread: ") for l in nl.report), nl.report
    os.environ["ZSP_HOLD_UNREAD"] = "0"
    try:
        nl = _load_always()
        optimize(nl, LowerOptions(verify_passes=True))
        assert not any(l.startswith("verify hold_unread") for l in nl.report)
    finally:
        del os.environ["ZSP_HOLD_UNREAD"]


def _arm_netlist():
    """st: 0 -> 1 -> (c ? 2 : 1), 2 -> 0. ``r`` loads x in state 0 and in
    state 1 when c (the arm into state 2), holds otherwise; the output reads
    it in state 2 only. Its hold in state 1 leads back to state 1, where it
    is only held, so r's value is never needed in state 1 (D1.5.2)."""
    from zuspec.synth.proc.lower import Fsm, Netlist, Reg
    st, r, x, c = T.var("st", 2), T.var("r", 8), T.var("x", 8), T.var("c", 1)

    def at(i):
        return T.eq(st, T.const(i, 2))
    k = [T.const(i, 2) for i in range(3)]
    nl = Netlist("n", [("x", 8), ("c", 1)],
                 [("o", T.ite(at(2), r, T.const(0, 8)))],
                 [Reg("r", 8, 0, T.ite(at(0), x, T.ite(at(1), T.ite(c, x, r), r))),
                  Reg("st", 2, 0, T.ite(at(0), k[1],
                                        T.ite(at(1), T.ite(c, k[2], k[1]), k[0])))],
                 [], [], "clk", None)
    nl.fsms = [Fsm("p", "st", 2, [0, 1, 2], ["p@a", "p@b", "p@c"], "binary")]
    return nl


def test_read_states_arm_liveness(monkeypatch):
    """A read in an arm counts only in the states that arm leads to: r's
    hold in state 1 leads to state 1 (unread), not state 2 (r loads x on
    that arm). With ARM_LIVE off it counts in both successors."""
    from zuspec.synth.opt import arms
    monkeypatch.setattr(arms, "ARM_LIVE", True)
    assert arms.read_states(_arm_netlist())["r"] == {("p", 2)}
    monkeypatch.setattr(arms, "ARM_LIVE", False)
    assert arms.read_states(_arm_netlist())["r"] == {("p", 1), ("p", 2)}


def test_hold_dead_arms(monkeypatch):
    """hold_unread turns the arm that leads to an unread state (state 0's
    load, into state 1) into the hold instead of wrapping the next value:
    r then loads only in state 1 when c. Equal in a bounded check."""
    import copy
    from zuspec.synth.opt import arms
    from zuspec.synth.opt.arms import hold_unread
    from zuspec.synth.proc.equiv import check_bounded
    monkeypatch.setattr(arms, "ARM_LIVE", True)
    monkeypatch.setattr(arms, "PRUNE", True)
    nl = _arm_netlist()
    before = copy.deepcopy(nl)
    assert hold_unread(nl, None)
    r = {g.name: g for g in nl.regs}["r"]
    rq, x = T.var("r", 8), T.var("x", 8)
    paths = []
    arms_leaves = []
    from zuspec.synth.opt.arms import _leaves
    assert _leaves(r.next, T.ONE, paths)
    # the only arm that loads x is state 1 with c; no ite on the next state
    assert [v for _, v in paths].count(x) == 1, r.next
    assert all(v in (x, rq) for _, v in paths), r.next
    assert check_bounded(before, nl, 8).status == "equal"
    assert not hold_unread(nl, None)


def test_hold_dead_arms_off_wraps(monkeypatch):
    """PRUNE off (the default; $ZSP_HOLD_PRUNE=1 turns it on): the next
    value is wrapped instead."""
    import copy
    from zuspec.synth.opt import arms
    from zuspec.synth.proc.equiv import check_bounded
    monkeypatch.setattr(arms, "PRUNE", False)
    nl = _arm_netlist()
    before = copy.deepcopy(nl)
    nx = {g.name: g for g in nl.regs}["r"].next
    assert arms.hold_unread(nl, None)
    r = {g.name: g for g in nl.regs}["r"]
    assert r.next.op == "ite" and r.next.args[1] == T.var("r", 8) and r.next.args[2] == nx
    assert check_bounded(before, nl, 8).status == "equal"


def test_hold_dead_arms_none_when_no_leaf_dead():
    """No leaf's path implies the condition: None (the caller wraps)."""
    from zuspec.synth.opt.arms import _hold_dead_arms
    a, x, q = T.var("a", 1), T.var("x", 8), T.var("q", 8)
    assert _hold_dead_arms(T.ite(a, x, q), q, T.var("b", 1)) is None
    # a leaf under b itself is dead
    b = T.var("b", 1)
    assert _hold_dead_arms(T.ite(b, x, q), q, b) == q
    # no leaf but the hold can reach b: nothing to hold, nx itself
    nx = T.ite(b, q, x)
    assert _hold_dead_arms(nx, q, b) is nx


def test_port_registers_read_always():
    """A register a port endpoint names drives pins once emitted: never held."""
    from zuspec.synth.opt.arms import hold_unread, read_states
    from zuspec.synth.proc.lower import Endpoint
    nl = _load_always()
    nl.ports.append(Endpoint("q", "put", "pin", {"qd": "s"}))
    assert read_states(nl)["s"] == {("p", 0), ("p", 1), ("p", 2)}
    assert hold_unread(nl, None)
    assert {r.name: r for r in nl.regs}["s"].next == T.var("x", 8)
