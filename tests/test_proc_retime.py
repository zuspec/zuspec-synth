"""Minimum-period retiming (proc/retime.py) on small hand-made netlists."""
import pytest

from zuspec.synth.proc import term as T
from zuspec.synth.proc.delay import DelayModel
from zuspec.synth.proc.lower import Netlist, Reg
from zuspec.synth.proc.retime import (RetimeError, build, min_period, period_of,
                                      split_enable)

W = 8
a, b, en = T.var("a", W), T.var("b", W), T.var("en", 1)


def unit(t):
    """One per add; the pinned registers' hold muxes cost nothing."""
    return 1.0 if t.op == "add" else 0.0


def _nl(regs, outputs=(), wires=()):
    return Netlist("m", [("a", W), ("b", W), ("en", 1)], list(outputs), regs,
                   list(wires), [], "clk", "rst")


def _hold(name, data):
    return Reg(name, data.w, 0, T.ite(en, data, T.var(name, data.w)))


def _chain(n, x=a):
    ts = [x]
    for _ in range(n):
        ts.append(T.add(ts[-1], b))
    return ts[1:]


def _pipe(n_ops, n_regs, pinned=()):
    """n_ops adds in a row, then n_regs stage registers p1..pn, all at the
    end; y reads the last one."""
    ts = _chain(n_ops)
    regs, prev = [], ts[-1]
    for k in range(1, n_regs + 1):
        regs.append(_hold(f"p{k}", prev))
        prev = T.var(f"p{k}", W)
    free = {f"p{k}": k for k in range(1, n_regs + 1) if f"p{k}" not in pinned}
    return _nl(regs, outputs=[("y", prev)]), free, ts


def test_split_enable():
    p = T.var("p", W)
    assert split_enable(T.ite(en, a, p), "p") == (en, a)
    assert split_enable(T.ite(en, p, a), "p") == (T.not_(en), a)
    lo, hi = T.slice_(p, 0, 4), T.slice_(p, 4, 4)
    nxt = T.concat(T.ite(en, T.slice_(a, 4, 4), hi), T.ite(en, T.slice_(b, 0, 4), lo))
    e, d = split_enable(nxt, "p")
    assert e is en and d == T.concat(T.slice_(a, 4, 4), T.slice_(b, 0, 4))
    assert split_enable(T.add(a, p), "p") == (None, T.add(a, p))


def test_registers_at_the_end_are_balanced():
    nl, free, ts = _pipe(4, 3)
    res = min_period(nl, free, unit, tol=1e-6)
    assert res.before == pytest.approx(4.0)
    assert res.period == pytest.approx(1.0)
    # one register after each add: t1 r=0, t2 1, t3 2, t4 3 (from the end)
    assert [res.r[t] for t in ts] == [0, 1, 2, 3]
    assert period_of(res.graph, res.r) == pytest.approx(1.0)


def test_uneven_ops_balance_on_the_longest():
    ts = [T.add(a, b)]
    ts.append(T.mul(ts[-1], b))
    ts.append(T.add(ts[-1], b))
    ts.append(T.add(ts[-1], b))
    nl = _nl([_hold("p1", ts[-1])], outputs=[("y", T.var("p1", W))])
    delay = lambda t: {"add": 1.0, "mul": 3.0}.get(t.op, 0.0)
    res = min_period(nl, {"p1": 1}, delay, tol=1e-6)
    assert res.before == pytest.approx(6.0)
    # add+mul | add+add (4) beats add | mul+add+add (5)
    assert res.period == pytest.approx(4.0)
    assert period_of(res.graph, res.r) == pytest.approx(4.0)


def test_pinned_register_does_not_move():
    nl, free, ts = _pipe(4, 3, pinned=("p2",))
    assert "p2" not in free
    res = min_period(nl, free, unit, tol=1e-6)
    # p2 cuts nothing in the adds: only p1 can come back into them
    assert res.period == pytest.approx(2.0)
    assert T.var("p2", W) in res.graph.sources
    assert period_of(res.graph, res.r) == pytest.approx(2.0)


def test_feedback_through_a_pinned_register():
    acc = T.var("acc", W)
    ts = _chain(3, T.add(a, acc))
    p1 = _hold("p1", ts[-1])
    # the accumulator reads the stage register: a loop through pinned acc
    racc = Reg("acc", W, 0, T.add(acc, T.var("p1", W)))
    nl = _nl([p1, racc], outputs=[("y", acc)])
    res = min_period(nl, {"p1": 1}, unit, tol=1e-6)
    # a+acc, +b, +b | +b, acc+p1: 3 | 2
    assert res.before == pytest.approx(4.0)
    assert res.period == pytest.approx(3.0)
    assert period_of(res.graph, res.r) == pytest.approx(3.0)


def test_free_register_feeding_itself_is_refused():
    p = T.var("p", W)
    nl = _nl([_hold("p", T.add(p, a))], outputs=[("y", p)])
    with pytest.raises(RetimeError):
        build(nl, {"p": 1}, unit)


def test_input_to_output_path_cannot_be_cut():
    # y = a+b+b+b combinationally, p1 elsewhere: nothing can help y
    ts = _chain(3)
    nl = _nl([_hold("p1", T.add(a, a))], outputs=[("y", ts[-1]), ("z", T.var("p1", W))])
    res = min_period(nl, {"p1": 1}, unit, tol=1e-6)
    assert res.period == pytest.approx(3.0)
    assert res.moved() == 0


def test_delay_model_and_wire():
    nl, free, ts = _pipe(4, 3)
    m = DelayModel.from_dict({"name": "t", "clk_to_q": 5, "setup": 2, "wire": 1,
                              "margin": 0, "ops": {"add": {"by": "width",
                                                           "points": [[8, 10, 8]]}}})
    res = min_period(nl, free, m, tol=1e-3)
    # clk 5 + (wire 1 + add 10) + wire 1 + setup 2
    assert res.period == pytest.approx(19.0, abs=1e-2)
    assert res.before == pytest.approx(5 + 4 * 11 + 3)


def test_period_of_rejects_illegal():
    nl, free, ts = _pipe(4, 1)
    g = build(nl, free, unit)
    r = {t: 0 for t in g.order}
    r[ts[0]] = 2                     # two registers that aren't there
    with pytest.raises(RetimeError):
        period_of(g, r)


@pytest.mark.parametrize("seed", range(20))
def test_chain_matches_brute_force(seed):
    import itertools
    import random
    rnd = random.Random(seed)
    n, k = rnd.randint(2, 7), rnd.randint(1, 3)
    ds = [float(rnd.randint(1, 9)) for _ in range(n)]
    nl, free, ts = _pipe(n, k)
    dly = dict(zip(ts, ds))
    res = min_period(nl, free, lambda t: dly.get(t, 0.0), tol=1e-6)
    # k cuts among the n-1 gaps or after the end (registers left over)
    best = sum(ds)
    for cuts in itertools.combinations_with_replacement(range(1, n + 1), k):
        edges = [0, *cuts, n]
        best = min(best, max(sum(ds[i:j]) for i, j in zip(edges, edges[1:])))
    assert res.period == pytest.approx(best)
    assert period_of(res.graph, res.r) == pytest.approx(best)


# -- apply: valid-gated pipelines, checked by bounded equivalence ----------

def _vpipe(ds, cuts, n_regs):
    """Adds ``a + b`` then ``+ b`` ... (one per entry of *ds*), stage
    registers p1..pn after the ops numbered in *cuts* (the rest at the end),
    a pinned valid chain v1..vn from input en; y = v_n ? p_n : 0."""
    from zuspec.synth.proc.equiv import check_bounded  # noqa: F401
    ts, x, regs, k = [], a, [], 0
    cuts = list(cuts) + [len(ds)] * (n_regs - len(cuts))
    vprev = en
    for i in range(len(ds)):
        x = T.add(x, b)
        ts.append(x)
        while k < n_regs and cuts[k] == i + 1:
            k += 1
            regs.append(Reg(f"p{k}", W, 0, T.ite(vprev, x, T.var(f"p{k}", W))))
            regs.append(Reg(f"v{k}", 1, 0, vprev))
            vprev, x = T.var(f"v{k}", 1), T.var(f"p{k}", W)
    y = T.ite(vprev, x, T.const(0, W))
    nl = _nl(regs, outputs=[("y", y)])
    return nl, {f"p{j}": j for j in range(1, n_regs + 1)}, ts


def _equal(n0, n1, k):
    from zuspec.synth.proc.equiv import check_bounded
    r = check_bounded(n0, n1, k=k)
    return r.status == "equal", r


def test_apply_balances_and_is_equivalent():
    from zuspec.synth.proc.retime import apply, free_of
    nl, free, ts = _vpipe([1.0] * 4, [], 3)
    res = min_period(nl, free, unit, tol=1e-6)
    out = apply(nl, res)
    names = {x.name for x in out.regs}
    assert not names & set(free)
    # a register after each add, and input b delayed alongside (one chain)
    assert sorted(free_of(out).values()) == [1, 1, 2, 2, 3, 3]
    # the retimed netlist, as it is, has the period found
    g = build(out, free_of(out), unit)
    assert period_of(g, {t: 0 for t in g.order}) == pytest.approx(res.period)
    ok, r = _equal(nl, out, 8)
    assert ok, r


def test_apply_shares_a_chain_between_readers():
    from zuspec.synth.proc.retime import apply, free_of, reg_bits
    # s = a+b read by two branches; registers all at the end
    s = T.add(a, b)
    y1 = T.add(T.add(s, b), b)
    y2 = T.add(s, a)
    regs = [Reg("p1", 2 * W, 0, T.ite(en, T.concat(y1, y2), T.var("p1", 2 * W))),
            Reg("v1", 1, 0, en)]
    p1 = T.var("p1", 2 * W)
    y = T.ite(T.var("v1", 1), T.add(T.slice_(p1, W, W), T.slice_(p1, 0, W)), T.const(0, W))
    nl = _nl(regs, outputs=[("y", y)])
    res = min_period(nl, {"p1": 1}, unit, tol=1e-6)
    assert res.period == pytest.approx(2.0)
    out = apply(nl, res)
    assert len(free_of(out)) >= 1
    g = build(out, free_of(out), unit)
    assert period_of(g, {t: 0 for t in g.order}) == pytest.approx(2.0)
    ok, r = _equal(nl, out, 6)
    assert ok, r


@pytest.mark.parametrize("seed", range(12))
def test_apply_random_pipelines_equivalent(seed):
    import random
    from zuspec.synth.proc.retime import apply, free_of
    rnd = random.Random(100 + seed)
    n, k = rnd.randint(2, 6), rnd.randint(1, 3)
    ds = [float(rnd.randint(1, 9)) for _ in range(n)]
    cuts = sorted(rnd.randint(1, n) for _ in range(rnd.randint(0, k)))
    nl, free, ts = _vpipe(ds, cuts, k)
    dly = dict(zip(ts, ds))
    res = min_period(nl, free, lambda t: dly.get(t, 0.0), tol=1e-6)
    out = apply(nl, res)
    ok, r = _equal(nl, out, k + 4)
    assert ok, r


# -- min_area: fewest register bits at a period ------------------------------

def test_min_area_moves_the_register_to_the_narrow_point():
    from zuspec.synth.proc.retime import Result, apply, area, feasible, free_of, min_area, reg_bits
    # e (1 bit) -> z -> y -> q (8 bits), one unit each; one register at the end
    e = T.eq(a, b)
    z = T.add(T.zext(e, W), T.const(3, W))
    y = T.add(z, T.const(5, W))
    q = T.add(y, T.const(7, W))
    regs = [Reg("p1", W, 0, T.ite(en, q, T.var("p1", W))), Reg("v1", 1, 0, en)]
    nl = _nl(regs, outputs=[("o", T.ite(T.var("v1", 1), T.var("p1", W), T.const(0, W)))])
    dly = {e: 1.0, z: 1.0, y: 1.0, q: 1.0}
    g = build(nl, {"p1": 1}, lambda t: dly.get(t, 0.0))
    lab = feasible(g, 3.0)
    assert lab.ok and area(g, lab.r) == W          # least r: after y, 8 bits
    res = min_area(Result(3.0, 4.0, lab.r, lab, g))
    assert period_of(g, res.r) <= 3.0
    assert area(g, res.r) == 1                     # after e
    out = apply(nl, res)
    assert reg_bits(out, free_of(out)) == 1
    ok, r = _equal(nl, out, 5)
    assert ok, r


@pytest.mark.parametrize("seed", range(12))
def test_min_area_matches_brute_force(seed):
    import itertools
    import random
    from zuspec.synth.proc.retime import Result, area, feasible, min_area
    rnd = random.Random(200 + seed)
    n, k = rnd.randint(2, 6), rnd.randint(1, 3)
    ds = [float(rnd.randint(1, 9)) for _ in range(n)]
    nl, free, ts = _pipe(n, k)
    dly = dict(zip(ts, ds))
    res = min_period(nl, free, lambda t: dly.get(t, 0.0), tol=1e-6)
    g = res.graph
    c = res.period + rnd.choice([0.0, 0.0, 3.0])
    lab = feasible(g, c)
    got = min_area(Result(c, res.before, lab.r, lab, g))
    assert period_of(g, got.r) <= c + 1e-6
    nodes = [t for t in g.order if t not in g.sources]
    best = None
    for rs in itertools.product(range(k + 1), repeat=len(nodes)):
        r = {t: 0 for t in g.order}
        r.update(zip(nodes, rs))
        try:
            p = period_of(g, r)
        except RetimeError:
            continue
        if p <= c + 1e-6:
            x = area(g, r)
            best = x if best is None else min(best, x)
    assert area(g, got.r) == best


@pytest.mark.parametrize("seed", range(8))
def test_min_area_random_pipelines_equivalent(seed):
    import random
    from zuspec.synth.proc.retime import apply, area, min_area
    rnd = random.Random(300 + seed)
    n, k = rnd.randint(2, 6), rnd.randint(1, 3)
    ds = [float(rnd.randint(1, 9)) for _ in range(n)]
    cuts = sorted(rnd.randint(1, n) for _ in range(rnd.randint(0, k)))
    nl, free, ts = _vpipe(ds, cuts, k)
    dly = dict(zip(ts, ds))
    res = min_period(nl, free, lambda t: dly.get(t, 0.0), tol=1e-6)
    got = min_area(res)
    assert got.period <= res.period + 1e-6
    assert area(res.graph, got.r) <= area(res.graph, res.r)
    out = apply(nl, got)
    ok, r = _equal(nl, out, k + 4)
    assert ok, r


def test_run_lower_retime_stage():
    """Stage retime runs after the optimizer, only when asked, and finds the
    pipeliner's stage data registers by their origin."""
    from zuspec.synth.passes.run_lower import RunLowerOptions, stages, _PL_REG
    assert "retime" not in stages(RunLowerOptions())
    st = stages(RunLowerOptions(retime=True))
    assert st.index("optimize") < st.index("retime") < st.index("project")
    assert _PL_REG.match("pipeline: run_pl_w_run_lr into stage 3").group(1) == "3"
    assert not _PL_REG.match("pipeline: stage 3 valid")
    assert not _PL_REG.match("pipeline: stage 2 skid entry full")
