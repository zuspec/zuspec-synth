"""The sdc engine's constraint graph (proc.sched.sdc; synthesis-algorithms-plan
"### B3", B3.2): regions, difference constraints, Bellman-Ford.

The ``unit`` delay model costs every operator one level, so periods (and
budgets: the model has no wire, setup or margin) are in levels."""
import pytest

from zuspec.synth.proc import ir as P
from zuspec.synth.proc import term as T
from zuspec.synth.proc.delay import DelayModel
from zuspec.synth.proc.sched import sdc

import dataclasses as dc
import math
import shutil

from zuspec.synth.proc import sched
from zuspec.synth.proc.sched.sdc import SdcEngine

from test_proc_sched_delay import arms, chain, one_expr
from test_proc_sched_random import K, Stream, V, cut, filt, merge, stream

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")

UNIT = DelayModel.load("unit")


def unit_region(d, **kw):
    rs = sdc.regions(d)
    assert len(rs) == 1
    return sdc.build(d, rs[0], UNIT, kw.pop("budget"), **kw)


def ops_at(r, s):
    return [s[i] for i in range(len(r.ops))]


def test_regions_skip_calls_and_timed_code():
    """chain: the get and put are timed calls; the adds between them are the
    one region, in the forever loop's body."""
    d = chain(5)
    rs = sdc.regions(d)
    assert [len(r.ops) for r in rs] == [5]
    assert [a.var.name for a in rs[0].ops] == [f"y{i}" for i in range(5)]
    timed = P.Design(d.name, d.clock, d.reset, d.ports, d.vars,
                     [P.Proc("p", d.procs[0].body, timed=True)])
    assert sdc.regions(timed) == []
    assert [len(r.ops) for r in sdc.regions(timed, untimed=True)] == [5]


@pytest.mark.parametrize("period", [1, 2, 3, 5, 8])
def test_chain_asap(period):
    """k adds in series: ``period`` of them a cycle, so op m in cycle
    m // period and ceil(k / period) - 1 edges."""
    k = 8
    r = unit_region(chain(k), budget=period)
    s = sdc.asap(r)
    assert ops_at(r, s) == [m // period for m in range(k)]
    assert s[sdc.END] == (k + period - 1) // period - 1
    assert sdc.check(r, s) == []


def test_feasible_solution_meets_every_constraint():
    r = unit_region(chain(8), budget=3)
    s = sdc.feasible(r)
    assert s[sdc.START] == 0 and sdc.check(r, s) == []
    late = dict(sdc.asap(r))
    late[0] = late[1] + 1                      # y0 after its reader
    assert sdc.check(r, late)


def test_one_op_over_the_budget_is_infeasible():
    """One assignment of 8 adds can't fit 3 levels: a self-loop of -1."""
    r = unit_region(one_expr(8), budget=3)
    with pytest.raises(sdc.Infeasible) as e:
        sdc.feasible(r)
    assert len(e.value.cycle) == 1 and "over 3" in e.value.cycle[0].why


def test_latency_bound():
    """8 adds at 2 a cycle need 3 edges: a latency of 3 fits, 2 doesn't, and
    the conflict names the bound."""
    assert sdc.asap(unit_region(chain(8), budget=2, latency=3))[sdc.END] == 3
    with pytest.raises(sdc.Infeasible) as e:
        sdc.feasible(unit_region(chain(8), budget=2, latency=2))
    assert any("latency 2" in c.why for c in e.value.cycle)


def _hand(ops, **kw):
    """A region of ``ops`` alone (no process), budget kw['budget']."""
    s = Stream()
    vs = {a.var.name: a.var for a in ops}
    d = P.Design("h", s.clk, s.rst, vars=[s.clk, s.rst, *s.ins["a"][:2], *vs.values()])
    r = sdc.Region(0, (), 0, list(ops), kw.pop("succ", None), kw.pop("loop", False))
    return sdc.build(d, r, UNIT, kw.pop("budget", 100), **kw), s


def test_write_after_read_keeps_the_old_value():
    """y := x + 1 reads x before x := 5 writes it: x's write not before y's."""
    x, y = P.Var("x", 8), P.Var("y", 8)
    r, _ = _hand([P.Assign(y, T.add(V(x), K(1, 8))), P.Assign(x, K(5, 8))])
    s = {sdc.START: 0, 0: 1, 1: 0, sdc.END: 1}
    bad = sdc.check(r, s)
    assert len(bad) == 1 and "before x := writes it" in bad[0].why
    assert sdc.check(r, sdc.asap(r)) == []


def test_nonblocking_write_keeps_its_readers_in_its_cycle():
    """x <= 5 lands after its cycle: y := x + 1 after it reads the old x, so
    it can't move later than the write."""
    x, y = P.Var("x", 8), P.Var("y", 8)
    r, _ = _hand([P.Assign(x, K(5, 8), nb=True), P.Assign(y, T.add(V(x), K(1, 8)))])
    assert sdc.check(r, {sdc.START: 0, 0: 0, 1: 1, sdc.END: 1})
    assert sdc.check(r, {sdc.START: 0, 0: 1, 1: 1, sdc.END: 1}) == []


def test_input_reads_stay_in_the_first_cycle():
    """A chain whose last op reads an input: it is pinned to cycle 0, so the
    chain before it must fit there; over the budget it is infeasible."""
    s0 = Stream()
    data = s0.ins["a"][1]
    y0, y1 = P.Var("y0", 8), P.Var("y1", 8)
    ops = [P.Assign(y0, T.add(V(y0), K(1, 8))), P.Assign(y1, T.add(V(y0), V(data)))]
    r, _ = _hand(ops, budget=2)
    assert ops_at(r, sdc.asap(r)) == [0, 0]
    r, _ = _hand(ops, budget=1)
    with pytest.raises(sdc.Infeasible) as e:
        sdc.feasible(r)
    assert any("port a_data" in c.why for c in e.value.cycle)


def test_successor_condition_is_chained():
    """An await on y1 after y0, y1: the condition (one more level) goes over
    a budget of 2 from y0, so the end is a cycle after it."""
    y0, y1 = P.Var("y0", 8), P.Var("y1", 8)
    ops = [P.Assign(y0, T.add(V(y0), K(1, 8))), P.Assign(y1, T.add(V(y0), K(1, 8)))]
    cond = T.eq(V(y1), K(3, 8))
    r, _ = _hand(ops, budget=2, succ=cond)
    s = sdc.asap(r)
    assert ops_at(r, s) == [0, 0] and s[sdc.END] == 1
    r, _ = _hand(ops, budget=3, succ=cond)
    assert sdc.asap(r)[sdc.END] == 0


def test_backedge_bounds_the_loop_carried_distance():
    """A loop body: a := b + 1; b := a + 1 (b from the last iteration). At a
    budget of 1 b goes a cycle after a; with ii 1 the next iteration's a
    would read b before it is written: infeasible; ii 2 fits."""
    a, b = P.Var("a", 8), P.Var("b", 8)
    ops = [P.Assign(a, T.add(V(b), K(1, 8))), P.Assign(b, T.add(V(a), K(1, 8)))]
    r, _ = _hand(ops, budget=1, loop=True, ii=2)
    assert ops_at(r, sdc.asap(r)) == [0, 1]
    r, _ = _hand(ops, budget=1, loop=True, ii=1)
    with pytest.raises(sdc.Infeasible) as e:
        sdc.feasible(r)
    assert any("next iteration" in c.why for c in e.value.cycle)


def test_independent_ops_do_not_chain():
    """Two chains of 2 adds side by side (interleaved in program order) fit a
    budget of 2 in one cycle: only reads link ops."""
    v = {n: P.Var(n, 8) for n in ("a0", "b0", "a1", "b1")}
    ops = [P.Assign(v["a0"], T.add(V(v["a0"]), K(1, 8))),
           P.Assign(v["b0"], T.add(V(v["b0"]), K(1, 8))),
           P.Assign(v["a1"], T.add(V(v["a0"]), K(1, 8))),
           P.Assign(v["b1"], T.add(V(v["b0"]), K(1, 8)))]
    r, _ = _hand(ops, budget=2)
    s = sdc.asap(r)
    assert ops_at(r, s) == [0, 0, 0, 0] and s[sdc.END] == 0
    r, _ = _hand(ops, budget=1)
    assert ops_at(r, sdc.asap(r)) == [0, 0, 1, 1]


# -- B3.3: period search and register bits --

@pytest.mark.parametrize("latency", [0, 1, 2, 3, 7])
def test_min_budget_for_a_latency(latency):
    """8 adds in series in latency + 1 cycles need ceil(8 / (latency + 1))
    levels a cycle; found from one build at any budget."""
    r = unit_region(chain(8), budget=100)
    b = sdc.min_budget(r, latency)
    assert b == -(-8 // (latency + 1))
    assert sdc.asap(sdc.rebudget(r, b))[sdc.END] <= latency
    try:
        assert sdc.asap(sdc.rebudget(r, b - 1))[sdc.END] > latency
    except sdc.Infeasible:
        assert b == 1                    # one add alone is over 0


def test_min_budget_infeasible_when_a_port_pins_the_chain():
    s0 = Stream()
    y0, y1 = P.Var("y0", 8), P.Var("y1", 8)
    ops = [P.Assign(y0, T.add(V(y0), K(1, 8))), P.Assign(y1, T.add(V(y0), V(s0.ins["a"][1])))]
    r, _ = _hand(ops)
    assert sdc.min_budget(r, 0) == 2
    assert sdc.min_budget(r, 5) == 2     # the input pins y1 to cycle 0


def _late_wide():
    """x (32 bits) := x + 1 is free to go anywhere; c0..c3 (8 bits) a chain of
    one level each; y := x + c3. At a budget of 1, asap puts x in cycle 0,
    live 4 cycles to y in cycle 4: 128 bits; at its latest (cycle 3) 32."""
    x, y = P.Var("x", 32), P.Var("y", 32)
    c = [P.Var(f"c{i}", 8) for i in range(4)]
    ops = [P.Assign(x, T.add(V(x), K(1, 32))), P.Assign(c[0], T.add(V(c[0]), K(1, 8)))]
    ops += [P.Assign(c[i], T.add(V(c[i - 1]), K(1, 8))) for i in range(1, 4)]
    ops += [P.Assign(y, T.add(V(x), T.zext(V(c[3]), 32)))]
    return _hand(ops, budget=1)[0]


def test_min_regs_moves_a_wide_value_next_to_its_reader():
    r = _late_wide()
    a, s = sdc.asap(r), sdc.min_regs(r)
    assert sdc.check(r, s) == [] and s[sdc.END] == a[sdc.END] == 4
    assert sdc.lifetimes(r, a) == 128 + 4 * 8
    assert s[0] == 3 and sdc.lifetimes(r, s) == 32 + 4 * 8


def test_min_regs_never_worse_with_more_latency():
    r = _late_wide()
    bits = [sdc.lifetimes(r, sdc.min_regs(r, lat)) for lat in (4, 5, 6)]
    assert bits == sorted(bits, reverse=True)
    with pytest.raises(sdc.Infeasible):
        sdc.min_regs(r, 3)


def test_min_regs_is_optimal_by_brute_force():
    """Every schedule of a 6-op region within the fewest cycles + 1: none
    meets the constraints with fewer bits than min_regs."""
    import itertools
    r = _late_wide()
    lat = sdc.asap(r)[sdc.END] + 1
    best = None
    for cyc in itertools.product(range(lat + 1), repeat=len(r.ops)):
        s = {sdc.START: 0, sdc.END: lat, **dict(enumerate(cyc))}
        if not sdc.check(r, s):
            b = sdc.lifetimes(r, s)
            best = b if best is None else min(best, b)
    s = sdc.min_regs(r, lat)
    assert sdc.check(r, s) == [] and sdc.lifetimes(r, s) == best


def _rounds(trip=8):
    """y <= x after ``trip`` rounds of t = t + r; r = r + 1 (a counted kept
    loop: r < trip)."""
    x = P.Var("x", 8, "in")
    y, r, t = P.Var("y", 8, "reg"), P.Var("r", 8, "reg"), P.Var("t", 8, "reg")
    loop = P.Loop(body=[P.Assign(t, T.add(V(t), V(r))), P.Assign(r, T.add(V(r), T.const(1, 8)))],
                  pre=T.ult(V(r), T.const(trip, 8)), trip=trip)
    clk, rst = P.Var("clk", 1, "in"), P.Var("rst", 1, "in")
    body = [P.Await(None, initial=True), P.Assign(t, V(x)), P.Assign(r, T.const(0, 8)), loop,
            P.Assign(y, V(t), nb=True)]
    return P.Design("rounds", clk, rst, ports=[P.Port("y_o", 8, "out", y)],
                    vars=[clk, rst, x, y, r, t], procs=[P.Proc("p", [P.Loop(body=body)])]), loop


def test_pick_unroll_keeps_the_largest_k_that_fits_a_cycle():
    """k rounds chain k adds on t and on r, and the guard after them: the
    least budget grows with k, and the pick is the largest k within it."""
    d, loop = _rounds()
    ((pi, _, l),) = sdc.kept_loops(d)
    assert l is loop
    tried = sdc.pick_unroll(d, pi, loop, UNIT, 100).tried
    assert sorted(tried) == [1, 2, 4, 8]
    assert [tried[k] for k in (1, 2, 4, 8)] == sorted(set(tried.values()))
    for budget in range(1, 12):
        u = sdc.pick_unroll(d, pi, loop, UNIT, budget)
        fit = [k for k in (1, 2, 4, 8) if tried[k] <= budget]
        assert u.k == (max(fit) if fit else 1) and u.fits == bool(fit)
        assert u.loop.trip == 8 // u.k and len(u.loop.body) == 2 * u.k
        assert sdc.asap_end(u.region) == (0 if fit else u.region and sdc.asap_end(u.region))


# ---------------------------------------------------------------- the engine (B3.4)
def sdc_edges(stmts):
    """The engine's edges (labels sdc_*), anywhere in ``stmts``."""
    n = 0
    for st in stmts:
        if isinstance(st, P.Await) and st.label.startswith("sdc_"):
            n += 1
        for ss in (getattr(st, "then", None), getattr(st, "orelse", None),
                   getattr(st, "body", None)):
            n += sdc_edges(ss or [])
    return n


@pytest.mark.parametrize("period", [1, 2, 3, 5, 8])
def test_engine_chain_edges(period):
    """chain(8): one edge between each pair of cycles of asap."""
    out = sched.schedule(chain(8), f"sdc:period={period}")
    assert out.scheduled == f"sdc:{period}"
    assert sdc_edges(out.procs[0].body) == math.ceil(8 / period) - 1
    assert [p[3] for p in SdcEngine.last.placed] == [math.ceil(8 / period)]


def _late_wide_design():
    """After a get: w (32 bits) := w + 1, free to go anywhere; c0..c3 a chain
    of adds; z := c3 + w[7:0]; put z. At period 1, min_regs moves w's add to
    the last chain cycle, after c0..c2: the engine reorders the region."""
    s = Stream()
    x, w, z = s.reg("x"), s.reg("w", 32), s.reg("z")
    c = [s.reg(f"c{i}") for i in range(4)]
    body = [s.get("a", x), P.Assign(w, T.add(V(w), K(1, 32))),
            P.Assign(c[0], T.add(V(x), K(1, 8)))]
    body += [P.Assign(c[i], T.add(V(c[i - 1]), K(1, 8))) for i in range(1, 4)]
    body += [P.Assign(z, T.add(V(c[3]), T.slice_(V(w), 0, 8))), s.put(V(z))]
    return s.design(body, "latewide")


def test_engine_reorders_by_cycle():
    d = _late_wide_design()
    out = sched.schedule(d, "sdc:period=1")
    def names(stmts):
        for st in stmts:
            if isinstance(st, P.Assign):
                yield st.var.name
            elif isinstance(st, P.Await) and st.label.startswith("sdc_"):
                yield "|"
            yield from names(getattr(st, "body", None) or [])
    seq = "".join(n[0] for n in names(out.procs[0].body) if n[0] in "wcz|")
    assert seq == "c|c|c|wc|z", seq


def test_engine_keeps_a_region_with_no_schedule():
    """An op alone over the budget: the region stays as written, reported."""
    out = sched.schedule(one_expr(3), "sdc:period=1")
    assert sdc_edges(out.procs[0].body) == 0
    assert SdcEngine.last.kept and "over" in SdcEngine.last.kept[0][3]


def test_engine_regmux_costs_the_load_select():
    """regmux=1: each chain into a register also pays its load select (1 in
    the unit model), so a period of 3 holds two adds a cycle, not three."""
    out = sched.schedule(chain(8), "sdc:period=3,regmux=1")
    assert sdc_edges(out.procs[0].body) == math.ceil(8 / 2) - 1
    out = sched.schedule(chain(8), "sdc:period=1,regmux=1")
    assert sdc_edges(out.procs[0].body) == 0 and SdcEngine.last.kept


def test_engine_options():
    with pytest.raises(ValueError, match="needs a period"):
        sched.schedule(chain(2), "sdc")
    with pytest.raises(ValueError, match="unknown options"):
        sched.schedule(chain(2), "sdc:period=2,foo=1")
    assert "sdc" in sched.catalog()


@needs_iverilog
@pytest.mark.parametrize("make", [filt, merge, lambda: chain(8), lambda: arms(6),
                                  _late_wide_design],
                         ids=["filt", "merge", "chain", "arms", "latewide"])
@pytest.mark.parametrize("period", [1, 2, 4])
def test_engine_streams_match_as_written(tmp_path, make, period):
    d = make()
    ref = stream(tmp_path, sched.schedule(d))
    assert cut(stream(tmp_path, sched.schedule(d, f"sdc:period={period}"))) == cut(ref)


# ---------------------------------------------------------------- rolled loops (B3.4b)
def _rounds_stream(trip=8, nb=False):
    """get x; t := x; r := 0; ``trip`` rounds of t = t + r; r = r + 1 (a
    counted kept loop); put t. *nb*: the round's write to t is nonblocking."""
    s = Stream()
    x, t, r = s.reg("x"), s.reg("t"), s.reg("r")
    loop = P.Loop(body=[P.Assign(t, T.add(V(t), V(r)), nb=nb),
                        P.Assign(r, T.add(V(r), K(1, 8)))],
                  pre=T.ult(V(r), K(trip, 8)), trip=trip)
    body = [s.get("a", x), P.Assign(t, V(x)), P.Assign(r, K(0, 8)), loop, s.put(V(t))]
    return s.design(body, "roundss")


def rolled_loops(stmts):
    out = []
    for st in stmts:
        if isinstance(st, P.Loop) and sdc.ROLLED in st.attrs:
            out.append(st)
        for ss in (getattr(st, "then", None), getattr(st, "orelse", None),
                   getattr(st, "body", None)):
            out += rolled_loops(ss or [])
    return out


@pytest.mark.parametrize("period", [1, 2, 3, 4, 8, 16])
def test_engine_keeps_a_loop_rolled(period):
    """keep=1: the loop stays, trip dropped, its body pick_unroll's k rounds
    and one edge (a pass per cycle); k grows with the period."""
    d = _rounds_stream()
    out = sched.schedule(d, f"sdc:period={period},keep=1")
    (l,) = rolled_loops(out.procs[0].body)
    ((pi, path),) = sdc._untimed_kept(d)
    k = sdc.pick_unroll(d, pi, sdc._at(d, pi, path), UNIT, period).k
    assert l.trip is None and l.attrs[sdc.ROLLED] == k
    assert len(l.body) == 2 * k + 1 and isinstance(l.body[-1], P.Await)
    assert [(r[2], r[3]) for r in SdcEngine.last.rolled] == [(k, 1)]
    assert sched.is_scheduled(out)
    assert k == {1: 1, 2: 1, 3: 2, 4: 2, 8: 4, 16: 8}[period]


def test_engine_rolled_loop_refusals():
    """An op over the period alone (filt: sm + (t >> i)), a nonblocking write in it, a timed
    process: the loop is unrolled as without keep, and reported."""
    out = sched.schedule(filt(), "sdc:period=1,keep=1")
    assert not rolled_loops(out.procs[0].body) and "rolled loop" in SdcEngine.last.kept[0][3]
    out = sched.schedule(_rounds_stream(nb=True), "sdc:period=4,keep=1")
    assert not rolled_loops(out.procs[0].body)
    assert "rolled loop" in SdcEngine.last.kept[0][3]     # t's write pending after it
    d, _ = _rounds()
    out = sched.schedule(d, "sdc:period=4,keep=1")
    assert not rolled_loops(out.procs[0].body) and not SdcEngine.last.rolled


@needs_iverilog
@pytest.mark.parametrize("make", [filt, _rounds_stream, lambda: _rounds_stream(nb=True)],
                         ids=["filt", "rounds", "rounds-nb"])
@pytest.mark.parametrize("period", [1, 2, 4, 8])
def test_engine_rolled_streams_match_as_written(tmp_path, make, period):
    d = make()
    ref = stream(tmp_path, sched.schedule(d))
    assert cut(stream(tmp_path, sched.schedule(d, f"sdc:period={period},keep=1"))) == cut(ref)


def _flag_design(seen):
    """After a get: f := 1, then c0..c3 a chain of adds from x, put c3. With
    *seen*, f drives a net (a ready flag) by a continuous assignment."""
    s = Stream()
    x, f = s.reg("x"), s.reg("f", 1)
    c = [s.reg(f"c{i}") for i in range(4)]
    body = [s.get("a", x), P.Assign(f, K(1, 1)), P.Assign(c[0], T.add(V(x), K(1, 8)))]
    body += [P.Assign(c[i], T.add(V(c[i - 1]), K(1, 8))) for i in range(1, 4)]
    body += [s.put(V(c[3]))]
    d = s.design(body, "flag")
    if seen:
        rdy = P.Var("rdy", 1, "net")
        d = dc.replace(d, vars=[*d.vars, rdy], assigns=[P.Assign(rdy, V(f))])
    return d


def test_write_seen_outside_keeps_program_order():
    """f is read by ``assign rdy = f``: the outside sees it every cycle, so
    its write keeps program order with the chain after it (cycle 0)."""
    d = _flag_design(True)
    assert "f" in sdc._seen(d)
    r = sdc.build(d, sdc.regions(d)[0], UNIT, 1)
    assert any("seen outside" in e.why for e in r.edges)
    s = sdc.asap(r)
    fi = [a.var.name for a in r.ops].index("f")
    assert s[fi] == 0 and sdc.check(r, s) == []
    late = dict(s)
    late[fi] = s[sdc.END]
    assert sdc.check(r, late)
    out = sched.schedule(d, "sdc:period=1")
    first = []
    for st in out.procs[0].body[0].body:
        if isinstance(st, P.Await) and st.label.startswith("sdc_"):
            break
        if isinstance(st, P.Assign):
            first.append(st.var.name)
    assert "f" in first, first
    assert "f" not in sdc._seen(_flag_design(False))


def test_engine_untimed_option_schedules_a_timed_proc():
    """``untimed=1``: a timed process's code gets clock edges like untimed
    code; the output process is still timed."""
    d = chain(8)
    d = dc.replace(d, procs=[dc.replace(d.procs[0], timed=True)])
    assert sdc_edges(sched.schedule(d, "sdc:period=2").procs[0].body) == 0
    out = sched.schedule(d, "sdc:period=2,untimed=1")
    assert sdc_edges(out.procs[0].body) == 3
    assert out.procs[0].timed is True


def _csum(read_in_loop=False):
    """K6 in 8 bits: per packet s = 0; until x[7]: get x, s += x + rot4(x);
    put s. ``read_in_loop``: the loop also puts s (not an accumulator)."""
    s = Stream()
    x, sm, last = s.reg("x"), s.reg("s"), s.reg("last", 1)
    inner = [s.get("a", x), P.Assign(last, T.slice_(V(x), 7, 1)),
             P.Assign(sm, T.add(T.add(V(sm), V(x)),
                                T.concat(T.slice_(V(x), 0, 4), T.slice_(V(x), 4, 4))))]
    if read_in_loop:
        inner.append(s.put(V(sm)))
    body = [P.Assign(sm, K(0, 8)), P.Assign(last, K(0, 1)),
            P.Loop(body=inner, pre=T.eq(V(last), K(0, 1)))]
    if not read_in_loop:
        body.append(s.put(V(sm)))
    return s.design(body, "csum")


def test_engine_csa_keeps_the_sum_in_carry_save_form():
    out = sched.schedule(_csum(), "sdc:period=100,csa=1")
    assert SdcEngine.last.csa.done == [("p", "s", 2)]
    assert out.var("s_csa").w == 16
    out = sched.schedule(_csum(True), "sdc:period=100,csa=1")
    assert SdcEngine.last.csa.done == []          # s read in the loop


@needs_iverilog
@pytest.mark.parametrize("chunks", [1, 2, 3])
def test_engine_csa_matches_as_written(tmp_path, chunks):
    d = _csum()
    ref = stream(tmp_path, sched.schedule(d))
    assert len(ref["o"]) >= 40
    got = stream(tmp_path, sched.schedule(d, f"sdc:period=100,csa={chunks}"))
    assert SdcEngine.last.csa.done and cut(got) == cut(ref)


def test_engine_csel_splits_wide_adds():
    """``csel=W``: each add of width >= W in carry-select form (T2 part 2),
    also a sum read in the loop; narrower adds kept."""
    sched.schedule(_csum(True), "sdc:period=100,csel=8")
    assert [w for _, w in SdcEngine.last.csel.done] == [8, 8]
    sched.schedule(_csum(True), "sdc:period=100,csel=9")
    assert SdcEngine.last.csel.done == []


def test_csel_sub_matches_sub():
    """A sub in carry-select form (a + ~b + 1) folds to a - b (T1 1.4)."""
    import random
    from zuspec.synth.proc import term as T
    from zuspec.synth.proc.sched.csel import _term
    rnd = random.Random(1)
    for w in (2, 3, 8, 9, 20):
        a, b = T.var("a", w), T.var("b", w)
        hits = []
        s = _term(T.sub(a, b), 2, {}, hits)
        assert hits == [w]
        for _ in range(200):
            x, y = rnd.randrange(1 << w), rnd.randrange(1 << w)
            v = T.substitute(s, {a: T.const(x, w), b: T.const(y, w)})
            assert v.op == "const" and v.val % (1 << w) == (x - y) % (1 << w)


@needs_iverilog
@pytest.mark.parametrize("read_in_loop,opts", [(True, "csel=8"), (True, "csel=2"),
                                                (False, "csa=1,csel=8")])
def test_engine_csel_matches_as_written(tmp_path, read_in_loop, opts):
    d = _csum(read_in_loop)
    ref = stream(tmp_path, sched.schedule(d))
    assert len(ref["o"]) >= 40
    got = stream(tmp_path, sched.schedule(d, f"sdc:period=100,{opts}"))
    assert SdcEngine.last.csel.done and cut(got) == cut(ref)


def _bursts():
    """K3 in 8 bits: forever { get x; n = x; i = 0; last = 0; while (!last)
    { last = i == n[1:0]; put n + i; i += 1 } }: a get after a loop's last put
    (into x, which the put does not read)."""
    s = Stream()
    x, n, i, last = s.reg("x"), s.reg("n"), s.reg("i", 2), s.reg("last", 1)
    beat = [P.Assign(last, T.eq(V(i), T.slice_(V(n), 0, 2))),
            s.put(T.add(V(n), T.zext(V(i), 8))),
            P.Assign(i, T.add(V(i), K(1, 2)))]
    body = [s.get("a", x), P.Assign(n, V(x)), P.Assign(i, K(0, 2)), P.Assign(last, K(0, 1)),
            P.Loop(body=beat, pre=T.eq(V(last), K(0, 1)))]
    return s.design([P.Loop(body=body)], "bursts")


def test_engine_ovl_overlaps_the_get():
    sched.schedule(_bursts(), "sdc:period=100,ovl=1")
    assert SdcEngine.last.ovl.done == [("p", "o.put", "a.get")]
    sched.schedule(_csum(), "sdc:period=100,ovl=1")
    assert SdcEngine.last.ovl.done == []          # the put is not in a loop


@needs_iverilog
def test_engine_ovl_matches_as_written(tmp_path):
    """``ovl=1``: the same stream as written, in fewer cycles (T4)."""
    d = _bursts()
    ref = stream(tmp_path, sched.schedule(d), outs=10000, cycles=600)
    got = stream(tmp_path, sched.schedule(d, "sdc:period=100,ovl=1"), outs=10000, cycles=600)
    assert SdcEngine.last.ovl.done
    k = min(len(ref["o"]), len(got["o"]))
    assert k >= 100 and got["o"][:k] == ref["o"][:k]
    assert len(got["o"]) > len(ref["o"])
