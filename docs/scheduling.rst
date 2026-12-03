Scheduling a run(): where the clock edges go
============================================

A lowered ``run()`` is a *proc* (``zuspec.synth.proc.ir``): statements,
awaits, loops. Before it becomes a netlist, a **scheduler** decides where the
clock edges are. The scheduler is a local engine (see :doc:`engines`),
chosen by ``RunLowerOptions.engine`` or the fw-hdl-fe-sv ``EmitSV``
parameter ``run_engine``, written as a spec ``name`` or ``name:k=v,k=v``.

The engines
-----------

``as-written``
   The default. Crossing waits and ``tick(this)`` are the only cycle
   boundaries; kept loops are unrolled. Output is what the source says.
``random:<seed>[,n=..,max=..]``
   Edges at random legal points (``edge_points``). A test engine: any
   schedule must give the same results at the ports, so the fuzz driver
   (``tests/test_fuzz_procs.py -k schedules_match``) runs every engine
   against ``as-written``.
``delay:period=<ns>[,model=..,wire=..,margin=..]``
   Greedy: walks each untimed process in program order and puts an edge at
   the latest point where the logic since the last edge would break the
   period, costed with a delay model (:doc:`delay_model`).
``sdc:period=<ns>[,model=..,wire=..,margin=..,keep=0|1,untimed=0|1]``
   The SDC scheduler (``proc/sched/sdc.py``, below): each region scheduled
   as a system of difference constraints, minimising register bits.

``model`` is a delay model name (``ecp5-s6``, ``ecp5-s8``, ``aig``,
``unit``; default ``unit``) or a JSON path; ``wire`` and ``margin`` override
its scalars. The *budget* a cycle's logic gets is the period less the
model's ``wire``, ``setup`` and ``margin``.

The sdc engine
--------------

Regions
~~~~~~~

The scheduling unit is a **region** (``sdc.regions``): a maximal run of
assignments in one statement list of untimed code, between the statements
that stay where they are (awaits, calls, ifs, loops). Each assignment (an
*op*) gets an integer cycle ``s`` counted from the region's start; a node
``end`` is the cycle the region's successor (an await's condition, a loop's
condition, the next statement) runs in.

Difference constraints
~~~~~~~~~~~~~~~~~~~~~~

``sdc.build(design, region, model, budget)`` fills ``region.edges`` with
constraints ``s_v - s_u <= c``, each with the reason it exists:

- **causality**, per variable: a read after a blocking write sees it
  (``s_r >= s_w``); a write after a write stays after it; a write after a
  read (WAR) is not earlier than the read, which sees the old value. A
  nonblocking write lands after its cycle, so a read after it in the region
  stays in its cycle or before.
- **delay against the period**: for op ``j`` downstream of ``i``, if the
  chain ``i .. j`` (every op on the way chained, the rest registered) arrives
  over the budget, ``s_j >= s_i + 1``. An op alone over the budget gives a
  negative cycle: the region has no schedule.
- **I/O**: an op that reads an input or writes an output stays in cycle 0,
  as written.
- **seen outside** (``sdc._seen``): a write to a variable the outside sees
  every cycle (a port, an instance pin, a net driven by a continuous
  assignment that is not ``fw_observed_at_awaits``, e.g. a request-ready
  flag) keeps program order with the writes around it.
- every op between the start and ``end``; optionally ``end <= latency``.
- **backedges** (``ii`` given, a region that is a whole loop body): a var
  written at ``i`` and read at ``j`` before any write in the body gives
  ``s_i - s_j <= ii - 1``. Used by ``pick_unroll``; loop pipelining (C1)
  builds on it.

Solving
~~~~~~~

``feasible(r)``
   Bellman-Ford on the constraint graph (an arc ``u -> v`` of weight ``c``
   per constraint). Raises ``sdc.Infeasible`` with the constraints of a
   negative cycle, so the message says *why* (``"run_cd := ... alone over
   the budget"``).
``asap(r)``
   The earliest schedule: shortest paths of the reversed graph, negated.
``check(r, s)``
   The constraints a given schedule ``s`` violates (the tests use it on
   every schedule the engine emits).
``min_regs(r, latency=None)``
   The schedule with the fewest register bits, ``sum(width x cycles live)``
   over ops read later in the region, at the fewest cycles or at
   ``latency``. The LP's dual is a min-cost flow, solved with
   ``networkx.network_simplex``; the schedule is the potentials of the
   optimal flow's residual graph, integral as the constraints are.
``min_budget(r, latency)``
   The least budget at which ``r`` fits ``latency`` cycles: bisection over
   its chains' arrivals (``rebudget`` swaps the delay constraints without
   recomputing arrivals).
``lifetimes(r, s)``
   Register bits of a schedule.

.. code-block:: python

   from zuspec.synth.proc.delay import DelayModel
   from zuspec.synth.proc.sched import sdc

   m = DelayModel.load("ecp5-s6")
   budget = 9000 - (m.wire + m.setup + m.margin)      # ps
   for r in sdc.regions(design):
       sdc.build(design, r, m, budget)
       s = sdc.min_regs(r)
       print(r.pi, r.path, r.pos, "cycles", s[sdc.END] + 1,
             "reg bits", sdc.lifetimes(r, s))

Emitting the schedule
~~~~~~~~~~~~~~~~~~~~~

``SdcEngine.schedule`` unrolls kept loops (as the delay engine does), then
for each region: ``build``, ``min_regs``, ops reordered by (cycle, program
order) and a clock edge put between cycles (and before ``end``, where that is
a legal edge point). A region with no schedule stays as written and is
reported.

Kept loops: rolled or unrolled
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A *kept* loop (``Loop.trip``, a fixed trip count) is not a region. By default
the engine unrolls it fully, so a 16-round loop becomes 16 regions' worth of
distinct logic. With ``keep=1`` it stays **rolled**:

- ``pick_unroll(design, pi, loop, model, budget)`` unrolls the body by ``k``
  (``proc/unroll.py`` ``unroll_by``; ``k`` in 1, 2, 4, 8 dividing the trip)
  and keeps the largest ``k`` whose ``k``-copy body, as a region, fits one
  cycle; ``Unroll.tried`` gives each ``k``'s least budget.
- ``_roll`` schedules that body with ``min_regs`` and ends it with an edge:
  one pass per ``end + 1`` cycles. The loop stays a loop, so its hardware is
  one pass's logic plus a counter.
- Refused (then fully unrolled): a body that is not straight-line, one with a
  nonblocking write or I/O, or a loop with no legal edge before or after it.

Timed processes: ``untimed=1``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A ``run()`` that waits on ports is a *timed* process, whose cycles are the
awaits it was written with. ``untimed=1`` lets the engine place edges in its
own code as if it were untimed (its ``timed`` flag is restored on output).
This is how a DES ``run()`` with no hand-placed ``tick``\ s is scheduled to a
period; ``_seen`` keeps the handshake flags in order.

The report
~~~~~~~~~~

``SdcEngine.last`` is an ``SdcReport``: ``period`` and ``budget`` (ns);
``placed`` (per region ``(pi, path, pos, cycles)``); ``kept`` (per region or
loop left alone, the reason, e.g. the negative cycle's constraints);
``rolled`` (per rolled loop ``(pi, path, k, cycles per pass)``).

Example (fw-des ``src/rtl/flow.yaml``)::

   - name: rtl-emit-rpc0-sdc22
     uses: fw.hdl.fe.sv.EmitSV
     needs: [rtl-elab-rpc0]
     with: {top_module: fw_des_lowered,
            run_engine: "sdc:period=22,keep=1,untimed=1,model=ecp5-s6"}

Results on DES
--------------

fw-des ``rpc0`` (``run()`` with no ticks: 16 rounds a block) scheduled at the
measured periods of the hand-ticked shapes, on ECP5 speed 6 (fw-des
``syn/results-algo.md`` "B3.5"; every view passes its benches):

============ ============================================ ===== ======= ===============
view         shape the engine chose                       LUT4  Fmax    cycles / block
============ ============================================ ===== ======= ===============
rpc0-sdc9    loop refused (key schedule alone 10 ns),     1427  118 MHz 17
             fully unrolled, 16 cycles
rpc0-sdc13   rolled, k = 1, 2 cycles per pass             700   140 MHz 34
rpc0-sdc22   rolled, k = 2, 1 cycle per pass              1491  71 MHz  10
rpc1 (hand)  1 round per cycle                            675   110 MHz 17
rpc2 (hand)  2 rounds per cycle                           1347  71 MHz  9
============ ============================================ ===== ======= ===============

Every view meets its period. At 22 ns the engine lands next to the hand
2-rounds-per-cycle design; at 9 ns it matches the hand 1-round design's speed
at twice the area, because the model puts the index-dependent key schedule
over the budget, so the loop cannot stay rolled.

Tests
-----

- ``tests/test_proc_sched_sdc.py``: regions, constraints, feasibility,
  ``min_regs``, ``min_budget``, ``pick_unroll``, the engine, ``keep=1`` and
  ``untimed=1``.
- ``tests/test_proc_unroll.py``: ``unroll_by``.
- ``tests/test_fuzz_procs.py -k schedules_match``: random processes, every
  engine (``sdc`` included) against ``as-written``.

To overlap items instead (one block a cycle), see :doc:`pipelining`.

The legacy ``passes/sdc_schedule.py`` schedules the old PipelineIR stages,
not procs; it is not reused by the ``sdc`` engine.
