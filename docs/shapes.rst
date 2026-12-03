Shapes from a goal: area, period and rate
=========================================

The same ``run()`` can be built in many **shapes**: one round per cycle or
all of them, as written or pipelined (:doc:`pipelining`), with stages cut at
one period or another, retimed or not. Each shape trades area against the
clock period and the rate (items per cycle). Rather than pick one by hand,
give the lowering a **goal** -- a clock period, a rate, or both -- and it
searches the shapes, estimates each without place-and-route, and keeps the
one with the least area that meets the goal. The shapes it weighed, and the
Pareto curve among them, are written as a report.

Asking for it in a flow
-----------------------

fw-hdl-fe-sv ``EmitSV`` takes the goal as two parameters (strings, like
``timing_period_ns``: quote floats in YAML)::

   - name: rtl-emit-rpc0-goal
     uses: fw.hdl.fe.sv.EmitSV
     needs: [rtl-elab-rpc0]
     with: {top_module: fw_des_lowered, run_engine: "as-written",
            run_goal_period_ns: "9.5", run_goal_rate: "0.3"}

``run_goal_period_ns``
   The clock: the picked shape's estimated period is at most this.
``run_goal_rate``
   Items per cycle: the picked shape accepts at least this many.

Either may be left out. The emitter sets ``RunLowerOptions.goal`` (a
``proc.shape_search.Goal``) and writes ``<out_dir>/<top>.shapes.txt``:

.. code-block:: text

   goal: period 9.5 ns, rate 0.3
   picked: 0:fw_ii=1,fw_policy=auto;0.0:fw_unroll@7.6ns
   (> picked, * on the area/period/rate curve)
   >* 0:fw_ii=1,fw_policy=auto;0.0:fw_unroll@7.6ns lut4     5768 ff   2206 period    7.03 ns rate 1.000
    * 0:fw_ii=1,fw_policy=auto;0.0:fw_unroll@9.5ns lut4     5768 ff   2206 period    7.03 ns rate 1.000
    * as-written               lut4     6538 ff     67 period    3.42 ns rate -
     0:fw_ii=1,fw_policy=auto;0.0:fw_unroll@5.7ns failed: PipelineError: run: fw_ii loop: no schedule: ...

Each line is a shape (its name is the loop attributes it was built with
and the cut period), its estimated LUT4, register bits, period and rate.
``>`` marks the pick, ``*`` the points on the curve. Shapes the lowering
refused are listed with the reason. In Python the whole search is in
``RunLowerOptions.goal_result`` (a ``SearchResult``) after lowering.

**Explicit loop attributes win.** A goal is only searched when
``RunLowerOptions.loop_attrs`` (EmitSV ``run_loop_attrs``) is empty: a
designer who wrote the shape gets that shape. Source parameters such as
fw-des ``rounds_per_cycle`` are fixed at elaboration, before lowering, so
they are an override too: the in-lowering search varies only what the
lowering controls on the one elaborated design.

What the lowering searches
--------------------------

``passes/run_lower.py`` ``goal_shapes`` lists, for one ``run()``:

- the process **as written**;
- its last top-level loop **pipelined** at II 1 with the automatic stall
  policy (``fw_ii=1,fw_policy=auto``, its inner loops ``fw_unroll``),
  with stages cut at 0.6, 0.8 and 1x the goal's period (10, 20 and 40 ns
  when the goal has no period).

``goal_options`` builds each on a copy of the design (all lowering stages
but the last, the optimizer with a budget of ``RunLowerOptions.goal_budget_s``,
default 30 s, per candidate), estimates it and picks. When no shape meets
the goal, it takes the shortest period among the shapes that meet the rate
(or among all of them), so a goal never stops a build that would lower; it
raises only when no shape lowers at all.

The rate of an as-written shape is the number of awaits per pass of its
forever loop (``_cycles``). It is unknown (``-`` in the report) when the
loop waits in a loop of its own or breaks out, as a stream ``run()`` with
handshake waits does; such a shape never meets a rate goal. A pipelined
shape's rate is ``1 / II``.

The estimate
------------

``proc/shape.py`` ``estimate(nl, model, shape, input_delay)`` costs a lowered
netlist under a :doc:`delay model <delay_model>`:

- **ff**: register bits (``ff_bits``: of a register the optimizer replaced,
  only the bits it kept). Exact against nextpnr on every DES shape.
- **lut4**: bitwise logic grouped into fan-out-free trees per bit, a tree
  of ``L`` leaves costing ``ceil((L - 1) / 3)`` LUT4; every other operator
  at its characterized area; constant-array reads as tables; a register's
  hold mux is the clock enable, not logic (``lut_area``).
- **period_ns**: the worst endpoint of the timing report
  (``proc/timing.py`` ``analyze``). ``input_delay=-inf`` (the search's
  default) leaves pin paths out, as nextpnr does without an input
  constraint; ``None`` takes inputs registered outside.
- **rate**: ``1 / shape.cycles`` when the shape knows its cycles per item.

A ``Shape`` (frozen dataclass) records how a point was built: source
``params``, ``loop_attrs``, the cut ``period_ns``, ``retime``, the
optimizer settings and ``cycles``; ``Shape.options()`` gives the
``RunLowerOptions`` that build it.

Searching by hand
-----------------

``proc/shape_search.py`` is usable outside the lowering, e.g. to sweep source
parameters the lowering cannot change::

   from zuspec.synth.proc.shape_search import Goal, space, search

   shapes = space(params={"rounds_per_cycle": [1, 2, 4, 8]},
                  cycles=lambda s: 17 / dict(s.params)["rounds_per_cycle"])
   res = search(build, shapes, model="ecp5-s6", goal=Goal(period_ns=8.7, rate=1/17))
   print(res.table())

``build(shape)`` elaborates and lowers one shape and returns its netlist
(or ``(netlist, shape_as_built)``); an exception puts the shape in
``res.failed``. ``space`` takes the cartesian product of ``params``,
``loop_attrs``, ``periods`` and ``retime``. ``pareto`` keeps the points no
other point dominates on (LUT4, period, -rate); ``pick`` takes the least
LUT4 meeting the goal (ties: fewer registers, then shorter period), so the
pick is always on the curve. fw-des ``syn/d1_search.py`` does this over its
DES views.

How far to trust it
-------------------

On DES (fw-des ``syn/results-q5.md``), against yosys + nextpnr at ECP5 speed
6 for unroll 1-16 and the pipelines:

- register bits are exact; LUT4 and period rank shapes correctly *within a
  family* (one unroll sweep, or one pipeline at different cuts);
- the period is short by 0-3 logic levels on narrow rolled shapes (S-box
  functions map to LUT4 -> PFUMX -> L6MUX): place-and-route over estimate
  0.98-1.37;
- LUT4 has no term for cone depth, so deep unrolled cones are under-counted
  and shallow pipelined ones over-counted: place-and-route over estimate
  0.65-1.54. Between families the rank can flip.

So: trust a pick within a family; when two candidates from different
families are within 1.5x on LUT4, or the pick's period is within 1.37x of the
goal, place both.

Results on DES
--------------

fw-des ``syn/results-q6.md``: each reference design's goal given to the
search, the pick placed (ECP5 speed 6, median of 3 seeds):

=================  ==========================  ==============  ======================
goal               reference LUT4 / FF / MHz   pick            pick placed
=================  ==========================  ==============  ======================
8.7 ns, 1/17       1033 / 255 / 115.1          rpc1            722 / 131 / 119.5
7.75 ns, 1/cycle   3918 / 2029 / 129           rpc0-pl9-skid   3848 / 2206 / 144.7
=================  ==========================  ==============  ======================

Both picks are at or below their reference on area and period (the
pipeline has 9% more flip-flops).

Tests
-----

``tests/test_proc_shape.py`` (the estimate), ``tests/test_shape_search.py``
(the curve and the pick on a small 4-round loop: the pick is on the curve
and meets the goal) and ``tests/test_run_goal.py`` (the shapes a goal
searches, and the as-written rate). The whole flow is checked on DES by
fw-des ``dfm run -f -j 4 rtl-eq-ao-rpc0-goal-rate``: the picked shape in
lockstep with the reference, and at its rate.
