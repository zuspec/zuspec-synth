Pipelining a run() loop: one item a cycle
=========================================

A stream ``run()`` (get a request, compute, put the response, forever) takes
as many cycles per item as its schedule has edges (:doc:`scheduling`). The
**pipeline** stage of ``run()`` lowering (``proc/pipeline.py``
``pipeline_loops``) instead overlaps items: the loop body is cut into
stages, each with its own registers, and a new item enters every ``II``
cycles while earlier ones move down the stages.

Asking for it: the ``fw_ii`` loop attribute
-------------------------------------------

Put the attribute on the forever loop in the SystemVerilog source::

   task run();
     (* fw_ii = 1 *) forever begin
       req = req_get();
       (* fw_unroll *) for (int i = 0; i < 16; i++) begin
         ...                         // one round
       end
       rsp_put(rsp);
     end
   endtask

``fw_ii = N``
   Initiation interval: a new item may enter every ``N`` cycles. With
   ``N`` > 1 a counter (``<proc>_pl_c``) lets stage 0 accept only on every
   ``N``-th cycle.
``fw_latency = L``
   Optional: the last stage is at least ``L`` (``L`` + 1 stages).

zuspec-fe-sv carries statement attributes into ``annotations``;
``from_core`` copies the ``fw_*`` ones into ``Loop.attrs`` (``P.dump``
shows ``(* fw_ii=1 *)``). Inner fixed-trip loops are always unrolled by the
pipeline pass; ``fw_unroll`` on them is kept as a note, not read.

From outside the source
~~~~~~~~~~~~~~~~~~~~~~~

``RunLowerOptions.loop_attrs`` (fw-hdl-fe-sv ``EmitSV`` parameter
``run_loop_attrs``) sets the same attributes without editing the source::

   0:fw_ii=1,fw_latency=4;0.0:fw_unroll

Entries are ``<path>:<attrs>`` separated by ``;``. A path counts *source*
loops (``while``/``for``/``forever``, through ``if``\ s) in ``run()``:
``0`` is the first top-level loop, ``0.0`` the first loop inside it. Queue
waits are not counted. A value is an integer (``int(v, 0)``) or a string; a
bare key means 1. A path with no loop is an error
(``loop_attrs: no loop '0.5' in run (1 at that level)``). With dfm::

   dfm run -f -D '<emit task>.run_loop_attrs=0:fw_ii=1;0.0:fw_unroll' <emit task>

What can be pipelined
---------------------

The ``fw_ii`` loop must be the last statement of the process and have the
stream shape: a get's wait, straight-line assignments (fixed-trip loops are
unrolled), and a put's wait. Refused with a ``PipelineError``:

- a value carried from one item to the next (a var read before the body
  writes it, and also written);
- awaits, ``if``\ s or nonblocking writes among the ops (a round loop with a
  ``tick`` per round, such as fw-des ``rpc1``, is not this shape);
- a loop of another shape.

Where the stages are cut
------------------------

Each op gets a stage from the SDC scheduler's constraint system
(``sdc.build`` then ``min_regs``, as in :doc:`scheduling`):

- ops that touch the get's vars are pinned to stage 0, those that touch what
  the put's wait reads to the last stage;
- with ``RunLowerOptions.timing_model`` / ``timing_period`` (``EmitSV``
  ``timing_model`` / ``timing_period_ns``) each stage's logic must fit the
  period's budget, and the fewest stages that fit are used
  (``fw_latency``, if given, is a lower bound);
- with no period, only ``fw_latency`` splits the body, and nothing balances
  the stages: ``min_regs`` puts all the logic where it needs the fewest
  register bits. On fw-des ``rpc0`` with ``fw_latency=4`` all 16 rounds land
  in stage 1 and stages 2-4 only delay. **Give a period** for a pipeline
  meant to run fast.

What the pass builds
--------------------

One pass of the rewritten loop is one cycle. Stage ``k`` works on the item
accepted ``k`` cycles earlier (when nothing stalls):

- ``<proc>_pl<k>_<var>``: stage ``k``'s registers, for the vars live into it;
  ``<proc>_pl<k>_v`` its valid bit; ``<proc>_pl_v0`` stage 0's.
- ``<proc>_pl_en``: one global enable. It is low while the last stage holds
  an item and the put is still pending, and then every stage holds (the
  default; see `Stall policies`_ for the others).
- **Get buffer.** A get with no queue (a ready reg and the pins, as fw-hdl
  makes for ``run()``) becomes a 1-deep buffer, ``<proc>_pl_qv`` and
  ``<proc>_pl_q_<in>``: the item is taken into it when ready and valid are
  both high; stage 0 reads the buffer if it is full, else the pins, and raises
  ready again.
- **Observed put data.** A var that a continuous assign reads (put data
  driven as a net) and that the ops write is renamed ``<proc>_pl_w_<x>``
  in the stages and copied to ``x`` in the last stage only, so the port does
  not show a later item while the put waits.
- The loop gets ``attrs["fw_pipelined"] = depth``; ``report=[]`` collects a
  ``Stages`` per loop (``stage`` per op, ``live[k]`` var names per boundary).

Results on DES
--------------

fw-des ``rpc0`` (16 rounds, no ticks) with ``0:fw_ii=1;0.0:fw_unroll`` and
stages cut by ``ecp5-s6`` at 9 ns (view ``rtl-emit-rpc0-pl9``): 15 stages,
2669 cycles for 2652 blocks with no stalls, against the reference model.
ECP5 speed 6 (fw-des ``syn/results-algo.md`` "C1"):

============================ ====== ====== ===== ========= =============
design                       LUT4   FF     RAM   Fmax s6   blocks/cycle
============================ ====== ====== ===== ========= =============
rpc0-pl9                     4889   2010   0     116 MHz   1
ref-po (FIFO in LUT RAM)     3702   2029   32    129 MHz   1
ref-po-ff (FIFO in FFs)      5366   4077   0     143 MHz   1
============================ ====== ====== ===== ========= =============

LUT4+FF is 0.73x the FIFO-free reference pipeline (1.20x ``ref-po``, which
also uses 32 LUT-RAM cells), Fmax 0.81x (0.90x ``ref-po``). The critical
path is stage 0: the get handshake and the buffer-or-pins select feed the
first round, and the delay model does not cost that select. The SV also
carries the whole request through every stage (yosys trims 3698 register
bits to 2010). Skid buffers (next section) lift it to 142 MHz; register
minimisation is the next step.

Stall policies
--------------

Three loop attributes pick how the pipeline meets its get and put, and how
its stages stall. Set them in the source or through ``loop_attrs``, e.g.
``0:fw_ii=1,fw_in=skid,fw_out=skid``.

``fw_in`` (get side, only for a get with no queue)
  ``bypass`` (default): the 1-deep get buffer above; stage 0 reads the
  buffer or the pins. ``skid``: a 2-entry buffer, filled after stage 0 has
  taken from it, so stage 0 reads only a register and ready is a flop. One
  more cycle of latency, the same rate.

``fw_out`` (put side)
  ``queue`` (default): the put's own entry; the enable is low while it is
  pending, so it is combinational from the put's ready. ``skid``: a second
  entry behind it; the enable is that entry's empty flag (a register) and
  ready only steers where the last stage's item goes. Needs the put's flags
  set from constants.

``fw_stall`` (the stages)
  ``global`` (default): one enable for all stages. ``valid``: one per stage,
  ``en_k = !v_{k+1} | en_{k+1}``, so a stage moves into a bubble ahead of it
  and bubbles collapse. ``skid:<k>/<k>...``: as ``valid``, with a second entry
  between stage ``k`` and ``k+1`` at each listed ``k``, so ``en_k`` is a
  register and the enable chain is cut there (``0 <= k <`` the last stage).

``fw_policy=auto`` picks them (and may not be given with any of the three):
skids on both sides where the loop's shape allows, else that side's default,
and one global enable (``pipeline.AUTO_TRIES``). The choice follows the DES
measurements below: at full rate the global enable with skids is both the
fastest and the smallest, since both its control signals are registers.
Per-stage stalls add an enable per stage and an enable ripple through the
stages; they pay only when bubbles are frequent and must collapse, which
the delay model cannot see, so ``auto`` never picks them.

fw-des ``rpc0-pl9`` (15 stages cut at 9 ns), every view 2652 blocks at one a
cycle, latency 17 with skids, no stalls (fw-des ``syn/results-algo.md`` "C2"):

=============================== ====== ====== ========= =========
``fw_in, fw_out, fw_stall``     LUT4   FF     Fmax s6   Fmax s8
=============================== ====== ====== ========= =========
bypass, queue, global           4889   2010   116 MHz   147 MHz
skid, queue, global             4771   2132   110 MHz   146 MHz
skid, skid, global (= auto)     4817   2197   142 MHz   172 MHz
skid, skid, valid               5764   2197    97 MHz   118 MHz
skid, skid, skid:4/9            5165   2441   131 MHz   171 MHz
=============================== ====== ====== ========= =========

With only the input skid, the put's ready still drives the global enable to
every stage, so the critical path moves there. With per-stage stalls the
enable ripples from the last stage to stage 0; skid boundaries cut it, at
the cost of a second register set per cut.

Register minimization
---------------------

Two rewrites keep the stage registers small.

Packed register fields
  ``passes/run_lower.py`` ``project()`` declares each register field it
  creates with only its live bits: a bit whose next value is the constant it
  resets to is dropped, and reads see that constant. The proof is by
  induction (reset = init, next = init). In DES each stage's copy of the
  121-bit request shrinks to the one bit read past stage 1 (the direction).

Permutation folding
  ``proc/permfold.py`` ``fold_permutations`` runs in the pipeliner after
  unrolling, before scheduling. A value built from a chain of constant bit
  permutations, possibly under a select (``dir ? rotr(x) : rotl(x)``), is
  rewritten as a permutation of a snapshot ``<v>__src`` of the chain's
  source; select arms are simplified with the select set to 1 and 0 first.
  Each stage then carries the source and wires out the bits it needs,
  instead of permuting and registering the value again. A folded form is
  dropped once any of its leaves (data or select) is written. In DES this
  folds the key rotations into the subkey selection. ``ZSP_PERMFOLD=0``
  turns it off.

fw-des ``rpc0-pl9-skid`` (fw-des ``syn/results-algo.md`` "C3"):

=============================== ====== ====== ========= =========
step                            LUT4   FF     Fmax s6   Fmax s8
=============================== ====== ====== ========= =========
skids only                      4817   2197   142 MHz   172 MHz
packed fields                   4842   2197   138 MHz   182 MHz
\+ permutation folding           3848   2206   145 MHz   200 MHz
=============================== ====== ====== ========= =========

Packed fields change the SV (3698 to 2197 flop bits), not the netlist: yosys
already removed the constant bits. Folding removes a 2:1 mux per key bit per
stage.

Retiming
--------

A pipeline cut by latency alone (``fw_latency`` without ``fw_period``) can
be unbalanced: in DES with ``fw_latency=4`` all 16 rounds land in stage 1
and the later stages only delay the result. Retiming (Leiserson-Saxe) moves
the stage registers through the logic after lowering, so the stages balance
without the scheduler having to know the period.

What moves
  Only the pipeliner's stage data registers: the variables whose origin is
  ``pipeline: <v> into stage <k>`` (``_PL_REG`` in ``passes/run_lower.py``,
  collected by stage ``pipeline`` into ``LowerRun.pl_regs``) and still in
  the netlist after optimizing. Inputs, outputs, architectural registers,
  valid bits and skid buffers are pinned. A moved register keeps its hold
  enable (the global stall); its reset value is 0, which is sound because
  every stage's data is only observed under its valid bit.

Stage ``retime``
  Runs after ``optimize`` and before ``timing`` when
  ``RunLowerOptions.retime`` is true (off by default). It finds the minimum
  period on ``retime_model`` (default ``ecp5-s6``), then the fewest register
  bits at that period (``retime_budget_s``, default 120 s), and rebuilds the
  netlist. ``LowerRun.retimed`` holds the result. With no free registers it
  does nothing. From fw-hdl-fe-sv, set EmitSV's ``run_retime: true``.

``proc/retime.py``
  - ``min_period(nl, free, delay)``: binary search on the period with a
    one-pass feasibility check on the term DAG (``feasible``); returns a
    ``Result`` (graph, labels, period).
  - ``min_area(res, rounds=60, bounds=True, budget_s=120)``: an LP between
    the least and greatest (``latest``) labelings at the period, solved as
    a min-cost flow (networkx), with path cuts added lazily; ``area``
    gives a labeling's register bits.
  - ``apply(nl, res)``: rebuilds the netlist with the registers moved.
  - ``free_of(nl)``, ``reg_bits(nl)``: helpers for probes.

Limits
  Only the global stall is supported (per-stage enables would need a
  register per enable class). ``min_area`` closes fast at the minimum
  period (DES: one LP round, 1.7 s) but slowly at looser periods (24 ns:
  37 rounds; 30 ns and up do not close in 60 s and fall back to the best
  simple labeling). Moved registers are cut mid mux tree, so they are
  mostly 1-bit.

fw-des ``rpc0-pl-rt`` against the pipeline cut by period (fw-des
``syn/results-algo.md`` "B4b.4"):

=============================== ====== ====== ========= =========
view                            LUT4   FF     Fmax s6   Fmax s8
=============================== ====== ====== ========= =========
balanced, 22 ns cut (pl22)      5711   555    43.1 MHz  54.9 MHz
unbalanced + retime (pl-rt)     6603   2107   56.5 MHz  72.3 MHz
=============================== ====== ====== ========= =========

Retiming beats the scheduler's cut by 31% in Fmax, for 3.8 times the flops.

Tests
-----

- ``tests/test_proc_pipeline.py``: a hand stream loop (``qdesign``) and the
  DES form (``ddesign``: direct get, observed put data) at II 1 and 2,
  latency 0-3; cosim against ``as-written`` with random backpressure, and a
  full-rate check.
- ``tests/test_proc_from_core.py``: attributes from the source and from
  ``loop_attrs``.
- fw-des: ``dfm run -f -j 4 rtl-eq-pl`` (results with random gaps, and
  ``+rate_check`` at full rate).
