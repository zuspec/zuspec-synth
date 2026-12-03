Netlist optimizer and verifying a pass
======================================

``zuspec.synth.opt.pipeline.optimize(nl, opts=None)`` rewrites a lowered
``proc.lower.Netlist`` in place: it removes register bits that never change
or that nothing observable reads, and merges registers and signals that are
always equal. It runs when the run() lowering is asked to optimize (EmitSV
``run_optimize``; the ``rtl-<design>-opt`` views in fw-des).

Its switches come from the ``LowerOptions`` *opts* when given, else from the
options ``lower()`` made the netlist with (``Netlist.lopts``), else from
``LowerOptions()``; ``opt.pipeline.run_opts(lopts)`` turns them into the
pass context's ``opts`` (with the environment fallbacks ``$ZS_SAT_SOLVER``
and ``$ZSP_PASS_LIMIT``). There are no module-level switches: two netlists
can be optimized with different options in one process.
``proc.lower.optimize(nl, opts)`` is kept as a thin wrapper that calls it.

Passes
------

The passes live in ``opt/passes.py``; import or patch them there
(``zuspec.synth.opt.passes._coi``), not from ``proc.lower``. Each pass rewrites ``nl`` in place and returns ``False`` when it
changed nothing.

``seq_const`` (``_seq_const``)
   A register bit whose next value is, on every path, either itself or its
   reset value never changes: it becomes a constant at its reset value.
``reg_corr`` (``_reg_corr``; option ``reg_corr``)
   Register bits that are always equal (register correspondence): all but
   one are replaced by the one kept, and are then dead.
``coi`` (``_coi``)
   Bit-level cone of influence. A register bit nothing observable depends on
   (outputs, instance inputs, continuous assignments, through any chain of
   registers) is dead and becomes a constant.
``narrow`` (``opt/narrow.py`` ``narrow_ops``; option ``narrow``)
   Operations on fewer bits, from the shared known-bits and interval
   analyses. An add, sub, mul or select whose high result bits are known zero
   works on the low bits and is zero-extended; one on sign copies works on
   the significant bits and is sign-extended; compares use the narrower of
   the unsigned and signed widths. Inside a select arm the selector's bound
   is known (``x < K``, ``K < x``, ``x == K`` gives a constant), so the arm
   narrows further. Add chains fold, ``(x + k1) + k2`` to ``x + (k1 + k2)``
   (also through a zero extension that cannot wrap), and an add or sub whose
   operands have known-zero low bits adds only the high bits. Only strictly
   narrower rewrites are made, so the fixpoint ends.
``narrow_regs`` (``narrow_regs``; option ``narrow``)
   Registers whose high bits never change: the smallest width ``b`` such that
   "every register is below ``2**b``" is inductive (from the reset values,
   with the bounds of the select arms around each next value). The register
   keeps its width; its high slice becomes zero and ``seq_const``/``coi``
   then drop those bits. A register with no live bit left is removed
   (``drop_const_regs``), but a register with some live bits keeps its
   declared width in the SV: its constant bits are written ``0``
   (rpc1's ``run_r <= {x, 120'd0}``, ``run_i <= {1'd0, ...}``) and
   synthesis removes those flops, so they cost no area (A5c.4).
``narrow_tables`` (``narrow_tables``; option ``narrow``)
   A select or compare whose only input is one variable of at most 6 known
   bits, read through wider arithmetic, becomes a constant table on that
   variable (128 cells at most); a 1-bit result with one hit becomes
   ``x == K``. This is Q3 fix 1b as a pass: ``SHIFT_T[16 - (i + 1)]``
   becomes a table on ``i``, and ``i + 1 == 15`` becomes ``i == 14``.
``simplify`` (``opt/simplify.py``; option ``simplify``)
   Word-level rewrites (A2) that the term constructors do not apply, run
   bottom-up to a fixpoint on every term: ``ite_chain`` (a select chain
   with a repeated arm becomes one select, ``ite(a, x, ite(b, x, y))`` ->
   ``ite(a | b, x, y)``), ``ite_lift`` (``ite(c, x + a, x + b)`` ->
   ``x + ite(c, a, b)``, for arithmetic, shifts, compares and and/or/xor),
   ``eq_fold`` (compares through not, xor/add/sub with a constant,
   equally-cut concatenations, a select with one constant arm),
   ``ult_const`` (``x < 2^k`` is "bits from k up are 0"; common zero top
   bits dropped), ``sel_bits`` (``ite(c, x, 0)`` -> ``x & {w{c}}``, and the
   0 / all-ones forms). Only ``ite_chain`` runs by default (``DEFAULT``):
   measured one at a time on the DES corpus (``syn/results-algo.md`` "A2.5",
   fw-des), ``ite_lift`` and ``ult_const`` changed nothing, ``eq_fold`` was
   noise (-16 to +7 LUTs per design) and ``sel_bits`` cost 154 LUTs. Option
   ``simplify_rules`` or ``$ZSP_SIMPLIFY_RULES`` (comma list, or ``all``)
   picks the rules; ``$ZSP_SIMPLIFY=0`` turns the pass off.
``merge_arms`` (``opt/arms.py``; option ``merge_arms``)
   A register's next value is an ``ite`` tree whose leaves are the values it
   may load. Paths to equal leaves merge into one arm under the OR of their
   path conditions, and the register's own value (a hold) becomes the last
   arm: ``ite(load, v, ite(step, f(q), q))``, a load-or-step register with a
   clock enable. A concatenation is merged part by part; trees with more
   than 32 leaves are left alone. Combinational, proved by the pass checker.
   Two condition forms: the OR of path conjunctions, or the tree itself with
   its leaves set to 1/0 (``_cond``, shares the tree's nodes). Before seqcorr
   has run the pass uses the first form, unguarded; after it (the seqcorr
   pass sets ``ctx.state['after_seqcorr']``) it uses ``_cond`` and keeps a
   register's merge only if the whole netlist gets no larger (``dag_size``,
   not counting nodes other logic builds; a final hold mux counts as a clock
   enable). Module flags ``HYBRID`` (False: ``_cond`` everywhere) and
   ``GUARD`` (False: never guard). An inner ``ite`` that another root also
   reads (an output, a wire, another register's next value) is a leaf of the
   merge, kept whole, and a tree that is itself shared is not merged:
   flattening a shared select builds its mux twice (on DES with Q3 fix 3b
   off, ``cd``'s next flattened the round's shift muxes: +135 area LUT4).
   Module flag ``SHARE`` (``$ZSP_MERGE_SHARE=0``: merge through them).
   Node counts do not predict LUTs; judge on area-mapped LUT4
   (``syn/results-algo.md`` "A2.3" in fw-des).
``hold_unread`` (``opt/arms.py``; option ``hold_unread``)
   A register holds where its next value is never read: for each FSM,
   ``read_states`` gives the states in which some other logic reads the
   register (by cofactoring each reader on the state register, then a
   liveness pass over the state graph); in a cycle whose next state is not
   one of them, ``next := ite(state.next in dead codes, q, next)``. Registers
   named in ``nl.ports`` (port endpoints, such as a queue's data) count as
   read in every state, since the netlist does not show their readers. FSMs
   that cannot be cofactored are left alone. ``ctx.state['held_regs']``
   counts the registers held. This is Q3 fix 3c as a pass: with fix 3c off,
   ``hold_unread`` then ``merge_arms`` make DES's ``cd`` load-or-step again.
   It changes register values outside the states that read them, so it is
   not combinationally equal; see "Checking in observe windows" below.
``specialize`` (``opt/specialize.py``; option ``specialize``)
   Specialization on FSM state (A4). Inside state *s* the state register is
   a constant, so a term that reads it is rebuilt per value (Shannon
   expansion) and merged back: ``t -> ite(q == 0, t[q:=0], ... t[q:=last])``.
   The expansion is exact (every value has an arm), so it needs no
   reachability. Candidates are registers of at most ``MAX_W`` (3) bits that
   some term compares with a constant or slices, and 1-bit registers. A
   term is expanded only if its own cone shrinks, a register only if the
   netlist's DAG does. Runs once, before the fixpoint (``merge_arms`` and
   ``simplify`` could undo it). Off by default: on DES the FSM state has
   two or three reads left after Q3 and A5a, and the emitted SV did not
   change on any of the seven measured designs (``syn/results-algo.md``
   "A4", fw-des). ``$ZSP_SPECIALIZE=1`` (or option ``specialize``) turns it on.
``bdd`` (``opt/bdd.py``; option ``bdd``)
   Bounded BDDs on 1-bit logic (A4). Each and/or/xor/not/ite term over
   1-bit leaves (any other 1-bit term) gets a reduced ordered BDD, with at
   most ``NODE_BUDGET`` (2000) new nodes per term, ``MAX_SUPPORT`` (16)
   leaves and ``TOTAL_BUDGET`` (200k) nodes per run; a term over budget is
   left alone. A term whose BDD is a constant becomes that constant; terms
   with the same BDD share the smallest one (a leaf if one matches), and a
   term equal to the complement of another becomes its ``not``. The map is
   applied only if the netlist's DAG shrinks: unguarded, a 2-node growth on
   DES with Q3 fix 2 off stopped ``provenance`` from firing (+64 FF, +73
   area LUT4). Runs once, after ``specialize``. Off by default: area LUT4
   on DES rpc4 -29, rpc8 +79, others equal. ``$ZSP_BDD=1`` (or option
   ``bdd``) turns it on.
``seqcorr`` (``proc.seqcorr``; option ``seqcorr``)
   Sequential correspondence over the bit-blasted netlist: flops (or all
   nodes) equal on every reachable state are merged. SAT through
   ``solve.cnf`` (:doc:`solving`).
``protocol_fold`` (``opt/protocol.py``)
   Protocol invariants (A5b). ``candidates`` proposes facts from the port
   table (``nl.ports``) and the FSM table, keeps the ones a random
   simulation does not break: a get's wait flag only in its wait state
   (``w -> st in {1}``), a pin get's queue never valid (``qv == 0``), no
   wait while a put item is queued (``!(w & pv)``). ``prove`` proves them
   inductive together (Houdini: drop any that fails at reset or in a step,
   repeat) on seqcorr's AIG with pysat. ``fold`` then replaces each mux
   whose select is constant under the invariants and the selects of the
   muxes above it. This is path-sensitive, so a shared term can be copied
   once per path: the pass first folds on a dry run, and only if that
   leaves some register read by nothing but itself does it fold, and only
   the terms that read such a register; ``coi`` then removes it. With Q3
   fix 2 off this removes rpc1's 121-bit get queue (``run_req_qd``).
   ``$ZSP_PROTOCOL=0`` turns it off.
``provenance`` (``opt/state.py``)
   State provenance (A5c). A put's data register ``qd`` loaded as
   ``ite(L, E, qd)`` (per word, or per bit with one ``L``) while its valid
   flag ``qv`` is set by the same load often holds a copy of a function
   ``E`` of registers that do not change while ``qv`` is high. The pass
   proves ``qv -> qd == E`` inductive together with the protocol
   invariants (and small implications between 1-bit registers ``E``
   reads), then makes the put's data wire, which the port shows only while
   ``qv`` is high, read ``E``; ``qd`` is left read only by itself and
   ``coi`` drops it. With Q3 fix 2 off this removes rpc1's 64-bit put
   register (``run_rsp_qd``). ``E`` is a copy of logic that also feeds the
   state, so the area saved is less than the flops (rpc1-no2-opt: 131 FF
   as with the hand fix, +141 LUT4). Option ``provenance`` (default on);
   ``$ZSP_PROVENANCE=0`` turns it off.
``obsmerge`` (``proc.obsmerge``; option ``obsmerge``)
   Observability merging: signals that differ only where no output can see
   the difference are merged. Up to four rounds.

``$ZSP_NARROW=0`` turns the three narrowing passes off for a whole run (to
measure what they do). ``$ZSP_MERGE_ARMS=0`` and ``$ZSP_HOLD_UNREAD=0``
do the same for ``merge_arms`` and ``hold_unread``; ``$ZSP_MERGE_SHARE=0``
lets ``merge_arms`` flatten shared selects (the behavior before A2.3).

Order: ``hold_unread`` once, first, while the state code is still the FSM's
(``reg_corr`` and ``seqcorr`` blur it); then ``specialize`` and ``bdd``
once (both off by default); then ``seq_const``, ``reg_corr``,
``narrow``, ``narrow_regs``, ``narrow_tables``, ``simplify``, ``merge_arms``, ``coi`` to a
fixpoint; then
``seqcorr`` and the fixpoint again; then ``protocol_fold`` and the
fixpoint; then ``provenance`` and the fixpoint; then ``obsmerge`` rounds, each followed
by the fixpoint. ``seqcorr`` and ``obsmerge`` are skipped on a netlist with
memories. Each pass adds lines to ``nl.report``, which ends up in the header
of the emitted SV.

Register minimization on pipelines (live-bit register fields, permutation
folding) happens outside these passes, in ``project()`` and the pipeliner;
see ``pipelining.rst`` "Register minimization".

Sharing
-------

Operators used under mutually exclusive conditions are shared on the
process IR, before lowering, not by a netlist pass:

* ``proc.shiftshare.share_shifts(design, report)`` gives the exclusive
  variable shifts at the leaves of one ``If`` tree a single shifter, with
  the operands muxed in.
* fw-hdl's front end (``fw.hdl.fe.elab.flow.lower_design``, option
  ``share_calls``) lowers each called function once, with muxed arguments,
  instead of once per call site.

Both are opt-in, and the run() lowering does not call them. Add, sub and
compare are never shared: on ECP5 an n-bit add is about n LUT4 on the
carry chain, and muxing two n-bit operands costs 2n. Only variable shifts,
constant tables and multipliers of 32 bits or more (narrower ones go to
DSPs) are worth sharing.

There is no netlist sharing pass. After lowering, results are bit-sliced
and ``ite`` selects are folded into ``and`` terms, so exclusivity can no
longer be seen as arms of one select: with sharing off, a survey of
fw-picorv32's netlist finds 0 of its 7 exclusive shifts. A survey
(fw-des ``rundir/d2_survey.py``, ECP5 area model; fw-des
``syn/results-algo.md`` "D2.1") found what a netlist pass could still save:

=================================  ==========  ===============  ===========
design                             LUT4 model  exclusive pairs  saving
=================================  ==========  ===============  ===========
DES rpc1/2/4/8, raw and optimized  723-5286    0                0
fw-picorv32, calls+shifts shared   5061        2                10 (0.2%)
fw-picorv32, sharing off           6441        3                17 (0.3%)
=================================  ==========  ===============  ===========

DES has nothing to share: its S-boxes are select trees that are all live
every cycle, and its word operators are counters and state compares. On
fw-picorv32 the process-level sharing already saves 1380 of 6441 LUT4
(21%); shift sharing alone saves 7%.

Stages and the budget
---------------------

The run() lowering (``passes.run_lower``) is a list of named stages,
``STAGES``: ``task_design`` (the task as a process design), ``schedule``
(the engine), ``lower`` (the netlist), ``optimize`` (this optimizer) and
``project`` (the netlist back to the component). ``RunLowerOptions``
picks which run: ``optimize`` runs only when ``optimize`` is set (on by
default, with ``optimize_budget_s`` 180); ``stages(opts)`` lists them. ``RunLowerOptions.check(name, run)``
is called after each stage with the ``LowerRun`` (``td``, ``design``,
``nl``): the place for a check between stages (``proc.equiv``,
``proc.facts.check_facts``) or a test's probe.

``LowerOptions.opt_budget_s`` (``RunLowerOptions.optimize_budget_s``) gives
``optimize`` a time budget in seconds (``proc.budget``). The passes check it
before each fixpoint round and each SAT call of ``seqcorr`` and
``obsmerge``; past it, ``optimize`` stops and keeps the netlist of the last
pass that finished, which is correct (a pass rewrites ``nl`` only once it
has its whole result). The report says ``optimize: budget <N>s reached in
<pass>``. Under a budget, each dv-solve SAT call (``solve.cnf``) runs in a
forked child that is killed at the deadline (``<pass>`` is then ``sat``);
one rpc0 seqcorr call of fw-des runs for minutes. A pysat call is not
interrupted, so with ``ZS_SAT_SOLVER=pysat`` a run can overshoot by one
call.

The front end's ``EmitSV`` task takes the budget as
``run_optimize_budget_s`` (seconds; 0 = no limit).

Retiming induction variables
----------------------------

Stage ``retime_iv`` (``proc/retime_iv.py``; option
``RunLowerOptions.retime_iv``, EmitSV ``run_retime_iv``) runs on the
process design right after ``task_design``. It moves assignments to
private registers (no port, continuous assignment, observed term or
instance reads them) across a wait, in two forms:

- **Step ahead of the wait.** In a waiting loop ``...; await; tail; i = i +
  k``, when the tail neither reads nor writes ``i`` and has no
  ``break``/``continue``, the step moves ahead of the wait. The register
  then holds the next index across the edge and the adder leaves the path
  that starts at it (Q3 hand fix 1a, ``from_core._step_ahead``).
- **Start ahead of the loop before.** ``wait-loop; ...; i = c; loop {...}``:
  a constant assignment to a register that the next waiting loop updates
  (its index, or a narrow shadow of it from fix 3b) moves ahead of the
  waiting loop before it, when nothing between touches it. The first pass
  then reads the flop rather than a mux of the constant and the flop (Q3
  hand fix 3a, ``from_core._hoist_inits``; the hand fix takes only the
  index).

In both, assignments right after a moved one that read only moved values
move with it. Each move is checked in ``tests/test_proc_retime_iv.py``
with ``proc.equiv.check_bounded`` (outputs from reset; register
correspondence does not hold after retiming).

On fw-des: with fix 3a off and ``retime_iv`` on, the emitted SV is byte
for byte that of the fixes (rpc1, rpc2, rpc4, rpc8; with the optimizer on,
rpc1 QoR 852 LUT4 / 131 FF / 111.4 / 144.8 MHz, as rpc1). Fix 1a changes
nothing on DES: its round loop is lowered by ``_segmented``, which places
the step itself. With the fixes on the pass moves nothing. On by default
since fw-des G1, which retired the hand fixes 1a, 1b, 3a and 3c:
``RunLowerOptions.q3_fix`` defaults to ``from_core.Q3_FIXES_DEFAULT``
(``{"2", "3b"}``) and EmitSV ``run_q3_fix_on`` turns a retired fix back on
(``syn/results-algo.md`` "B4a", "G1", fw-des).

Sweeping: how seqcorr proves, and its budgets
---------------------------------------------

``seqcorr`` (``proc.seqcorr.correspond``) sweeps the AIG: random
simulation from reset proposes classes of nodes that look equal, then SAT
proves them by induction (base case, then the inductive step, repeated
until no candidate is refuted). A counterexample refines the classes and
the batch is asked again.

By default each proof is split by pair (``prove="pair"``): the candidate
pairs are taken in node order, a batch at a time, and each query holds only
the cones of its batch. A query not decided within its limit is split in
two; a single pair not decided is dropped, which is sound (the two nodes are
just not merged). ``prove="single"`` asks one query per fixpoint round
with every pair in one miter; it does not finish on rpc0.

Knobs, as ``correspond`` arguments or, for a whole run, environment
variables:

=========================  =============  =========================================
Environment                Default        What it does
=========================  =============  =========================================
``ZS_SAT_SOLVER``          ``pysat`` if   SAT backend of ``seqcorr`` and
                           installed,     ``obsmerge`` (``pysat``: CaDiCaL,
                           else           incremental; see :doc:`solving`).
                           ``dv-solve``
``ZS_SEQCORR_PROVE``       ``pair``       ``pair`` or ``single`` (above).
``ZS_SEQCORR_BATCH``       64             Most pairs in one query.
``ZS_SEQCORR_PAIR_S``      10             Seconds per query, dv-solve only (the
                                          call runs in a child that is killed);
                                          0: no limit.
``ZS_SEQCORR_PAIR_CONF``   20000          Conflicts per query, pysat only
                                          (``solve_limited``; a pysat call can't
                                          be stopped on time); 0: no limit.
``ZS_SEQCORR_QUERY_S``     0.03 pysat,    Target seconds per query: the batch
                           0 dv-solve     halves when a query takes over twice
                                          this, doubles (up to ``BATCH``) under
                                          half. 0: fixed batch.
``ZS_SEQCORR_LOG``         unset          ``1``: stage times and counts to stderr.
=========================  =============  =========================================

The adaptive batch is off on dv-solve because each dv-solve call rebuilds
the whole problem, so many small queries cost more than a few large ones.
The optimizer's ``opt_budget_s`` (above) still applies on top: it is checked
before each query.

On fw-des rpc0 (16 DES rounds in one cycle, ~47k clauses), the optimizer
finishes in 55-77 s on pysat and 411 s on dv-solve, with the same netlist size
(rpc4: 3999 -> 3461 AIG nodes, 3.9 s on pysat). Until dv-solve solves
incrementally, use ``ZS_SAT_SOLVER=pysat`` for large designs.

Verifying a pass
----------------

With verification on, every pass is run through
``proc.equiv.run_checked(nl, name, fn, bounded=...)``: a copy of the netlist
is taken before the pass, and the pass's output is checked equivalent to it.
A pass that changed nothing is not checked.

Turning it on (any one):

* ``with equiv.verify_passes(): ...`` (context manager; in tests);
* ``LowerOptions.verify_passes = True`` (EmitSV / ``RunLowerOptions``);
* ``ZSP_VERIFY_PASSES=1`` in the environment (a whole run, e.g. a test
  suite or a dfm flow).

It is slow, for debugging and tests: zuspec-synth's ``tests/test_proc_*.py``
take 95 s with it, 63 s without.

Two checks:

``check_netlists(before, after)`` (combinational passes: ``seq_const``, ``reg_corr``, ``coi``)
   One step: with the same register values and inputs, both netlists give
   the same outputs, continuous assignments, instance connections and next
   values of the registers kept. Registers the pass replaced (the new
   entries of ``nl.subst``) are proved by one induction step on *before*:
   if the substitutions hold now, they hold in the next cycle (and at
   reset).
``check_bounded(before, after, k=8)`` (``seqcorr``, ``obsmerge``)
   Their rewrites hold only on reachable states, so the one-step check does
   not apply. The product machine is unrolled from reset, and outputs are
   compared for ``k`` cycles (``equiv.VERIFY_K`` = 8) whatever the inputs.
   One solver check per cycle; a cycle proven equal becomes a fact for the
   next. ``EquivResult.cycles`` is the depth proven: ``k`` when equal, less
   when the budget ran out (status ``unknown``). "equal" here means "equal
   for ``k`` cycles".

Each check has a budget of ``equiv.VERIFY_TIMEOUT_S`` (300 s). The outcome is
an ``EquivResult``: ``status`` ``equal`` / ``differ`` / ``unknown``, and for
``differ`` the ``points`` that differ (``output o``, ``reg r[hi:lo]``,
``subst q``) and a ``counterexample`` (free input to value).

* ``differ`` raises ``PassCheckError`` (``pass_name``, ``result``).
* Every outcome is reported as a ``verify <pass>: ...`` line in
  ``nl.report`` (bounded checks add ``[n/8 cycles from reset]``). These lines
  carry no time, so the emitted SV stays deterministic.
* Times are in ``equiv.CHECK_LOG``: a list of ``(pass name, EquivResult)``,
  ``EquivResult.seconds``.

``check_equiv(before, after)`` and ``check_terms`` can also be called
directly, on two netlists or two Terms.

Checking in observe windows
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A pass that changes values nobody reads (``hold_unread``) is not equal
cycle by cycle, only where an output is looked at. Such a pass sets
``Pass(..., bounded="observe")``; ``_run_checked`` then calls
``check_bounded(before, after, observe=True)``:

* ``_windows(nl)`` maps each output or wire with an ``observe`` fact to its
  window: the AND, over the fact's processes that have an FSM, of "this
  process is in a state that observes it". Such a signal is compared only
  in its window.
* Other wires are compared only if they feed a memory or a port endpoint;
  registers named in ``nl.ports`` are compared every cycle.
* The result is "equal for *k* cycles from reset" (default 8), with the note
  "outputs compared in their observe windows" in ``nl.report``.

A pass wrongly marked ``"observe"`` can hide a change outside a window that
a reader outside the netlist sees; only use it for passes whose change is
confined to cycles nothing reads.

Tables kept valid
~~~~~~~~~~~~~~~~~

Besides its signals, a ``Netlist`` carries tables that name them: the FSM
table (``fsms``, each ``Fsm.state_reg``), the port endpoints (``ports``,
``Endpoint.vars`` role -> signal) and the front end's facts (``facts``).
After every pass that changed the netlist, ``equiv.run_checked`` updates them,
whether or not verification is on:

* ``Netlist.prune_tables()``: a state register or endpoint var the pass
  removed is remapped to the signal that replaced it (its ``nl.subst`` entry,
  when that is a plain live var), else dropped (``state_reg`` becomes
  ``None``; the role is removed from ``vars``).
* ``Netlist.prune_facts()``: a fact whose key was replaced, merged or removed
  is dropped (the fw-hdl note ``docs/design/opt-ir.md`` §5.1: the default is
  drop).

``optimize()`` prunes the tables once more at its end, after dropping the
registers left constant. With verification on, ``Netlist.check_tables()``
(a list of the entries naming something not in the netlist) must then be
empty, else ``equiv.TableCheckError`` (``pass_name``, ``bad``) is raised.
``tests/test_proc_facts.py`` (``test_optimize_keeps_tables_valid``,
``test_prune_tables_remaps_or_drops_a_state_register``) covers both.

A new pass
~~~~~~~~~~

* Register it as a ``Pass`` in ``opt.pipeline.default_manager()`` and name
  it in a pipeline (see "Pass manager" below); the manager calls it through
  ``run_checked``. Return ``False`` when it changed nothing.
* Its unit tests run it under ``verify_passes()`` (see AGENTS.md), and one
  test plants a bug in its output and expects ``PassCheckError``.
  ``tests/test_proc_equiv.py`` does this for today's passes
  (``test_optimize_verified``, ``test_seqcorr_verified``,
  ``test_wrong_pass_caught``, ``test_wrong_merge_caught``).

On DES
~~~~~~

fw-des ``rundir/a0a_verify.py <design>`` runs the EmitSV lowering with
``run_optimize`` under ``verify_passes()``; results in fw-des
``syn/results-algo.md`` ("A0a"):

=========  ========  ======  =========  ==================  =================
design     pass      points  check (s)  result              optimize, checked
=========  ========  ======  =========  ==================  =================
rpc1       coi       15      0.01       equal               4.0 s
rpc1       seqcorr   32      3.0        equal, 8/8 cycles
rpc4       coi       15      0.06       equal               62 s
rpc4       seqcorr   40      58.7       equal, 8/8 cycles
=========  ========  ======  =========  ==================  =================

A planted bug (the top bit of rpc1's widest register's next value flipped
after ``coi``) is caught by the ``coi`` check in 0.01 s.

Fuzzing the lowering
--------------------

``tests/gen/terms.py`` makes random term graphs (every operator and width)
and ``tests/gen/procs.py`` random small processes (``gen_proc(rng,
pins=..., queue=..., des=...)``): assignments, branches, ticks, waits on
pins, loops with and without waits, break/continue, pin reads and writes,
ready/valid gets and puts, and a queue between two processes. With
``des=True`` it also makes what DES does: a 16-trip loop, constant-table
(S-box) reads and a 56-bit key register rotated in 28-bit halves.
``features_of(design)`` lists the features a design uses, from the IR.

``tests/test_fuzz_procs.py`` lowers each design every way and compares it
with the as-written lowering:

* ``test_optimized_matches_as_written`` (cycle-exact): optimize under
  ``verify_passes()``, ``check_bounded`` for 8 cycles, and both netlists
  simulated side by side on random inputs (iverilog).
* ``test_schedules_match_as_written`` (``pins=False``): every scheduler,
  optimize on and off, puts the same data on each output port.

Each seed runs with ``des`` off and on. The number of seeds comes from
``ZS_FUZZ_SEEDS`` (default 20, ~2 s a seed per test)::

    ZS_FUZZ_SEEDS=200 python -m pytest tests/test_fuzz_procs.py -q

For a long run, fw-des ``rundir/a0b4_sweep.py <lo> <hi> [des]`` runs both
tests on a seed range and prints a ``PASS``/``FAIL`` line per seed and test;
run several ranges as parallel processes (8 shards of 25 seeds take
~5 min, ~8 min with ``des``).

A failing seed is a regression: shrink it if needed (fw-des
``rundir/a0b_shrink.py`` deletes statements while a failure holds), fix
the bug, and add the seed to its test's ``_cases(...)`` list (the first
list for ``des`` off, the second for ``des`` on).

Debugging a pass
----------------

Each switch is a ``LowerOptions`` field and an environment variable (the
variable is for runs you cannot change, such as a dfm flow):

``verify_passes`` / ``$ZSP_VERIFY_PASSES=1``
   Check each pass's output against its input as it runs (see above). A
   wrong pass raises ``PassCheckError`` naming it. Slow: for debugging.
``pass_limit`` / ``$ZSP_PASS_LIMIT=N``
   Run only the first *N* pass applications of each ``optimize()`` call,
   then stop with the netlist as it is. ``N=0`` runs no pass.
``pass_log`` / ``$ZSP_PASS_LOG=<file>``
   Append one JSON line per pass application. fw-des EmitSV with
   ``run_optimize`` writes ``rundir/<task>/opt-passes.jsonl``. Fields:
   ``n`` (application, from 1), ``design``, ``name``, ``seconds``,
   ``changed``, ``nodes_before`` / ``nodes_after``, ``reg_bits_before`` /
   ``reg_bits_after``.

To find the pass that breaks a design without checking every pass,
``equiv.first_bad_pass(make, opts, k)`` binary-searches the pass limit:
``make()`` returns a fresh lowered netlist; each prefix is compared with it
by ``check_bounded`` for *k* cycles from reset. It returns a ``BadPass``
(``n``, ``name``, the log ``record``, the ``result`` with its
counterexample, and the limits ``tried``), or None when the fully optimized
netlist is equal. ``tests/test_proc_equiv.py``
(``test_bisection_names_a_seeded_bad_pass``) plants a bug in ``coi``. On
fw-des::

    python syn/qor_table.py --bisect rpc1 [--k 8] [--budget 60]

checks each process netlist of the design and exits 1 when a pass breaks
one (rpc1: none, ~6 s; with a bad ``coi`` seeded it names pass 6 in 6
runs).

Which passes do the work on DES (``opt-passes.jsonl``, fw-des
``syn/results-algo.md`` "A0c"): 11 applications on each of rpc1-opt and
rpc4-opt; only ``coi`` (4 nodes) and ``seqcorr`` change anything, and
``seqcorr`` takes nearly all the time (rpc1: 1461 -> 1415 nodes, 0.86 s of
0.91 s; rpc4: 4003 -> 3461 nodes, 2.7 s of 2.9 s). No pass removes a
register bit.

Pass manager
------------

``optimize()`` runs ``opt.pipeline.run_default(nl, opts)``: a
``opt.manager.PassManager`` (a registry of passes and named conditions) runs a
pipeline written as data. The pipeline is a sequence of steps:

* a pass name (``"coi"``);
* ``Fixpoint(steps, limit=64)``: run *steps* until no pass in them changes
  the netlist (checks the optimizer budget each round);
* ``When(cond, steps)``: run *steps* when the condition *cond* holds;
* ``Repeat(steps, times, until=None)``: at most *times* rounds, stopping
  early once condition *until* holds;
* ``Note(cond, text)``: add *text* to ``nl.report`` when *cond* holds.

Conditions are named functions ``(nl, ctx) -> bool`` given to the manager
(today: ``seqcorr``, ``obsmerge``, ``no_merges``, ``mems_block_sat``).
``opt.pipeline.DEFAULT_PIPELINE`` is today's order::

    BASIC = Fixpoint(("seq_const", "reg_corr", "narrow", "narrow_regs",
                      "narrow_tables", "coi"))
    DEFAULT_PIPELINE = (
        BASIC,
        Note("mems_block_sat", "seqcorr/obsmerge skipped: ..."),
        When("seqcorr", ("drop_const_regs", "seqcorr", BASIC)),
        When("obsmerge", (Repeat(("drop_const_regs", "obsmerge", BASIC),
                                 times=4, until="no_merges"),)),
    )

``PIPELINES`` maps an optimization level to a pipeline (0: nothing,
1: the default). ``Context`` carries ``opts`` (the optimizer's switches),
``state`` (a scratch dict passes can leave results in) and ``analyses``.

Writing a pass
~~~~~~~~~~~~~~

``Pass(name, fn, bounded=False, enabled=None, pre=None, post=None,
preserves=())``:

* ``fn(nl, ctx)`` rewrites ``nl`` in place and returns ``False`` when it
  changed nothing (the per-pass check is then skipped, and a ``Fixpoint``
  reads it as "no change").
* ``enabled(nl, ctx)`` False skips the pass (not counted by the pass limit
  or logged). ``pre``/``post`` run just before/after it, outside the count
  and the check; ``post`` gets ``fn``'s result.
* ``bounded=True``: the debug check compares by bounded simulation from
  reset rather than induction (passes that rely on reachable states).
* ``preserves``: names of the analyses still valid after the pass changed
  the netlist; all others are dropped (see below). Leave it empty unless the
  pass provably keeps every term's facts.

Every pass application goes through ``equiv.run_checked`` (checked under
``verify_passes()``, counted by ``ZSP_PASS_LIMIT``, logged to
``ZSP_PASS_LOG``). ``tests/test_opt_manager.py`` has small examples.

Analyses
--------

``opt.analysis`` gives facts about any ``Term`` of a netlist, shared by all
passes through ``ctx.analyses`` (an ``AnalysisManager``; ``run()`` makes one
when the context has none):

``known_bits``
   ``get(t) -> (k, v)``: bit *i* of *t* is known to be ``v``'s bit *i* where
   ``k``'s bit *i* is 1.
``intervals``
   ``get(t) -> (lo, hi)``: unsigned bounds of *t*.
``union``
   ``get(t) -> ((k, v), (lo, hi))``: both, each refined by the other at
   every node (tighter than the two apart).
``bit_count``
   ``get(t) -> int``: the bits *t* needs (``hi`` and known zeros at the top);
   from ``union``.

Each is computed bottom-up on first use (iteratively, no recursion limit)
and cached per hash-consed ``Term``. The transfer functions are the pure
``kb_transfer`` / ``iv_transfer`` (every term op; memory reads and writes
are unknown). A register variable starts from its seed, else unknown.

Seeds come from the netlist's facts (``nl.facts``; fw-hdl ``docs/design/opt-ir.md``):
``range`` facts (lo, hi, step; a power-of-two step also fixes the low bits)
and ``codes`` facts (the bits all codes share, and their min/max), for facts
whose status is ``assumed`` or ``proved`` (``AnalysisManager(nl, trust=...)``
to change that). Two facts on one register are both applied.

Invalidation: after a pass changes the netlist the manager calls
``ctx.analyses.invalidate(pass.preserves)``, which re-reads the facts and
drops every cached analysis not named (``bit_count`` goes with ``union``).
``invalidations`` counts the calls. The narrowing passes (``opt/narrow.py``)
are their first users; the word-level passes will be next.

Soundness tests (``tests/test_opt_analyses.py``):

* hand cases for each transfer and for fact seeds;
* random terms (``tests/gen/terms.py``) evaluated on random inputs (half of
  the seeds give inputs a random range fact): no value contradicts its
  facts. ``ZS_ANALYSIS_SEEDS`` (default 150; 10000 for a long run);
* random processes (``tests/gen/procs.py``), lowered both ways and optimized,
  simulated from reset for 24 cycles: every subterm's value lies inside
  ``union``'s facts. ``ZS_ANALYSIS_PROC_SEEDS`` (default 12; 300 long);
* after every pass of the default pipeline, the incremental analyses equal
  a fresh ``AnalysisManager``'s.

The default run takes ~2 s; the long run (10000 and 300 seeds) ~130 s.

On DES (fw-des ``syn/analysis_time.py --design <d> [--opt] [--budget s]``,
``syn/results-algo.md`` "A1"): every term of rpc1 (1485) in 0.002 s, of rpc0
(10277) in 0.02 s. rpc1's round index ``run_i`` (5 bits, range fact
``(0, 16, 1)``) gets ``(0, 16)``, 5 bits: the register holds the loop's exit
value 16, and the in-loop ``[0, 15]`` needs path-sensitive (context)
narrowing, which these analyses do not do.
