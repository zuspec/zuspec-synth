Delay models and timing analysis
================================

The process lowering can estimate, before any vendor tool runs, how long the
logic between two registers takes. Two pieces do this:

* a **delay model** (``zuspec.synth.proc.delay.DelayModel``): per operator
  and size, a delay and an area, plus the register and routing constants of
  the target;
* the **timing analysis** (``zuspec.synth.proc.timing.analyze``): arrival
  times over a lowered netlist with that model, worst endpoint first.

The ``delay`` scheduler (``proc/sched/delay.py``) uses the same analysis to
place clock edges against a period.

Loading a model
---------------

.. code-block:: python

   from zuspec.synth.proc.delay import DelayModel
   from zuspec.synth.proc.timing import analyze

   m = DelayModel.load("ecp5-s6")          # built-in name, or a JSON path
   rep = analyze(netlist, m, period=10000)  # period in the model's units (ps)
   print("\n".join(rep.lines()))
   print(rep.worst.arrival * rep.scale, rep.unit)   # e.g. 9.92 ns

Built-in models:

``ecp5-s6``, ``ecp5-s8``
   ECP5 LFE5U-85F (CABGA381) at speed grade 6 and 8, fitted from measured
   nextpnr runs (below). Speed 6: clk-to-q 525 ps, one routing hop 727 ps,
   one LUT4 236 ps; speed 8: 395 / 555 / 180 ps. Area in LUT4s.
``sky130hd-tt``, ``sky130hs-tt``
   SkyWater 130 nm high-density and high-speed standard cells at the typical
   corner, from yosys/abc mapping, OpenROAD placement and OpenSTA. Clk-to-q
   317 ps (hd) and 207 ps (hs). Area in NAND2 equivalents (``area_ref`` is
   the NAND2's um²); register bits have an area of their own.
``gf180-tt``
   GlobalFoundries gf180mcu 9-track 5 V cells, typical corner (ORFS's
   default stack), same flow; clk-to-q 586 ps, about 1.0-3.9x the delays
   of ``sky130hd-tt``. The library file also has ``ss`` and ``ff`` corners
   (no built-in model).
``ihp-sg13g2-typ``
   IHP SG13G2 130 nm cells at 1.2 V, typical corner, same flow (abc maps
   adders: the platform has no adder map); clk-to-q 174 ps, about
   0.37-1.0x the delays of ``sky130hd-tt``. The library file also has
   ``slow`` and ``fast`` corners (no built-in model).
``nangate45-typical``
   The Nangate 45 nm open cell library, typical corner, same flow; clk-to-q
   89 ps, about 0.13-0.36x the delays of ``sky130hd-tt``.
``asap7-tt``
   The ASAP7 7 nm predictive library, 7.5-track RVT cells, typical corner,
   same flow (its liberty times are in ps; the model is in ns); clk-to-q
   67 ps, about 0.07-0.30x the delays of ``sky130hd-tt``. The library file
   also has ``ss`` and ``ff`` corners (no built-in model).
``aig``
   Logic depth in AND levels (units ``levels``, no wire cost): a
   technology-neutral estimate for targets with no fitted model.
``unit``
   Every operator one level; for tests.

A name that is not built in is looked up, first hit wins, as an existing
file path, as ``<name>.json`` in a directory of ``$ZSP_DELAY_MODEL_PATH``,
then among the models of installed packages (entry-point group
``zuspec.synth.delay_models``). A name can't shadow a built-in.
``zsp-charact list`` shows every model found and where it came from; see
:doc:`characterization` for making and shipping your own.

In the run() lowering, the ``target`` option (default ``ecp5-s6``) names the
model: it costs retiming and a goal's shape search, and the timing report,
unless ``retime_model`` or ``timing_model`` name another.

``DelayModel.with_(wire=..., margin=...)`` returns a copy with scalars
changed. The JSON format is documented in the module docstring of
``proc/delay.py``. Version 2 files (all fields optional; a file without
``format`` is version 1) add:

``target``
   ``{"kind": "fpga"|"asic", "techlib": ..., "corner": ...}``.
``units``, ``area_units``, ``area_ref``
   The delay unit (``ps``), the area unit (``lut4`` or ``nand2``) and the
   area of that unit cell in the library's own units.
``reg``, ``gate``
   Area of one register bit (0 on an FPGA, where it is free in the slice);
   per-fan-in delay and area of a logic gate, for targets without LUTs.
``provenance``
   Tool versions, seeds, tier, date: how the numbers were measured.

The JSON Schema is ``zuspec/synth/charact/schemas/delay-model.json``;
``zsp-charact check <model>`` validates a file against it.

How a path is costed
--------------------

A path is clk-to-q, then one ``wire`` plus the operator's delay per operator,
then ``wire`` plus setup into the end register, plus ``margin``. Arithmetic
(add, sub, compares, shifts, mul) is looked up in the operator tables by
width.

With ``lut_k`` set (4 for ECP5), one-bit logic (and, or, xor, not, select;
small compares and reductions) is costed by its *support*, not by the shape
of its term, because synthesis restructures it: the arrival is that of the
fastest tree of ``lut_k``-input LUTs over the cone's inputs. A cone stops
growing at ``MERGE_MAX`` (16) input bits and restarts at its operands, since
synthesis only restructures about two LUT levels (``lut_k ** 2`` inputs)
deep. Without that cut, a DES round (a 100+ input cone) cost 2-4 LUT levels
where nextpnr placed 12, and the model read up to 68% fast.

Characterization: where the numbers come from
---------------------------------------------

``zsp-charact`` (``python -m zuspec.synth.charact``) measures each operator
on the target library; :doc:`characterization` covers the commands, the
library description files, the ASIC flow and shipping a model of your own.
For ECP5:

.. code-block:: bash

   zsp-charact run --techlib ecp5-85k --corner s6 --seeds 1,2,3,4,5 -j 16 -o out/
   zsp-charact run --techlib ecp5-85k --ops add:8,table:4 --seeds 1 -w /tmp/ch -o /tmp/ch

(``python -m zuspec.synth.proc.charact --speed 6 ...``, the earlier ECP5-only
command, still works and runs the same thing.)

For each operator and size it writes a small SystemVerilog design (operand
registers, the operator, a result register, its bits folded to one pin),
synthesizes it with yosys ``synth_lattice -family ecp5``, places and routes it
with ``nextpnr-ecp5``, and reads the critical path and LUT count. (ASIC
libraries use yosys/abc and OpenSTA instead; see :doc:`characterization`.)
The fit:

* ``clk_to_q``, ``setup``, ``wire``: medians over all runs of nextpnr's
  clock-to-output, setup, and first and last routing hops;
* each operator's points: the operator's part of the path (median over
  seeds), with its LUT4 area, made non-decreasing in size (routing noise
  otherwise makes e.g. a 16-input reduction faster than an 8-input one);
* ``table`` (3-6 input truth tables) and ``xor`` trees up to fan-in 32 are
  measured directly.

About 60 designs x 5 seeds take ~10 s a speed grade at ``-j 16``. Tool
output stays in the work directory (``-w``, default under ``$TMPDIR``); only
the fitted JSON is kept (the built-ins are in ``proc/models/``). In fw-des, the dfm task
``charact-ecp5`` reruns both speeds and reproduces the built-ins exactly.

Accuracy
--------

Back-tested in fw-des (``syn/b1_backtest.py``): the model's worst
register-to-register arrival on the run netlist against nextpnr's
reg-to-reg critical path (median of seeds 1-3) for DES cores of 1 to 8
rounds per cycle. Pin-to-register paths are left out on both sides, as
nextpnr does not time them.

================  ========  ==========  ======  ========  ==========  ======
design            model s6  nextpnr s6  error   model s8  nextpnr s8  error
================  ========  ==========  ======  ========  ==========  ======
rpc1              9.92 ns   8.97 ns     +10.5%  7.57 ns   6.91 ns     +9.6%
rpc1 (optimized)  8.96      8.52        +5.1%   6.83      6.71        +1.8%
rpc1, fix 3c off  9.19      9.13        +0.7%   7.01      7.52        -6.8%
rpc2              14.73     13.24       +11.3%  11.24     10.39       +8.2%
rpc4              23.40     23.54       -0.6%   17.86     17.37       +2.8%
rpc4 (optimized)  19.55     21.97       -11.0%  14.92     17.21       -13.3%
rpc8              39.12     41.06       -4.7%   29.80     30.74       -3.1%
================  ========  ==========  ======  ========  ==========  ======

Mean error +1.6% (speed 6) and -0.1% (speed 8); worst 11.3% and 13.3%.
Expect about ±15%: placement varies by up to 10% between seeds, and the
model does not see fanout or yosys's choice of wide-LUT muxes.

Reading the timing report
-------------------------

The SV emitter can write a timing report next to the SV. In a dfm flow, set
the ``EmitSV`` parameters ``timing_model`` (a model name or JSON path, as for
``DelayModel.load``) and ``timing_period_ns`` (the target clock period; 0
reports arrivals without slack)::

    dfm run -f -D rtl-emit-rpc1.timing_model=ecp5-s6 \
               -D rtl-emit-rpc1.timing_period_ns=8 rtl-emit-rpc1

This writes ``<top>.timing.txt`` and ``<top>.timing.json`` in the task's run
directory, one section per lowered process (``#### fw_des.run``)::

    timing: model ecp5-s6 (clk-to-q 0.525, wire 0.727, setup 0, margin 0 ns), period 8 ns
    timing: worst 7.03 ns into reg run_lr from req_valid, slack +0.97; state 0 of run (- )
    timing: run state 0 (- ): 7.03 ns into run_lr from req_valid, slack +0.97 via req_valid
    ...
    == run state 0: -
         7.03 ns  reg run_lr
         4.38 ns  reg run__state
      critical path:
        in req_valid[1] @0.53
        cone of 16 w1 +1.93 @2.45
        cone of 12 w1 +1.93 @4.38
        lut2 w32 +0.96 @5.34
        ite x2 w32 +0.96 @6.30

- The first line names the model and its constants, so two reports can be
  compared only when it matches.
- The *worst* line is the slowest endpoint of the whole process: the
  register (``reg``) or output (``out``) it ends at, the register or input
  it starts from, the slack against the period, and the FSM state whose
  logic it belongs to, with that state's source line in parentheses.
- One line per FSM state follows: the slowest endpoint when the state
  register holds that state. A state's arrival is never above the full
  design's arrival for the same endpoint: the hardware is the full logic,
  so a state only removes paths. ``via`` lists the source variables the path
  goes through (untraced steps skipped), e.g. ``via run_i -> cd -> sbox``.
- Each ``== <proc> state <n>`` block lists every endpoint of that state,
  slowest first, then its critical path: one step per line, with the step
  (an operator such as ``add``, ``ite``, ``lut2``, or ``cone of N`` for
  one-bit logic costed as a LUT tree over N input bits), its width ``w``,
  the delay it adds and the arrival after it. A step traced to a source
  variable also shows that name and line.

The JSON has the same content per process: ``worst`` and each state's
``endpoints`` carry ``name``, ``kind``, ``arrival``, ``source_path`` and
``path`` (steps with ``op``, ``w``, ``x``, ``delay``, ``arrival``,
``name``, ``src``, ``loc``); ``registers`` lists every endpoint of the full
design with its ``start``.

Source lines appear only when the front end attaches locations to the IR;
the SystemVerilog front end (fw-hdl-fe-sv) does not yet, so state labels
and lines read ``(- )`` on designs it lowers.

In fw-des, ``syn/b2_endpoints.py`` checks the report's worst endpoint against
nextpnr's reg-to-reg critical path for DES cores of 1, 2, 4 and 8 rounds per
cycle: the endpoint (the result register ``run_lr``) is the model's slowest
on all four, with delays within 11%. The start register may differ: the
report keeps only the slowest start per endpoint, and after placement
another control register of the same cone can come out slowest.
