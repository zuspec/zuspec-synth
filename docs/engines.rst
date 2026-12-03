Engines: choosing how a run() is built
======================================

An *engine* turns a process (a component's ``run()`` task, or a per-cycle
step block) into RTL. There is one name space for every engine
(fw-hdl ``docs/design/process-synthesis.md``, S9), with two kinds:

``local``
   A ``Scheduler`` registered in ``zuspec.synth.proc.sched``. It places the
   untimed code of the process in cycles; the run() lowering
   (``passes.run_lower``) then builds the netlist, and the optimizer
   (:doc:`optimizer`) runs on it. Local engines: ``as-written`` (the
   default: cycles exactly where the source puts ``tick``/awaits),
   ``random`` (edges at random legal points; a soundness harness) and
   ``delay`` (edges where a delay model says the logic breaks the period).
``block``
   A ``zuspec.ir.core.engine.Engine`` found through the entry-point group
   ``zuspec.engines``. It builds the RTL of a whole block itself, in place
   of the lowering. Today the one block engine is ``xls``, registered by
   zuspec-be-xls.

No block engine's types are seen outside its own package: to zuspec-synth
and the front end, ``xls`` is only a name until its adapter runs it.

The catalogue
-------------

``zuspec.synth.proc.sched``:

``catalog()``
   Every engine, ``name -> kind`` (``LOCAL`` or ``BLOCK``). A local name
   wins over a block engine of the same name. Block entry points are only
   loaded when the catalogue or a block name is asked for, so the
   ``as-written`` path never imports them.
``resolve(spec)``
   Finds the engine a spec names and returns a ``Choice(name, kind, opts,
   factory)``; ``Choice.engine()`` makes it. An unknown name raises
   ``ValueError`` listing the catalogue as ``name (kind)``.
``parse_spec(spec)``
   The spec syntax: ``name``, ``name:<seed>`` (a bare value is the
   ``seed`` option) or ``name:k=v,k=v``. For example ``random:3``.

With XLS installed (its ``opt_main`` and ``codegen_main`` on ``PATH`` or in
``$XLS_BIN``) the catalogue is::

   {'as-written': 'local', 'delay': 'local', 'random': 'local', 'xls': 'block'}

The run() lowering (``RunLowerOptions.engine``; stage ``_st_schedule``)
accepts local engines only. Given a block engine it raises
``BlockEngineError`` (a ``ValueError``): the front end must run block
engines itself, as below.

Choosing an engine from a flow
------------------------------

The fw-hdl-fe-sv ``EmitSV`` task has two parameters.

``run_engine`` (default ``as-written``)
   The local engine every lowered ``run()`` is scheduled with, as a spec.
   ``EmitSV`` resolves it up front; a block engine name is refused
   ("run_engine: 'xls' is a block engine; EmitSV runs only local engines").
   ``as-written`` is byte-identical to leaving the parameter out.
``block_engines`` (``"comp=engine;comp=engine"``)
   Components whose block a block engine builds. For each one, fe-sv
   ``emit.py`` ``_build_blocks`` asks the engine ``accepts`` and then
   ``build`` (module ``<module>_<engine>``, output in ``out/<module>_<engine>/``),
   with per-engine codegen options from ``_BLOCK_ENGINE_OPTS`` merged under
   the spec's own options. For ``xls`` these set the streaming port
   suffixes to ``_data``/``_valid``/``_ready``, so the built module's pins
   match the emitted ones. ``_splice_blocks`` then replaces the body of the
   generated ``<module>.sv`` with one instance of the built module, connected
   by ``.*``, and adds the built file to ``files.f`` before it.

From Python: ``emit_sv(..., run_engine="random:1")`` and
``emit_sv(..., block_engines={"fw_des": "xls"})``.

Example (fw-des ``src/rtl/flow.yaml``)::

   - name: rtl-emit-rpc1-xls
     uses: fw.hdl.fe.sv.EmitSV
     needs: [rtl-elab-rpc1]
     with: {top_module: fw_des_lowered, block_engines: "fw_des=xls"}

What the XLS engine accepts
---------------------------

zuspec-be-xls lowers its own input shape (a component with a ``run``
function and ``GetIF``/``PutIF`` port fields). ``from_fesv.normalize``
(called from the engine's ``_lower``) rewrites what fe-sv elaborates into
that shape:

- API endpoints become channel ports; a ``TASK`` block becomes ``run``, a
  ``STEP`` block becomes ``run`` with a ``forever`` loop marked per-cycle.
- Helper functions, constant arrays, ``for`` loops over ranges,
  ``await p.get(x)`` / ``await p.put(v)`` and packed structs (flattened to
  bit vectors; the first member is the MSBs) are mapped; ``tick`` is
  dropped.
- Wires of a per-cycle block (``FieldInOut``) become *level* channels:
  inputs are read at the top of each cycle, outputs are put from a register
  copy at the top of the body, so the pin is a register as in the SV
  ``always_ff``. These ports carry pragma ``fw_wire``, and codegen gets
  ``--flop_single_value_channels=false``, so the module matches the SV
  cycle for cycle.
- Refused: ``inout`` wires, an input wire that is written, wires on a
  ``TASK`` block.

The tests that run XLS are marked ``xls`` (``xls_codegen`` for codegen) and
skip when the tools are not found.

QoR: XLS as an oracle
---------------------

The XLS engine is used as a second data point on the same source, not as
the default. Things to know when reading its numbers (fw-des
``syn/results-algo.md``, "X1.3e.4"):

- With one pipeline stage XLS unrolls every loop: a ``run()`` with a
  16-round loop becomes a whole DES per cycle (compare it with the
  local ``rpc0`` shape, not ``rpc1``).
- XLS's channels are built unflopped (``flop_kind=none``), so such a block
  can have no registers at all. nextpnr does not time pin-to-register or
  pin-to-pin paths, so it reports no Fmax (or a control path's); read the
  ``<async>`` critical path in the place-and-route log instead.

On fw-des: the DES round block (``q1-round``) is 554 LUT4 built locally and
731 by XLS; the whole DES per cycle is 9340 LUT4 from XLS and 10428 from the
local ``rpc0``.
