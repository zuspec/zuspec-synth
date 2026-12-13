Characterizing a target library
================================

The delay model (:doc:`delay_model`) gets its numbers from characterization:
``zsp-charact`` synthesizes each operator (add, compare, mux, xor, ...) at
several widths on the target, times it with the vendor or open tools, and
fits the results into a model JSON. A *techlib* YAML says what to measure and
how; the model it produces is then picked by name with the ``target`` option.

Commands
--------

.. code-block:: sh

   zsp-charact list                                   # techlibs and models, and where each comes from
   zsp-charact run --techlib sky130hd -j 8 -o out/    # one corner -> out/sky130hd-tt.json
   zsp-charact check sky130hd-tt                      # schema, units, monotonic points, provenance
   zsp-charact compare sky130hd-tt sky130hs-tt        # per-op delay and area ratios, B over A
   zsp-charact backtest ...                           # model estimate vs a routed result
   zsp-charact techlib-from-orfs <platform-dir>       # draft a techlib from an ORFS platform

``run`` takes ``--corner`` (default: the techlib's ``default_corner``),
``--tier synth|place`` for ASIC flows (``place`` adds OpenROAD placement and
estimated wires; slower, closer to routed results), ``--ops add:32,xor`` to
measure a subset, ``-w`` for the work directory and ``--reuse`` to refit from
the tool outputs already there. The same run is available in a flow as the
dv-flow task ``zuspec.synth.Characterize``.

Tools: ``flow: nextpnr`` (FPGAs) needs yosys and nextpnr; ``flow: liberty``
(ASICs) needs yosys and OpenSTA, and OpenROAD for ``--tier place``. The
repository's ivpm dep-set ``charact`` installs them with the open PDKs.

How a name is found
-------------------

A techlib or model name resolves, first hit wins:

1. a built-in shipped with zuspec-synth (``zsp-charact list`` shows them);
2. an existing file path;
3. ``<name>.yaml`` / ``<name>.json`` in a directory of ``$ZSP_TECHLIB_PATH`` /
   ``$ZSP_DELAY_MODEL_PATH`` (``os.pathsep`` lists);
4. an installed package's entry point in group ``zuspec.synth.techlibs`` /
   ``zuspec.synth.delay_models``. The entry point loads a directory, a
   ``{name: path}`` mapping, or a callable returning either.

A name never shadows a built-in. Model names are ``<techlib>-<corner>``.
Flows other than ``nextpnr`` and ``liberty`` register a
``zuspec.synth.charact.targets.base.Target`` subclass in entry-point group
``zuspec.synth.charact_targets``.

Characterizing a private library
--------------------------------

A proprietary cell library can't ship with zuspec-synth, but its fitted model
can ship in your own package: the model JSON holds only per-operator delays
and areas, no library data. ``examples/private-techlib/`` is a complete
package, with the open nangate45 PDK standing in for the private one.

1. **Write the techlib.** If the library has an OpenROAD-flow-scripts
   platform, draft from its ``config.mk``::

      zsp-charact techlib-from-orfs $PLATFORMS/acme45 -o acme45.yaml

   The draft lists its guesses at the top; check each against the platform
   and the liberty file: ``area_ref`` (the 2-input NAND: areas are reported
   in its units), ``reg_cell`` (a plain D flip-flop: one register bit),
   ``load_cell`` (the pin whose capacitance loads each output; pick the
   buffer nearest ORFS's ``ABC_LOAD_IN_FF``), ``adder_map`` /
   ``use_adder_map`` (map adders as the platform does), and
   ``placement.rc`` (the platform's ``setRC.tcl``, which the draft omits;
   if it reads ORFS variables such as ``CORNER``, set them in
   ``placement.rc_env`` or a corner's ``rc_env``, as ``gf180.yaml`` does).
   When the platform's lib files depend on ``CORNER`` (gf180), the draft
   finds none: list each corner's ``liberty`` by hand.
   Without ORFS, write the YAML by hand from the example; the schema is
   ``zuspec/synth/charact/schemas/techlib.json``.

   Keep library files out of the YAML: ``pdk_root: ${ACME45_PDK}`` takes the
   root from the environment, and every other path is relative to it.
   ``${TECHLIB_DIR}`` (the YAML's directory) and ``${IVPM_PACKAGES}`` also
   expand. Add one entry under ``corners`` per corner, each with its liberty
   files.

2. **Run it**, once per corner, into the package's model directory::

      export ACME45_PDK=/path/to/pdk
      ZSP_TECHLIB_PATH=src/acme_zsp_techlib/techlibs \
        zsp-charact run --techlib acme45 -j 8 -o src/acme_zsp_techlib/models
      zsp-charact check src/acme_zsp_techlib/models/acme45-typical.json
      zsp-charact compare sky130hd-tt src/acme_zsp_techlib/models/acme45-typical.json

   ``compare`` against a built-in is a quick sanity check (a slow corner
   should be slower than a typical one, a smaller node faster than sky130).
   If you have a routed design, ``backtest`` compares the model's estimate
   with its reported timing.

3. **Package it.** Two entry points make both files findable by name once
   the package is installed (``pyproject.toml``):

   .. code-block:: toml

      [project.entry-points."zuspec.synth.techlibs"]
      acme = "acme_zsp_techlib:techlibs"

      [project.entry-points."zuspec.synth.delay_models"]
      acme = "acme_zsp_techlib:models"

   where ``techlibs()`` and ``models()`` return the package's directories,
   and the JSON and YAML are package data. Without packaging, point
   ``$ZSP_DELAY_MODEL_PATH`` at the model directory.

4. **Use it**: pass ``target="acme45-typical"`` wherever a built-in target is
   accepted (``run_lower`` options, ``EmitSV`` parameters, shape options);
   it sets both the timing and the retiming model.
