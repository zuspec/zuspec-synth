# Library characterization plan

Goal: (1) a set of characterized target libraries built into zuspec-synth
(ECP5 today; sky130 next, then other open PDKs and FPGAs), and (2) an
extension mechanism + utilities so a user can characterize a proprietary
library (e.g. TSMC) and use the model **without changing zuspec-synth** and
without its data ever entering this repo.

## §0 Status

| Step | What | Status |
|---|---|---|
| P0 | Plan (this file) | **Done** 2026-12-09 |
| C1 | Refactor `proc/charact` into target-neutral core + ECP5 target; byte-identical ECP5 output | **Done** 2026-12-09 |
| C2 | Model format v2 (format/version, units, area units, reg area, provenance); loader stays v1-compatible | **Done** 2026-12-09 |
| C3 | Model resolution: search path + entry points; `target` option replaces hardcoded `ecp5-s6` | **Done** 2026-12-09 |
| C4 | `zuspec.techlib` v1 library description (YAML + schema) | **Done** 2026-12-09 |
| C5 | ASIC liberty target (yosys/abc + OpenSTA, optional OpenROAD placement) | **Done** 2026-12-09 |
| C6 | sky130hd-tt model, back-tested against fw-des D2 routed results | C6a-c **Done** 2026-12-09 (period -5%/+3% vs routed); C6d (fw-des D4) pending owner |
| C7 | Cost-model changes for ASIC (bitwise/cone area + delay, register area) | **Done** 2026-12-09 (area -17%/-6% vs routed) |
| C8 | CLI + dv-flow task; `backtest` / `compare` / `check` utilities | **Done** 2026-12-09: C8a `check`/`compare`/`backtest`, `zsp-charact` script; C8b `zuspec.synth.Characterize` task (`charact/task.py`, outputs `delayModel` + `text` filesets) |
| C9 | More built-in libraries (list in §3) | `sky130hs-tt` **Done** 2026-12-09 (0.6-0.9x sky130hd-tt delay, same nand2 area); `nangate45-typical` **Done** 2026-12-09 (0.13-0.36x sky130hd-tt delay, 0.8-1.2x nand2 area); `gf180-tt` **Done** 2026-12-09 (1.0-3.9x sky130hd-tt delay; techlib `rc_env` added for ORFS's setRC.tcl); `ihp-sg13g2-typ` **Done** 2026-12-09 (0.37-1.0x sky130hd-tt delay); `asap7-tt` **Done** 2026-12-09 (0.07-0.30x sky130hd-tt delay; area_ref/reg_cell looked up in every liberty file of the corner) |
| C10 | Proprietary-library guide + example out-of-tree package | **Done** 2026-12-09: `docs/characterization.rst` (commands, name resolution, "Characterizing a private library") + `examples/private-techlib/` (acme45 = nangate45 stand-in; run checked via ZSP_*_PATH); test_example_private_techlib |
| C11 | Docs (`delay_model.rst`, new `characterization.rst`) | **Done** 2026-12-09: `characterization.rst` (C10); `delay_model.rst` (built-in list, `target` option, v2 fields, name resolution, `zsp-charact` commands, links); README "Target libraries"; `proc/delay.py` docstring built-in list. Sphinx not installed here: docs build not run |
| C12 | openroad-bin: add sky130 ss/ff corner libs to `openroad-pdk-sky130` (other repo) | not started — **owner-gated**: changes edapack/openroad-bin releases; propose, don't push |

Status notes (newest last):

- 2026-12-09: plan written. Inputs: this repo's `proc/charact`, `proc/delay.py`,
  `proc/shape.py`; fw-des `sky130-plan.md` D4 (scoped sky130 charact, not
  implemented) and §5 ("characterizer like XLS's delay-model generator");
  fw-verilog-axi `ref_reports.sh` (yosys+liberty+sta recipe); edapack/openroad-bin
  releases.
- 2026-12-09: owner answered §5 (corners via openroad-bin → C12; tier place;
  in-repo; tight -D; default ecp5-s6; ice40/gowin later). Starting C1.
- 2026-12-09: **C1 done.** New `src/zuspec/synth/charact/`: `ops.py` (designs,
  moved verbatim), `techlib.py` (minimal YAML loader; C4 adds schema, `${VAR}`,
  search path), `techlibs/ecp5-85k.yaml` (corners s6/s8 -> models ecp5-s6/s8),
  `targets/{base,nextpnr}.py` + registry (`targets.get(flow)`, entry-point group
  `zuspec.synth.charact_targets` already wired), `report.py` (nextpnr parser),
  `fit.py`, driver `characterize()`/`measure()`, CLI `python -m
  zuspec.synth.charact run|list` with `--reuse` (re-read tool outputs in the work
  dir). Run records now use `wire_in`/`wire_out`/`sink_ok`; rows carry `area` +
  `cells`. `proc/charact` is a shim (same CLI/flags; fw-des `charact-ecp5` unchanged).
  pyproject package-data adds `charact/techlibs/*.yaml`. Tests: `tests/test_charact.py`
  (+ fixture `tests/data/charact/add_8/`), `tests/test_delay_model.py` rows updated.
  **Verified:** `run --reuse` over fw-des's recorded work dirs reproduces
  `proc/models/ecp5-s6.json` and `ecp5-s8.json` byte-identical, and every
  regenerated `char.sv` matches. Model `comment` still says
  "zuspec.synth.proc.charact" only to keep byte identity — C2 replaces it with
  `provenance`.
- 2026-12-09: **C2 done.** `DelayModel` (proc/delay.py) reads v1 and v2: new fields
  `version`, `target`, `area_units` (v1 default `lut4`), `area_ref`, `reg_area` (from
  `reg.area`), `gate` (OpTable by fan-in merged from `gate.delay`/`gate.area`),
  `provenance`, `distribution`; `format`/`version` checked when present (ValueError
  otherwise). Schema `charact/schemas/delay-model.json` (package-data added).
  `fit()` writes v2; `characterize()` adds provenance (package version, flow, tool
  versions via new `Target.versions(work)` — nextpnr target reads yosys from
  `synth.log`; nextpnr has no version in its logs — techlib name + sha256, corner
  params, seeds, date) and `distribution` (`private` unless the techlib is built-in,
  `techlib.is_builtin`). ECP5 YAML gains `kind: fpga`, `area_units: lut4`, `reg_area: 0`.
  `ecp5-s6/s8.json` regenerated via `--reuse` from fw-des's work dirs: every v1 key
  (delays, areas, scalars) equal to the old file except `comment`; old s6 kept as
  `tests/data/charact/ecp5-s6-v1.json`. Schema validated with system python's
  jsonschema (the packages/python env lacks it; the schema tests skip there).
  Note for C7: `unit`/`aig` builtins have no `area_units` and so default to `lut4`;
  key the ASIC area path on `target.kind == "asic"` / `lut_k == 0`, not on area_units.
- 2026-12-09: **C3 done.** `proc/delay.py`: `find(spec)` resolves built-in
  (`unit`/`aig` dict, then `models/<name>.json`) -> existing file path ->
  `$ZSP_DELAY_MODEL_PATH` dirs -> entry-point group `zuspec.synth.delay_models`
  (an entry loads a dir, a `{name: path}` dict, or a callable returning one);
  names never shadow built-ins (a path does). `model_names()` lists (name, source);
  `python -m zuspec.synth.charact list` prints techlibs and models with sources.
  `RunLowerOptions.target` (default `ecp5-s6`); `retime_model` now defaults to None
  (= target); a goal search uses `timing_model or target`; `Shape.options(model)`
  sets `target`; `shape_search.search(model=...)` already took the target.
  **EmitSV is not in this repo** (fw-hdl-fe-sv `emit.py`/`flow.dv` pass
  timing_model/retime_model): adding its `target` param is a follow-up there.
  5 tests in `tests/test_charact.py`; full suite same 73/178 (1903 passed).
- 2026-12-09: **C4 done.** `charact/techlib.py`: schema `charact/schemas/techlib.json`
  (validated on load when jsonschema imports; else the format/version/required
  checks); `find(spec)` built-in -> path -> `$ZSP_TECHLIB_PATH` (`<name>.yaml`) ->
  entry-point group `zuspec.synth.techlibs` (dir / `{name: path}` / callable), same
  no-shadowing rule as `proc/delay.find`; `names()` (name, source) used by `list`.
  `${VAR}` expansion of every string value: `TECHLIB_DIR`, `IVPM_PACKAGES` (env, else
  nearest `packages/` holding `packages.envrc`/`ivpm.json` up from the YAML dir, then
  cwd -- ivpm only exports it via `packages/packages.envrc`), then env; unknown var ->
  ValueError. `techlib.path(lib, p)` resolves a relative file under `pdk_root` (else
  the YAML dir) -- for C5. New `charact/orfs.py` + CLI `techlib-from-orfs <dir> [-o]`:
  reads unconditional config.mk assignments (`?=`/`+=`/continuations, skips ifeq
  blocks), drafts a `flow: liberty, kind: asic` YAML (corner name from the lib file
  name: tt/ss/ff/typical...; load_cell from MIN_BUF_CELL_AND_PORTS, driver from
  ABC_DRIVER_CELL, area_ref guessed `<prefix>__nand2_1`, abc_period_ps 1000), with a
  header listing the guesses. Fixture `tests/data/charact/orfs-mini/config.mk`.
  6 tests; full suite same 73/178 (1907 passed).
- 2026-12-09: C5 done. `targets/liberty.py` (flow `liberty`, tier `synth` = yosys/abc +
  OpenSTA, tier `place` = + OpenROAD placement and estimated parasitics; the operator is
  kept in an `op_core` module so its area is exact), OpenSTA report parsers and a liberty
  cell-area reader in `report.py`, built-in `techlibs/sky130hd.yaml`. ivpm dep-set
  `charact` (yosys, nextpnr, openroad-bin, openroad-pdk-sky130/-nangate45; not yet run
  through `ivpm update` here). CLI `run --tier synth|place` overrides the techlib's and
  every corner's tier. Schema gained `tier`, `use_adder_map`, `prefix_adder`.
  End-to-end on sky130hd tt with real tools: add:8 ~2.3-2.4 ns.

### Runner notes (read before continuing)

- Python: `packages/python/bin/python`, with `PYTHONPATH=src`. yosys/nextpnr/sta
  are **not** on PATH here. Either `ivpm update -d charact` (not tried yet), or borrow
  the tools fw-wb-dma already has (read-only):
  `P=/packets/featherweight-ip/fw-wb-dma/packages; export PATH=$P/yosys/bin:$P/openroad-bin/bin:$PATH IVPM_PACKAGES=$P`
  (yosys 0.71, sta 3.2.0, openroad, `$P/openroad-pdk-sky130/sky130hd/`). Then
  `python -m zuspec.synth.charact run --techlib sky130hd --tier place ...` runs, and
  `pytest tests/test_charact.py -k liberty` runs its flow test instead of skipping.
- Byte-identity recipe (re-run after any change to fit/measure/nextpnr target):
  copy `/packets/featherweight-ip/fw-des/rundir/org.fwip.des.charact-ecp5/work-s{6,8}`
  to the scratchpad (don't write into fw-des), then
  `python -m zuspec.synth.charact run --techlib ecp5-85k --corner s6 --seeds 1,2,3,4,5 --reuse -w <copy>/work-s6 -o <out>`
  and `cmp <out>/ecp5-s6.json src/zuspec/synth/proc/models/ecp5-s6.json` (same for s8).
  Since C2 the files differ by design (v2 fields, provenance date): compare every key
  except `comment`/`provenance` and the v2 additions (a python one-liner over both JSONs).
- Schema check: `/usr/bin/python3` has `jsonschema` (the packages env does not).
- Test baseline at HEAD 9a5355b (before this work): 4 collection errors from missing
  optional deps (pyslang, zuspec-be-sv, zuspec.cli: ignore `test_constraint_compiler_sv`,
  `test_domain_emit`, `test_proc_to_core`, `test_synth_command`), then
  73 failed / 178 errors, all pre-existing. After C1: the same set, +6 passed.
  Any new failure name relative to that set is a regression. After C2: same 73/178
  (1898 passed); the sorted FAILED/ERROR names are in the packet's
  `state/notes/baseline-failures.txt`. Full-suite command: `pytest -q tests -rfE`
  with `--ignore` for the 4 files above (~95 s).
- No commits/pushes (owner does git). Do C2 -> C3 -> C4 -> C5 -> ... in order; C6 needs
  tools + PDK (see above); C12 is owner-gated.

## §1 Where we are

- `proc/charact/__init__.py` (320 lines): `OPS` + `design(op, x)` are
  target-neutral; `synth()` (`synth_lattice -family ecp5`), `pnr()` (nextpnr-ecp5
  report parse), `measure()` (LUT4/CCU2C counts), `fit()` (writes `ecp5-s<speed>`,
  `lut_k: 4`, LUT4 area) are ECP5-only.
- `proc/delay.py`: `DelayModel.load(spec)` = built-in (`unit`, `aig`) →
  `proc/models/<name>.json` → explicit path. No search path, no plugin hook,
  no format version, no provenance, area unit implicit (LUT4).
- Hardcoded `ecp5-s6` defaults: `passes/run_lower.py` (`retime_model`,
  `timing_model or "ecp5-s6"`), `proc/shape.py` `options()`,
  `proc/shape_search.py`.
- `proc/shape.py` area: bitwise trees costed as LUT4 trees
  (`ceil((L-1)/3)`), registers counted as bits (`ff`) not area — FPGA-only
  assumptions. `proc/timing.py` LUT-cone model applies only when `lut_k > 0`.

Tools available (EDAPack, via ivpm `gh-rls`, all Linux x86_64):

- `yosys-bin` (0.71, `yosys-abc`, `read_slang`), `nextpnr-bin` (ecp5, ice40,
  machxo2, himbaechel-gowin, himbaechel-gatemate, mistral, generic).
- `openroad-bin` (`openroad`, standalone `sta`; tag `<YYQn-n-gSHA>.<run>`,
  `openroad-manifest.json` records commits) — **no yosys**.
- PDK assets on the same release (ORFS `flow/platforms/<pdk>` tarred as-is):

  | asset | std-cell libs / corners |
  |---|---|
  | `openroad-pdk-sky130` | sky130hd **tt_025C_1v80 only**; sky130hs tt 25C/100C (also io, ram) |
  | `openroad-pdk-gf180` | mcu7t, mcu9t; ff/ss/tt × 3 V × temps (`.lib.gz`) |
  | `openroad-pdk-ihp-sg13g2` | sg13g2_stdcell fast/slow/typ |
  | `openroad-pdk-nangate45` | typical |
  | `openroad-pdk-asap7` | NLDM/CCS, L/R/SL-VT × FF/SS/TT, split per cell family |

  `config.mk` per platform gives `LIB_FILES`, `DONT_USE_CELLS`,
  `ABC_DRIVER_CELL`, tie cells, `ADDER_MAP_FILE`, `LATCH_MAP_FILE`, `PLACE_SITE`.

Lessons carried over from fw-des / fw-verilog-axi:

- ORFS's `abc_speed.script` ignores the clock (no `{D}`): netlist identical at
  any period. Our flow must call `abc -D <ps> -liberty` itself.
- Synthesis-only STA was up to 25% pessimistic vs routed (fw-des D1 vs D2);
  global placement + `estimate_parasitics -placement` is the recommended
  middle ground (D4 scope). Routed only to calibrate `margin`.
- Whole-design period on sky130 moves ~0.5 ns between near-equal netlists:
  measure the target path, not the design's worst path.
- liborfs is pinned to old ORFS scripts and breaks on new platforms → do
  **not** depend on liborfs/ORFS scripts; use a small self-owned yosys + Tcl
  recipe (fw-verilog-axi `ref_reports.sh` / `buffered.sh` is the template)
  driven by values from the library description.
- gf180/asap7 liberty is gzipped; asap7 needs its per-family libs read together.

## §2 Design

### 2.1 Package layout (in zuspec-synth, no new runtime deps; tools are shelled out)

```
src/zuspec/synth/charact/
  __init__.py      # public API: characterize(techlib, ...) -> model dict
  __main__.py      # CLI (zsp-charact; see 2.6)
  ops.py           # OPS, design(op, x), select() — moved from proc/charact
  techlib.py       # zuspec.techlib v1 loader, ${VAR} expansion, schema check
  tools.py         # find yosys/sta/openroad/nextpnr-*; record versions
  fit.py           # target-neutral fit: rows -> model v2 dict
  report.py        # parsers: nextpnr --report JSON, OpenSTA report_checks, yosys stat -json
  targets/
    base.py        # Target protocol: synth(job) / measure(dir, seed) -> PathSplit / area(dir)
    nextpnr.py     # FPGA via yosys synth_<family> + nextpnr-<arch> (ECP5, ice40, gowin, ...)
    liberty.py     # ASIC via yosys+abc on liberty + OpenSTA (+ OpenROAD placement tier)
  techlibs/        # built-in library descriptions (YAML; point at PDK packages, hold no PDK data)
    ecp5-85k.yaml  sky130hd.yaml  sky130hs.yaml  gf180mcu-7t.yaml  ihp-sg13g2.yaml  nangate45.yaml ...
  schemas/techlib.json  schemas/delay-model.json
src/zuspec/synth/proc/charact/   # thin compat shim: python -m zuspec.synth.proc.charact still works (ECP5)
src/zuspec/synth/proc/models/    # built-in fitted models (JSON), as today
```

`Target` is the unit of extension for new *flows*; a new *library* on an
existing flow is only a techlib YAML (no code). `PathSplit` is the common
measurement record: `total, clk_to_q, setup, wire_in, wire_out, op, sink_ok`
plus `cells{type: n}` / `area`.

### 2.2 Library description: `zuspec.techlib` v1

One YAML per library (+ corner set). Paths expand `${ENV}`,
`${IVPM_PACKAGES}`, `${TECHLIB_DIR}` (the YAML's dir).

```yaml
format: zuspec.techlib
version: 1
name: sky130hd
flow: liberty                    # liberty | nextpnr | <entry-point target>
pdk_root: ${IVPM_PACKAGES}/openroad-pdk-sky130/sky130hd
corners:
  tt: {liberty: [lib/sky130_fd_sc_hd__tt_025C_1v80.lib]}
default_corner: tt
dont_use: ["sky130_fd_sc_hd__probe_p_*", "sky130_fd_sc_hd__lpflow_*", ...]
tie: {hi: sky130_fd_sc_hd__conb_1/HI, lo: sky130_fd_sc_hd__conb_1/LO}
driver_cell: sky130_fd_sc_hd__buf_1     # set_driving_cell on inputs
load_cell: sky130_fd_sc_hd__buf_4/A     # set_load on outputs = this pin's cap
adder_map: cells_adders_hd.v            # optional yosys techmap
area_ref: sky130_fd_sc_hd__nand2_1      # NAND2-equivalent normalization
placement:                              # optional tier B
  tech_lef: lef/sky130_fd_sc_hd.tlef
  cell_lef: [lef/sky130_fd_sc_hd_merged.lef]
  site: unithd
  rc: setRC.tcl
abc_period_ps: 1000                     # synthesis target (see Q4)
```

FPGA form: `flow: nextpnr`, `arch: ecp5`, `device: {size: 85k, package: CABGA381}`,
`speeds: [6, 8]`, `synth: synth_lattice -family ecp5`, `lut_k: 4`,
`area_cells: {LUT4: 1, CCU2C: 2, PFUMX: 0, L6MUX21: 0}`.

A helper `zsp-charact techlib-from-orfs <platform_dir>` drafts a liberty
techlib from an ORFS `config.mk` (covers every openroad-bin PDK and most
proprietary ORFS-style platforms).

### 2.3 ASIC measurement (targets/liberty.py)

Per (op, x) — same `design()` designs as ECP5 (shift chain → operands → op →
`y_q` → fold), so models stay comparable; the fold is excluded by the path split.

1. yosys: `read_verilog -sv; synth -flatten -top char_top; [techmap adder_map];
   dfflibmap -liberty; abc -D <ps> -liberty <lib> -dont_use ...; hilomap; setundef -zero;
   opt_clean; stat -liberty <lib> -json; write_verilog`.
2. Timing, tier selectable (`--tier synth|place`, default `place`):
   - `synth`: `sta` with zero wire, `set_driving_cell`/`set_load` from techlib.
   - `place`: `openroad`: floorplan (small die, utilization 30%), `global_placement`,
     `estimate_parasitics -placement`, `repair_design` (buffers high-fanout
     selects, as ORFS's resize step), re-estimate, then the same STA. The fit
     (ASIC only) charges a launch flop's clk_to_q above the median to the op
     (residual select load: mux:4 1.29 ns vs 0.31 ns median).
   - (`route` not in the characterizer; used once by `backtest` to calibrate `margin`.)
3. Path: `report_checks -path_delay max -to y_q*/D -format json` (fallback
   `-fields {input_pin slew cap}` text parse). Split: `clk_to_q` = launch DFF
   CK→Q arc; `setup` = library check at `y_q`; `wire_in`/`wire_out` = interconnect
   delay on the hop out of `src` / into `y_q`; `op` = the rest. Paths to the fold
   are rejected (`sink_ok`), like the ECP5 `to_y` check.
4. Area: `stat -liberty` cell area minus `src`/`y_q` flops and fold cells (identified by
   instance name prefix kept through `-flatten` via `setattr -keep` / naming), in µm².
5. Corners: run per corner listed (one model per corner: `sky130hd-tt`, `gf180mcu-7t-ss`…).

No seeds in ASIC synth-tier (deterministic); placement tier: 1–3 seeds
(`global_placement` has `-random_seed`? — verify; else 1 run).

### 2.4 Model format v2

Additive to today's JSON; v1 files (no `format` key) keep loading unchanged.

```json
{
  "format": "zuspec.delay-model", "version": 2,
  "name": "sky130hd-tt",
  "target": {"kind": "asic", "techlib": "sky130hd", "corner": "tt"},
  "units": "ps", "area_units": "um2", "area_ref": 3.75,
  "clk_to_q": 0, "setup": 0, "wire": 0, "margin": 0,
  "lut_k": 0, "lut_delay": 0,
  "reg": {"area": 20.0},
  "gate": {"area": [[2, 3.75], [4, 6.3]], "delay": [[2, 60], [4, 110]]},
  "ops": {"add": {"by": "width", "points": [[8, 0, 0]]}},
  "provenance": {"tool": "zuspec.synth.charact 0.3", "yosys": "0.71", "sta": "26Q4-3303-g8b891c9c12",
                 "liberty_sha256": {"...lib": "..."}, "tier": "place", "seeds": [1], "date": "2026-12-..",
                 "pdk_package": "openroad-pdk-sky130@26Q4-3303..."},
  "distribution": "public"
}
```

- `reg.area`: register-bit area (ASIC flops dominate; FPGA: 0 = free in the slice).
- `gate`: cost of a bitwise cone per output bit by fan-in when `lut_k == 0`
  (replaces the LUT4-tree rule in `shape.lut_area` for ASIC; see C7).
- `distribution: private` is written for any non-built-in techlib; `check`
  refuses to vendor a private model into `proc/models/` (guard, not security).
- JSON Schema in `charact/schemas/delay-model.json`; `DelayModel.from_dict`
  validates `format`/`version` if present.

### 2.5 Using a model without changing zuspec-synth (extension mechanism)

`DelayModel.load(spec)` resolution, first hit wins:

1. built-in dict (`unit`, `aig`);
2. existing file path;
3. `ZSP_DELAY_MODEL_PATH` (os.pathsep list of dirs, `<name>.json`);
4. entry points group **`zuspec.synth.delay_models`**: each entry returns a
   directory (or a `{name: path}` mapping); lets a private pip package
   (`acme-zsp-tsmc`) ship models;
5. `proc/models/<name>.json` (built-ins).

Name collisions: later sources can't shadow built-ins unless the name is
explicit-path; `zsp-charact list` shows every model with its source.

New flows (e.g. a vendor tool, Vivado/Quartus, or a commercial STA) plug in
through entry-point group **`zuspec.synth.charact_targets`** (`Target`
subclass), and new techlib YAMLs through `ZSP_TECHLIB_PATH` /
entry-point group **`zuspec.synth.techlibs`**. `zuspec.synth` never imports a
target by name.

Selecting a target in flows: one `target` option (run_lower opts, `EmitSV`
params, `shape.options`, `shape_search`) that sets both `timing_model` and
`retime_model`; default stays `ecp5-s6` for compatibility (Q5).

Proprietary workflow (documented in C10, with an example package under
`examples/private-techlib/`, using nangate45 as a stand-in):

```
zsp-charact techlib-from-orfs $PLATFORMS/tsmc16 > tsmc16ffc.yaml   # or write by hand
zsp-charact run --techlib tsmc16ffc.yaml --corner ssg0p72v125c -j 16 -o ~/models/
export ZSP_DELAY_MODEL_PATH=~/models          # or pip install acme-zsp-tsmc
... timing_model=tsmc16ffc-ssg0p72v125c
```

Everything runs locally; no file leaves the machine; work dirs default under
`$TMPDIR` and only the fitted JSON is kept.

### 2.6 Utilities (CLI `zsp-charact`, also `python -m zuspec.synth.charact`)

- `run --techlib NAME|PATH [--corner c] [--ops ...] [--tier synth|place] [--seeds] -j -w -o`
- `list` — models and techlibs found, with source.
- `check MODEL.json` — schema, monotonicity, units, provenance present.
- `compare A.json B.json` — per-op delay/area ratios (e.g. new vs old run, tt vs ss).
- `backtest --model M --netlist nl.pkl --flow-result routed.json` — model's worst reg-to-reg
  and area vs a measured result (generalizes fw-des `syn/b1_backtest.py`). Built (C8a) on a
  pickled `proc.lower.Netlist`, not SV: elaborating SV needs the fw-hdl front end, which this
  repo doesn't depend on. Result JSON: `period_ns`, `area_um2` (or `area` in model units).
- `techlib-from-orfs DIR` — draft techlib.
- dv-flow task `zuspec.synth.Characterize` in `flow.dv` (params = CLI args) so fw-* repos run
  `dfm run charact-sky130` like `charact-ecp5` today. Built (C8b): `charact/task.py` over
  `charact.run_corner` (shared with the CLI `run`); `work` defaults to `<rundir>/work`.

### 2.7 Cost-model changes for ASIC (C7)

- `timing.py`: with `lut_k == 0`, bitwise cones currently cost by term shape. ABC
  restructures them too. First measure (C6 backtest) with term-shape costing; if
  error > ~15%, add a `gate` cone model (balanced tree of `gate_k`-input cells,
  `gate.delay` by fan-in) mirroring the LUT-cone code.
- `shape.py`: area = `Σ op area + gate area for bitwise trees + reg.area × ff bits`
  when `area_units != "lut4"`; FPGA path unchanged. Report area in the model's unit.
- Goals/shape_search compare areas within one model only; any goal given as an
  absolute area must carry its unit (assert match).

## §3 Libraries to build in

| model | flow | source | priority |
|---|---|---|---|
| `ecp5-s6`, `ecp5-s8` | nextpnr | exists; regenerate via new code (must match) | C1 |
| `sky130hd-tt` | liberty | openroad-pdk-sky130 | **C6 (first)** |
| `sky130hs-tt` | liberty | openroad-pdk-sky130 | C9 (done) |
| `gf180-tt` (9t 5V, ORFS default; ss/ff corners in the techlib, no model) | liberty | openroad-pdk-gf180 | C9 (done) |
| `ihp-sg13g2-typ` (slow/fast corners in the techlib, no model) | liberty | openroad-pdk-ihp-sg13g2 | C9 (done) |
| `nangate45-typical` | liberty | openroad-pdk-nangate45 | C9 (done; also the proprietary-flow stand-in) |
| `asap7-tt` (RVT; ss/ff corners in the techlib, no model) | liberty | openroad-pdk-asap7 | C9 (done) |
| `ice40-hx`, `ice40-up` | nextpnr | nextpnr-bin | later |
| `gowin-gw1n` (himbaechel) | nextpnr | nextpnr-bin | later |
| sky130hd/hs ss/ff | liberty | after C12 (openroad-bin corners) | C9 |

Built-in model JSON is small (~10 KB); techlib YAMLs reference PDK packages,
which stay out of the wheel. Each built-in model gets a row in
`delay_model.rst` with its back-test error where one exists.

## §4 Steps

- **C1** Move `OPS/design/select` to `charact/ops.py`, ECP5 into
  `targets/nextpnr.py` + `techlibs/ecp5-85k.yaml`, generic `fit.py`. Check:
  regenerated `ecp5-s6/s8.json` identical to the checked-in ones (seeds 1–5);
  `python -m zuspec.synth.proc.charact` still works. Unit tests on `design()`
  text and report parsing with canned nextpnr reports (no tools).
- **C2** v2 format + schema; `from_dict` accepts v1/v2; `ecp5-*` rewritten as
  v2 with provenance (delays unchanged). Tests: v1 and v2 load the same numbers.
- **C3** Resolution order (2.5) + `target` option plumbed through run_lower,
  EmitSV params, shape, shape_search. Tests: env path, entry point (monkeypatched
  `importlib.metadata.entry_points`), shadowing rule.
- **C4** `techlib.py` + schema + `${VAR}` expansion + `techlib-from-orfs`.
  Tests on a fixture ORFS `config.mk`.
- **C5** `targets/liberty.py` tiers synth/place; OpenSTA parser with canned
  JSON/text reports. Integration tests `skipif` tools/PDK missing. ivpm: new
  `charact` dep-set (yosys-bin, nextpnr-bin, openroad-bin, openroad-pdk-sky130,
  -nangate45) so the default dev set stays light.
- **C6** Characterize sky130hd-tt (tier place). Back-test against fw-des D2
  routed periods (rpc1 5.27 ns, rpc0-pl9-skid 4.13 ns) and synth-tier numbers;
  target ±15%. fw-des D4 check: goal-derived shape at 5 ns has fewer stages
  than pl9 and routes at 5 ns with less area (run in fw-des; ask owner first).
- **C7** Cost-model changes (2.7) as the C6 back-test demands.
  **Done.** ASIC models (`area_units` != lut4): each and/or/xor node is k-1
  2-input gates per bit, each ite a 2:1 mux of its width (hold muxes too);
  `Estimate.area = lut4 + ff * reg.area` in the model's unit; shape search
  ranks on `area` (FPGA: area == lut4, unchanged). `reg_cell` in the techlib
  gives `reg.area` (sky130hd: dfxtp_1 = 5.333 nand2). Back-test vs routed
  logic-cell area: rpc1 14720 vs 17820 um2 (-17%), rpc0-pl9-skid 158480 vs
  167765 (-6%); the rest is timing-repair buffers. No gate-cone delay model
  needed (delay within 5%).
- **C8** CLI subcommands + `zuspec.synth.Characterize` dv-flow task.
- **C9** Remaining libraries in §3, one commit-sized step each; `compare`
  sanity (ss slower than tt, etc.).
- **C10** `docs/characterization.rst` "Characterizing a private library" +
  `examples/private-techlib/` (pyproject with the two entry points, techlib
  YAML for nangate45 as stand-in, no data checked in).
- **C11** Update `delay_model.rst` (built-in list, v2 fields, resolution
  order), README.

## §5 Decisions (owner, 2026-12-09)

1. **sky130 corners:** extend the edapack/openroad-bin release with the missing
   sky130 corners (hd ss/ff, hs ss/ff; sourced from open_pdks) — step C12, done
   in the openroad-bin repo. Until then only `sky130hd-tt` / `sky130hs-tt` (and `nangate45-typical`).
2. **ASIC timing tier:** `place` (global placement + `estimate_parasitics
   -placement`) is the default; `synth` stays available as a fast option.
3. **Location:** `zuspec.synth.charact` in this repo.
4. **ABC target:** tight `-D` (min-delay mapping), recorded in provenance.
5. **Default target:** stays `ecp5-s6`.
6. **ice40 / gowin:** later (dropped from C9 for now).

## §6 Working rules

- No commits/pushes by the agent; owner handles git.
- Tool output to logs/work dirs (outside git); only fitted JSON is kept.
- Every SAT/solve use via `zuspec.synth.solve` (AGENTS.md) — not expected here.
- Update §0 after each step.
