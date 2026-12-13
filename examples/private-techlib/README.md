# Example: a private target library for zuspec-synth

Characterize a cell library that can't be shipped with zuspec-synth, and
package the result so synthesis finds it by name. The open nangate45 PDK
stands in for the private one; see `docs/characterization.rst`,
"Characterizing a private library", for the full walk-through.

```sh
export ACME45_PDK=$IVPM_PACKAGES/openroad-pdk-nangate45   # your PDK root
pip install -e .                                          # registers the entry points
zsp-charact list                                          # acme45 (entry point acme)
zsp-charact run --techlib acme45 -j 8 -o src/acme_zsp_techlib/models
zsp-charact check acme45-typical
```

Then pass `target="acme45-typical"` where you would pass a built-in model.
Without installing, `ZSP_TECHLIB_PATH=src/acme_zsp_techlib/techlibs` and
`ZSP_DELAY_MODEL_PATH=src/acme_zsp_techlib/models` do the same.
