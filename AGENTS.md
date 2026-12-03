# zuspec-synth: rules for agents

- SAT/SMT goes through `zuspec.synth.solve` (docs/solving.rst). Word-level
  questions: `solve.Session` / `solve.BVEncoder`. Clause-level (CNF over AIG
  literals): `solve.cnf.cnf_solver(backend, clauses)`. No new direct
  `pysat` or `dv_solve` imports outside `zuspec/synth/solve/`.
- python-sat is an optional extra (`[pysat]`); the default backend is
  dv-solve. Tests that need pysat itself use `pytest.importorskip("pysat")`;
  tests of a SAT pass use the `sat_backend` fixture (tests/conftest.py) to
  run on both backends.
- Every optimizer pass is called through `proc.equiv.run_checked` in
  `lower.optimize()`, and its unit tests run it under
  `equiv.verify_passes()` (each change checked equivalent to its input;
  docs/optimizer.rst "Verifying a pass"). `ZSP_VERIFY_PASSES=1` runs a whole
  test suite or flow that way.
