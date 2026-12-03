Solving: SAT/SMT questions on dv-solve
======================================

``zuspec.synth.solve`` is the one place where the synthesizer asks a solver
a question: is this expression satisfiable, does this equality always hold,
what values make it fail. It encodes word-level ``Term`` DAGs
(``zuspec.synth.proc.term``) as dv-solve bit-vector problems and answers
``sat``, ``unsat`` or ``unknown``.

Boundary
--------

* **In:** 1-bit ``Term`` facts and assumptions over free ``var`` leaves.
  Arrays (``aread``/``awrite``) are removed first with
  ``term.expand_arrays``.
* **Out:** a :class:`~zuspec.synth.solve.CheckResult`: ``status``
  (``"sat"``, ``"unsat"``, ``"unknown"``), a ``model`` (``var`` leaf to
  value, when ``sat``), ``seconds`` and ``timed_out``.
* Nothing else in zuspec-synth imports ``dv_solve``. The adapter works at
  the bit-vector level: dv-solve 0.5.0's Python API has no AIG entry point.

Modules:

``bv``
   :class:`BVEncoder` maps Terms to a ``dv_solve.builder`` problem
   (``assert_``, ``encode``, ``finalize``, ``model``).
``session``
   :class:`Session`: facts, ``check(assumptions)``, ``prove(t)``
   (``check([not t])``: ``unsat`` means proved, ``sat`` gives a
   counterexample) and budgets.
``netlist``
   A ``proc.lower.Netlist``'s next-state cones. A register's output is a
   free input; its cone's root is ``reset ? init : next``; a wire read by a
   cone is a fact ``wire == <its term>``, so shared logic is encoded once.
   ``next_state_cones``, ``cone_session``, ``check_cone``, ``check_netlist``.

Op mapping
----------

Every Term op is mapped with exact widths: each word result is cast back to
the Term's width (``expr_cast(ref, w, unsigned)``), so dv-solve's own
widening never shows. Comparisons give dv-solve Booleans, wrapped as
``ite(c, 1'b1, 1'b0)``; a 1-bit Term used as a condition is ``t == 1'b1``.

============  ===============================================================
Term op       dv-solve encoding
============  ===============================================================
const         ``expr_const_wide(v, w)``
var           ``expr_var(id)``; one dv-solve var per (name, width)
slice         ``expr_extract(x, lo + w - 1, lo)``
concat        ``expr_concat(hi, lo, lo_width)``, left to right
not           ``UN_INVERT``, cast to ``w``
and/or/xor    ``BIN_BAND`` / ``BIN_BOR`` / ``BIN_BXOR``, chained, cast to ``w``
ite           ``expr_ite(cond, a, b)``
redor         ``x != 0``
redand        ``x == 2^w - 1``
redxor        xor of every bit (``expr_extract`` per bit)
eq            ``BIN_EQ``
ult           ``BIN_LT`` (unsigned operands)
slt           ``BIN_LT`` on operands cast to signed
add/sub/mul   ``BIN_ADD`` / ``BIN_SUB`` / ``BIN_MUL``, cast to ``w``
shl/lshr      ``BIN_LSHIFT`` / ``BIN_RSHIFT``; an amount of ``w`` or more gives 0
ashr          ``BIN_ASHR`` on the operand cast to signed; sign fill
aread         removed by ``expand_arrays`` before encoding
awrite        removed by ``expand_arrays`` before encoding
============  ===============================================================

Any other op raises :class:`UnsupportedTermOp`, never a wrong encoding.
``tests/test_solve_bv.py`` checks each op at widths 1, 7, 8, 33, 64 and 65
against the Term library's own constant folding.

Variable bounds: dv-solve 0.5.0 takes ``lo``/``hi`` as int64. A 64-bit
unsigned var is given ``hi = -1``, and a var wider than 64 bits
``hi = 2^63 - 1``; other values silently exclude values (a dv-solve bug,
worked around in ``BVEncoder.var_id``).

The ``unknown`` contract
------------------------

``unknown`` means "no information": the budget ran out or the solver
failed. A caller must treat it like a failed proof, never as ``unsat``:
a merge or rewrite that needs ``unsat`` is not done. ``model`` is ``None``
unless ``status`` is ``sat``.

Budgets
-------

``Session(timeout_s=...)`` sets the default budget of each check;
``check(..., timeout_s=...)`` overrides it (``None``: no budget). A check
with a budget runs in a forked child process, killed when the budget runs
out; the result is then ``unknown`` with ``timed_out=True``. The solver call
is a ctypes call that cannot be interrupted in-process, and dv-solve 0.5.0
has no conflict or time limit of its own.

dv-solve 0.5.0's ``check`` takes no assumptions either, so each check
builds a fresh problem from the session's facts and the assumptions: correct,
not incremental. Both limits are dv-solve feature requests.

Clause-level SAT: seqcorr and obsmerge
--------------------------------------

The AIG passes (``proc.seqcorr``, ``proc.obsmerge``) ask clause-level
questions: CNF over AIG literals, with activation literals as assumptions.
They get their solver from ``solve.cnf.cnf_solver(backend, clauses)``, which
has the part of pysat's ``Solver`` interface they use (``add_clause``,
``solve(assumptions=...)``, ``get_model``).

=============  ==============================================================
Backend        What it is
=============  ==============================================================
``dv-solve``   Default when python-sat is not installed. Each ``solve`` builds a fresh dv-solve problem: one
               1-bit var per CNF var, each clause an OR, assumptions as unit
               constraints. Clauses satisfied by a unit clause are dropped,
               so retired activation clauses cost nothing.
``pysat``      Default when python-sat is installed. CaDiCaL 1.5.3
               through python-sat, incremental. Optional:
               ``pip install zuspec-synth[pysat]``.
=============  ==============================================================

Pick one per lowering with ``LowerOptions(sat_solver="pysat")``, or for a
whole run with the environment variable ``ZS_SAT_SOLVER=pysat``. Both give
the same netlists (``tests/test_proc_obsmerge.py``
``test_backends_give_the_same_netlist``; the seqcorr and obsmerge tests run
on both). On DES (fw-des ``syn/sat_backend.py``, optimizer time, same SV
from both): rpc1 0.8 s pysat / 0.9 s dv-solve, rpc4 2.5 / 3.2 s, rpc8 23.8 /
9.4 s. New code must not import pysat directly. Per-query limits and
batching of ``seqcorr``, and rpc0 times on both: :doc:`optimizer`
("Sweeping").

Cost on DES
-----------

Checking every next-state cone of the lowered DES netlists (fw-des
``syn/solve_cones.py``): rpc1, 11 cones, 0.04 s in all; rpc8, 1.6 s; rpc0
(16 rounds in one cone), 5.4 s. Times include encoding.

Unbounded sequential equivalence
--------------------------------

``proc.seqequiv.prove(before, after)`` proves that *after* (a netlist after
optimization) drives every output and every port wire the same as *before*,
in every cycle, from reset, for every input sequence: not up to a bound.

It builds a miter (``build_miter``: both netlists on shared inputs, one
``eq_`` check bit per output and per wire both keep) and runs signal
correspondence (``proc.seqcorr.correspond``, van Eijk's method) on it.
Correspondence finds the signals that are equal, or constant, in every
reachable state, and proves the classes by induction together; the
equalities between the two sides' registers and internal signals are the
strengthening, so nothing is given by hand. If every check lands in the
constant-1 class the answer is ``equal``. Correspondence is incomplete: a
check left open makes ``prove`` run ``equiv.check_bounded`` from reset, which
returns ``differ`` with the inputs that show it, or ``unknown``.

``prove`` turns off seqcorr's per-query conflict limit and adaptive batch
(``pair_conf=0``, ``query_s=0``): a limit only splits batches and drops true
pairs, which a proof cannot afford. ``$ZS_SEQCORR_PAIR_CONF`` and
``$ZS_SEQCORR_QUERY_S`` still override. Register correspondence alone
(``nodes="flops"``, fast) is not enough after the optimizer: its registers
do not map one-to-one onto the originals.

``proc.seqequiv.prove_sby(before, after, workdir)`` asks the same question of
SymbiYosys (``abc pdr``, unbounded) as an independent check: the same miter,
emitted as Verilog, with each check asserted after reset. It returns
``"PASS"``, ``"FAIL"`` or sby's last line. Counterexample replay uses
boolector (``aigsmt``), since yices is often not installed.

On DES (fw-des ``syn/e4_prove.py``, run() netlist with the optimizer off
against on):

=========  ====================  ============================  =========================
Design     Register bits         ``prove``                     ``prove_sby`` (abc pdr)
=========  ====================  ============================  =========================
rpc1       254 -> 252            equal, 19.8 s                 PASS, 3.6 s
rpc4       253 -> 250            equal, 535 s                  PASS, 408 s
rpc0       68 -> 66              not done in 560 s             not done in 420 s
=========  ====================  ============================  =========================

A one-bit change on the optimized side's ``rsp_data`` is caught by both
(``differ`` at cycle 0; ``FAIL`` in under a second).

