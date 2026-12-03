"""SAT/SMT questions from the synthesizer, answered by dv-solve.

``bv`` encodes word-level ``Term`` DAGs (``zuspec.synth.proc.term``) as
dv-solve bit-vector problems; ``session`` checks them under assumptions with
a time budget; ``cnf`` is the clause-level SAT of the AIG passes (seqcorr,
obsmerge), on dv-solve or pysat.
"""
from .bv import BVEncoder, UnsupportedTermOp, SAT, UNSAT, UNKNOWN
from .session import CheckResult, Session

__all__ = ["BVEncoder", "UnsupportedTermOp", "SAT", "UNSAT", "UNKNOWN",
           "CheckResult", "Session"]
