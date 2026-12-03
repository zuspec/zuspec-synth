"""The random Term generator (tests/gen/terms.py): coverage and solver round trip.

Each seeded term is evaluated by the Term library's constant folding and by
the dv-solve encoding (solve/bv.py); the two must agree.
"""
import random

import pytest

from gen.terms import CORE_OPS, WIDTHS, gen_term, ops_of, rand_value
from zuspec.synth.proc import term as T
from zuspec.synth.solve import BVEncoder, SAT

SEEDS = 200


def _case(seed):
    rng = random.Random(seed)
    w = rng.choice(WIDTHS)
    inputs = []
    t = gen_term(rng, w, rng.randint(1, 5), inputs)
    return rng, t, inputs


def _eval(t, env):
    r = T.substitute(t, {v: T.const(x, v.w) for v, x in env.items()})
    assert r.op == "const", f"did not fold: {r}"
    return r.val


def _solve(t, env):
    enc = BVEncoder()
    r = T.var("__r", t.w)
    for v, x in env.items():
        enc.assert_(T.eq(v, T.const(x, v.w)))
    enc.assert_(T.eq(r, t))
    st, model = enc.check()
    assert st == SAT, f"{t}: {st}"
    return model[r]


def test_deterministic():
    for seed in range(20):
        a, b = _case(seed)[1], _case(seed)[1]
        assert a is b                   # hash-consed: same seed, same term


def test_covers_every_op():
    seen = set()
    for seed in range(SEEDS):
        seen |= ops_of(_case(seed)[1])
    assert CORE_OPS <= seen, f"never generated: {sorted(CORE_OPS - seen)}"


@pytest.mark.parametrize("seed", range(SEEDS))
def test_eval_matches_solver(seed):
    rng, t, inputs = _case(seed)
    for _ in range(2):
        env = {v: rand_value(rng, v.w) for v in T.leaves(t) if v.op == "var"}
        assert _solve(t, env) == _eval(t, env), f"seed {seed}: {T.to_str(t)} env={env}"
