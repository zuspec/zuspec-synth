"""Phase 1b: derived capability figures (latency_cycles, throughput) on variants."""
from zuspec.synth.explore.db import ExploreDB
from zuspec.synth.explore.space import Space


def test_derived_generator_and_builtins():
    sp = Space("x", {"params": {"A": {"domain": [0, 1, 2], "kind": "implementation"},
                                "B": {"domain": [0, 1, 2], "kind": "implementation"}},
                     "derived": {
                         "latency_cycles": "max(0 if t == 0 else 1 for t in (A, B))",
                         "throughput": "min(0.5 if t == 1 else 1.0 for t in (A, B))"}})
    assert sp.derived({"A": 0, "B": 0}) == {"latency_cycles": 0, "throughput": 1.0}
    assert sp.derived({"A": 1, "B": 2}) == {"latency_cycles": 1, "throughput": 0.5}


def test_variant_capability_stored_and_updated():
    db = ExploreDB(":memory:")
    did = db.design("d")
    v = db.variant(did, "sha", {"A": 1}, capability={"latency_cycles": 2})
    assert db.variant(did, "sha", {"A": 1}) == v      # no capability: unchanged
    cap = db.conn.execute("SELECT capability FROM variant WHERE id=?", (v,)).fetchone()[0]
    assert cap == '{"latency_cycles":2}'
    db.variant(did, "sha", {"A": 1}, capability={"latency_cycles": 3})
    cap = db.conn.execute("SELECT capability FROM variant WHERE id=?", (v,)).fetchone()[0]
    assert cap == '{"latency_cycles":3}'
