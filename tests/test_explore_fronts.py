"""Constrained picks in explore.fronts (phase-1b item 1b.2)."""
import pytest

from zuspec.synth.explore import fronts


def _pt(name, area, period, f3=True):
    s = {"area": area, "period": period, "time": period}
    p = {"name": name, "choices": {"X": name}, "F2": dict(s)}
    if f3:
        p["F3"] = dict(s)
    return p


def test_parse_target():
    n, b = fronts.parse_target("tp:throughput_min=1,aw_wait_max_max=0,period_max=sweep")
    assert n == "tp"
    assert b == [("throughput", "min", 1.0), ("aw_wait_max", "max", 0.0), ("period", "max", "sweep")]
    with pytest.raises(ValueError):
        fronts.parse_target("bad:throughput=1")


def test_constrained_least_area_meeting_targets():
    pts = [_pt("a", 10, 900), _pt("b", 12, 800), _pt("c", 12.1, 700), _pt("d", 20, 600, f3=False)]
    caps = {"a": {"throughput": 0.5, "latency_cycles": 1}, "b": {"throughput": 1.0, "latency_cycles": 1},
            "c": {"throughput": 1.0, "latency_cycles": 2}, "d": {"throughput": 1.0, "latency_cycles": 0}}
    _, b = fronts.parse_target("t:throughput_min=1")
    r = fronts.constrained(pts, "F3", 2.0, caps, b, 1000)
    assert r["best"]["name"] == "b" and [p["name"] for p in r["ties"]] == ["c"] and r["n"] == 2
    _, b = fronts.parse_target("t:latency_ps_max=1000,period_max=sweep")
    assert fronts.constrained(pts, "F3", 2.0, caps, b, 850)["best"]["name"] == "b"
    _, b = fronts.parse_target("t:latency_cycles_max=0")
    assert fronts.constrained(pts, "F3", 2.0, caps, b, 1000) is None
    assert fronts.constrained(pts, "F2", 2.0, caps, b, 1000)["best"]["name"] == "d"
