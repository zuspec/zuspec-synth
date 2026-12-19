import json

import pytest

from zuspec.synth.explore import manifest as M


def good():
    return {"design": "d", "protocol": "v1", "source": {"path": "src", "fixes": ["17a"]},
            "reference": {"name": "hand", "path": "ref"}, "tests": {"bench": "tb.sh", "li": "li.sh"},
            "t_star": [1.2, 1.5],
            "front": [{"t_star": 1.5, "tag": "a", "area": 169, "t70": 1.34, "protocol": "pre-v1"}]}


def test_valid():
    assert M.validate(good()) == []


@pytest.mark.parametrize("edit,msg", [
    (lambda m: m.pop("tests"), "missing key 'tests'"),
    (lambda m: m.update(protocol="v0"), "protocol"),
    (lambda m: m.update(moves=[]), "unknown key 'moves'"),
    (lambda m: m.update(t_star=[1.5, 1.2]), "ascending"),
    (lambda m: m["front"][0].update(t70=1.6), "misses"),
    (lambda m: m["front"][0].update(t_star=2.0), "not in t_star"),
    (lambda m: m["front"].append(dict(m["front"][0])), "second point"),
    (lambda m: m["tests"].pop("bench"), "needs bench"),
    (lambda m: m["front"][0].pop("protocol"), "protocol None"),
])
def test_errors(edit, msg):
    m = good(); edit(m)
    e = M.validate(m)
    assert any(msg in x for x in e), e


def test_load_defaults(tmp_path):
    p = tmp_path / "d.json"
    m = good(); del m["front"]
    p.write_text(json.dumps(m))
    r = M.load(str(p))
    assert r["platform"] == "sky130hd" and r["front"] == []
    m["protocol"] = "v9"; p.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        M.load(str(p))


def test_loop_records_protocol():
    from zuspec.synth.explore import loop
    assert loop.PROTOCOL == M.PROTOCOL == "v1"


def test_run_and_reference_points():
    m = good(); m["run"] = {"cmd": "loop --t70-max {t_star}", "env": {"A": "1"}, "hand": False}
    m["reference"]["points"] = [{"area": 217, "t70": 1.2, "protocol": "pre-v1"}]
    assert M.validate(m) == []
    m["run"]["cmd"] = "loop"
    assert any("{t_star}" in x for x in M.validate(m))
    m = good(); m["reference"]["points"] = [{"area": 217}]
    assert any("reference.points[0]" in x for x in M.validate(m))


def test_loop_section(tmp_path):
    m = good()
    m["loop"] = {"name": "refine_d", "points": "pts/p.jsonl", "table_dir": "/abs/t", "target": 0.8,
                 "cyc_bound": 1.4, "try_order": ["a.b"], "pre_order": []}
    assert M.validate(m) == []
    for bad, msg in (({"nope": 1}, "unknown key 'nope'"), ({"target": -1}, "loop.target"),
                     ({"try_order": "a"}, "loop.try_order"), ({"points": 3}, "loop.points")):
        e = M.validate(dict(good(), loop=bad))
        assert any(msg in x for x in e), e
    d = tmp_path / "explore" / "bench"; d.mkdir(parents=True)
    p = d / "d.json"; p.write_text(json.dumps(m))
    c = M.loop_config(str(p))
    assert c["points"] == str(tmp_path / "pts/p.jsonl") and c["table_dir"] == "/abs/t"
    assert c["try_order"] == ("a.b",) and c["pre_order"] == () and c["design"] == "d"
    assert c["platform"] == "sky130hd"
