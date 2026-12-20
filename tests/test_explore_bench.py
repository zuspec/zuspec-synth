import json
import sys

from zuspec.synth.explore import bench as B


def pt(tag, area, t70, check="pass", protocol="v1"):
    return {"tag": tag, "opts": [tag], "area": area, "t70": t70, "check": check, "protocol": protocol}


def test_best_point():
    pts = [pt("a", 200, 1.1), pt("b", 150, 1.3), pt("c", 100, 1.1, check="fail"), pt("d", 90, 1.0, protocol=None)]
    assert B.best_point(pts, 1.2)["tag"] == "a"
    assert B.best_point(pts, 1.5)["tag"] == "b"
    assert B.best_point(pts, 1.0) is None


def test_run_fake_loop(tmp_path):
    # fake loop: writes one point per T* into $POINTS (area falls as T* grows)
    fake = tmp_path / "fake.py"
    fake.write_text("import json, os, sys\nt = float(sys.argv[1])\n"
                    "open(os.environ['POINTS'], 'a').write(json.dumps({'tag': 'p%g' % t, 'opts': [], 'area': 100 / t,"
                    " 't70': t - 0.01, 'check': 'pass', 'protocol': 'v1'}) + '\\n')\n")
    m = {"design": "d", "protocol": "v1", "source": {"path": "s"}, "reference": {
         "name": "h", "path": "r", "points": [{"area": 90, "t70": 1.4}]}, "tests": {"bench": "tb"},
         "t_star": [1.0, 2.0], "front": [{"t_star": 2.0, "tag": "f", "area": 40, "t70": 1.9, "protocol": "pre-v1"}],
         "run": {"cmd": "%s %s {t_star}" % (sys.executable, fake), "env": {"X": 1}}}
    mp = tmp_path / "d.json"; mp.write_text(json.dumps(m))
    res = B.run(str(mp), out=str(tmp_path / "o"), root=str(tmp_path), log=lambda *a: None)
    r1, r2 = res["rows"]
    assert r1["met"] and r1["area"] == 100 and r1["ref"] is None and r1["any"]["tag"] == "p1"
    assert r2["area"] == 50 and r2["d_front_pct"] == 25.0 and r2["d_ref_pct"] == round(100 * (50 - 90) / 90, 2)
    assert r2["hand"] is False and r2["points"] == 1
    md = (tmp_path / "o" / "results.md").read_text()
    assert "| 2 | yes | p2 |" in md and "40 @ 1.900*" in md
    # rerun of one T* keeps the other row
    res = B.run(str(mp), t_stars=[1.0], out=str(tmp_path / "o"), root=str(tmp_path), log=lambda *a: None)
    assert [r["t_star"] for r in res["rows"]] == [1.0, 2.0]


def test_run_portfolio(tmp_path, monkeypatch):
    # fake portfolio: two inner runs (one duplicate point) and a portfolio.json in --out
    fake = tmp_path / "fakepf.py"
    fake.write_text("import json, os, sys\nt, o = float(sys.argv[1]), sys.argv[2]\nos.makedirs(o, exist_ok=True)\n"
                    "p = lambda a: json.dumps({'tag': 'v%g' % a, 'opts': [], 'area': a, 't70': t - 0.01,"
                    " 'check': 'pass', 'protocol': 'v1'}) + '\\n'\n"
                    "open(o + '/_plain_r0.points.jsonl', 'w').write(p(80) + p(70))\n"
                    "open(o + '/s_r0.points.jsonl', 'w').write(p(70) + p(60))\n"
                    "json.dump({'winner': 's', 'syntheses': 3, 'seconds': 123.0, 'note': ''}, open(o + '/portfolio.json', 'w'))\n")
    monkeypatch.setattr(B, "portfolio_cmd", lambda path, t, g, pfo, extra="": "%s %s %g %s" % (sys.executable, fake, t, pfo))
    m = {"design": "d", "protocol": "v1", "source": {"path": "s"}, "reference": {"name": "h", "path": "r", "points": []},
         "tests": {"bench": "tb"}, "t_star": [2.0], "run": {"cmd": "false {t_star}"}}
    mp = tmp_path / "d.json"; mp.write_text(json.dumps(m))
    res = B.run(str(mp), out=str(tmp_path / "o"), root=str(tmp_path), log=lambda *a: None, portfolio=str(tmp_path))
    r = res["rows"][0]
    assert r["rc"] == 0 and r["area"] == 60 and r["points"] == 3 and r["tool_s"] == 123.0
    assert r["portfolio"] == {"winner": "s", "syntheses": 3, "note": ""}
    assert "portfolio winner s, syntheses 3" in (tmp_path / "o" / "results.md").read_text()


def test_check_and_front():
    res = {"protocol": "v1", "rows": [
        {"t_star": 1.0, "any": {"tag": "a", "area": 101, "t70": 0.99}},
        {"t_star": 1.5, "any": {"tag": "b", "area": 80, "t70": 1.4}},
        {"t_star": 2.0, "any": None},
        {"t_star": 3.0, "any": {"tag": "c", "area": 500, "t70": 2.9}}]}
    m = {"front": [{"t_star": 1.0, "tag": "f1", "area": 100, "t70": 1.0, "protocol": "v1"},
                   {"t_star": 1.5, "tag": "f2", "area": 70, "t70": 1.4, "protocol": "v1"},
                   {"t_star": 2.0, "tag": "f3", "area": 60, "t70": 1.9, "protocol": "v1"},
                   {"t_star": 3.0, "tag": "f4", "area": 10, "t70": 2.0, "protocol": "pre-v1"}]}
    fails, notes = B.check(res, m, tol=0.01)
    assert [f.split(":")[0] for f in fails] == ["T* 1.5", "T* 2"]
    assert "not met" in fails[1] and any("not comparable" in n for n in notes)
    assert B.check(res, m, tol=0.2)[0] == ["T* 2: not met (front f3 60 @ 1.900)"]
    lines = B.front_lines(res)
    assert lines[0] == "  - {t_star: 1, tag: a, area: 101, t70: 0.990, protocol: v1}" and len(lines) == 3
