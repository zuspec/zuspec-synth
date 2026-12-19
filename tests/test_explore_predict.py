"""18.4: zuspec.synth.explore.predict on a tiny synthetic points set."""
import json

from zuspec.synth.explore import predict as P


def _pt(opts, area, period, paths, cyc=1.0, t=3.0):
    return {"opts": sorted(opts), "target": t, "area": area, "period": period, "cyc_p70": cyc,
            "check": "pass", "paths": [[g, 0.0, s, 1, g] for g, s in paths]}


def _write(tmp_path, pts):
    f = tmp_path / "p.jsonl"
    f.write_text("".join(json.dumps(p) + "\n" for p in pts))
    return str(f)


def test_overrides_from_names():
    assert P.overrides(["cstate:wr_sts.sts", "rate:wr_sts.b>sts"]) == [("cstate:wr_sts.sts", "rate:wr_sts.b>sts")]
    assert P.overrides(["norate:rd_data", "rate:rd_data.r>"]) != []
    assert P.overrides(["fix:11a", "rate:rd_addr.desc>ar"]) == []
    assert P.overrides(["slot1:rd_data.axis", "slot1:wr_eng.w"]) == []


def test_table_paths_and_loo(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "GROUPING", "exact")   # synthetic group names x, y
    # two independent groups x, y; move a shortens x by 0.5 ns, move b shortens y by 0.3 ns
    pts = []
    for i, (t, area0) in enumerate(((3.0, 1000.0), (3.2, 1100.0), (3.4, 1200.0))):
        x, y = -0.6, -0.4
        pts += [_pt([], area0, t - x, [("x", x), ("y", y)], t=t),
                _pt(["a"], area0 * 1.10, t - y, [("x", x + 0.5), ("y", y)], t=t),
                _pt(["b"], area0 * 0.95, t - x, [("x", x), ("y", y + 0.3)], t=t),
                _pt(["a", "b"], area0 * 1.05, t + 0.1 - (x + 0.5) - 0.1, [("x", x + 0.5), ("y", y + 0.3)], t=t)]
    m = P.Model(P.load(_write(tmp_path, pts)))
    base = m.pts[(frozenset(), 3.0)]
    r = m.predict(base, ["a", "b"])
    assert abs(r["area"] - 1050.0) < 6.0          # median over (base,+a) and (+b,+a+b) contexts
    assert r["period_model"] == "overlap%"            # 18.4b: whole-period overlap is the default
    assert r["period"] == r["period_pct"]
    assert abs(r["period_paths"] - (3.0 + 0.1)) < 1e-6    # worst group becomes x at -0.1
    rh = m.predict(base, ["a", "b"], hybrid=True)
    assert rh["period_model"] == "paths" and rh["period"] == rh["period_paths"]
    errs = m.loo()
    assert max(errs[""]["area"]) < 1e-6 if "" in errs else True
    pe = m.pair_eval()
    assert max(pe["errors"]["meas_area"]) < 1e-6


def test_group_keys():
    assert P._key_reg("wr e(wr_eng).run state in_left_cz3") == "wr e(wr_eng).run state in_left"
    assert P._key_reg("wr e(wr_eng).run state issue_aw_q_b") == P._key_reg("wr e(wr_eng).run state issue_aw_q_len")
    assert P._key_block("rd a(rd_addr).run port cmd ch cmd_a slot 0 .user") == "rd a(rd_addr) port"
    assert P._key_block("m_axi_rready") == "io"
