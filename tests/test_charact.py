"""zuspec.synth.charact without the vendor tools: techlibs, flows, report
parsing, and a measurement read back from recorded tool output (``--reuse``)."""
import json
import os
import shutil

import pytest

from zuspec.synth import charact
from zuspec.synth.charact import report, targets, techlib
from zuspec.synth.charact.targets.nextpnr import NextpnrTarget
from zuspec.synth.proc import charact as proc_charact
from zuspec.synth.proc.delay import DelayModel

DATA = os.path.join(os.path.dirname(__file__), "data", "charact")


def test_builtin_techlib_loads():
    assert "ecp5-85k" in techlib.builtin_names()
    lib = techlib.load("ecp5-85k")
    assert lib["flow"] == "nextpnr" and lib["lut_k"] == 4
    c = techlib.corner(lib)
    assert c["name"] == "s6" and c["model"] == "ecp5-s6" and c["speed"] == 6
    assert techlib.corner(lib, "s8")["model"] == "ecp5-s8"
    with pytest.raises(ValueError, match="s6"):
        techlib.corner(lib, "s7")


def test_techlib_from_path_and_errors(tmp_path):
    p = tmp_path / "mine.yaml"
    p.write_text("format: zuspec.techlib\nversion: 1\nname: mine\nflow: nextpnr\n"
                 "corners: {fast: {}}\n")
    lib = techlib.load(str(p))
    assert techlib.corner(lib)["model"] == "mine-fast"
    with pytest.raises(ValueError, match="ecp5-85k"):
        techlib.load("no-such-lib")
    p.write_text("name: x\n")
    with pytest.raises(ValueError, match="zuspec.techlib"):
        techlib.load(str(p))


def test_flow_lookup(monkeypatch):
    assert targets.get("nextpnr") is NextpnrTarget

    class Mine(targets.Target):
        pass

    class EP:
        name, load = "mine", staticmethod(lambda: Mine)
    monkeypatch.setattr(targets, "entry_points",
                        lambda group: [EP] if group == targets.GROUP else [])
    assert targets.get("mine") is Mine
    with pytest.raises(ValueError, match=targets.GROUP):
        targets.get("other")


def test_nextpnr_report_split():
    with open(os.path.join(DATA, "add_8", "s6_seed1.json")) as fp:
        r = report.nextpnr(json.load(fp), 1)
    assert r["sink_ok"] and r["sink"].startswith("y_q")
    assert r["total"] == pytest.approx(r["logic"] + r["routing"] + r["clk_to_q"]
                                       + r["setup"])
    assert 0 < r["wire_in"] <= r["routing"] and 0 < r["wire_out"] <= r["routing"]
    assert report.nextpnr({"critical_paths": []}, 1) is None


def test_measure_from_recorded_output(tmp_path):
    shutil.copytree(DATA, tmp_path, dirs_exist_ok=True)
    model, rows = charact.characterize("ecp5-85k", "s6", ops="add:8", seeds=[1],
                                       work=str(tmp_path), reuse=True)
    r = rows["add:8"]
    assert r["sink_ok"] and r["area"] == 8 and r["cells"]["CCU2C"] == 4
    # the checked-in ecp5-s6 point for add:8 (median of seeds 1-5) equals seed 1's
    assert model["ops"]["add"]["points"] == [[8, 1063, 8]]
    assert model["name"] == "ecp5-s6" and model["lut_k"] == 4


def test_proc_charact_shim():
    assert proc_charact.design is charact.design and proc_charact.TECHLIB == "ecp5-85k"


def test_model_v2_written(tmp_path):
    shutil.copytree(DATA, tmp_path, dirs_exist_ok=True)
    model, _ = charact.characterize("ecp5-85k", "s6", ops="add:8", seeds=[1],
                                    work=str(tmp_path), reuse=True)
    assert model["format"] == "zuspec.delay-model" and model["version"] == 2
    assert model["target"] == {"kind": "fpga", "techlib": "ecp5-85k", "corner": "s6"}
    assert model["area_units"] == "lut4" and model["reg"] == {"area": 0}
    prov = model["provenance"]
    assert prov["tool"].startswith("zuspec.synth.charact ") and prov["flow"] == "nextpnr"
    assert prov["yosys"] == "0.71" and prov["seeds"] == [1] and prov["corner"] == {"speed": 6}
    assert len(prov["techlib_sha256"]) == 64
    assert model["distribution"] == "public"
    m = DelayModel.from_dict(model)
    assert m.version == 2 and m.op("add", 8) == (1063, 8)


def test_private_techlib_model(tmp_path):
    lib = techlib.load("ecp5-85k")
    with open(lib["_path"]) as fp:
        (tmp_path / "mylib.yaml").write_text(fp.read())
    shutil.copytree(DATA, tmp_path / "w")
    model, _ = charact.characterize(str(tmp_path / "mylib.yaml"), "s6", ops="add:8",
                                    seeds=[1], work=str(tmp_path / "w"), reuse=True)
    assert model["distribution"] == "private"


def test_model_v1_and_v2_same_numbers():
    v1 = DelayModel.load(os.path.join(DATA, "ecp5-s6-v1.json"))
    v2 = DelayModel.load("ecp5-s6")
    assert v1.version == 1 and v2.version == 2
    for f in ("clk_to_q", "setup", "wire", "margin", "units", "lut_k", "lut_delay",
              "area_units", "area_ref", "reg_area"):
        assert getattr(v1, f) == getattr(v2, f), f
    assert v1.ops == v2.ops
    assert v2.target["techlib"] == "ecp5-85k" and v2.provenance["seeds"] == [1, 2, 3, 4, 5]


def test_model_v2_fields_and_errors():
    base = {"name": "t", "units": "ps", "clk_to_q": 1, "setup": 0, "wire": 0,
            "ops": {"add": {"points": [[8, 10, 4]]}}}
    m = DelayModel.from_dict(dict(base, format="zuspec.delay-model", version=2,
                                  area_units="um2", area_ref=3.75, reg={"area": 20},
                                  gate={"area": [[2, 3.75], [4, 6.25]],
                                        "delay": [[2, 60], [3, 80], [4, 110]]}))
    assert m.area_units == "um2" and m.area_ref == 3.75 and m.reg_area == 20
    assert m.gate.points == [(2, 60, 3.75), (3, 80, 5.0), (4, 110, 6.25)]
    with pytest.raises(ValueError, match="version 3"):
        DelayModel.from_dict(dict(base, format="zuspec.delay-model", version=3))
    with pytest.raises(ValueError, match="format"):
        DelayModel.from_dict(dict(base, format="other", version=2))
    with pytest.raises(ValueError, match="format"):
        DelayModel.from_dict(dict(base, version=2))


@pytest.mark.parametrize("name", ["ecp5-s6", "ecp5-s8"])
def test_model_schema(name):
    jsonschema = pytest.importorskip("jsonschema")
    with open(os.path.join(os.path.dirname(charact.__file__), "schemas",
                           "delay-model.json")) as fp:
        schema = json.load(fp)
    with open(os.path.join(os.path.dirname(proc_charact.__file__), "..", "models",
                           f"{name}.json")) as fp:
        jsonschema.validate(json.load(fp), schema)


# --- model resolution (plan §2.5) --------------------------------------------

def _model(path, name, wire=7):
    d = json.load(open(os.path.join(DATA, "ecp5-s6-v1.json")))
    d["name"], d["wire"] = name, wire
    path.write_text(json.dumps(d))
    return path


def test_model_from_env_path(tmp_path, monkeypatch):
    from zuspec.synth.proc import delay
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    _model(a / "mine.json", "mine", wire=1)
    _model(b / "mine.json", "mine", wire=2)
    _model(b / "other.json", "other")
    monkeypatch.setenv("ZSP_DELAY_MODEL_PATH", os.pathsep.join([str(a), str(b)]))
    assert DelayModel.load("mine").wire == 1          # first directory wins
    assert DelayModel.load("other").name == "other"
    names = dict(delay.model_names())
    assert names["mine"].endswith(str(a)) and names["ecp5-s6"] == "built-in"
    monkeypatch.delenv("ZSP_DELAY_MODEL_PATH")
    with pytest.raises(ValueError, match="ZSP_DELAY_MODEL_PATH"):
        DelayModel.load("mine")


class _EP:
    def __init__(self, name, value):
        self.name, self.value = name, value

    def load(self):
        return self.value


def test_model_from_entry_point(tmp_path, monkeypatch):
    import importlib.metadata as md
    from zuspec.synth.proc import delay
    d = tmp_path / "pkg"
    d.mkdir()
    _model(d / "acme-ss.json", "acme-ss")
    m = _model(tmp_path / "x.json", "acme-tt")
    eps = {"zuspec.synth.delay_models": [_EP("dir", str(d)),
                                         _EP("map", lambda: {"acme-tt": m})]}
    monkeypatch.setattr(md, "entry_points", lambda group=None: eps.get(group, []))
    assert DelayModel.load("acme-ss").name == "acme-ss"
    assert DelayModel.load("acme-tt").name == "acme-tt"
    src = dict(delay.model_names())
    assert src["acme-ss"] == "entry point dir" and src["acme-tt"] == "entry point map"


def test_model_names_cannot_shadow_builtins(tmp_path, monkeypatch):
    from zuspec.synth.proc import delay
    _model(tmp_path / "ecp5-s6.json", "ecp5-s6", wire=12345)
    _model(tmp_path / "unit.json", "unit", wire=12345)
    monkeypatch.setenv("ZSP_DELAY_MODEL_PATH", str(tmp_path))
    assert DelayModel.load("ecp5-s6").wire != 12345
    assert DelayModel.load("unit").wire == 0
    assert dict(delay.model_names())["ecp5-s6"] == "built-in"
    # an explicit path still loads the file
    assert DelayModel.load(str(tmp_path / "ecp5-s6.json")).wire == 12345


def test_target_option_picks_models():
    from zuspec.synth.passes.run_lower import RunLowerOptions
    from zuspec.synth.proc.shape import Shape
    o = RunLowerOptions()
    assert o.target == "ecp5-s6" and o.retime_model is None and o.timing_model is None
    o = Shape(period_ns=5.0, retime=True).options("aig")
    assert o.target == "aig" and o.timing_model == "aig" and o.timing_period == 5000.0
    assert Shape().options("aig").timing_model is None


def test_list_shows_models(capsys):
    from zuspec.synth.charact.__main__ import main
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "ecp5-85k" in out and "ecp5-s6  (built-in)" in out


_LIB = ("format: zuspec.techlib\nversion: 1\nname: {name}\nflow: liberty\n"
        "corners: {{tt: {{liberty: [x.lib]}}}}\n")


def test_techlib_vars_expand(tmp_path, monkeypatch):
    p = tmp_path / "v.yaml"
    p.write_text(_LIB.format(name="v") + "pdk_root: ${IVPM_PACKAGES}/pdk\n"
                 "adder_map: ${TECHLIB_DIR}/add.v\nload_cell: ${ZSP_T_CELL}/A\n"
                 "synth: 'synth -top {top}'\n")
    monkeypatch.setenv("IVPM_PACKAGES", "/pk")
    monkeypatch.setenv("ZSP_T_CELL", "buf_4")
    lib = techlib.load(str(p))
    assert lib["pdk_root"] == "/pk/pdk" and lib["load_cell"] == "buf_4/A"
    assert lib["adder_map"] == os.path.join(str(tmp_path), "add.v")
    assert lib["synth"] == "synth -top {top}"
    assert techlib.path(lib, "lib/a.lib") == "/pk/pdk/lib/a.lib"
    monkeypatch.delenv("ZSP_T_CELL")
    with pytest.raises(ValueError, match="ZSP_T_CELL"):
        techlib.load(str(p))


def test_ivpm_packages_found_upward(tmp_path, monkeypatch):
    monkeypatch.delenv("IVPM_PACKAGES", raising=False)
    (tmp_path / "packages").mkdir()
    (tmp_path / "packages" / "packages.envrc").write_text("")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    assert techlib.ivpm_packages(str(sub)) == str(tmp_path / "packages")


def test_techlib_schema_errors(tmp_path):
    pytest.importorskip("jsonschema")
    p = tmp_path / "bad.yaml"
    p.write_text(_LIB.format(name="bad") + "kind: gpu\n")
    with pytest.raises(ValueError, match="kind"):
        techlib.load(str(p))


@pytest.mark.parametrize("name", ["ecp5-85k"])
def test_builtin_techlib_schema(name):
    jsonschema = pytest.importorskip("jsonschema")
    import yaml
    with open(techlib.SCHEMA) as fp:
        schema = json.load(fp)
    with open(techlib.find(name)) as fp:
        jsonschema.validate(yaml.safe_load(fp), schema)


def test_techlib_search_path_and_entry_points(tmp_path, monkeypatch):
    import importlib.metadata as md
    d = tmp_path / "env"
    d.mkdir()
    (d / "envlib.yaml").write_text(_LIB.format(name="envlib"))
    (d / "ecp5-85k.yaml").write_text(_LIB.format(name="shadow"))
    e = tmp_path / "ep"
    e.mkdir()
    (e / "eplib.yaml").write_text(_LIB.format(name="eplib"))
    monkeypatch.setenv("ZSP_TECHLIB_PATH", str(d))
    monkeypatch.setattr(md, "entry_points", lambda group=None: {
        "zuspec.synth.techlibs": [_EP("acme", str(e))]}.get(group, []))
    assert techlib.load("envlib")["name"] == "envlib"
    assert techlib.load("eplib")["name"] == "eplib"
    assert techlib.load("ecp5-85k")["name"] == "ecp5-85k"   # built-in not shadowed
    assert techlib.load(str(d / "ecp5-85k.yaml"))["name"] == "shadow"
    src = dict(techlib.names())
    assert src["ecp5-85k"] == "built-in" and src["eplib"] == "entry point acme"
    assert src["envlib"] == f"ZSP_TECHLIB_PATH:{d}"


def test_techlib_from_orfs(tmp_path, monkeypatch, capsys):
    from zuspec.synth.charact import orfs
    from zuspec.synth.charact.__main__ import main
    plat = os.path.join(DATA, "orfs-mini")
    monkeypatch.setenv("IVPM_PACKAGES", DATA)
    text, lib = orfs.draft(plat)
    assert lib["name"] == "sky130hd" and lib["pdk_root"] == "${IVPM_PACKAGES}/orfs-mini"
    assert lib["corners"] == {"tt": {"liberty": ["lib/sky130_fd_sc_hd__tt_025C_1v80.lib"]}}
    # += appends; ifeq blocks are skipped
    assert lib["dont_use"] == ["sky130_fd_sc_hd__probe_p_8", "sky130_fd_sc_hd__probe_n_8",
                               "sky130_fd_sc_hd__lpflow_bleeder_1", "sky130_fd_sc_hd__lpflow_*"]
    assert lib["tie"] == {"hi": "sky130_fd_sc_hd__conb_1/HI", "lo": "sky130_fd_sc_hd__conb_1/LO"}
    assert lib["driver_cell"] == "sky130_fd_sc_hd__buf_1"
    assert lib["load_cell"] == "sky130_fd_sc_hd__buf_4/A"
    assert lib["adder_map"] == "cells_adders_hd.v"
    assert lib["area_ref"] == "sky130_fd_sc_hd__nand2_1"
    assert lib["placement"] == {"tech_lef": "lef/sky130_fd_sc_hd.tlef",
                                "cell_lef": ["lef/sky130_fd_sc_hd_merged.lef"],
                                "site": "unithd", "rc": "setRC.tcl"}
    out = tmp_path / "sky130hd.yaml"
    assert main(["techlib-from-orfs", plat, "-o", str(out)]) == 0
    loaded = techlib.load(str(out))
    assert loaded["pdk_root"] == os.path.join(DATA, "orfs-mini")
    assert techlib.path(loaded, "lib/x.lib") == os.path.join(DATA, "orfs-mini", "lib", "x.lib")
    assert techlib.corner(loaded)["model"] == "sky130hd-tt"
    assert out.read_text() == text


def test_run_tier_overrides_techlib(tmp_path, monkeypatch):
    from zuspec.synth.charact import __main__ as cli
    p = tmp_path / "t.yaml"
    p.write_text("format: zuspec.techlib\nversion: 1\nname: t\nflow: liberty\ntier: place\n"
                 "corners: {tt: {liberty: [x.lib], tier: place}, ff: null}\n")
    seen = {}
    monkeypatch.setattr(charact, "characterize",
                        lambda lib, corner, **kw: (seen.update(lib=lib), ({}, {}))[1])
    with pytest.raises(SystemExit):
        cli.main(["run", "--techlib", str(p), "--tier", "synth", "--reuse", "-o", str(tmp_path)])
    lib = seen["lib"]
    assert lib["tier"] == "synth" and techlib.corner(lib, "tt")["tier"] == "synth"
    with pytest.raises(SystemExit):
        cli.main(["run", "--techlib", str(p), "--tier", "route"])


# -- ASIC flow (targets/liberty.py); the reports were made with OpenSTA 3.2.0 /
# OpenROAD on sky130hd tt (add:8)

def test_sta_text_split():
    with open(os.path.join(DATA, "sta-add8-place.txt")) as fp:
        r = report.sta_text(fp.read(), 1)
    assert r["sink"] == "_24_" and r["sink_ok"]
    assert r["clk_to_q"] == pytest.approx(0.3179) and r["setup"] == pytest.approx(0.1191)
    assert r["total"] == pytest.approx(2.7088 + 0.1191, abs=1e-3)
    assert 0 < r["wire_in"] < 0.01 and 0 <= r["wire_out"] < 0.01
    assert r["cells"] > 1
    assert report.sta_text("No paths found.\n", 1) is None


def test_sta_json_split():
    with open(os.path.join(DATA, "sta-add8.json")) as fp:
        rep = json.load(fp)
    r = report.sta_json(rep, 2, yq={"_24_"})
    assert r["seed"] == 2 and r["sink"] == "_24_" and r["sink_ok"]
    assert r["clk_to_q"] == pytest.approx(0.289) and r["setup"] == pytest.approx(0.118)
    assert r["total"] == pytest.approx(2.6 + 0.118)
    assert r["wire_in"] == pytest.approx(0) and r["wire_out"] == pytest.approx(0)
    assert not report.sta_json(rep, 2, yq={"_99_"})["sink_ok"]
    assert report.sta_json({"checks": []}, 1) is None


def test_liberty_area():
    lib = os.path.join(DATA, "mini.lib")
    assert report.liberty_area(lib, "x_nand2_1") == pytest.approx(3.7536)
    assert report.liberty_area(lib, "x_inv_1") == pytest.approx(2.5)
    assert report.liberty_area(lib, "x_nor2_1") is None


def _sky130(monkeypatch, tier=None):
    from zuspec.synth.charact.targets.liberty import LibertyTarget
    monkeypatch.setenv("IVPM_PACKAGES", "/pk")
    lib = techlib.load("sky130hd")
    if tier:
        lib["tier"] = tier
    assert targets.get("liberty") is LibertyTarget
    return LibertyTarget(lib, techlib.corner(lib))


def test_liberty_scripts(monkeypatch):
    t = _sky130(monkeypatch, "synth")
    assert t.tools == ("yosys", "sta")
    assert t.libs == ["/pk/openroad-pdk-sky130/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"]
    ys = t.synth_script()
    assert "submod -name op_core @op" in ys and "abc -D 1000 -liberty /pk/" in ys
    assert "-dont_use sky130_fd_sc_hd__probe_p_8" in ys and "hilomap -singleton" in ys
    # as ORFS: full adders extracted from the gate netlist
    assert ys.index("synth -top char_top -run fine:check") < ys.index("extract_fa")
    tcl = t.sta_script(1)
    assert "global_placement" not in tcl and "report_checks" in tcl and "zsp-yq" in tcl
    t = _sky130(monkeypatch)
    assert t.tier == "place" and t.tools == ("yosys", "openroad")
    tcl = t.sta_script(3)
    assert "read_lef /pk/openroad-pdk-sky130/sky130hd/lef/sky130_fd_sc_hd.tlef" in tcl
    assert "-random_seed 3" in tcl and "estimate_parasitics -placement" in tcl
    assert "source /pk/openroad-pdk-sky130/sky130hd/setRC.tcl" in tcl
    assert tcl.index("global_placement") < tcl.index("repair_design") < tcl.index("report_checks")
    with pytest.raises(ValueError, match="tier"):
        _sky130(monkeypatch, "route")


def test_fit_asic_charges_slow_launch_to_op():
    from zuspec.synth.charact.fit import fit
    run = lambda c2q: {"clk_to_q": c2q, "setup": 0.1, "wire_in": 0, "wire_out": 0}
    rows = {f"add:{x}": {"runs": [run(0.3)], "op_ns": 1.0, "area": 10} for x in (8, 16)}
    rows["mux:4"] = {"runs": [run(1.3)], "op_ns": 0.5, "area": 20}
    corner = {"name": "tt", "model": "m"}
    asic = fit(rows, {"name": "l", "kind": "asic"}, corner, [1])
    assert asic["clk_to_q"] == 300 and asic["ops"]["ite"]["points"] == [[4, 1500, 20]]
    fpga = fit(rows, {"name": "l", "kind": "fpga"}, corner, [1])
    assert fpga["ops"]["ite"]["points"] == [[4, 500, 20]]


def test_fit_mux1_is_ite1():
    from zuspec.synth.charact.fit import fit
    from zuspec.synth.charact.targets.liberty import LibertyTarget
    run = {"clk_to_q": 0.3, "setup": 0.1, "wire_in": 0, "wire_out": 0}
    rows = {f"mux1:{x}": {"runs": [run], "op_ns": 0.1 * x, "area": x} for x in (2, 4)}
    m = fit(rows, {"name": "l", "kind": "asic"}, {"name": "tt", "model": "m"}, [1])
    assert m["ops"]["ite1"] == {"by": "inputs", "scale": "log2",
                                "points": [[2, 200, 2], [4, 400, 4]]}
    assert "mux1" in LibertyTarget.extra_ops and not NextpnrTarget.extra_ops
    assert "ite1" in DelayModel.load("sky130hd-tt").ops


def test_liberty_area_from_stat(tmp_path):
    from zuspec.synth.charact.targets.liberty import LibertyTarget
    lib = {"name": "mini", "flow": "liberty", "tier": "synth", "area_ref": "x_nand2_1",
           "_path": os.path.join(DATA, "mini.yaml")}
    t = LibertyTarget(lib, {"name": "tt", "liberty": ["mini.lib"]})
    shutil.copy(os.path.join(DATA, "stat-liberty-add8.json"), tmp_path / "stat.json")
    area, cells = t.area(str(tmp_path), [8, 8], 8)
    with open(tmp_path / "stat.json") as fp:
        um2 = json.load(fp)["modules"]["\\op_core"]["area"]
    assert area == pytest.approx(um2 / 3.7536, abs=1e-3)
    assert "sky130_fd_sc_hd__dfxtp_1" not in cells and sum(cells.values()) > 0


def test_reg_area_from_reg_cell():
    from zuspec.synth.charact.fit import fit
    from zuspec.synth.charact.targets.liberty import LibertyTarget
    lib = {"name": "mini", "flow": "liberty", "tier": "synth", "area_ref": "x_nand2_1",
           "_path": os.path.join(DATA, "mini.yaml")}
    t = LibertyTarget(lib, {"name": "tt", "liberty": ["mini.lib"]})
    assert t.reg_area() is None                      # no reg_cell: unknown
    t = LibertyTarget(dict(lib, reg_cell="x_inv_1"), {"name": "tt", "liberty": ["mini.lib"]})
    assert t.reg_area() == round(2.5 / 3.7536, 3)
    run = {"clk_to_q": 0.3, "setup": 0.1, "wire_in": 0, "wire_out": 0}
    rows = {"xor:2": {"runs": [run], "op_ns": 0.1, "area": 1}}
    m = fit(rows, {"name": "l", "kind": "asic", "reg_area": 2}, {"name": "tt", "model": "m"},
            [1], reg_area=t.reg_area())
    assert m["reg"]["area"] == t.reg_area()
    assert DelayModel.load("sky130hd-tt").reg_area > 5     # dfxtp_1 in nand2_1


def _sky130_tools():
    if not (shutil.which("yosys") and shutil.which("sta")):
        return None
    try:
        lib = techlib.load("sky130hd")
    except Exception:
        return None
    t = targets.get("liberty")
    return lib if os.path.isfile(t(dict(lib, tier="synth"), techlib.corner(lib)).libs[0]) else None


@pytest.mark.skipif(_sky130_tools() is None,
                    reason="needs yosys, sta and the openroad-pdk-sky130 package")
def test_liberty_flow_sky130hd(tmp_path):
    lib = dict(_sky130_tools(), tier="synth")
    model, rows = charact.characterize(lib, ops="add:8,eq:8", seeds=[1], work=str(tmp_path))
    assert rows["add:8"]["sink_ok"] and rows["eq:8"]["sink_ok"]
    assert 0 < rows["eq:8"]["op_ns"] < rows["add:8"]["op_ns"]
    assert model["name"] == "sky130hd-tt" and model["area_units"] == "nand2"
    assert model["provenance"]["tier"] == "synth" and model["provenance"]["yosys"]


# ---------------------------------------------------------------- check / compare / backtest
def _model_file(tmp_path, name="m", **kw):
    d = {"format": "zuspec.delay-model", "version": 2, "name": name, "units": "ps",
         "clk_to_q": 300, "setup": 100, "wire": 0, "area_units": "nand2", "area_ref": 4,
         "reg": {"area": 5}, "provenance": {"seeds": [1]},
         "ops": {"add": {"by": "width", "points": [[8, 1000, 80], [16, 2000, 160]]},
                 "xor": {"by": "fanin", "points": [[2, 100, 10], [4, 200, 20]]}}}
    d.update(kw)
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(d))
    return str(p)


def test_check_builtin_models_load():
    from zuspec.synth.charact import util
    for name in ("ecp5-s6", "ecp5-s8", "sky130hd-tt"):
        assert not [t for lv, t in util.check(name) if lv == "error"], name


def test_check_finds_problems(tmp_path):
    from zuspec.synth.charact import util
    p = _model_file(tmp_path, units="furlongs", provenance={},
                    ops={"add": {"by": "width", "points": [[8, 2000, 80], [16, 1000, 60]]}})
    got = " | ".join(f"{lv}: {t}" for lv, t in util.check(p))
    assert "error: units 'furlongs'" in got
    assert "warn: no provenance" in got
    assert "add: delay falls" in got and "add: area falls" in got
    # the CLI exits non-zero on an error
    from zuspec.synth.charact.__main__ import main
    assert main(["check", p]) == 1
    assert main(["check", _model_file(tmp_path, name="ok")]) == 0


def test_compare_ratios(tmp_path):
    from zuspec.synth.charact import util
    a = _model_file(tmp_path, name="a")
    b = _model_file(tmp_path, name="b", units="ns", clk_to_q=0.6,
                    ops={"add": {"by": "width", "points": [[8, 0.5, 40]]}})
    rows, only = util.compare(a, b)
    by = {(op, x): (d, ar) for op, x, d, ar in rows}
    assert by[("clk_to_q", None)][0] == pytest.approx(2.0)     # 0.6 ns over 300 ps
    assert by[("add", 8)] == (pytest.approx(0.5), pytest.approx(0.5))
    assert by[("add", 16)][0] == pytest.approx(0.25)          # b's one point, held flat
    assert only == ["xor"]


def test_backtest_netlist_vs_result(tmp_path):
    import pickle
    from zuspec.synth.charact import util
    from zuspec.synth.proc import term as T
    from zuspec.synth.proc.lower import Netlist, Reg
    from zuspec.synth.proc.shape import estimate
    nl = Netlist("m", [("a", 8), ("b", 8)], [], [Reg("r", 8, 0, T.add(T.var("a", 8),
                 T.var("r", 8)))], [], [], "clk", "rst")
    pk = tmp_path / "nl.pkl"
    pk.write_bytes(pickle.dumps(nl))
    m = _model_file(tmp_path)
    e = estimate(nl, DelayModel.load(m), input_delay=float("-inf"))
    r = util.backtest(m, str(pk), {"period_ns": e.period_ns * 2, "area_um2": e.area * 4 / 2})
    assert r["period_ns"]["model"] == e.period_ns and r["period_ns"]["error"] == -0.5
    assert r["area_um2"]["error"] == 1.0 and r["ff"] == 8
    from zuspec.synth.charact.__main__ import main
    assert main(["backtest", "--model", m, "--netlist", str(pk), "--period-ns", "1"]) == 0


def test_dvflow_task(tmp_path):
    pytest.importorskip("dv_flow.mgr")
    import asyncio
    import types
    from zuspec.synth.charact.task import Characterize
    shutil.copytree(DATA, tmp_path / "w")
    p = types.SimpleNamespace(techlib="ecp5-85k", corner="s6", tier="", ops=["add:8"],
                              seeds=[1], j=1, work=str(tmp_path / "w"), reuse=True)
    rundir = str(tmp_path / "run")
    inp = types.SimpleNamespace(params=p, rundir=rundir, name="charact")
    r = asyncio.run(Characterize(None, inp))
    assert r.status == 0
    assert [(fs.filetype, fs.files) for fs in r.output] == [
        ("delayModel", ["ecp5-s6.json"]), ("text", ["measure-s6.json", "charact.log"])]
    m = DelayModel.load(os.path.join(rundir, "ecp5-s6.json"))
    assert m.op("add", 8) == (1063, 8)
    p.corner = "nope"
    r = asyncio.run(Characterize(None, inp))
    assert r.status == 1 and "nope" in r.markers[0].msg


def test_builtin_sky130hs():
    from zuspec.synth.charact import util
    lib = techlib.load("sky130hs")
    assert techlib.corner(lib)["model"] == "sky130hs-tt"
    hs = DelayModel.load("sky130hs-tt")
    assert hs.target["techlib"] == "sky130hs" and hs.area_units == "nand2"
    assert not [m for lvl, m in util.check("sky130hs-tt") if lvl == "error"]
    # high-speed cells: every op faster than high-density, area in nand2 units about the same
    rows, only = util.compare("sky130hd-tt", "sky130hs-tt")
    ops = [r for r in rows if r[1] is not None]
    assert not only and ops and all(d < 0.95 for _, _, d, _ in ops)
    assert all(0.9 < a < 1.25 for _, _, _, a in ops if a)


def test_builtin_nangate45():
    from zuspec.synth.charact import util
    lib = techlib.load("nangate45")
    assert techlib.corner(lib)["model"] == "nangate45-typical"
    ng = DelayModel.load("nangate45-typical")
    assert ng.target["techlib"] == "nangate45" and ng.area_units == "nand2"
    assert not [m for lvl, m in util.check("nangate45-typical") if lvl == "error"]
    # 45 nm: every op well under half sky130hd's delay; nand2-unit area within 0.7-1.3x
    rows, only = util.compare("sky130hd-tt", "nangate45-typical")
    ops = [r for r in rows if r[1] is not None]
    assert not only and ops and all(d < 0.5 for _, _, d, _ in ops)
    assert all(0.7 < a < 1.3 for _, _, _, a in ops if a)


def test_builtin_gf180(monkeypatch):
    from zuspec.synth.charact import util
    from zuspec.synth.charact.targets.liberty import LibertyTarget
    monkeypatch.setenv("IVPM_PACKAGES", "/pk")
    lib = techlib.load("gf180")
    assert techlib.corner(lib)["model"] == "gf180-tt"
    # setRC.tcl reads ORFS's METAL_OPTION and CORNER; each corner sets its own
    tcl = LibertyTarget(lib, techlib.corner(lib, "ss")).sta_script(1)
    assert "set ::env(CORNER) {WC}" in tcl and "set ::env(METAL_OPTION) {5LM_1TM}" in tcl
    assert tcl.index("set ::env(CORNER)") < tcl.index("source /pk/openroad-pdk-gf180/setRC.tcl")
    gf = DelayModel.load("gf180-tt")
    assert gf.target["techlib"] == "gf180" and gf.area_units == "nand2"
    assert not [m for lvl, m in util.check("gf180-tt") if lvl == "error"]
    # 180 nm, 5 V: no op faster than sky130hd's; nand2-unit area 0.9-2x (no _1 cells)
    rows, only = util.compare("sky130hd-tt", "gf180-tt")
    ops = [r for r in rows if r[1] is not None]
    assert not only and ops and all(d > 0.95 for _, _, d, _ in ops)
    assert all(0.9 < a < 2.0 for _, _, _, a in ops if a)


def test_builtin_ihp_sg13g2():
    from zuspec.synth.charact import util
    lib = techlib.load("ihp-sg13g2")
    assert techlib.corner(lib)["model"] == "ihp-sg13g2-typ"
    assert {"slow", "fast"} < set(lib["corners"])
    m = DelayModel.load("ihp-sg13g2-typ")
    assert m.target["techlib"] == "ihp-sg13g2" and m.area_units == "nand2"
    assert not [x for lvl, x in util.check("ihp-sg13g2-typ") if lvl == "error"]
    # 130 nm, 1.2 V: no op slower than sky130hd's (0.37-1.0x); nand2-unit area 0.4-1.1x
    rows, only = util.compare("sky130hd-tt", "ihp-sg13g2-typ")
    ops = [r for r in rows if r[1] is not None]
    assert not only and ops and all(d < 1.1 for _, _, d, _ in ops)
    assert all(0.4 < a < 1.1 for _, _, _, a in ops if a)


def test_builtin_asap7():
    from zuspec.synth.charact import util
    lib = techlib.load("asap7")
    assert techlib.corner(lib)["model"] == "asap7-tt"
    assert {"ss", "ff"} < set(lib["corners"])
    m = DelayModel.load("asap7-tt")
    assert m.target["techlib"] == "asap7" and m.area_units == "nand2"
    assert isinstance(m.area_ref, float) and m.area_ref < 0.2   # NAND2xp33, µm²
    assert not [x for lvl, x in util.check("asap7-tt") if lvl == "error"]
    # 7 nm, ps liberty: every op 0.05-0.35x sky130hd's; nand2-unit area 0.6-1.6x
    rows, only = util.compare("sky130hd-tt", "asap7-tt")
    ops = [r for r in rows if r[1] is not None]
    assert not only and ops and all(0.05 < d < 0.35 for _, _, d, _ in ops)
    assert all(0.6 < a < 1.6 for _, _, _, a in ops if a)


def test_example_private_techlib(monkeypatch):
    # examples/private-techlib: its YAML resolves by name, its pyproject's
    # entry points name the package's directory functions
    import importlib
    import sys
    import tomllib
    ex = os.path.join(os.path.dirname(__file__), "..", "examples", "private-techlib")
    monkeypatch.syspath_prepend(os.path.join(ex, "src"))
    sys.modules.pop("acme_zsp_techlib", None)
    pkg = importlib.import_module("acme_zsp_techlib")
    monkeypatch.setenv("ZSP_TECHLIB_PATH", pkg.techlibs())
    monkeypatch.setenv("ACME45_PDK", "/pdk/nangate45")
    lib = techlib.load("acme45")
    assert lib["flow"] == "liberty" and lib["pdk_root"] == "/pdk/nangate45"
    assert techlib.corner(lib)["model"] == "acme45-typical"
    assert os.path.isdir(pkg.models())
    with open(os.path.join(ex, "pyproject.toml"), "rb") as f:
        eps = tomllib.load(f)["project"]["entry-points"]
    assert eps["zuspec.synth.techlibs"]["acme"] == "acme_zsp_techlib:techlibs"
    assert eps["zuspec.synth.delay_models"]["acme"] == "acme_zsp_techlib:models"


def test_yq_braced_tcl_names():
    # ORFS names flops `y_q[0]$_DFF_P_`; OpenSTA prints them as a braced Tcl list
    from zuspec.synth.charact import report
    assert report._yq("zsp-yq: {y_q[0]$_DFF_P_} {y_q[1]$_DFF_P_} y_q_reg\n") == {
        "y_q[0]$_DFF_P_", "y_q[1]$_DFF_P_", "y_q_reg"}


def test_orfs_target_registered():
    from zuspec.synth.charact import targets
    assert targets.get("orfs").__name__ == "OrfsTarget"


def test_orfs_extra_ops_designs():
    # the 3.2b grid: only the orfs target measures it; every design elaborates
    from zuspec.synth.charact import ops, targets
    from zuspec.synth.charact.targets.liberty import LibertyTarget
    orfs = targets.get("orfs")
    assert {"mul8", "addc", "addw", "mac", "addult", "pp4"} <= set(orfs.extra_ops)
    assert "mac" not in LibertyTarget.extra_ops
    assert ops.design("mul4", 16)[1:] == ([16, 4], 20)
    assert ops.design("addc", 8)[1:] == ([8, 8, 1], 8)
    assert ops.design("pp8", 32)[1:] == ([32, 8, 32], 32)
    assert ("addw", 20) in ops.select("", orfs.extra_ops)
    assert ("mac", 8) not in ops.select("", LibertyTarget.extra_ops)


def test_fit_merges_accumulator_adds():
    from zuspec.synth.charact.fit import fit
    run = {"clk_to_q": 0.3, "setup": 0.1, "wire_in": 0, "wire_out": 0}
    rows = {f"add:{x}": {"runs": [run], "op_ns": 0.01 * x, "area": x} for x in (16, 32)}
    rows["addw:24"] = {"runs": [run], "op_ns": 0.24, "area": 24}
    rows["mac:8"] = {"runs": [run], "op_ns": 0.5, "area": 50}
    m = fit(rows, {"name": "l", "kind": "asic"}, {"name": "tt", "model": "m"}, [1])
    assert [p[0] for p in m["ops"]["add"]["points"]] == [16, 24, 32]
    assert "addw" not in m["ops"]
    assert m["ops"]["mac"] == {"by": "width", "points": [[8, 500, 50]]}
