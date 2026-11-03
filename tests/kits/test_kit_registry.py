"""zuspec.synth.kits: the kit and shell-map formats and KitRegistry
(fw-hdl Phase 1 R1-R6)."""
import copy

import pytest
import yaml

from zuspec.synth.kits import (XLS_PIN_STYLE, KitError, KitRegistry, ProtocolSpec,
                               check_ports, kit_from_dict, schema, shell_map_from_dict)

RV = {
    "format": "zuspec.kit", "version": 1, "kit": "rv", "protocol": "rv",
    "transactors": [
        {"api": "rv_initiator_if", "endpoint": "port", "module": "rv_initiator_xtor",
         "params": {"T": "$T"}, "if_path": "u_if", "bridge": "rv_initiator_bridge #($T)",
         "ports": {"data": "data", "valid": "valid", "ready": "ready"},
         "directions": {"data": "out", "valid": "out", "ready": "in"},
         "pins": {"data": "${ep}", "valid": "${ep}_valid", "ready": "${ep}_ready"},
         "method": "send", "mirror": "rv_target_xtor"},
        {"api": "rv_target_if", "endpoint": "export", "module": "rv_target_xtor",
         "params": {"T": "$T"}, "if_path": "u_if", "bridge": "rv_target_bridge #($T)",
         "ports": {"data": "data", "valid": "valid", "ready": "ready"},
         "directions": {"data": "in", "valid": "in", "ready": "out"},
         "pins": {"data": "${ep}", "valid": "${ep}_valid", "ready": "${ep}_ready"},
         "method": "put"}],
    "adapters": [
        {"from": {"api": "put_if", "endpoint": "port"}, "to": {"api": "rv_initiator_if"},
         "bridge": "put_to_rv_bridge #($T)", "method": "put"},
        {"from": {"api": "get_if", "endpoint": "port"},
         "to": {"api": "rv_target_if", "endpoint": "export"},
         "bridge": "get_from_rv_bridge #($T)", "method": "get"}],
}
PUT = {
    "format": "zuspec.kit", "version": 1, "kit": "put", "protocol": "put",
    "transactors": [
        {"api": "put_if", "endpoint": "port", "module": "put_xtor_if", "params": {"T": "$T"},
         "bridge": "put_xtor_bridge #($T)", "ports": {"data": "out"},
         "directions": {"data": "out"}, "pins": {"data": "${ep}"}, "method": "put",
         "registered": True, "flow_control": "none"}],
}


def reg(*kits):
    return KitRegistry(kits=[kit_from_dict(copy.deepcopy(k), k["kit"]) for k in kits])


def smap(**kw):
    return shell_map_from_dict({"format": "zuspec.shell-map", "version": 1, **kw})


# -- formats --------------------------------------------------------------

def test_schemas_validate_descriptors_and_maps():
    jsonschema = pytest.importorskip("jsonschema")
    for k in (RV, PUT):
        jsonschema.validate(k, schema("zuspec.kit"))
    m = {"format": "zuspec.shell-map", "version": 1, "top": "pkt_engine",
         "defaults": {"put_if": {"kit": "rv"}}, "endpoints": {"dbg": {"omit": True},
                                                            "out": {"pins": {"valid": "ov"}}},
         "clocks": {"core": {"clock": "clk", "reset": "rst_n", "active_low": True}},
         "pin_style": "xls"}
    jsonschema.validate(m, schema("zuspec.shell-map"))
    bad = copy.deepcopy(RV)
    bad["transactors"][0]["endpoint"] = "socket"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema("zuspec.kit"))
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**m, "pin_style": "vhdl"}, schema("zuspec.shell-map"))


@pytest.mark.parametrize("edit, msg", [
    (lambda d: d.update(version=2), "version 2"),
    (lambda d: d.update(format="zuspec.kitt"), "format"),
    (lambda d: d["transactors"][0].pop("method"), "missing 'method'"),
    (lambda d: d["transactors"][0].update(endpoint="socket"), "endpoint 'socket'"),
    (lambda d: d["transactors"][0]["directions"].update(valid="sideways"), "directions.valid"),
    (lambda d: d["adapters"][0]["to"].update(api="nope_if"), "does not serve"),
])
def test_loader_names_the_problem(edit, msg):
    d = copy.deepcopy(RV)
    edit(d)
    with pytest.raises(KitError, match=msg):
        kit_from_dict(d, "rv_kit.yaml")


def test_load_path_finds_kit_files(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "rv_kit.yaml").write_text(yaml.safe_dump(RV))
    (tmp_path / "put_kit.yaml").write_text(yaml.safe_dump(PUT))
    (tmp_path / "notes.yaml").write_text("not: a kit\n")
    r = KitRegistry([str(tmp_path)])
    assert sorted(r.kits) == ["put", "rv"]
    with pytest.raises(KitError, match="defined twice"):
        r.load_path(str(tmp_path / "put_kit.yaml"))


# -- resolution order (override > default > exact > adapter) ---------------

def test_exact_beats_adapter():
    r = reg(RV, PUT)
    res = r.resolve("put_if", "port", ["led_t"], endpoint="led")
    assert (res.source, res.kit, res.bridge) == ("exact", "put", "put_xtor_bridge #(led_t)")
    assert res.pins == {"data": "led"} and res.params == {"T": "led_t"}


def test_adapter_when_no_exact_kit():
    res = reg(RV).resolve("put_if", "port", ["pkt_t"], endpoint="out")
    assert (res.source, res.kit, res.module) == ("adapter", "rv", "rv_initiator_xtor")
    assert res.bridge == "put_to_rv_bridge #(pkt_t)"
    assert res.pins == {"data": "out", "valid": "out_valid", "ready": "out_ready"}
    get = reg(RV).resolve("get_if", "port", ["pkt_t"], endpoint="in")
    assert (get.module, get.bridge) == ("rv_target_xtor", "get_from_rv_bridge #(pkt_t)")


def test_default_beats_exact_and_override_beats_default():
    r = reg(RV, PUT)
    m = smap(defaults={"put_if": {"kit": "rv"}}, endpoints={"led": {"kit": "put"}})
    assert r.resolve("put_if", "port", ["t"], m, endpoint="out").source == "default"
    assert r.resolve("put_if", "port", ["t"], m, endpoint="out").kit == "rv"
    led = r.resolve("put_if", "port", ["t"], m, endpoint="led")
    assert (led.source, led.kit) == ("override", "put")


def test_omit_and_pin_overrides():
    m = smap(endpoints={"dbg": {"omit": True}, "out": {"pins": {"valid": "out_strobe"}}})
    r = reg(RV)
    assert r.resolve("put_if", "port", ["t"], m, endpoint="dbg").omitted
    assert r.resolve("put_if", "port", ["t"], m, endpoint="out").pins["valid"] == "out_strobe"
    with pytest.raises(KitError, match="pin role 'strobe'"):
        r.resolve("put_if", "port", ["t"], smap(endpoints={"out": {"pins": {"strobe": "s"}}}),
                  endpoint="out")


def test_xls_pin_style():
    res = reg(RV).resolve("rv_target_if", "export", ["t"], smap(pin_style="xls"), endpoint="a")
    assert res.pins == {"data": "a", "valid": "a_vld", "ready": "a_rdy"}


def test_xls_pin_style_matches_codegen_options():
    cg = pytest.importorskip("zuspec.be.xls.signature").CodegenOptions()
    assert XLS_PIN_STYLE == {"data": cg.data_suffix, "valid": cg.valid_suffix,
                             "ready": cg.ready_suffix, "clock": cg.clock, "reset": cg.reset,
                             "reset_active_low": cg.reset_active_low}


def test_two_exact_kits_must_be_chosen():
    other = copy.deepcopy(PUT)
    other["kit"] = "put2"
    other["transactors"][0]["bridge"] = "put2_bridge #($T)"
    with pytest.raises(KitError, match="put, put2 all serve it"):
        reg(PUT, other).resolve("put_if", "port", ["t"], endpoint="led")
    assert reg(PUT, other).resolve("put_if", "port", ["t"], smap(defaults={"put_if": {"kit": "put2"}}),
                                   endpoint="led").bridge == "put2_bridge #(t)"


def test_type_argument_count_is_checked():
    with pytest.raises(KitError, match="takes 1 type argument"):
        reg(PUT).resolve("put_if", "port", ["a", "b"], endpoint="led")


# -- R4: the error names the nearest kits -----------------------------------

def test_unresolved_endpoint_names_nearest_kits():
    r = reg(RV, PUT)
    with pytest.raises(KitError) as e:
        r.resolve("rv_target_if", "port", ["t"], endpoint="sink")
    msg = str(e.value)
    assert msg.startswith("endpoint sink (port of rv_target_if): no kit serves it")
    assert "rv serves rv_target_if as an export" in msg
    assert "rv serves rv_initiator_if as a port; an adapter from rv_target_if would reach it" in msg
    with pytest.raises(KitError, match="the default kit 'put' does not serve it"):
        r.resolve("rv_target_if", "export", ["t"], smap(defaults={"rv_target_if": {"kit": "put"}}),
                  endpoint="x")
    with pytest.raises(KitError, match="kit 'apb' is not loaded"):
        r.resolve("put_if", "port", ["t"], smap(endpoints={"x": {"kit": "apb"}}), endpoint="x")


# -- lowering's view --------------------------------------------------------

def test_by_bridge_carries_the_lowering_fields():
    r = reg(RV, PUT)
    assert r.by_bridge("put_xtor_bridge") == ProtocolSpec(
        protocol="put", method="put", data_port="out", pin_dir="output", registered=True)
    assert r.by_bridge("put_xtor_bridge #(led_t)") == r.by_bridge("put_xtor_bridge")
    assert r.by_bridge("put_to_rv_bridge").method == "put"
    assert r.by_bridge("rv_initiator_bridge").method == "send"
    assert r.by_bridge("get_from_rv_bridge").pin_dir == "input"
    assert r.by_bridge("nope_bridge") is None


# -- R6: stale-map check ------------------------------------------------------

def test_stale_map_check_catches_a_renamed_pin():
    tr = reg(RV).kits["rv"].transactors[0]
    good = {"clock": "in", "reset": "in", "data": "out", "valid": "out", "ready": "in"}
    assert check_ports(tr, lambda m: good) == []
    renamed = {**{k: v for k, v in good.items() if k != "valid"}, "vld": "out"}
    errs = check_ports(tr, lambda m: renamed)
    assert any("has no port 'valid'" in e for e in errs)
    assert any("has port 'vld', which the kit does not map" in e for e in errs)
    flipped = {**good, "ready": "out"}
    assert check_ports(tr, lambda m: flipped) == [
        "rv: rv_initiator_xtor.ready is out, the kit says in"]

    def missing(m):
        raise KeyError(m)
    assert check_ports(tr, missing) == ["rv: module rv_initiator_xtor not found"]
