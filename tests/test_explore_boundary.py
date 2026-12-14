from zuspec.synth.explore import boundary as b


def test_sdc_budget_and_table(tmp_path):
    sdc = tmp_path / "3_place.sdc"
    sdc.write_text("current_design x\n"
                   "create_clock -name core_clock -period 2.0000 [get_ports {clk}]\n"
                   "set_input_delay 0.4000 -clock [get_clocks {v}] -add_delay [get_ports {a}]\n"
                   "set_output_delay 0.5000 -clock [get_clocks {v}] -add_delay [get_ports {y}]\n")
    assert b.sdc_budget(str(sdc)) == {"period": 2.0, "in": 0.4, "out": 0.5}
    tcl = b._tcl(["a.lib"], "d.odb", "d.sdc", "/nonexistent/setRC.tcl")
    assert "read_liberty a.lib" in tcl and "setRC" not in tcl
    assert tcl.count("find_timing_paths") == 4
    rows = [{"choices": {"D": 4}, "period_ps": 2000.0, "groups": {
        "in2reg": {"slack_ps": 100.0, "min_period_ps": 1875.0},
        "reg2reg": {"slack_ps": -50.0, "min_period_ps": 2050.0},
        "reg2out": None, "in2out": None}}]
    t = b.table(rows)
    assert "| D=4 | 2000 |" in t and t.rstrip().endswith("| reg2reg |")
