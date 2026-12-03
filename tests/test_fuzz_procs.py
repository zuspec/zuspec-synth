"""Fuzzing the lowering (plan A0b.3): each random process of gen.procs is
lowered every way and checked against the as-written lowering.

- Cycle-exact (pins on, so outputs depend on timing): the as-written netlist
  against its optimized form, each pass checked as it runs (A0a), the whole
  checked for some cycles out of reset (``check_bounded``), and both
  simulated side by side on random inputs (``cosim.random_tb``).
- By stream (``pins=False``): every scheduler, optimize on and off, must put
  the same data on each output port as the as-written schedule; the bench
  drives ready/valid at random, independent of the design.

Seeds 0..N-1 run, N from env ``ZS_FUZZ_SEEDS`` (default 20; ~2 s per seed for
both tests). A sweep of seeds 20-219 found nothing past the regression seeds
below; for a long run use ``ZS_FUZZ_SEEDS=10000``. A seed that fails is added
to the parametrize list of its test as a regression (``_cases``' first list;
a seed that fails only with ``des`` on goes in its second).

Each seed also runs with ``des`` on: the generator then adds DES's 16-trip
loop, constant-table (S-box) reads and 56-bit key rotates."""
import os
import random
import shutil
import subprocess

import pytest

from gen.procs import gen_proc
from zuspec.synth.proc import sched
from zuspec.synth.proc.cosim import random_tb
from zuspec.synth.proc.emit import emit_verilog
from zuspec.synth.proc.equiv import check_bounded, verify_passes
from zuspec.synth.proc.lower import lower, optimize

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs iverilog")

SEEDS = range(int(os.environ.get("ZS_FUZZ_SEEDS", "20")))


def _cases(regressions, des_regressions=()):
    """(seed, des): each seed as is and with DES's features on (gen.procs
    ``des``), then the regression seeds."""
    return ([(s, False) for s in SEEDS] + [(s, True) for s in SEEDS]
            + [(s, False) for s in regressions] + [(s, True) for s in des_regressions])

# seeds past SEEDS that found bugs: 37, 67 (per-pass check of refined subst
# entries; 15 in SEEDS: output of a dropped constant register), 82 (random
# scheduler: edge between a nonblocking write and a put of it)
ENGINES = ["random:1", "random:2", "delay:period=1", "delay:period=2", "sdc:period=1",
           "sdc:period=2", "sdc:period=2,keep=1", "sdc:period=4,keep=1"]


def _sim(tmp_path, files):
    r = subprocess.run(["iverilog", "-g2012", "-o", str(tmp_path / "sim")]
                       + [str(tmp_path / f) for f in files], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return subprocess.run(["vvp", "-n", str(tmp_path / "sim")], capture_output=True, text=True,
                          check=True).stdout


# ---------------------------------------------------------------- cycle-exact
@pytest.mark.parametrize("seed,des", _cases([37, 67], [41]))
@needs_iverilog
def test_optimized_matches_as_written(tmp_path, seed, des):
    d = gen_proc(random.Random(seed), des=des).design
    ref = lower(sched.schedule(d))
    nl = lower(sched.schedule(d))
    with verify_passes():
        optimize(nl)
    r = check_bounded(ref, nl, k=8, timeout_s=60)
    assert r.equal, r.describe()
    (tmp_path / "f.v").write_text(
        emit_verilog(ref).replace(f"module {ref.name} (", f"module {ref.name}_f (", 1))
    (tmp_path / "s.v").write_text(
        emit_verilog(nl).replace(f"module {nl.name} (", f"module {nl.name}_s (", 1))
    (tmp_path / "tb.v").write_text(random_tb(ref, cycles=1000, seed=seed + 1))
    out = _sim(tmp_path, ["tb.v", "f.v", "s.v"])
    assert "PASS" in out, out[-2000:]


# ---------------------------------------------------------------- by stream
def stream(tmp_path, d, opt=True, outs=24, cycles=3000, seed=7):
    """{port: [data...]}: each ready/valid port's transfers (inputs a, b;
    outputs o, o2), until every output has ``outs`` or after ``cycles``."""
    nl = lower(d)
    if opt:
        nl = optimize(nl)
    vars_ = {v.name: v for v in d.vars}
    ins = [n for n in ("a", "b") if f"{n}_valid" in vars_]
    outp = [n for n in ("o", "o2") if f"{n}_valid" in vars_]
    w = lambda n: vars_[n].w                                    # noqa: E731
    handled = {"clk", "rst"} | {f"{n}_{s}" for n in ins for s in ("valid", "data")} \
        | {f"{n}_ready" for n in outp}
    lines = ["module tb;", "  reg clk = 0, rst = 1;", f"  integer c, sd = {seed};"]
    conns = [".clk(clk)", ".rst(rst)"]
    for k, n in enumerate(ins):
        lines += [f"  reg {n}_valid = 0; reg [{w(n + '_data') - 1}:0] {n}_data = 0; "
                  f"wire {n}_rdy; integer n_{n} = 0;"]
        conns += [f".{n}_valid({n}_valid)", f".{n}_data({n}_data)", f".{n}_rdy_o({n}_rdy)"]
    for n in outp:
        lines += [f"  reg {n}_ready = 0; wire {n}_valid; wire [{w(n + '_data') - 1}:0] {n}_data; "
                  f"integer n_{n} = 0;"]
        conns += [f".{n}_ready({n}_ready)", f".{n}_valid_o({n}_valid)", f".{n}_data_o({n}_data)"]
    for n, wd in nl.inputs:                     # anything else (unused pins): 0
        if n not in handled:
            conns.append(f".{n}({wd}'d0)")
    lines.append(f"  {d.name} u ({', '.join(conns)});")
    lines.append("  always #5 clk = ~clk;")
    lines.append("  always @(posedge clk) if (!rst) begin")
    for n in ins:
        lines.append(f"    if ({n}_valid && {n}_rdy) begin $display(\"{n} %0d\", {n}_data); "
                     f"n_{n} = n_{n} + 1; end")
    for n in outp:
        lines.append(f"    if ({n}_valid && {n}_ready) begin $display(\"{n} %0d\", {n}_data); "
                     f"n_{n} = n_{n} + 1; end")
    lines.append("  end")
    lines.append("  initial begin")
    lines.append("    repeat (2) @(posedge clk); #1 rst = 0;")
    more = " || ".join(f"n_{n} < {outs}" for n in outp)
    lines.append(f"    for (c = 0; c < {cycles} && ({more}); c = c + 1) begin")
    for k, n in enumerate(ins):
        # data is the transfer count's hash: the stream doesn't depend on timing
        lines.append(f"      {n}_valid = ($unsigned($random(sd)) % 3) != 0; "
                     f"{n}_data = n_{n} * {37 + 64 * k} + {11 + k};")
    for n in outp:
        lines.append(f"      {n}_ready = ($unsigned($random(sd)) % 3) != 0;")
    lines += ["      @(posedge clk); #1;", "    end", "    $finish;", "  end", "endmodule"]
    (tmp_path / "dut.v").write_text(emit_verilog(nl))
    (tmp_path / "tb.v").write_text("\n".join(lines) + "\n")
    res = {n: [] for n in outp}
    for line in _sim(tmp_path, ["tb.v", "dut.v"]).splitlines():
        p, _, v = line.partition(" ")
        if p in res and v.isdigit():
            res[p].append(int(v))
    return {p: v[:outs] for p, v in res.items()}


@pytest.mark.parametrize("seed,des", _cases([82]))
@needs_iverilog
def test_schedules_match_as_written(tmp_path, seed, des):
    d = gen_proc(random.Random(seed), pins=False, des=des).design
    ref = stream(tmp_path, sched.schedule(d), opt=False)
    assert all(ref.values()), ref             # every output carries data
    for eng in ["as-written"] + ENGINES:
        for opt in (False, True):
            if eng == "as-written" and not opt:
                continue
            got = stream(tmp_path, sched.schedule(d, eng), opt=opt)
            assert got == ref, f"{eng} optimize={opt}"
