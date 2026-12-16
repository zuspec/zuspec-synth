"""Latency-insensitive equivalence fuzzer (LI-lowering plan P1a).

Two RTL designs are LI-equivalent when, fed the same item sequence on every
input channel, they produce the same item sequence on every output channel,
whatever valid/ready timing the environment chooses.  Cycle timing and the
interleaving between channels may differ.

`check_li` simulates each design (iverilog) in its own environment: the input
items are the same for both (one item seed), but each side gets its own stall
seed and its own stall mode per channel (random, every-other, long stalls,
bursts).  Inputs obey valid stability (valid, once raised, holds until the
transfer).  After `cycles` cycles of stalls the environment drains (valid
whenever an item is left, ready always) for `drain` cycles, so a determinate
design delivers its full output; the sequences are then compared exactly.
A shorter sequence on one side is reported as a stall (lost progress).

This is evidence, not proof (see P2 for the bounded formal check).
"""
from __future__ import annotations

import dataclasses as dc
import random
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

MODES = ("rand", "alt", "long", "burst", "none")


@dc.dataclass
class Chan:
    """One valid/ready channel of the design under test.

    kind: "in" (the environment drives valid/data, the design drives ready)
    or "out" (the design drives valid/data, the environment drives ready).
    data: [(signal, width)], logged and compared in this order.
    """
    name: str
    kind: str
    valid: str
    ready: str
    data: List[Tuple[str, int]]


@dc.dataclass
class Design:
    top: str
    files: List[Path]
    params: Dict[str, int] = dc.field(default_factory=dict)
    clk: str = "clk"
    rst: str = "rst"
    rst_active: int = 1
    sim: str = "iverilog"   # or "verilator" (for SV interfaces with modport tasks, which iverilog rejects)


@dc.dataclass
class LiResult:
    ok: bool
    msg: str = ""
    seeds: Tuple[int, int] = (0, 0)
    modes: Tuple[Dict[str, str], Dict[str, str]] = ({}, {})
    streams: Tuple[Dict[str, list], Dict[str, list]] = ({}, {})

    def __bool__(self):
        return self.ok


def gen_items(chans: Sequence[Chan], n: int, seed: int) -> Dict[str, List[Tuple[int, ...]]]:
    r = random.Random(seed)
    return {c.name: [tuple(r.getrandbits(w) for _, w in c.data) for _ in range(n)]
            for c in chans if c.kind == "in"}


def _go(c: str, mode: str, p: int) -> List[str]:
    """Statements that set go_<c> for this cycle from the stall mode."""
    g, h, u = f"go_{c}", f"hold_{c}", f"cur_{c}"
    rnd = "$unsigned($random(sd))"
    if mode == "none":
        return [f"{g} = 1;"]
    if mode == "rand":
        return [f"{g} = ({rnd} % 100) < {p};"]
    if mode == "alt":
        return [f"{g} = cyc[0];"]
    if mode == "long":
        return [f"if ({h} > 0) begin {h} = {h} - 1; {g} = 0; end",
                f"else if (({rnd} % 16) == 0) begin {h} = {rnd} % 48; {g} = 0; end",
                f"else {g} = 1;"]
    if mode == "burst":
        return [f"if ({h} > 0) begin {h} = {h} - 1; end",
                f"else begin {u} = ~{u}; {h} = {rnd} % 16; end",
                f"{g} = {u};"]
    raise ValueError(mode)


def tb_source(d: Design, chans: Sequence[Chan], items, seed: int, modes: Dict[str, str],
              cycles: int, drain: int, p: int = 60) -> str:
    L = ["`timescale 1ns/1ps", "module li_tb;",
         f"  reg {d.clk} = 0, {d.rst} = {d.rst_active};",
         f"  integer sd = {seed}, cyc = 0;", "  reg draining = 0;"]
    conns = [f".{d.clk}({d.clk})", f".{d.rst}({d.rst})"]
    for c in chans:
        n = c.name
        L.append(f"  reg go_{n} = 0, cur_{n} = 0; integer hold_{n} = 0, cnt_{n} = 0; reg fired_{n} = 0;")
        if c.kind == "in":
            L.append(f"  reg {c.valid}_r = 0; wire {c.ready}_w;")
            conns += [f".{c.valid}({c.valid}_r)", f".{c.ready}({c.ready}_w)"]
            for k, (s, w) in enumerate(c.data):
                L.append(f"  reg [{w-1}:0] {s}_r = 0; reg [{w-1}:0] mem_{n}_{k} [0:{max(1, len(items[n]))-1}];")
                conns.append(f".{s}({s}_r)")
        else:
            L.append(f"  wire {c.valid}_w; reg {c.ready}_r = 0;")
            conns += [f".{c.valid}({c.valid}_w)", f".{c.ready}({c.ready}_r)"]
            for s, w in c.data:
                L.append(f"  wire [{w-1}:0] {s}_w;")
                conns.append(f".{s}({s}_w)")
    ps = ""
    if d.params:
        ps = " #(" + ", ".join(f".{k}({v})" for k, v in d.params.items()) + ")"
    L.append(f"  {d.top}{ps} dut ({', '.join(conns)});")
    L.append(f"  always #5 {d.clk} = ~{d.clk};")
    # item memories
    L.append("  initial begin")
    for c in chans:
        if c.kind == "in":
            for i, it in enumerate(items[c.name]):
                for k, (s, w) in enumerate(c.data):
                    L.append(f"    mem_{c.name}_{k}[{i}] = {w}'h{it[k]:x};")
    L.append("  end")
    # log transfers at the edge (pre-edge values)
    L.append(f"  always @(posedge {d.clk}) if ({d.rst} != {d.rst_active}) begin")
    for c in chans:
        v = f"{c.valid}_r" if c.kind == "in" else f"{c.valid}_w"
        r = f"{c.ready}_w" if c.kind == "in" else f"{c.ready}_r"
        sfx = "_r" if c.kind == "in" else "_w"
        fmt = " ".join(["%h"] * len(c.data))
        args = ", ".join(f"{s}{sfx}" for s, _ in c.data)
        L.append(f"    if ({v} && {r}) begin $display(\"LI {c.name} {fmt}\"{', ' if args else ''}{args}); "
                 f"cnt_{c.name} = cnt_{c.name} + 1; fired_{c.name} = 1; end")
    L.append("  end")
    # drive the environment at the falling edge
    L.append(f"  always @(negedge {d.clk}) if ({d.rst} != {d.rst_active}) begin")
    L.append("    cyc = cyc + 1;")
    for c in chans:
        n = c.name
        L += ["    " + s for s in _go(n, modes[n], p)]
        L.append(f"    if (draining) go_{n} = 1;")
        if c.kind == "in":
            N = len(items[n])
            # valid stability: change valid/data only when no item is pending
            L.append(f"    if (fired_{n}) begin {c.valid}_r = 0; fired_{n} = 0; end")
            L.append(f"    if (!{c.valid}_r) begin")
            L.append(f"      if (go_{n} && cnt_{n} < {N}) begin {c.valid}_r = 1;")
            for k, (s, _) in enumerate(c.data):
                L.append(f"        {s}_r = mem_{n}_{k}[cnt_{n}];")
            L.append("      end")
            L.append("    end")
        else:
            L.append(f"    {c.ready}_r = go_{n};")
    L.append("  end")
    L.append("  initial begin")
    L.append(f"    repeat (3) @(posedge {d.clk}); #3 {d.rst} = {1 - d.rst_active};")
    L.append(f"    repeat ({cycles}) @(posedge {d.clk}); draining = 1;")
    L.append(f"    repeat ({drain}) @(posedge {d.clk});")
    L.append("    $display(\"LI_END\"); $finish;")
    L.append("  end")
    L.append("endmodule")
    return "\n".join(L) + "\n"


def simulate(d: Design, chans, items, seed, modes, cycles, drain, work: Path,
             tag: str) -> Dict[str, list]:
    work.mkdir(parents=True, exist_ok=True)
    tb = work / f"tb_{tag}.v"
    tb.write_text(tb_source(d, chans, items, seed, modes, cycles, drain))
    exe = work / f"sim_{tag}"
    if d.sim == "verilator":
        vl = shutil.which("verilator") or "verilator"
        mdir = work / f"obj_{tag}"
        r = subprocess.run([vl, "--binary", "--timing", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                            "--top-module", "li_tb", "-Mdir", str(mdir), "-o", "sim", str(tb)]
                           + [str(f) for f in d.files], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"verilator failed ({tag}):\n{r.stderr[-3000:]}")
        r = subprocess.run([str(mdir / "sim")], capture_output=True, text=True)
    else:
        iv = shutil.which("iverilog") or "iverilog"
        r = subprocess.run([iv, "-g2012", "-o", str(exe), str(tb)] + [str(f) for f in d.files],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"iverilog failed ({tag}):\n{r.stderr[-3000:]}")
        vvp = shutil.which("vvp") or "vvp"
        r = subprocess.run([vvp, "-n", str(exe)], capture_output=True, text=True)
    (work / f"sim_{tag}.log").write_text(r.stdout + r.stderr)
    if "LI_END" not in r.stdout:
        raise RuntimeError(f"simulation did not finish ({tag}); see {work}/sim_{tag}.log")
    res: Dict[str, list] = {c.name: [] for c in chans}
    for l in r.stdout.splitlines():
        if l.startswith("LI "):
            f = l.split()
            res[f[1]].append(tuple(f[2:]))
    return res


def compare(chans, ra, rb, items) -> Optional[str]:
    for c in chans:
        a, b = ra[c.name], rb[c.name]
        if c.kind == "in":
            continue  # consumption is checked through the outputs; counts may differ only if outputs do
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return f"{c.name}[{i}]: A={' '.join(x)} B={' '.join(y)}"
        if len(a) != len(b):
            return (f"{c.name}: A delivered {len(a)} items, B {len(b)} "
                    f"(the shorter side stalled or lost items)")
    return None


def check_li(a: Design, b: Design, chans: Sequence[Chan], *, n_items: int = 64,
             cycles: int = 2000, drain: int = 2000, trials: int = 8, seed: int = 1,
             work: Union[str, Path] = "li_work", min_out: int = 1) -> LiResult:
    """Fuzz A against B.  Each trial draws a fresh item seed and independent
    stall seeds and modes for A and B.  Returns the first counterexample."""
    work = Path(work)
    r = random.Random(seed)
    for t in range(trials):
        iseed = r.getrandbits(31)
        items = gen_items(chans, n_items, iseed)
        sa, sb = r.getrandbits(31), r.getrandbits(31)
        ma = {c.name: r.choice(MODES[:4]) for c in chans}
        mb = {c.name: r.choice(MODES[:4]) for c in chans}
        if t == 0:  # A unstalled vs B stalled: the widest timing gap
            ma = {c.name: "none" for c in chans}
        ra = simulate(a, chans, items, sa, ma, cycles, drain, work / f"t{t}", "a")
        rb = simulate(b, chans, items, sb, mb, cycles, drain, work / f"t{t}", "b")
        msg = compare(chans, ra, rb, items)
        if msg is None:
            outs = [len(ra[c.name]) for c in chans if c.kind == "out"]
            if outs and min(outs) < min_out:
                msg = f"no progress: outputs delivered {outs} items (< {min_out})"
        if msg:
            return LiResult(False, f"trial {t} (item seed {iseed}): {msg}", (sa, sb),
                            (ma, mb), (ra, rb))
    return LiResult(True, f"{trials} trials, {n_items} items per input", (0, 0))
