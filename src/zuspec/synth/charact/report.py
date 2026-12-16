"""Tool report parsers: each returns a timing run (see ``targets.base.Target.time``)."""
import gzip
import re


def nextpnr(r, seed, sink="y_q"):
    """The first critical path of a nextpnr ``--report`` JSON dict ``r``."""
    for cp in r.get("critical_paths", []):
        segs = cp.get("path", [])
        if not segs:
            continue
        to = segs[-1].get("to", {}).get("cell", "")
        by = {}
        for s in segs:
            by[s["type"]] = by.get(s["type"], 0.0) + s.get("delay", 0.0)
        routes = [s.get("delay", 0.0) for s in segs if s["type"] == "routing"]
        return {"seed": seed, "sink": to, "sink_ok": sink in to,
                "total": sum(s.get("delay", 0.0) for s in segs),
                "clk_to_q": by.get("clk-to-q", 0.0), "setup": by.get("setup", 0.0),
                "wire_in": routes[0] if routes else 0.0,
                "wire_out": routes[-1] if routes else 0.0,
                "logic": by.get("logic", 0.0), "routing": by.get("routing", 0.0),
                "luts": sum(1 for s in segs if s["type"] == "logic")}
    return None


def _split(points, clk, setup, end, seed, yq=None):
    """A timing run from an OpenSTA data path: ``points`` = [(pin, arrival ns,
    is_output)] from the launching register's output to the end pin."""
    if not points:
        return None
    t = [p[1] for p in points]
    total = t[-1] - clk + setup
    wire_in = t[1] - t[0] if len(points) > 1 else 0.0
    # the hop into the end pin: from the last output pin before it
    outs = [p for p in points[:-1] if p[2]]
    wire_out = t[-1] - outs[-1][1] if len(points) > 2 and outs else 0.0
    if len(points) == 2:
        wire_out, wire_in = wire_in, 0.0
    sink = end.rsplit("/", 1)[0]
    return {"seed": seed, "sink": sink, "sink_ok": sink in yq if yq is not None else True,
            "total": total, "clk_to_q": t[0] - clk, "setup": setup,
            "wire_in": wire_in, "wire_out": wire_out,
            "cells": sum(1 for p in points[1:] if p[2])}


_PIN = re.compile(r"^\s*(?:-?\d+\.\d+\s+)*?(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+([v^])\s+(\S+)\s+\(([^)]*)\)\s*$")
_SETUP = re.compile(r"^\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+library setup time")
_YQ = re.compile(r"^zsp-yq: (.*)$", re.M)


def _yq(text):
    m = _YQ.search(text)
    if not m:
        return None
    # a Tcl list: names with special characters (ORFS's `y_q[0]$_DFF_P_`) are braced
    return {a or b for a, b in re.findall(r"\{([^}]*)\}|(\S+)", m.group(1))}


def sta_text(text, seed):
    """The first path of an OpenSTA ``report_checks -fields {input_pin}`` text
    report (times in ns). A line ``zsp-yq: <cells>`` before it names the
    ``y_q`` registers, for ``sink_ok``."""
    yq = _yq(text)
    pins, setup, data = [], None, True
    for line in text.splitlines():
        if "data arrival time" in line:
            data = False
            continue
        m = _PIN.match(line)
        if m and data:
            pins.append((m.group(4), float(m.group(2)), m.group(5)))
            continue
        m = _SETUP.match(line)
        if m and not data:
            setup = -float(m.group(1))
            break
    if setup is None or len(pins) < 2:
        return None
    # pins[0] is the launching register's clock pin (ideal clock: its arrival)
    clk = pins[0][1]
    # an output pin is one whose next point is on another instance's input,
    # i.e. the pin after it starts a hop; inputs repeat the arrival of the hop's end
    pts = []
    data_pins = pins[1:]
    for i, (pin, t, _) in enumerate(data_pins):
        inst = pin.rsplit("/", 1)[0]
        nxt = data_pins[i + 1][0].rsplit("/", 1)[0] if i + 1 < len(data_pins) else None
        pts.append((pin, t, nxt is not None and nxt != inst))
    return _split(pts, clk, setup, data_pins[-1][0], seed, yq)


def sta_json(r, seed, yq=None):
    """The first check of an OpenSTA ``report_checks -format json`` dict (s -> ns)."""
    for c in r.get("checks", []):
        sp = c.get("source_path", [])
        if not sp:
            continue
        clk = (c.get("source_clock_path") or [{}])[-1].get("arrival", 0.0) * 1e9
        pts = []
        for i, p in enumerate(sp):
            inst = p.get("instance", "")
            nxt = sp[i + 1].get("instance", "") if i + 1 < len(sp) else None
            pts.append((p["pin"], p["arrival"] * 1e9, nxt is not None and nxt != inst))
        return _split(pts, clk, c.get("margin", 0.0) * 1e9, c.get("endpoint", sp[-1]["pin"]),
                      seed, yq)
    return None


def liberty_area(path, cell):
    """``area`` of ``cell`` in liberty file ``path`` (plain or .gz); None if absent."""
    op = gzip.open if path.endswith(".gz") else open
    pat = re.compile(r'^\s*cell\s*\(\s*"?' + re.escape(cell) + r'"?\s*\)')
    found = False
    with op(path, "rt", errors="replace") as fp:
        for line in fp:
            if not found:
                found = bool(pat.match(line))
                continue
            m = re.match(r"^\s*area\s*:\s*([\d.eE+-]+)", line)
            if m:
                return float(m.group(1))
            if re.match(r"^\s*cell\s*\(", line):
                return None
    return None
