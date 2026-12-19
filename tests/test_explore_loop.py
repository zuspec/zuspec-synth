"""17.3b: the design-independent option loop (zuspec.synth.explore.loop) driven by a toy descriptor."""
import json

from zuspec.synth.explore import loop
from zuspec.synth.explore.refine import OptionMove

# opts -> (area, T70 ns/item); cyc_p70 1.0 so period = T70
POINTS = {(): (100.0, 4.0), ("fix:a",): (110.0, 2.8), ("fix:b",): (90.0, 4.0),
          ("fix:a", "fix:b"): (98.0, 2.9)}


class Toy(loop.Descriptor):
    DESIGN = "toy"
    NAME = "toy"
    KNOWN = {(): "plain"}
    EMITS = {}

    def __init__(self, tmp):
        self.RD = str(tmp)
        self.TABLE_DIR = str(tmp)
        self.POINTS = str(tmp / "points.jsonl")
        self.PAIRS = []
        self.asked = []

    def flags(self, opts):
        return " ".join(opts)

    def topo(self, d):
        return []

    def speed_moves(self):
        return [OptionMove("fix:a", lambda f: "fix:a" not in f["opts"], "T70 above T*")]

    def area_moves(self):
        return [OptionMove("fix:b", lambda f: "fix:b" not in f["opts"], "smaller")]

    def evaluate(self, opts, target=None):
        opts = tuple(sorted(opts))
        self.asked.append(target)
        area, t70 = POINTS[opts]
        fe = {"opts": opts, "cyc": 1.0, "t70": t70, "inst": {}, "total": 1.0, "worst": [], "slots": 0}
        return {"period": t70, "t70": t70, "area": area, "check": "pass", "feats": fe, "tag": "-".join(opts) or "plain",
                "target": target}


def test_loop_threshold_toy(tmp_path, monkeypatch):
    monkeypatch.delenv("POINTS", raising=False)
    monkeypatch.setattr(loop, "POINTS", None)
    monkeypatch.setattr(loop, "ASK", {"target": None, "cyc": None})
    d = Toy(tmp_path)
    res = loop.main(d, ["toy", "--t70-max", "3.0"])
    # least area with T70 <= 3.0: fix:a meets T*, then fix:b gives back area at the same T70 bound
    assert res.best == ("fix:a", "fix:b")
    assert res.best_area == 98.0
    pts = [json.loads(l) for l in open(d.POINTS)]
    assert pts and all(p["design"] == "toy" and p["t_star"] == 3.0 for p in pts)
    assert any(t is not None for t in d.asked)          # scored at the threshold's ask target
    assert (tmp_path / "toy.md_t3").exists()   # table file name as the fw-hdl driver wrote it


def test_descriptor_defaults():
    d = loop.Descriptor()
    assert d.speed_moves() == [] and d.area_moves() == [] and d.port_paths({}) is None
    assert d.end_list() == {"put": {}, "contract": {}}
    assert (d.TARGET_FLOOR, d.TARGET_STEP, d.CYC_BOUND) == (2.5, 0.05, 1.2)
