"""Characterization flows by name: the techlib's ``flow``.

Built-in: ``nextpnr`` (FPGAs), ``liberty`` (ASICs), ``orfs`` (ASICs, ORFS synthesis scripts). Others come from the entry-point group
``zuspec.synth.charact_targets`` (name -> a :class:`.base.Target` subclass).
"""
import importlib
from importlib.metadata import entry_points

from .base import Target

BUILTIN = {"nextpnr": "zuspec.synth.charact.targets.nextpnr:NextpnrTarget",
           "liberty": "zuspec.synth.charact.targets.liberty:LibertyTarget",
           "orfs": "zuspec.synth.charact.targets.orfs:OrfsTarget"}
GROUP = "zuspec.synth.charact_targets"


def get(flow):
    """The Target class for ``flow``."""
    if flow in BUILTIN:
        mod, _, cls = BUILTIN[flow].partition(":")
        return getattr(importlib.import_module(mod), cls)
    for ep in entry_points(group=GROUP):
        if ep.name == flow:
            return ep.load()
    raise ValueError(f"no characterization flow {flow!r} (built-in: {', '.join(BUILTIN)}; "
                     f"others register in entry-point group {GROUP})")
