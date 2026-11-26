"""Domain passes (fw-hdl core-domains-plan §6.3): relation, resolution,
crossing and realization over the Z6 domain IR (``zuspec.ir.core.domain``).

The relation rule is written once, over :class:`DomainGraph`, which the IR
(:class:`Resolution`) and a front end's elaborated objects both implement:
a front end calls :func:`relate` while it elaborates (``relate`` in
``build()``).

The other passes read a concrete structural IR from its top type:

- :class:`Resolution`: what each association, interface and ``DomainRef``
  resolves to, per instance;
- :func:`check_crossings`: the crossing diagnostics and unmatched waivers;
- :func:`realize`: realized domains, ``FW-E-DOM-NODRIVER``, each class's
  generated domain ports and ``FW-E-DOM-PORTNAME``;
- :func:`check_xing`: each component's crossing ports (the signals its task
  code touches), ``FW-E-RUN-SYNC-ACCESS`` and ``FW-E-WRITE-MULTI`` with task
  code;
- :func:`check_sync_xing`: the sides of task-to-sync crossings
  (``FW-E-XING-SIDE``, ``FW-E-XING-COMB``).

They return diagnostics; the front end reports them.

:class:`DomainPorts` works per class instead, on a concrete or a
parameterized IR: each class's domain ports, and the nets, assigns and
connections emission (``struct_flatten``) adds to its module.
"""
from .relation import DomainGraph, relate, roots
from .resolve import DomainInst, Inst, Resolution
from .crossing import DomainDiag, check_crossings, severity_option
from .ports import DomainError, DomainPort, DomainPorts, Wiring
from .realize import Realization, realize
from .xing import XingResult, check_xing
from .sync_xing import check_sync_xing

__all__ = ["DomainGraph", "relate", "roots", "DomainInst", "Inst", "Resolution",
           "DomainDiag", "check_crossings", "severity_option",
           "DomainError", "DomainPort", "DomainPorts", "Wiring",
           "Realization", "realize", "XingResult", "check_xing",
           "check_sync_xing"]
