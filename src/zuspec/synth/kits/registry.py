"""Transactor kits: what each kit serves, and which kit an endpoint uses.

Two YAML formats (``docs/kits.md``):

* ``zuspec.kit`` v1, one file per kit next to its SV (``*_kit.yaml``): the
  transactors the kit provides, each keyed by the API it serves and the endpoint
  kind (``port``: the class calls the API; ``export``: the class provides it),
  and adapters from other APIs onto them. Each transactor also carries what
  lowering needs (``protocol``, ``method``, ``data_pin``, ``pin_dir``,
  ``registered``), so lowering looks bridges up here too (:meth:`by_bridge`).
* ``zuspec.shell-map`` v1 (``shell.yaml``): a project's choices: per-endpoint
  kits, per-API defaults, omitted endpoints, pin names, clocks, ``pin_style``.

:meth:`KitRegistry.resolve` picks a transactor for one endpoint in this order:
per-endpoint override, then project default, then a kit serving the API
exactly, then a kit through an adapter; otherwise :class:`KitError`, which
names the endpoint, its API and the kits that came close.
"""
from __future__ import annotations

import dataclasses as dc
import glob
import os
import string
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import yaml

KIT_FORMAT, KIT_VERSION = "zuspec.kit", 1
MAP_FORMAT, MAP_VERSION = "zuspec.shell-map", 1
ENDPOINT_KINDS = ("port", "export")


class KitError(Exception):
    """A malformed kit or map, or an endpoint no kit serves."""


@dc.dataclass(frozen=True)
class ProtocolSpec:
    """How a bridge maps an API call to a pin, as lowering reads it: the call
    ``method``, the transactor port carrying the data (``data_port``), that
    pin's direction (``output``/``input``) and whether the value is
    ``registered`` on the clock edge."""
    protocol: str
    method: str
    data_port: str
    pin_dir: str
    registered: bool


@dc.dataclass
class Transactor:
    kit: str
    api: str
    endpoint: str                       # "port" | "export"
    module: str                         # module (or interface) the shell instances
    bridge: str                         # template, e.g. "fw_rv_initiator_bridge #($T)"
    ports: Dict[str, str]               # role -> the module's port
    directions: Dict[str, str]          # role -> "in" | "out", as seen from the shell
    pins: Dict[str, str]                # role -> top pin name template ("${ep}_vld")
    protocol: str
    method: str
    data_pin: str = "data"              # the role carrying the payload
    registered: bool = False
    flow_control: str = "ready_valid"   # "ready_valid" | "valid" | "none"
    params: Dict[str, str] = dc.field(default_factory=dict)   # module params, templated
    api_params: List[str] = dc.field(default_factory=lambda: ["T"])
    if_path: str = ""                   # the vif inside the module; "" = the instance
    clock: Optional[str] = "clock"
    reset: Optional[str] = "reset"
    mirror: Optional[str] = None
    monitor: Optional[str] = None

    @property
    def bridge_name(self) -> str:
        return _base_name(self.bridge)

    @property
    def pin_dir(self) -> str:
        return {"out": "output", "in": "input"}[self.directions[self.data_pin]]

    def protocol_spec(self, method: Optional[str] = None) -> ProtocolSpec:
        return ProtocolSpec(protocol=self.protocol, method=method or self.method,
                            data_port=self.ports[self.data_pin], pin_dir=self.pin_dir,
                            registered=self.registered)


@dc.dataclass
class Adapter:
    kit: str
    from_api: str
    from_endpoint: str
    to_api: str
    to_endpoint: str                    # the transactor's own kind (default: from's)
    bridge: str
    method: str                         # the from-API's call, for lowering

    @property
    def bridge_name(self) -> str:
        return _base_name(self.bridge)


@dc.dataclass
class Kit:
    name: str
    path: str
    transactors: List[Transactor]
    adapters: List[Adapter]


@dc.dataclass
class EndpointMap:
    kit: Optional[str] = None
    omit: bool = False
    pins: Dict[str, str] = dc.field(default_factory=dict)


@dc.dataclass
class ClockMap:
    clock: str
    reset: Optional[str] = None
    active_low: bool = False


@dc.dataclass
class ShellMap:
    top: Optional[str] = None
    defaults: Dict[str, EndpointMap] = dc.field(default_factory=dict)    # API -> choice
    endpoints: Dict[str, EndpointMap] = dc.field(default_factory=dict)
    clocks: Dict[str, ClockMap] = dc.field(default_factory=dict)
    pin_style: str = "fw"
    path: Optional[str] = None


@dc.dataclass
class Resolution:
    """The transactor chosen for one endpoint."""
    endpoint: str
    api: str
    kind: str
    source: str                         # "override" | "default" | "exact" | "adapter" | "omit"
    transactor: Optional[Transactor] = None
    adapter: Optional[Adapter] = None
    bridge: Optional[str] = None        # substituted: "fw_put_to_rv_bridge #(pkt_t)"
    module: Optional[str] = None
    params: Dict[str, str] = dc.field(default_factory=dict)
    pins: Dict[str, str] = dc.field(default_factory=dict)   # role -> top pin name

    @property
    def omitted(self) -> bool:
        return self.source == "omit"

    @property
    def kit(self) -> Optional[str]:
        return self.transactor.kit if self.transactor else None


# ---------------------------------------------------------------------------
# Pin styles (R5)
# ---------------------------------------------------------------------------

#: The ``xls`` style: XLS codegen's streaming-channel names and its clock and
#: reset (zuspec-be-xls ``CodegenOptions`` defaults; a test keeps them in step).
XLS_PIN_STYLE = {"data": "", "valid": "_vld", "ready": "_rdy",
                 "clock": "clk", "reset": "rst", "reset_active_low": False}
PIN_STYLES = ("fw", "xls")


def pin_names(tr: Transactor, endpoint: str, style: str = "fw",
              overrides: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Top pin names for *endpoint* on *tr*: the kit's template (``fw``) or
    XLS's suffixes (``xls``); *overrides* (a map's ``pins``) win per role."""
    if style not in PIN_STYLES:
        raise KitError(f"pin_style {style!r}; expected one of {list(PIN_STYLES)}")
    out = {}
    for role, tmpl in tr.pins.items():
        if style == "xls" and role in XLS_PIN_STYLE:
            out[role] = endpoint + XLS_PIN_STYLE[role]
        else:
            out[role] = _subst(tmpl, {"ep": endpoint}, f"{tr.kit} pins.{role}")
    for role, tmpl in (overrides or {}).items():
        if role not in tr.pins:
            raise KitError(f"endpoint {endpoint}: pin role {role!r} is not one of "
                           f"{sorted(tr.pins)} ({tr.kit} {tr.module})")
        out[role] = _subst(tmpl, {"ep": endpoint}, f"endpoint {endpoint} pins.{role}")
    return out


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _target(kit: Kit, a: Adapter) -> Transactor:
    return next(t for t in kit.transactors if t.api == a.to_api and t.endpoint == a.to_endpoint)


def _base_name(bridge: str) -> str:
    return bridge.split("#", 1)[0].strip()


def _subst(tmpl: str, values: Mapping[str, str], where: str) -> str:
    try:
        return string.Template(tmpl).substitute(values)
    except (KeyError, ValueError) as e:
        raise KitError(f"{where}: cannot fill {tmpl!r} ({e}); known: {sorted(values)}") from None


def _need(d: dict, key: str, where: str):
    if key not in d:
        raise KitError(f"{where}: missing {key!r}")
    return d[key]


def _check_header(d, fmt: str, version: int, path: str):
    if not isinstance(d, dict):
        raise KitError(f"{path}: expected a mapping")
    if d.get("format") != fmt:
        raise KitError(f"{path}: format {d.get('format')!r}; expected {fmt!r}")
    if d.get("version") != version:
        raise KitError(f"{path}: {fmt} version {d.get('version')!r}; this reader knows {version}")


def kit_from_dict(d: dict, path: str = "<kit>") -> Kit:
    _check_header(d, KIT_FORMAT, KIT_VERSION, path)
    name = _need(d, "kit", path)
    trs = []
    for i, t in enumerate(d.get("transactors", [])):
        where = f"{path}: transactors[{i}]"
        ep = _need(t, "endpoint", where)
        if ep not in ENDPOINT_KINDS:
            raise KitError(f"{where}: endpoint {ep!r}; expected one of {list(ENDPOINT_KINDS)}")
        ports = dict(_need(t, "ports", where))
        dirs = dict(_need(t, "directions", where))
        pins = dict(t.get("pins", {r: "${ep}" if r == t.get("data_pin", "data") else "${ep}_" + r
                                   for r in ports}))
        for role in pins:
            if role not in ports or role not in dirs:
                raise KitError(f"{where}: pin role {role!r} needs an entry in ports and directions")
        for role, dr in dirs.items():
            if dr not in ("in", "out"):
                raise KitError(f"{where}: directions.{role} {dr!r}; expected 'in' or 'out'")
        tr = Transactor(
            kit=name, api=_need(t, "api", where), endpoint=ep, module=_need(t, "module", where),
            bridge=_need(t, "bridge", where), ports=ports, directions=dirs, pins=pins,
            protocol=t.get("protocol", d.get("protocol", name)), method=_need(t, "method", where),
            data_pin=t.get("data_pin", "data"), registered=bool(t.get("registered", False)),
            flow_control=t.get("flow_control", "ready_valid"),
            params=dict(t.get("params", {})), api_params=list(t.get("api_params", ["T"])),
            if_path=t.get("if_path", ""), clock=t.get("clock", "clock"),
            reset=t.get("reset", "reset"), mirror=t.get("mirror"), monitor=t.get("monitor"))
        if tr.data_pin not in ports:
            raise KitError(f"{where}: data_pin {tr.data_pin!r} is not a role in ports")
        trs.append(tr)
    ads = []
    for i, a in enumerate(d.get("adapters", [])):
        where = f"{path}: adapters[{i}]"
        frm, to = _need(a, "from", where), _need(a, "to", where)
        ads.append(Adapter(kit=name, from_api=_need(frm, "api", where),
                           from_endpoint=_need(frm, "endpoint", where),
                           to_api=_need(to, "api", where),
                           to_endpoint=to.get("endpoint", frm.get("endpoint")),
                           bridge=_need(a, "bridge", where),
                           method=_need(a, "method", where)))
    for a in ads:
        if not any(t.api == a.to_api and t.endpoint == a.to_endpoint for t in trs):
            raise KitError(f"{path}: adapter {a.bridge_name} targets {a.to_api} "
                           f"({a.to_endpoint}), which kit {name} does not serve")
    return Kit(name=name, path=path, transactors=trs, adapters=ads)


def load_kit(path: str) -> Kit:
    with open(path) as f:
        return kit_from_dict(yaml.safe_load(f), path)


def _endpoint_map(d, where: str) -> EndpointMap:
    if not isinstance(d, dict):
        raise KitError(f"{where}: expected a mapping")
    return EndpointMap(kit=d.get("kit"), omit=bool(d.get("omit", False)),
                       pins=dict(d.get("pins", {})))


def shell_map_from_dict(d: dict, path: str = "<shell-map>") -> ShellMap:
    _check_header(d, MAP_FORMAT, MAP_VERSION, path)
    style = d.get("pin_style", "fw")
    if style not in PIN_STYLES:
        raise KitError(f"{path}: pin_style {style!r}; expected one of {list(PIN_STYLES)}")
    clocks = {}
    for n, c in (d.get("clocks") or {}).items():
        clocks[n] = ClockMap(clock=_need(c, "clock", f"{path}: clocks.{n}"), reset=c.get("reset"),
                             active_low=bool(c.get("active_low", False)))
    return ShellMap(
        top=d.get("top"),
        defaults={a: _endpoint_map(v, f"{path}: defaults.{a}")
                  for a, v in (d.get("defaults") or {}).items()},
        endpoints={e: _endpoint_map(v, f"{path}: endpoints.{e}")
                   for e, v in (d.get("endpoints") or {}).items()},
        clocks=clocks, pin_style=style, path=path)


def load_shell_map(path: str) -> ShellMap:
    with open(path) as f:
        return shell_map_from_dict(yaml.safe_load(f), path)


# ---------------------------------------------------------------------------
# The registry (R3, R4)
# ---------------------------------------------------------------------------

TypeArgs = Union[None, Sequence[str], Mapping[str, str]]


class KitRegistry:
    """Kits loaded from search paths (every ``*_kit.yaml`` below each)."""

    def __init__(self, paths: Sequence[str] = (), kits: Sequence[Kit] = ()):
        self.kits: Dict[str, Kit] = {}
        for k in kits:
            self.add(k)
        for p in paths:
            self.load_path(p)

    def add(self, kit: Kit) -> None:
        if kit.name in self.kits:
            raise KitError(f"kit {kit.name!r} defined twice: {self.kits[kit.name].path}, {kit.path}")
        for t in kit.transactors:
            prev = self._bridges().get(t.bridge_name)
            if prev is not None:
                raise KitError(f"bridge {t.bridge_name} is in kits {prev[0].kit} and {kit.name}")
        self.kits[kit.name] = kit

    def load_path(self, path: str) -> None:
        files = [path] if os.path.isfile(path) else \
            sorted(glob.glob(os.path.join(path, "**", "*_kit.yaml"), recursive=True))
        for f in files:
            self.add(load_kit(f))

    # -- lookups -----------------------------------------------------------
    def transactors(self) -> List[Transactor]:
        return [t for k in self.kits.values() for t in k.transactors]

    def adapters(self) -> List[Adapter]:
        return [a for k in self.kits.values() for a in k.adapters]

    def _bridges(self) -> Dict[str, Tuple[Transactor, Optional[Adapter]]]:
        out = {}
        for k in self.kits.values():
            for t in k.transactors:
                out[t.bridge_name] = (t, None)
            for a in k.adapters:
                out[a.bridge_name] = (_target(k, a), a)
        return out

    def by_bridge(self, name: str) -> Optional[ProtocolSpec]:
        """Lowering's view of a bridge class (no type arguments): the pin the
        call drives. An adapter bridge reports its own API's method."""
        hit = self._bridges().get(_base_name(name))
        if hit is None:
            return None
        tr, ad = hit
        return tr.protocol_spec(ad.method if ad else None)

    def bridge_names(self) -> List[str]:
        return sorted(self._bridges())

    def _in_kit(self, kit: str, api: str, kind: str, endpoint: str
                ) -> Tuple[Optional[Transactor], Optional[Adapter]]:
        k = self.kits.get(kit)
        if k is None:
            raise KitError(f"endpoint {endpoint}: kit {kit!r} is not loaded "
                           f"(loaded: {sorted(self.kits)})")
        for t in k.transactors:
            if t.api == api and t.endpoint == kind:
                return t, None
        for a in k.adapters:
            if a.from_api == api and a.from_endpoint == kind:
                return _target(k, a), a
        return None, None

    def resolve(self, api: str, kind: str, type_args: TypeArgs = None,
                overrides: Optional[ShellMap] = None, endpoint: Optional[str] = None
                ) -> Resolution:
        """The transactor for an endpoint named *endpoint* whose API class is
        *api* (no type arguments) and kind is ``port`` or ``export``."""
        if kind not in ENDPOINT_KINDS:
            raise KitError(f"endpoint kind {kind!r}; expected one of {list(ENDPOINT_KINDS)}")
        ep = endpoint or api
        smap = overrides or ShellMap()
        choice = smap.endpoints.get(ep)
        if choice is not None and choice.omit:
            return Resolution(endpoint=ep, api=api, kind=kind, source="omit")
        tr = ad = None
        source = None
        for src, ch in (("override", choice), ("default", smap.defaults.get(api))):
            if ch is not None and ch.kit is not None:
                tr, ad = self._in_kit(ch.kit, api, kind, ep)
                if tr is None:
                    raise KitError(self._message(ep, api, kind,
                                                 f"the {src} kit {ch.kit!r} does not serve it"))
                source = src
                break
        if tr is None:
            exact = [t for t in self.transactors() if t.api == api and t.endpoint == kind]
            if len(exact) > 1:
                raise KitError(f"endpoint {ep} ({kind} of {api}): kits "
                               f"{', '.join(t.kit for t in exact)} all serve it; "
                               f"choose one in shell.yaml (endpoints or defaults)")
            if exact:
                tr, source = exact[0], "exact"
        if tr is None:
            via = [(a, _target(self.kits[a.kit], a)) for a in self.adapters()
                   if a.from_api == api and a.from_endpoint == kind]
            if len(via) > 1:
                raise KitError(f"endpoint {ep} ({kind} of {api}): adapters in kits "
                               f"{', '.join(a.kit for a, _ in via)} all serve it; "
                               f"choose one in shell.yaml (endpoints or defaults)")
            if via:
                (ad, tr), source = via[0], "adapter"
        if tr is None:
            raise KitError(self._message(ep, api, kind, "no kit serves it"))
        values = self._type_values(tr, type_args, ep)
        bridge = _subst((ad or tr).bridge, values, f"{tr.kit} bridge")
        params = {k: _subst(v, values, f"{tr.kit} params.{k}") for k, v in tr.params.items()}
        pins = pin_names(tr, ep, smap.pin_style, choice.pins if choice else None)
        return Resolution(endpoint=ep, api=api, kind=kind, source=source, transactor=tr,
                          adapter=ad, bridge=bridge, module=tr.module, params=params, pins=pins)

    @staticmethod
    def _type_values(tr: Transactor, type_args: TypeArgs, ep: str) -> Dict[str, str]:
        if type_args is None:
            return {}
        if isinstance(type_args, Mapping):
            return dict(type_args)
        args = list(type_args)
        if len(args) != len(tr.api_params):
            raise KitError(f"endpoint {ep}: {tr.api} takes {len(tr.api_params)} type "
                           f"argument(s) {tr.api_params}; got {args}")
        return dict(zip(tr.api_params, args))

    def _message(self, ep: str, api: str, kind: str, why: str) -> str:
        """R4: name the endpoint, its API and the nearest kits."""
        near = []
        for t in self.transactors():
            if t.api == api and t.endpoint != kind:
                near.append(f"{t.kit} serves {api} as an {t.endpoint}" if t.endpoint == "export"
                            else f"{t.kit} serves {api} as a {t.endpoint}")
        for a in self.adapters():
            if a.from_api == api and a.from_endpoint != kind:
                near.append(f"{a.kit} adapts {api} ({a.from_endpoint}) onto {a.to_api}")
        for t in self.transactors():
            if t.endpoint == kind and t.api != api:
                near.append(f"{t.kit} serves {t.api} as a {kind}; an adapter from {api} "
                            f"would reach it")
        tail = ("; nearest: " + "; ".join(near)) if near else "; no kit is close"
        return f"endpoint {ep} ({kind} of {api}): {why}{tail}"


# ---------------------------------------------------------------------------
# Stale-map check (R6)
# ---------------------------------------------------------------------------

#: ``reader(module) -> {port: "in"|"out"|"inout"}``: the module's real port
#: list, read from the SV by the caller (fw-hdl passes a pyslang reader).
PortReader = Callable[[str], Mapping[str, str]]


def check_ports(tr: Transactor, reader: PortReader) -> List[str]:
    """Where the kit's ``ports``/``directions`` disagree with the module's real
    port list. Directions are the module's own: a shell output is a module output."""
    try:
        real = dict(reader(tr.module))
    except KeyError:
        return [f"{tr.kit}: module {tr.module} not found"]
    errs = []
    expect = {tr.ports[r]: tr.directions[r] for r in tr.ports}
    for port, dr in expect.items():
        if port not in real:
            errs.append(f"{tr.kit}: {tr.module} has no port {port!r} "
                        f"(the kit names it; the module has {sorted(real)})")
        elif real[port] != dr:
            errs.append(f"{tr.kit}: {tr.module}.{port} is {real[port]}, the kit says {dr}")
    known = set(expect) | {p for p in (tr.clock, tr.reset) if p}
    for port in sorted(set(real) - known):
        errs.append(f"{tr.kit}: {tr.module} has port {port!r}, which the kit does not map")
    return errs
