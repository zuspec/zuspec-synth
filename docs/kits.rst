Transactor kits and shell maps
==============================

``zuspec.synth.kits`` records which transactor serves an API, so that shell
generation and lowering read the same facts. There are two YAML formats, each with
a JSON Schema in the package (``zuspec.synth.kits.schema(name)``).

``zuspec.kit`` v1 (one file per kit, ``*_kit.yaml``, next to its SV)
--------------------------------------------------------------------

.. code-block:: yaml

   format: zuspec.kit
   version: 1
   kit: fw_rv
   protocol: rv
   transactors:
     - api: fw_rv_initiator_if        # the API class, without type arguments
       endpoint: port                 # port: the class calls it; export: provides it
       module: fw_rv_initiator_xtor   # what the shell instances
       params: {T: "$T"}              # $T: the API's type arguments (api_params, default [T])
       if_path: u_if                  # the interface the bridge holds; "" = the instance
       bridge: "fw_rv_initiator_bridge #($T)"
       ports:      {data: data, valid: valid, ready: ready}   # role -> module port
       directions: {data: out,  valid: out,   ready: in}      # role -> module port direction
       pins:       {data: "${ep}", valid: "${ep}_valid", ready: "${ep}_ready"}
       method: send                   # what lowering maps to the pins
       data_pin: data                 # the role carrying the payload (default data)
       registered: false
       flow_control: ready_valid      # ready_valid | valid | none
       mirror: fw_rv_target_xtor      # for a test bench on the same pins
       monitor: fw_rv_monitor_xtor
   adapters:
     - from: {api: fw_put_if, endpoint: port}
       to:   {api: fw_rv_initiator_if}            # endpoint defaults to from's
       bridge: "fw_put_to_rv_bridge #($T)"
       method: put

``zuspec.shell-map`` v1 (``shell.yaml``, a project's choices)
-------------------------------------------------------------

.. code-block:: yaml

   format: zuspec.shell-map
   version: 1
   top: pkt_engine
   pin_style: xls                     # fw (the kit's pins) or xls (<ep>, <ep>_vld, <ep>_rdy)
   defaults:                          # API class -> kit
     fw_put_if: {kit: fw_rv}
   endpoints:
     dbg_out: {omit: true}
     status:  {kit: fw_put, pins: {data: status_q}}
   clocks:
     core: {clock: clk, reset: rst_n, active_low: true}

Resolution
----------

``KitRegistry(paths).resolve(api, kind, type_args, shell_map, endpoint=...)`` tries
these sources in order and stops at the first that answers:

1. the per-endpoint kit in the map;
2. the per-API default in the map;
3. the one kit that serves the API exactly. Two such kits are an error until the map chooses;
4. a kit that serves the API through an adapter.

When nothing answers, ``KitError`` names the endpoint, its API and the kits that came
close:
- a kit that serves the API as the other kind of endpoint;
- an adapter from the API on the other kind;
- a kit that serves another API on the same kind, which an adapter could reach.

``by_bridge(name)`` gives lowering a bridge's ``ProtocolSpec``: protocol, method, data
port, pin direction and whether the pin is registered.

``check_ports(transactor, reader)`` compares a descriptor with the module's real port
list. The caller supplies ``reader`` (fw-hdl reads the SV with pyslang), so this
package needs no SV parser. A renamed or missing port is reported, not mis-wired.

The ``xls`` pin style uses the defaults of zuspec-be-xls ``CodegenOptions``: data
suffix ``""``, valid suffix ``_vld``, ready suffix ``_rdy``, clock ``clk`` and an
active-high reset ``rst``. A test keeps the two in step.
