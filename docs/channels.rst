Channels between engines
========================

A design is often a chain of engines, each a component with a ``run()`` that
takes items from a get port and gives items to a put port. When one engine
feeds another, the parent component states it as a **channel**. Zuspec Synthesis
joins the two engines inside the parent, and can also cut out a stage that only
passes items on, or give a channel one buffer in place of two.

Stating a channel
-----------------

A channel is an ``ApiConnection`` of kind ``channel`` in the parent's
``api_connections``, from the producer's put port to the consumer's get port,
each as instance and port::

   ir.ApiConnection(kind="channel", src=["s", "o"], dst=["m", "i"])

The fw-hdl-fe-sv front end records one for each ``rv_if`` net of a module top
that connects one engine's ``prod`` port to one engine's ``cons`` port and
nothing else. A net that also goes to the top's pins is not a channel.

How the pins are joined
-----------------------

``lower_sync_xings`` (``passes/sync_xing_lower.py``) turns each port into
``<port>_valid``, ``<port>_ready`` and ``<port>_data`` pins. The pins of a
channel are connected by nets of the parent, not lifted to its own ports, and
there is no wrapper module. The nets are named after the producer's end,
``<instance>_<port>_<role>``:

.. code-block:: systemverilog

   logic s_o_valid;
   logic s_o_ready;
   it_t s_o_data;

   src s (.clk(clk), .rst(rst), /* ... */
     .o_valid(s_o_valid), .o_ready(s_o_ready), .o_data(s_o_data));
   mid m (.clk(clk), .rst(rst),
     .i_valid(s_o_valid), .i_ready(s_o_ready), .i_data(s_o_data), /* ... */);

These are errors (``FW-E-EMIT-CHANNEL``): an end that is not a port of an
instance, a port in two channels, an end that did not become pins, a channel
that does not go from a put port to a get port, and two ports with different
item types.

Cutting out a pass-through stage
--------------------------------

``cut_pass_through(ctxt, top, names)`` (``passes/channels.py``) removes the
named instances: ``p -> m -> q`` becomes ``p -> q``. The items and their order
stay the same. The stage's latency and storage go, so cycle timing changes.
From fw-hdl-fe-sv, use ``emit_module_top(..., bypass=["m"])``. Nothing is cut
unless it is named.

The stage must be a pure pass-through: one get port and one put port of the
same item type, each on one channel, no state, and one action that, when there
is an item and room, loads the unchanged item and pops it:

.. code-block:: systemverilog

   always_ff @(posedge clk)
     if (!rst && i.has && o.room) begin : pass
       o.load(i.item); i.pop();
     end

Anything else is refused with a ``ChannelError`` (a ``ValueError``) that says
why. For a stage that loads ``~i.item.v``::

   cannot cut out 'm': 'mid' is not a pass-through: action 'pass' loads 'o'
   with something other than the unchanged item of 'i'

The check matches the form above, not every equivalent one, so a stage written
another way can be refused even though it passes items on.

The SystemVerilog front end drops a leading ``!rst &&`` from a guard, because
the lowering adds the reset itself. A stage is therefore treated the same with
or without it.

One shared buffer per channel
-----------------------------

By default each end of a channel has its own buffer.
``share_channels(ctxt, top, shared)`` returns the ``RunLowerOptions.port_depth``
entries that give a channel one 2-entry buffer, at the producer: depth 2 at the
put port and 0 at the get port. The channel still carries one item per clock,
with one cycle from load to has.

``shared`` names channels by their consumer end, ``<component>.<port>``, or is
``all``. From fw-hdl-fe-sv, use ``emit_module_top(..., shared=["mid.i"])``; an
explicit ``run_port_depth`` entry for the same port wins.

Depths belong to a component, not to an instance. If a component is used more
than once, its depths hold for all its instances, including those on channels
that were not named.

With a split engine
-------------------

When ``emit_module_top`` splits an engine per stream (``split={"x": ""}``), each
channel goes to the part that has its stream. Nets and outer pins keep the
unsplit names (``x_o0_valid``), and ``shared`` takes the engine's own module
name (``duo.i0``). ``bypass`` works on the parts, so it needs a part's instance
name, such as ``x_s0``.

Versions
--------

Update zuspec-synth and fw-hdl-fe-sv together: an fw-hdl-fe-sv whose
``emit_module_top`` has no wrapper module needs a zuspec-synth with
``passes/channels.py``.
