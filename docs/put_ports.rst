.. _put-ports:

Buffers of Put Ports
====================

A lowered module offers an item on a channel with a *put*: ``ch.put(item)`` in
a module written as one process (P-form), ``ch.load(item)`` under ``ch.room``
in one written as guarded actions (G-form).  The option ``port_depth``
(``RunLowerOptions.port_depth``; ``run_port_depth`` of fw-hdl-fe-sv's
``emit_module_top``) says what stands between the put and the pins::

    wr_eng.aw=0s;wr_eng.w=2        <component>.<port>=<depth>, the last entry of a port counts

.. list-table::
   :header-rows: 1
   :widths: 12 88

   * - Depth
     - Meaning
   * - *(none)*
     - One slot, in both forms.  The put is done once the item is in the slot.
   * - ``1``, ``2``, ...
     - That many slots.
   * - ``1p``
     - One slot that takes a new item in the cycle the last one leaves.
   * - ``0``
     - No slot.  In a P-form module ``put`` returns when the item is *taken*.
   * - ``0s``
     - No slot: ``valid`` and the item come from the module's own registers.
       Where another put waits on the loading action, the action is split (below).
   * - ``0t``
     - As ``0s``, never split: the loading action waits until the item is taken.
   * - ``0c``
     - As ``0t``, and the load may stand under a condition in its action.

``0s``, ``0t`` and ``0c`` are for G-form modules, and are accepted only if the
item holds until it is taken.

.. warning::

   With ``0`` or ``0t``, everything after the put waits for the consumer.  An
   AXI write engine that offers write data after its address then hangs with a
   subordinate that takes data before the address, which AXI allows.  Use them
   only where the consumer takes the item without waiting for another channel
   of the same module, such as a read address.

The split of ``0s``
-------------------

An action that loads the port and lets others go on, such as ::

    if (run && !bon && left != 0 && aw.room) begin : issue_aw
      aw.load('{addr: addr, len: len});
      addr <= addr + b;  left <= left - b;  bon <= 1;
    end

becomes two (``passes/putsplit.py``).  The first makes the item pending and
does the writes the item does not depend on, so the data can start.  The
second, when the item is taken, does the others::

    issue_aw       : guard && !issue_aw_pend      left, bon;   issue_aw_pend <= 1
    issue_aw_taken : issue_aw_pend && aw.ready    addr;        issue_aw_pend <= 0

The item needs no second copy.  Actions that write its registers, or read one
whose write is delayed, wait until it is taken.  Where nothing waits on the
loading action it stays whole and has no flag.

The lowering stops with the reason where a split would hold back another put
port, or could do what the source does not.  ``0t`` keeps such an action whole
if the consumer allows it; otherwise use depth 1.
