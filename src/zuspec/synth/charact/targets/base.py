"""The interface of a characterization flow."""


class Target:
    """Builds and times the :mod:`..ops` designs for one techlib corner.

    The driver (:func:`zuspec.synth.charact.measure`) writes each design's
    ``char.sv`` to its own directory, then calls :meth:`synth` once and
    :meth:`time` per seed there. With ``reuse``, a step whose outputs exist
    reads them instead of running the tools again.
    """
    #: the executables the flow runs
    tools = ()
    #: the :data:`..ops.EXTRA_OPS` this flow measures by default
    extra_ops = ()

    def __init__(self, lib, corner):
        self.lib, self.corner = lib, corner

    def synth(self, d, reuse=False):
        """Synthesize ``d/char.sv``; the exit status."""
        raise NotImplementedError

    def time(self, d, seed, reuse=False):
        """One timing run: the critical path into ``y_q``, split as::

            {"seed", "sink", "sink_ok", "total", "clk_to_q", "setup",
             "wire_in", "wire_out"}  (ns; plus anything flow-specific)

        ``wire_in``/``wire_out`` are the interconnect out of the launching
        register and into ``y_q``; ``sink_ok`` says the path ends at ``y_q``.
        None when the run failed.
        """
        raise NotImplementedError

    def versions(self, work):
        """``{tool: version}`` of the flow's tools, for the model's provenance
        (read from the logs under ``work`` when the flow can; else ``{}``)."""
        return {}

    def area(self, d, ins, wy):
        """``(area, cells)`` of the operator alone (``ins``/``wy`` from ``ops.design``)."""
        raise NotImplementedError
