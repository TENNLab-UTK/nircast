"""Leaky integrator: the simplest stateful non-spiking primitive.

An intentional divergence from the built-in. `nirx.semantics.nir.LI` is the
authoritative `LI`; it uses forward Euler (``v + (1/tau)*(v_leak - v + r*i)``) with a
``v_leak`` parameter (NIR eq. 3). This one uses exponential Euler (``exp(-1/tau)*v +
r*i``) and has no ``v_leak``, as several simulators do.

The compiler must treat both identically (same lowering, folding and evaluation), which
shows a custom primitive may deviate from a built-in without being second-class. It also
keeps ``exp`` in the corpus on a stateful primitive, which no built-in exercises.

It is the standard illustration of combinational feedthrough: ``output`` depends on this
timestep's ``i``, so an ``LI`` in a cycle does not break it, even though it is stateful.
"""

from __future__ import annotations

import nirx


class LI(nirx.NonSpikingPrimitive):
    v = nirx.State(init=0.0)

    tau = nirx.Param()
    r = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.exp(-1 / self.tau) * self.v + self.r * self.i
        self.output = self.v
