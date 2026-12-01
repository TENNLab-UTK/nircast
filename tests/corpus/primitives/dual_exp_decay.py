"""Two independent `nirx.exp` decays, for the partial-binding fold test.

Binding one parameter and not the other leaves exactly one `exp` call symbolic.
`GatedLIF` covers the single-`exp` fold cases; this fixture covers two independent
calls, decoupled from any real neuron model.
"""

from __future__ import annotations

import nirx


class DualExpDecay(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    a = nirx.State(init=0.0)

    tau = nirx.Param()
    tau_a = nirx.Param()
    v_th = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.exp(-1 / self.tau) * self.v + self.i
        self.a = nirx.exp(-1 / self.tau_a) * self.a

        self.fired = self.v >= self.v_th

        if self.fired:
            self.v = 0.0
