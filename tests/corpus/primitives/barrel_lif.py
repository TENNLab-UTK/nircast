"""Integer LIF whose leak shift is a runtime amount.

Test fixture, not a recommended primitive. `IntegerLIF` shifts by a `Param`, which is
compile-time and therefore a wire; this one shifts by an amount derived from state,
which is a barrel shifter. A target with a fixed shifter but no barrel shifter must
accept the first and reject the second. Without this fixture ``cost_of`` returning
`CHEAP` for a shift would never be tested.

The dynamics (a neuron that leaks harder the further it is from rest) only exist to
make an operand runtime.
"""

from __future__ import annotations

import nirx


class BarrelLIF(nirx.SpikingPrimitive):
    v = nirx.State(dtype=int, init=0)

    v_th = nirx.Param(dtype=int)
    max_shift = nirx.Param(dtype=int)

    i = nirx.InputPort(dtype=int)

    def step(self) -> None:
        # A state-dependent shift amount: nothing here is known before the network runs.
        amount = nirx.min(nirx.abs(self.v) >> 4, self.max_shift)
        self.v = (self.v >> amount) + self.i

        self.fired = self.v >= self.v_th

        if self.fired:
            self.v = 0
