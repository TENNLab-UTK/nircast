"""A feedthrough-free primitive: its output depends on no input port.

Every other primitive in the corpus is combinationally feedthrough on its main input
port (`LatchLIF` feeds through on `input`, just not on `gate`). This one uses the
Lava/Loihi ordering, where the spike decision reads last timestep's membrane before this
timestep's input is integrated; `nirx/semantics/spyx.py` is a real instance of it. It
hard-resets to zero rather than using spyx's subtractive reset, since only the ordering
matters here.

Two such neurons in series must not both be level 0: the second one's state update needs
the first one's output from the same timestep, even though neither one's declared output
depends on its own input (see `analysis/recurrence.py::levels()`). This fixture gives
`tests/test_recurrence.py` minimal regression coverage of that without spyx/JAX.
"""

from __future__ import annotations

import nirx


class FiresFirstLIF(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)

    tau = nirx.Param()
    r = nirx.Param()
    v_th = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        # Fire decision first, from the old v, before this step's input is read. This is
        # what makes `output` (== `fired`) depend on no input port.
        self.fired = self.v > self.v_th
        if self.fired:
            self.v = 0.0
        self.v = self.v + (1 / self.tau) * (self.r * self.input - self.v)
