"""LIF whose adaptive-threshold feature is switched on by a parameter.

Test fixture for constant folding: one definition covers three cases that differ only in
the dict you hand `fold`:

- ``gate = 1``: the condition folds to true, the arm survives, and ``1 / adapt`` is a
  live call site;
- ``gate = 0``: the condition folds to false and the whole arm disappears, taking the
  division with it;
- ``gate = 0, adapt = 0``: the division by zero sits in a branch folding is about to
  delete and must not be reported, while the same binding with ``gate = 1`` must
  raise ``error[division-by-zero]`` pointing at this file.

The last pair is the poisoning rule in one primitive. The definition is valid: whether
it compiles is a property of the binding, not the source, so it does not live among the
broken fixtures.

Lowering turns `if` into predication, so without folding the switched-off arm costs area
every timestep.
"""

from __future__ import annotations

import nirx


class GatedLIF(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    a = nirx.State(init=0.0)

    tau = nirx.Param()
    v_th = nirx.Param()
    gate = nirx.Param(dtype=int)
    adapt = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.exp(-1 / self.tau) * self.v + self.i

        if self.gate > 0:
            self.a = self.a + (1 / self.adapt) * self.v
        else:
            self.a = 0.0

        self.fired = self.v >= self.v_th + self.a

        if self.fired:
            self.v = 0.0
