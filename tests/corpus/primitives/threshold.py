"""Stateless spiking primitive, showing `State` is optional.

An intentional divergence from the built-in (see ``li.py``):
`nirx.semantics.nir.Threshold` fires on ``>``, following the `nir` package's docstrings;
this one fires on ``>=``. The pair pins the boundary case ``i == threshold`` in both
directions.

It also exercises the default output rule: a `SpikingPrimitive` that never assigns
``self.output`` emits a binary spike, materialized during lowering so nothing downstream
needs a special case.
"""

from __future__ import annotations

import nirx


class Threshold(nirx.SpikingPrimitive):
    threshold = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        self.fired = self.i >= self.threshold
