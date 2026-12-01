"""Stateless non-spiking primitive: elementwise multiply by a parameter.

Semantically identical to `nirx.semantics.nir.Scale`, which makes it the control for the
divergent pairs (see ``li.py``): two independently written definitions of the same
computation must produce byte-identical canonical JSON, because primitive identity is
the AST and not the Python class. The only visible difference is the port name, ``i``
here against the built-in's ``input``.
"""

from __future__ import annotations

import nirx


class Scale(nirx.NonSpikingPrimitive):
    scale = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        self.output = self.scale * self.i
