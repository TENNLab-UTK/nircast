"""Event vs continuous classification of output ports.

An event port transmits only when the neuron fires; a continuous port transmits every
timestep. The test folds the output expression with ``fired`` forced to ``False``: if
it folds to 0 (``f(v) if fired else 0``) the port is event, otherwise continuous. Only
the unfolded primitive definition is needed.
"""

from __future__ import annotations

from enum import StrEnum

from nirx.diagnostics import NirxError
from nirx.primitives.expr import PrimitiveDef

from nircast.analysis.fold import fold

__all__ = ["Sparsity", "classify_ports", "is_binary_spike"]


class Sparsity(StrEnum):
    EVENT = "event"
    CONTINUOUS = "continuous"


def classify_ports(ast: PrimitiveDef) -> dict[str, Sparsity]:
    """One classification per declared output port, in declaration order.

    A `NonSpikingPrimitive` has no ``fired``, so every output is continuous.

    A domain error raised under the hypothetical ``fired=False`` override is treated
    as inconclusive and the whole primitive falls back to continuous. This is sound,
    not precise.
    """
    if ast.fired is None:
        return {decl.name: Sparsity.CONTINUOUS for decl in ast.outputs}
    try:
        probed = fold(ast, overrides={ast.fired: False})
    except NirxError:
        return {decl.name: Sparsity.CONTINUOUS for decl in ast.outputs}
    result: dict[str, Sparsity] = {}
    for decl in ast.outputs:
        node = probed.values[probed.output_values[decl.name]]
        is_zero = node.op == "const" and node.value == 0
        result[decl.name] = Sparsity.EVENT if is_zero else Sparsity.CONTINUOUS
    return result


def is_binary_spike(ast: PrimitiveDef, port: str) -> bool:
    """Whether event port ``port`` transmits the value ``1`` on every fire.

    The one-bit spike-history and add-if-set realizations need this, and an event
    classification alone does not imply it: ``self.v if self.fired else 0`` is an
    event port that transmits the membrane potential.

    The probe forces ``fired`` to ``True`` and checks the port folds to the constant
    ``1``. Sound, not precise: a fired branch that is 1 only for particular
    parameter values is rejected.
    """
    assert ast.fired is not None, "is_binary_spike requires a spiking primitive"
    try:
        probed = fold(ast, overrides={ast.fired: True})
    except NirxError:
        return False
    node = probed.values[probed.output_values[port]]
    return node.op == "const" and node.value == 1
