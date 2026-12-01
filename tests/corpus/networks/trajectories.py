"""One-neuron graphs wrapping `tests.corpus.closed_form.TRAJECTORIES`.

A `Trajectory` names a built-in, its parameters and a constant drive. A graph evaluator
needs it wrapped as `Input → <node> → Output`. There is no matrix between the boundary
and the neuron (an unweighted edge normalizes to a block with no stages), so the input
port sees the caller's value unchanged and the comparison tests only the neuron.

These are kept out of `NETWORKS`: they would multiply every parametrized property suite
for no coverage beyond `lif_chain`.
"""

from __future__ import annotations

import nir
import numpy as np

from tests.corpus.closed_form import TRAJECTORIES, Trajectory

__all__ = ["TRAJECTORY_NODES", "trajectory_net"]

#: NIR node class per built-in registry name. Spelled out because the registry maps node
#: types to primitives, not the other way round.
TRAJECTORY_NODES: dict[str, type[nir.NIRNode]] = {
    "nir.i": nir.I,
    "nir.if": nir.IF,
    "nir.li": nir.LI,
    "nir.lif": nir.LIF,
    "nir.cuba_li": nir.CubaLI,
    "nir.cuba_lif": nir.CubaLIF,
}


def trajectory_net(trajectory: Trajectory, *, n: int = 1) -> nir.NIRGraph:
    """`Input → <the trajectory's node> → Output`, `n` identical neurons wide.

    ``n > 1`` checks that the per-neuron loop indexes its parameters rather than
    reusing neuron 0's.
    """
    node_type = TRAJECTORY_NODES[trajectory.primitive_name]
    parameters = {
        name: np.full(n, value) for name, value in trajectory.params.items()
    }
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "neuron": node_type(**parameters),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "neuron"), ("neuron", "output")],
        type_check=False,
    )


def _covered() -> set[str]:
    """Every trajectory has a node class. Checked at import, so a new one cannot be
    skipped here."""
    missing = {
        trajectory.primitive_name
        for trajectory in TRAJECTORIES
        if trajectory.primitive_name not in TRAJECTORY_NODES
    }
    if missing:
        raise AssertionError(f"no NIR node class for {sorted(missing)}")
    return set(TRAJECTORY_NODES)


_covered()
