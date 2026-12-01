"""Normalization: `NodeGraph` to `PopulationGraph`.

Steps, in order:

    verify_no_combinational_cycles   precondition from passes.recurrence; levelization
                                     needs a DAG
      |
    levels                           analysis.recurrence
      |
    coalesce                         partition by (canonical AST, level); stack
                                     parameters; infer scope; fold uniform ones
      |
    fuse                             structural paths become stage pipelines; mergeable
                                     ones become one matrix; delays retime and classify
      |
    verify_population_graph          IR invariants

Levelization precedes grouping because neurons executed in one array operation must be
independent within a timestep, which nodes at the same level are.

Normalization emits no diagnostics; user errors are caught at import. A failure here is
a `VerifyError`, a compiler bug.
"""

from __future__ import annotations

from nircast.analysis.recurrence import levels
from nircast.ir.nodes import Input, NodeGraph, Output, port_shape
from nircast.ir.populations import Boundary, PopulationGraph
from nircast.ir.verify import verify_no_combinational_cycles, verify_population_graph
from nircast.passes.normalize.coalesce import Placement, coalesce
from nircast.passes.normalize.fuse import fuse

__all__ = ["normalize"]


def normalize(graph: NodeGraph, *, verify: bool = True) -> PopulationGraph:
    """Lower an imported graph to canonical executable form.

    ``verify`` runs the output invariant checks. The acyclicity precondition is always
    checked, since levelization would otherwise fail less legibly.
    """
    verify_no_combinational_cycles(graph)
    populations, placement = coalesce(graph, levels(graph))

    boundaries = tuple(
        Boundary(
            name=node.name,
            kind="input" if isinstance(node, Input) else "output",
            shape=port_shape(node, "out" if isinstance(node, Input) else "in"),
            dtype=node.dtype,
            range=node.range,
        )
        for node in graph.nodes
        if isinstance(node, Input | Output)
    )

    sizes = {population.id: population.n for population in populations}
    boundary_placement: Placement = {}
    for boundary in boundaries:
        sizes[boundary.name] = boundary.n
        boundary_placement[boundary.name] = (boundary.name, 0, boundary.n)

    result = PopulationGraph(
        populations=populations,
        boundaries=boundaries,
        blocks=fuse(graph, {**placement, **boundary_placement}, sizes),
        nir_version=graph.nir_version,
        nirx_version=graph.nirx_version,
        metadata=dict(graph.metadata),
    )
    if verify:
        verify_population_graph(result)
    return result
