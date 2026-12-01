"""The compiler's intermediate representations.

Three levels, in lowering order:

- `NodeGraph`: NIR-shaped nodes and port-qualified edges, produced by import.
- `PopulationGraph`: populations grouped by (primitive, level), typed connection
  blocks and delay structure, produced by normalization.
- `<Target>Plan`: buffers, kernels and schedule, one per target.

The levels are separate types because the verifier enforces different invariants at
each, and a pass cannot consume a graph that has not been normalized. `eval.py` is the
reference semantics of a `PopulationGraph` that targets are checked against.
`fingerprint` and `population_fingerprint` share one `absorb`, so both digests treat
numpy dtypes the same way.
"""

from nircast.ir.eval import Evaluator
from nircast.ir.nodes import (
    STRUCTURAL_TYPES,
    Affine,
    AvgPool2d,
    Conv1d,
    Conv2d,
    Delay,
    Edge,
    Flatten,
    Input,
    Linear,
    Node,
    NodeGraph,
    Output,
    PrimitiveNode,
    Structural,
    SumPool2d,
    declared_ports,
    fingerprint,
    port_shape,
)
from nircast.ir.populations import (
    AvgPool2dStage,
    Block,
    Boundary,
    Conv1dStage,
    Conv2dStage,
    DelayStage,
    MatrixStage,
    Member,
    Population,
    PopulationGraph,
    Scope,
    Stage,
    SumPool2dStage,
    pad_empty_rows,
    population_fingerprint,
)
from nircast.ir.verify import (
    VerifyError,
    verify_no_combinational_cycles,
    verify_node_graph,
    verify_population_graph,
)

__all__ = [
    "STRUCTURAL_TYPES",
    "Affine",
    "AvgPool2d",
    "AvgPool2dStage",
    "Block",
    "Boundary",
    "Conv1d",
    "Conv1dStage",
    "Conv2d",
    "Conv2dStage",
    "Delay",
    "DelayStage",
    "Edge",
    "Evaluator",
    "Flatten",
    "Input",
    "Linear",
    "MatrixStage",
    "Member",
    "Node",
    "NodeGraph",
    "Output",
    "Population",
    "PopulationGraph",
    "PrimitiveNode",
    "Scope",
    "Stage",
    "Structural",
    "SumPool2d",
    "SumPool2dStage",
    "VerifyError",
    "declared_ports",
    "fingerprint",
    "pad_empty_rows",
    "population_fingerprint",
    "port_shape",
    "verify_no_combinational_cycles",
    "verify_node_graph",
    "verify_population_graph",
]
