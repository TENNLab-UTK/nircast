"""Per-level IR invariant checks.

These are pass postconditions, so a failure is a compiler bug, not a user error.
User-facing validation lives in `nircast.passes.import_.validate` and runs first.
Enabled in debug builds and the test suite.
"""

from __future__ import annotations

import numpy as np

from nircast.ir.nodes import Delay, Input, NodeGraph, Output, PrimitiveNode
from nircast.ir.populations import (
    Block,
    DelayStage,
    MatrixStage,
    Population,
    PopulationGraph,
    Scope,
    Stage,
)

__all__ = [
    "VerifyError",
    "verify_no_combinational_cycles",
    "verify_node_graph",
    "verify_population_graph",
]


class VerifyError(AssertionError):
    """An IR invariant was violated. Always a compiler bug."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerifyError(message)


def verify_node_graph(graph: NodeGraph) -> None:
    """Everything a `NodeGraph` promises its consumers.

    These are the invariants normalization relies on.
    """
    names = [node.name for node in graph.nodes]
    _require(len(names) == len(set(names)), "node names are not unique")
    _require(names == sorted(names), "nodes are not in sorted order")

    edge_keys = [(e.src, e.src_port, e.dst, e.dst_port) for e in graph.edges]
    _require(edge_keys == sorted(edge_keys), "edges are not in sorted order")
    _require(len(edge_keys) == len(set(edge_keys)), "duplicate edge survived import")

    known = graph.by_name
    for edge in graph.edges:
        _require(edge.src in known, f"edge source {edge.src!r} is not a node")
        _require(edge.dst in known, f"edge destination {edge.dst!r} is not a node")
        _require(bool(edge.src_port), f"edge from {edge.src!r} has no source port")
        _require(bool(edge.dst_port), f"edge to {edge.dst!r} has no destination port")

    for node in graph.nodes:
        # Flattening removes interior boundaries, so a surviving Input/Output is
        # never nested.
        if isinstance(node, Input | Output):
            _require(
                node.hierarchy == (),
                f"{node.name!r} is a boundary node inside subgraph {node.hierarchy}",
            )
        if isinstance(node, PrimitiveNode):
            _verify_primitive(node)
        if isinstance(node, Delay):
            _require(
                node.delay.dtype.kind in "iu",
                f"{node.name!r} kept a non-integer delay past validation",
            )


def verify_no_combinational_cycles(graph: NodeGraph) -> None:
    """Cycle breaking's postcondition, and normalization's precondition.

    Not part of `verify_node_graph`, because the graph given to `passes.recurrence`
    may contain combinational cycles.

    A failure is a compiler bug: intra-node arcs only run input to output, so every
    cycle contains an inter-node edge where a delay can be inserted.
    """
    # Local import: `analysis` depends on `ir`, not the other way round.
    from nircast.analysis.recurrence import combinational_cycles

    cycles = combinational_cycles(graph)
    _require(
        not cycles,
        f"{len(cycles)} combinational cycle(s) survived delay insertion, the first "
        f"through {' → '.join(edge.src for edge in cycles[0])}"
        if cycles
        else "",
    )


def verify_population_graph(graph: PopulationGraph) -> None:
    """Everything a `PopulationGraph` promises the targets.

    Checks what targets would otherwise re-check: stages compose, per-neuron arrays
    have the right length, and the specialized AST reads only per-neuron parameters.
    Derived properties (delay classification, the empty-row flag) are not checked.
    """
    ids = [population.id for population in graph.populations]
    _require(len(ids) == len(set(ids)), "population ids are not unique")
    order = [(p.level, p.id) for p in graph.populations]
    _require(order == sorted(order), "populations are not in (level, id) order")

    names = [boundary.name for boundary in graph.boundaries]
    _require(len(names) == len(set(names)), "boundary names are not unique")
    _require(not (set(ids) & set(names)), "a population and a boundary share a name")

    for population in graph.populations:
        _verify_population(population)

    sizes = {population.id: population.n for population in graph.populations}
    for boundary in graph.boundaries:
        _require(
            boundary.kind in ("input", "output"),
            f"boundary {boundary.name!r} has kind {boundary.kind!r}",
        )
        sizes[boundary.name] = boundary.n

    for block in graph.blocks:
        _verify_block(block, graph, sizes)


def _verify_population(population: Population) -> None:
    offset = 0
    member_names = [member.name for member in population.members]
    _require(
        member_names == sorted(member_names),
        f"{population.id!r} holds members out of canonical name order",
    )
    _require(
        len(member_names) == len(set(member_names)),
        f"{population.id!r} holds a duplicated member",
    )
    for member in population.members:
        _require(
            member.offset == offset,
            f"{population.id!r} member {member.name!r} starts at {member.offset}, "
            f"not at {offset}; member slices must tile the population",
        )
        offset += member.neurons
    _require(
        offset == population.n,
        f"{population.id!r} declares n={population.n} but its members cover {offset}",
    )
    _require(population.level >= 0, f"{population.id!r} has level {population.level}")

    declared = {decl.name for decl in population.primitive.params}
    _require(
        set(population.params) == declared,
        f"{population.id!r} stacks {sorted(population.params)} but its primitive "
        f"declares {sorted(declared)}",
    )
    states = {decl.name for decl in population.primitive.state}
    _require(
        set(population.init) == states,
        f"{population.id!r} carries initial values for {sorted(population.init)} but "
        f"its primitive declares state {sorted(states)}",
    )
    for name, value in (*population.params.items(), *population.init.items()):
        if isinstance(value, np.ndarray):
            _require(
                value.shape == (population.n,),
                f"{population.id!r} holds {name!r} with shape {value.shape}, not "
                f"({population.n},)",
            )

    # Folding is a specialization against the uniform parameters, so a parameter the
    # specialized AST still reads must be one that varies across the population.
    still_read = {
        node.name
        for node in population.specialized.values
        if node.op == "param" and node.name is not None
    }
    varying = {
        name
        for name in population.params
        if population.scope_of(name) is Scope.PER_NEURON
    }
    _require(
        still_read <= varying,
        f"{population.id!r} specialized against uniform parameters but still reads "
        f"{sorted(still_read - varying)}",
    )
    _require(
        population.specialized.name == population.primitive.name,
        f"{population.id!r} specialized to a differently named primitive",
    )


def _stage_span(stage: Stage) -> tuple[int, int]:
    """``(elements in, elements out)`` for one stage."""
    if isinstance(stage, MatrixStage):
        return stage.n_in, stage.n_out
    if isinstance(stage, DelayStage):
        return stage.n, stage.n
    return (
        int(np.prod(stage.in_shape)) if stage.in_shape else 1,
        int(np.prod(stage.out_shape)) if stage.out_shape else 1,
    )


def _verify_block(
    block: Block, graph: PopulationGraph, sizes: dict[str, int]
) -> None:
    where = f"block {block.src}:{block.src_port} → {block.dst}:{block.dst_port}"
    _require(block.src in sizes, f"{where} names an unknown source")
    _require(block.dst in sizes, f"{where} names an unknown destination")

    populations = graph.by_id
    boundaries = graph.by_boundary
    if block.src in populations:
        _require(
            block.src_port in populations[block.src].out_ports,
            f"{where}: {block.src_port!r} is not an output port of {block.src!r}",
        )
    else:
        _require(
            boundaries[block.src].kind == "input"
            and block.src_port == boundaries[block.src].port,
            f"{where}: {block.src!r} does not produce on {block.src_port!r}",
        )
    if block.dst in populations:
        _require(
            block.dst_port in populations[block.dst].in_ports,
            f"{where}: {block.dst_port!r} is not an input port of {block.dst!r}",
        )
    else:
        _require(
            boundaries[block.dst].kind == "output"
            and block.dst_port == boundaries[block.dst].port,
            f"{where}: {block.dst!r} does not consume on {block.dst_port!r}",
        )

    _require(
        block.src_offset >= 0
        and block.src_offset + block.n_in <= sizes[block.src],
        f"{where} reads [{block.src_offset}, {block.src_offset + block.n_in}) of a "
        f"source holding {sizes[block.src]}",
    )
    _require(
        block.dst_offset >= 0
        and block.dst_offset + block.n_out <= sizes[block.dst],
        f"{where} writes [{block.dst_offset}, {block.dst_offset + block.n_out}) of a "
        f"destination holding {sizes[block.dst]}",
    )

    width = block.n_in
    for position, stage in enumerate(block.stages):
        entering, leaving = _stage_span(stage)
        _require(
            entering == width,
            f"{where} stage {position} ({type(stage).__name__}) consumes {entering} "
            f"elements where {width} arrive",
        )
        width = leaving
        if isinstance(stage, MatrixStage):
            _verify_matrix(stage, f"{where} stage {position}")
        if isinstance(stage, DelayStage):
            _require(
                stage.delay.dtype.kind in "iu" and bool(np.all(stage.delay >= 0)),
                f"{where} stage {position} holds a non-integral or negative delay",
            )
    _require(
        width == block.n_out,
        f"{where} produces {width} elements where {block.n_out} are expected",
    )


def _verify_matrix(matrix: MatrixStage, where: str) -> None:
    _require(
        matrix.indptr.shape == (matrix.n_out + 1,),
        f"{where}: indptr has {matrix.indptr.shape} entries, not {matrix.n_out + 1}",
    )
    _require(
        int(matrix.indptr[0]) == 0 and int(matrix.indptr[-1]) == matrix.nnz,
        f"{where}: indptr does not span the value array",
    )
    _require(
        bool(np.all(np.diff(matrix.indptr) >= 0)), f"{where}: indptr is not monotone"
    )
    _require(
        matrix.indices.shape == matrix.data.shape,
        f"{where}: {matrix.indices.size} indices for {matrix.data.size} values",
    )
    _require(
        matrix.nnz == 0 or bool(np.all(matrix.indices < matrix.n_in)),
        f"{where}: a column index exceeds n_in={matrix.n_in}",
    )
    _require(
        matrix.nnz == 0 or bool(np.all(matrix.indices >= 0)),
        f"{where}: a column index is negative",
    )
    if matrix.delays is not None:
        _require(
            matrix.delays.shape == matrix.data.shape
            and matrix.delays.dtype.kind in "iu"
            and bool(np.all(matrix.delays >= 0)),
            f"{where}: per-connection delays are missing, fractional, or negative",
        )
    if matrix.bias is not None:
        _require(
            matrix.bias.shape == (matrix.n_out,),
            f"{where}: bias has shape {matrix.bias.shape}, not ({matrix.n_out},)",
        )
    if matrix.nnz < 2:
        return
    # Strictly increasing (column, delay) within every row, vectorized because a
    # block can have one row per neuron and this runs between passes.
    delays = (
        np.zeros(matrix.nnz, dtype=np.int64) if matrix.delays is None else matrix.delays
    )
    stride = int(delays.max(initial=0)) + 1
    keys = matrix.indices.astype(np.int64) * stride + delays
    crosses_row = np.zeros(matrix.nnz - 1, dtype=bool)
    starts = matrix.indptr[1:-1]
    crosses_row[starts[(starts > 0) & (starts < matrix.nnz)] - 1] = True
    _require(
        bool(np.all((np.diff(keys) > 0) | crosses_row)),
        f"{where}: a row is not strictly sorted by (column, delay)",
    )


def _verify_primitive(node: PrimitiveNode) -> None:
    declared = {decl.name for decl in node.primitive.params}
    bound = set(node.params)
    _require(
        bound == declared,
        f"{node.name!r} binds {sorted(bound)} but its primitive declares "
        f"{sorted(declared)}",
    )
    _require(node.neurons > 0, f"{node.name!r} has empty shape {node.shape}")
    # The stored definition stays unfolded and shared; folding happens after scope
    # inference.
    _require(
        bool(node.primitive.params) or not bound,
        f"{node.name!r} carries bindings for a primitive with no parameters",
    )
