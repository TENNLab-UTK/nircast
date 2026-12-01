"""nircast's own graph checks, reported with codes and the user's names.

File-format rules (names, edges, ports, `nirx.*` metadata) are `nirx.validate`.
`check_supported` runs on the file as written and refuses node types nircast cannot
compile; `validate_graph` runs on the finished `NodeGraph`, since port arity and shapes
need primitive ports. Compiler invariants are checked separately by `ir.verify`.
"""

from __future__ import annotations

import nir
from nirx.authoring import PrimitiveInstance
from nirx.primitives.canonical import encode
from nirx.semantics import NODE_TYPES

from nircast.diagnostics import Severity, emit
from nircast.ir.nodes import (
    STRUCTURAL_TYPES,
    Input,
    NodeGraph,
    Output,
    PrimitiveNode,
    declared_ports,
    port_shape,
)

__all__ = ["SCALE_GUARD", "check_supported", "validate_graph"]

#: Node count above which import warns. One node per synapse means `O(E)` HDF5 groups
#: (about 10**6 at N = 10,000 and 1% density), which imports slowly.
SCALE_GUARD = 10_000


def check_supported(graph: nir.NIRGraph, prefix: tuple[str, ...] = ()) -> None:
    """Every node must be a primitive, a built-in neuron type, or a structural type
    nircast compiles."""
    where = f" in subgraph {'.'.join(prefix)!r}" if prefix else ""
    for name, node in graph.nodes.items():
        if isinstance(node, nir.NIRGraph):
            check_supported(node, (*prefix, name))
            continue
        type_name = type(node).__name__
        if (
            not isinstance(node, PrimitiveInstance)
            and type_name not in NODE_TYPES
            and type_name not in STRUCTURAL_TYPES
        ):
            emit(
                "unknown-node-type",
                f"{name!r}{where} has node type {type_name!r}, which nircast does "
                f"not know",
                severity=Severity.ERROR,
            )


def validate_graph(graph: NodeGraph) -> None:
    """Semantic checks, on the finished IR."""
    _check_ports(graph)
    _check_shapes(graph)
    _check_reachability(graph)
    _check_scale(graph)
    _check_primitive_collisions(graph)


def _check_ports(graph: NodeGraph) -> None:
    known = graph.by_name
    for edge in graph.edges:
        _, out_ports = declared_ports(known[edge.src])
        in_ports, _ = declared_ports(known[edge.dst])
        if edge.src_port not in out_ports:
            emit(
                "port-arity",
                f"{edge.src!r} has no output port {edge.src_port!r}; it declares "
                f"{', '.join(sorted(out_ports))}",
                severity=Severity.ERROR,
            )
        if edge.dst_port not in in_ports:
            emit(
                "port-arity",
                f"{edge.dst!r} has no input port {edge.dst_port!r}; it declares "
                f"{', '.join(sorted(in_ports))}",
                severity=Severity.ERROR,
            )


def _check_shapes(graph: NodeGraph) -> None:
    """Shapes must agree across an edge, since an edge is the identity map.

    Compared by element count, so `(C, H, W)` matches its flattened size.
    """
    known = graph.by_name
    for edge in graph.edges:
        out_shape = port_shape(known[edge.src], "out")
        in_shape = port_shape(known[edge.dst], "in")
        produced, consumed = _elements(out_shape), _elements(in_shape)
        if produced and consumed and produced != consumed:
            emit(
                "shape-mismatch",
                f"{edge.src!r} produces {out_shape} ({produced} values) but "
                f"{edge.dst!r} consumes {in_shape} ({consumed} values)",
                severity=Severity.ERROR,
            )


def _elements(shape: tuple[int, ...]) -> int:
    count = 1
    for dim in shape:
        count *= dim
    return count if shape else 0


def _check_reachability(graph: NodeGraph) -> None:
    """A node that no `Input` reaches, or that reaches no `Output`, is probably a
    mistake.

    A warning only, since a partially built graph is legitimate to compile.
    """
    forward: dict[str, list[str]] = {node.name: [] for node in graph.nodes}
    backward: dict[str, list[str]] = {node.name: [] for node in graph.nodes}
    for edge in graph.edges:
        forward[edge.src].append(edge.dst)
        backward[edge.dst].append(edge.src)

    sources = [node.name for node in graph.nodes if isinstance(node, Input)]
    sinks = [node.name for node in graph.nodes if isinstance(node, Output)]
    if not sources and not sinks:
        return

    downstream = _reachable(sources, forward)
    upstream = _reachable(sinks, backward)
    for node in graph.nodes:
        if sources and node.name not in downstream:
            emit(
                "unreachable-node",
                f"{node.name!r} is not reachable from any Input node",
            )
        elif sinks and node.name not in upstream:
            emit("unreachable-node", f"{node.name!r} reaches no Output node")


def _reachable(roots: list[str], adjacency: dict[str, list[str]]) -> set[str]:
    seen = set(roots)
    stack = list(roots)
    while stack:
        for neighbour in adjacency[stack.pop()]:
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return seen


def _check_primitive_collisions(graph: NodeGraph) -> None:
    """Two different primitive ASTs sharing one registry name is a corrupted identity.

    The writer checks custom nodes against each other, but a custom primitive named
    e.g. ``nir.lif`` only collides with a vanilla `LIF` after elaboration, so it is
    checked here.
    """
    owners: dict[str, str] = {}
    definitions: dict[str, str] = {}
    for node in graph.nodes:
        if not isinstance(node, PrimitiveNode):
            continue
        key = node.primitive.name
        blob = encode(node.primitive)
        if definitions.setdefault(key, blob) != blob:
            emit(
                "primitive-collision",
                f"{owners[key]!r} and {node.name!r} both define a primitive named "
                f"{key!r}, but their definitions differ. A registry name is an "
                f"identity: give one of them its own name with primitive_name=",
                severity=Severity.ERROR,
            )
        owners.setdefault(key, node.name)


def _check_scale(graph: NodeGraph) -> None:
    """Warn when the node count exceeds `SCALE_GUARD`.

    Normalization makes execution efficient but cannot speed up import, so the message
    suggests exporting in population form.
    """
    if len(graph.nodes) > SCALE_GUARD:
        emit(
            "graph-scale",
            f"this graph has {len(graph.nodes)} nodes, which usually means one node "
            f"per neuron or per synapse. Import and normalization will work but "
            f"will be slow; exporting in population form is dramatically cheaper",
        )
