"""Group discovery and parameter stacking.

Nodes are partitioned by (canonical primitive AST, level). Primitives are stored as
canonical JSON, so "same primitive" is an exact string lookup with no equivalence
reasoning: a missed merge is harmless, a wrong one would compile the wrong neuron.
Level is in the key because neurons executed together must be independent within a
timestep.

Parameter scope is inferred while stacking: a parameter on which every member agrees
is uniform and stored as a scalar, otherwise as a per-neuron array. Uniform parameters
are then folded into the specialized AST.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from nirx.primitives.canonical import encode
from nirx.primitives.expr import Literal, PrimitiveDef
from nirx.primitives.types import DType

from nircast.analysis.fold import fold
from nircast.ir.nodes import NodeGraph, ParamValue, PrimitiveNode
from nircast.ir.populations import Member, Population
from nircast.ir.verify import VerifyError

__all__ = ["Placement", "coalesce"]

#: Where a `NodeGraph` node's values ended up: ``(vertex id, offset, size)``. A boundary
#: maps to itself at offset 0; a primitive node to its population and slice.
Placement = dict[str, tuple[str, int, int]]


def coalesce(
    graph: NodeGraph, node_levels: dict[str, int]
) -> tuple[tuple[Population, ...], Placement]:
    """Partition primitive nodes into populations and stack their values."""
    groups: dict[tuple[str, int], list[PrimitiveNode]] = defaultdict(list)
    for node in graph.nodes:
        if isinstance(node, PrimitiveNode):
            groups[(encode(node.primitive), node_levels[node.name])].append(node)

    populations: list[Population] = []
    placement: Placement = {}
    for identifier, key in _identifiers(groups).items():
        members = sorted(groups[key], key=lambda node: node.name)
        populations.append(_build(identifier, key[1], members))
        offset = 0
        for node in members:
            placement[node.name] = (identifier, offset, node.neurons)
            offset += node.neurons
    return tuple(populations), placement


def _identifiers(
    groups: dict[tuple[str, int], list[PrimitiveNode]],
) -> dict[str, tuple[str, int]]:
    """``population id → group key``, from the grouping key and nothing else.

    Independent of node names, so exports of one network at different node
    granularity get the same ids, e.g. ``nir.lif@L0``.

    The ``#k`` suffix handles one name with two different ASTs. Import rejects that
    (`validate.py::_check_primitive_collisions`), so it is reachable only for a
    hand-built `NodeGraph`.
    """
    ordered = sorted(
        groups, key=lambda key: (key[1], groups[key][0].primitive.name, key[0])
    )
    identifiers: dict[str, tuple[str, int]] = {}
    taken: dict[str, int] = defaultdict(int)
    for key in ordered:
        stem = f"{groups[key][0].primitive.name}@L{key[1]}"
        taken[stem] += 1
        identifiers[stem if taken[stem] == 1 else f"{stem}#{taken[stem]}"] = key
    return identifiers


def _build(identifier: str, level: int, members: list[PrimitiveNode]) -> Population:
    primitive = members[0].primitive
    offsets: list[int] = []
    offset = 0
    for node in members:
        offsets.append(offset)
        offset += node.neurons

    params = {
        decl.name: _stack(
            [(node.params[decl.name], node.neurons) for node in members], decl.dtype
        )
        for decl in primitive.params
    }
    init = {
        decl.name: _stack(
            [(node.init.get(decl.name, decl.init), node.neurons) for node in members],
            decl.dtype,
        )
        for decl in primitive.state
    }
    range_override = {
        decl.name: (
            _stack_range_half(
                [
                    (node.range.get(decl.name, (-np.inf, np.inf))[0], node.neurons)
                    for node in members
                ]
            ),
            _stack_range_half(
                [
                    (node.range.get(decl.name, (-np.inf, np.inf))[1], node.neurons)
                    for node in members
                ]
            ),
        )
        for decl in primitive.state
    }
    origins = {node.origin for node in members}

    return Population(
        id=identifier,
        primitive=primitive,
        specialized=_specialize(primitive, params),
        level=level,
        n=offset,
        members=tuple(
            Member(
                name=node.name,
                hierarchy=node.hierarchy,
                offset=start,
                shape=node.shape,
                metadata=dict(node.metadata),
            )
            for node, start in zip(members, offsets, strict=True)
        ),
        params=params,
        init=init,
        range_override=range_override,
        origin=origins.pop() if len(origins) == 1 else None,
    )


def _specialize(primitive: PrimitiveDef, params: dict[str, ParamValue]) -> PrimitiveDef:
    """Fold against the uniform parameters, leaving the per-neuron ones as reads.

    The unfolded definition is left unchanged and shared.
    """
    uniform: dict[str, Literal] = {
        name: value
        for name, value in params.items()
        if not isinstance(value, np.ndarray)
    }
    return fold(primitive, uniform)


def _stack(
    contributions: list[tuple[ParamValue, int]], dtype: DType
) -> ParamValue:
    """One value per neuron, collapsed to a scalar where the population agrees.

    If every value is equal the result is a scalar, otherwise an array in member order.
    A `(C, H, W)` member contributes its values in C order, matching the population's
    linearization.
    """
    pieces: list[np.ndarray] = []
    for value, neurons in contributions:
        flat = np.asarray(value).ravel()
        if flat.size == 1:
            pieces.append(np.full(neurons, flat[0]))
        elif flat.size == neurons:
            pieces.append(flat)
        else:
            raise VerifyError(
                f"a node of {neurons} neurons carries {flat.size} values for one "
                f"parameter; import should have rejected the shape disagreement"
            )
    stacked = np.concatenate(pieces)
    if stacked.size and bool(np.all(stacked == stacked[0])):
        return _scalar(stacked[0], dtype)
    return stacked


def _stack_range_half(contributions: list[tuple[ParamValue, int]]) -> np.ndarray:
    """One lo (or hi) bound per neuron, with infinity for members without an override.

    Unlike `_stack`, never collapses to a scalar (`escape_bound` checks elements with
    `np.isfinite`) and never coerces to the state dtype (`int(inf)` would raise)."""
    pieces: list[np.ndarray] = []
    for value, neurons in contributions:
        flat = np.asarray(value, dtype=np.float64).ravel()
        if flat.size == 1:
            pieces.append(np.full(neurons, flat[0]))
        elif flat.size == neurons:
            pieces.append(flat)
        else:
            raise VerifyError(
                f"a node of {neurons} neurons carries {flat.size} values for one "
                f"state's range bound; import should have rejected the shape "
                f"disagreement"
            )
    return np.concatenate(pieces)


def _scalar(value: np.generic, dtype: DType) -> Literal:
    """A numpy scalar as the Python literal `fold` and canonical JSON expect."""
    if dtype is DType.BOOL:
        return bool(value)
    if dtype is DType.INT:
        exact = float(value)
        if not exact.is_integer():
            raise VerifyError(
                f"{value!r} binds a parameter declared int; import should have "
                f"rejected a non-integral value"
            )
        return int(exact)
    return float(value)
