"""`NodeGraph`: the NIR-shaped IR produced by import.

Nodes are primitive (an AST plus bound parameters, covering every elementwise node,
including elaborated built-ins) or structural (matrix multiply, convolution, pooling,
reshape, delay, boundaries). Structural nodes are the ones that mix values across
neurons.

These node types are nircast's own, not the `nir` package's: `nir` stays confined to
`nirx.io`, boundaries carry `(shape, dtype, range)` as typed fields, and passes match on
a closed union. Edges are port-qualified; import resolves a bare `nir` edge against the
destination's declared ports.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any

import numpy as np
from nirx.authoring import ParamValue
from nirx.primitives.canonical import encode
from nirx.primitives.expr import PrimitiveDef
from nirx.primitives.types import DType

__all__ = [
    "STRUCTURAL_TYPES",
    "Affine",
    "AvgPool2d",
    "Conv1d",
    "Conv2d",
    "Delay",
    "Edge",
    "Flatten",
    "Input",
    "Linear",
    "Node",
    "NodeGraph",
    "Output",
    "Padding",
    "ParamValue",
    "PrimitiveNode",
    "Structural",
    "SumPool2d",
    "declared_ports",
    "fingerprint",
    "port_shape",
]


@dataclass(frozen=True, slots=True)
class Edge:
    """A directed connection between two named ports.

    Edges are the identity map with no delay, so every cycle is combinational. Edges
    sharing a destination port are summed elementwise.
    """

    src: str
    src_port: str
    dst: str
    dst_port: str


@dataclass(frozen=True, slots=True)
class PrimitiveNode:
    """One population of identical neurons: a definition, plus this node's values.

    ``primitive`` is the unfolded definition shared by every node that uses it, as
    stored in the ``/primitives`` registry. Folding waits for normalization, which
    infers which parameters are uniform across a population.
    """

    name: str
    primitive: PrimitiveDef
    params: dict[str, ParamValue]
    shape: tuple[int, ...]
    #: Per-node initial state overriding the definition's ``init=``, scalar or one value
    #: per neuron. Empty for elaborated built-ins, since NIR has no such field.
    init: dict[str, ParamValue] = field(default_factory=dict)
    #: Per-node state bound overriding the definition's `range=`: `(lo, hi)` per state
    #: name, each scalar or one value per neuron. Empty for elaborated built-ins.
    range: dict[str, tuple[ParamValue, ParamValue]] = field(default_factory=dict)
    #: ``"nir.LIF"`` for an elaborated built-in, ``None`` for a custom primitive. The
    #: semantics set is recovered from ``primitive.name`` (e.g. ``nir.lif``).
    origin: str | None = None
    #: Enclosing subgraph names, outermost first, from flattening. Empty at top level.
    hierarchy: tuple[str, ...] = ()
    #: Metadata outside the ``nirx.`` namespace, carried verbatim. Recognized ``nirx.``
    #: keys become fields and are not repeated here.
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def neurons(self) -> int:
        """The population size, the product of ``shape``."""
        return int(np.prod(self.shape)) if self.shape else 1


@dataclass(frozen=True, slots=True)
class _StructuralBase:
    """Common fields. Structural nodes can change shape, so they carry two."""

    name: str
    in_shape: tuple[int, ...]
    out_shape: tuple[int, ...]
    hierarchy: tuple[str, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Affine(_StructuralBase):
    """`W @ i + b`."""

    weight: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    bias: np.ndarray = field(default_factory=lambda: np.zeros(0))


@dataclass(frozen=True, slots=True)
class Linear(_StructuralBase):
    """`W @ i`, no bias."""

    weight: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))


#: One ``(low, high)`` pair per spatial dimension, even when symmetric. Needed for
#: ``padding="same"`` with an even kernel, which PyTorch pads asymmetrically (extra on
#: the high side). Resolved from the source form at import
#: (`passes/import_/transcribe.py`).
Padding = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class Conv1d(_StructuralBase):
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    bias: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stride: tuple[int, ...] = ()
    padding: Padding = ()
    dilation: tuple[int, ...] = ()
    groups: int = 1


@dataclass(frozen=True, slots=True)
class Conv2d(_StructuralBase):
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0, 0)))
    bias: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stride: tuple[int, ...] = ()
    padding: Padding = ()
    dilation: tuple[int, ...] = ()
    groups: int = 1


@dataclass(frozen=True, slots=True)
class SumPool2d(_StructuralBase):
    kernel_size: tuple[int, ...] = ()
    stride: tuple[int, ...] = ()
    padding: Padding = ()


@dataclass(frozen=True, slots=True)
class AvgPool2d(_StructuralBase):
    kernel_size: tuple[int, ...] = ()
    stride: tuple[int, ...] = ()
    padding: Padding = ()


@dataclass(frozen=True, slots=True)
class Flatten(_StructuralBase):
    """Pure reshape, no computation. Kept as a node because it changes the index map."""

    start_dim: int = 0
    end_dim: int = -1


@dataclass(frozen=True, slots=True)
class Delay(_StructuralBase):
    """A per-element buffer of ``delay`` timesteps (integers only).

    Not a primitive: the buffer depth is a parameter value, so register count would be
    data-dependent. Normalization turns delays into structure.
    """

    delay: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


@dataclass(frozen=True, slots=True)
class Input(_StructuralBase):
    """A graph boundary. Interior `Input`s of a nested graph are removed by flattening.

    ``dtype`` and ``range`` come from ``nirx.`` metadata. Range inference starts
    from them, so they are required in finite-width domains; `check_ranges` enforces
    that.
    """

    dtype: DType | None = None
    range: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class Output(_StructuralBase):
    dtype: DType | None = None
    range: tuple[float, float] | None = None


Structural = (
    Affine
    | Linear
    | Conv1d
    | Conv2d
    | SumPool2d
    | AvgPool2d
    | Flatten
    | Delay
    | Input
    | Output
)
Node = PrimitiveNode | Structural

#: The `nir` node type names mirrored here. `NIRGraph` is absent because flattening
#: removes it.
STRUCTURAL_TYPES: dict[str, type[Structural]] = {
    "Affine": Affine,
    "Linear": Linear,
    "Conv1d": Conv1d,
    "Conv2d": Conv2d,
    "SumPool2d": SumPool2d,
    "AvgPool2d": AvgPool2d,
    "Flatten": Flatten,
    "Delay": Delay,
    "Input": Input,
    "Output": Output,
}


@dataclass(frozen=True, slots=True)
class NodeGraph:
    """A flattened, elaborated, validated graph. Immutable; passes return new ones.

    Nodes are a name-sorted tuple, so iteration order depends on the data, not on
    insertion history.
    """

    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    #: The NIR and NIRX format versions the file declared, for the record.
    nir_version: str | None = None
    nirx_version: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(sorted(self.nodes, key=_node_name)))
        object.__setattr__(self, "edges", tuple(sorted(self.edges, key=_edge_key)))

    @property
    def by_name(self) -> dict[str, Node]:
        return {_node_name(node): node for node in self.nodes}

    def inputs(self) -> tuple[Input, ...]:
        return tuple(node for node in self.nodes if isinstance(node, Input))

    def outputs(self) -> tuple[Output, ...]:
        return tuple(node for node in self.nodes if isinstance(node, Output))


def _node_name(node: Node) -> str:
    return node.name


def declared_ports(node: Node) -> tuple[frozenset[str], frozenset[str]]:
    """The input and output ports a node declares.

    A primitive declares its own. Structural types have one of each, except that an
    `Input` has no input port and an `Output` no output port, so the feedthrough
    analysis does not treat a boundary as a pass-through node.
    """
    if isinstance(node, PrimitiveNode):
        return (
            frozenset(decl.name for decl in node.primitive.inputs),
            frozenset(decl.name for decl in node.primitive.outputs),
        )
    if isinstance(node, Input):
        return frozenset(), frozenset({"output"})
    if isinstance(node, Output):
        return frozenset({"input"}), frozenset()
    return frozenset({"input"}), frozenset({"output"})


def port_shape(node: Node, direction: str) -> tuple[int, ...]:
    """What a node consumes (``"in"``) or produces (``"out"``).

    A primitive is elementwise, so both are its population shape.
    """
    if isinstance(node, PrimitiveNode):
        return node.shape
    return node.in_shape if direction == "in" else node.out_shape


def _edge_key(edge: Edge) -> tuple[str, str, str, str]:
    return (edge.src, edge.src_port, edge.dst, edge.dst_port)


# -- determinism -----------------------------------------------------------------------


def fingerprint(graph: NodeGraph) -> bytes:
    """A digest that is equal exactly when two graphs are structurally identical.

    Used to test that identical input produces byte-identical IR. Numpy fields make
    dataclass ``__eq__`` raise, and a digest also checks ordering.

    Structural, not semantic: graphs that differ only in node names have different
    fingerprints.
    """
    digest = hashlib.sha256()
    for node in graph.nodes:
        absorb(digest, _node_fields(node))
    for edge in graph.edges:
        absorb(digest, ("edge", edge.src, edge.src_port, edge.dst, edge.dst_port))
    absorb(digest, ("version", graph.nir_version, graph.nirx_version))
    absorb(digest, ("metadata", _stable(graph.metadata)))
    return digest.digest()


def _node_fields(node: Node) -> tuple[object, ...]:
    head: tuple[object, ...] = (type(node).__name__,)
    body = tuple((f.name, getattr(node, f.name)) for f in dataclass_fields(node))
    return head + body


def absorb(digest: Any, value: object) -> None:
    """Feed a value in, distinguishing types so ``(1,)`` and ``[1]`` differ.

    Shared with `ir/populations.py` so both IR digests treat values the same way.
    """
    match value:
        case np.ndarray():
            # Include dtype and shape: an int64 zero and a float64 zero differ.
            digest.update(b"a")
            digest.update(str(value.dtype).encode())
            digest.update(repr(value.shape).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        case PrimitiveDef():
            digest.update(b"p")
            digest.update(encode(value).encode("utf-8"))
        case dict():
            digest.update(b"d")
            for key, item in sorted(value.items()):
                absorb(digest, key)
                absorb(digest, item)
        case tuple() | list():
            digest.update(b"t")
            digest.update(str(len(value)).encode())
            for item in value:
                absorb(digest, item)
        case _:
            digest.update(b"s")
            digest.update(f"{type(value).__name__}:{value!r}".encode())


def _stable(mapping: dict[str, object]) -> dict[str, object]:
    return dict(sorted(mapping.items()))
