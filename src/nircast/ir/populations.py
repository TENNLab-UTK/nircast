"""`PopulationGraph`: the canonical executable form produced by normalization.

Populations of identical neurons, blocks that gather into them, and graph boundaries.

Populations are flat: a `(C, H, W)` output is linearized in C order, and a `members`
table records each original node's slice. Spatial structure lives in the blocks.

A block is a pipeline of stages from one producer port to one consumer port. Several
blocks may target one port; the gather sums them.

Delay lives in two places: a `DelayStage` at the head of a pipeline (axonal, one
history per presynaptic neuron) or per-connection delays on a `MatrixStage`
(synaptic). This is a canonicalization, so a network exported one node per synapse and
the same network exported in delay buckets normalize to the same graph.

`population_fingerprint` covers what computes; the members table (names, hierarchy,
offsets, original shapes, foreign metadata) is provenance and excluded.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from enum import Enum

import numpy as np
from nirx.primitives.expr import PrimitiveDef
from nirx.primitives.types import DType

from nircast.ir.nodes import Padding, ParamValue, absorb

__all__ = [
    "AvgPool2dStage",
    "Block",
    "Boundary",
    "Conv1dStage",
    "Conv2dStage",
    "DelayStage",
    "MatrixStage",
    "Member",
    "Padding",
    "Population",
    "PopulationGraph",
    "Scope",
    "Stage",
    "SumPool2dStage",
    "pad_empty_rows",
    "population_fingerprint",
]


class Scope(Enum):
    """The inferred parameter scope.

    Derived from the stored value: a scalar is uniform, an array is per-neuron.
    """

    UNIFORM = "uniform"
    PER_NEURON = "per_neuron"


# -- populations -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Member:
    """One original node's slice of a population. Provenance only, never computation.

    `hierarchy` is kept explicitly rather than parsed from the `.`-joined name, so a
    local name may contain a dot.
    """

    name: str
    hierarchy: tuple[str, ...]
    offset: int
    shape: tuple[int, ...]
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def neurons(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1


@dataclass(frozen=True, slots=True)
class Population:
    """`n` neurons sharing one primitive, executed as one array operation.

    ``primitive`` is the unfolded definition shared by every member, the registry
    entry and the grouping key. ``specialized`` is it folded against the uniform
    parameters, and is what a target executes.

    ``params`` and ``init`` hold a scalar where members agree and a length-``n`` array
    where they do not. Every declared parameter and state appears, including those
    folding consumed.

    ``range_override`` maps each state to length-``n`` ``(lo, hi)`` arrays, with
    infinities for members without an override, which then fall back to inference or
    the definition's `range=` (see `analysis.ranges.escape_bound`).
    """

    id: str
    primitive: PrimitiveDef
    specialized: PrimitiveDef
    level: int
    n: int
    members: tuple[Member, ...]
    params: dict[str, ParamValue]
    init: dict[str, ParamValue]
    range_override: dict[str, tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )
    #: ``"nir.LIF"`` when every member agreed, `None` otherwise. Reporting only.
    origin: str | None = None

    def scope_of(self, name: str) -> Scope:
        """Uniform iff the stored value is a scalar."""
        value = self.params[name]
        return Scope.PER_NEURON if isinstance(value, np.ndarray) else Scope.UNIFORM

    @property
    def in_ports(self) -> tuple[str, ...]:
        return tuple(decl.name for decl in self.primitive.inputs)

    @property
    def out_ports(self) -> tuple[str, ...]:
        return tuple(decl.name for decl in self.primitive.outputs)


@dataclass(frozen=True, slots=True)
class Boundary:
    """A graph input or output.

    ``dtype`` and ``range`` are the starting point for range inference; ``name`` is
    how a caller feeds inputs and reads outputs.
    """

    name: str
    kind: str  # "input" | "output"
    shape: tuple[int, ...]
    dtype: DType | None = None
    range: tuple[float, float] | None = None

    @property
    def n(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1

    @property
    def port(self) -> str:
        """The boundary's single port: `output` for an input, `input` for an output."""
        return "output" if self.kind == "input" else "input"


# -- stages ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MatrixStage:
    """A weight matrix in CSR by destination row, zeros dropped.

    Dense versus sparse is a kernel choice made by targets, not an IR distinction.
    Entries within a row are sorted by ``(column, delay)``; a repeated
    ``(row, column)`` with different delays is two distinct synapses.
    """

    n_out: int
    n_in: int
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    #: Per-connection delay in timesteps, parallel to ``data``. `None` (never an
    #: all-zero array) means undelayed.
    delays: np.ndarray | None = None
    bias: np.ndarray | None = None

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    @property
    def density(self) -> float:
        span = self.n_in * self.n_out
        return self.nnz / span if span else 0.0

    @property
    def has_empty_rows(self) -> bool:
        """Whether some postsynaptic neuron has no incoming connection.

        Kernels that need a fix apply `pad_empty_rows` themselves, so ``nnz`` and
        density describe the network as written.
        """
        return bool(np.any(np.diff(self.indptr) == 0))

    @property
    def max_delay(self) -> int:
        return 0 if self.delays is None else int(self.delays.max(initial=0))


@dataclass(frozen=True, slots=True)
class DelayStage:
    """An elementwise delay buffer, one depth per element.

    At the head of a pipeline it is an axonal delay on the source's history, shared by
    blocks reading the same depth. Elsewhere it delays currents, where retiming could
    not move it exactly.
    """

    delay: np.ndarray

    @property
    def n(self) -> int:
        return int(self.delay.size)

    @property
    def max_delay(self) -> int:
        return int(self.delay.max(initial=0))


@dataclass(frozen=True, slots=True)
class _SpatialStage:
    """Base for stages with spatial structure; they carry their own shapes so member
    shapes stay provenance only.
    """

    in_shape: tuple[int, ...]
    out_shape: tuple[int, ...]


#: `Padding` is re-exported from `ir.nodes`; stages use the same canonical form.


@dataclass(frozen=True, slots=True)
class Conv1dStage(_SpatialStage):
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    bias: np.ndarray | None = None
    stride: tuple[int, ...] = ()
    padding: Padding = ()
    dilation: tuple[int, ...] = ()
    groups: int = 1


@dataclass(frozen=True, slots=True)
class Conv2dStage(_SpatialStage):
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0, 0)))
    bias: np.ndarray | None = None
    stride: tuple[int, ...] = ()
    padding: Padding = ()
    dilation: tuple[int, ...] = ()
    groups: int = 1


@dataclass(frozen=True, slots=True)
class SumPool2dStage(_SpatialStage):
    kernel_size: tuple[int, ...] = ()
    stride: tuple[int, ...] = ()
    padding: Padding = ()


@dataclass(frozen=True, slots=True)
class AvgPool2dStage(_SpatialStage):
    kernel_size: tuple[int, ...] = ()
    stride: tuple[int, ...] = ()
    padding: Padding = ()


Stage = (
    MatrixStage
    | DelayStage
    | Conv1dStage
    | Conv2dStage
    | SumPool2dStage
    | AvgPool2dStage
)

#: There is no flatten stage: under C-order linearization, flattening contiguous
#: dimensions is the identity on the flat index. Normalization asserts this.


# -- blocks ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Block:
    """Everything between one producer port and one consumer port, as a pipeline.

    ``src``/``dst`` name a `Population` id or a `Boundary` name. An empty stage tuple
    means identity.

    Offsets handle a spatial stage feeding part of a population. Matrix-only pipelines
    embed placement in the weights and keep both offsets at 0, so a connection has one
    canonical form.
    """

    src: str
    src_port: str
    dst: str
    dst_port: str
    stages: tuple[Stage, ...]
    n_in: int
    n_out: int
    src_offset: int = 0
    dst_offset: int = 0

    @property
    def delay_kind(self) -> str:
        """``none``, ``axonal``, ``synaptic`` or ``post``.

        ``post`` is a delay retiming could not move before the matrix (because of a bias
        or a non-uniform delay), so it buffers currents instead of spikes.
        """
        if any(
            isinstance(stage, MatrixStage) and stage.delays is not None
            for stage in self.stages
        ):
            return "synaptic"
        for position, stage in enumerate(self.stages):
            if isinstance(stage, DelayStage) and stage.max_delay:
                return "axonal" if position == 0 else "post"
        return "none"

    @property
    def max_delay(self) -> int:
        return max(
            (
                stage.max_delay
                for stage in self.stages
                if isinstance(stage, MatrixStage | DelayStage)
            ),
            default=0,
        )

    @property
    def has_empty_rows(self) -> bool:
        return any(
            isinstance(stage, MatrixStage) and stage.has_empty_rows
            for stage in self.stages
        )


def pad_empty_rows(matrix: MatrixStage) -> MatrixStage:
    """One structural zero per input-less row, for kernels that need strict segments.

    `np.add.reduceat` returns a neighbouring value rather than 0 on an empty segment.
    Applied only by kernels that need it, so the IR's `nnz` and density stay exact.
    """
    if not matrix.has_empty_rows:
        return matrix

    counts = np.diff(matrix.indptr)
    empty = np.flatnonzero(counts == 0)
    insert_at = matrix.indptr[empty]

    indices = np.insert(matrix.indices, insert_at, 0)
    data = np.insert(matrix.data, insert_at, np.zeros(1, dtype=matrix.data.dtype))
    delays = (
        None
        if matrix.delays is None
        else np.insert(matrix.delays, insert_at, np.zeros(1, dtype=matrix.delays.dtype))
    )
    padded_counts = counts.copy()
    padded_counts[empty] = 1
    indptr = np.concatenate(([0], np.cumsum(padded_counts))).astype(np.int64)

    return MatrixStage(
        n_out=matrix.n_out,
        n_in=matrix.n_in,
        indptr=indptr,
        indices=indices.astype(np.int64),
        data=data,
        delays=None if delays is None else delays.astype(np.int64),
        bias=matrix.bias,
    )


# -- the graph -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PopulationGraph:
    """Populations, boundaries, and the blocks between them. Immutable.

    Populations are sorted by ``(level, id)`` (execution order) and blocks by
    destination (gather order).
    """

    populations: tuple[Population, ...]
    boundaries: tuple[Boundary, ...]
    blocks: tuple[Block, ...]
    nir_version: str | None = None
    nirx_version: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "populations",
            tuple(sorted(self.populations, key=lambda p: (p.level, p.id))),
        )
        object.__setattr__(
            self, "boundaries", tuple(sorted(self.boundaries, key=lambda b: b.name))
        )
        object.__setattr__(self, "blocks", tuple(sorted(self.blocks, key=_block_key)))

    @property
    def by_id(self) -> dict[str, Population]:
        return {population.id: population for population in self.populations}

    @property
    def by_boundary(self) -> dict[str, Boundary]:
        return {boundary.name: boundary for boundary in self.boundaries}

    def inputs(self) -> tuple[Boundary, ...]:
        return tuple(b for b in self.boundaries if b.kind == "input")

    def outputs(self) -> tuple[Boundary, ...]:
        return tuple(b for b in self.boundaries if b.kind == "output")

    @property
    def depth(self) -> int:
        """Sweeps per timestep, one per level."""
        return max((p.level for p in self.populations), default=-1) + 1

    def history_depth(self, vertex: str) -> int:
        """How deep a spike history `vertex` needs, over every block reading it.

        Derived on demand rather than stored, so it cannot go stale.
        """
        return max(
            (block.max_delay for block in self.blocks if block.src == vertex), default=0
        )

    def identity_map(self) -> dict[str, tuple[str, int, int]]:
        """``node name -> (population id, start, stop)``.

        Emitted with the artifact and used at setup (for probes), never in the timestep
        loop.
        """
        return {
            member.name: (population.id, member.offset, member.offset + member.neurons)
            for population in self.populations
            for member in population.members
        }


def _block_key(block: Block) -> tuple[str, str, str, str, int, int, bytes]:
    """Destination first, the order a timestep walks blocks.

    The trailing stage digest breaks ties between blocks sharing every endpoint and
    offset (e.g. a convolution branch and a dense skip into one port), so the order
    does not depend on how fusion enumerated paths.
    """
    stages = hashlib.sha256()
    for stage in block.stages:
        absorb(stages, _stage_fields(stage))
    return (
        block.dst,
        block.dst_port,
        block.src,
        block.src_port,
        block.dst_offset,
        block.src_offset,
        stages.digest(),
    )


def population_fingerprint(graph: PopulationGraph) -> bytes:
    """A digest equal exactly when two graphs compute the same thing the same way.

    The members table is provenance and excluded, so two exports of one network that
    differ only in node granularity have equal fingerprints.

    Included: both ASTs, stacked parameters, initial state and range overrides, every
    block's stages, the boundary contract, versions, and graph metadata.
    """
    digest = hashlib.sha256()
    for population in graph.populations:
        absorb(
            digest,
            (
                "pop",
                population.id,
                population.level,
                population.n,
                population.origin,
                population.primitive,
                population.specialized,
                _stable(population.params),
                _stable(population.init),
            ),
        )
        # A range override sets clipping and word lengths. States with no finite
        # bound (the ±inf "not overridden" sentinel) are skipped, so a network
        # without overrides keeps the same digest.
        override = {
            name: bounds
            for name, bounds in sorted(population.range_override.items())
            if np.isfinite(bounds[0]).any() or np.isfinite(bounds[1]).any()
        }
        if override:
            absorb(digest, ("range", population.id, override))
    for boundary in graph.boundaries:
        absorb(
            digest,
            (
                "boundary",
                boundary.name,
                boundary.kind,
                boundary.shape,
                None if boundary.dtype is None else str(boundary.dtype),
                boundary.range,
            ),
        )
    for block in graph.blocks:
        absorb(
            digest,
            (
                "block",
                block.src,
                block.src_port,
                block.dst,
                block.dst_port,
                block.n_in,
                block.n_out,
                block.src_offset,
                block.dst_offset,
                tuple(_stage_fields(stage) for stage in block.stages),
            ),
        )
    absorb(digest, ("version", graph.nir_version, graph.nirx_version))
    absorb(digest, ("metadata", _stable(graph.metadata)))
    return digest.digest()


def _stage_fields(stage: Stage) -> tuple[object, ...]:
    head: tuple[object, ...] = (type(stage).__name__,)
    return head + tuple(
        (f.name, getattr(stage, f.name)) for f in dataclass_fields(stage)
    )


def _stable(mapping: Mapping[str, object]) -> dict[str, object]:
    return dict(sorted(mapping.items()))
