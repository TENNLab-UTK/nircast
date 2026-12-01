"""The Python target's `Plan`: buffers with concrete shapes, chosen kernels, a schedule.

The plan is a tree of frozen dataclasses that can be printed, diffed and asserted on
without running numpy, so strategy selection is testable directly. The emitter is a
pure function of it and never consults a `PopulationGraph`.

Arrays live in one dict, `PythonPlan.arrays`, keyed by ``.npz`` key; the tree holds
`ArrayRef`s (key, shape, dtype). `to_json()` replaces each array with ``{shape, dtype,
sha256}``, so `nircast explain` can report nnz and memory without the ``.npz``, and a
stale ``.npz`` beside a newer ``net.py`` is detectable.

Optional sections (word lengths, the cost report) are absent from the JSON rather
than null, so "not run" differs from "ran and found nothing".
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from nirx.primitives.expr import Literal, PrimitiveDef

from nircast.analysis.cost_report import CostReport
from nircast.targets.base import CompileConfig
from nircast.targets.python.costs import CostsProvenance

#: One ``(low, high)`` pair per spatial dimension, as in `ir.populations.Padding`.
#: Restated so the `Plan` does not depend on `ir/populations.py`.
Padding = tuple[tuple[int, int], ...]

__all__ = [
    "PLAN_SCHEMA",
    "AnyBlockPlan",
    "ArrayRef",
    "BlockPlan",
    "BoundaryPlan",
    "BufferSpec",
    "Candidate",
    "ConvKernel",
    "DirectRead",
    "ExpandedMatvec",
    "MatrixKernel",
    "MatvecStep",
    "PoolKernel",
    "PopulationPlan",
    "PostDelayStep",
    "PythonPlan",
    "Read",
    "ScalarBlockPlan",
    "ScalarMatrix",
    "ScalarPostDelay",
    "ScalarRow",
    "ScalarSource",
    "ScalarStage",
    "Selection",
    "SourcePlan",
    "SpatialKernel",
    "SpatialStep",
    "Step",
    "WindowGather",
]

#: Bumped when the JSON shape changes incompatibly.
PLAN_SCHEMA = 1


@dataclass(frozen=True, slots=True)
class ArrayRef:
    """A reference into `PythonPlan.arrays`, and thence into ``net.npz``."""

    key: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def nbytes(self) -> int:
        return int(np.dtype(self.dtype).itemsize * np.prod(self.shape, dtype=np.int64))


@dataclass(frozen=True, slots=True)
class BufferSpec:
    """One preallocated buffer; every allocation is enumerated through these.

    ``shape`` is in elements with the batch axis written as ``None``, because batch is
    a constructor argument of the artifact: the plan is correct for any runtime batch
    and the memory report multiplies it in.

    ``role`` serves the cost report and the zero-allocation census, which needs to know
    which buffers the compiler owns.
    """

    name: str
    shape: tuple[int | None, ...]
    dtype: str
    role: str  # state | output | gather | temp | history | rng | scratch | post
    init: ArrayRef | Literal | None = None

    def elements(self, batch: int) -> int:
        dims = [batch if dim is None else dim for dim in self.shape]
        return int(np.prod(dims, dtype=np.int64))

    def nbytes(self, batch: int) -> int:
        return int(np.dtype(self.dtype).itemsize) * self.elements(batch)


# -- kernels ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Candidate:
    """One option the selector considered, and what became of it.

    Kept so `nircast explain` can show why a strategy was chosen, including whether a
    loser lost on cost or was removed by a hard constraint (`feasible`, with `note`
    naming the constraint).

    ``time`` is seconds per timestep and ``memory`` is the bytes this choice would
    allocate. ``score`` is the normalized, weighted rank among feasible candidates, and
    `None` for a filtered one.
    """

    name: str
    time: float | None = None
    memory: int | None = None
    score: float | None = None
    feasible: bool = True
    note: str = ""


@dataclass(frozen=True, slots=True)
class Selection:
    """Why a strategy was chosen, kept beside the choice for `nircast explain`.

    `PopulationPlan` and `BoundaryPlan` choose ``array`` versus ``scalar``;
    `MatrixKernel` chooses ``dense`` versus ``sparse``, only where array mode won (a
    scalar consumer subsumes its blocks' kernels).

    ``reason`` is a one-line human string; it says ``override`` when the user pinned the
    choice.
    """

    strategy: str
    reason: str
    candidates: tuple[Candidate, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(candidate.name for candidate in self.candidates)

    def by_name(self, name: str) -> Candidate | None:
        for candidate in self.candidates:
            if candidate.name == name:
                return candidate
        return None


@dataclass(frozen=True, slots=True)
class MatrixKernel:
    """One `MatrixStage` realized as a dense or sparse kernel plus its arrays.

    Dense-versus-sparse is a per-block choice, so both spellings share this structure
    with the unused half absent.
    """

    selection: Selection
    n_in: int
    n_out: int
    nnz: int
    dtype: str
    padded: bool = False
    bias: ArrayRef | None = None
    indptr: ArrayRef | None = None
    #: ``indptr[:-1]``, what `np.add.reduceat` consumes; stored rather than sliced.
    offsets: ArrayRef | None = None
    indices: ArrayRef | None = None
    data: ArrayRef | None = None
    #: The `(nnz, B)` temporary the kernel needs. Sparse only.
    scratch: str | None = None
    weight: ArrayRef | None = None
    #: The network-wide `--frac-bits` that the already-quantized `data`/`bias` are
    #: scaled by, or `0` under `float64` and for a native-integer destination. Tells the
    #: emitter to truncate the scale-`2f` dot product back to scale `f` before the bias
    #: add.
    frac_bits: int = 0

    def __post_init__(self) -> None:
        if self.selection.strategy == "sparse":
            missing = [
                name
                for name in ("indptr", "offsets", "indices", "data", "scratch")
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(f"sparse kernel is missing {missing}")
        elif self.selection.strategy == "dense":
            if self.weight is None:
                raise ValueError("dense kernel has no weight array")
        else:  # pragma: no cover - the selector produces only the two
            raise ValueError(f"unknown matrix strategy {self.selection.strategy!r}")

    @property
    def density(self) -> float:
        span = self.n_in * self.n_out
        return self.nnz / span if span else 0.0


# -- how a block reads its source ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DirectRead:
    """No delay: a view of the source's output buffer. Free."""

    source: str
    offset: int
    n: int
    dtype: str
    #: Always `None`: a view materializes nothing.
    out: str | None = None


@dataclass(frozen=True, slots=True)
class WindowGather:
    """Axonal: one depth per presynaptic element.

    With ``uniform_depth`` (the common case) the read is a plain ``window[d]`` view.
    Otherwise ``index`` is a precomputed flat index into the window's raveled
    ``(depth+1)*n_src`` space and one ``np.take`` does the whole read.
    """

    ring: str
    window_depth: int
    n: int
    dtype: str
    offset: int = 0
    uniform_depth: int | None = None
    index: ArrayRef | None = None
    #: The `take` target when depths differ. A uniform depth is a view and needs no
    #: buffer.
    out: str | None = None


@dataclass(frozen=True, slots=True)
class ExpandedMatvec:
    """Synaptic: the delay participates in the matrix's column space.

    Column ``d*n_src + j`` holds the weight from source ``j`` at depth ``d``, so ``D``
    widens the index space rather than multiplying the call count, and the read and
    the multiply are one operation.

    ``window_depth`` is this block's maximum depth, not the ring's: the window is
    contiguous from the ring pointer, so a block reaching depth 2 over a ring of 5 pays
    for three blocks of columns, with better locality.
    """

    ring: str
    window_depth: int
    n_src: int
    kernel: MatrixKernel
    out: str = ""


# -- the scalar spelling of a block ----------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScalarSource:
    """The list a scalar stage reads, and the index space its terms address.

    One representation covers every delay kind by folding the delay into the index
    space: a window of ``depth + 1`` frames over an ``n``-wide source is loaded flat,
    and element ``j`` at depth ``d`` is at ``d * n + j``. Axonal, synaptic and
    undelayed reads differ only in their indices.

    ``kind`` is ``"buffer"`` for an output buffer read at depth 0 (where the array path
    also skips the ring) and ``"window"`` for a ring read.
    """

    buffer: str
    kind: str  # "buffer" | "window"
    #: Elements in one frame: the source buffer's full width, not the block's slice.
    #: Indices carry any offset, which keeps the index space unambiguous when several
    #: blocks read overlapping slices of one population.
    n: int
    window_depth: int = 0

    @property
    def elements(self) -> int:
        return (self.window_depth + 1) * self.n if self.kind == "window" else self.n


@dataclass(frozen=True, slots=True)
class ScalarRow:
    """One output element as a weighted sum of source terms, plus an optional bias.

    An empty ``terms`` (an input-less neuron) contributes zero. The array kernel needs
    `pad_empty_rows` for this case, because `np.add.reduceat` on an empty segment
    returns a neighbouring value.
    """

    terms: tuple[tuple[int, Literal], ...]
    bias: Literal | None = None


@dataclass(frozen=True, slots=True)
class ScalarMatrix:
    """A `MatrixStage` unrolled: one row per output element, weights inlined.

    A weight of 1 emits no multiply, -1 emits a negation, and a structural zero emits
    nothing.
    """

    rows: tuple[ScalarRow, ...]
    nnz: int
    #: As `MatrixKernel.frac_bits`: the network-wide `--frac-bits` the inlined weights
    #: and bias are scaled by. `0` under `float64`, for a native-integer destination,
    #: and for an identity block's synthesized unit-weight rows (an unscaled gain of 1).
    frac_bits: int = 0


@dataclass(frozen=True, slots=True)
class ScalarPostDelay:
    """The `post` residue in scalar form.

    The block's currents still round-trip through a numpy ring, so this scalar stage
    pays a store and a load.
    """

    buffer: str
    depth: int
    n: int
    dtype: str
    depths: tuple[int, ...]


ScalarStage = ScalarMatrix | ScalarPostDelay


Read = DirectRead | WindowGather | ExpandedMatvec


@dataclass(frozen=True, slots=True)
class MatvecStep:
    kernel: MatrixKernel
    out: str = ""


# -- structural nodes: convolution and pooling ------------------------------------


@dataclass(frozen=True, slots=True)
class ConvKernel:
    """`Conv1dStage`/`Conv2dStage` realized as im2col + GEMM.

    One class covers both dimensionalities: ``in_shape``/``out_shape``/``kernel_size``/
    ``stride``/``padding``/``dilation`` are ``(C, ...)`` tuples of length 2 or 3.
    ``weight`` is pre-flattened to ``(C_out, C_in // groups * prod(kernel_size))``,
    which merges PyTorch's trailing weight axes, so the emitter does one `np.matmul` per
    group without reshaping the weight.

    ``bias`` is pre-expanded to ``(n_out, 1)`` (each channel's value repeated per output
    position), the same shape as `MatrixKernel.bias`, so the bias-add line is shared.

    ``padded`` and ``im2col`` are `BufferSpec` names. ``padded`` holds a zero-padded
    copy of the source, refreshed every timestep (always, even at zero padding).
    ``im2col`` holds one row-block per ``(channel, *tap)``, filled by one `np.copyto`
    per tap position from a strided view, which supports dilation, and consumed by the
    per-group GEMM.
    """

    in_shape: tuple[int, ...]
    out_shape: tuple[int, ...]
    kernel_size: tuple[int, ...]
    stride: tuple[int, ...]
    padding: Padding
    dilation: tuple[int, ...]
    groups: int
    dtype: str
    weight: ArrayRef
    bias: ArrayRef | None
    padded: str
    im2col: str
    #: As `MatrixKernel.frac_bits`: the network-wide `--frac-bits` the already-quantized
    #: `weight`/`bias` are scaled by, or `0` under `float64` and for a native-integer
    #: destination. One truncating shift from scale `2f` to `f` before the bias add,
    #: regardless of `groups`, since every group accumulates at the same scale.
    frac_bits: int = 0


@dataclass(frozen=True, slots=True)
class PoolKernel:
    """`SumPool2dStage`/`AvgPool2dStage`: no weight, no groups, no GEMM.

    One `np.add` per tap position into a zeroed output, then, for `AvgPool2dStage`
    only, a division by the full kernel area (padding counts,
    `count_include_pad=True`). ``padded`` is always materialized, as in `ConvKernel`.
    """

    #: Length 3 / length 2 in practice (only 2-D pooling exists), but typed generically
    #: to match the `SumPool2dStage`/`AvgPool2dStage` fields without casts.
    in_shape: tuple[int, ...]
    out_shape: tuple[int, ...]
    kernel_size: tuple[int, ...]
    stride: tuple[int, ...]
    padding: Padding
    average: bool
    dtype: str
    padded: str
    #: Sign scratch for an integer-dtype `AvgPool2dStage`, which divides by the kernel
    #: area with round-to-nearest, ties away from zero, instead of multiplying by a
    #: float reciprocal. The divisor is independent of `frac_bits`, so this kernel has
    #: no such field. `None` for `SumPool2dStage` and for a `float64` `AvgPool2dStage`.
    sign: str | None = None


SpatialKernel = ConvKernel | PoolKernel


@dataclass(frozen=True, slots=True)
class SpatialStep:
    kernel: SpatialKernel
    out: str = ""


@dataclass(frozen=True, slots=True)
class PostDelayStep:
    """Currents the delay retiming could not move, buffered on the block.

    The buffer belongs to the block, not a population: axonal and synaptic delays read
    a source's shared spike history, but this delays the block's matrix output, which
    nothing else computes.
    """

    buffer: str
    depth: int
    n: int
    dtype: str
    uniform_depth: int | None = None
    index: ArrayRef | None = None
    out: str | None = None


Step = MatvecStep | PostDelayStep | SpatialStep


# -- the tree --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BlockPlan:
    key: str
    src: str
    src_port: str
    dst: str
    dst_port: str
    delay_kind: str
    read: Read
    steps: tuple[Step, ...]
    n_in: int
    n_out: int
    dst_offset: int
    #: The buffer holding this block's contribution before placement, or `None` when
    #: the read is a view and nothing materializes (an identity block such as
    #: `lif -> output`).
    result: str | None
    dtype: str


@dataclass(frozen=True, slots=True)
class ScalarBlockPlan:
    """A block whose consumer went scalar. Same identity fields, different pipeline.

    A separate type because it shares no kernel machinery with `BlockPlan`: no buffers,
    no scratch, no ``.npz`` arrays. Its weights are literals in the emitted source.
    """

    key: str
    src: str
    src_port: str
    dst: str
    dst_port: str
    delay_kind: str
    source: ScalarSource
    stages: tuple[ScalarStage, ...]
    n_in: int
    n_out: int
    dst_offset: int
    dtype: str
    #: Emitted statements per batch column; the statement cap applies to this.
    statements: int
    #: Whether a real-valued source feeds an `int`-declared port, so the accumulated
    #: value needs the debug integrality check the reference raises.
    narrowing: bool = False


AnyBlockPlan = BlockPlan | ScalarBlockPlan


@dataclass(frozen=True, slots=True)
class PopulationPlan:
    """One population, with the AST the emitter walks.

    ``ast`` is `Population.specialized` after `analysis.peephole`. It exists only here;
    the folded AST stays on the `PopulationGraph`.

    ``commit`` is the liveness answer: `True` where the register can be written in
    place, `False` where a later value still reads its timestep-start contents and a
    shadow is required.
    """

    key: str
    id: str
    level: int
    n: int
    ast: PrimitiveDef
    params: Mapping[str, ArrayRef]
    init: Mapping[str, ArrayRef | Literal]
    in_ports: Mapping[str, str]
    out_ports: Mapping[str, str]
    history: Mapping[str, int]
    commit: Mapping[str, bool]
    rng_taps: int
    #: The chunked pre-draw length in timesteps: each `rng` buffer is `(chunk, n, B)`.
    #: `0` (unused) when `rng_taps` is `0`.
    rng_chunk: int = 0
    #: The population tier: ``array`` or ``scalar``. The blocks feeding this
    #: population follow it, since a scalar body subsumes its gathers' kernel choice.
    selection: Selection = field(
        default_factory=lambda: Selection("array", "default", ())
    )
    #: Emitted scalar statements per batch column; 0 in array mode.
    statements: int = 0
    #: Per-neuron parameter values, inlined into the source in scalar mode. Empty in
    #: array mode, where `params` names ``.npz`` arrays instead. Only one of the two is
    #: populated, so no unread array lands in the archive.
    scalar_params: Mapping[str, tuple[Literal, ...]] = field(default_factory=dict)
    origin: str | None = None
    #: Saturating registers: state name to `(lo, hi)` in that state's dtype. Only for a
    #: `State(range=...)` declaration under a domain that needs a width; a declared
    #: range is not self-consistent by construction the way an inferred bound is, so
    #: its clip survives elision. Applied once per timestep, after the state's final
    #: value is committed, regardless of strategy.
    state_clip: Mapping[str, tuple[Literal, Literal]] = field(default_factory=dict)
    #: The network-wide `--frac-bits` this population's `real` values are scaled by, or
    #: `0` under `float64` and for a native-integer population. Tells the emitter to
    #: quantize `real` consts, truncate `real*real` multiplies, and quantize/dequantize
    #: the population's boundary I/O.
    frac_bits: int = 0


@dataclass(frozen=True, slots=True)
class BoundaryPlan:
    key: str
    name: str
    kind: str  # "input" | "output"
    n: int
    shape: tuple[int, ...]
    dtype: str
    history: int = 0
    #: Output boundaries gather too, so they are consumers and pick a tier like a
    #: population does. `None` on an input boundary, which gathers nothing.
    selection: Selection | None = None
    statements: int = 0
    #: An input boundary's saturating clip, in the boundary's dtype; `None` under
    #: `float64`. Unconditional, since `check_ranges` requires a declared `range=` on
    #: every input boundary under a domain that needs a width.
    clip: tuple[Literal, Literal] | None = None
    #: `--frac-bits` when this boundary is declared `real` under `domain='fixed'`, else
    #: `0`. Drives the quantize-on-write / dequantize-on-read wrapping in `emit.py`, so
    #: `step()`/`run()` accept and return `float64` regardless of domain.
    frac_bits: int = 0

    @property
    def port(self) -> str:
        """The single port a boundary declares: `output` entering, `input` leaving.

        As in `ir.Boundary.port`: a boundary with both would look like a node values
        pass through.
        """
        return "output" if self.kind == "input" else "input"


@dataclass(frozen=True, slots=True)
class SourcePlan:
    """Where the graph came from, so `nircast explain` can call a build stale.

    ``fingerprint`` is `ir.population_fingerprint` and is always present, including for
    an in-memory graph. ``path``/``sha256`` describe the file when there was one.
    """

    fingerprint: str
    path: str | None = None
    sha256: str | None = None


@dataclass(frozen=True, slots=True)
class PythonPlan:
    nircast_version: str
    nir_version: str | None
    source: SourcePlan
    config: CompileConfig
    populations: tuple[PopulationPlan, ...]
    boundaries: tuple[BoundaryPlan, ...]
    blocks: tuple[AnyBlockPlan, ...]
    buffers: tuple[BufferSpec, ...]
    #: Node name to ``(population key, start, stop)``. Like
    #: `PopulationGraph.identity_map`, but keyed by the population key the artifact's
    #: `NODE_INDEX` names buffers after.
    identity: Mapping[str, tuple[str, int, int]] = field(default_factory=dict)
    arrays: Mapping[str, np.ndarray] = field(default_factory=dict)
    #: Where the cost constants came from, so a build ranked with constants from
    #: another machine is visible.
    costs: CostsProvenance | None = None
    #: The cost report; absent rather than null when not computed.
    cost_report: CostReport | None = None
    schema: int = PLAN_SCHEMA

    @property
    def depth(self) -> int:
        """Sweeps per timestep, one per level."""
        return max((p.level for p in self.populations), default=-1) + 1

    @property
    def statements(self) -> int:
        """Every scalar statement the artifact emits, per batch column."""
        return (
            sum(p.statements for p in self.populations)
            + sum(b.statements for b in self.boundaries)
            + sum(
                block.statements
                for block in self.blocks
                if isinstance(block, ScalarBlockPlan)
            )
        )

    def by_key(self) -> dict[str, PopulationPlan]:
        return {population.key: population for population in self.populations}

    def memory(self, batch: int | None = None) -> int:
        """Bytes of preallocated buffer at a given batch.

        Output recording is excluded: it is `(T, N, B)` with runtime `T`, so it belongs
        to `run()`, not the artifact.
        """
        width = self.config.batch if batch is None else batch
        return sum(buffer.nbytes(width) for buffer in self.buffers)

    # -- serialization -------------------------------------------------------------

    def to_json(self) -> str:
        return json.dumps(self.to_object(), indent=2, sort_keys=False) + "\n"

    def to_object(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "target": "python",
            "nircast_version": self.nircast_version,
            "nir_version": self.nir_version,
            "source": _plain(self.source, self.arrays),
            "config": _config_object(self.config),
            "depth": self.depth,
            "memory_bytes": self.memory(),
            # The cap is per population; the whole-artifact total is only reported, so
            # one population's decision never depends on another's size.
            "statements_total": self.statements,
            "costs": _plain(self.costs, self.arrays),
            "cost_report": _plain(self.cost_report, self.arrays),
            "populations": [_plain(p, self.arrays) for p in self.populations],
            "boundaries": [_plain(b, self.arrays) for b in self.boundaries],
            "blocks": [_plain(b, self.arrays) for b in self.blocks],
            "buffers": [_plain(b, self.arrays) for b in self.buffers],
            "identity_map": {
                name: list(where) for name, where in sorted(self.identity.items())
            },
        }


def digest(array: np.ndarray) -> str:
    """The digest recorded for an array, over dtype, shape, and bytes.

    A dtype or shape change must move the digest, or two arrays with the same bytes
    would compare equal.
    """
    hasher = hashlib.sha256()
    hasher.update(str(array.dtype).encode())
    hasher.update(str(array.shape).encode())
    hasher.update(np.ascontiguousarray(array).tobytes())
    return hasher.hexdigest()


def _config_object(config: CompileConfig) -> dict[str, Any]:
    from dataclasses import asdict

    plain = asdict(config)
    plain["probes"] = list(config.probes)
    plain["strategy_overrides"] = dict(config.strategy_overrides)
    # The Python target ignores `profile`; record only whether one was supplied.
    plain["profile"] = config.profile is not None
    return plain


def _plain(value: Any, arrays: Mapping[str, np.ndarray]) -> Any:
    """Project the tree to JSON, replacing every `ArrayRef` with a descriptor."""
    if isinstance(value, ArrayRef):
        stored = arrays.get(value.key)
        return {
            "array": value.key,
            "shape": list(value.shape),
            "dtype": value.dtype,
            "sha256": None if stored is None else digest(stored),
        }
    if isinstance(value, PrimitiveDef):
        from nirx.primitives.canonical import encode

        return {"name": value.name, "canonical": json.loads(encode(value))}
    if hasattr(value, "__dataclass_fields__"):
        result = {"kind": type(value).__name__}
        for name in value.__dataclass_fields__:
            if name.startswith("_"):
                continue
            result[name] = _plain(getattr(value, name), arrays)
        return result
    if isinstance(value, Mapping):
        return {str(k): _plain(v, arrays) for k, v in value.items()}
    if isinstance(value, (str, bytes)):
        return value.decode() if isinstance(value, bytes) else value
    if isinstance(value, Sequence):
        return [_plain(item, arrays) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
