"""The Verilog target's plan: everything `emit.py` needs, as frozen dataclasses.

A plan is printable, diffable and assertable without executing anything, and
`to_json()` writes it as `net.plan.json`. Spatial mode fills `neurons` (one physical
datapath per neuron); cores mode fills `cores` (time-multiplexed datapaths, each
serving a contiguous slice of one population). Both modes share this one plan type.
`interp.py` executes a plan as a bit-exact model of the RTL.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from nirx.primitives.canonical import encode
from nirx.primitives.expr import Literal, PrimitiveDef

from nircast.analysis.ranges import WordLength
from nircast.ir.nodes import Padding
from nircast.targets.base import CompileConfig

__all__ = [
    "PLAN_SCHEMA",
    "BoundaryPlan",
    "CSRWeightMemory",
    "ConvWeightMemory",
    "CorePlan",
    "EventWeightMemory",
    "FanIn",
    "FanInGroup",
    "FanInTerm",
    "HistoryPlan",
    "NeuronPlan",
    "ParamMemory",
    "PoolPlan",
    "ResourceEstimate",
    "SourcePlan",
    "VerilogPlan",
    "WeightMemory",
]

#: Version of the `net.plan.json` shape; bumped on any incompatible change.
PLAN_SCHEMA = 1


@dataclass(frozen=True, slots=True)
class ResourceEstimate:
    """The neutral-unit cost vector, computed by `resources.py` with no device profile.

    Defined here rather than in `resources.py` to avoid an import cycle.
    """

    #: The summed per-level schedule (`structure.level_cycles`); one cycle per level in
    #: spatial mode. Matches the Verilator cycle count.
    cycles_per_timestep: int
    #: Spatial: ceil(log2 of the widest port fan-in) plus the deepest neuron body, since
    #: one cycle evaluates a whole neuron. Cores: the worst single-cycle combinational
    #: depth any core builds (`resources._core_cost`), an unvalidated Fmax-risk
    #: indicator.
    critical_path_levels: int
    #: Every flip-flop: per-neuron state (spatial) or per-core control registers
    #: (cores, where state is in RAM under `memory_bits`), probe registers, history
    #: banks, input-boundary delay registers and the level sequencer.
    register_bits: int
    #: RAM bits (width x depth of every `nircast_ram_sp`/`_sdp`); 0 in spatial mode.
    memory_bits: int
    #: RAM instances: one per weight-memory block, varying parameter and state
    #: variable per core; 0 in spatial mode.
    memory_instances: int
    #: Bits by hardware kind: adder, comparator, mux, shifter. Constant shifts are
    #: wires and runtime shifts are refused, so `"shifter"` is always 0.
    logic_bits: Mapping[str, int]
    #: Sum over every multiply of the product of its operands' pre-extension widths.
    #: A `±1` weight or a 1-bit event tap needs no multiplier and adds nothing. Not
    #: recoverable from the RTL, where operands are already extended to a common
    #: width; it mirrors the `mul` branches of `emit._build_ast` and
    #: `emit._build_fan_in`.
    multiplier_bit_products: int
    #: Always `None`: no activity-weighted toggle model exists yet.
    toggle_estimate: float | None = None
    #: Bits and instances of the asynchronous-read event-list replicas
    #: (`rtl/nircast_ram_lut.v`, distributed RAM), counted apart from the synchronous
    #: BRAM-class `memory_bits`. 0 without `event_lists=on`.
    lutram_bits: int = 0
    lutram_instances: int = 0


@dataclass(frozen=True, slots=True)
class SourcePlan:
    """Where the graph came from, so `nircast explain` can call a build stale."""

    fingerprint: str
    path: str | None = None
    sha256: str | None = None


@dataclass(frozen=True, slots=True)
class FanInTerm:
    """One term of a neuron's combinational adder tree (the `acc_j = Σ_i …`).

    ``source`` is the population id or boundary name whose history this term reads.
    ``index`` is the flat index into that history window, ``delay * n_src + neuron``,
    so delayed and undelayed reads share one representation. ``weight`` is the
    quantized literal multiplying the source value; the emitter turns `±1` into a wire.

    ``expr``/``expr_taps`` are set only for a fused block, such as `AvgPool2dStage`
    feeding `Conv2dStage`. Average pooling's rounding division is non-linear, so the
    pooled value must be computed before it is weighted, as the Python target does.
    The term's value is then `expr` (a `PrimitiveDef`, evaluated by the same renderer
    and interpreter as `NeuronPlan.ast`) applied to the values of `expr_taps`, in
    order; `source`/`index` are unused (`""`/`0`) and `weight` multiplies the result.
    """

    source: str
    index: int
    weight: Literal
    expr: PrimitiveDef | None = None
    expr_taps: tuple[FanInTerm, ...] = ()

    def leaf_taps(self) -> Iterator[tuple[str, int]]:
        """Every raw ``(source, index)`` history read this term touches, recursively."""
        if self.expr is not None:
            for tap in self.expr_taps:
                yield from tap.leaf_taps()
        else:
            yield self.source, self.index


@dataclass(frozen=True, slots=True)
class FanInGroup:
    """One originating block's contribution to a port.

    The grouping is needed for bit-exactness: the Python target truncates
    (`>> frac_bits`) each block's weighted sum before adding it to other blocks'
    contributions, and a truncating shift does not distribute over addition, so one
    pooled sum shifted once can differ by one ULP.

    ``frac_bits`` is this group's scale: nonzero only for a block that multiplies by a
    quantized weight. An identity or delay-only block has gain `1` and `frac_bits`
    `0` even on a fixed-point port.
    """

    terms: tuple[FanInTerm, ...]
    frac_bits: int = 0
    bias: Literal | None = None


@dataclass(frozen=True, slots=True)
class FanIn:
    """One port's input: the sum of per-block groups, each truncated on its own."""

    groups: tuple[FanInGroup, ...]


@dataclass(frozen=True, slots=True)
class NeuronPlan:
    """One spatial-mode neuron datapath, fully specialized to its own parameters."""

    id: str
    population: str
    index: int
    level: int
    #: The population AST with every parameter bound to this neuron's value, uniform or
    #: not; spatial mode has no parameter memory.
    ast: PrimitiveDef
    #: State name to this neuron's reset literal (from `Population.init`).
    init: Mapping[str, Literal]
    #: State name to this neuron's register width, from the range analysis.
    state_widths: Mapping[str, WordLength]
    #: Output port name to this neuron's output width, from the range analysis.
    output_widths: Mapping[str, WordLength]
    #: In-port name to the adder tree feeding it. A port with no incoming block has an
    #: empty `FanIn`, which sums to 0.
    fan_in: Mapping[str, FanIn]
    #: State/output names named by `config.probes`; each becomes a top-level output.
    probed: frozenset[str] = field(default_factory=frozenset)
    #: State name to this neuron's saturating bound, for a state with a declared
    #: `range=`; computed as in the Python target. A declared range is a user
    #: assertion, not a proven bound.
    state_clip: Mapping[str, tuple[Literal, Literal]] = field(default_factory=dict)
    #: Whether the population's first output is provably a binary spike (`1.0` on
    #: every fire), so its history narrows to one unsigned bit. Uniform per population.
    is_event: bool = False


@dataclass(frozen=True, slots=True)
class WeightMemory:
    """One matrix block's weights for a core's in-port, for dense-scan traversal.

    Every column of the delay-expanded source window is stored, zeros included, since
    dense-scan walks every input anyway.

    ``source_width`` is ``(max_delay + 1) * source_n`` for this block's own maximum
    delay, in the same index space as `FanInTerm.index`.

    ``weights[row][col]``: ``row`` is the core-local destination index
    (`0..core.n-1`), ``col`` the position in the delay-expanded source window.

    ``frac_bits`` and ``bias`` are as in `FanInGroup`: each block is truncated to its
    own scale before blocks are summed.

    A pool feeding a matrix in one block is split by `lower._split_fused_pool_blocks`
    into a separate `PoolPlan` plus a block reading its output.
    """

    source: str
    source_width: int
    frac_bits: int
    weights: tuple[tuple[Literal, ...], ...]
    bias: tuple[Literal, ...] | None = None


@dataclass(frozen=True, slots=True)
class CSRWeightMemory:
    """One matrix block's weights for a core's in-port, for CSR-scan traversal.

    Only nonzero entries are stored, per core-local row, in the `MatrixStage`
    ``(column, delay)`` order. Opt-in per block; dense-scan is the default.

    ``entries[row]`` holds ``(index, weight)`` pairs, ``index`` in the delay-expanded
    space ``delay * source_n + col``; the column is read from memory instead of being
    the loop counter.

    ``row_nnz``/``nnz`` are derived from ``entries`` so they cannot drift. `row_nnz`
    drives both the per-row cycle count (`structure.py`) and the RTL's per-row gather
    sequencer, as a compile-time constant table.

    ``frac_bits``/``bias`` are as in `WeightMemory`.
    """

    source: str
    source_width: int
    frac_bits: int
    entries: tuple[tuple[tuple[int, Literal], ...], ...]
    bias: tuple[Literal, ...] | None = None

    @property
    def row_nnz(self) -> tuple[int, ...]:
        return tuple(len(row) for row in self.entries)

    @property
    def nnz(self) -> int:
        return sum(self.row_nnz)


@dataclass(frozen=True, slots=True)
class EventWeightMemory:
    """One matrix block's weights for a core's in-port, for event-driven traversal.

    A scatter: the transpose of `CSRWeightMemory`. ``entries[col]`` is the fan-out
    list of ``(dst_row, weight)`` pairs (core-local rows) walked when delay-expanded
    source column ``col`` reads 1 on the history bus, so per-connection delays need no
    special handling. An empty tuple means no row reads that column. The event queue
    needs no field: its worst-case depth is ``source_width``.

    The source must be binary (event-classified), so a spike needs no multiplier
    (``fired ? weight : 0``). Continuous and input-boundary sources are refused in
    `lower._weight_memories`, and pinning a block to event-driven without
    `--profile` is refused with `error[missing-profile]`.

    ``source``/``source_width``/``frac_bits``/``bias`` are as in `CSRWeightMemory`.
    Conv/pool blocks never use this type.
    """

    source: str
    source_width: int
    frac_bits: int
    entries: tuple[tuple[tuple[int, Literal], ...], ...]
    bias: tuple[Literal, ...] | None = None
    #: ``entries[c]`` is the fan-out of delay-expanded column ``col_offset + c``, and
    #: ``source_width`` counts only stored columns. Columns below the block's smallest
    #: delay are never read, and an event engine pays for every stored column, so they
    #: are not stored.
    col_offset: int = 0
    #: ``"list"``: one cycle per `(dst_row, weight)` entry of an active column.
    #: ``"wide"``: one cycle per active column, with all of the core's rows for that
    #: column in one ROM word and one accumulator per row; dense per column, so it
    #: suits a fully connected block. Results are identical.
    dispatch: str = "list"

    @property
    def last_index(self) -> int:
        """The highest delay-expanded source column this block reads (history depth)."""
        return self.col_offset + self.source_width - 1

    @property
    def col_nnz(self) -> tuple[int, ...]:
        return tuple(len(col) for col in self.entries)

    @property
    def nnz(self) -> int:
        return sum(self.col_nnz)


@dataclass(frozen=True, slots=True)
class ConvWeightMemory:
    """One bare conv or pool block's contribution to a core's in-port.

    No address table is stored: the RTL computes each tap's source index from the
    block geometry (`in_shape`, `out_shape`, `kernel_shape`, `stride`, `padding`,
    `dilation`, `groups`, as on the conv/pool stages) and the current row. `interp.py`
    enumerates taps independently, so RTL simulation checks the address generator
    against a separate model.

    A pool block is a depthwise convolution (`groups = in_shape[0]`) with unit gain;
    an empty `kernel` marks it (a conv kernel is never empty, zeros are stored). A
    padding tap is masked by a valid signal from separate row and column bounds
    comparators, with the read address forced to 0 so nothing reads out of depth.

    ``kernel`` is a flat `(oc_local, ic_local, *kernel_shape)` tensor, `oc_local`
    counting from `kernel_oc_start`, covering only the contiguous output-channel range
    this core's rows touch (channel is outermost in `out_shape`). A channel split
    across two cores is stored in both. The derived properties are
    `kernel_oc_start = row_start // prod(out_shape[1:])`,
    `per_group_in = in_shape[0] // groups`,
    `kernel_size = per_group_in * prod(kernel_shape)` (gather cycles per row) and
    `kernel_area = prod(kernel_shape)`.

    ``delay_offset`` folds a uniform `DelayStage` before this block into the address
    as a constant; `source_width = (delay_offset + 1) * prod(in_shape)`. A non-uniform
    delay is refused (`error[non-uniform-conv-delay]`).

    ``bias`` is one entry per core-local row, or `None` for pool blocks and all-zero
    conv biases. ``frac_bits`` is as in `WeightMemory`.

    ``average`` marks an `AvgPool2dStage`: the sum is divided by the full kernel area
    (`count_include_pad=True`) with `pool_div.round_div_by_k`. A sum pool needs no
    final step.
    """

    source: str
    source_width: int
    frac_bits: int
    row_start: int
    row_count: int
    in_shape: tuple[int, ...]
    out_shape: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    stride: tuple[int, ...]
    padding: Padding
    dilation: tuple[int, ...]
    groups: int
    delay_offset: int = 0
    kernel: tuple[Literal, ...] = ()
    bias: tuple[Literal, ...] | None = None
    average: bool = False

    @property
    def per_group_in(self) -> int:
        return self.in_shape[0] // self.groups

    @property
    def kernel_size(self) -> int:
        return self.per_group_in * int(np.prod(self.kernel_shape))

    @property
    def kernel_area(self) -> int:
        return int(np.prod(self.kernel_shape))

    @property
    def kernel_oc_start(self) -> int:
        #: Clamped at 0: ``row_start`` is negative when the block starts after the
        #: core's row 0 (a nonzero `Block.dst_offset`); those rows are always invalid,
        #: and clamping keeps this in agreement with `lower.py`'s kernel loop.
        return max(0, self.row_start) // int(np.prod(self.out_shape[1:]))


@dataclass(frozen=True, slots=True)
class ParamMemory:
    """A parameter that varies across a core's neurons, stored in memory.

    ``values`` is one literal per core-local neuron, even if this core's slice happens
    to be uniform.
    """

    name: str
    values: tuple[Literal, ...]


@dataclass(frozen=True, slots=True)
class CorePlan:
    """One time-multiplexed datapath serving a contiguous range of one population.

    All of its neurons share one `ast`: uniform parameters are folded to literals and
    varying ones stay `param` leaves, read from `param_memory` at runtime.
    """

    id: str
    population: str
    #: This core serves population neurons `[start, start + n)`.
    start: int
    n: int
    level: int
    ast: PrimitiveDef
    #: Varying parameter name to this core's per-neuron values.
    param_memory: Mapping[str, ParamMemory]
    #: State name to reset value: one literal when uniform across the core, else one
    #: per core-local neuron (an init ROM).
    init: Mapping[str, Literal | tuple[Literal, ...]]
    #: State name to width, sized for the widest neuron this core serves.
    state_widths: Mapping[str, WordLength]
    output_widths: Mapping[str, WordLength]
    #: In-port name to identity and delay-only contributions, one `FanIn` per
    #: core-local row. These are wires and need no memory.
    wired_fan_in: Mapping[str, tuple[FanIn, ...]]
    #: In-port name to its weight memories: one per matrix block (by traversal) or
    #: conv/pool block.
    weight_memory: Mapping[
        str,
        tuple[
            WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory, ...
        ],
    ]
    probed: frozenset[str] = field(default_factory=frozenset)
    state_clip: Mapping[str, tuple[Literal, Literal]] = field(default_factory=dict)
    #: As `NeuronPlan.is_event`; uniform across the cores of one population.
    is_event: bool = False
    #: Conv output channels computed together at one spatial position; 1 is the
    #: generic conv path.
    conv_lanes: int = 1
    #: `False` when the population reads itself only through a delay and
    #: `fire_first_prepass="undelayed"`, so it needs no output-only pre-pass although
    #: it is fire-first (`structure.core_needs_output_first_split`). Uniform per
    #: population.
    output_first_split: bool = True


@dataclass(frozen=True, slots=True)
class HistoryPlan:
    """One spike-history buffer, keyed by source population id or boundary name.

    The buffer is both the delay line and the interconnect. ``depth`` is the maximum
    over every consumer (`PopulationGraph.history_depth`), so all readers share one
    buffer; ``width`` is 1 for an event source. Whether the RTL keeps it in a shift
    register or banked memory is `structure.history_realization_by_source`.
    """

    source: str
    n: int
    depth: int
    width: int


@dataclass(frozen=True, slots=True)
class BoundaryPlan:
    """One graph boundary.

    An input boundary is an externally driven wire with no fan-in. An output boundary
    is a destination like a neuron in-port, with one `FanIn` per element.
    """

    name: str
    kind: str  # "input" | "output"
    n: int
    shape: tuple[int, ...]
    #: The network-wide `--frac-bits` of this boundary's values, or 0 for integers.
    frac_bits: int = 0
    #: Boundary transfer style; only `"parallel"` exists.
    style: str = "parallel"
    #: Output boundaries only. In cores mode, only identity and delay-only
    #: contributions (as `CorePlan.wired_fan_in`); weighted ones are in
    #: `weight_memory`.
    fan_in: tuple[FanIn, ...] | None = None
    #: An input boundary's saturating bound from a declared `range=`, as in the Python
    #: target. Always `None` on an output boundary.
    clip: tuple[Literal, Literal] | None = None
    #: Cores mode only: an output boundary's weight memories, as
    #: `CorePlan.weight_memory`. `None` otherwise.
    weight_memory: (
        tuple[
            WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory, ...
        ]
        | None
    ) = None

    @property
    def port(self) -> str:
        """The boundary's single port: `output` for an input boundary, else `input`."""
        return "output" if self.kind == "input" else "input"


@dataclass(frozen=True, slots=True)
class PoolPlan:
    """A `SumPool2dStage`/`AvgPool2dStage` promoted to its own history-bus vertex.

    `lower.py` splits a block that chains a pool into a matrix or conv into a pool
    block feeding this vertex plus an ordinary block reading it back. A pool has no
    primitive or state, so it is not a `NeuronPlan`/`CorePlan`; it gathers like an
    output boundary (`fan_in`) and is readable like an input boundary (`source`).

    ``level`` is its consumer's level: pools do not add levels, so the pool computes
    as a prologue within that level.

    ``width``/``signed`` are the output word length, derived in `lower.py` from the
    pool's source range, since the range analysis has no entry for this vertex.

    In spatial mode there is one instance per pool, `id == population`, `start = 0`,
    `fan_in` set and `weight_memory` `None`. In cores mode the pool is chunked like a
    population: one instance per chunk (`id = f"{population}#core{i}"`), `start`/`n`
    the chunk's rows, `weight_memory` a single `ConvWeightMemory`, `fan_in` `None`.
    """

    id: str
    population: str
    level: int
    n: int
    width: int
    signed: bool
    start: int = 0
    fan_in: tuple[FanIn, ...] | None = None
    weight_memory: tuple[ConvWeightMemory, ...] | None = None


@dataclass(frozen=True, slots=True)
class VerilogPlan:
    nircast_version: str
    nir_version: str | None
    source: SourcePlan
    config: CompileConfig
    #: One per neuron under `arch="spatial"`; empty under `arch="cores"`.
    neurons: tuple[NeuronPlan, ...]
    history: tuple[HistoryPlan, ...]
    boundaries: tuple[BoundaryPlan, ...]
    #: The neutral-unit cost vector (`resources.estimate_resources`), stored so
    #: `nircast explain` can print it from `net.plan.json`.
    resources: ResourceEstimate
    #: The time-multiplexed cores under `arch="cores"`; empty under `arch="spatial"`.
    cores: tuple[CorePlan, ...] = ()
    #: Promoted pool vertices, in either `arch`.
    pools: tuple[PoolPlan, ...] = ()
    #: Timestep overlap (`overlap=on`): all levels run in one shared phase, level `k`
    #: on timestep `t - k`, so a step costs the slowest level instead of the sum and
    #: outputs appear `output_lag` steps late. `structure.py` has the read remapping.
    overlap: bool = False
    #: Event lists (`event_lists=on`): event blocks walk producer-written event lists
    #: instead of searching their source bus (`structure.event_list_plan`).
    event_lists: bool = False
    #: `2` with `event_lists`: a wide event engine consumes two fired columns per
    #: cycle, one from each parity lane of its lists.
    event_columns: int = 1
    #: With `event_lists`: a list-walking wide engine registers the walker's column
    #: (list LUTRAM read plus offset add) before the wide ROM address, costing one
    #: cycle per engine phase (`structure.EventListPlan.pipeline`).
    event_pipeline: bool = False
    #: `event_pipeline=deep` (implies `event_pipeline`): a lookahead list walker, a
    #: registered shared-search append and a registered accumulator clear per engine
    #: (`structure.EventListPlan.deep`).
    event_pipeline_deep: bool = False
    #: Host input word width `W` (0 = off). With `W > 0` every parallel input boundary
    #: has a W-bit write port (`in_wr_`/`in_waddr_`/`in_wdata_<b>`) into a shadow
    #: register, copied to the live input on `step_valid & step_ready`, so the host
    #: loads step t+1 while step t computes (`emit._build_input_word_port`).
    input_word: int = 0
    #: Requested conv output-channel lanes (0 = all channels of a core, 1 = off). Each
    #: core's effective value is `CorePlan.conv_lanes`.
    conv_lanes: int = 1
    #: History realization for 1-bit populations: `"memory"` puts every eligible one
    #: (no event block reads it) in a banked ring buffer, `"auto"` only those with at
    #: least `structure.SPIKING_HISTORY_AUTO_MIN_N` neurons
    #: (`structure.history_realization_by_source`).
    spiking_history: str = "shift-register"
    #: With `"undelayed"`, the output-only pre-pass runs only for a fire-first
    #: population with a nonzero undelayed self-read (`CorePlan.output_first_split`).
    fire_first_prepass: str = "always"
    schema: int = PLAN_SCHEMA

    @property
    def output_lag(self) -> int:
        """Steps between a timestep's input and its output: `depth - 1` with
        `overlap`, else 0."""
        return max(self.depth - 1, 0) if self.overlap else 0

    @property
    def depth(self) -> int:
        """Number of levels, in either `arch`.

        This is the spatial cycle count per timestep; in cores mode it is the
        sequencer's phase count.
        """
        levels = [n.level for n in self.neurons] + [c.level for c in self.cores]
        return max(levels, default=-1) + 1

    def by_population(self) -> dict[str, list[NeuronPlan]]:
        grouped: dict[str, list[NeuronPlan]] = {}
        for neuron in self.neurons:
            grouped.setdefault(neuron.population, []).append(neuron)
        return grouped

    def cores_by_population(self) -> dict[str, list[CorePlan]]:
        """Cores grouped by population, not sorted by `start`."""
        grouped: dict[str, list[CorePlan]] = {}
        for core in self.cores:
            grouped.setdefault(core.population, []).append(core)
        return grouped

    def pools_by_pool(self) -> dict[str, list[PoolPlan]]:
        """Pool instances grouped by pool id (one per pool in spatial mode)."""
        grouped: dict[str, list[PoolPlan]] = {}
        for pool in self.pools:
            grouped.setdefault(pool.population, []).append(pool)
        return grouped

    # -- serialization -------------------------------------------------------------

    def to_json(self) -> str:
        return json.dumps(self.to_object(), indent=2, sort_keys=False) + "\n"

    def to_object(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "target": "verilog",
            "nircast_version": self.nircast_version,
            "nir_version": self.nir_version,
            "source": _plain(self.source),
            "config": _config_object(self.config),
            "depth": self.depth,
            "overlap": self.overlap,
            "output_lag": self.output_lag,
            "event_lists": self.event_lists,
            "event_columns": self.event_columns,
            "event_pipeline": self.event_pipeline,
            "event_pipeline_deep": self.event_pipeline_deep,
            "input_word": self.input_word,
            "conv_lanes": self.conv_lanes,
            "spiking_history": self.spiking_history,
            "fire_first_prepass": self.fire_first_prepass,
            "resources": _plain(self.resources),
            "neurons": [_plain(n) for n in self.neurons],
            "cores": [_plain(c) for c in self.cores],
            "history": [_plain(h) for h in self.history],
            "boundaries": [_plain(b) for b in self.boundaries],
            "pools": [_plain(p) for p in self.pools],
        }


def _config_object(config: CompileConfig) -> dict[str, Any]:
    from dataclasses import asdict

    plain = asdict(config)
    plain["probes"] = list(config.probes)
    plain["strategy_overrides"] = dict(config.strategy_overrides)
    # The runner re-lowers with the same profile, so record its path as a string.
    # `cost_constants` stays a raw `Path` when set; no Verilog build sets it.
    plain["profile"] = None if config.profile is None else str(config.profile)
    return plain


def _plain(value: Any) -> Any:
    """Project the plan tree to JSON-compatible values."""
    if isinstance(value, PrimitiveDef):
        return {"name": value.name, "canonical": json.loads(encode(value))}
    if hasattr(value, "__dataclass_fields__"):
        result = {"kind": type(value).__name__}
        for name in value.__dataclass_fields__:
            if name.startswith("_"):
                continue
            result[name] = _plain(getattr(value, name))
        return result
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (str, bytes)):
        return value.decode() if isinstance(value, bytes) else value
    if isinstance(value, (frozenset, set)):
        return sorted(_plain(item) for item in value)
    if isinstance(value, Sequence):
        return [_plain(item) for item in value]
    return value
