"""Lowering a `PopulationGraph` to a `VerilogPlan`, for both `arch` values.

Produces frozen dataclasses only; `emit.py` turns them into RTL. The steps follow
`targets/python/lower.py`: check options, check capabilities on the population AST,
run the fixed-point range analysis (always; `fixed` is the only domain), then build
the datapaths.

Spatial mode folds every neuron's parameters to literals (a second, per-neuron
`fold` beyond `Population.specialized`, which binds only population-uniform
parameters), so a `±1` weight is a wire and widths are per neuron. Cores mode keeps
one population-level `ast` per core, with varying parameters in `ParamMemory` and
weighted fan-in in weight memories (`_weight_memories`); identity connections stay
`FanIn` wires in both modes. A `CorePlan` serves exactly one population.

Weight traversal is dense-scan by default; a block can be pinned to `csr-scan` or
`event-driven` with `--pin` (`_traversal_choice`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
from nirx.primitives.expr import (
    Builder,
    InputDecl,
    Literal,
    OutputDecl,
    Phases,
    PrimitiveDef,
    StateDecl,
)
from nirx.primitives.interval import Interval
from nirx.primitives.types import DType

from nircast.analysis.dce import eliminate_dead_state
from nircast.analysis.fold import fold
from nircast.analysis.hoist import hoist_graph
from nircast.analysis.native_int import is_native_integer
from nircast.analysis.peephole import peephole
from nircast.analysis.ranges import (
    RangeReport,
    WordLength,
    boundary_source_bound,
    check_delay_placement,
    check_ranges,
    escape_bound,
    infer_ranges,
    matrix_bound,
    node_override_bound,
    spatial_matrix,
    word_length,
)
from nircast.analysis.sparsity import Sparsity, classify_ports, is_binary_spike
from nircast.diagnostics import NircastError, Severity, collect, emit, raise_if_errors
from nircast.ir.populations import (
    AvgPool2dStage,
    Block,
    Conv1dStage,
    Conv2dStage,
    DelayStage,
    MatrixStage,
    Population,
    PopulationGraph,
    Stage,
    SumPool2dStage,
    population_fingerprint,
)
from nircast.ir.scale import accumulate_shift, check_unweighted_scale_f_into_int
from nircast.targets.base import CompileConfig, check_capabilities
from nircast.targets.verilog.capabilities import VERILOG_CAPABILITIES
from nircast.targets.verilog.plan import (
    BoundaryPlan,
    ConvWeightMemory,
    CorePlan,
    CSRWeightMemory,
    EventWeightMemory,
    FanIn,
    FanInGroup,
    FanInTerm,
    HistoryPlan,
    NeuronPlan,
    ParamMemory,
    PoolPlan,
    ResourceEstimate,
    SourcePlan,
    VerilogPlan,
    WeightMemory,
)
from nircast.targets.verilog.pool_div import round_div_by_k
from nircast.targets.verilog.resources import estimate_resources
from nircast.targets.verilog.structure import (
    FIRE_FIRST_PREPASS_MODES,
    SPIKING_HISTORY_MODES,
    boundary_is_binary,
    boundary_realization_by_name,
    check_overlap,
    core_has_undelayed_self_read,
    core_needs_output_first_split,
    referenced_sources,
    source_n,
    spiking_history_bus_readers,
)

__all__ = ["lower"]


#: Placeholder for `VerilogPlan.resources`, replaced by `estimate_resources` before
#: `lower()` returns.
_EMPTY_RESOURCES = ResourceEstimate(
    cycles_per_timestep=0,
    critical_path_levels=0,
    register_bits=0,
    memory_bits=0,
    memory_instances=0,
    logic_bits={},
    multiplier_bit_products=0,
    toggle_estimate=None,
)

#: The real-valued ops fixed-point realizes; the same set as the Python target.
_FIXED_SAFE_OPS = frozenset({
    "add", "sub", "mul", "neg", "min", "max", "abs", "clamp", "select",
    "lt", "le", "gt", "ge", "eq", "ne",
})

def _quantize(value: float, frac_bits: int) -> int:
    """Round-to-nearest quantization, as in the Python target."""
    return round(value * (1 << frac_bits))


def _check_options(config: CompileConfig) -> None:
    """Validate options that need no graph; any domain other than `fixed` fails."""
    with collect() as diagnostics:
        if config.domain != "fixed":
            emit(
                "unsupported-option",
                f"the verilog target only realizes domain='fixed' (float64 has no "
                f"hardware realization); got {config.domain!r}",
                severity=Severity.ERROR,
            )
        if config.batch != 1:
            emit(
                "unsupported-option",
                f"the verilog target has no batching (step() at batch 1 is the whole "
                f"contract: a sensor feeding an FPGA produces one sample at a time); "
                f"got batch={config.batch}",
                severity=Severity.ERROR,
            )
        if config.frac_bits < 0 or config.frac_bits >= 64:
            emit(
                "unsupported-option",
                f"frac_bits must be between 0 and 63 inclusive; got "
                f"{config.frac_bits}",
                severity=Severity.ERROR,
            )
        if config.max_width < 1:
            emit(
                "unsupported-option",
                f"max_width must be at least 1; got {config.max_width}",
                severity=Severity.ERROR,
            )
    raise_if_errors(diagnostics)


def _check_domain(
    graph: PopulationGraph, config: CompileConfig, asts: Mapping[str, PrimitiveDef]
) -> RangeReport:
    """Run the fixed-point range analysis and refuse unsupported real-valued ops."""
    check_delay_placement(graph)
    report: RangeReport = infer_ranges(graph, asts=asts)
    check_ranges(
        graph, report, asts=asts,
        domain=config.domain, frac_bits=config.frac_bits, max_width=config.max_width,
    )
    non_native = [pid for pid, ast in asts.items() if not is_native_integer(ast)]
    if not non_native:
        return report
    with collect() as diagnostics:
        for pid in non_native:
            for node in asts[pid].values:
                if (
                    node.type is DType.REAL
                    and node.args
                    and node.op not in _FIXED_SAFE_OPS
                ):
                    emit(
                        "unsupported-option",
                        f"population {pid!r} uses '{node.op}' on a real-valued "
                        f"runtime quantity, which generic fixed<w,f> does not yet "
                        f"realize: its affine-plus-multiply realization "
                        f"covers add/sub/mul/neg/min/max/abs/clamp/select/"
                        f"comparisons, not transcendentals, division, a real-to-int "
                        f"cast, or a stochastic draw.",
                        severity=Severity.ERROR,
                    )
    raise_if_errors(diagnostics)
    return report


def _resolve_probes(
    graph: PopulationGraph, probes: Sequence[str], asts: Mapping[str, PrimitiveDef]
) -> dict[str, frozenset[str]]:
    """Resolve probe specs to the names each population must bring out as ports.

    Same grammar as `analysis.dce.resolve_probes` (the whole spec as a node name,
    else split at the last dot), but keeps outputs and `fired` as well as state.
    """
    identity = graph.identity_map()
    keep: dict[str, set[str]] = {}
    for spec in probes:
        if spec in identity or "." not in spec:
            node, name = spec, "output"
        else:
            node, _, name = spec.rpartition(".")
            if node not in identity:
                raise NircastError(
                    "unknown-probe",
                    f"no node named {node!r}; try one of {sorted(identity)[:8]}",
                )
        population_id, _, _ = identity[node]
        ast = asts[population_id]
        states = {decl.name for decl in ast.state}
        outputs = {decl.name for decl in ast.outputs}
        inputs = {decl.name for decl in ast.inputs}
        if name == "fired":
            if ast.fired is None:
                raise NircastError(
                    "unknown-probe",
                    f"{node!r} has no 'fired'; it is not a spiking primitive",
                )
        elif name in inputs and name not in states and name not in outputs:
            continue  # valid, and already a port; nothing extra to bring out
        elif name not in states and name not in outputs:
            available = sorted(
                states | outputs | inputs
                | ({"fired"} if ast.fired is not None else set())
            )
            raise NircastError(
                "unknown-probe", f"{node!r} has no {name!r}; it has {available}"
            )
        keep.setdefault(population_id, set()).add(name)
    return {pid: frozenset(names) for pid, names in keep.items()}


def _vertex_n(
    graph: PopulationGraph, vertex: str,
    pool_n_by_id: Mapping[str, int] | None = None,
) -> int:
    """Element count of a population, boundary, or promoted-pool id.

    Pool ids exist only in ``pool_n_by_id`` (from `_split_fused_pool_blocks`).
    """
    if pool_n_by_id is not None and vertex in pool_n_by_id:
        return pool_n_by_id[vertex]
    boundary = graph.by_boundary.get(vertex)
    if boundary is not None:
        return boundary.n
    return graph.by_id[vertex].n


def _port_dtype(
    graph: PopulationGraph,
    asts: Mapping[str, PrimitiveDef],
    native: Mapping[str, bool],
    vertex: str,
    port: str,
) -> tuple[DType | None, bool]:
    """The declared `DType` at ``vertex:port`` and whether it is generic fixed-point."""
    ast = asts.get(vertex)
    if ast is None:
        boundary = graph.by_boundary.get(vertex)
        if boundary is None:
            # A promoted-pool id (cores mode). Only a bare pool block in
            # `_conv_weight_memories` reaches this, and it ignores `generic_fixed`.
            return None, False
        if boundary.kind == "output" and boundary.dtype is None:
            for block in graph.blocks:
                if block.dst == vertex:
                    return _port_dtype(graph, asts, native, block.src, block.src_port)
            return None, False
        return boundary.dtype, boundary.dtype is DType.REAL
    decls = {decl.name: decl.dtype for decl in ast.inputs}
    decls.update({decl.name: decl.dtype for decl in ast.outputs})
    dtype = decls[port]
    generic_fixed = dtype is DType.REAL and not native.get(vertex, False)
    return dtype, generic_fixed


def _block_src_scale_f(
    graph: PopulationGraph,
    asts: Mapping[str, PrimitiveDef],
    native: Mapping[str, bool],
    blocks_by_dst: Mapping[tuple[str, str], list[Block]],
) -> dict[int, bool]:
    """``id(block)`` to whether its source is at scale `f` (`ir/scale.py`).

    A block reading a promoted pool inherits the scale of the pool's source, since
    pooling does not change scale.
    """
    synthetic = {
        dst: blocks[0]
        for (dst, _), blocks in blocks_by_dst.items()
        if dst not in graph.by_id and dst not in graph.by_boundary
    }
    scale: dict[int, bool] = {}
    for blocks in blocks_by_dst.values():
        for block in blocks:
            src, port = block.src, block.src_port
            if src in synthetic:
                src, port = synthetic[src].src, synthetic[src].src_port
            scale[id(block)] = _port_dtype(graph, asts, native, src, port)[1]
    return scale


def _block_shift(
    block: Block,
    stage: Stage,
    config: CompileConfig,
    generic_fixed: bool,
    src_scale_f: Mapping[int, bool] | None,
) -> int:
    """The truncating shift after ``stage``'s accumulate (`ir/scale.py`).

    Without ``src_scale_f`` the source is assumed to be at scale `f`.
    """
    scale_f = True if src_scale_f is None else src_scale_f[id(block)]
    return accumulate_shift(
        block, stage, frac_bits=config.frac_bits, src_scale_f=scale_f,
        dst_generic_fixed=generic_fixed,
    )


def _weight_literal(
    value: float, *, generic_fixed: bool, frac_bits: int, what: str
) -> Literal:
    """Quantize a weight or bias (fixed-point), or check it is integral (integer)."""
    if generic_fixed:
        return _quantize(float(value), frac_bits)
    if float(value) != round(value):
        raise NircastError(
            "non-integral-source",
            f"a {what} feeding an int-declared port must be an integer; got {value}",
        )
    return round(value)


def _scalar_literal(value: Literal, dtype: DType) -> Literal:
    """A declared bound coerced to its state or boundary dtype."""
    if dtype is DType.BOOL:
        return bool(value)
    if dtype is DType.INT:
        return int(value)
    return float(value)


# -- Convolution and pooling, spatial mode ----------------------------------------
#
# Sliding windows are resolved at compile time into `FanInTerm`s, like a matrix
# row, so spatial RTL has no address logic. `_pool_expr_term` handles a pool fused
# into a following conv or matrix (`FanInTerm.expr`).


def _unravel(index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    pos: list[int] = []
    for dim in reversed(shape):
        pos.append(index % dim)
        index //= dim
    return tuple(reversed(pos))


def _ravel(pos: tuple[int, ...], shape: tuple[int, ...]) -> int:
    flat = 0
    for p, dim in zip(pos, shape, strict=True):
        flat = flat * dim + p
    return flat


def _raw_index(
    head: Stage | None, block: Block, source_n: int, local_index: int,
) -> int:
    """The delay-folded history index for a block-local flat input index."""
    full = block.src_offset + local_index
    delay = int(head.delay[full]) if isinstance(head, DelayStage) else 0
    return delay * source_n + full


def _raw_tap(
    head: Stage | None, block: Block, source_n: int, local_index: int,
    weight: Literal = 1,
) -> FanInTerm:
    """A raw history read at a block-local flat input index (offset and delayed)."""
    return FanInTerm(block.src, _raw_index(head, block, source_n, local_index), weight)


def _conv_kernel_taps(
    stage: Conv1dStage | Conv2dStage, local_dst_index: int,
) -> list[tuple[int | None, float]]:
    """A destination element's kernel taps as ``(flat_index, weight)`` pairs.

    Taps are in `(ic_local, k)` order, the same for every element. ``flat_index`` is
    in the stage's `in_shape`, not yet offset into the block source, and `None` for a
    padding tap.
    """
    channels_out = stage.out_shape[0]
    spatial_out = stage.out_shape[1:]
    spatial_in = stage.in_shape[1:]
    channels_in = stage.in_shape[0]
    kernel_size = stage.weight.shape[2:]
    per_group_in = channels_in // stage.groups
    per_group_out = channels_out // stage.groups

    oc, *out_pos = _unravel(local_dst_index, stage.out_shape)
    group = oc // per_group_out

    taps: list[tuple[int | None, float]] = []
    for ic_local in range(per_group_in):
        ic = group * per_group_in + ic_local
        for k in np.ndindex(*kernel_size):
            weight = float(stage.weight[(oc, ic_local, *k)])
            in_pos = tuple(
                out_pos[d] * stage.stride[d] + k[d] * stage.dilation[d]
                - stage.padding[d][0]
                for d in range(len(spatial_out))
            )
            if any(p < 0 or p >= spatial_in[d] for d, p in enumerate(in_pos)):
                taps.append((None, weight))
            else:
                flat = _ravel((ic, *in_pos), stage.in_shape)
                taps.append((flat, weight))
    return taps


def _conv_source_terms(
    stage: Conv1dStage | Conv2dStage, local_dst_index: int, *, generic_fixed: bool,
    frac_bits: int,
) -> tuple[list[tuple[Literal, int]], Literal | None]:
    """A conv output element's ``(quantized_weight, flat_index)`` terms and bias.

    Spatial mode drops padding and zero-weight taps, so they cost no hardware.
    """
    oc = _unravel(local_dst_index, stage.out_shape)[0]
    terms: list[tuple[Literal, int]] = []
    for flat, weight in _conv_kernel_taps(stage, local_dst_index):
        if flat is None or weight == 0:
            continue
        literal = _weight_literal(
            weight, generic_fixed=generic_fixed, frac_bits=frac_bits, what="weight"
        )
        terms.append((literal, flat))

    bias = None
    if stage.bias is not None and float(stage.bias[oc]) != 0:
        bias = _weight_literal(
            float(stage.bias[oc]), generic_fixed=generic_fixed, frac_bits=frac_bits,
            what="bias",
        )
    return terms, bias


def _pool_kernel_taps(
    stage: SumPool2dStage | AvgPool2dStage, local_dst_index: int,
) -> list[int | None]:
    """A pool output element's source positions in `in_shape`, `None` for padding.

    Same order for every element; pooling never mixes channels.
    """
    spatial_out = stage.out_shape[1:]
    spatial_in = stage.in_shape[1:]
    c, *out_pos = _unravel(local_dst_index, stage.out_shape)

    taps: list[int | None] = []
    for k in np.ndindex(*stage.kernel_size):
        in_pos = tuple(
            out_pos[d] * stage.stride[d] + k[d] - stage.padding[d][0]
            for d in range(len(spatial_out))
        )
        if any(p < 0 or p >= spatial_in[d] for d, p in enumerate(in_pos)):
            taps.append(None)
        else:
            taps.append(_ravel((c, *in_pos), stage.in_shape))
    return taps


def _pool_source_taps(
    stage: SumPool2dStage | AvgPool2dStage, local_dst_index: int,
) -> list[int]:
    """A pool output element's in-bounds source positions.

    The average divisor stays the full kernel area (`count_include_pad=True`); the
    caller passes it to `_pool_expr_term`.
    """
    return [t for t in _pool_kernel_taps(stage, local_dst_index) if t is not None]


def _pool_expr_term(
    weight: Literal, taps: tuple[FanInTerm, ...], *, average: bool, kernel_area: int,
) -> FanInTerm:
    """A pooled value as a `FanInTerm.expr`, with ``taps`` bound to `tap0`, `tap1`..."""
    b = Builder()
    if taps:
        leaves = [b.input(f"tap{i}", DType.INT) for i in range(len(taps))]
        total = leaves[0]
        for leaf in leaves[1:]:
            total = b.op("add", total, leaf)
    else:
        total = b.const(0)
    result = round_div_by_k(b, total, kernel_area) if average else total
    ast = PrimitiveDef(
        name="_pool_expr",
        kind="non_spiking",
        state=(),
        params=(),
        inputs=tuple(InputDecl(f"tap{i}", DType.INT) for i in range(len(taps))),
        outputs=(OutputDecl("out", DType.INT),),
        values=tuple(b.nodes),
        phases=Phases(pre_fire=tuple(range(len(b.nodes)))),
        state_next={},
        output_values={"out": result},
        fired=None,
    )
    return FanInTerm("", 0, weight, expr=ast, expr_taps=taps)


_PoolExprBuilder = Callable[..., FanInTerm]


def _matrix_block_groups(
    block: Block,
    matrix: MatrixStage,
    pool: SumPool2dStage | AvgPool2dStage | None,
    head: Stage | None,
    source_n: int,
    *,
    generic_fixed: bool,
    frac_bits: int,
    block_frac_bits: int,
    pool_expr: _PoolExprBuilder = _pool_expr_term,
) -> list[FanInGroup]:
    """A `MatrixStage`'s `FanInGroup`s, one per destination row.

    With ``pool`` set (a fused pool-then-matrix block), a matrix column indexes the
    pool output, not `block.src`, so each column becomes a `_pool_expr_term`.
    """
    groups: list[FanInGroup] = []
    for row in range(matrix.n_out):
        row_terms: list[FanInTerm] = []
        for entry in range(int(matrix.indptr[row]), int(matrix.indptr[row + 1])):
            weight = matrix.data[entry]
            if weight == 0:
                continue
            col = int(matrix.indices[entry])
            literal = _weight_literal(
                weight, generic_fixed=generic_fixed, frac_bits=frac_bits,
                what="weight",
            )
            if pool is not None and matrix.delays is not None:
                raise NircastError(
                    "internal",
                    f"block {block.src!r} -> {block.dst!r}:{block.dst_port!r} fuses a "
                    f"Pool2dStage with a MatrixStage that also carries its own "
                    f"per-connection delays — no fixture exercises this combination "
                    f"and pool-expression resolution does not account for a "
                    f"per-connection delay on the matrix side of it",
                )
            if pool is None:
                if matrix.delays is not None:
                    delay = int(matrix.delays[entry])
                    full = block.src_offset + col
                    row_terms.append(
                        FanInTerm(block.src, delay * source_n + full, literal)
                    )
                else:
                    row_terms.append(_raw_tap(head, block, source_n, col, literal))
            else:
                pool_taps = tuple(
                    _raw_tap(head, block, source_n, t)
                    for t in _pool_source_taps(pool, col)
                )
                row_terms.append(
                    pool_expr(
                        literal, pool_taps, average=isinstance(pool, AvgPool2dStage),
                        kernel_area=int(np.prod(pool.kernel_size)),
                    )
                )
        bias = None
        if matrix.bias is not None and matrix.bias[row] != 0:
            bias = _weight_literal(
                float(matrix.bias[row]), generic_fixed=generic_fixed,
                frac_bits=frac_bits, what="bias",
            )
        if row_terms or bias is not None:
            groups.append(FanInGroup(tuple(row_terms), block_frac_bits, bias))
        else:
            groups.append(FanInGroup(()))
    return groups


def _spatial_block_groups(
    block: Block,
    conv: Conv1dStage | Conv2dStage,
    pool: SumPool2dStage | AvgPool2dStage | None,
    head: Stage | None,
    source_n: int,
    *,
    generic_fixed: bool,
    frac_bits: int,
    block_frac_bits: int,
    pool_expr: _PoolExprBuilder = _pool_expr_term,
) -> list[FanInGroup]:
    """A conv block's `FanInGroup`s, one per destination row, with an optional
    preceding pool (``pool`` set for a fused pool-then-conv block).

    Only the conv weights are truncated (`block_frac_bits`); the pool's rounding is
    exact. ``pool_expr`` lets `gather()` pass a caching builder, since rows share
    pool windows.
    """
    groups: list[FanInGroup] = []
    for local in range(block.n_out):
        raw_terms, bias = _conv_source_terms(
            conv, local, generic_fixed=generic_fixed, frac_bits=frac_bits
        )
        terms: list[FanInTerm] = []
        for weight, prev_index in raw_terms:
            if pool is None:
                terms.append(_raw_tap(head, block, source_n, prev_index, weight))
            else:
                pool_taps = tuple(
                    _raw_tap(head, block, source_n, t)
                    for t in _pool_source_taps(pool, prev_index)
                )
                terms.append(
                    pool_expr(
                        weight, pool_taps, average=isinstance(pool, AvgPool2dStage),
                        kernel_area=int(np.prod(pool.kernel_size)),
                    )
                )
        if terms or bias is not None:
            groups.append(FanInGroup(tuple(terms), block_frac_bits, bias))
        else:
            groups.append(FanInGroup(()))
    return groups


def _pool_only_block_groups(
    block: Block, pool: SumPool2dStage | AvgPool2dStage, head: Stage | None,
    source_n: int,
    *,
    pool_expr: _PoolExprBuilder = _pool_expr_term,
) -> list[FanInGroup]:
    """`FanInGroup`s for a pool that feeds its destination directly."""
    groups: list[FanInGroup] = []
    for local in range(block.n_out):
        taps = tuple(
            _raw_tap(head, block, source_n, t) for t in _pool_source_taps(pool, local)
        )
        term = pool_expr(
            1, taps, average=isinstance(pool, AvgPool2dStage),
            kernel_area=int(np.prod(pool.kernel_size)),
        )
        groups.append(FanInGroup((term,)))
    return groups


def _chunks(n: int, k: int) -> list[tuple[int, int]]:
    """Split ``range(n)`` into at most ``k`` contiguous `(start, size)` chunks.

    The first ``n % k`` chunks get one extra element; empty chunks are dropped.
    """
    base, extra = divmod(n, k)
    chunks: list[tuple[int, int]] = []
    start = 0
    for i in range(k):
        size = base + (1 if i < extra else 0)
        if size:
            chunks.append((start, size))
            start += size
    return chunks


def _channel_chunks(c_out: int, spatial: int, k: int) -> list[tuple[int, int]]:
    """Split `c_out * spatial` rows into at most `k` cores along whole channels.

    Returns `(first row, row count)` per core, so each core's kernel slice is a
    contiguous channel range.
    """
    return [(c0 * spatial, nc * spatial) for c0, nc in _chunks(c_out, k)]


def _conv_lane_eligibility(
    population: Population,
    blocks_by_dst: Mapping[tuple[str, str], list[Block]],
) -> tuple[tuple[int, int, int] | None, str | None]:
    """Whether `population` can use conv output-channel lanes.

    Returns `((c_out, spatial, kernel_size), None)` if so, else `(None, reason)`. It
    qualifies when exactly one block feeds it, that block is one (possibly delayed)
    ungrouped convolution covering the whole population, and the source is not the
    population itself.
    """
    blocks = [
        block
        for port in population.in_ports
        for block in blocks_by_dst.get((population.id, port), [])
    ]
    if len(blocks) != 1:
        return None, f"it has {len(blocks)} incoming blocks (lanes need exactly 1)"
    block = blocks[0]
    convs = [st for st in block.stages if isinstance(st, Conv1dStage | Conv2dStage)]
    others = [
        st for st in block.stages
        if not isinstance(st, Conv1dStage | Conv2dStage | DelayStage)
    ]
    if len(convs) != 1 or others:
        return None, "its block is not exactly one convolution (optionally delayed)"
    conv = convs[0]
    if getattr(conv, "groups", 1) != 1:
        return None, "the convolution is grouped (lanes need groups == 1)"
    if block.dst_offset != 0 or int(np.prod(conv.out_shape)) != population.n:
        return None, "the convolution does not cover the whole population"
    if block.src == population.id:
        return None, "the convolution reads the population itself"
    out_shape = tuple(int(d) for d in conv.out_shape)
    spatial = int(np.prod(out_shape[1:])) if len(out_shape) > 1 else 1
    return (out_shape[0], spatial, int(np.prod(conv.weight.shape[1:]))), None


def _population_workload(
    population: Population,
    blocks_by_dst: Mapping[tuple[str, str], list[Block]],
) -> int:
    """Gather cycles for one timestep of `population`, used to balance cores.

    A matrix block costs ``n_in * n_out`` (dense-scan). A conv or pool block costs
    ``n_out * (kernel_size + 1)``, as in `structure._memory_row_cycles` (the +1 is the
    registered-read drain cycle); ``kernel_size`` is ``prod(weight.shape[1:])`` for a
    conv and the kernel area for a pool. Identity and delay blocks cost nothing.
    Blocks are already split from fused pools, so nothing is counted twice.
    """
    total = 0
    for port in population.in_ports:
        for block in blocks_by_dst.get((population.id, port), []):
            for stage in block.stages:
                if isinstance(stage, MatrixStage):
                    total += stage.n_in * stage.n_out
                elif isinstance(stage, Conv1dStage | Conv2dStage):
                    kernel_size = int(np.prod(stage.weight.shape[1:]))
                    n_out = int(np.prod(stage.out_shape))
                    total += n_out * (kernel_size + 1)
                elif isinstance(stage, SumPool2dStage | AvgPool2dStage):
                    kernel_area = int(np.prod(stage.kernel_size))
                    n_out = int(np.prod(stage.out_shape))
                    total += n_out * (kernel_area + 1)
    return total


def _allocate_cores(
    graph: PopulationGraph,
    blocks_by_dst: Mapping[tuple[str, str], list[Block]],
    cores: int,
    overrides: Mapping[str, int] | None,
    pool_workload: Mapping[str, int] | None = None,
    lane_caps: Mapping[str, tuple[int, int]] | None = None,
) -> dict[str, int]:
    """Split the `--cores` budget across populations and promoted pools.

    Overrides (`--cores pop=N`) are taken out first. Every other participant gets one
    core, and the rest of the budget is split by `_population_workload` with the
    largest-remainder method. A base of one plus a proportional remainder keeps many
    small populations from eating a large one's share.

    ``pool_workload`` adds promoted pools as participants, after the populations.
    ``lane_caps`` caps a laned population's cores and redistributes the excess.
    """
    overrides = overrides or {}
    pool_workload = pool_workload or {}
    populations = [p for p in graph.populations if p.n > 0]
    real_ids = {p.id for p in populations} | set(pool_workload)
    unknown = sorted(set(overrides) - real_ids)
    if unknown:
        # A typo would otherwise silently fall back to the default allocation.
        raise NircastError(
            "unsupported-option",
            f"--cores override names unknown population(s) {unknown}; real "
            f"population(s): {sorted(real_ids)}",
        )
    result: dict[str, int] = {}
    remaining = cores
    shared: list[str] = []
    workload: dict[str, int] = {}

    def _take_override(pid: str) -> int:
        n = overrides[pid]
        if n < 1:
            raise NircastError(
                "unsupported-option",
                f"--cores override for {pid!r} must be at least 1; got {n}",
            )
        return n

    for population in populations:
        if population.id in overrides:
            n = _take_override(population.id)
            result[population.id] = n
            remaining -= n
        else:
            shared.append(population.id)
            workload[population.id] = _population_workload(population, blocks_by_dst)
    for pool_id, w in pool_workload.items():
        if pool_id in overrides:
            n = _take_override(pool_id)
            result[pool_id] = n
            remaining -= n
        else:
            shared.append(pool_id)
            workload[pool_id] = w
    if not shared:
        if remaining < 0:
            raise NircastError(
                "unsupported-option",
                f"per-population --cores overrides ({cores - remaining}) exceed the "
                f"total --cores budget ({cores})",
            )
        return result
    if remaining < len(shared):
        raise NircastError(
            "unsupported-option",
            f"--cores {cores} is not enough for {len(shared)} population(s) needing "
            f"at least one core each ({', '.join(shared)}); raise "
            f"--cores or give the smaller population(s) an explicit override",
        )
    if lane_caps:
        # A laned population is capped at `cap` cores (more buy nothing) and
        # weighed by its lane-adjusted workload; freed cores go to the others.
        for pid, (_cap, lane_work) in lane_caps.items():
            if pid in workload:
                workload[pid] = lane_work
        floors = {pid: 1 for pid in shared}
        active = list(shared)
        budget = remaining - len(shared)
        while budget > 0 and active:
            total = sum(workload[pid] for pid in active)
            raw = {
                pid: budget * (workload[pid] / total if total else 1 / len(active))
                for pid in active
            }
            grant = {pid: int(v) for pid, v in raw.items()}
            left = budget - sum(grant.values())
            for i, pid in enumerate(
                sorted(active, key=lambda q: raw[q] - grant[q], reverse=True)
            ):
                if i < left:
                    grant[pid] += 1
            capped = [
                pid for pid in active
                if pid in lane_caps and floors[pid] + grant[pid] >= lane_caps[pid][0]
            ]
            if not capped:
                for pid in active:
                    floors[pid] += grant[pid]
                break
            for pid in capped:
                budget -= lane_caps[pid][0] - floors[pid]
                floors[pid] = lane_caps[pid][0]
                active.remove(pid)
        result.update(floors)
        return result
    floors = {pid: 1 for pid in shared}
    extra = remaining - len(shared)
    if extra:
        total = sum(workload.values())
        if total:
            raw = {pid: extra * workload[pid] / total for pid in shared}
        else:
            raw = {pid: extra / len(shared) for pid in shared}
        extra_floor = {pid: int(v) for pid, v in raw.items()}
        remainder = extra - sum(extra_floor.values())
        order = sorted(
            shared, key=lambda pid: raw[pid] - extra_floor[pid], reverse=True
        )
        for i, pid in enumerate(order):
            if i < remainder:
                extra_floor[pid] += 1
        for pid, n in extra_floor.items():
            floors[pid] += n
    result.update(floors)
    return result


def _wire_indices(
    graph: PopulationGraph,
    block: Block,
    matrix: MatrixStage,
    *,
    generic_fixed: bool,
    block_frac_bits: int,
    config: CompileConfig,
    pool_n_by_id: Mapping[str, int] | None,
) -> list[int]:
    """Source indices for a block pinned to `wire`, one per destination row.

    The block must be an exact selection (one weight of 1.0 per row, no bias, only a
    matrix and optional delay) with an effective gain of exactly 1 after quantizing
    and shifting; otherwise `error[wire-not-identity]`. It then costs no weight memory
    and no gather cycles.
    """
    label = f"block {block.src!r} -> {block.dst!r}:{block.dst_port!r}"

    def refuse(why: str) -> NircastError:
        return NircastError(
            "wire-not-identity",
            f"{label} is pinned to 'wire' but {why}; pin 'dense-scan', 'csr-scan' or an "
            f"event strategy for it instead",
        )

    if any(not isinstance(s, (DelayStage, MatrixStage)) for s in block.stages):
        raise refuse("it carries more than a delay and a matrix")
    if matrix.bias is not None and np.any(matrix.bias != 0):
        raise refuse("it has a bias")
    one = _weight_literal(
        1.0, generic_fixed=generic_fixed, frac_bits=config.frac_bits, what="weight"
    )
    if one != 1 << block_frac_bits:
        raise refuse(
            f"its gain is {one} / 2**{block_frac_bits}, not exactly 1 (the source is not "
            f"in the destination's fixed-point scale)"
        )
    source_n = _vertex_n(graph, block.src, pool_n_by_id)
    head = block.stages[0] if block.stages else None
    indices: list[int] = []
    for local_row in range(matrix.n_out):
        lo, hi = int(matrix.indptr[local_row]), int(matrix.indptr[local_row + 1])
        live = [e for e in range(lo, hi) if float(matrix.data[e]) != 0]
        if len(live) != 1:
            raise refuse(f"row {local_row} has {len(live)} nonzero weights, not 1")
        entry = live[0]
        if float(matrix.data[entry]) != 1.0:
            raise refuse(f"row {local_row} has weight {float(matrix.data[entry])}, not 1")
        col = int(matrix.indices[entry])
        if matrix.delays is not None:
            index = int(matrix.delays[entry]) * source_n + block.src_offset + col
        else:
            index = _raw_index(head, block, source_n, col)
        indices.append(index)
    return indices


def _wired_fan_in(
    graph: PopulationGraph,
    blocks_by_dst: Mapping[tuple[str, str], list[Block]],
    dst_vertex: str,
    dst_port: str,
    row_start: int,
    row_count: int,
    pool_n_by_id: Mapping[str, int] | None = None,
    *,
    wire_ctx: tuple[
        Mapping[str, PrimitiveDef], Mapping[str, bool], CompileConfig,
        Mapping[int, str], Mapping[int, bool] | None,
    ] | None = None,
) -> tuple[FanIn, ...]:
    """Cores mode: identity and delay-only contributions to one port, as `FanIn`s.

    Covers `row_count` rows from population row ``row_start``. Weighted blocks are
    skipped (the weight-memory builders handle them) unless pinned to `wire`.
    """
    groups: list[list[FanInGroup]] = [[] for _ in range(row_count)]
    for block in blocks_by_dst.get((dst_vertex, dst_port), []):
        if any(
            isinstance(
                s,
                (
                    MatrixStage, Conv1dStage, Conv2dStage, SumPool2dStage,
                    AvgPool2dStage,
                ),
            )
            for s in block.stages
        ):
            # Weighted blocks belong to `_weight_memories`/`_conv_weight_memories`.
            matrix = next((s for s in block.stages if isinstance(s, MatrixStage)), None)
            if (
                wire_ctx is not None
                and matrix is not None
                and _traversal_choice(wire_ctx[2], block, wire_ctx[3][id(block)]) == "wire"
            ):
                # An exact-selection matrix pinned `wire` is a wire after all.
                population_ast, native, config, _keys, src_scale_f = wire_ctx
                _, generic_fixed = _port_dtype(
                    graph, population_ast, native, dst_vertex, dst_port
                )
                indices = _wire_indices(
                    graph, block, matrix, generic_fixed=generic_fixed,
                    block_frac_bits=_block_shift(
                        block, matrix, config, generic_fixed, src_scale_f
                    ),
                    config=config, pool_n_by_id=pool_n_by_id,
                )
                for local_row, index in enumerate(indices):
                    dst_index = block.dst_offset + local_row
                    if row_start <= dst_index < row_start + row_count:
                        groups[dst_index - row_start].append(
                            FanInGroup((FanInTerm(block.src, index, 1),))
                        )
            continue
        head = block.stages[0] if block.stages else None
        source_n = _vertex_n(graph, block.src, pool_n_by_id)
        for i in range(block.n_out):
            dst_index = block.dst_offset + i
            if not (row_start <= dst_index < row_start + row_count):
                continue
            core_row = dst_index - row_start
            src_local = block.src_offset + i
            delay = int(head.delay[src_local]) if isinstance(head, DelayStage) else 0
            index = delay * source_n + src_local
            groups[core_row].append(FanInGroup((FanInTerm(block.src, index, 1),)))
    return tuple(FanIn(tuple(groups[i])) for i in range(row_count))


_TRAVERSAL_CANDIDATES = (
    "dense-scan", "csr-scan", "event-driven", "event-wide", "wire",
)


def _block_keys(graph: PopulationGraph) -> dict[int, str]:
    """Every block's ``f"b{index}"`` name, numbered as in the Python target, so a
    ``--pin b3=...`` names the same block on both targets."""
    return {id(block): f"b{i}" for i, block in enumerate(graph.blocks)}


def _traversal_choice(config: CompileConfig, block: Block, key: str) -> str:
    """A block's weight traversal from `--pin` (`CompileConfig.strategy_overrides`).

    Looks up the block key, then the endpoint spelling, then ``'*'``. Without a pin
    the answer is ``"dense-scan"``; there is no density heuristic.
    """
    overrides = config.strategy_overrides
    endpoint = f"{block.src}:{block.src_port}->{block.dst}:{block.dst_port}"
    for name in (key, endpoint):
        if name in overrides:
            value = overrides[name]
            if value not in _TRAVERSAL_CANDIDATES:
                raise NircastError(
                    "unknown-strategy",
                    f"strategy {value!r} is not one of {list(_TRAVERSAL_CANDIDATES)}",
                )
            return value
    wildcard = overrides.get("*")
    return wildcard if wildcard in _TRAVERSAL_CANDIDATES else "dense-scan"


def _input_boundary_is_binary(
    graph: PopulationGraph,
    population_ast: Mapping[str, PrimitiveDef],
    native: Mapping[str, bool],
    config: CompileConfig,
    name: str,
) -> bool:
    """Whether ``name`` is an input boundary whose declared range is provably
    ``{0, 1}``, the only kind of boundary an event-driven block may read."""
    for boundary in graph.boundaries:
        if boundary.name != name or boundary.kind != "input":
            continue
        if boundary.dtype is None or boundary.range is None:
            return False
        _, generic_fixed = _port_dtype(
            graph, population_ast, native, boundary.name, boundary.port
        )
        frac_bits = config.frac_bits if generic_fixed else 0
        lo, hi = boundary.range
        clip = (
            (_quantize(float(lo), frac_bits), _quantize(float(hi), frac_bits))
            if generic_fixed
            else (
                _scalar_literal(lo, boundary.dtype),
                _scalar_literal(hi, boundary.dtype),
            )
        )
        return boundary_is_binary(clip, frac_bits)
    return False


def _source_is_event(
    population_ast: Mapping[str, PrimitiveDef], block: Block
) -> bool:
    """Whether the block's source port is event-classified.

    Event-driven traversal needs a binary source so a spike needs no multiplier. A
    boundary has no AST and returns `False`; see `_input_boundary_is_binary`.
    """
    ast = population_ast.get(block.src)
    if ast is None:
        return False
    return classify_ports(ast).get(block.src_port) is Sparsity.EVENT


def _population_is_event(population: Population, ast: PrimitiveDef) -> bool:
    """Whether the population's output and history narrow to one bit.

    The first output port must be event-classified and provably emit exactly 1.0 on
    every fire (`is_binary_spike`); an event port that passes another value (such as
    the membrane potential) raises `error[event-port-not-binary-spike]`. Both the
    neuron plans and `history_for_population` use this, so the output and history
    registers agree.
    """
    port = population.out_ports[0]
    if classify_ports(ast).get(port) is not Sparsity.EVENT:
        return False
    if is_binary_spike(ast, port):
        return True
    raise NircastError(
        "event-port-not-binary-spike",
        f"population {population.id!r}'s output port {port!r} is event-classified "
        f"(transmits only when fired) but its fired-branch value does "
        f"not fold to the constant 1 -- the Verilog target's one-bit history and "
        f"add-if-set realization requires a quantized fired "
        f"value of exactly `1 << frac_bits`, not an arbitrary value-passing spike",
    )


def _matrix_bias_row(
    matrix: MatrixStage,
    block: Block,
    row_start: int,
    row_count: int,
    *,
    generic_fixed: bool,
    config: CompileConfig,
) -> tuple[Literal, ...] | None:
    """The block's bias per core-local row, or `None` if all zero."""
    if matrix.bias is None or not np.any(matrix.bias != 0):
        return None
    values = []
    any_nonzero = False
    for core_row in range(row_count):
        local_row = row_start + core_row - block.dst_offset
        value = float(matrix.bias[local_row]) if 0 <= local_row < matrix.n_out else 0.0
        any_nonzero = any_nonzero or value != 0
        values.append(
            _weight_literal(
                value, generic_fixed=generic_fixed, frac_bits=config.frac_bits,
                what="bias",
            )
        )
    return tuple(values) if any_nonzero else None


def _weight_memories(
    graph: PopulationGraph,
    population_ast: Mapping[str, PrimitiveDef],
    native: Mapping[str, bool],
    config: CompileConfig,
    blocks_by_dst: Mapping[tuple[str, str], list[Block]],
    block_keys: Mapping[int, str],
    dst_vertex: str,
    dst_port: str,
    row_start: int,
    row_count: int,
    pool_n_by_id: Mapping[str, int] | None = None,
    src_scale_f: Mapping[int, bool] | None = None,
    align_event_windows: bool = False,
) -> tuple[WeightMemory | CSRWeightMemory | EventWeightMemory, ...]:
    """Cores mode: one weight memory per matrix block feeding one port.

    Covers `row_count` rows from population row ``row_start``. The memory type
    follows `_traversal_choice`. All three collect the block's entries per row in
    ``(column, delay)`` order; event-driven then transposes them to per-column
    fan-out lists. Event-driven refuses a build without `--profile`
    (`error[missing-profile]`) and a non-binary source
    (`error[event-driven-requires-binary-source]`).
    """
    _, generic_fixed = _port_dtype(graph, population_ast, native, dst_vertex, dst_port)
    memories: list[WeightMemory | CSRWeightMemory | EventWeightMemory] = []
    for block in blocks_by_dst.get((dst_vertex, dst_port), []):
        matrix = next((s for s in block.stages if isinstance(s, MatrixStage)), None)
        if matrix is None:
            continue
        source_n = _vertex_n(graph, block.src, pool_n_by_id)
        head = block.stages[0] if block.stages else None
        block_frac_bits = _block_shift(
            block, matrix, config, generic_fixed, src_scale_f
        )
        choice = _traversal_choice(config, block, block_keys[id(block)])
        if choice == "wire":
            continue  # `_wired_fan_in` realizes (and validates) it

        row_entries: dict[int, list[tuple[int, float]]] = {}
        max_index = -1
        matched_any_row = False
        for local_row in range(matrix.n_out):
            dst_index = block.dst_offset + local_row
            if not (row_start <= dst_index < row_start + row_count):
                continue
            matched_any_row = True
            core_row = dst_index - row_start
            row_list: list[tuple[int, float]] = []
            for entry in range(
                int(matrix.indptr[local_row]), int(matrix.indptr[local_row + 1])
            ):
                col = int(matrix.indices[entry])
                if matrix.delays is not None:
                    delay = int(matrix.delays[entry])
                    index = delay * source_n + block.src_offset + col
                else:
                    index = _raw_index(head, block, source_n, col)
                max_index = max(max_index, index)
                weight = float(matrix.data[entry])
                if weight != 0:
                    row_list.append((index, weight))
            row_entries[core_row] = row_list
        if not matched_any_row:
            continue
        source_width = max_index + 1 if max_index >= 0 else source_n
        bias_row = _matrix_bias_row(
            matrix, block, row_start, row_count,
            generic_fixed=generic_fixed, config=config,
        )

        if choice in ("event-driven", "event-wide"):
            if config.profile is None:
                raise NircastError(
                    "missing-profile",
                    f"block {block.src!r} -> {block.dst!r}:{block.dst_port!r} is "
                    f"pinned to event-driven traversal, which requires a firing-rate "
                    f"estimate from --profile <activity_log.npz> — no --profile was "
                    f"given",
                )
            if not _source_is_event(population_ast, block) and not (
                _input_boundary_is_binary(
                    graph, population_ast, native, config, block.src
                )
            ):
                raise NircastError(
                    "event-driven-requires-binary-source",
                    f"block {block.src!r}:{block.src_port!r} -> {block.dst!r}:"
                    f"{block.dst_port!r} is pinned to event-driven traversal, but "
                    f"its source port is not a binary (event-classified) "
                    f"port — pin 'dense-scan' or 'csr-scan' for this block instead",
                )
            by_col: dict[int, list[tuple[int, float]]] = {}
            for core_row, row in row_entries.items():
                for idx, w in row:
                    by_col.setdefault(idx, []).append((core_row, w))
            # Store only columns from the first one with a fan-out (a self-loop's
            # depth-0 half is never read), shifted by ``col_offset``.
            col_lo = min(by_col) if by_col else 0
            if align_event_windows:
                # With event lists, align to whole history slots so every list maps
                # entry to column with one constant offset.
                col_lo -= col_lo % source_n
                source_width = -(-source_width // source_n) * source_n
            entries = tuple(
                tuple(
                    (
                        core_row,
                        _weight_literal(
                            w, generic_fixed=generic_fixed,
                            frac_bits=config.frac_bits, what="weight",
                        ),
                    )
                    for core_row, w in by_col.get(col, [])
                )
                for col in range(col_lo, source_width)
            )
            memories.append(EventWeightMemory(
                source=block.src, source_width=source_width - col_lo,
                frac_bits=block_frac_bits, entries=entries, bias=bias_row,
                col_offset=col_lo,
                dispatch="wide" if choice == "event-wide" else "list",
            ))
            continue

        if choice == "csr-scan":
            entries = tuple(
                tuple(
                    (
                        idx,
                        _weight_literal(
                            w, generic_fixed=generic_fixed,
                            frac_bits=config.frac_bits, what="weight",
                        ),
                    )
                    for idx, w in row_entries.get(core_row, [])
                )
                for core_row in range(row_count)
            )
            if bias_row is not None and not any(entries):
                # No nonzero weight on this core but a bias: an empty CSR block gets
                # no gather step (`emit._gather_schedule`), and the step's finalize
                # adds the bias, so it would be lost. One zero-weight entry on row 0
                # gives the block a step; other rows stay empty and every row still
                # adds its bias. The pad index is one this block already reads (its
                # first entry, else column 0), so no new history depth is referenced.
                if matrix.nnz:
                    first = 0
                    col = int(matrix.indices[first])
                    pad_index = (
                        int(matrix.delays[first]) * source_n + block.src_offset + col
                        if matrix.delays is not None
                        else _raw_index(head, block, source_n, col)
                    )
                else:
                    pad_index = _raw_index(head, block, source_n, 0)
                source_width = max(source_width, pad_index + 1)
                zero = _weight_literal(
                    0.0, generic_fixed=generic_fixed, frac_bits=config.frac_bits,
                    what="weight",
                )
                entries = ((( pad_index, zero),), *entries[1:])
            memories.append(CSRWeightMemory(
                source=block.src, source_width=source_width,
                frac_bits=block_frac_bits, entries=entries, bias=bias_row,
            ))
            continue

        zero_literal = _weight_literal(
            0.0, generic_fixed=generic_fixed, frac_bits=config.frac_bits, what="weight"
        )
        by_index: dict[int, dict[int, float]] = {
            core_row: dict(row) for core_row, row in row_entries.items()
        }
        weights_rows = tuple(
            tuple(
                _weight_literal(
                    by_index.get(core_row, {}).get(idx, 0.0),
                    generic_fixed=generic_fixed, frac_bits=config.frac_bits,
                    what="weight",
                )
                if core_row in by_index and idx in by_index[core_row]
                else zero_literal
                for idx in range(source_width)
            )
            for core_row in range(row_count)
        )
        memories.append(WeightMemory(
            source=block.src, source_width=source_width, frac_bits=block_frac_bits,
            weights=weights_rows, bias=bias_row,
        ))
    return tuple(memories)


def _uniform_block_delay(head: Stage | None, block: Block, source_n: int) -> int:
    """The uniform delay of a `DelayStage` heading this block, or 0 if none.

    The conv address generator is pure arithmetic, so a delay that varies across the
    source is refused (`error[non-uniform-conv-delay]`).
    """
    if not isinstance(head, DelayStage):
        return 0
    span = head.delay[block.src_offset : block.src_offset + source_n]
    if span.size and not bool(np.all(span == span[0])):
        raise NircastError(
            "non-uniform-conv-delay",
            f"block {block.src!r} -> {block.dst!r} feeds a conv/pool stage through a "
            "Delay whose own depth varies across the source population; the "
            "arithmetic address generator has no stored-table fallback for this",
        )
    return int(span[0]) if span.size else 0


def _conv_weight_memories(
    graph: PopulationGraph,
    population_ast: Mapping[str, PrimitiveDef],
    native: Mapping[str, bool],
    config: CompileConfig,
    blocks_by_dst: Mapping[tuple[str, str], list[Block]],
    dst_vertex: str,
    dst_port: str,
    row_start: int,
    row_count: int,
    pool_n_by_id: Mapping[str, int] | None = None,
    src_scale_f: Mapping[int, bool] | None = None,
) -> tuple[ConvWeightMemory, ...]:
    """Cores mode: one `ConvWeightMemory` per bare conv or pool block feeding a port.

    Covers `row_count` rows from population row ``row_start``. Fused pools are
    already split out, and blocks with a matrix belong to `_weight_memories`. Only
    the geometry, the kernel slice for this row range, the per-row bias and the
    uniform delay are built; tap addresses are computed in the RTL (see
    `plan.ConvWeightMemory`).
    """
    _, generic_fixed = _port_dtype(graph, population_ast, native, dst_vertex, dst_port)
    memories: list[ConvWeightMemory] = []
    for block in blocks_by_dst.get((dst_vertex, dst_port), []):
        conv = next(
            (s for s in block.stages if isinstance(s, (Conv1dStage, Conv2dStage))), None
        )
        pool = next(
            (
                s for s in block.stages
                if isinstance(s, (SumPool2dStage, AvgPool2dStage))
            ),
            None,
        )
        if conv is None and pool is None:
            continue
        if any(isinstance(s, MatrixStage) for s in block.stages):
            # Handled by `_weight_memories`.
            continue
        head = block.stages[0] if block.stages else None
        # A pool is a plain sum with unit gain, so only a conv has a shift. Weights
        # and biases are quantized at the destination's scale (`quant_bits`); the
        # shift after the accumulate depends on the source (`block_frac_bits`).
        quant_bits = config.frac_bits if generic_fixed else 0
        block_frac_bits = (
            _block_shift(block, conv, config, generic_fixed, src_scale_f)
            if conv is not None else 0
        )

        if conv is not None:
            out_shape = conv.out_shape
            in_shape = conv.in_shape
            kernel_shape = tuple(int(k) for k in conv.weight.shape[2:])
            stride, padding, dilation, groups = (
                conv.stride, conv.padding, conv.dilation, conv.groups,
            )
        else:
            assert pool is not None  # narrowed above; mypy can't see it here
            out_shape = pool.out_shape
            in_shape = pool.in_shape
            kernel_shape = pool.kernel_size
            stride, padding = pool.stride, pool.padding
            # Pooling is a depthwise conv with unit gain.
            dilation, groups = (1,) * len(kernel_shape), in_shape[0]

        out_n = int(np.prod(out_shape))
        # The core rows this block covers. `mem_row_start` is negative when the
        # block starts after the core's row 0; the RTL bounds-checks such rows.
        mem_row_start = row_start - block.dst_offset
        block_lo = max(0, -mem_row_start)
        block_hi = min(row_count, out_n - mem_row_start)
        if block_lo >= block_hi:
            continue

        in_n = int(np.prod(in_shape))
        delay_offset = _uniform_block_delay(head, block, in_n)
        source_width = (delay_offset + 1) * in_n

        bias = None
        if conv is not None and conv.bias is not None:
            bias_values: dict[int, float] = {}
            for core_row in range(block_lo, block_hi):
                oc = _unravel(mem_row_start + core_row, out_shape)[0]
                v = float(conv.bias[oc])
                if v != 0:
                    bias_values[core_row] = v
            if bias_values:
                bias = tuple(
                    _weight_literal(
                        bias_values.get(r, 0.0), generic_fixed=generic_fixed,
                        frac_bits=quant_bits, what="bias",
                    )
                    for r in range(row_count)
                )

        kernel: tuple[Literal, ...] = ()
        if conv is not None:
            per_group_in = in_shape[0] // groups
            per_group_out = out_shape[0] // groups
            spatial = int(np.prod(out_shape[1:]))
            oc_lo = max(0, mem_row_start) // spatial
            # The highest output channel this row range touches, inclusive.
            oc_hi = (min(out_n, mem_row_start + row_count) - 1) // spatial
            values: list[Literal] = []
            for oc in range(oc_lo, oc_hi + 1):
                group = oc // per_group_out
                for ic_local in range(per_group_in):
                    ic = group * per_group_in + ic_local
                    for k in np.ndindex(*kernel_shape):
                        values.append(_weight_literal(
                            float(conv.weight[(oc, ic_local, *k)]),
                            generic_fixed=generic_fixed, frac_bits=quant_bits,
                            what="weight",
                        ))
            kernel = tuple(values)

        memories.append(ConvWeightMemory(
            source=block.src, source_width=source_width, frac_bits=block_frac_bits,
            row_start=mem_row_start, row_count=row_count,
            in_shape=in_shape, out_shape=out_shape, kernel_shape=kernel_shape,
            stride=stride, padding=padding, dilation=dilation, groups=groups,
            delay_offset=delay_offset, kernel=kernel, bias=bias,
            average=isinstance(pool, AvgPool2dStage),
        ))
    return tuple(memories)


def _split_fused_pool_blocks(
    graph: PopulationGraph,
    blocks_by_dst: Mapping[tuple[str, str], list[Block]],
    range_report: RangeReport,
    population_ast: Mapping[str, PrimitiveDef],
    native: Mapping[str, bool],
    config: CompileConfig,
    block_keys: Mapping[int, str],
) -> tuple[
    dict[tuple[str, str], list[Block]], list[PoolPlan], dict[str, int], dict[int, str],
]:
    """Split every block that chains a pool into a matrix or conv into two blocks.

    The pool block writes a new promoted-pool vertex once, instead of recomputing each
    window per consuming tap, and the remainder block reads that vertex like any
    other source. A bare pool block (nothing after the pool) is left alone.

    Returns the split `blocks_by_dst` (with a ``(pool_id, "output")`` entry for each
    pool block), spatial-shaped `PoolPlan`s (`_cores_pool_plans` rechunks them for
    cores mode), the pool workloads for `_allocate_cores` (``n * (kernel_area + 1)``,
    as in `_population_workload`), and ``block_keys`` extended so each remainder
    block keeps its original block's `--pin` key.
    """
    new_block_keys: dict[int, str] = dict(block_keys)
    fused: list[tuple[Block, int]] = []
    for block in graph.blocks:
        stages = block.stages
        pool_index = next(
            (
                i for i, s in enumerate(stages)
                if isinstance(s, (SumPool2dStage, AvgPool2dStage))
            ),
            None,
        )
        if pool_index is None or pool_index == len(stages) - 1:
            continue  # no pool at all, or already bare (nothing follows it)
        fused.append((block, pool_index))

    result = {key: list(blocks) for key, blocks in blocks_by_dst.items()}
    pool_plans: list[PoolPlan] = []
    pool_workload: dict[str, int] = {}
    for order, (block, pool_index) in enumerate(fused):
        pool = block.stages[pool_index]
        assert isinstance(pool, (SumPool2dStage, AvgPool2dStage))
        head = block.stages[0] if block.stages else None
        # Deterministic (`graph.blocks` is totally ordered) and collision-free:
        # `~` never appears in a population id or boundary name.
        pool_id = f"{block.src}~pool{order}"
        pool_n = int(np.prod(pool.out_shape))
        pool_workload[pool_id] = pool_n * (int(np.prod(pool.kernel_size)) + 1)

        pool_block = replace(
            block, dst=pool_id, dst_port="output", dst_offset=0,
            stages=block.stages[: pool_index + 1], n_out=pool_n,
        )
        remainder_block = replace(
            block, src=pool_id, src_port="output", src_offset=0,
            stages=block.stages[pool_index + 1 :], n_in=pool_n,
        )
        key = (block.dst, block.dst_port)
        result[key] = [remainder_block if b is block else b for b in result[key]]
        # The remainder is a new object; it keeps the original block's key.
        new_block_keys[id(remainder_block)] = block_keys[id(block)]
        # Cores mode finds the pool block through this entry.
        result[(pool_id, "output")] = [pool_block]

        source_n_val = _vertex_n(graph, block.src)
        groups = _pool_only_block_groups(pool_block, pool, head, source_n_val)
        fan_in = tuple(FanIn((group,)) for group in groups)

        n_in = int(np.prod(pool.in_shape))
        sl = slice(block.src_offset, block.src_offset + n_in)
        # `range_report.outputs` covers populations only, not input boundaries.
        if block.src in graph.by_boundary:
            full_interval = boundary_source_bound(graph.by_boundary[block.src])
        else:
            full_interval = range_report.outputs[block.src][block.src_port]
        source_interval = Interval(full_interval.lo[sl], full_interval.hi[sl])
        pool_interval = matrix_bound(spatial_matrix(pool), source_interval)
        _, generic_fixed = _port_dtype(
            graph, population_ast, native, block.src, block.src_port
        )
        frac_bits = config.frac_bits if generic_fixed else 0
        pool_word = word_length(
            pool_interval, frac_bits=frac_bits, max_width=config.max_width,
        )

        dst_population = graph.by_id.get(block.dst)
        if dst_population is None:
            raise NircastError(
                "internal",
                f"block {block.src!r} -> {block.dst!r}:{block.dst_port!r} fuses a "
                f"pool directly into an output boundary; splitting out the pool has no "
                f"minted level to give the pool in that shape (untested by every "
                f"corpus fixture today, unlike the population-downstream case)",
            )

        pool_plans.append(
            PoolPlan(
                id=pool_id, population=pool_id, level=dst_population.level, n=pool_n,
                width=max(pool_word.w, 1), signed=pool_word.signed, fan_in=fan_in,
            )
        )
    return result, pool_plans, pool_workload, new_block_keys


def _cores_pool_plans(
    graph: PopulationGraph,
    population_ast: Mapping[str, PrimitiveDef],
    native: Mapping[str, bool],
    config: CompileConfig,
    split_blocks_by_dst: Mapping[tuple[str, str], list[Block]],
    pool_specs: Sequence[PoolPlan],
    allocation: Mapping[str, int],
) -> list[PoolPlan]:
    """Cores mode: one `PoolPlan` per `--cores` chunk of each promoted pool.

    Reuses the geometry from ``pool_specs``; each chunk's `weight_memory` comes from
    `_conv_weight_memories` on the split blocks.
    """
    plans: list[PoolPlan] = []
    for spec in pool_specs:
        n_cores = allocation.get(spec.id, 0)
        if n_cores == 0:
            continue
        for chunk_index, (start, count) in enumerate(_chunks(spec.n, n_cores)):
            memories = _conv_weight_memories(
                graph, population_ast, native, config, split_blocks_by_dst,
                spec.id, "output", start, count,
            )
            plans.append(
                PoolPlan(
                    id=f"{spec.id}#core{chunk_index}", population=spec.id,
                    level=spec.level, n=count, width=spec.width, signed=spec.signed,
                    start=start, weight_memory=memories,
                )
            )
    return plans


def _exact_fire_first_prepass(plan: VerilogPlan) -> VerilogPlan:
    """Clear `CorePlan.output_first_split` for fire-first populations that never read
    themselves undelayed through a nonzero weight (for `fire_first_prepass=undelayed`).

    Decided per population, since sibling cores must agree.
    """
    split = [c for c in plan.cores if core_needs_output_first_split(c)]
    if not split:
        return plan
    by_pop: dict[str, list[CorePlan]] = {}
    for core in split:
        by_pop.setdefault(core.population, []).append(core)
    counts = source_n(plan)
    skipped = {
        pid for pid, cores in by_pop.items()
        if not any(core_has_undelayed_self_read(c, counts[pid]) for c in cores)
    }
    cores = tuple(
        replace(c, output_first_split=False) if c.population in skipped else c
        for c in plan.cores
    )
    return replace(plan, cores=cores)


def _note_spiking_history(plan: VerilogPlan) -> None:
    """With `spiking_history=memory`, warn for each event population that keeps its
    flat bus because an event block reads it. `auto` chooses silently."""
    if plan.spiking_history != "memory":
        return
    referenced = referenced_sources(plan)
    pinned = plan.config.strategy_overrides
    for pid, reader in sorted(spiking_history_bus_readers(plan).items()):
        if pid not in referenced or pinned.get(pid) == "shift-register":
            continue
        emit(
            "spiking-history-needs-bus",
            f"population {pid!r} is read by event block {reader!r}, which needs its "
            f"flat history bus (or its event lists); it keeps 'shift-register'",
            severity=Severity.WARNING,
        )


def lower(
    graph: PopulationGraph,
    config: CompileConfig | None = None,
    *,
    source: Path | None = None,
    arch: str = "spatial",
    cores: int | None = None,
    core_overrides: Mapping[str, int] | None = None,
    overlap: bool = False,
    event_lists: bool = False,
    event_columns: int = 1,
    event_pipeline: bool = False,
    event_pipeline_deep: bool = False,
    conv_lanes: int = 1,
    input_word: int = 0,
    spiking_history: str = "shift-register",
    fire_first_prepass: str = "always",
) -> VerilogPlan:
    """Lower `graph` to a `VerilogPlan` for ``arch="spatial"`` or ``arch="cores"``.

    The keyword options mirror the target options (see `VerilogPlan` for each):
    ``cores``/``core_overrides`` are the `--cores` budget and per-population pins;
    ``overlap``, ``event_lists``, ``event_columns``, ``event_pipeline``,
    ``event_pipeline_deep``, ``conv_lanes``, ``input_word``, ``spiking_history`` and
    ``fire_first_prepass`` select the cores-mode realizations. Every option except
    the defaults is refused for a spatial build, and dependent options are refused
    without what they extend (for example ``event_pipeline`` without
    ``event_lists``).
    """
    from nircast import __version__

    config = config or CompileConfig(target="verilog", domain="fixed")
    _check_options(config)
    if arch not in ("spatial", "cores"):
        raise NircastError(
            "unsupported-option", f"arch must be 'spatial' or 'cores'; got {arch!r}"
        )
    if event_lists and arch != "cores":
        raise NircastError(
            "event-lists-need-cores",
            "producer-written event lists (event_lists=on) are an "
            "arch='cores' axis; a spatial build has no event engine",
        )
    if conv_lanes < 0:
        raise NircastError(
            "unsupported-option", f"conv_lanes must be a positive integer or 0 (all); got {conv_lanes!r}"
        )
    if conv_lanes != 1 and arch != "cores":
        raise NircastError(
            "unsupported-option",
            "conv output-channel lanes (conv_lanes) are arch='cores' only",
        )
    if event_columns not in (1, 2):
        raise NircastError(
            "unsupported-option", f"event_columns must be 1 or 2; got {event_columns!r}"
        )
    if event_columns == 2 and not event_lists:
        raise NircastError(
            "event-columns-need-lists",
            "two active columns per cycle (event_columns=2) walk the producer-written "
            "event lists; compile with event_lists=on",
        )
    if input_word < 0:
        raise NircastError(
            "unsupported-option", f"input_word must be >= 0 (0 = off); got {input_word!r}"
        )
    if input_word and arch != "cores":
        raise NircastError(
            "input-word-needs-cores",
            "the double-buffered word input (input_word=W) is an arch='cores' axis",
        )
    if spiking_history not in SPIKING_HISTORY_MODES:
        raise NircastError(
            "unsupported-option",
            f"spiking_history must be one of {list(SPIKING_HISTORY_MODES)}; got "
            f"{spiking_history!r}",
        )
    if spiking_history != "shift-register" and arch != "cores":
        raise NircastError(
            "spiking-history-needs-cores",
            "banked spiking history (spiking_history=memory/auto) is an arch='cores' "
            "axis; a spatial build has no memory realization",
        )
    if fire_first_prepass not in FIRE_FIRST_PREPASS_MODES:
        raise NircastError(
            "unsupported-option",
            f"fire_first_prepass must be one of {list(FIRE_FIRST_PREPASS_MODES)}; got "
            f"{fire_first_prepass!r}",
        )
    if fire_first_prepass != "always" and arch != "cores":
        raise NircastError(
            "fire-first-prepass-needs-cores",
            "the exact fire-first pre-pass (fire_first_prepass=undelayed) is an "
            "arch='cores' axis; a spatial build has no pre-pass",
        )
    if event_pipeline and not event_lists:
        raise NircastError(
            "event-pipeline-needs-lists",
            "the event walker register (event_pipeline=on) pipelines the list walker's "
            "ROM address; compile with event_lists=on",
        )
    if event_pipeline_deep and not event_pipeline:
        raise NircastError(
            "event-pipeline-deep-needs-pipeline",
            "the event-path Fmax bundle (event_pipeline=deep) extends the walker "
            "register; pass event_pipeline=True with it",
        )
    if arch == "cores" and (cores is None or cores < 1):
        raise NircastError(
            "unsupported-option",
            f"arch='cores' needs a core budget of at least 1; got {cores!r}",
        )

    # A per-neuron compile-time subexpression the target cannot build (`1/tau`,
    # `exp(-1/tau)`) is evaluated per neuron here and read back as a parameter, before
    # the capability check that would otherwise refuse it. Anything the target can
    # already build is left alone, so designs that compiled before are unchanged.
    graph = hoist_graph(graph, supported=VERILOG_CAPABILITIES.ops)
    specialized = {p.id: p.specialized for p in graph.populations}
    populations_by_id = {p.id: p for p in graph.populations}
    check_capabilities(
        graph, VERILOG_CAPABILITIES, target_name="verilog", asts=specialized
    )
    if arch == "cores":
        # A fused pool block is split into a pool vertex at its destination's
        # level, so it must feed a population; one feeding an output boundary
        # directly is refused.
        for block in graph.blocks:
            has_conv = any(
                isinstance(s, (Conv1dStage, Conv2dStage)) for s in block.stages
            )
            has_pool = any(
                isinstance(s, (SumPool2dStage, AvgPool2dStage)) for s in block.stages
            )
            if has_pool and has_conv and block.dst in graph.by_boundary:
                raise NircastError(
                    "unsupported-stage-for-arch",
                    f"arch='cores' does not support a fused Pool2dStage -> "
                    f"Conv1dStage/Conv2dStage block feeding an output boundary "
                    f"directly yet (block {block.src!r} -> {block.dst!r}:"
                    f"{block.dst_port!r}); only a population downstream of the fused "
                    f"block is supported; compile with arch='spatial' for a network "
                    f"needing this",
                )
            has_matrix = any(isinstance(s, MatrixStage) for s in block.stages)
            if has_pool and has_matrix and block.dst in graph.by_boundary:
                raise NircastError(
                    "unsupported-stage-for-arch",
                    f"arch='cores' does not support a fused Pool2dStage -> "
                    f"MatrixStage block feeding an output boundary directly yet "
                    f"(block {block.src!r} -> {block.dst!r}:{block.dst_port!r}) — "
                    f"only a population downstream of the fused block is supported; "
                    f"compile with arch='spatial' for a network needing this",
                )
    range_report = _check_domain(graph, config, specialized)

    probe_targets = _resolve_probes(graph, config.probes, specialized)

    # Peephole and dead-state elimination per population, in the Python target's
    # order. Always run: hardware has no debug build, and area is always worth saving.
    population_ast: dict[str, PrimitiveDef] = {}
    for population in graph.populations:
        ast = peephole(population.specialized)
        state_names = {decl.name for decl in ast.state}
        keep = frozenset(probe_targets.get(population.id, frozenset()) & state_names)
        ast, _dropped = eliminate_dead_state(ast, keep=keep)
        population_ast[population.id] = ast

    native = {pid: is_native_integer(ast) for pid, ast in population_ast.items()}
    for block in graph.blocks:
        check_unweighted_scale_f_into_int(
            block, frac_bits=config.frac_bits,
            src_scale_f=_port_dtype(
                graph, population_ast, native, block.src, block.src_port
            )[1],
            dst_generic_fixed=_port_dtype(
                graph, population_ast, native, block.dst, block.dst_port
            )[1],
            dst_is_population=block.dst in population_ast,
        )

    blocks_by_dst: dict[tuple[str, str], list[Block]] = {}
    for block in graph.blocks:
        blocks_by_dst.setdefault((block.dst, block.dst_port), []).append(block)
    block_keys = _block_keys(graph)

    # Split fused pools into their own vertices, for both `arch` values; everything
    # below reads `split_blocks_by_dst`.
    split_blocks_by_dst, pool_plans, pool_workload, block_keys = (
        _split_fused_pool_blocks(
            graph, blocks_by_dst, range_report, population_ast, native, config,
            block_keys,
        )
    )
    pool_n_by_id = {pool.id: pool.n for pool in pool_plans}
    src_scale_f = _block_src_scale_f(graph, population_ast, native, split_blocks_by_dst)

    # Rows of a fused block share pool windows, and rebuilding the same pool
    # expression per row made large networks lower very slowly. Cache by the
    # window's raw taps (always leaf terms) plus `(average, kernel_area)`.
    pool_expr_cache: dict[
        tuple[tuple[tuple[str, int], ...], bool, int],
        tuple[PrimitiveDef, tuple[FanInTerm, ...]],
    ] = {}

    def _cached_pool_expr_term(
        weight: Literal, taps: tuple[FanInTerm, ...], *,
        average: bool, kernel_area: int,
    ) -> FanInTerm:
        key = (tuple((t.source, t.index) for t in taps), average, kernel_area)
        cached = pool_expr_cache.get(key)
        if cached is None:
            term = _pool_expr_term(
                weight, taps, average=average, kernel_area=kernel_area
            )
            assert term.expr is not None
            pool_expr_cache[key] = (term.expr, term.expr_taps)
            return term
        ast, cached_taps = cached
        return FanInTerm("", 0, weight, expr=ast, expr_taps=cached_taps)

    def gather(dst_vertex: str, dst_port: str, dst_n: int) -> tuple[FanIn, ...]:
        """Spatial fan-in for each destination element: one `FanInGroup` per block,
        so each block is truncated on its own (see `plan.FanInGroup`)."""
        _, generic_fixed = _port_dtype(
            graph, population_ast, native, dst_vertex, dst_port
        )
        groups: list[list[FanInGroup]] = [[] for _ in range(dst_n)]
        for block in split_blocks_by_dst.get((dst_vertex, dst_port), []):
            # `block.src` may be a promoted-pool id, which `graph` does not know.
            source_n = (
                pool_n_by_id[block.src] if block.src in pool_n_by_id
                else _vertex_n(graph, block.src)
            )
            head = block.stages[0] if block.stages else None
            matrix = next(
                (s for s in block.stages if isinstance(s, MatrixStage)), None
            )
            pool = next(
                (
                    s for s in block.stages
                    if isinstance(s, (SumPool2dStage, AvgPool2dStage))
                ),
                None,
            )
            if matrix is not None:
                # Pass `pool` so a fused pool-then-matrix block reads pooled values.
                block_frac_bits = _block_shift(
                    block, matrix, config, generic_fixed, src_scale_f
                )
                row_groups = _matrix_block_groups(
                    block, matrix, pool, head, source_n,
                    generic_fixed=generic_fixed, frac_bits=config.frac_bits,
                    block_frac_bits=block_frac_bits, pool_expr=_cached_pool_expr_term,
                )
                for i, group in enumerate(row_groups):
                    if group.terms or group.bias is not None:
                        groups[block.dst_offset + i].append(group)
                continue
            conv = next(
                (s for s in block.stages if isinstance(s, (Conv1dStage, Conv2dStage))),
                None,
            )
            if conv is not None:
                # A bare conv block, or a pool fused into a conv.
                block_frac_bits = _block_shift(
                    block, conv, config, generic_fixed, src_scale_f
                )
                row_groups = _spatial_block_groups(
                    block, conv, pool, head, source_n,
                    generic_fixed=generic_fixed, frac_bits=config.frac_bits,
                    block_frac_bits=block_frac_bits, pool_expr=_cached_pool_expr_term,
                )
                for i, group in enumerate(row_groups):
                    if group.terms or group.bias is not None:
                        groups[block.dst_offset + i].append(group)
            elif pool is not None:
                # A pool feeding its destination directly.
                for i, group in enumerate(
                    _pool_only_block_groups(
                        block, pool, head, source_n, pool_expr=_cached_pool_expr_term,
                    )
                ):
                    groups[block.dst_offset + i].append(group)
            else:
                # Identity, optionally delayed: an unquantized gain of 1, since the
                # source is already at the destination's scale, so `frac_bits` is 0.
                for i in range(block.n_out):
                    dst_index = block.dst_offset + i
                    src_local = block.src_offset + i
                    delay = (
                        int(head.delay[src_local])
                        if isinstance(head, DelayStage)
                        else 0
                    )
                    index = delay * source_n + src_local
                    groups[dst_index].append(
                        FanInGroup((FanInTerm(block.src, index, 1),))
                    )
        return tuple(FanIn(tuple(groups[i])) for i in range(dst_n))

    def _frac_bits_for(population_id: str, dtype: DType) -> int:
        if dtype is DType.REAL and not native[population_id]:
            return config.frac_bits
        return 0

    def state_width(
        population_id: str, decl: object, sl: slice
    ) -> WordLength:
        """A state's register width over neuron range ``sl``.

        Sizes from `escape_bound`, which falls back to a declared `range=` or a
        default when the inferred interval is unbounded. ``sl`` is one neuron in
        spatial mode or a core's range; `word_length` reduces over it.
        """
        assert isinstance(decl, StateDecl)
        frac_bits = _frac_bits_for(population_id, decl.dtype)
        bound = range_report.state[population_id][decl.name]
        sliced = Interval(bound.lo[sl], bound.hi[sl])
        override = node_override_bound(populations_by_id[population_id], decl.name)
        sliced_override = Interval(override.lo[sl], override.hi[sl])
        escaped, _assumed = escape_bound(
            decl, sliced, max_width=config.max_width, frac_bits=frac_bits,
            node_override=sliced_override,
        )
        return word_length(
            escaped, frac_bits=frac_bits, max_width=config.max_width,
        )

    def output_width(
        population_id: str, port_name: str, port_dtype: DType, sl: slice
    ) -> WordLength:
        frac_bits = _frac_bits_for(population_id, port_dtype)
        bound = range_report.outputs[population_id][port_name]
        sliced = Interval(bound.lo[sl], bound.hi[sl])
        return word_length(
            sliced, frac_bits=frac_bits, max_width=config.max_width,
        )

    def history_for_population(
        population: Population, ast: PrimitiveDef
    ) -> HistoryPlan | None:
        """The population's history buffer, or `None` if nothing reads it delayed.

        The same for both `arch` values.
        """
        depth = graph.history_depth(population.id)
        if not depth:
            return None
        port = population.out_ports[0]
        if _population_is_event(population, ast):
            width = 1
        else:
            width = output_width(
                population.id, port,
                next(d.dtype for d in ast.outputs if d.name == port),
                slice(0, population.n),
            ).w
        return HistoryPlan(population.id, population.n, depth, width)

    neurons: list[NeuronPlan] = []
    cores_list: list[CorePlan] = []
    history: list[HistoryPlan] = []
    cores_pool_plans: list[PoolPlan] = []

    if arch == "spatial":
        for population in graph.populations:
            ast = population_ast[population.id]
            is_event = _population_is_event(population, ast)
            fan_in_by_port = {
                port: gather(population.id, port, population.n)
                for port in population.in_ports
            }
            probed_names = probe_targets.get(population.id, frozenset())
            for i in range(population.n):
                env: dict[str, Literal] = {
                    name: value[i].item() if isinstance(value, np.ndarray) else value
                    for name, value in population.params.items()
                }
                neuron_ast = peephole(fold(ast, params=env))

                # A fixed-point real state's initial value is quantized like every
                # other real value, as in the Python target.
                init: dict[str, Literal] = {}
                for decl in neuron_ast.state:
                    if decl.name not in population.init:
                        continue
                    value = population.init[decl.name]
                    raw = value[i].item() if isinstance(value, np.ndarray) else value
                    frac_bits = _frac_bits_for(population.id, decl.dtype)
                    init[decl.name] = (
                        _quantize(float(raw), frac_bits) if frac_bits else raw
                    )

                state_widths = {
                    decl.name: state_width(population.id, decl, slice(i, i + 1))
                    for decl in neuron_ast.state
                }
                # An output aliasing a state's `state_next` value (`self.output =
                # self.v`) is that register, so it takes the state's width. Its own
                # inferred range can be unbounded, since an output has no `range=`.
                alias_width = {
                    neuron_ast.state_next[name]: width
                    for name, width in state_widths.items()
                    if name in neuron_ast.state_next
                }
                output_widths = {
                    decl.name: (
                        alias_width[neuron_ast.output_values[decl.name]]
                        if neuron_ast.output_values[decl.name] in alias_width
                        else output_width(
                            population.id, decl.name, decl.dtype, slice(i, i + 1)
                        )
                    )
                    for decl in neuron_ast.outputs
                }
                # Saturate a state whose bound is assumed rather than proven (a
                # declared `range=` or the word-length default), as the Python
                # target's `state_clip` does, here per neuron.
                state_clip: dict[str, tuple[Literal, Literal]] = {}
                for decl in neuron_ast.state:
                    bound = range_report.state[population.id][decl.name]
                    sliced = Interval(bound.lo[i : i + 1], bound.hi[i : i + 1])
                    override = node_override_bound(population, decl.name)
                    sliced_override = Interval(
                        override.lo[i : i + 1], override.hi[i : i + 1]
                    )
                    frac_bits = _frac_bits_for(population.id, decl.dtype)
                    escaped, assumed = escape_bound(
                        decl, sliced,
                        max_width=config.max_width, frac_bits=frac_bits,
                        node_override=sliced_override,
                    )
                    if not assumed:
                        continue
                    lo, hi = float(np.min(escaped.lo)), float(np.max(escaped.hi))
                    if frac_bits:
                        state_clip[decl.name] = (
                            _quantize(lo, frac_bits), _quantize(hi, frac_bits),
                        )
                    else:
                        state_clip[decl.name] = (
                            _scalar_literal(lo, decl.dtype),
                            _scalar_literal(hi, decl.dtype),
                        )
                neurons.append(
                    NeuronPlan(
                        id=f"{population.id}[{i}]",
                        population=population.id,
                        index=i,
                        level=population.level,
                        ast=neuron_ast,
                        init=init,
                        state_widths=state_widths,
                        output_widths=output_widths,
                        fan_in={
                            port: fan_in_by_port[port][i]
                            for port in population.in_ports
                        },
                        probed=frozenset(probed_names),
                        state_clip=state_clip,
                        is_event=is_event,
                    )
                )

            hp = history_for_population(population, ast)
            if hp is not None:
                history.append(hp)

    elif arch == "cores":
        assert cores is not None  # already refused above
        # Conv lanes: which populations qualify, their lane counts, and the
        # (core cap, lane-adjusted workload) the allocator uses.
        laned: dict[str, tuple[int, int, int, int]] = {}  # (P, c_out, spatial, K)
        if conv_lanes != 1:
            for population in graph.populations:
                if population.n <= 0:
                    continue
                shape, why = _conv_lane_eligibility(population, split_blocks_by_dst)
                if shape is None:
                    if any(
                        isinstance(st, Conv1dStage | Conv2dStage)
                        for port in population.in_ports
                        for block in split_blocks_by_dst.get((population.id, port), [])
                        for st in block.stages
                    ):
                        emit(
                            "conv-lanes-ineligible",
                            f"population {population.id!r} keeps the generic conv "
                            f"path under conv_lanes: {why}",
                            severity=Severity.WARNING,
                        )
                    continue
                c_out, spatial, conv_kernel = shape
                laned[population.id] = (
                    c_out if conv_lanes == 0 else min(conv_lanes, c_out),
                    c_out, spatial, conv_kernel,
                )
        lane_caps: dict[str, tuple[int, int]] = {}
        for pid, (lanes_p, c_out, spatial, conv_kernel) in laned.items():
            if pid in (core_overrides or {}):
                continue
            groups = -(-c_out // lanes_p)
            lane_caps[pid] = (groups, spatial * (conv_kernel + 1) * groups)
        allocation = _allocate_cores(
            graph, split_blocks_by_dst, cores, core_overrides,
            pool_workload=pool_workload, lane_caps=lane_caps or None,
        )
        for population in graph.populations:
            n_cores = allocation.get(population.id, 0)
            if n_cores == 0:
                continue
            ast = population_ast[population.id]
            is_event = _population_is_event(population, ast)
            probed_names = probe_targets.get(population.id, frozenset())
            # Uniform parameters are already folded; each surviving `param` leaf
            # varies across neurons and gets a `ParamMemory`.
            varying_params = sorted(
                {
                    node.name for node in ast.values
                    if node.op == "param" and node.name is not None
                }
            )

            lane_info = laned.get(population.id)
            core_chunks = (
                _channel_chunks(lane_info[1], lane_info[2], n_cores)
                if lane_info is not None else _chunks(population.n, n_cores)
            )
            for chunk_index, (start, count) in enumerate(core_chunks):
                end = start + count
                sl = slice(start, end)

                param_memory: dict[str, ParamMemory] = {}
                for name in varying_params:
                    raw = population.params[name]
                    param_memory[name] = ParamMemory(
                        name,
                        tuple(
                            raw[idx].item() if isinstance(raw, np.ndarray) else raw
                            for idx in range(start, end)
                        ),
                    )

                # A uniform init is one literal (a constant fill); otherwise a tuple
                # (an init ROM).
                core_init: dict[str, Literal | tuple[Literal, ...]] = {}
                for decl in ast.state:
                    if decl.name not in population.init:
                        continue
                    raw_init = population.init[decl.name]
                    frac_bits = _frac_bits_for(population.id, decl.dtype)
                    values = [
                        _quantize(float(v), frac_bits) if frac_bits else v
                        for v in (
                            raw_init[idx].item()
                            if isinstance(raw_init, np.ndarray)
                            else raw_init
                            for idx in range(start, end)
                        )
                    ]
                    core_init[decl.name] = (
                        values[0]
                        if len(set(values)) == 1
                        else tuple(values)
                    )

                # Sized for the widest neuron this core serves.
                state_widths = {
                    decl.name: state_width(population.id, decl, sl)
                    for decl in ast.state
                }
                alias_width = {
                    ast.state_next[name]: width
                    for name, width in state_widths.items()
                    if name in ast.state_next
                }
                output_widths = {
                    decl.name: (
                        alias_width[ast.output_values[decl.name]]
                        if ast.output_values[decl.name] in alias_width
                        else output_width(population.id, decl.name, decl.dtype, sl)
                    )
                    for decl in ast.outputs
                }

                # Saturating bounds as in spatial mode, over the core's range.
                core_state_clip: dict[str, tuple[Literal, Literal]] = {}
                for decl in ast.state:
                    bound = range_report.state[population.id][decl.name]
                    sliced = Interval(bound.lo[sl], bound.hi[sl])
                    override = node_override_bound(population, decl.name)
                    sliced_override = Interval(override.lo[sl], override.hi[sl])
                    frac_bits = _frac_bits_for(population.id, decl.dtype)
                    escaped, assumed = escape_bound(
                        decl, sliced,
                        max_width=config.max_width, frac_bits=frac_bits,
                        node_override=sliced_override,
                    )
                    if not assumed:
                        continue
                    lo, hi = float(np.min(escaped.lo)), float(np.max(escaped.hi))
                    if frac_bits:
                        core_state_clip[decl.name] = (
                            _quantize(lo, frac_bits), _quantize(hi, frac_bits),
                        )
                    else:
                        core_state_clip[decl.name] = (
                            _scalar_literal(lo, decl.dtype),
                            _scalar_literal(hi, decl.dtype),
                        )

                wired_fan_in = {
                    port: _wired_fan_in(
                        graph, split_blocks_by_dst, population.id, port, start, count,
                        pool_n_by_id,
                        wire_ctx=(population_ast, native, config, block_keys, src_scale_f),
                    )
                    for port in population.in_ports
                }
                port_weight_memory = {
                    port: (
                        _weight_memories(
                            graph, population_ast, native, config, split_blocks_by_dst,
                            block_keys, population.id, port, start, count, pool_n_by_id,
                            src_scale_f, align_event_windows=event_lists,
                        )
                        + _conv_weight_memories(
                            graph, population_ast, native, config, split_blocks_by_dst,
                            population.id, port, start, count, pool_n_by_id,
                            src_scale_f,
                        )
                    )
                    for port in population.in_ports
                }

                cores_list.append(
                    CorePlan(
                        id=f"{population.id}#core{chunk_index}",
                        population=population.id,
                        start=start,
                        n=count,
                        level=population.level,
                        ast=ast,
                        param_memory=param_memory,
                        init=core_init,
                        state_widths=state_widths,
                        output_widths=output_widths,
                        wired_fan_in=wired_fan_in,
                        weight_memory=port_weight_memory,
                        probed=frozenset(probed_names),
                        state_clip=core_state_clip,
                        is_event=is_event,
                        conv_lanes=(
                            min(lane_info[0], count // lane_info[2])
                            if lane_info is not None else 1
                        ),
                    )
                )

            hp = history_for_population(population, ast)
            if hp is not None:
                history.append(hp)

        # Pools were allocated cores alongside the populations.
        cores_pool_plans = _cores_pool_plans(
            graph, population_ast, native, config, split_blocks_by_dst,
            pool_plans, allocation,
        )

    boundaries: list[BoundaryPlan] = []
    for boundary in graph.boundaries:
        _, generic_fixed = _port_dtype(
            graph, population_ast, native, boundary.name, boundary.port
        )
        frac_bits = config.frac_bits if generic_fixed else 0
        fan_in = None
        weight_memory: (
            tuple[
                WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory,
                ...,
            ]
            | None
        ) = None
        if boundary.kind == "output":
            if arch == "spatial":
                fan_in = gather(boundary.name, boundary.port, boundary.n)
            else:
                fan_in = _wired_fan_in(
                    graph, split_blocks_by_dst, boundary.name, boundary.port,
                    0, boundary.n, pool_n_by_id,
                    wire_ctx=(population_ast, native, config, block_keys, src_scale_f),
                )
                memories = _weight_memories(
                    graph, population_ast, native, config, split_blocks_by_dst,
                    block_keys, boundary.name, boundary.port, 0, boundary.n,
                    pool_n_by_id, src_scale_f,
                ) + _conv_weight_memories(
                    graph, population_ast, native, config, split_blocks_by_dst,
                    boundary.name, boundary.port, 0, boundary.n, pool_n_by_id,
                    src_scale_f,
                )
                weight_memory = memories or None
        clip = None
        if boundary.kind == "input":
            # `check_ranges` already refused an input without `dtype` and `range`.
            assert boundary.dtype is not None and boundary.range is not None
            clip = (
                (
                    _quantize(float(boundary.range[0]), frac_bits),
                    _quantize(float(boundary.range[1]), frac_bits),
                )
                if generic_fixed
                else (
                    _scalar_literal(boundary.range[0], boundary.dtype),
                    _scalar_literal(boundary.range[1], boundary.dtype),
                )
            )
        boundaries.append(
            BoundaryPlan(
                name=boundary.name,
                kind=boundary.kind,
                n=boundary.n,
                shape=boundary.shape,
                frac_bits=frac_bits,
                fan_in=fan_in,
                clip=clip,
                weight_memory=weight_memory,
            )
        )
        depth = graph.history_depth(boundary.name)
        if depth and boundary.kind == "input":
            assert boundary.range is not None
            # A provably binary boundary has 1-bit history; the same test as
            # `structure.input_boundary_width` on the same clip, so they agree.
            if boundary_is_binary(clip, frac_bits):
                width = 1
            else:
                width = word_length(
                    Interval.of(*boundary.range),
                    frac_bits=frac_bits, max_width=config.max_width,
                ).w
            history.append(HistoryPlan(boundary.name, boundary.n, depth, width))

    fingerprint = population_fingerprint(graph).hex()
    if source is None:
        source_plan = SourcePlan(fingerprint=fingerprint)
    else:
        import hashlib

        source_plan = SourcePlan(
            fingerprint=fingerprint,
            path=str(source),
            sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        )

    # `estimate_resources` needs the whole plan, so build it with a placeholder
    # first.
    plan = VerilogPlan(
        nircast_version=__version__,
        nir_version=graph.nir_version,
        source=source_plan,
        config=config,
        neurons=tuple(neurons),
        history=tuple(history),
        boundaries=tuple(boundaries),
        resources=_EMPTY_RESOURCES,
        cores=tuple(cores_list),
        # Spatial-shaped pools for spatial mode, per-chunk pools for cores mode.
        pools=tuple(pool_plans) if arch == "spatial" else tuple(cores_pool_plans),
        overlap=overlap,
        event_lists=event_lists,
        event_columns=event_columns,
        event_pipeline=event_pipeline,
        event_pipeline_deep=event_pipeline_deep,
        conv_lanes=conv_lanes,
        input_word=input_word,
        spiking_history=spiking_history,
        fire_first_prepass=fire_first_prepass,
    )
    if fire_first_prepass == "undelayed":
        plan = _exact_fire_first_prepass(plan)
    if spiking_history != "shift-register":
        _note_spiking_history(plan)
    if overlap:
        check_overlap(plan)
    if input_word:
        # A W-bit word port goes on each "parallel" input boundary; a memory-realized
        # boundary keeps its element write port.
        kinds = boundary_realization_by_name(plan)
        if not any(
            b.kind == "input" and kinds.get(b.name) == "parallel"
            for b in plan.boundaries
        ):
            emit(
                "input-word-unused",
                "input_word is set but no input boundary is 'parallel' (an event-fed "
                "input, or one pinned 'parallel'); every input keeps its port",
                severity=Severity.WARNING,
            )
    return replace(plan, resources=estimate_resources(plan))
