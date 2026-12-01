"""The cost report: a header per primitive, a body per population, and boundaries.

The header needs only the primitive definition: register count, a coarse state-bit
estimate (one bit per bool, a full native container otherwise), op counts by cost
tier, critical-path depth over the value DAG, RNG taps, event/continuous per output
port, and the `stochastic` flag. Headers are grouped by primitive name.

The body needs a graph and uses the AST each population runs (after folding, peephole
and dead-state elimination): parameter scope, inferred ranges and chosen word length,
delay cost, and an estimated state plus delay-history footprint.

Output recording is reported per output boundary as bytes per timestep, because the
number of timesteps is a `run()` argument. Byte figures are hardware estimates from
the selected word length, not the Python target's container sizes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from nirx.primitives.expr import PrimitiveDef, StateDecl
from nirx.primitives.interval import Interval
from nirx.primitives.types import DType

from nircast.analysis.binding import cost_of
from nircast.analysis.ranges import (
    RangeReport,
    WordLength,
    escape_bound,
    node_override_bound,
    word_length,
)
from nircast.analysis.sparsity import classify_ports
from nircast.ir.populations import Population, PopulationGraph, Scope
from nircast.targets.base import CompileConfig

__all__ = [
    "BoundaryCost",
    "CostBody",
    "CostHeader",
    "CostReport",
    "DelayCost",
    "ParameterScope",
    "StateCost",
    "build_report",
]

#: The header's un-narrowed bit width per dtype. Narrowing by range is the body's job.
_HEADER_BITS = {DType.BOOL: 1, DType.INT: 64, DType.REAL: 64}

#: Container size of the recorded output buffer. Boundary I/O stays at the native
#: container regardless of domain, so the recording rate uses this, not a word length.
_CONTAINER_BYTES = {DType.BOOL: 1, DType.INT: 8, DType.REAL: 8}


@dataclass(frozen=True, slots=True)
class CostHeader:
    name: str
    populations: tuple[str, ...]
    register_count: int
    state_bits: int
    op_counts: Mapping[str, int]
    critical_path: int
    rng_taps: int
    sparsity: Mapping[str, str]
    stochastic: bool
    origin: str | None


@dataclass(frozen=True, slots=True)
class ParameterScope:
    name: str
    scope: str  # "uniform" | "per_neuron"


@dataclass(frozen=True, slots=True)
class StateCost:
    name: str
    range: tuple[float, float] | None
    word_length: WordLength | None
    #: True iff `word_length` comes from the default bound rather than a proof or a
    #: user assertion, so it spends the full `--max-width` budget.
    assumed: bool


@dataclass(frozen=True, slots=True)
class DelayCost:
    port: str
    depth: int
    bytes: int


@dataclass(frozen=True, slots=True)
class CostBody:
    population_id: str
    primitive: str
    n: int
    parameters: tuple[ParameterScope, ...]
    state: tuple[StateCost, ...]
    delays: tuple[DelayCost, ...]
    state_bytes: int
    delay_bytes: int


@dataclass(frozen=True, slots=True)
class BoundaryCost:
    name: str
    output_rate_bytes: int


@dataclass(frozen=True, slots=True)
class CostReport:
    headers: tuple[CostHeader, ...]
    bodies: tuple[CostBody, ...]
    boundaries: tuple[BoundaryCost, ...]


def build_report(
    graph: PopulationGraph,
    asts: Mapping[str, PrimitiveDef],
    ranges: RangeReport,
    config: CompileConfig,
    *,
    history: Mapping[tuple[str, str], int],
) -> CostReport:
    """Assemble the whole report from what a target's lowering has already computed.

    ``asts`` is the AST each population runs (after folding, peephole and dead-state
    elimination) and feeds the bodies. Headers use the shared unfolded
    ``population.primitive``, so they do not depend on ``probes=``.
    """
    by_id = {population.id: population for population in graph.populations}
    groups: dict[str, list[str]] = {}
    for population in graph.populations:
        groups.setdefault(population.primitive.name, []).append(population.id)

    headers = tuple(
        _header(
            by_id[population_ids[0]].primitive,
            tuple(sorted(population_ids)),
            origin=_shared_origin(by_id[pid].origin for pid in population_ids),
        )
        for name, population_ids in sorted(groups.items())
    )

    bodies = tuple(
        _body(population, asts[population.id], ranges, config, history)
        for population in graph.populations
    )

    boundaries = tuple(
        BoundaryCost(
            name=boundary.name,
            output_rate_bytes=(
                boundary.n * max(config.batch, 1) * _CONTAINER_BYTES[dtype]
            ),
        )
        for boundary in graph.outputs()
        for dtype in (boundary.dtype if boundary.dtype is not None else DType.REAL,)
    )

    return CostReport(headers=headers, bodies=bodies, boundaries=boundaries)


def _shared_origin(origins: Iterable[str | None]) -> str | None:
    values = set(origins)
    return values.pop() if len(values) == 1 else None


def _header(
    ast: PrimitiveDef, population_ids: tuple[str, ...], *, origin: str | None
) -> CostHeader:
    tiers = cost_of(ast)
    op_counts: dict[str, int] = {}
    for value_id, node in enumerate(ast.values):
        if not node.args:
            continue
        tier = str(tiers[value_id])
        op_counts[tier] = op_counts.get(tier, 0) + 1

    depth = [0] * len(ast.values)
    for value_id, node in enumerate(ast.values):
        depth[value_id] = 1 + max((depth[arg] for arg in node.args), default=0)
    critical_path = max(depth, default=0)

    sparsity = classify_ports(ast)

    return CostHeader(
        name=ast.name,
        populations=population_ids,
        register_count=len(ast.state),
        state_bits=sum(_HEADER_BITS[decl.dtype] for decl in ast.state),
        op_counts=op_counts,
        critical_path=critical_path,
        rng_taps=ast.rng_taps,
        sparsity={name: str(value) for name, value in sparsity.items()},
        stochastic=ast.stochastic,
        origin=origin,
    )


def _body(
    population: Population,
    ast: PrimitiveDef,
    ranges: RangeReport,
    config: CompileConfig,
    history: Mapping[tuple[str, str], int],
) -> CostBody:
    batch = max(config.batch, 1)
    n = population.n

    parameters = tuple(
        ParameterScope(
            name,
            "uniform" if population.scope_of(name) is Scope.UNIFORM else "per_neuron",
        )
        for name in sorted(population.params)
    )

    population_ranges = ranges.state.get(population.id, {})
    state = tuple(
        _state_cost(
            decl, population_ranges.get(decl.name), config,
            node_override_bound(population, decl.name),
        )
        for decl in ast.state
    )
    state_bytes = sum(
        math.ceil(_bits(decl.dtype, cost.word_length) / 8) * n * batch
        for decl, cost in zip(ast.state, state, strict=True)
    )

    out_dtype = {decl.name: decl.dtype for decl in ast.outputs}
    delays = tuple(
        DelayCost(
            port=port,
            depth=depth,
            bytes=math.ceil(_bits(out_dtype[port], None) / 8)
            * 2 * (depth + 1) * n * batch,
        )
        for port in sorted(out_dtype)
        for depth in (history.get((population.id, port), 0),)
        if depth
    )
    delay_bytes = sum(delay.bytes for delay in delays)

    return CostBody(
        population_id=population.id,
        primitive=ast.name,
        n=n,
        parameters=parameters,
        state=state,
        delays=delays,
        state_bytes=state_bytes,
        delay_bytes=delay_bytes,
    )


def _bits(dtype: DType, word: WordLength | None) -> int:
    return word.w if word is not None else _HEADER_BITS[dtype]


def _state_cost(
    decl: StateDecl, interval: Interval | None, config: CompileConfig,
    node_override: Interval,
) -> StateCost:
    plain_range = None
    if interval is not None:
        plain_range = (float(np.min(interval.lo)), float(np.max(interval.hi)))

    word: WordLength | None = None
    assumed = False
    if config.domain != "float64" and interval is not None:
        if decl.dtype is DType.BOOL:
            word = WordLength(w=1, i=0, f=0, signed=False)
        else:
            # Use `escape_bound` rather than the raw interval so the width matches
            # what `check_ranges` sized the state from, including a node-level
            # `range=` override or the default bound for an unbounded state.
            frac_bits = config.frac_bits if decl.dtype is DType.REAL else 0
            bound, assumed = escape_bound(
                decl, interval, max_width=config.max_width, frac_bits=frac_bits,
                node_override=node_override,
            )
            word = word_length(
                bound, frac_bits=frac_bits, max_width=config.max_width
            )

    return StateCost(
        name=decl.name, range=plain_range, word_length=word, assumed=assumed
    )
