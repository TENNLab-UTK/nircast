"""Profile-based cycle estimate for event-driven weight traversal.

Unlike the rest of the cost code, this needs an `ActivityLog` loaded from disk, so it
lives apart from `structure.py` and `resources.py`.

Each row is one `(core, port, memory)`; a block split across cores gets one row per
core, and that core's `nnz` is already its share. The estimate is
`activity * nnz + overhead * spikes`, where `activity` is the source population's mean
firing rate over every neuron, step and batch element, `spikes = activity * n_src`,
and `overhead` is one dispatch cycle per event. `spikes` is charged in full to every
core sharing a source, an over-estimate, since whether such cores share an event queue
is an open RTL question.

A row whose source is not event-classified (continuous, a boundary, or a promoted
pool) or is not in the profile gets `event_driven_cycles=None` with a reason. Conv
blocks are skipped: weight traversal does not apply to them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from nirx.primitives.expr import PrimitiveDef

from nircast.activity import ActivityLog
from nircast.analysis.sparsity import Sparsity, classify_ports
from nircast.targets.verilog.plan import (
    ConvWeightMemory,
    CSRWeightMemory,
    EventWeightMemory,
    VerilogPlan,
    WeightMemory,
)
from nircast.targets.verilog.structure import source_n

__all__ = ["TraversalCostEstimate", "estimate_traversal_costs"]

#: One dispatch cycle per firing event, in technology-neutral units (no calibration).
_OVERHEAD_CYCLES = 1

_EligibleMemory = WeightMemory | CSRWeightMemory | EventWeightMemory


@dataclass(frozen=True, slots=True)
class TraversalCostEstimate:
    """The traversal cost estimate for one `(core, port, memory)`."""

    core_id: str
    port: str
    source: str
    #: The traversal the block uses: `"dense-scan"`, `"csr-scan"` or `"event-driven"`.
    realized_as: str
    #: Needs no profile: computed from `source_width` alone.
    dense_scan_cycles: int
    #: `None` when unavailable — see `event_driven_unavailable_reason`.
    event_driven_cycles: int | None
    event_driven_unavailable_reason: str | None


def _realized_as(memory: _EligibleMemory) -> str:
    if isinstance(memory, EventWeightMemory):
        return "event-driven"
    if isinstance(memory, CSRWeightMemory):
        return "csr-scan"
    return "dense-scan"


def _dense_scan_cycles(memory: _EligibleMemory, row_count: int) -> int:
    """Dense-scan cycles, as in `structure._memory_row_cycles`, for any realization."""
    return (memory.source_width + 1) * row_count


def _nnz(memory: _EligibleMemory) -> int:
    """Number of nonzero weights; counted directly for a dense `WeightMemory`."""
    if isinstance(memory, WeightMemory):
        return sum(1 for row in memory.weights for w in row if w != 0)
    return memory.nnz


def _is_event_eligible(
    source_ast: PrimitiveDef | None, memory: _EligibleMemory,
) -> bool:
    """Whether the source emits events; the same rule as `lower._source_is_event`.

    `source_ast is None` means a boundary source, which is never eligible. Any event
    output port counts, since every primitive has one meaningful output port.
    """
    if source_ast is None:
        return False
    return Sparsity.EVENT in classify_ports(source_ast).values()


def _source_ast(plan: VerilogPlan, source: str) -> PrimitiveDef | None:
    cores = plan.cores_by_population().get(source)
    return cores[0].ast if cores else None


def _activity(log: ActivityLog, source: str) -> float | None:
    array = log.arrays.get(f"{source}.fired")
    return None if array is None else float(array.mean())


def estimate_traversal_costs(
    plan: VerilogPlan, log: ActivityLog | None,
) -> tuple[TraversalCostEstimate, ...]:
    """One estimate per non-conv weight memory; empty for a spatial plan."""
    n_src_by_name = source_n(plan)
    pool_population_ids = {pool.population for pool in plan.pools}
    estimates: list[TraversalCostEstimate] = []
    for core in plan.cores:
        for port, memories in core.weight_memory.items():
            for memory in memories:
                if isinstance(memory, ConvWeightMemory):
                    continue
                source_ast = _source_ast(plan, memory.source)
                dense = _dense_scan_cycles(memory, core.n)
                event_cycles: int | None = None
                reason: str | None
                if not _is_event_eligible(source_ast, memory):
                    if memory.source in pool_population_ids:
                        # A pool's output is an average or sum, never binary.
                        reason = (
                            "source is a promoted pool (Pool2dStage); its own "
                            "output is never binary, so event-driven traversal "
                            "does not apply"
                        )
                    else:
                        reason = (
                            "source is continuous or a boundary; event-driven "
                            "traversal does not apply"
                        )
                elif log is None:
                    reason = "no --profile given"
                else:
                    activity = _activity(log, memory.source)
                    if activity is None:
                        reason = "source not probed in this profile"
                    else:
                        reason = None
                        n_src = n_src_by_name[memory.source]
                        spikes = activity * n_src
                        event_cycles = math.ceil(
                            activity * _nnz(memory) + _OVERHEAD_CYCLES * spikes
                        )
                estimates.append(
                    TraversalCostEstimate(
                        core_id=core.id, port=port, source=memory.source,
                        realized_as=_realized_as(memory), dense_scan_cycles=dense,
                        event_driven_cycles=event_cycles,
                        event_driven_unavailable_reason=reason,
                    )
                )
    return tuple(estimates)
