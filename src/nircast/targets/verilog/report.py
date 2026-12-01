"""The Verilog report printed by `nircast explain`.

Built from a live `VerilogPlan` or from `net.plan.json`. Traversal cost estimates
need the live plan, so they are absent when reading from disk.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nirx.diagnostics import NirxError

from nircast.activity import ActivityLog
from nircast.targets.verilog.activity_cost import (
    TraversalCostEstimate,
    estimate_traversal_costs,
)
from nircast.targets.verilog.plan import ResourceEstimate, VerilogPlan
from nircast.targets.verilog.structure import history_realization_by_source

__all__ = [
    "VerilogExplainReport",
    "VerilogExplainSource",
    "render",
    "report_from_json",
    "report_from_plan",
]


@dataclass(frozen=True, slots=True)
class VerilogExplainSource:
    fingerprint: str
    path: str | None
    sha256: str | None


@dataclass(frozen=True, slots=True)
class VerilogExplainReport:
    population_count: int
    depth: int
    #: The resolved target options.
    options: Mapping[str, str]
    #: Weight traversal chosen per matrix block, as counts.
    weight_traversal: Mapping[str, int]
    #: Spike-history realization per source, as counts; `None` when read from JSON.
    spike_history: Mapping[str, int] | None
    resources: ResourceEstimate
    source: VerilogExplainSource
    #: `None` when read from JSON: the estimate needs the live weight-memory objects,
    #: and there is no JSON-to-plan deserializer. An empty tuple means the plan has no
    #: matrix blocks.
    traversal_estimates: tuple[TraversalCostEstimate, ...] | None = None


def _load_profile(path: Path | None) -> ActivityLog | None:
    """The profile log, or `None` if none was given or it can no longer be loaded.

    A missing profile only blanks part of the report, so it is not an error here.
    """
    if path is None:
        return None
    try:
        return ActivityLog.load(path)
    except NirxError:
        return None


def report_from_plan(plan: VerilogPlan) -> VerilogExplainReport:
    """Build the report from a live `VerilogPlan`."""
    return VerilogExplainReport(
        population_count=len(
            plan.by_population() or plan.cores_by_population()
        ),
        depth=plan.depth,
        options=dict(plan.config.target_options),
        weight_traversal=_count(
            type(m).__name__ for m in _weight_memories(plan.cores, plan.boundaries)
        ),
        spike_history=_count(history_realization_by_source(plan).values()),
        resources=plan.resources,
        source=VerilogExplainSource(
            plan.source.fingerprint, plan.source.path, plan.source.sha256
        ),
        traversal_estimates=estimate_traversal_costs(
            plan, _load_profile(plan.config.profile)
        ),
    )


def report_from_json(obj: Mapping[str, Any]) -> VerilogExplainReport:
    """Build the report from the `net.plan.json` object (`VerilogPlan.to_object()`).

    `traversal_estimates` stays `None`.
    """
    resources_obj = obj["resources"]
    resources = ResourceEstimate(
        cycles_per_timestep=resources_obj["cycles_per_timestep"],
        critical_path_levels=resources_obj["critical_path_levels"],
        register_bits=resources_obj["register_bits"],
        memory_bits=resources_obj["memory_bits"],
        memory_instances=resources_obj["memory_instances"],
        logic_bits=dict(resources_obj["logic_bits"]),
        multiplier_bit_products=resources_obj["multiplier_bit_products"],
        toggle_estimate=resources_obj.get("toggle_estimate"),
        lutram_bits=resources_obj.get("lutram_bits", 0),
        lutram_instances=resources_obj.get("lutram_instances", 0),
    )
    source = obj["source"]
    populations = {
        entry["population"] for entry in (*obj["neurons"], *obj.get("cores", ()))
    }
    return VerilogExplainReport(
        population_count=len(populations),
        depth=obj["depth"],
        options=dict(obj["config"]["target_options"]),
        weight_traversal=_count(
            m["kind"] for m in _weight_memories(obj["cores"], obj["boundaries"])
        ),
        spike_history=None,
        resources=resources,
        source=VerilogExplainSource(
            source["fingerprint"], source.get("path"), source.get("sha256")
        ),
    )


#: Weight-memory class (or its JSON ``kind``) to the traversal it realizes.
_TRAVERSAL = {
    "WeightMemory": "dense-scan",
    "CSRWeightMemory": "csr-scan",
    "EventWeightMemory": "event-driven",
}


def _weight_memories(cores: Any, boundaries: Any) -> list[Any]:
    """Every weight memory of a plan, from live objects or their JSON form."""

    def get(item: Any, name: str) -> Any:
        return item[name] if isinstance(item, Mapping) else getattr(item, name)

    found = [
        m for core in cores for ms in get(core, "weight_memory").values() for m in ms
    ]
    found += [m for b in boundaries for m in (get(b, "weight_memory") or ())]
    return found


def _count(kinds: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for kind in kinds:
        name = _TRAVERSAL.get(kind, kind)
        if kind in _TRAVERSAL or name in ("memory", "shift-register"):
            counts[name] = counts.get(name, 0) + 1
    return counts


def _pairs(mapping: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(mapping.items()))


def render(report: VerilogExplainReport) -> list[str]:
    """Render the report as text lines, for either source."""
    lines = [
        f"target verilog; {report.population_count} population(s) over "
        f"{report.depth} level(s)",
        "options: " + _pairs(report.options),
        "weight traversal: " + (_pairs(report.weight_traversal) or "none"),
        "spike history: " + (
            "n/a (read from net.plan.json)" if report.spike_history is None
            else _pairs(report.spike_history) or "none"
        ),
    ]
    r = report.resources
    lines.append(
        f"resources: {r.cycles_per_timestep} cycle(s)/timestep, critical path "
        f"{r.critical_path_levels} level(s), {r.register_bits:,} register bit(s), "
        f"{r.memory_bits:,} memory bit(s) in {r.memory_instances} instance(s)"
    )
    if r.lutram_bits:
        # Event-list replicas (`event_lists=on`) live in distributed (LUT) RAM.
        lines.append(
            f"  list LUTRAM: {r.lutram_bits:,} bit(s) in {r.lutram_instances} "
            f"instance(s)"
        )
    logic = ", ".join(f"{k}={v:,}" for k, v in sorted(r.logic_bits.items())) or "none"
    lines.append(f"  logic bits: {logic}")
    lines.append(f"  multiplier bit-products: {r.multiplier_bit_products:,}")
    toggle = (
        "n/a (no activity profile)"
        if r.toggle_estimate is None
        else f"{r.toggle_estimate:.3g}"
    )
    lines.append(f"  toggle estimate: {toggle}")
    lines.append("  provenance: neutral units, no device profile")
    lines.extend(_render_traversal_estimates(report.traversal_estimates))
    return lines


def _render_traversal_estimates(
    estimates: tuple[TraversalCostEstimate, ...] | None,
) -> list[str]:
    """Dense-scan cost beside the event-driven estimate, one line per row."""
    if estimates is None:
        return [
            "traversal cost estimates: n/a (recompile, or read a live plan rather "
            "than a build/ directory — see report.py's own module docstring)",
        ]
    if not estimates:
        return ["traversal cost estimates: none (no matrix-originated blocks)"]
    lines = ["traversal cost estimates (dense-scan vs. event-driven, per core):"]
    for e in estimates:
        event = (
            f"{e.event_driven_cycles} cycle(s)/timestep (estimated)"
            if e.event_driven_cycles is not None
            else f"n/a ({e.event_driven_unavailable_reason})"
        )
        lines.append(
            f"  {e.core_id} port={e.port!r} source={e.source!r} "
            f"(realized as {e.realized_as}): dense-scan {e.dense_scan_cycles} "
            f"cycle(s)/timestep, event-driven {event}"
        )
    return lines
