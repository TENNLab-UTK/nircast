"""The Python target's `nircast explain` report: strategy choices and cost estimates.

Built from a live `PythonPlan` (`compile`'s report) or from `net.plan.json`
(`nircast explain build/`), and rendered by one function, so both print identically.
`ExplainReport` carries only what the report reads, not a full plan. The cost report
reuses `analysis.cost_report.CostReport` directly, since its types are already
display-shaped.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from nircast.analysis.cost_report import (
    BoundaryCost,
    CostBody,
    CostHeader,
    CostReport,
    DelayCost,
    ParameterScope,
    StateCost,
)
from nircast.analysis.ranges import WordLength
from nircast.targets.python.plan import PythonPlan, Selection

__all__ = [
    "ExplainCandidate",
    "ExplainConsumer",
    "ExplainReport",
    "ExplainSelection",
    "ExplainSource",
    "render",
    "report_from_json",
    "report_from_plan",
]


@dataclass(frozen=True, slots=True)
class ExplainCandidate:
    name: str
    time: float | None
    memory: int | None
    score: float | None
    feasible: bool
    note: str


@dataclass(frozen=True, slots=True)
class ExplainSelection:
    strategy: str
    reason: str
    candidates: tuple[ExplainCandidate, ...]


@dataclass(frozen=True, slots=True)
class ExplainConsumer:
    """One population or output boundary, labeled the way `render` prints it."""

    label: str
    selection: ExplainSelection


@dataclass(frozen=True, slots=True)
class ExplainSource:
    """The `SourcePlan` fields `nircast explain` needs to call a build stale."""

    fingerprint: str
    path: str | None
    sha256: str | None


@dataclass(frozen=True, slots=True)
class ExplainReport:
    population_count: int
    depth: int
    block_count: int
    batch: int
    memory_bytes: int
    statements_total: int
    costs_source: str | None
    costs_note: str | None
    source: ExplainSource
    consumers: tuple[ExplainConsumer, ...]
    cost_report: CostReport | None = None


# -- building it -------------------------------------------------------------------


def report_from_plan(plan: PythonPlan) -> ExplainReport:
    """Build the report from a live `PythonPlan` (what `compile` prints)."""
    consumers = [
        ExplainConsumer(
            f"{population.key} {population.id} (n={population.n})",
            _selection(population.selection),
        )
        for population in plan.populations
    ]
    consumers.extend(
        ExplainConsumer(
            f"{boundary.key} {boundary.name}", _selection(boundary.selection)
        )
        for boundary in plan.boundaries
        if boundary.selection is not None
    )
    costs = plan.costs
    return ExplainReport(
        population_count=len(plan.populations),
        depth=plan.depth,
        block_count=len(plan.blocks),
        batch=plan.config.batch,
        memory_bytes=plan.memory(),
        statements_total=plan.statements,
        costs_source=costs.source if costs is not None else None,
        costs_note=costs.note if costs is not None else None,
        source=ExplainSource(
            plan.source.fingerprint, plan.source.path, plan.source.sha256
        ),
        consumers=tuple(consumers),
        cost_report=plan.cost_report,
    )


def _selection(selection: Selection) -> ExplainSelection:
    return ExplainSelection(
        selection.strategy,
        selection.reason,
        tuple(
            ExplainCandidate(
                c.name, c.time, c.memory, c.score, c.feasible, c.note
            )
            for c in selection.candidates
        ),
    )


def report_from_json(obj: Mapping[str, Any]) -> ExplainReport:
    """Build the report from `net.plan.json` (the `nircast explain build/` path).

    Reads only the fields the report uses, so changes to other plan fields need not
    touch this function.
    """
    consumers = [
        ExplainConsumer(
            f"{population['key']} {population['id']} (n={population['n']})",
            _selection_from_json(population["selection"]),
        )
        for population in obj["populations"]
    ]
    consumers.extend(
        ExplainConsumer(
            f"{boundary['key']} {boundary['name']}",
            _selection_from_json(boundary["selection"]),
        )
        for boundary in obj["boundaries"]
        if boundary.get("selection") is not None
    )
    costs = obj.get("costs")
    source = obj["source"]
    return ExplainReport(
        population_count=len(obj["populations"]),
        depth=obj["depth"],
        block_count=len(obj["blocks"]),
        batch=obj["config"]["batch"],
        memory_bytes=obj["memory_bytes"],
        statements_total=obj["statements_total"],
        costs_source=costs["source"] if costs is not None else None,
        costs_note=costs.get("note") if costs is not None else None,
        source=ExplainSource(
            source["fingerprint"], source.get("path"), source.get("sha256")
        ),
        consumers=tuple(consumers),
        cost_report=_cost_report_from_json(obj.get("cost_report")),
    )


def _cost_report_from_json(obj: Mapping[str, Any] | None) -> CostReport | None:
    if obj is None:
        return None
    return CostReport(
        headers=tuple(_header_from_json(h) for h in obj["headers"]),
        bodies=tuple(_body_from_json(b) for b in obj["bodies"]),
        boundaries=tuple(
            BoundaryCost(b["name"], b["output_rate_bytes"]) for b in obj["boundaries"]
        ),
    )


def _header_from_json(obj: Mapping[str, Any]) -> CostHeader:
    return CostHeader(
        name=obj["name"],
        populations=tuple(obj["populations"]),
        register_count=obj["register_count"],
        state_bits=obj["state_bits"],
        op_counts=dict(obj["op_counts"]),
        critical_path=obj["critical_path"],
        rng_taps=obj["rng_taps"],
        sparsity=dict(obj["sparsity"]),
        stochastic=obj["stochastic"],
        origin=obj.get("origin"),
    )


def _body_from_json(obj: Mapping[str, Any]) -> CostBody:
    return CostBody(
        population_id=obj["population_id"],
        primitive=obj["primitive"],
        n=obj["n"],
        parameters=tuple(
            ParameterScope(p["name"], p["scope"]) for p in obj["parameters"]
        ),
        state=tuple(_state_from_json(s) for s in obj["state"]),
        delays=tuple(
            DelayCost(d["port"], d["depth"], d["bytes"]) for d in obj["delays"]
        ),
        state_bytes=obj["state_bytes"],
        delay_bytes=obj["delay_bytes"],
    )


def _state_from_json(obj: Mapping[str, Any]) -> StateCost:
    word = obj.get("word_length")
    return StateCost(
        name=obj["name"],
        range=tuple(obj["range"]) if obj.get("range") is not None else None,
        word_length=(
            WordLength(word["w"], word["i"], word["f"], word["signed"])
            if word is not None
            else None
        ),
        # Optional in `net.plan.json`; missing means not assumed.
        assumed=obj.get("assumed", False),
    )


def _selection_from_json(obj: Mapping[str, Any]) -> ExplainSelection:
    return ExplainSelection(
        obj["strategy"],
        obj["reason"],
        tuple(
            ExplainCandidate(
                c["name"],
                c.get("time"),
                c.get("memory"),
                c.get("score"),
                c["feasible"],
                c["note"],
            )
            for c in obj["candidates"]
        ),
    )


# -- rendering it --------------------------------------------------------------------


def render(report: ExplainReport) -> list[str]:
    """The strategy choices, in the order the timestep runs them."""
    lines = [
        f"target python; {report.population_count} population(s) over "
        f"{report.depth} level(s), {report.block_count} block(s)",
    ]
    if report.costs_source is not None:
        note = f" ({report.costs_note})" if report.costs_note else ""
        lines.append(f"cost constants: {report.costs_source}{note}")

    for consumer in report.consumers:
        selection = consumer.selection
        lines.append(f"  {consumer.label}: {selection.strategy} — {selection.reason}")
        for candidate in selection.candidates:
            if candidate.feasible:
                # A feasible candidate always reached ranking with a cost, as
                # `selection.rank` asserts.
                assert candidate.time is not None
                assert candidate.memory is not None
                assert candidate.score is not None
                lines.append(
                    f"      {candidate.name:<7} {candidate.time * 1e6:8.2f} us  "
                    f"{candidate.memory:>9} B  score {candidate.score:.3f}"
                )
            else:
                lines.append(f"      {candidate.name:<7} filtered: {candidate.note}")

    lines.append(
        f"memory {report.memory_bytes:,} B at batch {report.batch}; "
        f"{report.statements_total:,} scalar statement(s)"
    )
    if report.cost_report is not None:
        lines.extend(_render_cost_report(report.cost_report))
    return lines


def _render_cost_report(cost_report: CostReport) -> list[str]:
    """One primitive header, then that primitive's population bodies."""
    lines = ["cost report:"]
    bodies_by_primitive: dict[str, list[CostBody]] = {}
    for body in cost_report.bodies:
        bodies_by_primitive.setdefault(body.primitive, []).append(body)

    for header in cost_report.headers:
        ops = ", ".join(
            f"{tier}={count}" for tier, count in sorted(header.op_counts.items())
        )
        sparsity = ", ".join(
            f"{port}={value}" for port, value in header.sparsity.items()
        )
        lines.append(
            f"  {header.name!r} ({', '.join(header.populations)}): "
            f"{header.register_count} register(s), {header.state_bits} bit(s); "
            f"ops: {ops or 'none'}; critical path {header.critical_path}; "
            f"rng taps {header.rng_taps}; output: {sparsity or 'none'}; "
            f"stochastic: {'yes' if header.stochastic else 'no'}; "
            f"origin: {header.origin or 'none'}"
        )
        for body in bodies_by_primitive.get(header.name, []):
            params = ", ".join(f"{p.name}={p.scope}" for p in body.parameters)
            states = "; ".join(
                f"{s.name} range={s.range} w={_word(s.word_length)}"
                f"{' (assumed)' if s.assumed else ''}"
                for s in body.state
            )
            delays = ", ".join(
                f"{d.port}@{d.depth} ({d.bytes:,} B)" for d in body.delays
            )
            lines.append(
                f"    {body.population_id} (n={body.n}): "
                f"parameters: {params or 'none'}; state: {states or 'none'}; "
                f"delays: {delays or 'none'}; "
                f"memory: {body.state_bytes:,} B state, "
                f"{body.delay_bytes:,} B delay history"
            )

    if cost_report.boundaries:
        lines.append("  boundaries:")
        for boundary in cost_report.boundaries:
            lines.append(
                f"    {boundary.name}: output recording "
                f"{boundary.output_rate_bytes:,} B/timestep"
            )
    return lines


def _word(word: WordLength | None) -> str:
    if word is None:
        return "n/a"
    return f"({word.w},{word.i},{word.f})"
