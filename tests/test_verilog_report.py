"""`nircast explain`'s Verilog report (`targets/verilog/report.py`) and the per-core
traversal-cost estimate (`activity_cost.py`).
"""

from __future__ import annotations

import json
import math

import numpy as np

from nircast.activity import ActivityLog
from nircast.targets.verilog.activity_cost import estimate_traversal_costs
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import EventWeightMemory
from nircast.targets.verilog.report import render, report_from_json, report_from_plan
from tests.test_verilog_interp import (
    _lif_graph,
    _matrix_lif_graph,
    _pool_matrix_lif_graph,
)
from tests.test_verilog_lower import _config
from tests.test_verilog_lower_cores import (
    _A_PROFILE,
    _continuous_source_matrix_graph,
    _event_matrix_between_populations_graph,
)


def _fired_log(
    source: str, n: int, *, T: int = 6, rate: float, seed: int = 0,
) -> ActivityLog:
    rng = np.random.default_rng(seed)
    fired = (rng.random((T, n, 1)) < rate).astype(np.int64)
    return ActivityLog(arrays={f"{source}.fired": fired}, inputs=frozenset())


# -- report_from_plan / report_from_json / render ------------------------------------


def test_report_from_plan_and_from_json_agree() -> None:
    graph = _matrix_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=2)
    live = report_from_plan(plan)
    from_disk = report_from_json(json.loads(plan.to_json()))
    assert live.population_count == from_disk.population_count == 1
    assert live.options == from_disk.options
    assert live.weight_traversal == from_disk.weight_traversal == {"dense-scan": 2}
    assert from_disk.spike_history is None
    assert live.depth == from_disk.depth
    assert live.resources == from_disk.resources


def test_render_runs_on_both_report_shapes_without_crashing() -> None:
    graph = _matrix_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=2)
    assert render(report_from_plan(plan))
    assert render(report_from_json(json.loads(plan.to_json())))


# -- event-driven traversal: estimate_traversal_costs ---------------------------------


def test_no_matrix_blocks_gives_an_empty_tuple() -> None:
    graph = _lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=2)
    assert estimate_traversal_costs(plan, None) == ()


def test_dense_scan_baseline_is_real_with_no_profile_at_all() -> None:
    """`dense_scan_cycles` needs no profile: always computed, always an int.

    Left at the dense-scan default (no `--pin`). The fixture's matrix source (`lif1`) is
    event-eligible and unfused, so with no profile this exercises the "no --profile
    given" reason, not the eligibility reasons (checked first) the other tests cover.
    """
    graph = _event_matrix_between_populations_graph()
    plan = lower(graph, _config(), arch="cores", cores=2)
    [core] = [c for c in plan.cores if c.weight_memory.get("input")]
    [memory] = core.weight_memory["input"]
    [estimate] = [
        e for e in estimate_traversal_costs(plan, None) if e.port == "input"
    ]
    assert estimate.core_id == core.id
    assert estimate.realized_as == "dense-scan"
    assert estimate.dense_scan_cycles == (memory.source_width + 1) * core.n
    assert estimate.event_driven_cycles is None
    assert estimate.event_driven_unavailable_reason == "no --profile given"


def test_boundary_source_is_reported_as_ineligible() -> None:
    """`_matrix_lif_graph`'s matrix reads a boundary (`input`), not a population, so
    event-driven never applies (no `fired` to gate a queue on).
    """
    graph = _matrix_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=1)
    log = _fired_log("input", n=3, rate=0.5)
    [estimate] = estimate_traversal_costs(plan, log)
    assert estimate.event_driven_cycles is None
    reason = estimate.event_driven_unavailable_reason or ""
    assert "continuous or a boundary" in reason


def test_continuous_population_source_is_reported_as_ineligible() -> None:
    """Two populations (`li`, `lif`), so `cores=2` is the minimum legal budget
    (`_allocate_cores` needs at least one core per population).
    """
    graph = _continuous_source_matrix_graph()
    plan = lower(graph, _config(), arch="cores", cores=2)
    [estimate] = estimate_traversal_costs(plan, None)
    assert estimate.source.startswith("nir.li")
    assert estimate.event_driven_cycles is None
    reason = estimate.event_driven_unavailable_reason or ""
    assert "continuous or a boundary" in reason


def test_fused_block_is_reported_as_ineligible_even_with_an_event_source() -> None:
    """A block reading a promoted pool is ineligible, even when the pool's input spikes.

    `_pool_matrix_lif_graph`'s `lif2`-feeding block reads the promoted pool as its
    source. A pool's output is multi-valued (an average/sum, never a binary spike),
    which refuses event-driven traversal. `cores=3`: the promoted pool needs its own
    core.
    """
    graph = _pool_matrix_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=3)
    l2_cores = [c for c in plan.cores if c.weight_memory.get("input")]
    assert l2_cores, "the fixture produced no core reading the promoted pool"
    estimates = estimate_traversal_costs(plan, None)
    fused = [e for e in estimates if e.core_id == l2_cores[0].id]
    assert fused
    for estimate in fused:
        assert estimate.event_driven_cycles is None
        assert estimate.event_driven_unavailable_reason == (
            "source is a promoted pool (Pool2dStage); its own output is never "
            "binary, so event-driven traversal does not apply"
        )


def test_profile_present_but_missing_the_trace() -> None:
    graph = _event_matrix_between_populations_graph()
    plan = lower(
        graph, _config(profile=_A_PROFILE), arch="cores", cores=2,
    )
    log = _fired_log("some-other-population", n=3, rate=0.5)
    [estimate] = [
        e for e in estimate_traversal_costs(plan, log) if e.port == "input"
    ]
    assert estimate.event_driven_cycles is None
    assert (
        estimate.event_driven_unavailable_reason == "source not probed in this profile"
    )


def test_event_driven_estimate_matches_the_formula_exactly() -> None:
    """Reproduces `activity_cost.py`'s formula by hand.

    `ceil(activity * nnz_core + overhead * spikes)`, `overhead = 1`,
    `spikes = activity * n_src`, with no further `/ cores` (a per-core row's `nnz` is
    already that core's share). `memory.source` is a normalized population id (e.g.
    `"nir.lif@L0"`), not the original node name (`"lif1"`), so it is looked up.
    """
    graph = _event_matrix_between_populations_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=2,
    )
    core = next(c for c in plan.cores if c.weight_memory.get("input"))
    [memory] = core.weight_memory["input"]
    assert isinstance(memory, EventWeightMemory)

    rate = 0.4
    log = _fired_log(memory.source, n=3, rate=rate, seed=7)
    activity = float(log.arrays[f"{memory.source}.fired"].mean())
    n_src = 3
    expected = math.ceil(activity * memory.nnz + activity * n_src)

    [estimate] = [
        e for e in estimate_traversal_costs(plan, log)
        if e.core_id == core.id and e.port == "input"
    ]
    assert estimate.realized_as == "event-driven"
    assert estimate.event_driven_cycles == expected
    assert estimate.event_driven_unavailable_reason is None
    assert estimate.dense_scan_cycles == (memory.source_width + 1) * core.n


def test_a_population_split_across_cores_gets_one_row_per_core() -> None:
    """`cores=3` is the smallest budget that splits `lif2` (`n2=2`) across two cores.

    The fixture's weight/bias arrays are hardcoded to its default `n1`/`n2`, so the
    sizes cannot simply be increased.
    """
    graph = _event_matrix_between_populations_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=3,
    )
    cores_with_input = [c for c in plan.cores if c.weight_memory.get("input")]
    assert len(cores_with_input) >= 2, "the fixture did not split lif2 across cores"
    [any_memory] = cores_with_input[0].weight_memory["input"]
    log = _fired_log(any_memory.source, n=3, rate=0.5)
    rows = [e for e in estimate_traversal_costs(plan, log) if e.port == "input"]
    assert len(rows) == len(cores_with_input)
    assert {e.core_id for e in rows} == {c.id for c in cores_with_input}


# -- wired through report.py -------------------------------------------------------


def test_report_from_plan_carries_traversal_estimates() -> None:
    graph = _event_matrix_between_populations_graph()
    plan = lower(graph, _config(), arch="cores", cores=2)
    report = report_from_plan(plan)
    assert report.traversal_estimates is not None
    assert len(report.traversal_estimates) == 1
    lines = render(report)
    assert any("traversal cost estimates" in line for line in lines)
    assert any("dense-scan" in line and "n/a (no --profile given)" in line
                for line in lines)


def test_report_from_json_has_no_traversal_estimates_and_render_notes_it() -> None:
    graph = _matrix_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=2)
    report = report_from_json(json.loads(plan.to_json()))
    assert report.traversal_estimates is None
    lines = render(report)
    assert any(
        "traversal cost estimates: n/a" in line for line in lines
    )
