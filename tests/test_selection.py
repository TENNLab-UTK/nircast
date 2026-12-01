"""The cost model's arithmetic, the constraint filter, and calibration.

Nothing here times anything except calibration's shape check. Wall-clock benchmarks stay
out of the automated gate: runners have variable load and heterogeneous hardware, and a
flaky gate gets ignored. What is asserted is deterministic: the model is monotone in the
quantities it claims, constraints filter before objectives rank, an override reaches the
ranking and not the filter, and calibration resolves in the documented order.

The constants are injected in the model tests rather than loaded, so a machine with
unusually fast numpy cannot turn a statement about the model's shape into one about the
hardware.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import nir
import pytest

from nircast.diagnostics import NircastError, NircastWarning, collect
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.python import lower
from nircast.targets.python.costs import (
    CACHE_ENV,
    Costs,
    cache_path,
    calibrate,
    load_costs,
    machine_key,
    shipped_costs,
)
from nircast.targets.python.plan import (
    BlockPlan,
    ExpandedMatvec,
    MatvecStep,
    PythonPlan,
    Selection,
)
from nircast.targets.python.selection import (
    OBJECTIVES,
    Cost,
    matvec_cost,
    rank,
    scalar_body_cost,
    ufunc_cost,
)
from tests.corpus.networks import NETWORKS, hairball

#: Round numbers, so an expected ordering can be read off the test rather than computed.
FIXED = Costs(
    numpy_call=1e-6,
    ufunc_elem=1e-9,
    gather_call=3e-6,
    gather_nnz=1e-9,
    gemm_call=2e-6,
    gemm_flop=1e-11,
    gemm_flop_batched=5e-12,
    scalar_op=1e-8,
    list_load=1e-7,
    list_load_elem=1e-9,
    list_store=1e-7,
    list_store_elem=1e-8,
    memory_bandwidth=1e10,
)


#: `mixed_net`'s `IntegerLIF` triggers the unconditional warning[narrowing-int-port];
#: tests using it just want the plan.
_EXPECTED_LOWERING_WARNINGS = ("narrowing-int-port",)


def _plan(builder: Callable[[], nir.NIRGraph], **config: object) -> PythonPlan:
    config.setdefault("use_calibration", False)
    with collect():
        graph = normalize(import_graph(builder()))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", NircastWarning)
        plan = lower(graph, CompileConfig(**config))  # type: ignore[arg-type]
    for warning in caught:
        message = str(warning.message)
        if any(f"warning[{code}]" in message for code in _EXPECTED_LOWERING_WARNINGS):
            continue
        warnings.warn_explicit(
            warning.message, warning.category, warning.filename, warning.lineno
        )
    return plan


# -- the ranking, which is where filter-then-rank actually happens ---------------------


def test_a_filtered_candidate_never_wins_however_cheap_it_is() -> None:
    """A filtered candidate never wins, however cheap.

    The filtered candidate here is ten times cheaper on both axes. An implementation
    that expresses a constraint as a large cost term rather than a filter passes the
    other tests in this file and fails this one.
    """
    entries: list[tuple[str, Cost | None, str | None]] = [
        ("cheap", Cost(1e-9, 8), "a constraint removed it"),
        ("array", Cost(1e-6, 4096), None),
    ]
    winner, reason, records = rank(entries, "balanced")
    assert winner == "array"
    assert "cheap" not in reason
    filtered = next(record for record in records if record[0] == "cheap")
    assert filtered[2] is False and filtered[3]
    assert filtered[4] is None, "a rank it never entered would be a fiction"


def test_normalization_makes_every_score_a_ratio_to_the_best() -> None:
    entries: list[tuple[str, Cost | None, str | None]] = [
        ("a", Cost(1e-6, 100), None),
        ("b", Cost(2e-6, 400), None),
    ]
    _, _, records = rank(entries, "balanced")
    scores = {name: score for name, _, _, _, score in records}
    # a: 0.5*1 + 0.5*1 = 1. b: 0.5*2 + 0.5*4 = 3.
    assert scores["a"] == pytest.approx(1.0)
    assert scores["b"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("objective", "expected"),
    [("speed", "fast"), ("memory", "small"), ("balanced", "fast")],
)
def test_the_presets_trade_the_axes_they_are_named_for(
    objective: str, expected: str
) -> None:
    """`fast` is 4x quicker and 2x larger: `balanced` keeps it, `memory` does not."""
    entries: list[tuple[str, Cost | None, str | None]] = [
        ("fast", Cost(1e-6, 2000), None),
        ("small", Cost(4e-6, 1000), None),
    ]
    winner, _, _ = rank(entries, objective)
    assert winner == expected


def test_a_tie_breaks_by_candidate_order_and_stays_there() -> None:
    """Identical input, byte-identical output. A float tie is still input."""
    entries: list[tuple[str, Cost | None, str | None]] = [
        ("first", Cost(1e-6, 64), None),
        ("second", Cost(1e-6, 64), None),
    ]
    assert all(rank(entries, "balanced")[0] == "first" for _ in range(5))
    flipped = list(reversed(entries))
    assert rank(flipped, "balanced")[0] == "second"


def test_an_unknown_objective_is_rejected_rather_than_defaulted() -> None:
    with pytest.raises(ValueError, match="unknown objective"):
        rank([("array", Cost(1.0, 1), None)], "cheapest")
    assert set(OBJECTIVES) == {"speed", "balanced", "memory"}


def test_every_preset_weight_vector_sums_to_one() -> None:
    """Otherwise the scores are not comparable across objectives, and `explain` lies."""
    for weights in OBJECTIVES.values():
        assert sum(weights) == pytest.approx(1.0)


# -- the model's shape -----------------------------------------------------------------


def test_the_sparse_kernel_grows_with_nonzeros_and_dense_does_not() -> None:
    """The dense/sparse decision rests on this."""
    sparse = [matvec_cost("sparse", 64, 64, nnz, 1, FIXED, 8).time for nnz in (8, 800)]
    dense = [matvec_cost("dense", 64, 64, nnz, 1, FIXED, 8).time for nnz in (8, 800)]
    assert sparse[1] > sparse[0]
    assert dense[1] == dense[0]


def test_a_dense_kernel_stores_the_whole_matrix_and_a_sparse_one_does_not() -> None:
    assert matvec_cost("dense", 100, 100, 10, 1, FIXED, 8).memory == 100 * 100 * 8
    assert matvec_cost("sparse", 100, 100, 10, 1, FIXED, 8).memory < 100 * 100 * 8


def test_each_kernel_is_priced_with_its_own_fixed_cost() -> None:
    """Each kernel's fixed cost is wired to the kernel it measures.

    The ordering assertion on the shipped values does not catch a `dense` branch reading
    `numpy_call`; this does, by making each constant separately enormous and checking
    that the right cost moves.
    """
    base = {**asdict(FIXED), "numpy_call": 0.0, "gemm_call": 0.0, "gather_call": 0.0}
    huge = 1.0

    gemm_heavy = Costs(**{**base, "gemm_call": huge})
    assert matvec_cost("dense", 8, 8, 8, 1, gemm_heavy, 8).time >= huge
    assert matvec_cost("sparse", 8, 8, 8, 1, gemm_heavy, 8).time < huge

    gather_heavy = Costs(**{**base, "gather_call": huge})
    assert matvec_cost("sparse", 8, 8, 8, 1, gather_heavy, 8).time >= huge
    assert matvec_cost("dense", 8, 8, 8, 1, gather_heavy, 8).time < huge

    ufunc_heavy = Costs(**{**base, "numpy_call": huge})
    assert matvec_cost("dense", 8, 8, 8, 1, ufunc_heavy, 8).time < huge
    assert matvec_cost("sparse", 8, 8, 8, 1, ufunc_heavy, 8).time < huge


def test_a_batched_gemm_costs_less_per_column_than_the_first() -> None:
    """Batching is a throughput win on dense blocks, and the model says so.

    One coefficient scaled by `batch` mispredicts (by 84% at n=64, B=8), so BLAS has its
    own batched slope.
    """
    one = matvec_cost("dense", 64, 64, 64, 1, FIXED, 8).time
    eight = matvec_cost("dense", 64, 64, 64, 8, FIXED, 8).time
    per_column = (eight - one) / 7
    assert per_column < (one - FIXED.gemm_call)


def test_the_model_is_linear_in_calls_and_in_statements() -> None:
    assert ufunc_cost(2, 8, 1, FIXED) == pytest.approx(2 * ufunc_cost(1, 8, 1, FIXED))
    assert scalar_body_cost(200, FIXED) == pytest.approx(
        2 * scalar_body_cost(100, FIXED)
    )


def test_array_cost_is_flat_in_width_and_scalar_cost_is_not() -> None:
    """Array cost is flat in width and scalar cost is not, so a crossover exists.

    Array work is per call; scalar work is per call times neurons. If both scaled the
    same way, one strategy would always win and the other would be dead code.
    """
    calls = 20
    array = [ufunc_cost(calls, n, 1, FIXED) for n in (4, 400)]
    scalar = [scalar_body_cost(calls * n, FIXED) for n in (4, 400)]
    assert array[1] / array[0] < 1.5, "flat in width"
    assert scalar[1] / scalar[0] == pytest.approx(100.0), "linear in width"
    assert scalar[0] < array[0] and scalar[1] > array[1], "they cross"


# -- constraints, on real plans --------------------------------------------------------


def test_the_statement_cap_filters_scalar_and_says_by_how_much() -> None:
    """The cap, as a constraint rather than a cost term."""
    plan = _plan(NETWORKS["lif_chain"], max_statements=10)
    for population in plan.populations:
        assert population.selection.strategy == "array"
        scalar = population.selection.by_name("scalar")
        assert scalar is not None and not scalar.feasible
        assert "--max-statements" in scalar.note and "10" in scalar.note


def test_the_cap_is_local_so_one_population_cannot_move_another() -> None:
    """A population's eligibility depends only on itself.

    `mixed_net` has three populations of different sizes. Raising the cap to exactly one
    population's requirement must leave the others' decisions alone; a greedily
    allocated global budget would let an edit to one flip a strategy somewhere else.
    """
    plan = _plan(NETWORKS["mixed_net"])
    counts = sorted(p.statements for p in plan.populations)
    assert len(set(counts)) > 1, "the fixture has populations of different sizes"

    smallest = min(counts)
    tight = _plan(NETWORKS["mixed_net"], max_statements=smallest)
    strategies = {p.id: p.selection.strategy for p in tight.populations}
    assert "scalar" in strategies.values(), "the one that fits still fits"
    assert "array" in strategies.values(), "the ones that do not, do not"


def test_a_pin_the_cap_rejected_is_an_error_not_a_downgrade() -> None:
    """An override reaches the ranking, never the filter.

    Silently handing back array mode would make `--pin` a suggestion, and a benchmark
    written against it would measure something other than what its author asked for.
    """
    with pytest.raises(NircastError) as caught:
        _plan(
            NETWORKS["lif_chain"],
            max_statements=10,
            strategy_overrides={"*": "scalar"},
        )
    assert caught.value.code == "infeasible-strategy"
    assert "--max-statements" in str(caught.value)


def test_deterministic_removes_the_multithreaded_kernel() -> None:
    """`float64` varies in the last ulp across BLAS thread counts.

    Dense goes through a multithreaded GEMM whose summation order varies; the CSR kernel
    sums in index order and does not. So determinism is a constraint that removes a
    candidate, not a preference that discourages it.
    """
    plan = _plan(
        lambda: hairball(n=8),
        deterministic=True,
        strategy_overrides={"*": "array"},
    )
    for population in plan.populations:
        assert population.selection.strategy == "array"
    seen = _kernel_selections(plan)
    assert seen, "the fixture has matrices"
    for selection in seen:
        assert selection.strategy == "sparse"
        dense = selection.by_name("dense")
        assert dense is not None and not dense.feasible
        assert "deterministic" in dense.note


def test_a_memory_cap_filters_a_candidate_that_would_not_fit() -> None:
    plan = _plan(
        lambda: hairball(n=8), memory_cap=512, strategy_overrides={"*": "array"}
    )
    filtered = [
        candidate
        for selection in _kernel_selections(plan)
        for candidate in selection.candidates
        if not candidate.feasible
    ]
    assert filtered, "a 512-byte budget removes something"
    assert all("--memory-cap" in candidate.note for candidate in filtered)


def _kernel_selections(plan: PythonPlan) -> list[Selection]:
    found: list[Selection] = []
    for block in plan.blocks:
        if not isinstance(block, BlockPlan):
            continue
        if isinstance(block.read, ExpandedMatvec):
            found.append(block.read.kernel.selection)
        for step in block.steps:
            if isinstance(step, MatvecStep):
                found.append(step.kernel.selection)
    return found


# -- the two override conflict rules ---------------------------------------------------


def test_a_pinned_kernel_promotes_its_population_and_names_the_pin() -> None:
    """Pinning a block kernel promotes its population to array mode, visibly.

    The kernel exists only in array mode, so the implication is unambiguous, but the
    promotion must be visible or `explain` shows a choice with no author.
    """
    plan = _plan(NETWORKS["lif_chain"], strategy_overrides={"b0": "sparse"})
    consumer = next(p for p in plan.populations if p.id.startswith("nir.lif"))
    assert consumer.selection.strategy == "array"
    # The kernel key, not the block key: a block may hold several matrices and the
    # message should name the one the user pinned.
    assert "forced by strategy override on 'b0.s0'" in consumer.selection.reason


def test_pinning_both_tiers_in_contradiction_is_an_error() -> None:
    """Contradictory pins on both tiers have no defensible winner, so neither wins."""
    with pytest.raises(NircastError) as caught:
        _plan(
            NETWORKS["lif_chain"],
            strategy_overrides={"nir.lif@L0": "scalar", "b0": "sparse"},
        )
    assert caught.value.code == "conflicting-strategy"
    message = str(caught.value)
    assert "'b0.s0'" in message and "scalar" in message


def test_the_wildcard_is_filtered_by_candidate_set_not_validated_against_it() -> None:
    """`{"*": "dense"}` is a statement about kernels and must not error on populations.

    An explicit key naming an unknown strategy is still an error, because there the user
    named this decision.
    """
    plan = _plan(NETWORKS["lif_chain"], strategy_overrides={"*": "dense"})
    for population in plan.populations:
        assert population.selection.strategy in ("array", "scalar")

    with pytest.raises(NircastError) as caught:
        _plan(NETWORKS["lif_chain"], strategy_overrides={"nir.lif@L0": "sparse"})
    assert caught.value.code == "unknown-strategy"


def test_a_population_override_is_addressable_by_key_and_by_id() -> None:
    by_key = _plan(NETWORKS["lif_chain"], strategy_overrides={"p0": "array"})
    by_id = _plan(NETWORKS["lif_chain"], strategy_overrides={"nir.lif@L0": "array"})
    for plan in (by_key, by_id):
        assert plan.populations[0].selection.strategy == "array"
        assert plan.populations[0].selection.reason == "override"


# -- calibration -----------------------------------------------------------------------


def test_the_shipped_constants_are_present_and_physical() -> None:
    """A shipped default that is zero or negative would silently disable a term."""
    costs = shipped_costs()
    for field, value in asdict(costs).items():
        assert value >= 0.0, field
    assert costs.numpy_call > 0 and costs.scalar_op > 0
    assert costs.memory_bandwidth > 1e8
    # Three different kernels with three fixed costs: collapsing them into one made the
    # selector pick dense for a 12x12 boundary matrix that measured slower than the
    # gather.
    assert costs.numpy_call < costs.gemm_call < costs.gather_call


def test_costs_resolve_shipped_then_cached_then_explicit(tmp_path: Path) -> None:
    """Costs resolve shipped, then cached, then explicit, and a fallback is noted."""
    cache = tmp_path / "cache"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(CACHE_ENV, str(cache))

        costs, provenance = load_costs()
        assert provenance.source == "shipped"
        assert provenance.note and "nircast calibrate" in provenance.note

        measured = Costs(**{**asdict(costs), "numpy_call": 4.2e-6})
        written = cache_path()
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_text(measured.to_json())

        cached, provenance = load_costs()
        assert provenance.source == "calibrated"
        assert cached.numpy_call == 4.2e-6

        ignored, provenance = load_costs(use_calibration=False)
        assert provenance.source == "shipped"
        assert ignored.numpy_call != 4.2e-6

        explicit = tmp_path / "mine.json"
        explicit.write_text(Costs(**{**asdict(costs), "numpy_call": 9e-6}).to_json())
        chosen, provenance = load_costs(explicit)
        assert provenance.source == "file" and chosen.numpy_call == 9e-6


def test_a_cache_for_another_machine_is_not_used(tmp_path: Path) -> None:
    """The key is what stops a laptop's numbers from predicting a cluster node's."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(CACHE_ENV, str(tmp_path))
        stranger = cache_path("0000000000000000")
        stranger.parent.mkdir(parents=True, exist_ok=True)
        stranger.write_text(shipped_costs().to_json())

        _, provenance = load_costs()
        assert provenance.source == "shipped"
        assert provenance.key == machine_key() != "0000000000000000"


def test_an_incomplete_constants_file_is_rejected_by_name(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"numpy_call": 1e-6}))
    with pytest.raises(ValueError, match="missing"):
        load_costs(broken)

    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps({**asdict(shipped_costs()), "warp_factor": 9}))
    with pytest.raises(ValueError, match="unknown cost constants"):
        load_costs(extra)


def test_calibrate_measures_and_caches(tmp_path: Path) -> None:
    """Calibration produces finite positive numbers and writes them where `load_costs`
    looks.

    A measured constant is machine-specific, so only the shape is asserted, never a
    value.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(CACHE_ENV, str(tmp_path))
        costs, written = calibrate(quick=True)
        assert written is not None and written.exists()
        assert written == cache_path()

        for field, value in asdict(costs).items():
            assert math.isfinite(value) and value >= 0.0, field
        assert costs.numpy_call > 0.0
        assert costs.scalar_op > 0.0

        reloaded, provenance = load_costs()
        assert provenance.source == "calibrated"
        assert reloaded == costs


def test_the_plan_records_where_its_constants_came_from() -> None:
    """The plan records where its cost constants came from."""
    plan = _plan(NETWORKS["lif_chain"])
    assert plan.costs is not None
    assert plan.costs.source == "shipped"
    assert plan.costs.key == machine_key()

    recorded = json.loads(plan.to_json())["costs"]
    assert recorded["source"] == "shipped"
    assert recorded["digest"] == shipped_costs().digest
