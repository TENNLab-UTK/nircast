"""The cost report (`analysis/cost_report.py`) and its `nircast explain` rendering
(`targets/python/report.py`).

Coverage: a cost report is produced for every primitive in the corpus. The header:
grouped by primitive name across every population sharing one. The body, per population:
parameter scope, state range/word-length, delay cost, and memory. Round-tripping:
`nircast explain build/` reads `net.plan.json` back with no compiler in the loop.
"""

from __future__ import annotations

import json

import pytest

from nircast.analysis.ranges import WordLength
from nircast.targets.base import CompileConfig
from nircast.targets.python.lower import lower
from nircast.targets.python.report import render, report_from_json, report_from_plan
from tests.corpus.networks import NETWORKS
from tests.corpus.networks.hairball import hairball
from tests.corpus.networks.shapes import delayed
from tests.test_fixed_domain import _li_graph
from tests.test_plan import _plan

# -- coverage -----------------------------------------


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_a_cost_report_is_produced_for_every_primitive_in_the_corpus(
    name: str,
) -> None:
    plan = _plan(NETWORKS[name])
    assert plan.cost_report is not None
    report = plan.cost_report
    assert report.bodies  # every population got a body
    reported = {header.name for header in report.headers}
    used = {body.primitive for body in report.bodies}
    assert used == reported
    # Every population is accounted for exactly once, under its own primitive's header.
    assert sorted(sum((h.populations for h in report.headers), ())) == sorted(
        b.population_id for b in report.bodies
    )


# -- the header --------------------------------------------------------------------


def test_the_header_groups_every_population_sharing_one_primitive() -> None:
    plan = _plan(lambda: hairball(form="population", n=8, delay=1))
    report = plan.cost_report
    assert report is not None
    # A recurrent population is one population, one primitive, one header.
    assert len(report.headers) == 1
    header = report.headers[0]
    assert header.populations == tuple(p.id for p in plan.populations)


def test_the_header_reports_register_count_and_op_tiers() -> None:
    plan = _plan(lambda: hairball(form="population", n=8, delay=1))
    assert plan.cost_report is not None
    header = plan.cost_report.headers[0]
    assert header.register_count >= 1
    assert sum(header.op_counts.values()) > 0
    assert header.critical_path > 0
    assert header.rng_taps == 0
    assert header.stochastic is False


def test_the_header_reports_event_or_continuous_per_output_port() -> None:
    plan = _plan(lambda: hairball(form="population", n=8, delay=1))
    assert plan.cost_report is not None
    header = plan.cost_report.headers[0]
    assert set(header.sparsity) == {"output"}
    assert header.sparsity["output"] in ("event", "continuous")


# -- the body ------------------------------------------------------------------------


def test_the_body_reports_a_delay_history_cost() -> None:
    plan = _plan(lambda: hairball(form="population", n=8, delay=(1, 5)))
    report = plan.cost_report
    assert report is not None
    body = report.bodies[0]
    assert body.delays
    assert body.delay_bytes > 0
    assert all(delay.depth > 0 and delay.bytes > 0 for delay in body.delays)


def test_a_population_with_no_delay_reports_no_delay_cost() -> None:
    plan = _plan(delayed, batch=1)
    report = plan.cost_report
    assert report is not None
    # `delayed()`'s delay sits on the input boundary, ahead of its one LIF population,
    # not on the population's output, so its body reports nothing to delay-size.
    (lif_body,) = report.bodies
    assert lif_body.delays == ()
    assert lif_body.delay_bytes == 0


def test_state_word_length_is_present_under_fixed_and_absent_under_float64() -> None:
    float_plan = lower(_li_graph(), CompileConfig(use_calibration=False))
    fixed_plan = lower(
        _li_graph(), CompileConfig(domain="fixed", use_calibration=False)
    )
    assert float_plan.cost_report is not None and fixed_plan.cost_report is not None
    float_body = float_plan.cost_report.bodies[0]
    fixed_body = fixed_plan.cost_report.bodies[0]
    assert all(s.word_length is None for s in float_body.state)
    assert all(isinstance(s.word_length, WordLength) for s in fixed_body.state)


def test_the_body_reports_parameter_scope() -> None:
    plan = _plan(lambda: hairball(form="population", n=8, delay=1))
    assert plan.cost_report is not None
    body = plan.cost_report.bodies[0]
    scopes = {p.name for p in body.parameters}
    assert scopes  # every declared parameter appears
    assert all(p.scope in ("uniform", "per_neuron") for p in body.parameters)


# -- boundaries ------------------------------------------------------------------------


def test_boundary_output_recording_is_reported_as_a_rate() -> None:
    plan = _plan(lambda: hairball(form="population", n=8, delay=1), batch=3)
    report = plan.cost_report
    assert report is not None
    assert len(report.boundaries) == 1
    boundary = report.boundaries[0]
    # 8 neurons * batch 3 * 8 bytes (float64) = 192 bytes/timestep.
    assert boundary.output_rate_bytes == 8 * 3 * 8


# -- rendering and round-tripping -----------------------------------------------------


def test_render_includes_the_cost_report() -> None:
    plan = _plan(lambda: hairball(form="population", n=8, delay=1))
    assert plan.cost_report is not None
    report = report_from_plan(plan)
    lines = render(report)
    text = "\n".join(lines)
    assert "cost report:" in text
    assert plan.cost_report.headers[0].name in text
    assert "boundaries:" in text


def test_the_cost_report_round_trips_through_json() -> None:
    plan = lower(_li_graph(), CompileConfig(domain="fixed", use_calibration=False))
    obj = json.loads(plan.to_json())
    from_plan = report_from_plan(plan)
    from_json = report_from_json(obj)
    assert render(from_plan) == render(from_json)
