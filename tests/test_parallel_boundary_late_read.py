"""A "parallel" input boundary read with a delay after level 0.

The boundary's delay chain (`bhist1..`) shifts once per step at the end of level 0, so a
reader at a later level (a population at level >= 1, an output boundary) finds the input
of `k` steps ago in `bhist{k+1}`, not `bhist{k}`. Structural and cost-model checks; the
RTL == plan check is `hwsim/test_input_delay_late_level_verilator.py`.
"""

from __future__ import annotations

import warnings

import nir
import numpy as np
import pytest

from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import render_modules
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import VerilogPlan
from nircast.targets.verilog.structure import (
    parallel_boundary_chain_depth,
    parallel_boundary_late_depths,
)
from tests.test_verilog_event_lists import assert_matches_rtl
from tests.test_verilog_overlap import PROFILE, _q, chain_graph, normalized
from tests.test_verilog_resources import _rtl_costs


def late_input_graph(delay: int) -> nir.NIRGraph:
    """`input -> p0 -> p1 -> p2` plus `input -> Delay(delay) -> Linear -> p2`: the last
    population (level 2) reads the input `delay` steps back."""
    graph = chain_graph(["lif", "lif", "lif"])
    n_last = graph.nodes["p2"].tau.shape[0]
    rng = np.random.default_rng(3)
    graph.nodes["iskd"] = nir.Delay(delay=np.full(12, delay))
    graph.nodes["isk"] = nir.Linear(weight=_q(rng.normal(0, 2.5, (n_last, 12))))
    graph.edges += [("input", "iskd"), ("iskd", "isk"), ("isk", "p2")]
    return graph


def late_plan(
    delay: int,
    arch: str,
    overrides: dict[str, str] | None = None,
    *,
    event_lists: bool = False,
    overlap: bool = False,
    probes: tuple[str, ...] = (),
) -> VerilogPlan:
    config = CompileConfig(
        target="verilog",
        domain="fixed",
        frac_bits=8,
        max_width=48,
        probes=probes,
        strategy_overrides=overrides or {},
        profile=PROFILE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lower(
            normalized(late_input_graph(delay)),
            config,
            arch=arch,
            cores=4 if arch == "cores" else None,
            overlap=overlap,
            event_lists=event_lists,
        )


@pytest.mark.parametrize("delay", [1, 2])
def test_the_late_read_and_the_chain_depth(delay: int) -> None:
    plan = late_plan(delay, "cores", {"*": "dense-scan", "input": "parallel"})
    assert parallel_boundary_late_depths(plan) == {"input": delay}
    assert parallel_boundary_chain_depth(plan, "input", delay) == delay + 1
    top = render_modules(plan)["net_top"]
    chain = {r.name for r in top.regs if r.name.startswith("bhist")}
    assert chain == {f"bhist{k}_input" for k in range(1, delay + 2)}


def test_overlap_and_level_0_reads_need_nothing() -> None:
    assert (
        parallel_boundary_late_depths(
            late_plan(1, "cores", {"*": "event-wide"}, overlap=True)
        )
        == {}
    )
    assert (
        parallel_boundary_late_depths(
            lower(
                normalized(chain_graph(["lif", "lif"], recurrence={0: 1})),
                CompileConfig(
                    target="verilog", domain="fixed", frac_bits=8, max_width=48
                ),
                arch="spatial",
            )
        )
        == {}
    )


@pytest.mark.parametrize("delay", [1, 2])
@pytest.mark.parametrize(
    ("overrides", "event_lists"),
    [
        ({"*": "dense-scan", "input": "parallel"}, False),
        ({"*": "csr-scan", "input": "parallel"}, False),
        ({"*": "event-wide"}, False),
        ({"*": "event-driven"}, False),
        ({"*": "event-wide"}, True),
        ({"*": "event-driven"}, True),
    ],
)
def test_cores_resource_estimate_matches_emitted_rtl(
    delay: int, overrides: dict[str, str], event_lists: bool
) -> None:
    plan = late_plan(delay, "cores", overrides, event_lists=event_lists)
    assert_matches_rtl(plan, (delay, overrides, event_lists))


@pytest.mark.parametrize("delay", [1, 2])
def test_spatial_resource_estimate_matches_emitted_rtl(delay: int) -> None:
    plan = late_plan(delay, "spatial")
    register_bits, logic_bits, _mul = _rtl_costs(plan)
    assert plan.resources.register_bits == register_bits
    assert dict(plan.resources.logic_bits) == logic_bits
