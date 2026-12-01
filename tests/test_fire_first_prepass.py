"""`fire_first_prepass` (opt-in): skipping the output-only pre-pass where not needed.

A fire-first (feedthrough-free) population that reads itself gets an output-only
pre-pass of `2n + 1` cycles per core per step (`structure.py::
core_needs_output_first_split`). Only an undelayed self-read needs it (the gather
consumes this step's output, which the pre-pass computes from the old state). The Norse
ALIF reads itself through a one-step `nir.Delay`, so there the pre-pass is pure cost
(799 -> 398 cycles/step at 2 cores, `event-wide`). With
`fire_first_prepass="undelayed"`, lowering clears `CorePlan.output_first_split` on every
core of a population with only delayed (or zero-weight undelayed) self-reads, which is
then wired like a LIF with a delayed self-loop. The default `"always"` leaves the plan
and RTL unchanged. RTL == plan: `hwsim/test_fire_first_prepass_verilator.py`.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import pytest

from nircast.diagnostics import NircastError
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import render_modules
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import WeightMemory
from nircast.targets.verilog.rtl_printer import print_module
from nircast.targets.verilog.structure import (
    core_cycles,
    core_has_undelayed_self_read,
    core_needs_output_first_split,
    event_list_plan,
    level_cycles,
    population_commits_early,
    source_n,
    timestep_cycle_ceiling,
)
from tests.test_verilog_overlap import PROFILE, chain_graph, normalized
from tests.test_verilog_resources import _assert_matches_rtl

STRATEGIES = ("dense-scan", "csr-scan", "event-driven", "event-wide")

#: name -> (kinds, chain_graph kwargs, the fire-first population's index, skips?)
SHAPES = {
    "alif_d1": (["lif", "alif", "lif"], {"recurrence": {1: 1}}, 1, True),
    "alif_d2": (["lif", "alif", "lif"], {"recurrence": {1: 2}}, 1, True),
    "alif_d3_first": (["alif", "lif"], {"recurrence": {0: 3}}, 0, True),
    "alif_d1_skip": (
        ["alif", "lif", "lif"], {"recurrence": {0: 1}, "skip": (0, 2, 1)}, 0, True,
    ),
    "alif_d2_back": (
        ["alif", "lif"], {"recurrence": {0: 2}, "back": (1, 0, 2)}, 0, True,
    ),
    "fli_d2": (["lif", "fli", "lif"], {"recurrence": {1: 2}}, 1, True),
    "alif_undelayed": (["lif", "alif", "lif"], {"recurrence": {1: 0}}, 1, False),
    "fli_undelayed": (["lif", "fli", "lif"], {"recurrence": {1: 0}}, 1, False),
}


def ff_plan(graph, strategy="dense-scan", cores=3, *, mode="undelayed", overlap=False,
            lists=False, probes=()):
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=8, max_width=48, probes=probes,
        strategy_overrides={"*": strategy}, profile=PROFILE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lower(graph, config, arch="cores", cores=cores, overlap=overlap,
                     event_lists=lists, fire_first_prepass=mode)


def _shape_graph(name: str):
    kinds, kw, _index, _skips = SHAPES[name]
    return chain_graph(kinds, **kw)


def _graded_ok(kinds: list[str], strategy: str) -> bool:
    # A graded population (fli) is never an event source.
    return not ("fli" in kinds and strategy.startswith("event"))


def _rendered(plan) -> dict[str, str]:
    return {k: print_module(m) for k, m in render_modules(plan).items()}


# -- the option ------------------------------------------------------------------


def test_an_unknown_value_is_refused() -> None:
    graph = normalized(chain_graph(["alif"], recurrence={0: 1}))
    with pytest.raises(NircastError) as exc:
        ff_plan(graph, mode="sometimes")
    assert exc.value.code == "unsupported-option"


def test_a_spatial_build_is_refused_by_name() -> None:
    graph = normalized(chain_graph(["alif"], recurrence={0: 1}))
    config = CompileConfig(target="verilog", domain="fixed", frac_bits=8, max_width=48)
    with pytest.raises(NircastError) as exc:
        lower(graph, config, arch="spatial", fire_first_prepass="undelayed")
    assert exc.value.code == "fire-first-prepass-needs-cores"


def test_the_target_option_is_declared_with_its_default() -> None:
    from nircast.targets.verilog import _OPTIONS

    (option,) = [o for o in _OPTIONS if o.name == "fire_first_prepass"]
    assert option.default == "always"
    assert set(option.choices) == {"always", "undelayed"}


def test_the_plan_records_the_mode_and_the_per_core_flag() -> None:
    graph = normalized(_shape_graph("alif_d1"))
    obj = ff_plan(graph).to_object()
    assert obj["fire_first_prepass"] == "undelayed"
    assert any(c["output_first_split"] is False for c in obj["cores"])
    default = ff_plan(graph, mode="always").to_object()
    assert default["fire_first_prepass"] == "always"
    assert all(c["output_first_split"] is True for c in default["cores"])


# -- which populations skip it ---------------------------------------------------


@pytest.mark.parametrize("cores", [1, 3, 4, 7])
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_only_a_delayed_self_read_skips_the_prepass(name: str, cores: int) -> None:
    kinds, kw, index, skips = SHAPES[name]
    cores = max(cores, len(kinds))
    graph = normalized(chain_graph(kinds, **kw))
    always = ff_plan(graph, cores=cores, mode="always")
    exact = ff_plan(graph, cores=cores)
    pid = next(c.population for c in always.cores if c.level == index)
    assert population_commits_early(always, pid), "the default runs the pre-pass"
    assert population_commits_early(exact, pid) is not skips
    flags = {c.output_first_split for c in exact.cores if c.population == pid}
    assert flags == {not skips}, "sibling cores agree"
    # Exactly `2n + 1` cycles per skipped core, nothing else.
    for a, e in zip(always.cores, exact.cores, strict=True):
        saved = 2 * a.n + 1 if (skips and a.population == pid) else 0
        assert core_cycles(a) - core_cycles(e) == saved, a.id
    if skips:
        assert sum(level_cycles(exact)) < sum(level_cycles(always))
        assert timestep_cycle_ceiling(exact) < timestep_cycle_ceiling(always)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("name", ["alif_undelayed", "fli_undelayed"])
def test_an_undelayed_self_read_keeps_byte_identical_rtl(
    name: str, strategy: str
) -> None:
    kinds, kw, _index, _skips = SHAPES[name]
    if not _graded_ok(kinds, strategy):
        pytest.skip("a graded population is never an event source")
    graph = normalized(chain_graph(kinds, **kw))
    assert _rendered(ff_plan(graph, strategy, 4)) == _rendered(
        ff_plan(graph, strategy, 4, mode="always")
    )


def test_a_network_without_a_fire_first_self_read_is_untouched() -> None:
    graph = normalized(chain_graph(["lif", "alif", "lif"], recurrence={0: 1}))
    exact = ff_plan(graph, cores=4)
    assert _rendered(exact) == _rendered(ff_plan(graph, cores=4, mode="always"))


def test_a_zero_weight_undelayed_column_is_not_an_undelayed_read() -> None:
    graph = normalized(_shape_graph("alif_undelayed"))
    plan = ff_plan(graph, "dense-scan", 3, mode="always")
    pid = next(c.population for c in plan.cores if c.level == 1)
    (core,) = [c for c in plan.cores if c.population == pid]
    n = source_n(plan)[pid]
    assert core_has_undelayed_self_read(core, n)
    port, memories = next(
        (p, ms) for p, ms in core.weight_memory.items()
        if any(m.source == pid for m in ms)
    )
    zeroed = tuple(
        replace(m, weights=tuple(tuple(0 for _ in row) for row in m.weights))
        if isinstance(m, WeightMemory) and m.source == pid else m
        for m in memories
    )
    core0 = replace(core, weight_memory={**core.weight_memory, port: zeroed})
    assert not core_has_undelayed_self_read(core0, n)
    assert core_needs_output_first_split(core0), "the default rule is structural"
    assert not core_needs_output_first_split(replace(core0, output_first_split=False))


@pytest.mark.parametrize("strategy", ["event-driven", "event-wide"])
def test_a_skipped_population_still_walks_lists(strategy: str) -> None:
    graph = normalized(_shape_graph("alif_d1"))
    exact = ff_plan(graph, strategy, 3, lists=True)
    always = ff_plan(graph, strategy, 3, lists=True, mode="always")
    walkers = len(event_list_plan(exact).walkers)
    assert walkers == len(event_list_plan(always).walkers) > 0


# -- the resource estimate stays exact -------------------------------------------


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("cores", [3, 5])
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("name", ["alif_d1", "alif_d2_back", "fli_d2", "alif_d1_skip"])
def test_the_resource_estimate_matches_the_emitted_rtl(
    name: str, strategy: str, cores: int, overlap: bool
) -> None:
    kinds, kw, _index, _skips = SHAPES[name]
    if not _graded_ok(kinds, strategy):
        pytest.skip("a graded population is never an event source")
    graph = normalized(chain_graph(kinds, **kw))
    plan = ff_plan(graph, strategy, cores, overlap=overlap)
    assert not any(core_needs_output_first_split(c) for c in plan.cores)
    _assert_matches_rtl(plan, (name, strategy, cores, overlap))
