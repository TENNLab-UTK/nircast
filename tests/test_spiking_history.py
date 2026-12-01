"""Banked spiking history (`spiking_history=memory|auto`, opt-in, arch='cores').

An event-classified (1-bit) population that no event block reads may take the `"memory"`
realization: its producer writes one bit per committed row into the banked reads ring
buffer (`D + 2` slots) and every reader uses the memory-source read, instead of one
flip-flop per neuron (`out_<i>`), the top-level `hist0..histD` copy and a whole-bus
select per reader. Structural and cost-model checks, no simulator: the option and its
eligibility rule (`structure.py::history_realization_by_source` /
`spiking_history_bus_readers`), the named refusals and warning, the plan record, the
default being byte-identical, cycle neutrality, and `resources.py` matching the emitted
RTL. The RTL == plan checks are `hwsim/test_spiking_history_verilator.py` (they import
the builders below).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import nir
import pytest

import nircast
from nircast.diagnostics import NircastError
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import render_modules
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import VerilogPlan
from nircast.targets.verilog.rtl_printer import print_module
from nircast.targets.verilog.structure import (
    SPIKING_HISTORY_AUTO_MIN_N,
    history_realization_by_source,
    level_cycles,
    output_wired_sources,
    spiking_history_bus_readers,
    timestep_cycle_ceiling,
)
from tests.test_conv_lanes import conv_lane_net, lane_plan
from tests.test_verilog_overlap import chain_graph, normalized
from tests.test_verilog_resources import _assert_matches_rtl

PROFILE = Path("activity.npz")  # presence-only


def spiking_plan(
    graph: nir.NIRGraph | PopulationGraph,
    strategy: str | dict[str, str] = "dense-scan",
    cores: int = 3,
    *,
    spiking_history: str = "memory",
    overlap: bool = False,
    event_lists: bool = False,
    probes: tuple[str, ...] = (),
) -> VerilogPlan:
    population_graph = (
        graph if isinstance(graph, PopulationGraph) else normalized(graph)
    )
    overrides = {"*": strategy} if isinstance(strategy, str) else dict(strategy)
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=8, max_width=48, probes=probes,
        strategy_overrides=overrides, profile=PROFILE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lower(
            population_graph, config, arch="cores", cores=cores, overlap=overlap,
            event_lists=event_lists, spiking_history=spiking_history,
        )


def probed_spiking_plan(
    graph: PopulationGraph, strategy: str | dict[str, str], cores: int, **kw
) -> tuple[VerilogPlan, tuple[str, ...]]:
    """`spiking_plan` with every state of every population compiled in as a probe."""
    plan0 = spiking_plan(graph, strategy, cores, **kw)
    node_of: dict[str, str] = {}
    for name, (pid, *_rest) in graph.identity_map().items():
        node_of.setdefault(pid, name)
    specs, probes = [], []
    for core in {c.population: c for c in plan0.cores}.values():
        for name in sorted(core.state_widths):
            specs.append(f"{node_of[core.population]}.{name}")
            probes.append(f"{core.population}.{name}")
    plan = spiking_plan(graph, strategy, cores, probes=tuple(specs), **kw)
    return plan, tuple(probes)


def banked(plan: VerilogPlan) -> list[str]:
    """The event-classified populations normalization banked."""
    c1 = history_realization_by_source(plan)
    return sorted(
        pid for pid, cs in plan.cores_by_population().items()
        if cs[0].is_event and c1.get(pid) == "memory"
    )


def _hash(plan: VerilogPlan) -> str:
    import hashlib

    h = hashlib.sha256()
    for name, module in sorted(render_modules(plan).items()):
        h.update(name.encode())
        h.update(print_module(module).encode())
    return h.hexdigest()


#: name -> (kinds, chain_graph kwargs, strategy, cores, overlap). Every reader is
#: dense/csr (no event block), so every spiking population is eligible.
CHAIN_CASES: dict[str, tuple[list[str], dict, str | dict[str, str], int, bool]] = {
    "two_level_dense_history": (["lif", "lif"], {}, "dense-scan", 2, False),
    "two_level_csr_c3": (["lif", "lif"], {}, "csr-scan", 3, False),
    "self_loop_d0": (["lif", "lif"], {"recurrence": {0: 0}}, "dense-scan", 2, False),
    "self_loop_d1": (["lif", "lif"], {"recurrence": {0: 1}}, "csr-scan", 3, False),
    "self_loop_d3": (["lif", "lif"], {"recurrence": {1: 3}}, "dense-scan", 4, False),
    "skip_d0": (["lif", "lif", "lif"], {"skip": (0, 2, 0)}, "csr-scan", 3, False),
    "skip_d2": (
        ["lif", "lif", "lif"], {"skip": (0, 2, 2), "recurrence": {1: 2}},
        "dense-scan", 5, False,
    ),
    "back_edge_d2": (["lif", "lif"], {"back": (1, 0, 2)}, "dense-scan", 3, False),
    "input_skip": (
        ["lif", "lif", "lif"], {"input_skip": True}, "csr-scan", 4, False,
    ),
    "fire_first_d0": (
        ["lif", "alif", "lif"], {"recurrence": {1: 0}}, "csr-scan", 3, False,
    ),
    "fire_first_d1": (
        ["lif", "alif", "lif"], {"recurrence": {1: 1}}, "dense-scan", 4, False,
    ),
    "fire_first_d2": (
        ["lif", "alif", "lif"], {"recurrence": {1: 2}}, "dense-scan", 5, False,
    ),
    "overlap_two_level": (["lif", "lif"], {}, "dense-scan", 2, True),
    "overlap_skip_csr": (
        ["lif", "lif", "lif", "lif"], {"skip": (0, 3, 0)}, "csr-scan", 4, True,
    ),
    "overlap_delayed_skip": (
        ["lif", "lif", "lif", "lif"], {"skip": (0, 2, 2), "recurrence": {1: 2}},
        "dense-scan", 6, True,
    ),
    "overlap_back_edge": (["lif", "lif"], {"back": (1, 0, 2)}, "dense-scan", 3, True),
    "overlap_fire_first_d0": (
        ["lif", "alif", "lif"], {"recurrence": {1: 0}}, "csr-scan", 3, True,
    ),
    "overlap_fire_first_d2": (
        ["lif", "alif", "lif"], {"recurrence": {1: 2}}, "dense-scan", 5, True,
    ),
}

#: Mixed: some blocks event-wide/event-driven (their spiking sources keep the bus, the
#: others are banked), with and without event lists (an `evl_*` producer beside a
#: banked population).
MIXED_CASES: dict[str, tuple[list[str], dict, dict[str, str], int, bool, bool]] = {
    "mixed_search": (
        ["lif", "lif", "lif"], {"recurrence": {1: 1}},
        {"*": "csr-scan", "b1": "event-wide"}, 3, False, False,
    ),
    "mixed_lists": (
        ["lif", "lif", "lif"], {"recurrence": {1: 1}},
        {"*": "dense-scan", "b1": "event-wide", "b2": "event-driven"}, 4, False, True,
    ),
    "mixed_lists_overlap": (
        ["lif", "lif", "lif"], {"skip": (0, 2, 0)},
        {"*": "csr-scan", "b2": "event-wide"}, 4, True, True,
    ),
}


def chain_case_plan(name: str, probes: bool = False):
    kinds, kw, strategy, cores, overlap = CHAIN_CASES[name]
    graph = normalized(chain_graph(kinds, **kw))
    if probes:
        return probed_spiking_plan(graph, strategy, cores, overlap=overlap)
    return spiking_plan(graph, strategy, cores, overlap=overlap), ()


def mixed_case_plan(name: str, probes: bool = False):
    kinds, kw, strategy, cores, overlap, lists = MIXED_CASES[name]
    graph = normalized(chain_graph(kinds, **kw))
    kwargs = dict(overlap=overlap, event_lists=lists)
    if probes:
        return probed_spiking_plan(graph, strategy, cores, **kwargs)
    return spiking_plan(graph, strategy, cores, **kwargs), ()


#: Conv / pool readers (`tests/test_conv_lanes.py::conv_lane_net`): a spiking population
#: read by a conv (`spiking`) or a promoted SumPool (`pooled`, the snntorch_lif shape),
#: conv lanes off (`1`) or all (`0`), plus a dense readout. name -> (net kwargs, lanes,
#: cores, overlap).
CONV_CASES: dict[str, tuple[dict, int, int, bool]] = {
    "conv_spiking_history": (dict(source="spiking", readout=4), 1, 3, False),
    "conv_spiking_lanes": (dict(source="spiking", readout=4), 0, 3, False),
    "conv_spiking_lanes_c5": (dict(source="spiking", out_ch=5, readout=3), 2, 5, False),
    "conv_pooled": (dict(source="pooled", size=(6, 6)), 1, 4, False),
    "conv_pooled_lanes": (dict(source="pooled", size=(6, 6), readout=3), 0, 4, False),
    "conv_pooled_overlap": (dict(source="pooled", size=(6, 6)), 1, 4, True),
    "conv_spiking_lanes_overlap": (dict(source="spiking", readout=4), 0, 4, True),
    "conv1d_spiking": (
        dict(source="spiking", size=(9,), kernel=(3,), out_ch=3, readout=3),
        0, 3, False,
    ),
}


def conv_case_plan(name: str, probes: bool = False, spiking_history: str = "memory"):
    import numpy as np

    net, lanes, cores, overlap = CONV_CASES[name]
    graph = conv_lane_net(np.random.default_rng(13), **net)
    return lane_plan(
        graph, lanes=lanes, cores=cores, overlap=overlap, probe_states=probes,
        spiking_history=spiking_history,
    )


# -- the option, eligibility and the plan record -----------------------------------


def test_option_round_trips_through_compile_and_the_plan_json(tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            chain_graph(["lif", "lif"]), target="verilog", domain="fixed",
            frac_bits=8, max_width=48, out_dir=tmp_path,
            target_options={"arch": "cores", "cores": "2", "spiking_history": "memory"},
        )
    plan = artifact.plan
    assert plan.spiking_history == "memory"
    assert banked(plan) == ["nir.lif@L0", "nir.lif@L1"]  # L1: the output reads it
    on_disk = json.loads((tmp_path / "net.plan.json").read_text())
    assert on_disk["spiking_history"] == "memory" and on_disk["schema"] == 1
    assert on_disk["config"]["target_options"]["spiking_history"] == "memory"


def test_default_is_shift_register_and_byte_identical() -> None:
    graph = normalized(chain_graph(["lif", "lif"], recurrence={0: 1}))
    plan = spiking_plan(graph, spiking_history="shift-register")
    assert plan.spiking_history == "shift-register"
    assert banked(plan) == []
    explicit = spiking_plan(graph, spiking_history="shift-register")
    assert _hash(plan) == _hash(explicit)
    on = spiking_plan(graph, spiking_history="memory")
    assert banked(on) and _hash(on) != _hash(plan)


def test_memory_removes_the_flat_bus() -> None:
    graph = normalized(chain_graph(["lif", "lif"], recurrence={0: 1}))
    off = render_modules(spiking_plan(graph, spiking_history="shift-register"))
    on = render_modules(spiking_plan(graph, spiking_history="memory"))
    regs = lambda mods, m: {r.name for r in mods[m].regs}  # noqa: E731
    assert any(n.startswith("hist0_") for n in regs(off, "net_top"))
    assert not any(n.startswith("hist0_nir_lif_L0") for n in regs(on, "net_top"))
    assert any(n.endswith("_slot") for n in regs(on, "net_top"))
    l0 = next(m for m in on if m.startswith("net_core_nir_lif_L0"))
    assert not any(n.startswith("out_") for n in regs(on, l0))
    assert {p.name for p in on[l0].ports} >= {"commit_row", "commit_value", "commit_we"}


def test_an_event_reader_keeps_the_bus_and_memory_warns() -> None:
    graph = normalized(chain_graph(["lif", "lif", "lif"]))
    overrides = {"*": "dense-scan", "b1": "event-wide"}
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=8, max_width=48,
        strategy_overrides=overrides, profile=PROFILE,
    )
    with pytest.warns(Warning, match=r"warning\[spiking-history-needs-bus\]"):
        plan = lower(graph, config, arch="cores", cores=3, spiking_history="memory")
    readers = spiking_history_bus_readers(plan)
    assert set(readers) == {"nir.lif@L0"}
    assert banked(plan) == ["nir.lif@L1", "nir.lif@L2"]


def test_a_memory_pin_on_an_event_read_population_is_refused() -> None:
    graph = normalized(chain_graph(["lif", "lif"]))
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=8, max_width=48,
        strategy_overrides={"*": "event-wide", "nir.lif@L0": "memory"},
        profile=PROFILE,
    )
    with pytest.raises(NircastError) as exc, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lower(graph, config, arch="cores", cores=2, spiking_history="memory")
    assert exc.value.code == "spiking-history-needs-bus"


def test_the_default_still_refuses_a_memory_pin_on_an_event_population() -> None:
    graph = normalized(chain_graph(["lif", "lif"]))
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=8, max_width=48,
        strategy_overrides={"nir.lif@L0": "memory"},
    )
    with pytest.raises(NircastError) as exc:
        lower(graph, config, arch="cores", cores=2)
    assert exc.value.code == "unsupported-stage-for-arch"


def test_pins_are_honored_with_the_option_on() -> None:
    graph = normalized(chain_graph(["lif", "lif", "lif"]))
    pinned = spiking_plan(
        graph, {"*": "dense-scan", "nir.lif@L0": "shift-register"},
        spiking_history="memory",
    )
    assert banked(pinned) == ["nir.lif@L1", "nir.lif@L2"]
    auto_pinned = spiking_plan(
        graph, {"*": "dense-scan", "nir.lif@L1": "memory"}, spiking_history="auto"
    )
    assert banked(auto_pinned) == ["nir.lif@L1"]  # small, but pinned
    # The '*' wildcard is not a spiking-population knob with the option on.
    wild = spiking_plan(graph, {"*": "shift-register"}, spiking_history="memory")
    assert banked(wild) == ["nir.lif@L0", "nir.lif@L1", "nir.lif@L2"]


def test_auto_banks_only_large_populations() -> None:
    import numpy as np

    small = spiking_plan(
        normalized(chain_graph(["lif", "lif"])), spiking_history="auto"
    )
    assert banked(small) == []
    # conv 2 x 16 x 16 -> LIF of 512 (read by the conv) -> conv -> LIF of 512 (read
    # by the output boundary's wired fan-in: one replica per element, never auto).
    graph = conv_lane_net(
        np.random.default_rng(3), in_ch=2, size=(16, 16), out_ch=2, source="spiking",
    )
    plan, _ = lane_plan(graph, lanes=1, cores=3, spiking_history="auto")
    sizes = {
        pid: sum(c.n for c in cs) for pid, cs in plan.cores_by_population().items()
    }
    assert sizes == {"nir.lif@L0": 512, "nir.lif@L1": 512}
    assert SPIKING_HISTORY_AUTO_MIN_N == 512
    assert output_wired_sources(plan) == {"nir.lif@L1"}
    assert banked(plan) == ["nir.lif@L0"]
    memory, _ = lane_plan(graph, lanes=1, cores=3, spiking_history="memory")
    assert banked(memory) == ["nir.lif@L0", "nir.lif@L1"]


def test_spatial_and_unknown_values_are_refused() -> None:
    graph = normalized(chain_graph(["lif", "lif"]))
    config = CompileConfig(target="verilog", domain="fixed", frac_bits=8, max_width=48)
    with pytest.raises(NircastError) as exc:
        lower(graph, config, spiking_history="memory")
    assert exc.value.code == "spiking-history-needs-cores"
    with pytest.raises(NircastError) as exc:
        lower(graph, config, arch="cores", cores=2, spiking_history="bogus")
    assert exc.value.code == "unsupported-option"


@pytest.mark.parametrize("name", sorted(CHAIN_CASES))
def test_chain_cases_bank_every_spiking_source_and_keep_cycles(name: str) -> None:
    plan, _ = chain_case_plan(name)
    kinds, kw, strategy, cores, overlap = CHAIN_CASES[name]
    off = spiking_plan(
        normalized(chain_graph(kinds, **kw)), strategy, cores, overlap=overlap,
        spiking_history="shift-register",
    )
    referenced_events = [
        pid for pid, cs in plan.cores_by_population().items()
        if cs[0].is_event and pid in history_realization_by_source(plan)
    ]
    assert banked(plan) == sorted(referenced_events) and referenced_events
    assert level_cycles(plan) == level_cycles(off)
    assert timestep_cycle_ceiling(plan) == timestep_cycle_ceiling(off)


# -- resources.py matches the emitted RTL exactly ----------------------------------


@pytest.mark.parametrize("name", sorted(CHAIN_CASES))
def test_resource_estimate_matches_emitted_rtl_chain(name: str) -> None:
    plan, _ = chain_case_plan(name)
    _assert_matches_rtl(plan, name)


@pytest.mark.parametrize("name", sorted(MIXED_CASES))
def test_resource_estimate_matches_emitted_rtl_mixed(name: str) -> None:
    plan, _ = mixed_case_plan(name)
    assert banked(plan), name
    _assert_matches_rtl(plan, name)


@pytest.mark.parametrize("name", sorted(CONV_CASES))
def test_resource_estimate_matches_emitted_rtl_conv(name: str) -> None:
    plan, _ = conv_case_plan(name)
    assert banked(plan), name
    _assert_matches_rtl(plan, name)


@pytest.mark.parametrize("name", sorted(CHAIN_CASES)[:6])
def test_probes_are_unchanged_by_banking(name: str) -> None:
    """Probe capture registers stay per row and outside the resource model either way.

    The RTL's probe-only register surplus over the estimate is the same with and without
    banking; everything else matches
    (`test_resource_estimate_matches_emitted_rtl_chain`).
    """
    from tests.test_verilog_resources import _rtl_costs

    kinds, kw, strategy, cores, overlap = CHAIN_CASES[name]
    graph = normalized(chain_graph(kinds, **kw))
    surplus = []
    for mode in ("shift-register", "memory"):
        plan, probes = probed_spiking_plan(
            graph, strategy, cores, overlap=overlap, spiking_history=mode
        )
        assert probes
        surplus.append(_rtl_costs(plan)[0] - plan.resources.register_bits)
    assert surplus[0] == surplus[1] > 0, name


def test_memory_saves_flip_flops_on_a_large_population() -> None:
    import numpy as np

    graph = conv_lane_net(
        np.random.default_rng(3), in_ch=2, size=(16, 16), out_ch=2, source="pooled",
    )
    off, _ = lane_plan(graph, lanes=1, cores=4, spiking_history="shift-register")
    on, _ = lane_plan(graph, lanes=1, cores=4, spiking_history="memory")
    assert on.resources.register_bits < off.resources.register_bits - 512
    assert level_cycles(on) == level_cycles(off)
