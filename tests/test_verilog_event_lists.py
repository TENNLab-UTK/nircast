"""Producer-written event lists (`event_lists=on`, opt-in, arch='cores').

Structural and cost-model checks, no simulator: the option round-trips into the plan and
`net.plan.json`; with it off nothing changes; event windows are aligned to whole
history slots; the list plan (`structure.py::event_list_plan`) walks the right lists in
the right order and falls back to the per-core search where a list cannot describe the
bus (an output-first population's undelayed self-read); and `resources.py` matches the
RTL (registers, logic, BRAM-class memory and the LUTRAM list replicas). RTL == plan
checks are in `hwsim/test_event_lists_verilator.py`.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

import nircast
from nircast.diagnostics import NircastError
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import render_modules
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import EventWeightMemory, VerilogPlan
from nircast.targets.verilog.rtl_printer import print_module
from nircast.targets.verilog.structure import (
    event_list_plan,
    source_n,
    timestep_cycle_ceiling,
    walker_uses_lookahead,
)
from tests.test_verilog_overlap import PROFILE, chain_graph, normalized
from tests.test_verilog_resources import _assert_matches_rtl


def lists_plan(
    graph,
    strategy: str | dict[str, str] = "event-wide",
    cores: int = 3,
    *,
    overlap: bool = False,
    event_lists: bool = True,
    probes: tuple[str, ...] = (),
    event_columns: int = 1,
    event_pipeline: bool = False,
    input_word: int = 0,
    event_pipeline_deep: bool = False,
) -> VerilogPlan:
    population_graph = (
        graph if isinstance(graph, PopulationGraph) else normalized(graph)
    )
    overrides = {"*": strategy} if isinstance(strategy, str) else dict(strategy)
    config = CompileConfig(
        target="verilog",
        domain="fixed",
        frac_bits=8,
        max_width=48,
        probes=probes,
        strategy_overrides=overrides,
        profile=PROFILE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lower(
            population_graph,
            config,
            arch="cores",
            cores=cores,
            overlap=overlap,
            event_lists=event_lists,
            event_columns=event_columns,
            event_pipeline=event_pipeline or event_pipeline_deep,
            event_pipeline_deep=event_pipeline_deep,
            input_word=input_word,
        )


def _lutram(plan: VerilogPlan) -> tuple[int, int]:
    """`(bits, instances)` of every `nircast_ram_lut` the RTL declares (independent of
    `resources.py`)."""
    bits = instances = 0
    for module in render_modules(plan).values():
        for inst in module.instances:
            if inst.module != "nircast_ram_lut":
                continue
            params = {p.name: p.value for p in inst.parameters}
            bits += int(params["WIDTH"]) * int(params["DEPTH"])
            instances += 1
    return bits, instances


def assert_matches_rtl(plan: VerilogPlan, label: object) -> None:
    _assert_matches_rtl(plan, label)
    assert _lutram(plan) == (
        plan.resources.lutram_bits,
        plan.resources.lutram_instances,
    ), label


# -- the option and the plan record -----------------------------------------------


def test_option_round_trips_through_compile_and_the_plan_json(tmp_path: Path) -> None:
    graph = chain_graph(["lif", "lif"], recurrence={0: 1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph,
            target="verilog",
            domain="fixed",
            frac_bits=8,
            max_width=48,
            strategy_overrides={"*": "event-wide"},
            profile=PROFILE,
            target_options={"arch": "cores", "cores": "3", "event_lists": "on"},
            out_dir=tmp_path,
        )
    plan = artifact.plan
    assert plan.event_lists
    assert plan.resources.lutram_bits > 0 and plan.resources.lutram_instances > 0
    on_disk = json.loads((tmp_path / "net.plan.json").read_text())
    assert on_disk["event_lists"] is True and on_disk["schema"] == 1 and on_disk["event_columns"] == 1
    assert on_disk["config"]["target_options"]["event_lists"] == "on"
    assert on_disk["resources"]["lutram_bits"] == plan.resources.lutram_bits
    assert (tmp_path / "nircast_ram_lut.v").exists()


def test_default_is_off_and_builds_no_list(tmp_path: Path) -> None:
    graph = chain_graph(["lif", "lif"], recurrence={0: 1})
    plan = lists_plan(graph, event_lists=False)
    assert not plan.event_lists
    assert event_list_plan(plan).walkers == {}
    assert plan.resources.lutram_bits == 0 and plan.resources.lutram_instances == 0
    for module in render_modules(plan).values():
        assert not any(i.module == "nircast_ram_lut" for i in module.instances)
        assert not any(
            p.name.startswith(("evl_", "evw_", "evr_")) for p in module.ports
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nircast.compile(
            graph,
            target="verilog",
            domain="fixed",
            frac_bits=8,
            max_width=48,
            strategy_overrides={"*": "event-wide"},
            profile=PROFILE,
            target_options={"arch": "cores", "cores": "3"},
            out_dir=tmp_path,
        )
    assert not (tmp_path / "nircast_ram_lut.v").exists()


def test_a_plan_without_event_blocks_is_byte_identical_with_the_option_on() -> None:
    graph = chain_graph(["lif", "lif"], recurrence={0: 1})
    for strategy in ("dense-scan", "csr-scan"):
        on = render_modules(lists_plan(graph, strategy, event_lists=True))
        off = render_modules(lists_plan(graph, strategy, event_lists=False))
        assert {k: print_module(m) for k, m in on.items()} == {
            k: print_module(m) for k, m in off.items()
        }


def test_spatial_build_is_refused_by_name() -> None:
    config = CompileConfig(target="verilog", domain="fixed", frac_bits=8, max_width=48)
    with pytest.raises(NircastError) as refused:
        lower(normalized(chain_graph(["lif"])), config, event_lists=True)
    assert refused.value.code == "event-lists-need-cores"


# -- the list plan ------------------------------------------------------------------


@pytest.mark.parametrize("delay", [1, 2, 3])
def test_event_windows_are_aligned_to_whole_history_slots(delay: int) -> None:
    plan = lists_plan(chain_graph(["lif", "lif"], recurrence={0: delay}), cores=4)
    counts = source_n(plan)
    memories = [
        m
        for c in plan.cores
        for ms in c.weight_memory.values()
        for m in ms
        if isinstance(m, EventWeightMemory)
    ]
    assert memories
    for memory in memories:
        n = counts[memory.source]
        assert memory.col_offset % n == 0 and memory.source_width % n == 0


def test_a_recurrent_chain_walks_the_live_input_list_then_one_list_per_producer() -> None:
    """input -> recurrent p0 (delay 1) -> p1: a level-0 core walks the input's live
    list (the shared search) first, then the `hist0` list of every p0 core; the level-1
    core walks the same `hist0` lists."""
    plan = lists_plan(chain_graph(["lif", "lif"], recurrence={0: 1}), cores=4)
    lists = event_list_plan(plan)
    p0 = next(c.population for c in plan.cores if c.level == 0)
    producers = sorted(
        (c for c in plan.cores if c.population == p0), key=lambda c: c.start
    )
    assert len(producers) >= 2
    src = lists.sources[p0]
    assert not src.boundary and src.max_slot == 0 and src.banks == 2
    assert [p[0] for p in src.producers] == [c.id for c in producers]
    assert lists.sources["input"].boundary and lists.sources["input"].banks == 1
    for core in plan.cores:
        segs = lists.walkers[(core.id, "input", 0)]
        if core.level == 0:
            assert segs[0].source == "input" and segs[0].live and segs[0].slot == 0
            hidden = segs[1:]
            input_width = plan.cores[0].weight_memory["input"][0].source_width
        else:
            hidden = segs
            input_width = 0
        assert [s.producer for s in hidden] == list(range(len(producers)))
        assert all(s.source == p0 and s.slot == 0 and not s.live for s in hidden)
        # A merged group's ROM puts the hidden block after the input block.
        assert [s.offset for s in hidden] == [input_width + c.start for c in producers]


def test_an_output_first_undelayed_self_read_keeps_its_search() -> None:
    """The ALIF's undelayed self-read takes the live `core_output` bus, which no list
    describes: that block keeps its search; every other block walks lists."""
    plan = lists_plan(
        chain_graph(["lif", "alif", "lif"], recurrence={1: 0}), "event-driven", cores=4
    )
    lists = event_list_plan(plan)
    alif = next(c.population for c in plan.cores if c.level == 1)
    for core in plan.cores:
        for port, memories in core.weight_memory.items():
            for i, memory in enumerate(memories):
                walked = (core.id, port, i) in lists.walkers
                assert walked == (memory.source != alif or core.population != alif)


def test_an_input_read_at_a_later_level_walks_the_lists_it_needs() -> None:
    """A direct input -> level-2 connection reads the live list in a serial build and,
    with overlap, the list from 2 steps ago (the input ring then has 3 banks)."""
    graph = chain_graph(["lif", "lif", "lif"], input_skip=True)
    serial = event_list_plan(lists_plan(graph, cores=4))
    assert serial.sources["input"].max_slot == 0
    overlapped = event_list_plan(lists_plan(graph, cores=4, overlap=True))
    assert overlapped.sources["input"].max_slot == 2
    assert overlapped.sources["input"].banks == 3


# -- resources.py == emitted RTL ----------------------------------------------------

EXACT_CASES: dict[str, tuple[list[str], dict]] = {
    "two_level": (["lif", "lif"], {}),
    "recurrent_delay_1": (["lif", "lif"], {"recurrence": {0: 1}}),
    "recurrent_delay_3": (["lif", "lif"], {"recurrence": {0: 3}}),
    "three_level_skip": (
        ["lif", "lif", "lif"],
        {"skip": (0, 2, 1), "recurrence": {1: 2}},
    ),
    "back_edge": (["lif", "lif"], {"back": (1, 0, 2)}),
    "input_skip": (["lif", "lif", "lif"], {"input_skip": True}),
    "fire_first_delay_1": (["lif", "alif", "lif"], {"recurrence": {1: 1}}),
    "fire_first_undelayed": (["lif", "alif", "lif"], {"recurrence": {1: 0}}),
}
STRATEGIES = {
    "wide": "event-wide",
    "list": "event-driven",
    "mixed": {"*": "event-wide", "b1": "event-driven", "b2": "csr-scan"},
}


@pytest.mark.parametrize("name", sorted(EXACT_CASES))
@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
@pytest.mark.parametrize("extra_cores", [0, 2])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("pipeline", [False, True, "deep"])
def test_resource_estimate_matches_emitted_rtl_with_event_lists(
    name: str,
    strategy: str,
    extra_cores: int,
    overlap: bool,
    columns: int,
    pipeline: bool | str,
) -> None:
    kinds, kw = EXACT_CASES[name]
    try:
        plan = lists_plan(
            chain_graph(kinds, **kw),
            STRATEGIES[strategy],
            len(kinds) + extra_cores,
            overlap=overlap,
            event_columns=columns,
            event_pipeline=bool(pipeline),
            event_pipeline_deep=pipeline == "deep",
        )
    except NircastError as exc:  # a shape overlap cannot schedule
        assert overlap and exc.code == "overlap-cross-level-recurrence"
        return
    assert event_list_plan(plan).walkers, "no engine walks a list"
    assert_matches_rtl(plan, (name, strategy, extra_cores, overlap, columns, pipeline))


def test_lists_take_the_visited_registers_away() -> None:
    """Every list-walking core loses its `source_width`-bit `visited` register(s); at 8
    cores the Norse ALIF network's register count falls."""
    graph = chain_graph(["lif", "lif"], recurrence={0: 1}, n_in=96)
    off = lists_plan(graph, cores=8, event_lists=False)
    on = lists_plan(graph, cores=8)
    assert on.resources.register_bits < off.resources.register_bits
    for module in render_modules(on).values():
        assert not any(
            "visited" in r.name for r in module.regs if r.name.startswith("ev_")
        )
    # The static ceiling never grows past the search's (aligned windows aside, the walk
    # visits each column at most once).
    assert timestep_cycle_ceiling(on) == timestep_cycle_ceiling(off)


def test_explain_reports_the_list_lutram() -> None:
    from nircast.targets.verilog.report import (
        render,
        report_from_json,
        report_from_plan,
    )

    plan = lists_plan(chain_graph(["lif", "lif"], recurrence={0: 1}))
    line = next(ln for ln in render(report_from_plan(plan)) if "list LUTRAM" in ln)
    assert f"{plan.resources.lutram_bits:,} bit(s)" in line
    from_json = render(report_from_json(json.loads(plan.to_json())))
    assert any("list LUTRAM" in ln for ln in from_json)
    off = lists_plan(chain_graph(["lif", "lif"], recurrence={0: 1}), event_lists=False)
    assert not any("LUTRAM" in ln for ln in render(report_from_plan(off)))


# -- two-column event lists (`event_columns=2`) ------------------------------------


def test_event_columns_two_needs_lists_and_is_refused_by_name() -> None:
    with pytest.raises(NircastError) as exc:
        lists_plan(chain_graph(["lif", "lif"]), event_lists=False, event_columns=2)
    assert exc.value.code == "event-columns-need-lists"
    with pytest.raises(NircastError) as bad:
        lists_plan(chain_graph(["lif", "lif"]), event_columns=3)
    assert bad.value.code == "unsupported-option"


def test_event_columns_default_changes_nothing() -> None:
    graph = chain_graph(["lif", "lif"], recurrence={0: 1}, n_in=96)
    one = lists_plan(graph, cores=4)
    assert one.event_columns == 1
    assert all(s.lanes == 1 for s in event_list_plan(one).sources.values())
    assert all(
        inst.module != "nircast_ram_rom2"
        for module in render_modules(one).values() for inst in module.instances
    )


def test_two_columns_split_every_list_of_a_wide_source_into_two_parity_lanes() -> None:
    plan = lists_plan(
        chain_graph(["lif", "lif"], recurrence={0: 1}, n_in=96), cores=4,
        event_columns=2,
    )
    lists = event_list_plan(plan)
    assert plan.event_columns == 2
    for src in lists.sources.values():
        assert src.lanes == 2
        assert len(src.lane_producers) == 2 * len(src.producers)
    for segs in lists.walkers.values():
        assert {s.lane for s in segs} == {0, 1}
        for s in segs:
            assert s.stride == 2 and s.producer % 2 == s.lane
        # Each lane's lists together cover every row of their producer exactly once.
        for key in {(s.source, s.slot, s.producer // 2) for s in segs}:
            source, slot, real_p = key
            src = lists.sources[source]
            caps = [
                s.cap for s in segs
                if (s.source, s.slot, s.producer // 2) == key
            ]
            assert sum(caps) == src.producers[real_p][2]
    roms = [
        inst for module in render_modules(plan).values() for inst in module.instances
        if inst.module == "nircast_ram_rom2"
    ]
    assert roms, "a two-lane wide engine reads its ROM through two ports"


def test_a_list_dispatch_engine_still_walks_a_lane_split_source_in_one_walker() -> None:
    """Only wide engines go dual; the list engine of the same plan keeps one walker over
    both lanes' lists (it is entry-bound, not column-bound)."""
    plan = lists_plan(
        chain_graph(["lif", "lif"], recurrence={0: 1}, n_in=96),
        {"*": "event-driven"}, cores=3, event_columns=2,
    )
    assert all(
        s.lanes == 1 for s in event_list_plan(plan).sources.values()
    ), "no wide engine reads any source, so nothing is split"
    assert plan.event_columns == 2


def test_two_columns_cost_one_zero_word_per_two_lane_rom() -> None:
    graph = chain_graph(["lif", "lif"], recurrence={0: 1}, n_in=96)
    one = lists_plan(graph, cores=4)
    two = lists_plan(graph, cores=4, event_columns=2)
    roms = sum(
        1 for module in render_modules(two).values() for inst in module.instances
        if inst.module == "nircast_ram_rom2"
    )
    assert roms
    extra = two.resources.memory_bits - one.resources.memory_bits
    assert 0 < extra <= roms * 8 * 64  # one all-zero word (row_count x weight_w) each
    assert two.resources.memory_instances == one.resources.memory_instances
    assert two.resources.lutram_bits <= one.resources.lutram_bits * 1.2


# -- streaming accumulator clear: no `touched` bits ---------------------------------


def _touched_regs(plan: VerilogPlan) -> list[str]:
    return [
        reg.name
        for module in render_modules(plan).values()
        for reg in module.regs
        if reg.name.endswith("_touched")
    ]


@pytest.mark.parametrize("lists", [False, True])
def test_a_streaming_list_engine_has_no_touched_register(lists: bool) -> None:
    plan = lists_plan(
        chain_graph(["lif", "lif"], recurrence={0: 1}, n_in=40), "event-driven",
        cores=3, event_lists=lists,
    )
    assert any(c.weight_memory for c in plan.cores)
    assert _touched_regs(plan) == []
    clears = [
        inst for module in render_modules(plan).values() for inst in module.instances
        if inst.module == "nircast_ram_sdp" and "_acc" in inst.name
    ]
    assert clears, "the accumulator RAMs are still there"


def test_a_non_streaming_core_keeps_its_touched_bits() -> None:
    """A core that mixes a csr-scan block with the event block keeps the generic
    sequencer (no one-row-per-cycle commit to hang the clear on) and its `touched`."""
    plan = lists_plan(
        chain_graph(["lif", "lif"], recurrence={0: 1}, n_in=40),
        {"*": "csr-scan", "b1": "event-driven"}, cores=2, event_lists=False,
    )
    event_cores = [
        c for c in plan.cores
        if any(isinstance(m, EventWeightMemory)
               for ms in c.weight_memory.values() for m in ms)
    ]
    if event_cores:
        assert _touched_regs(plan)


def test_the_wide_engine_is_unchanged_by_the_clear() -> None:
    plan = lists_plan(chain_graph(["lif", "lif"], recurrence={0: 1}, n_in=40), cores=3)
    assert _touched_regs(plan) == []  # wide engines have none


# -- the walker register (`event_pipeline=on`) ----------------------------------


def _regs(plan: VerilogPlan) -> set[tuple[str, str]]:
    return {
        (key, r.name) for key, module in render_modules(plan).items() for r in module.regs
    }


def test_event_pipeline_needs_lists_and_is_refused_by_name() -> None:
    with pytest.raises(NircastError) as exc:
        lists_plan(chain_graph(["lif", "lif"]), event_lists=False, event_pipeline=True)
    assert exc.value.code == "event-pipeline-needs-lists"


def test_event_pipeline_round_trips_through_compile(tmp_path: Path) -> None:
    graph = chain_graph(["lif", "lif"], recurrence={0: 1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph, target="verilog", domain="fixed", frac_bits=8, max_width=48,
            strategy_overrides={"*": "event-wide"}, profile=PROFILE,
            target_options={
                "arch": "cores", "cores": "3", "event_lists": "on", "event_pipeline": "on",
            },
            out_dir=tmp_path,
        )
    plan = artifact.plan
    assert plan.event_pipeline and event_list_plan(plan).pipeline
    on_disk = json.loads((tmp_path / "net.plan.json").read_text())
    assert on_disk["event_pipeline"] is True
    off = lists_plan(graph)
    assert not off.event_pipeline
    assert not event_list_plan(off).pipeline


@pytest.mark.parametrize("columns", [1, 2])
def test_event_pipeline_registers_only_the_wide_walkers_rom_address(columns: int) -> None:
    """Every list-walking wide engine gets `addr_r` (one per lane) and `xdone`; a
    list-dispatch engine is untouched; the static ceiling is unchanged (the pipelined
    list engine takes the search engine's cycles, which the ceiling already bounds)."""
    graph = chain_graph(["lif", "lif"], recurrence={0: 1}, n_in=96)
    mixed = {"*": "event-wide", "b1": "event-driven"}
    off = lists_plan(graph, mixed, cores=4, event_columns=columns)
    on = lists_plan(graph, mixed, cores=4, event_columns=columns, event_pipeline=True)
    added = _regs(on) - _regs(off)
    assert _regs(off) <= _regs(on)
    lists = event_list_plan(on)
    wide = [
        key for key in lists.walkers
        if next(c for c in on.cores if c.id == key[0]).weight_memory[key[1]][key[2]]
        .dispatch == "wide"
    ]
    assert wide and len(wide) < len(lists.walkers)
    per_engine = 1 + (2 if columns == 2 else 2)  # xdone + addr_r0/1 | addr_r + valid_p
    assert len(added) == per_engine * len(wide), sorted(added)
    assert all(
        name.endswith(("_xdone", "_valid_p")) or "_addr_r" in name for _m, name in added
    )
    assert timestep_cycle_ceiling(on) == timestep_cycle_ceiling(off)


# -- the event-path Fmax registers (`event_pipeline=deep`) --------------------------


def test_event_pipeline_deep_needs_the_pipeline_and_is_refused_by_name() -> None:
    graph = chain_graph(["lif", "lif"])
    with pytest.raises(NircastError) as exc:
        lower(
            normalized(graph), CompileConfig(
                target="verilog", domain="fixed", frac_bits=8, max_width=48,
                strategy_overrides={"*": "event-wide"}, profile=PROFILE,
            ),
            arch="cores", cores=3, event_lists=True, event_pipeline_deep=True,
        )
    assert exc.value.code == "event-pipeline-deep-needs-pipeline"


def test_event_pipeline_deep_round_trips_through_compile(tmp_path: Path) -> None:
    graph = chain_graph(["lif", "lif"], recurrence={0: 1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph, target="verilog", domain="fixed", frac_bits=8, max_width=48,
            strategy_overrides={"*": "event-wide"}, profile=PROFILE,
            target_options={
                "arch": "cores", "cores": "3", "event_lists": "on",
                "event_pipeline": "deep",
            },
            out_dir=tmp_path,
        )
    plan = artifact.plan
    lists = event_list_plan(plan)
    assert plan.event_pipeline and plan.event_pipeline_deep
    assert lists.pipeline and lists.deep
    on_disk = json.loads((tmp_path / "net.plan.json").read_text())
    assert on_disk["event_pipeline"] is True and on_disk["event_pipeline_deep"] is True
    on = lists_plan(graph, event_pipeline=True)
    assert not on.event_pipeline_deep and not event_list_plan(on).deep


@pytest.mark.parametrize("columns", [1, 2])
def test_event_pipeline_deep_adds_only_its_registers(columns: int) -> None:
    """Over `on`: per list-walking wide engine `en_r` and `settled2`, per lookahead
    walker (more than one segment, none live after the first) `lnseg`/`lnhas`/`lccnt`/
    `lon0`, per input-boundary search (lane) its five append registers; a list-dispatch
    engine is untouched. Nothing is removed."""
    graph = chain_graph(["lif", "lif"], recurrence={0: 1}, n_in=96)
    mixed = {"*": "event-wide", "b1": "event-driven"}
    on = lists_plan(graph, mixed, cores=4, event_columns=columns, event_pipeline=True)
    deep = lists_plan(
        graph, mixed, cores=4, event_columns=columns, event_pipeline_deep=True
    )
    assert _regs(on) <= _regs(deep)
    added = sorted(name for _m, name in _regs(deep) - _regs(on))
    lists = event_list_plan(deep)
    wide = {
        key: segs for key, segs in lists.walkers.items()
        if next(c for c in deep.cores if c.id == key[0]).weight_memory[key[1]][key[2]]
        .dispatch == "wide"
    }
    assert wide and len(wide) < len(lists.walkers)
    lookahead = 0
    for segs in wide.values():
        lanes = sorted({s.lane for s in segs})
        for lane in lanes:
            lookahead += walker_uses_lookahead([s for s in segs if s.lane == lane])
    assert lookahead, "no walker uses the lookahead"
    searches = sum(
        src.lanes for src in lists.sources.values() if src.boundary
    )
    assert searches
    expected = 2 * len(wide) + 4 * lookahead + 5 * searches
    assert len(added) == expected, added
    assert all(
        name.endswith(("_en_r", "_settled2", "_lnseg", "_lnhas", "_lccnt", "_lon0"))
        or name.endswith(("_we_r", "_waddr_r", "_din_r", "_count_r", "_fin_r"))
        for name in added
    ), added
