"""RTL == plan model with producer-written event lists (`event_lists=True`).

Every event block that can walks lists (`structure.py::event_list_plan`): producer cores
append each fired row as they commit, an input boundary gets one shared search, and each
consumer engine walks its lists through its own LUTRAM replicas instead of searching the
bus with a `visited` register and a priority encoder. Each case checks the output and
every state of every population at every timestep against `interp.py`, that the measured
cycles stay within the static ceiling, and that the plan walks lists.

Shapes: multi-producer populations (several cores per level), delays 1-3 (multi-slot
windows and deeper bank rings), a delayed skip, a delayed back edge, an input read at a
later level (live list in a serial build, an older bank with overlap), fire-first
producers, the fallback for an undelayed fire-first self-read, both engines and a mix
with csr-scan, serial and overlap. Plus the Norse ALIF network shape in miniature, where
lists beat the search under `event-wide` (the list-dispatch engine is cycle-neutral).
Needs Verilator (`source ~/tools/oss-cad-suite/environment`).
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest
from tests.test_verilog_event_lists import EXACT_CASES, STRATEGIES, lists_plan
from tests.test_verilog_overlap import chain_graph, normalized

from hwsim.test_event_streaming_verilator import _network
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.structure import event_list_plan, timestep_cycle_ceiling

T = 40


def _probed(
    graph, strategy, cores: int, overlap: bool, event_lists: bool = True,
    event_columns: int = 1,
):
    plan0 = lists_plan(
        graph, strategy, cores, overlap=overlap, event_lists=event_lists,
        event_columns=event_columns,
    )
    id_map = {name: pid for name, (pid, *_rest) in graph.identity_map().items()}
    node_of: dict[str, str] = {}
    for node_name, pid in id_map.items():
        node_of.setdefault(pid, node_name)
    specs, probes = [], []
    for core in {c.population: c for c in plan0.cores}.values():
        for name in core.state_widths:
            specs.append(f"{node_of[core.population]}.{name}")
            probes.append(f"{core.population}.{name}")
    plan = lists_plan(
        graph,
        strategy,
        cores,
        overlap=overlap,
        event_lists=event_lists,
        probes=tuple(specs),
        event_columns=event_columns,
    )
    return plan, tuple(probes)


def _check(plan, probes, x: np.ndarray, tmp_path: Path, label: str) -> list[int]:
    expected = v_run(plan, {"input": x}, T=len(x), probe=probes)
    assert np.any(np.asarray(expected["output"])), f"{label}: the output is silent"
    emit_artifact(plan, tmp_path)
    got, cycles = run_rtl(
        plan, tmp_path, {"input": x}, T=len(x), probe=probes, measure_cycles=True
    )
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]),
            err_msg=f"{label}: {key}",
        )
    assert max(cycles) <= timestep_cycle_ceiling(plan), label
    return cycles[plan.output_lag :]


@pytest.mark.parametrize("name", sorted(EXACT_CASES))
@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
@pytest.mark.parametrize("overlap", [False, True])
def test_event_lists_rtl_matches_the_plan_model(
    name: str, strategy: str, overlap: bool, tmp_path: Path
) -> None:
    kinds, kw = EXACT_CASES[name]
    graph = normalized(chain_graph(kinds, **kw))
    cores = len(kinds) + 1 + zlib.crc32(name.encode()) % 3
    plan, probes = _probed(graph, STRATEGIES[strategy], cores, overlap)
    assert plan.event_lists and event_list_plan(plan).walkers
    rng = np.random.default_rng(zlib.crc32(f"{name}:{strategy}".encode()))
    x = (rng.random((T, 12)) < 0.4).astype(np.int64)
    _check(plan, probes, x, tmp_path, f"{name}/{strategy}/{overlap}")


@pytest.mark.parametrize("name", sorted(EXACT_CASES))
@pytest.mark.parametrize("strategy", ["wide", "mixed"])
@pytest.mark.parametrize("overlap", [False, True])
def test_two_column_lists_rtl_matches_the_plan_model(
    name: str, strategy: str, overlap: bool, tmp_path: Path
) -> None:
    """Two columns (`event_columns=2`) split each list into two parity lanes walked at
    once.
    """
    kinds, kw = EXACT_CASES[name]
    graph = normalized(chain_graph(kinds, **kw))
    cores = len(kinds) + 1 + zlib.crc32(name.encode()) % 3
    plan, probes = _probed(graph, STRATEGIES[strategy], cores, overlap, event_columns=2)
    assert plan.event_columns == 2
    assert any(s.lanes == 2 for s in event_list_plan(plan).sources.values())
    rng = np.random.default_rng(zlib.crc32(f"{name}:{strategy}:2".encode()))
    x = (rng.random((T, 12)) < 0.4).astype(np.int64)
    _check(plan, probes, x, tmp_path, f"{name}/{strategy}/{overlap}/2col")


@pytest.mark.parametrize("strategy", ["event-driven", "event-wide"])
@pytest.mark.parametrize("cores", [2, 4, 7])
def test_recurrent_chain_lists_match_and_are_faster(
    strategy: str, cores: int, tmp_path: Path
) -> None:
    """The Norse ALIF topology in miniature: lists match the plan and never cost more
    cycles.

    Binary input -> recurrent LIF over several cores -> LIF readout.
    """
    graph = normalized(_network(np.random.default_rng(5), 64, 40, True))
    x = (np.random.default_rng(1).random((T, 64)) < 0.2).astype(np.int64)
    plan, probes = _probed(graph, strategy, cores, overlap=False)
    lists = event_list_plan(plan)
    assert lists.sources["input"].boundary
    assert {core_id for core_id, _port, _i in lists.walkers} == {
        c.id for c in plan.cores
    }
    fast = _check(plan, probes, x, tmp_path / "lists", f"lists c{cores}")
    search, _ = _probed(graph, strategy, cores, overlap=False, event_lists=False)
    emit_artifact(search, tmp_path / "search")
    _, slow = run_rtl(
        search, tmp_path / "search", {"input": x}, T=T, measure_cycles=True
    )
    # The wide engine saves its idle exhausted-detection cycle (and the phase switch);
    # the list-dispatch engine already overlaps that with its dispatch drain, so it is
    # cycle-neutral.
    if strategy == "event-wide":
        assert sum(fast) < sum(slow), (fast, slow)
    else:
        assert sum(fast) == sum(slow), (fast, slow)
