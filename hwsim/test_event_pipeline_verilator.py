"""RTL == plan with the list-walking wide engines' ROM address registered.

`event_pipeline=on` (opt-in, needs `event_lists=on`) makes every list-walking
`event-wide` engine (a lone block, a merged group, a two-lane engine) load the walker's
column into `addr_r` before the wide ROM, so the lane add and the engine's `done` come
one cycle later. Values never change (`interp.py` is the reference): each case checks
the output and every state of every population at every timestep, and that the measured
cycles stay within the static ceiling. The Norse ALIF shape in miniature also pins the
cycle cost: +1 per level phase whose engines are all wide (serial: +depth per step;
overlap: +1 per step), including an input where every column fires every step (the
ceiling's worst case). Needs Verilator (`source ~/tools/oss-cad-suite/environment`).

`event_pipeline=deep` (lookahead walkers that start one cycle later, a registered
input-search append, a local accumulator-clear enable) is checked the same way and costs
one more cycle per level phase than `on`.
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
    graph, strategy, cores: int, overlap: bool, columns: int, pipeline: bool,
    deep: bool = False,
):
    kw = dict(
        overlap=overlap, event_columns=columns, event_pipeline=pipeline,
        event_pipeline_deep=deep,
    )
    plan0 = lists_plan(graph, strategy, cores, **kw)
    id_map = {name: pid for name, (pid, *_rest) in graph.identity_map().items()}
    node_of: dict[str, str] = {}
    for node_name, pid in id_map.items():
        node_of.setdefault(pid, node_name)
    specs, probes = [], []
    for core in {c.population: c for c in plan0.cores}.values():
        for name in core.state_widths:
            specs.append(f"{node_of[core.population]}.{name}")
            probes.append(f"{core.population}.{name}")
    plan = lists_plan(graph, strategy, cores, probes=tuple(specs), **kw)
    return plan, tuple(probes)


def _check(plan, probes, x: np.ndarray, tmp_path: Path, label: str) -> list[int]:
    expected = v_run(plan, {"input": x}, T=len(x), probe=probes)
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
    return cycles


@pytest.mark.parametrize("name", sorted(EXACT_CASES))
@pytest.mark.parametrize("strategy", ["wide", "mixed"])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("columns", [1, 2])
def test_pipelined_walker_rtl_matches_the_plan_model(
    name: str, strategy: str, overlap: bool, columns: int, tmp_path: Path
) -> None:
    kinds, kw = EXACT_CASES[name]
    graph = normalized(chain_graph(kinds, **kw))
    cores = len(kinds) + 1 + zlib.crc32(name.encode()) % 3
    plan, probes = _probed(graph, STRATEGIES[strategy], cores, overlap, columns, True)
    lists = event_list_plan(plan)
    assert plan.event_pipeline and lists.pipeline and lists.walkers
    # Inputs known not to leave the output silent.
    tag = f"{name}:{strategy}" + (":2" if columns == 2 else "")
    rng = np.random.default_rng(zlib.crc32(tag.encode()))
    x = (rng.random((T, 12)) < 0.4).astype(np.int64)
    expected = v_run(plan, {"input": x}, T=T, probe=probes)
    assert np.any(np.asarray(expected["output"])), "the output is silent"
    _check(plan, probes, x, tmp_path, f"{name}/{strategy}/{overlap}/{columns}")


@pytest.mark.parametrize("cores", [2, 4, 7])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("density", [0.2, 1.0])
def test_recurrent_chain_pipeline_costs_one_cycle_per_phase(
    cores: int, overlap: bool, columns: int, density: float, tmp_path: Path
) -> None:
    """The Norse ALIF topology in miniature: the pipeline costs +1 cycle per level
    phase.

    Serial: +2 per step (two levels); overlap: +1 (one shared phase). Also checked when
    every input column fires, where the ceiling must still hold.
    """
    graph = normalized(_network(np.random.default_rng(5), 64, 40, True))
    x = (np.random.default_rng(1).random((T, 64)) < density).astype(np.int64)
    plan, probes = _probed(graph, "event-wide", cores, overlap, columns, True)
    piped = _check(plan, probes, x, tmp_path / "on", f"on c{cores}")
    base, probes0 = _probed(graph, "event-wide", cores, overlap, columns, False)
    plain = _check(base, probes0, x, tmp_path / "off", f"off c{cores}")
    extra = 1 if overlap else plan.depth
    assert [p - q for p, q in zip(piped, plain, strict=True)] == [extra] * len(plain), (
        piped, plain,
    )


@pytest.mark.parametrize("name", sorted(EXACT_CASES))
@pytest.mark.parametrize("strategy", ["wide", "mixed"])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("columns", [1, 2])
def test_deep_pipeline_rtl_matches_the_plan_model(
    name: str, strategy: str, overlap: bool, columns: int, tmp_path: Path
) -> None:
    """`event_pipeline=deep`: output and every state at every step, max <= ceiling."""
    kinds, kw = EXACT_CASES[name]
    graph = normalized(chain_graph(kinds, **kw))
    cores = len(kinds) + 1 + zlib.crc32(name.encode()) % 3
    plan, probes = _probed(
        graph, STRATEGIES[strategy], cores, overlap, columns, True, True
    )
    lists = event_list_plan(plan)
    assert plan.event_pipeline_deep and lists.deep and lists.walkers
    tag = f"{name}:{strategy}" + (":2" if columns == 2 else "")
    rng = np.random.default_rng(zlib.crc32(tag.encode()))
    x = (rng.random((T, 12)) < 0.4).astype(np.int64)
    _check(plan, probes, x, tmp_path, f"deep {name}/{strategy}/{overlap}/{columns}")


@pytest.mark.parametrize("cores", [2, 4, 7])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("density", [0.2, 1.0])
def test_recurrent_chain_deep_costs_one_more_cycle_per_phase(
    cores: int, overlap: bool, columns: int, density: float, tmp_path: Path
) -> None:
    """The Norse ALIF topology in miniature: `deep` costs +1 cycle per level phase over
    `on`.

    The extra cycle is the walkers' second settle; the input search's registered append
    hides behind it. Also checked when every input column fires. Serial c7 is the shape
    whose source commits on the edge into the reader's second cycle, which is why the
    settle is needed.
    """
    graph = normalized(_network(np.random.default_rng(5), 64, 40, True))
    x = (np.random.default_rng(1).random((T, 64)) < density).astype(np.int64)
    plan, probes = _probed(graph, "event-wide", cores, overlap, columns, True, True)
    deep = _check(plan, probes, x, tmp_path / "deep", f"deep c{cores}")
    base, probes0 = _probed(graph, "event-wide", cores, overlap, columns, True)
    on = _check(base, probes0, x, tmp_path / "on", f"on c{cores}")
    extra = 1 if overlap else plan.depth
    delta = [p - q for p, q in zip(deep, on, strict=True)]
    assert delta == [extra] * len(on), (deep, on)
