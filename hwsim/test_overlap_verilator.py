"""RTL == plan model with timestep overlap across levels (`overlap=True`).

With overlap the RTL emits each step's output `depth - 1` steps late; the generated
testbench feeds `depth - 1` zero flush steps and logs an output from step `depth - 1` on
(a population at level `S`'s probes from step `S` on), so every log holds `T` lines in
timestep order and compares directly with `interp.py`. Each case checks the output and
every state of every population at every timestep, that the measured cycles stay within
the static ceiling (the max over levels), and, for a multi-level net, that the mean step
is strictly cheaper than the serial build of the same plan. Needs Verilator
(`source ~/tools/oss-cad-suite/environment`).
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest
from tests.test_verilog_overlap import chain_graph, normalized, overlap_plan

from hwsim.test_promoted_pool_syntax import FIXTURES as POOL_FIXTURES
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.structure import timestep_cycle_ceiling

T = 40

#: name -> (kinds, chain_graph kwargs, strategy, cores)
CASES = {
    "two_level_dense": (["lif", "lif"], {}, "dense-scan", 2),
    "two_level_wide_recurrent": (
        ["lif", "lif"],
        {"recurrence": {0: 1}},
        "event-wide",
        3,
    ),
    "three_level_list_engine": (
        ["lif", "lif", "lif"],
        {"recurrence": {1: 1}},
        "event-driven",
        4,
    ),
    "four_level_skip_csr": (
        ["lif", "lif", "lif", "lif"],
        {"skip": (0, 3, 0)},
        "csr-scan",
        4,
    ),
    "four_level_delayed_skip": (
        ["lif", "lif", "lif", "lif"],
        {"skip": (0, 2, 2), "recurrence": {1: 2}},
        "dense-scan",
        6,
    ),
    "input_skip_wide": (["lif", "lif", "lif"], {"input_skip": True}, "event-wide", 3),
    "input_skip_memory_boundary": (
        ["lif", "lif", "lif"],
        {"input_skip": True},
        "dense-scan",
        5,
    ),
    "back_edge_delay_2": (["lif", "lif"], {"back": (1, 0, 2)}, "dense-scan", 3),
    "fire_first_delay_1": (
        ["lif", "alif", "lif"],
        {"recurrence": {1: 1}},
        "event-wide",
        3,
    ),
    "fire_first_delay_2": (
        ["lif", "alif", "lif"],
        {"recurrence": {1: 2}},
        "dense-scan",
        5,
    ),
    "fire_first_undelayed": (
        ["lif", "alif", "lif"],
        {"recurrence": {1: 0}},
        "csr-scan",
        3,
    ),
    # Refused (the scatter started before the pre-pass).
    "fire_first_undelayed_event": (
        ["lif", "alif", "lif"],
        {"recurrence": {1: 0}},
        "event-driven",
        3,
    ),
    "fire_first_undelayed_wide": (
        ["lif", "alif", "lif"],
        {"recurrence": {1: 0}},
        "event-wide",
        4,
    ),
    "memory_self_loop": (
        ["lif", "rli", "lif"],
        {"recurrence": {1: 2, 2: 1}},
        "dense-scan",
        3,
    ),
    "memory_fire_first_undelayed": (
        ["lif", "fli", "lif"],
        {"recurrence": {1: 0}},
        "csr-scan",
        5,
    ),
    "memory_fire_first_delay_2": (
        ["lif", "fli", "lif"],
        {"recurrence": {1: 2}},
        "dense-scan",
        3,
    ),
}


def _probed_plan(graph, strategy: str, cores: int, overlap: bool):
    plan0 = overlap_plan(graph, strategy, cores, overlap=overlap)
    id_map = {name: pid for name, (pid, *_rest) in graph.identity_map().items()}
    node_of: dict[str, str] = {}
    for node_name, pid in id_map.items():
        node_of.setdefault(pid, node_name)
    specs, probes = [], []
    for core in {c.population: c for c in plan0.cores}.values():
        for name in core.state_widths:
            specs.append(f"{node_of[core.population]}.{name}")
            probes.append(f"{core.population}.{name}")
    plan = overlap_plan(graph, strategy, cores, overlap=overlap, probes=tuple(specs))
    return plan, tuple(probes)


@pytest.mark.parametrize("name", sorted(CASES))
def test_overlap_rtl_matches_the_plan_model(name: str, tmp_path: Path) -> None:
    kinds, kw, strategy, cores = CASES[name]
    graph = normalized(chain_graph(kinds, **kw))
    x = np.random.default_rng(zlib.crc32(name.encode())).random((T, 12)) < 0.4
    x = x.astype(np.int64)
    plan, probes = _probed_plan(graph, strategy, cores, overlap=True)
    assert plan.overlap and plan.output_lag == len(kinds) - 1
    expected = v_run(plan, {"input": x}, T=T, probe=probes)
    assert np.any(np.asarray(expected["output"])), f"{name}: the output is silent"
    emit_artifact(plan, tmp_path / "on")
    got, cycles = run_rtl(
        plan, tmp_path / "on", {"input": x}, T=T, probe=probes, measure_cycles=True
    )
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]),
            err_msg=f"{name}: {key}",
        )
    assert len(cycles) == T + plan.output_lag
    assert max(cycles) <= timestep_cycle_ceiling(plan)

    serial, _ = _probed_plan(graph, strategy, cores, overlap=False)
    emit_artifact(serial, tmp_path / "off")
    _, serial_cycles = run_rtl(
        serial, tmp_path / "off", {"input": x}, T=T, measure_cycles=True
    )
    on_steady = cycles[plan.output_lag :]
    assert sum(on_steady) / len(on_steady) < sum(serial_cycles) / len(serial_cycles), (
        f"{name}: overlap {on_steady} is not cheaper than serial {serial_cycles}"
    )


@pytest.mark.parametrize("name", ["promoted_pool_matrix_avg", "promoted_pool_conv_sum"])
@pytest.mark.parametrize("cores", [3, 5])
def test_overlap_with_a_promoted_pool(name: str, cores: int, tmp_path: Path) -> None:
    """A promoted pool shares its consumer's level and commits mid-phase, as in a serial
    build.

    Overlap only moves its raw-source read (here the memory-realized input boundary at
    level 1: one slot back).
    """
    fn, cfg, _counts = POOL_FIXTURES[name]
    graph = fn()
    plan = v_lower(graph, cfg, arch="cores", cores=cores, overlap=True)
    rng = np.random.default_rng(zlib.crc32(f"{name}:{cores}".encode()))
    inputs = {b.name: rng.uniform(-1.5, 1.5, size=(15, b.n)) for b in graph.inputs()}
    expected = v_run(plan, inputs, T=15, probe=())
    assert any(np.any(a) for a in expected.values())
    emit_artifact(plan, tmp_path / "rtl")
    got, cycles = run_rtl(plan, tmp_path / "rtl", inputs, T=15, measure_cycles=True)
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key], err_msg=key)
    assert max(cycles) <= timestep_cycle_ceiling(plan)
