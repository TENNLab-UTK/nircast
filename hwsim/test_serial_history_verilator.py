"""RTL == plan model for serial (overlap off) history shapes.

1. A memory-realized population (the default for a graded population) read by a reader
   at its own level or an earlier one (a delayed self-loop, a backward edge): the
   ring's newest slot is still the previous step until the source commits
   (`structure.py::serial_bank_offsets`, offset -1).
2. An output-first (fire-first) population's history must shift once per step, not
   on both the pre-pass pulse and when `enable` falls; a self-read with delay >= 2 or a
   delayed read by another population exposes a double shift.
3. A fire-first population's self-loop through an event block (`event-driven` /
   `event-wide`, any delay) must not start its scatter search before the pre-pass
   commits `hist0` (the engines take `start_gate = output_ready_in`).
4. A fire-first population read with a delay by another population at the same level
   (a delayed edge does not order levels): the reader gathers concurrently with the
   source's pre-pass, so every history commits once at the end of its phase (serial
   and overlap alike); an output-first population's undelayed self-read takes its live
   `core_output` bus.

Each case checks the output and every state of every population at every step, plus that
every fire-first population fires. Needs Verilator
(`source ~/tools/oss-cad-suite/environment`).
"""

from __future__ import annotations

import zlib
from pathlib import Path

import nir
import numpy as np
import pytest
from tests.test_verilog_overlap import (
    _binary_input,
    _output,
    _population,
    _q,
    chain_graph,
    normalized,
    overlap_plan,
)

from hwsim.test_overlap_verilator import _probed_plan
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.structure import population_commits_early

T = 48

#: name -> (kinds, chain_graph kwargs, strategy, cores)
CASES = {
    # case 1: memory-realized ("rli" = graded, bounded) self-loop / backward edge
    "memory_self_d1_dense": (["lif", "rli", "lif"], {"recurrence": {1: 1}}, "dense-scan", 3),
    "memory_self_d2_dense": (["lif", "rli", "lif"], {"recurrence": {1: 2}}, "dense-scan", 3),
    "memory_self_d1_csr": (["lif", "rli", "lif"], {"recurrence": {1: 1}}, "csr-scan", 4),
    "memory_self_d1_one_core": (["rli"], {"recurrence": {0: 1}}, "dense-scan", 1),
    "memory_back_edge_d2": (["rli", "rli"], {"back": (1, 0, 2)}, "dense-scan", 3),
    # case 2: fire-first population ("alif" = Norse ALIF, "fli" = graded output-first)
    "fire_first_self_d2": (["lif", "alif", "lif"], {"recurrence": {1: 2}}, "dense-scan", 3),
    "memory_fire_first_self_d2": (["lif", "fli", "lif"], {"recurrence": {1: 2}}, "dense-scan", 3),
    "fire_first_delayed_cross_read": (
        ["alif", "lif", "lif"], {"recurrence": {0: 1}, "skip": (0, 2, 1)}, "dense-scan", 3,
    ),
    "memory_fire_first_delayed_cross_read": (
        ["fli", "lif", "lif"], {"recurrence": {0: 0}, "skip": (0, 2, 1)}, "dense-scan", 3,
    ),
    "memory_fire_first_cross_read_csr": (
        ["fli", "lif", "lif"], {"recurrence": {0: 1}, "skip": (0, 2, 2)}, "csr-scan", 4,
    ),
    # case 3: fire-first self-loop through an event block
    "fire_first_undelayed_event": (["lif", "alif", "lif"], {"recurrence": {1: 0}}, "event-driven", 3),
    "fire_first_undelayed_event_split": (
        ["lif", "alif", "lif"], {"recurrence": {1: 0}}, "event-driven", 5,
    ),
    "fire_first_undelayed_wide": (["lif", "alif", "lif"], {"recurrence": {1: 0}}, "event-wide", 3),
    "fire_first_d1_event": (["lif", "alif", "lif"], {"recurrence": {1: 1}}, "event-driven", 3),
    "fire_first_d2_wide": (["lif", "alif", "lif"], {"recurrence": {1: 2}}, "event-wide", 3),
    "fire_first_wide_cross_read": (
        ["alif", "lif", "lif"], {"recurrence": {0: 0}, "skip": (0, 2, 2)}, "event-wide", 4,
    ),
}


def same_level_graph(kind0: str, delay: int, rec0: int | None) -> nir.NIRGraph:
    """`input -> p0` and `input -> p1` (one level), plus `p0 -> Delay(delay) -> p1`
    and an optional self-loop on `p0` (`rec0` = its delay, `0` = undelayed)."""
    rng = np.random.default_rng(4)
    n0, n1 = 7, 6
    nodes = {
        "input": _binary_input(12),
        "w0": nir.Linear(weight=_q(rng.normal(0, 2.5, (n0, 12)))),
        "p0": _population(kind0, n0),
        "w1": nir.Linear(weight=_q(rng.normal(0, 2.5, (n1, 12)))),
        "p1": _population("lif", n1),
        "x": nir.Linear(weight=_q(rng.normal(0, 1.5, (n1, n0)))),
        "xd": nir.Delay(delay=np.full(n0, delay)),
        "output": _output(n1),
    }
    edges = [
        ("input", "w0"), ("w0", "p0"), ("input", "w1"), ("w1", "p1"),
        ("p0", "xd"), ("xd", "x"), ("x", "p1"), ("p1", "output"),
    ]
    if rec0 is not None:
        nodes["r0"] = nir.Linear(weight=_q(rng.normal(0, 0.6, (n0, n0))))
        if rec0:
            nodes["r0d"] = nir.Delay(delay=np.full(n0, rec0))
            edges += [("p0", "r0"), ("r0", "r0d"), ("r0d", "p0")]
        else:
            edges += [("p0", "r0"), ("r0", "p0")]
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


#: name -> (same_level_graph args, strategy, cores)
SAME_LEVEL_CASES = {
    "same_level_fire_first_d1": (("alif", 1, 0), "dense-scan", 2),
    "same_level_fire_first_d2_csr": (("alif", 2, 1), "csr-scan", 4),
    "same_level_memory_fire_first_d1": (("fli", 1, 0), "dense-scan", 3),
    "same_level_memory_d1": (("rli", 1, 1), "dense-scan", 3),
}


@pytest.mark.parametrize("name", sorted(SAME_LEVEL_CASES))
def test_same_level_delayed_read_rtl_matches_the_plan_model(
    name: str, tmp_path: Path
) -> None:
    args, strategy, cores = SAME_LEVEL_CASES[name]
    graph = normalized(same_level_graph(*args))
    x = np.random.default_rng(zlib.crc32(name.encode())).random((T, 12)) < 0.4
    x = x.astype(np.int64)
    plan, probes = _probed_plan(graph, strategy, cores, overlap=False)
    assert len({c.level for c in plan.cores}) == 1, "both populations share a level"
    expected = v_run(plan, {"input": x}, T=T, probe=probes)
    assert np.any(np.asarray(expected["output"]))
    emit_artifact(plan, tmp_path / "rtl")
    got = run_rtl(plan, tmp_path / "rtl", {"input": x}, T=T, probe=probes)
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]),
            err_msg=f"{name}: {key}",
        )


@pytest.mark.parametrize("name", sorted(CASES))
def test_serial_history_rtl_matches_the_plan_model(name: str, tmp_path: Path) -> None:
    kinds, kw, strategy, cores = CASES[name]
    graph = normalized(chain_graph(kinds, **kw))
    x = np.random.default_rng(zlib.crc32(name.encode())).random((T, 12)) < 0.4
    x = x.astype(np.int64)
    plan, probes = _probed_plan(graph, strategy, cores, overlap=False)
    assert not plan.overlap
    expected = v_run(plan, {"input": x}, T=T, probe=probes)
    assert np.any(np.asarray(expected["output"])), f"{name}: the output is silent"
    early = sorted(
        {c.population for c in plan.cores if population_commits_early(plan, c.population)}
    )
    if "alif" in kinds:
        node_of = {
            pid: node for node, (pid, *_r) in reversed(graph.identity_map().items())
        }
        fired_plan = overlap_plan(
            graph, strategy, cores, overlap=False,
            probes=tuple(f"{node_of[p]}.fired" for p in early),
        )
        fired = v_run(
            fired_plan, {"input": x}, T=T, probe=tuple(f"{p}.fired" for p in early)
        )
        for p in early:
            assert np.asarray(fired[f"{p}.fired"]).sum() >= 3, f"{name}: {p} hardly fires"
    emit_artifact(plan, tmp_path / "rtl")
    got = run_rtl(plan, tmp_path / "rtl", {"input": x}, T=T, probe=probes)
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]),
            err_msg=f"{name}: {key}",
        )
