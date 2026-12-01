"""RTL == plan model with `fire_first_prepass="undelayed"`.

A fire-first population that reads itself only through a delay skips the output-only
pre-pass and is wired like a LIF with a delayed self-loop. Every state of every
population is probed at every step.

Delays 1-3, a self-loop alone and with a delayed skip / backward edge, Norse ALIF and a
graded output-first population (`fli`, memory-realized), cores 1-7, every traversal,
serial and overlap, with and without event lists. Every case also checks that the
fire-first population fires, that the measured cycles stay within the static ceiling,
and (dense-scan, serial, where the schedule is activity-independent) that the measured
saving equals the modeled one. Needs Verilator.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest
from tests.test_fire_first_prepass import SHAPES, ff_plan
from tests.test_verilog_overlap import chain_graph, normalized

from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.structure import (
    core_needs_output_first_split,
    event_list_plan,
    timestep_cycle_ceiling,
)

T = 40

_SHAPES = {**SHAPES, "alif_only_d1": (["alif"], {"recurrence": {0: 1}}, 0, True)}

#: (shape, cores): every skipping shape, cores 1-7.
_LAYOUTS = [
    ("alif_only_d1", 1), ("alif_only_d1", 4), ("alif_d1", 3), ("alif_d1", 7),
    ("alif_d2", 5), ("alif_d3_first", 2), ("alif_d3_first", 6), ("alif_d1_skip", 4),
    ("alif_d2_back", 3), ("fli_d2", 3), ("fli_d2", 5),
]
_STRATEGIES = ("dense-scan", "csr-scan", "event-driven", "event-wide")


def _graph(shape: str):
    kinds, kw, _index, skips = _SHAPES[shape]
    assert skips
    return normalized(chain_graph(kinds, **kw)), kinds


def _probed(graph, strategy, cores, **kw):
    plan0 = ff_plan(graph, strategy, cores, **kw)
    node_of: dict[str, str] = {}
    for name, (pid, *_rest) in graph.identity_map().items():
        node_of.setdefault(pid, name)
    specs, probes = [], []
    for core in {c.population: c for c in plan0.cores}.values():
        for name in core.state_widths:
            specs.append(f"{node_of[core.population]}.{name}")
            probes.append(f"{core.population}.{name}")
        if core.ast.fired is not None and core.output_first_split is False:
            specs.append(f"{node_of[core.population]}.fired")
            probes.append(f"{core.population}.fired")
    return ff_plan(graph, strategy, cores, probes=tuple(specs), **kw), tuple(probes)


def _run(graph, kinds, strategy, cores, tmp_path: Path, label: str, **kw):
    plan, probes = _probed(graph, strategy, cores, **kw)
    assert not any(core_needs_output_first_split(c) for c in plan.cores)
    # One stimulus per network (the label's shape), so every traversal / core count of
    # a shape sees the same input.
    shape = next(s for s in _SHAPES if f"{s}-" in label)
    x = np.random.default_rng(zlib.crc32(shape.encode())).random((T, 12)) < 0.4
    x = x.astype(np.int64)
    expected = v_run(plan, {"input": x}, T=T, probe=probes)
    assert np.any(np.asarray(expected["output"])), f"{label}: silent output"
    for key in probes:
        if key.endswith(".fired"):
            assert np.asarray(expected[key]).sum() >= 3, f"{label}: {key} hardly fires"
    emit_artifact(plan, tmp_path / "rtl")
    got, cycles = run_rtl(
        plan, tmp_path / "rtl", {"input": x}, T=T, probe=probes, measure_cycles=True
    )
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]),
            err_msg=f"{label}: {key}",
        )
    assert max(cycles) <= timestep_cycle_ceiling(plan), label
    return plan, x, cycles


def _ok(kinds, strategy) -> bool:
    return not ("fli" in kinds and strategy.startswith("event"))


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("strategy", _STRATEGIES)
@pytest.mark.parametrize(("shape", "cores"), _LAYOUTS)
def test_skipped_prepass_rtl_matches_the_plan_model(
    shape: str, cores: int, strategy: str, overlap: bool, tmp_path: Path
) -> None:
    graph, kinds = _graph(shape)
    if not _ok(kinds, strategy):
        pytest.skip("a graded population is never an event source")
    _run(graph, kinds, strategy, cores, tmp_path,
         f"{shape}-{cores}-{strategy}-{overlap}", overlap=overlap)


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("strategy", ["event-driven", "event-wide"])
@pytest.mark.parametrize(("shape", "cores"), [("alif_d1", 3), ("alif_d2", 5),
                                               ("alif_d1_skip", 4)])
def test_skipped_prepass_with_event_lists(
    shape: str, cores: int, strategy: str, overlap: bool, tmp_path: Path
) -> None:
    graph, kinds = _graph(shape)
    plan, _x, _c = _run(graph, kinds, strategy, cores, tmp_path,
                        f"lists-{shape}-{cores}-{strategy}-{overlap}",
                        overlap=overlap, lists=True)
    assert event_list_plan(plan).walkers


@pytest.mark.parametrize(("shape", "cores"), [("alif_d1", 3), ("alif_d3_first", 6),
                                               ("fli_d2", 5), ("alif_only_d1", 1)])
def test_the_measured_saving_equals_the_model(
    shape: str, cores: int, tmp_path: Path
) -> None:
    """Dense-scan, serial: the schedule does not depend on activity, so every step's
    measured cycles equal the static ceiling in both modes, and the saving is the
    modeled `2n + 1` of the slowest core of the fire-first population's level."""
    graph, kinds = _graph(shape)
    exact, x, cycles = _run(graph, kinds, "dense-scan", cores, tmp_path / "u",
                            f"saving-{shape}-{cores}")
    always = ff_plan(graph, "dense-scan", cores, mode="always")
    emit_artifact(always, tmp_path / "a")
    _got, base = run_rtl(always, tmp_path / "a", {"input": x}, T=T, measure_cycles=True)
    assert set(cycles) == {timestep_cycle_ceiling(exact)}
    assert set(base) == {timestep_cycle_ceiling(always)}
    assert base[0] > cycles[0]
