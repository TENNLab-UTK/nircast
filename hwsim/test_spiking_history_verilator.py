"""Banked spiking history (`spiking_history=memory`): RTL == plan model under Verilator.

Runs every case in `tests/test_spiking_history.py`'s CHAIN / MIXED / CONV tables (delays
0-3, self-loops, skip and backward edges, Norse ALIF fire-first populations, timestep
overlap, 1-6 cores, dense/csr/conv/pool readers, output boundaries, event traversals
beside a banked population) and checks the output and every state at every timestep
against `interp.py`. It also builds the same plan with `spiking_history=shift-register`
and checks the cycles of every step match: banking is cycle-neutral. Needs Verilator.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest
from tests.test_spiking_history import (
    CHAIN_CASES,
    CONV_CASES,
    MIXED_CASES,
    banked,
    chain_case_plan,
    conv_case_plan,
    mixed_case_plan,
    probed_spiking_plan,
)
from tests.test_verilog_overlap import chain_graph, normalized

from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.structure import timestep_cycle_ceiling

T = 30


def _check(name: str, plan, probes, off_plan, x, tmp_path: Path) -> None:
    assert banked(plan), f"{name}: nothing banked"
    inputs = {"input": x}
    expected = v_run(plan, inputs, T=T, probe=probes)
    assert np.any(np.asarray(expected["output"])), f"{name}: the output is silent"
    emit_artifact(plan, tmp_path / "on")
    got, cycles = run_rtl(
        plan, tmp_path / "on", inputs, T=T, probe=probes, measure_cycles=True
    )
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]),
            err_msg=f"{name}: {key}",
        )
    assert max(cycles) <= timestep_cycle_ceiling(plan)
    emit_artifact(off_plan, tmp_path / "off")
    _, off_cycles = run_rtl(
        off_plan, tmp_path / "off", inputs, T=T, measure_cycles=True
    )
    assert cycles == off_cycles, f"{name}: banking changed the cycles"


def _binary(name: str, n: int) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    return (rng.random((T, n)) < 0.4).astype(np.int64)


@pytest.mark.parametrize("name", sorted(CHAIN_CASES))
def test_chain_rtl_matches_the_plan_model(name: str, tmp_path: Path) -> None:
    plan, probes = chain_case_plan(name, probes=True)
    kinds, kw, strategy, cores, overlap = CHAIN_CASES[name]
    off, _ = probed_spiking_plan(
        normalized(chain_graph(kinds, **kw)), strategy, cores, overlap=overlap,
        spiking_history="shift-register",
    )
    _check(name, plan, probes, off, _binary(name, 12), tmp_path)


@pytest.mark.parametrize("name", sorted(MIXED_CASES))
def test_mixed_rtl_matches_the_plan_model(name: str, tmp_path: Path) -> None:
    plan, probes = mixed_case_plan(name, probes=True)
    kinds, kw, strategy, cores, overlap, lists = MIXED_CASES[name]
    off, _ = probed_spiking_plan(
        normalized(chain_graph(kinds, **kw)), strategy, cores, overlap=overlap,
        event_lists=lists, spiking_history="shift-register",
    )
    _check(name, plan, probes, off, _binary(name, 12), tmp_path)


@pytest.mark.parametrize("name", sorted(CONV_CASES))
def test_conv_rtl_matches_the_plan_model(name: str, tmp_path: Path) -> None:
    plan, probes = conv_case_plan(name, probes=True)
    off, _ = conv_case_plan(name, probes=True, spiking_history="shift-register")
    n_in = next(b.n for b in plan.boundaries if b.kind == "input")
    _check(name, plan, probes, off, _binary(name, n_in), tmp_path)


def _graded_pool_net():
    """`input -> conv -> RangedLI (graded, memory-realized by default) -> SumPool2d ->
    conv -> LIF -> output`."""
    import nir
    from tests.test_verilog_overlap import RangedLI

    rng = np.random.default_rng(5)

    def q(a):
        return np.round(a * 256) / 256

    inp = nir.Input(input_type={"input": np.array([1, 6, 6])})
    inp.metadata = {"nirx.dtype": "int", "nirx.range": np.array([0, 1])}
    out = nir.Output(output_type={"output": np.array([2, 3, 3])})
    out.metadata = {"nirx.dtype": "real", "nirx.range": [0.0, 1.0]}
    nodes = {
        "input": inp,
        "c1": nir.Conv2d(
            input_shape=(6, 6), weight=q(rng.normal(0.3, 0.5, (2, 1, 3, 3))),
            bias=np.zeros(2), stride=1, padding=1, dilation=1, groups=1,
        ),
        "li": RangedLI(shape=(2, 6, 6)),
        "pool": nir.SumPool2d(
            kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
            padding=np.array([0, 0]),
        ),
        "c2": nir.Conv2d(
            input_shape=(3, 3), weight=q(rng.normal(0.3, 0.5, (2, 2, 3, 3))),
            bias=np.zeros(2), stride=1, padding=1, dilation=1, groups=1,
        ),
        "lif": nir.LIF(
            tau=np.full((2, 3, 3), 4.0), r=np.ones((2, 3, 3)),
            v_leak=np.zeros((2, 3, 3)), v_threshold=np.full((2, 3, 3), 0.5),
        ),
        "output": out,
    }
    edges = [("input", "c1"), ("c1", "li"), ("li", "pool"), ("pool", "c2"),
             ("c2", "lif"), ("lif", "output")]
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


@pytest.mark.parametrize(
    ("cores", "overlap", "lanes"),
    [(4, False, 1), (3, False, 1), (4, True, 1), (4, False, 0)],
)
def test_graded_memory_population_read_by_a_pool(
    tmp_path: Path, cores: int, overlap: bool, lanes: int
) -> None:
    """The pool's first read lands in the commit cycle of its graded memory source, so
    it must read through `_MemorySource.read_slot`."""
    from tests.test_conv_lanes import lane_plan

    plan, probes = lane_plan(
        _graded_pool_net(), lanes=lanes, cores=cores, overlap=overlap, probe_states=True
    )
    x = (np.random.default_rng(1).random((20, 36)) < 0.4).astype(np.int64)
    expected = v_run(plan, {"input": x}, T=20, probe=probes)
    emit_artifact(plan, tmp_path)
    got = run_rtl(plan, tmp_path, {"input": x}, T=20, probe=probes)
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]), err_msg=key,
        )
