"""RTL == plan model for the streaming event readback (one row per cycle).

A core whose weight-memory blocks are all `EventWeightMemory` and that has no wired
fan-in (`structure.py::core_is_event_streaming`) reads its settled accumulators straight
into the port sum and commits one row per cycle, addressing the state RAM, parameter
ROM, accumulator select and any bias ROM one row ahead. These tests check it bit for bit
against the plan model on an SHD-shaped network (both event engines, 2 and more cores,
a population above the 64-row ROM threshold with a bias), check the plan contains
streaming cores, and check it is faster than the generic per-row window (the same
network with the predicate forced off). Needs Verilator.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import nir
import numpy as np
import pytest

import nircast
import nircast.targets.verilog.emit as emit_mod
import nircast.targets.verilog.resources as resources_mod
import nircast.targets.verilog.structure as structure_mod
from hwsim.test_csr_scan_verilator import T, _input, _lif, _output
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.structure import (
    boundary_drain_cycles,
    core_is_event_streaming,
    level_cycles,
)

_PROFILE = Path("activity.npz")


def _network(rng: np.random.Generator, n_in: int, n_h: int, bias: bool) -> nir.NIRGraph:
    """The Norse ALIF topology in miniature (binary input -> recurrent LIF -> LIF
    readout), input weights optionally with a per-row bias, on the 2^-8 grid."""
    n_o = 6

    def q(a: np.ndarray) -> np.ndarray:
        return np.round(a * 256) / 256

    w_in = (
        nir.Affine(
            weight=q(rng.normal(0, 0.96, (n_h, n_in))),
            bias=q(rng.normal(0, 0.3, n_h)),
        )
        if bias
        else nir.Linear(weight=q(rng.normal(0, 0.96, (n_h, n_in))))
    )
    return nir.NIRGraph(
        nodes={
            "input": _input(n_in),
            "w_in": w_in,
            "h": _lif(n_h, 4.0),
            "w_rec": nir.Linear(weight=q(rng.normal(0, 0.4, (n_h, n_h)))),
            "d": nir.Delay(delay=np.ones(n_h)),
            "w_out": nir.Linear(weight=q(rng.normal(0, 1.6, (n_o, n_h)))),
            "o": _lif(n_o, 4.0),
            "output": _output(n_o),
        },
        edges=[
            ("input", "w_in"), ("w_in", "h"), ("h", "w_rec"), ("w_rec", "d"),
            ("d", "h"), ("h", "w_out"), ("w_out", "o"), ("o", "output"),
        ],
        type_check=False,
    )


def _compile(graph: nir.NIRGraph, cores: int, strategy: str):
    with warnings.catch_warnings(), tempfile.TemporaryDirectory() as out:
        warnings.simplefilter("ignore")
        return nircast.compile(
            graph, target="verilog", domain="fixed", frac_bits=8, max_width=48,
            strategy_overrides={"*": strategy}, profile=_PROFILE,
            target_options={"arch": "cores", "cores": str(cores)}, out_dir=out,
        ).plan


def _run(plan, x: np.ndarray, tmp_path: Path, tag: str) -> float:
    expected = np.asarray(v_run(plan, {"input": x}, T=T, probe=())["output"])
    rtl = tmp_path / tag
    emit_artifact(plan, rtl)
    got, cycles = run_rtl(plan, rtl, {"input": x}, T=T, measure_cycles=True)
    assert expected.sum() > 0, "the readout must spike or this proves nothing"
    np.testing.assert_array_equal(np.asarray(got["output"]), expected)
    ceiling = sum(level_cycles(plan)) + boundary_drain_cycles(plan) + 1
    assert max(cycles) <= ceiling
    return sum(cycles) / len(cycles)


@pytest.mark.parametrize("strategy", ["event-driven", "event-wide"])
@pytest.mark.parametrize(
    ("n_h", "cores", "bias"),
    [(40, 2, False), (40, 3, True), (72, 2, True), (140, 2, True)],
)
def test_streaming_readback_matches_the_plan_model(
    strategy: str, n_h: int, cores: int, bias: bool, tmp_path: Path
) -> None:
    graph = _network(np.random.default_rng(5), 64, n_h, bias)
    plan = _compile(graph, cores, strategy)
    streaming = [core_is_event_streaming(c) for c in plan.cores]
    assert any(streaming), "no streaming core was built"
    x = (np.random.default_rng(1).random((T, 64)) < 0.2).astype(np.int64)
    _run(plan, x, tmp_path, "stream")


def test_streaming_is_faster_than_the_per_row_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _network(np.random.default_rng(5), 64, 40, True)
    x = (np.random.default_rng(1).random((T, 64)) < 0.2).astype(np.int64)
    fast = _run(_compile(graph, 2, "event-wide"), x, tmp_path, "fast")
    for module in (structure_mod, emit_mod, resources_mod):
        monkeypatch.setattr(module, "core_is_event_streaming", lambda core: False)
    slow_plan = _compile(graph, 2, "event-wide")
    slow = _run(slow_plan, x, tmp_path, "slow")
    assert fast < slow


def _wired_network(rng: np.random.Generator, source: str, n: int = 32) -> nir.NIRGraph:
    """A streaming core with wired fan-in: ``b`` gets an event block from the binary
    input and an identity edge from ``source``: ``"li"`` (continuous, memory-realized
    history, so the wired read goes through a registered bank) or ``"lif"`` (spiking,
    shift-register history). A direct edge from the input boundary is folded into the
    Linear at import, so it cannot be written in NIR."""
    n_in = n

    def q(m: np.ndarray) -> np.ndarray:
        return np.round(m * 256) / 256

    nodes: dict[str, nir.NIRNode] = {
        "input": _input(n_in),
        "w_b": nir.Linear(weight=q(rng.normal(0, 0.8, (n, n_in)))),
        "b": _lif(n, 4.0),
        "output": _output(n),
    }
    edges = [("input", "w_b"), ("w_b", "b"), ("b", "output")]
    nodes["w_a"] = nir.Linear(weight=q(rng.normal(0.4, 0.6, (n, n_in))))
    nodes["a"] = (
        _lif(n, 4.0)
        if source == "lif"
        else nir.LI(tau=np.full(n, 4.0), r=np.ones(n), v_leak=np.zeros(n))
    )
    edges += [("input", "w_a"), ("w_a", "a"), ("a", "b")]
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


@pytest.mark.parametrize("source", ["li", "lif"])
@pytest.mark.parametrize("strategy", ["event-driven", "event-wide"])
def test_streaming_core_with_wired_fan_in(
    source: str, strategy: str, tmp_path: Path
) -> None:
    from nircast.targets.verilog.structure import history_realization_by_source

    graph = _wired_network(np.random.default_rng(2), source)
    plan = _compile(graph, 3, strategy)
    wired = [
        c for c in plan.cores
        if any(f.groups for fs in c.wired_fan_in.values() for f in fs)
    ]
    assert wired and all(core_is_event_streaming(c) for c in wired)
    realization = history_realization_by_source(plan)
    wired_source = next(
        t.source for c in wired for fs in c.wired_fan_in.values()
        for f in fs for g in f.groups for t in g.terms
    )
    assert (realization.get(wired_source) == "memory") == (source == "li")
    x = (np.random.default_rng(1).random((T, 32)) < 0.3).astype(np.int64)
    _run(plan, x, tmp_path, "wired")


@pytest.mark.parametrize("strategy", ["dense-scan", "csr-scan"])
def test_wired_spiking_source_keeps_its_sign(strategy: str, tmp_path: Path) -> None:
    """The cores-mode wired read of an event-classified source must keep a spike
    positive: `1 << frac_bits` rebuilt in `frac_bits + 1` bits would sign-extend to
    `-(1 << frac_bits)`."""
    graph = _wired_network(np.random.default_rng(2), "lif")
    plan = _compile(graph, 3, strategy)
    x = (np.random.default_rng(1).random((T, 32)) < 0.3).astype(np.int64)
    _run(plan, x, tmp_path, "wired")
