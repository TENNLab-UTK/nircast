"""The ``wire`` pin realizes an exact-selection matrix block (identity or permutation,
weights 1, no bias) as a plain wire in cores mode."""

from __future__ import annotations

import nir
import numpy as np
import pytest

from nircast.diagnostics import NircastError
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import CSRWeightMemory, EventWeightMemory
from nircast.targets.verilog.structure import core_is_event_streaming
from tests.test_verilog_lower_cores import _normalized
from tests.test_verilog_resources import (
    _EVENT_PROFILE,
    _LIF_SELF_LOOP,
    _assert_matches_rtl,
    _event_lif,
    _real_output,
    _sparse_weights,
)

KICK = "input:output->nir.lif@L0:input"


def _real_input(n: int) -> nir.Input:
    """A real-valued input in the destination's fixed-point scale.

    A binary int boundary feeding a real population is rescaled by the matrix, so an
    identity there is a gain of 2**frac_bits, not a wire."""
    node = nir.Input(input_type={"input": np.array([n])})
    node.metadata = {"nirx.dtype": "real", "nirx.range": [0.0, 16.0]}
    return node


def _kick_graph(kick: np.ndarray, n: int = 16, bias: np.ndarray | None = None):
    rng = np.random.default_rng(6)
    kick_node = (
        nir.Affine(weight=kick, bias=bias) if bias is not None
        else nir.Linear(weight=kick)
    )
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": _real_input(n),
                "kick": kick_node,
                "pop": _event_lif(n),
                "rec": nir.Linear(weight=_sparse_weights(rng, (n, n), 0.3)),
                "delay": nir.Delay(delay=np.ones(n)),
                "output": _real_output(n),
            },
            edges=[
                ("input", "kick"), ("kick", "pop"), ("pop", "output"),
                ("pop", "rec"), ("rec", "delay"), ("delay", "pop"),
            ],
            type_check=False,
        )
    )


def _plan(graph, overrides: dict[str, str], cores: int = 1):
    return lower(
        graph,
        CompileConfig(
            target="verilog", domain="fixed", frac_bits=8, max_width=32,
            strategy_overrides=overrides, profile=_EVENT_PROFILE,
        ),
        arch="cores", cores=cores,
    )


def _inputs(n: int, T: int = 24) -> np.ndarray:
    """A one-shot kick then silence, on the 2**-8 grid."""
    x = np.zeros((T, n))
    x[0] = np.round(np.random.default_rng(3).uniform(8.0, 16.0, n) * 256) / 256
    return x


@pytest.mark.parametrize("cores", [1, 2])
def test_wire_pin_matches_the_matrix_block_and_drops_its_memory(cores: int) -> None:
    graph = _kick_graph(np.eye(16))
    pins = {"*": "csr-scan", _LIF_SELF_LOOP: "event-driven"}
    matrix = _plan(graph, pins, cores)
    wired = _plan(graph, {**pins, KICK: "wire"}, cores)
    assert any(
        isinstance(m, CSRWeightMemory)
        for c in matrix.cores for ms in c.weight_memory.values() for m in ms
    )
    for core in wired.cores:
        assert all(
            isinstance(m, EventWeightMemory)
            for ms in core.weight_memory.values() for m in ms
        )
        assert any(f.groups for fs in core.wired_fan_in.values() for f in fs)
        assert core_is_event_streaming(core)
    x = _inputs(16)
    expected = v_run(matrix, {"input": x}, T=len(x), probe=())
    got = v_run(wired, {"input": x}, T=len(x), probe=())
    assert np.asarray(expected["output"]).sum() > 0
    np.testing.assert_array_equal(
        np.asarray(got["output"]), np.asarray(expected["output"])
    )


def test_wire_pin_accepts_a_permutation() -> None:
    perm = np.eye(16)[np.random.default_rng(1).permutation(16)]
    graph = _kick_graph(perm)
    pins = {"*": "csr-scan", _LIF_SELF_LOOP: "event-driven"}
    x = _inputs(16)
    expected = v_run(_plan(graph, pins), {"input": x}, T=len(x), probe=())
    got = v_run(_plan(graph, {**pins, KICK: "wire"}), {"input": x}, T=len(x), probe=())
    np.testing.assert_array_equal(
        np.asarray(got["output"]), np.asarray(expected["output"])
    )


@pytest.mark.parametrize(
    ("kick", "bias", "why"),
    [
        (2.0 * np.eye(16), None, "not 1"),
        (np.eye(16) + np.diag(np.ones(15), 1), None, "nonzero weights"),
        (np.eye(16), np.full(16, 0.5), "bias"),
        (np.diag([1.0] * 15 + [0.0]), None, "nonzero weights"),
    ],
)
def test_wire_pin_refuses_a_block_that_is_not_an_exact_selection(
    kick: np.ndarray, bias: np.ndarray | None, why: str
) -> None:
    graph = _kick_graph(kick, bias=bias)
    with pytest.raises(NircastError) as caught:
        _plan(graph, {"*": "csr-scan", KICK: "wire"})
    assert caught.value.code == "wire-not-identity"
    assert why in str(caught.value)


@pytest.mark.parametrize("cores", [1, 3])
def test_wired_event_core_resource_estimate_matches_emitted_rtl(cores: int) -> None:
    plan = _plan(
        _kick_graph(np.eye(16)),
        {"*": "csr-scan", _LIF_SELF_LOOP: "event-driven", KICK: "wire"}, cores,
    )
    _assert_matches_rtl(plan, cores)
