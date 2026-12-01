"""Synthetic parameter-coverage corpus for convolution.

The real corpus (`nmnist`/`dvs_gesture`, `tests/test_verilog_conv_networks.py`) is
entirely `stride=1, padding=2, dilation=1, groups=1`, every pool `stride=2, padding=0`,
with no `Conv1d`. In hardware `stride`, `dilation`, and `groups` are live arithmetic
(`emit.py::_build_conv_bare_address`'s nested `iy`/`ix` counters), so each value needs
coverage: `stride ∈ {1, 2}`, `dilation ∈ {1, 2}`, `groups ∈ {1, C_in}` (depthwise),
asymmetric padding, non-square input, `Conv1d`.

Checks `lower()`/`interp.run()` against the Python `domain='fixed'` target
(`test_verilog_conv_networks.py`'s `_bit_exact_against_python`), with no toolchain, so
this stays in the default `pytest` gate. The Verilator check for the same fixtures is
`hwsim/test_conv_params_verilator.py` (needs `~/tools/oss-cad-suite`).

Every fixture uses `arch="cores"` at more than one core count. Spatial mode's
`FanIn`-based conv realization does not use `ConvWeightMemory`'s arithmetic addressing,
so it is out of scope here.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from nircast.compiler import compile as nircast_compile
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from tests.test_verilog_lower import (
    _config,
    _conv1d_param_lif_graph,
    _conv_param_lif_graph,
)

T = 15

#: name -> (graph builder, core counts to check). The builders' `v_threshold`/
#: `weight_scale=0.3`/`weight_seed=0` defaults were checked by hand to fire reliably
#: with this file's `zlib.crc32`-derived input seed; firing is a property of the
#: (fixture, seeding scheme) pair, and an all-zero run would hide a bug.
FIXTURES: dict[str, tuple[Callable[[], PopulationGraph], tuple[int, ...]]] = {
    "stride2": (
        lambda: _conv_param_lif_graph(
            in_shape=(1, 6, 6), weight_shape=(2, 1, 3, 3), stride=2, padding=1,
            v_threshold=0.05,
        ),
        (1, 2),
    ),
    "dilation2": (
        lambda: _conv_param_lif_graph(
            in_shape=(1, 6, 6), weight_shape=(2, 1, 3, 3), stride=1, padding=2,
            dilation=2, v_threshold=0.1,
        ),
        (1, 2),
    ),
    "depthwise": (
        lambda: _conv_param_lif_graph(
            in_shape=(4, 5, 5), weight_shape=(4, 1, 3, 3), stride=1, padding=1,
            groups=4, v_threshold=0.1,
        ),
        (1, 2, 4),
    ),
    "asymmetric_padding": (
        # A 2x2 kernel at dilation=1: `padding="same"` needs `dilation*(kernel-1)=1`
        # pixel in total, `(0, 1)` (low, high). This asymmetric shape is one only
        # `passes/import_/transcribe.py::_resolve_padding` produces; an int or
        # per-dimension tuple is always `low == high`.
        lambda: _conv_param_lif_graph(
            in_shape=(1, 5, 5), weight_shape=(2, 1, 2, 2), stride=1, padding="same",
            v_threshold=0.05,
        ),
        (1, 2),
    ),
    "non_square_input": (
        lambda: _conv_param_lif_graph(
            in_shape=(1, 4, 7), weight_shape=(2, 1, 3, 3), stride=1, padding=1,
            v_threshold=0.1,
        ),
        (1, 2),
    ),
    "conv1d": (
        lambda: _conv1d_param_lif_graph(
            in_shape=(1, 8), weight_shape=(2, 1, 3), stride=1, padding=1,
            v_threshold=0.05,
        ),
        (1, 2),
    ),
    "conv1d_depthwise": (
        lambda: _conv1d_param_lif_graph(
            in_shape=(3, 8), weight_shape=(3, 1, 3), stride=1, padding=1, groups=3,
            v_threshold=0.05,
        ),
        (1, 2),
    ),
}

CASES = [(name, cores) for name, (_fn, counts) in FIXTURES.items() for cores in counts]


@pytest.mark.parametrize(("name", "cores"), CASES)
def test_synthetic_conv_param_fixture_verifies_bit_exactly(
    name: str, cores: int, tmp_path: Path
) -> None:
    fn, _counts = FIXTURES[name]
    graph = fn()
    cfg: CompileConfig = _config()

    v_plan = v_lower(graph, cfg, arch="cores", cores=cores)
    net = nircast_compile(
        graph, target="python", domain="fixed", frac_bits=cfg.frac_bits,
        max_width=cfg.max_width, out_dir=tmp_path / "py_build",
    )

    rng = np.random.default_rng(zlib.crc32(f"conv-params:{name}:{cores}".encode()))
    inputs: dict[str, np.ndarray] = {}
    for boundary in graph.inputs():
        inputs[boundary.name] = rng.uniform(-1.5, 1.5, size=(T, boundary.n))

    py_out = net.run(inputs=inputs, reset=True, T=T)
    v_out = v_run(v_plan, inputs, T=T)

    assert any(np.any(arr) for arr in v_out.values()), (
        f"{name} cores={cores}: reference output is all-zero — this run would not "
        f"exercise the address generator's own real gather/accumulate path"
    )
    for key in py_out:
        np.testing.assert_array_equal(
            py_out[key][:, :, 0], v_out[key][:, :, 0],
            err_msg=f"{name} cores={cores}: mismatch on {key!r}",
        )
