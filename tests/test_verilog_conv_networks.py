"""Convolution and pooling in spatial mode, on the trained conv/pool corpus fixtures.

Each fixture's activity log was recorded from the trained model in `float64` and is
checked elsewhere (`test_real_networks.py`) with a tolerance; a `domain='fixed'` Verilog
build cannot match it bit-exactly. Here "bit-exact" means matching the Python target's
`domain='fixed'` artifact, driven by the fixture's trained weights and held-out
examples.

`_bit_exact_against_python` drives `lower()`/`interp.run()` directly, with no RTL
emission. `test_nmnist_verifies_through_the_real_runner_path` goes through
`nircast.compile`/`record`/`verify` once, since emitting RTL for ~9,300 unrolled
neurons takes minutes.

Only the four `nmnist`-shaped fixtures (~9,300 neurons) run here. The `dvs_gesture`-
shaped ones (~24,600 neurons) take ~460 s per example in `interp.run()` and over 5
minutes to emit; see `test_verilog_dvs_gesture_spatial.py`.

The two `_if` fixtures (`norse_nmnist_if`, `norse_dvs_gesture_if`) have no leak and no
declared `range=`, so they compile with `warning[assumed-bound]`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nircast.activity import ActivityLog, record, verify
from nircast.compiler import compile as nircast_compile
from nircast.diagnostics import NircastWarning
from nircast.passes.import_ import import_nir_file
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower

_REAL_NETWORKS = Path(__file__).parent / "corpus" / "real_networks"
FRAC_BITS = 8


def _bit_exact_against_python(
    name: str, tmp_path: Path, *, max_width: int = 32,
) -> None:
    """`lower()`/`interp.run()` against the Python target's `domain='fixed'` artifact,
    no RTL emission, on every held-out example in the fixture's activity log."""
    directory = _REAL_NETWORKS / name
    log = ActivityLog.load(directory / f"{name}.activity.npz")
    graph = normalize(import_nir_file(directory / f"{name}.nir"))
    T = log.arrays["input"].shape[0]
    n_examples = log.arrays["input"].shape[-1]

    v_plan = v_lower(
        graph,
        CompileConfig(
            target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=max_width,
        ),
    )
    net = nircast_compile(
        graph, target="python", domain="fixed", frac_bits=FRAC_BITS,
        max_width=max_width, out_dir=tmp_path / "py_build",
    )
    for b in range(n_examples):
        inputs = {"input": log.arrays["input"][:, :, b]}
        py_out = net.run(inputs=inputs, reset=True, T=T)
        v_out = v_run(v_plan, inputs, T=T)
        np.testing.assert_array_equal(
            py_out["output"][:, :, 0], v_out["output"][:, :, 0],
            err_msg=f"{name}: example {b}",
        )


@pytest.mark.parametrize("name", ["nmnist", "norse_nmnist"])
def test_conv_network_verifies_bit_exactly(name: str, tmp_path: Path) -> None:
    _bit_exact_against_python(name, tmp_path, max_width=32)


@pytest.mark.parametrize("name", ["nmnist_cuba", "norse_nmnist_cuba"])
def test_cuba_conv_network_verifies_bit_exactly(name: str, tmp_path: Path) -> None:
    """`CubaLIF`'s two-state dynamics need `--max-width 40` at `--frac-bits 8`
    (`_REAL_NETWORK_MAX_WIDTH`)."""
    _bit_exact_against_python(name, tmp_path, max_width=40)


def test_nmnist_verifies_through_the_real_runner_path(tmp_path: Path) -> None:
    """The `nircast.compile`/`record`/`verify` path, once, on the smallest conv
    fixture, with one held-out example (`CompileConfig.batch`'s default).

    `arch="cores"` is passed explicitly: empty `target_options` resolve to
    `arch="spatial"`, and this test is meant to cover cores mode, which fits real
    networks in block RAM."""
    name = "nmnist"
    nir_path = _REAL_NETWORKS / name / f"{name}.nir"
    activity = ActivityLog.load(_REAL_NETWORKS / name / f"{name}.activity.npz")
    inputs = {
        boundary: array[:, :, :1]
        for boundary, array in activity.arrays.items()
        if boundary in activity.inputs
    }

    py_dir = tmp_path / "py_build"
    v_dir = tmp_path / "v_build"
    common: dict[str, Any] = dict(
        domain="fixed", frac_bits=FRAC_BITS, max_width=32, use_calibration=False,
    )
    nircast_compile(str(nir_path), target="python", out_dir=py_dir, **common)
    nircast_compile(
        str(nir_path), target="verilog", out_dir=v_dir,
        # 3 cores: `nmnist`'s L1 pool is a `PoolPlan` participant (`_allocate_cores`)
        # on top of the two populations.
        target_options={"arch": "cores", "cores": "3"}, **common,
    )

    reference = record(py_dir, inputs, out=tmp_path / "reference.npz")
    report = verify(v_dir, reference)

    assert report.ok, [
        (d.probe, d.timestep, float((d.expected - d.actual).max()))
        for d in report.divergences
    ]


# -- the two `_if` fixtures --------------------------------------------------------


@pytest.mark.parametrize("name", ["norse_nmnist_if", "norse_dvs_gesture_if"])
def test_if_conv_network_compiles_and_verifies_with_an_assumed_bound(
    name: str, tmp_path: Path
) -> None:
    """`IF` has no leak and neither export declares `range=`, so both compile with
    `warning[assumed-bound]` and verify bit-exactly."""
    with pytest.warns(NircastWarning, match="assumed-bound"):
        _bit_exact_against_python(name, tmp_path, max_width=32)
