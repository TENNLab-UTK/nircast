"""The `dvs_gesture` network under RTL simulation.

Runs the `nircast.compile -> record -> verify` runner path with `arch="cores"`
(`--cores 6`: three populations plus two promoted-pool participants), with the same bar
as `test_nmnist_verifies_through_the_real_runner_path`.

One held-out example takes about 205 s (python compile 5.3 s, Verilog compile+emit 14.3
s, `record` 0.1 s, Verilator in `verify` 185.2 s). Verilator dominates and scales
roughly linearly with example count, so all six held-out examples take about 20 minutes.

Skipped by default; set `NIRCAST_RUN_SLOW_NETWORK_TESTS=1` to run
(`uv run pytest hwsim/test_dvs_gesture_verilator.py -s` after
`source ~/tools/oss-cad-suite/environment`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from nircast.activity import ActivityLog, record, verify
from nircast.compiler import compile as nircast_compile

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRCAST_RUN_SLOW_NETWORK_TESTS"),
    reason=(
        "opt-in only (~20 minutes, real Verilator) — set "
        "NIRCAST_RUN_SLOW_NETWORK_TESTS=1 to run; see this module's own docstring "
        "for why"
    ),
)

_REAL_NETWORKS = Path(__file__).parent.parent / "tests" / "corpus" / "real_networks"
FRAC_BITS = 8


def test_dvs_gesture_reaches_rung_2_through_the_real_runner_path(
    tmp_path: Path,
) -> None:
    name = "dvs_gesture"
    nir_path = _REAL_NETWORKS / name / f"{name}.nir"
    activity = ActivityLog.load(_REAL_NETWORKS / name / f"{name}.activity.npz")
    n_examples = activity.arrays["input"].shape[-1]

    py_dir = tmp_path / "py_build"
    v_dir = tmp_path / "v_build"
    common: dict[str, Any] = dict(
        domain="fixed", frac_bits=FRAC_BITS, max_width=32, use_calibration=False,
    )
    nircast_compile(str(nir_path), target="python", out_dir=py_dir, **common)
    nircast_compile(
        str(nir_path), target="verilog", out_dir=v_dir,
        target_options={"arch": "cores", "cores": "6"}, **common,
    )

    for b in range(n_examples):
        inputs = {
            boundary: array[:, :, b : b + 1]
            for boundary, array in activity.arrays.items()
            if boundary in activity.inputs
        }
        reference = record(py_dir, inputs, out=tmp_path / f"reference_{b}.npz")
        report = verify(v_dir, reference)
        assert report.ok, [
            (d.probe, d.timestep, float((d.expected - d.actual).max()))
            for d in report.divergences
        ]
        print(f"dvs_gesture (RTL simulation) example {b + 1}/{n_examples}: bit-exact")
