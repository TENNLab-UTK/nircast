"""`dvs_gesture` (~24,600 neurons) in `arch="cores"` verifies bit-exactly against the
Python `domain='fixed'` artifact.

L1 (`AvgPool2dStage -> Conv2dStage`, 8,192 neurons) uses the nested-window
`ConvWeightMemory` realization; L2 (`AvgPool2dStage -> MatrixStage`, 11 neurons) is a
fused pool-matrix block.

Opt-in: `interp.py` takes ~250 s per held-out example (20 timesteps), independent of the
core budget. It is a functional per-neuron interpreter, so its work is
`O(neurons x taps per neuron)`, not `O(cycles)`: splitting L1 from 1 core (14.0M cycles
per timestep) to 64 cores (0.31M) leaves its run time unchanged.

All six held-out examples are checked (~25 minutes). Skipped by default; set
`NIRCAST_RUN_SLOW_NETWORK_TESTS=1` and run with `-s` to see per-example progress.

`--cores 6` is a plain global budget: three populations (`nir.lif@L0`/`@L1`/`@L2`) plus
two promoted pools (`nir.lif@L0~pool0`, `nir.lif@L1~pool1`) need at least five cores.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from nircast.activity import ActivityLog
from nircast.compiler import compile as nircast_compile
from nircast.passes.import_ import import_nir_file
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRCAST_RUN_SLOW_NETWORK_TESTS"),
    reason=(
        "opt-in only (~25 minutes) — set NIRCAST_RUN_SLOW_NETWORK_TESTS=1 to run; see "
        "this module's own docstring for why"
    ),
)

_REAL_NETWORKS = Path(__file__).parent / "corpus" / "real_networks"
FRAC_BITS = 8


def test_dvs_gesture_verifies_bit_exactly_in_cores_mode(tmp_path: Path) -> None:
    directory = _REAL_NETWORKS / "dvs_gesture"
    log = ActivityLog.load(directory / "dvs_gesture.activity.npz")
    graph = normalize(import_nir_file(directory / "dvs_gesture.nir"))
    T = log.arrays["input"].shape[0]
    n_examples = log.arrays["input"].shape[-1]

    cfg = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32,
    )
    v_plan = v_lower(graph, cfg, arch="cores", cores=6)
    net = nircast_compile(
        graph, target="python", domain="fixed", frac_bits=FRAC_BITS, max_width=32,
        out_dir=tmp_path / "py_build",
    )
    for b in range(n_examples):
        inputs = {"input": log.arrays["input"][:, :, b]}
        py_out = net.run(inputs=inputs, reset=True, T=T)
        v_out = v_run(v_plan, inputs, T=T)
        np.testing.assert_array_equal(
            py_out["output"][:, :, 0], v_out["output"][:, :, 0],
            err_msg=f"dvs_gesture: example {b}",
        )
        print(f"dvs_gesture example {b + 1}/{n_examples}: bit-exact")
