"""`dvs_gesture` (~24,600 neurons) in `arch="spatial"`: `interp.run()` on the
`VerilogPlan` matches the Python `domain='fixed'` artifact bit-exactly. No RTL emitted.

Emitting spatial RTL for this network (one unrolled instance per neuron) takes more than
5 minutes, so spatial RTL coverage comes from the synthetic `dvs_gesture`-shaped
fixtures in `hwsim/test_promoted_pool_verilator.py`. This file checks `PoolPlan` /
`_build_pool_module` against the network's L1 (`AvgPool2dStage -> Conv2dStage`) and L2
(`AvgPool2dStage -> MatrixStage`) fused pools.

Slow (~250-460 s per example); skipped unless `NIRCAST_RUN_SLOW_NETWORK_TESTS=1`.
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
        "opt-in only (~250-460s/example) — set NIRCAST_RUN_SLOW_NETWORK_TESTS=1 to "
        "run; see this module's own docstring for why"
    ),
)

_REAL_NETWORKS = Path(__file__).parent / "corpus" / "real_networks"
FRAC_BITS = 8


def test_dvs_gesture_verifies_bit_exactly_in_spatial_mode(tmp_path: Path) -> None:
    directory = _REAL_NETWORKS / "dvs_gesture"
    log = ActivityLog.load(directory / "dvs_gesture.activity.npz")
    graph = normalize(import_nir_file(directory / "dvs_gesture.nir"))
    T = log.arrays["input"].shape[0]
    n_examples = log.arrays["input"].shape[-1]

    cfg = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32,
    )
    v_plan = v_lower(graph, cfg, arch="spatial")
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
            err_msg=f"dvs_gesture (spatial): example {b}",
        )
        print(f"dvs_gesture (spatial) example {b + 1}/{n_examples}: bit-exact")
