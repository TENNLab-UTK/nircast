"""RTL == plan for real multiplies by a power-of-two / two-shift constant.

These are emitted as shift-and-subtract (`emit.py::_const_real_mul`). Inputs are signed
so the floor rounding of the final `>>> f` is exercised on negative products, where a
per-term shift would be wrong.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.test_hoist import _tau_graph
from tests.test_verilog_interp import FRAC_BITS

from hwsim.verilator_check import run_rtl
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower

T = 24


@pytest.mark.parametrize("tau", [2.0, 4.0, 8.0, 16.0, 32.0, 3.0])
@pytest.mark.parametrize("cores", [1, 2])
def test_rtl_matches_plan_model(tau: float, cores: int, tmp_path: Path) -> None:
    graph = _tau_graph(np.full(4, tau))
    cfg = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
    )
    plan = lower(graph, cfg, arch="cores", cores=cores)
    rng = np.random.default_rng(int(tau * 10) + cores)
    inputs = {"input": rng.uniform(-1.5, 1.5, size=(T, 4))}
    plan_out = v_run(plan, inputs, T=T, probe=())
    emit_artifact(plan, tmp_path)
    rtl_out = run_rtl(plan, tmp_path, inputs, T=T, probe=())
    assert plan_out["output"].any(), "vacuous: the network never spiked"
    for key in plan_out:
        np.testing.assert_array_equal(plan_out[key], rtl_out[key], err_msg=key)
