"""RTL == plan model for a primitive that uses a boolean in arithmetic (Spyx's reset).

Spyx LIF subtracts ``v_threshold * (v > thresh)``: a real times a bool. Sign-extending
the one-bit bool would make a fired neuron add the threshold instead of subtracting it.
Needs Verilator (not in the default gate).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from nirx.primitives.types import DType
from tests.test_fixed_int_source import _spiking_graph

import nircast
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import _signed, emit_artifact
from nircast.targets.verilog.interp import run as v_run


def test_a_bool_operand_is_zero_extended() -> None:
    assert _signed(DType.BOOL) is False
    assert _signed(DType.REAL) is True and _signed(DType.INT) is True


@pytest.mark.parametrize("cores", [2, 3])
def test_spyx_reset_in_the_rtl_matches_the_plan_model(cores: int, tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    graph = _spiking_graph(rng)
    x = (rng.random((120, 12)) < 0.5).astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph, target="verilog", domain="fixed", frac_bits=8, max_width=32,
            semantics="spyx", target_options={"arch": "cores", "cores": str(cores)},
            out_dir=tmp_path / "build",
        )
    plan = artifact.plan
    expected = np.asarray(v_run(plan, {"input": x}, T=x.shape[0], probe=())["output"])
    emit_artifact(plan, tmp_path / "rtl")
    got = np.asarray(run_rtl(plan, tmp_path / "rtl", {"input": x}, T=x.shape[0])["output"])
    assert expected.sum() > 0, "the fixture must fire so the reset path is exercised"
    np.testing.assert_array_equal(got, expected)
