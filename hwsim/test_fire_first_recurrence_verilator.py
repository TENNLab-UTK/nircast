"""RTL == plan model for a recurrent fire-first primitive with a one-step Delay.

`nirx.norse_alif` decides its spike from state alone, so its population commits `hist0`
in the output-only pre-pass, before the core's gather starts. The core's self-read must
therefore not go through `shifted_bus`, or the recurrent term `W z_t` arrives one step
before the plan model's `W z_{t-1}`. Needs Verilator.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import nir
import numpy as np
import pytest
from nirx.library import NorseALIF
from tests.test_fixed_int_source import _grid

import nircast
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run


def _recurrent_alif_graph(rng: np.random.Generator, n_in: int = 12, width: int = 8) -> nir.NIRGraph:
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([n_in])},
                metadata={"nirx.dtype": "int", "nirx.range": np.array([0, 1])},
            ),
            "l1": nir.Affine(weight=_grid(rng, (width, n_in), 1.5) + 0.8, bias=np.zeros(width)),
            "lif": NorseALIF(
                shape=(width,), tau_mem=4.0, tau_syn=2.0, tau_adapt=20.0,
                v_leak=0.0, v_th=1.0, v_reset=0.0, beta=0.5,
            ),
            "delay": nir.Delay(delay=np.ones(width)),
            "w_rec": nir.Linear(weight=_grid(rng, (width, width), 2.0) + 0.5),
            "output": nir.Output(output_type={"output": np.array([width])}),
        },
        edges=[
            ("input", "l1"),
            ("l1", "lif"),
            ("lif", "output"),
            ("lif", "delay"),
            ("delay", "w_rec"),
            ("w_rec", "lif"),
        ],
        type_check=False,
    )


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_recurrent_fire_first_rtl_matches_the_plan_model(cores: int, tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    graph = _recurrent_alif_graph(rng)
    x = (rng.random((150, 12)) < 0.5).astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph, target="verilog", domain="fixed", frac_bits=8, max_width=32,
            target_options={"arch": "cores", "cores": str(cores)},
            out_dir=tmp_path / "build",
        )
    plan = artifact.plan
    expected = np.asarray(v_run(plan, {"input": x}, T=x.shape[0], probe=())["output"])
    emit_artifact(plan, tmp_path / "rtl")
    got = np.asarray(run_rtl(plan, tmp_path / "rtl", {"input": x}, T=x.shape[0])["output"])
    assert expected.sum() > 0, "the fixture must fire so the recurrence is exercised"
    np.testing.assert_array_equal(got, expected)
