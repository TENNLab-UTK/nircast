"""RTL simulation for integer-typed sources in the `fixed` domain.

The RTL of a network fed by a `dtype=int` boundary must equal the plan model and fire
like the Python `fixed` artifact; comparing against the plan model alone would pass
a design that is silent in fixed point. Needs Verilator.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import nir
import numpy as np
import pytest
from tests.test_fixed_int_source import (
    F,
    _conv_pool_graph,
    _python_spikes,
    _scale_f_into_int_graph,
    _spiking_graph,
)

import nircast
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run

_CASES = {
    "dense": (_spiking_graph, 12, 60),
    "conv_pool_conv": (_conv_pool_graph, 36, 60),
    # A scale-f spike into a native-integer neuron (`ir/scale.py`).
    "scale_f_into_int": (_scale_f_into_int_graph, 12, 60),
}


@pytest.mark.parametrize(
    "options", [{"arch": "spatial"}, {"arch": "cores", "cores": "4"}]
)
@pytest.mark.parametrize("name", sorted(_CASES))
def test_rtl_of_an_integer_fed_network_fires_like_python_fixed(
    name: str, options: dict[str, str], tmp_path: Path
) -> None:
    build, n_in, steps = _CASES[name]
    rng = np.random.default_rng(11)
    graph: nir.NIRGraph = build(rng)
    x = (rng.random((steps, n_in, 1)) < 0.5).astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph, target="verilog", domain="fixed", frac_bits=F, max_width=32,
            target_options=options,
            out_dir=tmp_path / "build",
        )
    plan = artifact.plan
    inputs = {"input": x[..., 0]}
    plan_out = v_run(plan, inputs, T=steps, probe=())
    emit_artifact(plan, tmp_path / "rtl")
    rtl_out = run_rtl(plan, tmp_path / "rtl", inputs, T=steps)
    for key in plan_out:
        np.testing.assert_array_equal(rtl_out[key], plan_out[key], err_msg=key)
    spikes = int(np.asarray(rtl_out["output"]).sum())
    assert spikes > 0
    assert spikes == _python_spikes(graph, x, "fixed", tmp_path / "py")
