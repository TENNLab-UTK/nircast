"""RTL == plan model for a pool fused directly onto an input boundary.

Every arch, both pool kinds, binary and real inputs; checks the output and the LIF's
membrane at every step. A binary `int` boundary into a sum pool exercises the sign of
1-bit taps in the spatial arch. Needs Verilator.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from tests.test_verilog_lower import _config
from tests.test_verilog_pool_on_input import (
    ARCHS,
    CASES,
    T,
    pool_on_input_graph,
    stimulus,
)

from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower


@pytest.mark.parametrize(("arch", "cores"), ARCHS)
@pytest.mark.parametrize(("average", "binary"), CASES)
def test_pool_on_input_rtl_matches_the_plan_model(
    average: bool, binary: bool, arch: str, cores: int | None, tmp_path: Path
) -> None:
    graph = pool_on_input_graph(average=average, binary=binary)
    x = stimulus(binary)
    config = dataclasses.replace(_config(), probes=("lif2.v",))
    kwargs = {"arch": arch} if cores is None else {"arch": arch, "cores": cores}
    plan = v_lower(graph, config, **kwargs)
    pid = next(iter(plan.by_population() or plan.cores_by_population()))
    probes = (f"{pid}.v",)
    expected = v_run(plan, {"input": x}, T=T, probe=probes)
    assert np.asarray(expected["output"]).sum() > 0
    emit_artifact(plan, tmp_path / "rtl")
    got = run_rtl(plan, tmp_path / "rtl", {"input": x}, T=T, probe=probes)
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]), err_msg=key,
        )
