"""Verilator RTL simulation of the synthetic conv parameter-coverage fixtures.

Uses `test_conv_params_syntax.py`'s `FIXTURES`: bit-exact against `interp.py` on
outputs, and measured cycles per timestep equal to `structure.py::level_cycles` plus one
trailing `boundary_drain_cycles` term, since each fixture is a single bare conv block
feeding an output boundary (`Input -> Conv -> LIF -> Output`).

Each `v_threshold` was chosen so the random input (seeded from `zlib.crc32` of
`f"conv-params:{name}:{cores}"`, shared with `tests/test_verilog_conv_params.py`) makes the
network fire, so an all-zero output cannot pass.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest
from tests.test_verilog_lower import _config

from hwsim.test_conv_params_syntax import FIXTURES
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.structure import boundary_drain_cycles, level_cycles

T = 15

CASES = [(name, cores) for name, (_fn, counts) in FIXTURES.items() for cores in counts]


@pytest.mark.parametrize(("name", "cores"), CASES)
def test_rtl_matches_the_plan_model(name: str, cores: int, tmp_path: Path) -> None:
    fn, _counts = FIXTURES[name]
    graph = fn()

    plan = v_lower(graph, _config(), arch="cores", cores=cores)

    rng = np.random.default_rng(zlib.crc32(f"conv-params:{name}:{cores}".encode()))
    inputs: dict[str, np.ndarray] = {}
    for boundary in graph.inputs():
        inputs[boundary.name] = rng.uniform(-1.5, 1.5, size=(T, boundary.n))

    plan_out = v_run(plan, inputs, T=T, probe=())
    assert any(np.any(arr) for arr in plan_out.values()), (
        f"{name} cores={cores}: reference output is all-zero — this run would not "
        f"exercise the address generator's own real gather/accumulate path"
    )

    build_dir = tmp_path / f"{name}_{cores}"
    emit_artifact(plan, build_dir)
    rtl_out, cycles = run_rtl(
        plan, build_dir, inputs, T=T, probe=(), measure_cycles=True,
    )

    for key in plan_out:
        np.testing.assert_array_equal(
            rtl_out[key], plan_out[key],
            err_msg=f"{name} cores={cores}: mismatch on {key!r}",
        )

    expected_cycles = sum(level_cycles(plan)) + boundary_drain_cycles(plan) + 1
    assert cycles == [expected_cycles] * T, (
        f"{name} cores={cores}: measured cycles-per-timestep {cycles} != "
        f"structure.py's own prediction ({expected_cycles})"
    )
