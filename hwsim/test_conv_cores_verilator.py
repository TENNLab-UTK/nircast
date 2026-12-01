"""Verilator RTL == plan checks for the cores-mode conv and pool fixtures.

Outputs must be bit-exact against `interp.py`, and measured cycles per timestep must
equal `structure.py::level_cycles` (the `kernel_size + 1` per-row `ConvWeightMemory`
cost). Every case asserts the reference output is nonzero somewhere, so an all-zero run
cannot pass by accident.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest

from hwsim.test_conv_cores_syntax import FIXTURES
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.structure import boundary_drain_cycles, level_cycles

T = 10

CASES = [(name, cores) for name, (_fn, _cfg, counts) in FIXTURES.items()
         for cores in counts]


@pytest.mark.parametrize(("name", "cores"), CASES)
def test_rtl_matches_the_plan_model(name: str, cores: int, tmp_path: Path) -> None:
    fn, cfg, _counts = FIXTURES[name]
    graph = fn()

    plan = v_lower(graph, cfg, arch="cores", cores=cores)

    rng = np.random.default_rng(zlib.crc32(f"conv-cores:{name}:{cores}".encode()))
    inputs: dict[str, np.ndarray] = {}
    for boundary in graph.inputs():
        inputs[boundary.name] = rng.uniform(-1.5, 1.5, size=(T, boundary.n))

    plan_out = v_run(plan, inputs, T=T, probe=())
    assert any(np.any(arr) for arr in plan_out.values()), (
        f"{name} cores={cores}: reference output is all-zero — this run would not "
        f"have caught a real dispatch bug (see this module's own docstring)"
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

    # +1: the drain cycle every `arch="cores"` build needs.
    # `boundary_drain_cycles(plan)` is nonzero only when the output boundary is
    # matrix/conv-fed (0 for these fixtures).
    expected_cycles = sum(level_cycles(plan)) + 1 + boundary_drain_cycles(plan)
    assert cycles == [expected_cycles] * T, (
        f"{name} cores={cores}: measured cycles-per-timestep {cycles} != "
        f"structure.py's own prediction ({expected_cycles})"
    )
