"""Verilator RTL simulation of promoted pools.

Uses `test_promoted_pool_syntax.py`'s `FIXTURES`/`FIXTURES_SPATIAL`: bit-exact against
`interp.py` on outputs, and measured cycles per timestep equal to
`structure.py::level_cycles`. A promoted pool's block always feeds a downstream
population here (a fused pool block feeding a boundary is refused), so
`boundary_drain_cycles(plan) == 0`.

`weight_seed=0`/`lif2_threshold=0.05` were checked per case to make the network fire
with this file's `zlib.crc32`-derived input seed, so an all-zero output cannot pass.

The `(3, 5)` core-count spread forces both a single-chunk and a multi-chunk pool for
every fixture, covering a same-level stale read on a single-chunk pool and an
off-by-one in the consumer's wait that only shows on larger cores.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest

from hwsim.test_promoted_pool_syntax import (
    CASES,
    FIXTURES,
    FIXTURES_SPATIAL,
    SPATIAL_CASES,
)
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.structure import boundary_drain_cycles, level_cycles

T = 15


@pytest.mark.parametrize(("name", "cores"), CASES)
def test_rtl_matches_the_plan_model_cores(
    name: str, cores: int, tmp_path: Path,
) -> None:
    fn, cfg, _counts = FIXTURES[name]
    graph = fn()

    plan = v_lower(graph, cfg, arch="cores", cores=cores)

    rng = np.random.default_rng(zlib.crc32(f"promoted-pool:{name}:{cores}".encode()))
    inputs: dict[str, np.ndarray] = {}
    for boundary in graph.inputs():
        inputs[boundary.name] = rng.uniform(-1.5, 1.5, size=(T, boundary.n))

    plan_out = v_run(plan, inputs, T=T, probe=())
    assert any(np.any(arr) for arr in plan_out.values()), (
        f"{name} cores={cores}: reference output is all-zero — this run would not "
        f"exercise the promoted pool's own real accumulate/finalize path"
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

    assert boundary_drain_cycles(plan) == 0, (
        f"{name} cores={cores}: a promoted pool's own block always feeds a "
        f"downstream population, never a boundary directly"
    )
    expected_cycles = sum(level_cycles(plan)) + 1
    assert cycles == [expected_cycles] * T, (
        f"{name} cores={cores}: measured cycles-per-timestep {cycles} != "
        f"structure.py's own prediction ({expected_cycles})"
    )


@pytest.mark.parametrize("name", SPATIAL_CASES)
def test_rtl_matches_the_plan_model_spatial(name: str, tmp_path: Path) -> None:
    fn, cfg = FIXTURES_SPATIAL[name]
    graph = fn()

    plan = v_lower(graph, cfg, arch="spatial")

    rng = np.random.default_rng(zlib.crc32(f"promoted-pool:spatial:{name}".encode()))
    inputs: dict[str, np.ndarray] = {}
    for boundary in graph.inputs():
        inputs[boundary.name] = rng.uniform(-1.5, 1.5, size=(T, boundary.n))

    plan_out = v_run(plan, inputs, T=T, probe=())
    assert any(np.any(arr) for arr in plan_out.values()), (
        f"{name} (spatial): reference output is all-zero — this run would not "
        f"exercise the promoted pool's own real accumulate/finalize path"
    )

    build_dir = tmp_path / f"{name}_spatial"
    emit_artifact(plan, build_dir)
    rtl_out, cycles = run_rtl(
        plan, build_dir, inputs, T=T, probe=(), measure_cycles=True,
    )

    for key in plan_out:
        np.testing.assert_array_equal(
            rtl_out[key], plan_out[key],
            err_msg=f"{name} (spatial): mismatch on {key!r}",
        )

    assert boundary_drain_cycles(plan) == 0, (
        f"{name} (spatial): a promoted pool's own block always feeds a downstream "
        f"population, never a boundary directly"
    )
    # No trailing `+ 1`, unlike cores mode: in spatial mode a population's history
    # register commits from the same combinational source, on the same one-cycle level,
    # as its output register, so no extra settle cycle is needed (see
    # `structure.py::level_cycles`).
    expected_cycles = sum(level_cycles(plan))
    assert cycles == [expected_cycles] * T, (
        f"{name} (spatial): measured cycles-per-timestep {cycles} != structure.py's "
        f"own prediction ({expected_cycles})"
    )
