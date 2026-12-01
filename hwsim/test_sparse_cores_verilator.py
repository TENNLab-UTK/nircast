"""Verilator RTL simulation of `test_sparse_cores_syntax.py`'s fixtures.

Bit-exact against `interp.py` on outputs, and measured cycles per timestep equal to
`structure.py::level_cycles` plus `boundary_drain_cycles` for `matrix_output`.

`sparse_dense`/`sparse_csr` are the same graph under dense-scan and CSR-scan, so
comparing them checks that the two accumulation orders (`(column, delay)` for CSR-scan,
`(delay, column)` for dense-scan) give bit-identical results (the argument is in
`plan.py::CSRWeightMemory`).
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest
from tests.test_verilog_lower import _sparse_matrix_lif_graph

from hwsim.test_sparse_cores_syntax import FIXTURES
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.structure import boundary_drain_cycles, level_cycles

CORE_COUNTS = (1, 2, 3)
T = 20


@pytest.mark.parametrize("cores", CORE_COUNTS)
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_rtl_matches_the_plan_model(name: str, cores: int, tmp_path: Path) -> None:
    fn, cfg = FIXTURES[name]
    graph = fn()

    plan = v_lower(graph, cfg, arch="cores", cores=cores)

    rng = np.random.default_rng(zlib.crc32(f"sparse-cores:{name}:{cores}".encode()))
    inputs: dict[str, np.ndarray] = {}
    for boundary in graph.inputs():
        inputs[boundary.name] = rng.uniform(-8.0, 8.0, size=(T, boundary.n))

    plan_out = v_run(plan, inputs, T=T, probe=())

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

    # +1: the drain cycle every `arch="cores"` build needs; plus
    # `boundary_drain_cycles(plan)`, nonzero only for `matrix_output` (the only
    # matrix-fed boundary).
    expected_cycles = sum(level_cycles(plan)) + 1 + boundary_drain_cycles(plan)
    assert cycles == [expected_cycles] * T, (
        f"{name} cores={cores}: measured cycles-per-timestep {cycles} != "
        f"structure.py's own prediction ({expected_cycles})"
    )


def test_dense_scan_and_csr_scan_agree_bit_exactly(tmp_path: Path) -> None:
    """The same network and inputs under dense-scan and CSR-scan give identical RTL
    output."""
    graph_dense = _sparse_matrix_lif_graph()
    graph_csr = _sparse_matrix_lif_graph()
    cfg_dense, cfg_csr = FIXTURES["sparse_dense"][1], FIXTURES["sparse_csr"][1]
    plan_dense = v_lower(graph_dense, cfg_dense, arch="cores", cores=1)
    plan_csr = v_lower(graph_csr, cfg_csr, arch="cores", cores=1)

    rng = np.random.default_rng(zlib.crc32(b"sparse-cores:dense-vs-csr"))
    inputs: dict[str, np.ndarray] = {}
    for boundary in graph_dense.inputs():
        inputs[boundary.name] = rng.uniform(-8.0, 8.0, size=(T, boundary.n))

    build_dense = tmp_path / "dense"
    build_csr = tmp_path / "csr"
    emit_artifact(plan_dense, build_dense)
    emit_artifact(plan_csr, build_csr)
    out_dense = run_rtl(plan_dense, build_dense, inputs, T=T, probe=())
    out_csr = run_rtl(plan_csr, build_csr, inputs, T=T, probe=())

    for key in out_dense:
        np.testing.assert_array_equal(out_dense[key], out_csr[key], err_msg=key)
