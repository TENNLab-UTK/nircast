"""Yosys and Icarus syntax checks for CSR-scan cores at several core counts.

Fixtures: `sparse_dense` (`_sparse_matrix_lif_graph`, default dense-scan, so a core
with no CSR-scan block), `sparse_csr` (the same graph with `'b0'` pinned to `csr-scan`:
the combined index+weight memory and the row-varying gather sequencer), and
`matrix_output` (`_matrix_output_lif_graph`: a matrix-fed output boundary's gather
engine, inline in `net_top`).

Run with `uv run pytest hwsim/` after `source ~/tools/oss-cad-suite/environment`.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.test_verilog_lower import (
    _config,
    _matrix_output_lif_graph,
    _sparse_matrix_lif_graph,
)

from hwsim.iverilog_check import IverilogNotFound, IverilogSyntaxError
from hwsim.yosys_check import YosysNotFound, YosysSyntaxError
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

#: name -> (graph builder, `CompileConfig` for it)
FIXTURES: dict[str, tuple[Callable[[], PopulationGraph], CompileConfig]] = {
    "sparse_dense": (_sparse_matrix_lif_graph, _config()),
    "sparse_csr": (
        _sparse_matrix_lif_graph, _config(strategy_overrides={"b0": "csr-scan"}),
    ),
    "matrix_output": (_matrix_output_lif_graph, _config()),
}


def _build(name: str, cores: int, out_dir: Path) -> list[str]:
    fn, cfg = FIXTURES[name]
    graph = fn()
    plan = v_lower(graph, cfg, arch="cores", cores=cores)
    emit_artifact(plan, out_dir)
    return sorted(p.name for p in out_dir.glob("*.v") if p.name != "net_tb.v")


@pytest.mark.parametrize("cores", [1, 2, 3])
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_yosys_accepts_every_sparse_cores_build(name: str, cores: int) -> None:
    yosys = shutil.which("yosys")
    if yosys is None:
        raise YosysNotFound()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        files = _build(name, cores, out_dir)
        result = subprocess.run(
            [
                yosys, "-p",
                f"read_verilog {' '.join(files)}; proc; opt; hierarchy -top net_top",
            ],
            capture_output=True, text=True, check=False, cwd=out_dir,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0 or "ERROR" in output:
            raise YosysSyntaxError("\n".join(files), output)


@pytest.mark.parametrize("cores", [1, 2, 3])
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_iverilog_accepts_every_sparse_cores_build(name: str, cores: int) -> None:
    iverilog = shutil.which("iverilog")
    if iverilog is None:
        raise IverilogNotFound()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        files = _build(name, cores, out_dir)
        result = subprocess.run(
            [iverilog, "-g2005", "-tnull", *files],
            capture_output=True, text=True, check=False, cwd=out_dir,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0:
            raise IverilogSyntaxError("\n".join(files), output)
