"""Yosys and Icarus syntax checks for a promoted `Pool2dStage` (not fused into its
consumer).

`FIXTURES` covers `arch="cores"`; `FIXTURES_SPATIAL` covers `arch="spatial"`, which has
no core count. Six shapes: `_pool_matrix_lif_graph` with `average=True`/`False`
(`nmnist`'s L1 shape) and `_pool_conv_lif_graph` with `average=True`/`False` at
`pool_padding=(0, 0)` (`dvs_gesture`'s L1 shape, every window full) and `(1, 1)` (a
boundary-truncated window, exercising the promoted pool's `ConvWeightMemory`
`-1`-padding sentinel; see `plan.py::PoolPlan`).

Core counts `(3, 5)`: 3 is the minimum for two populations plus the pool's `PoolPlan`
participant and gives a single-chunk pool (one 8-row chunk for `_pool_matrix_lif_graph`,
one 4-row chunk for `_pool_conv_lif_graph`); 5 gives a multi-chunk pool (`3+3+2` and
`2+1+1+1`). Both shapes have had RTL-only bugs.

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
    _pool_conv_lif_graph,
    _pool_matrix_lif_graph,
)

from hwsim.iverilog_check import IverilogNotFound, IverilogSyntaxError
from hwsim.yosys_check import YosysNotFound, YosysSyntaxError
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

#: name -> (graph builder, `CompileConfig` for it, core counts to check).
FIXTURES: dict[
    str, tuple[Callable[[], PopulationGraph], CompileConfig, tuple[int, ...]]
] = {
    "promoted_pool_matrix_avg": (
        lambda: _pool_matrix_lif_graph(
            average=True, weight_seed=0, lif2_threshold=0.05,
        ),
        _config(), (3, 5),
    ),
    "promoted_pool_matrix_sum": (
        lambda: _pool_matrix_lif_graph(
            average=False, weight_seed=0, lif2_threshold=0.05,
        ),
        _config(), (3, 5),
    ),
    "promoted_pool_conv_avg": (
        lambda: _pool_conv_lif_graph(
            average=True, weight_seed=0, lif2_threshold=0.05,
        ),
        _config(), (3, 5),
    ),
    "promoted_pool_conv_sum": (
        lambda: _pool_conv_lif_graph(
            average=False, weight_seed=0, lif2_threshold=0.05,
        ),
        _config(), (3, 5),
    ),
    "promoted_pool_conv_avg_padded": (
        lambda: _pool_conv_lif_graph(
            average=True, weight_seed=0, lif2_threshold=0.05,
            pool_kernel=(3, 3), pool_stride=(2, 2), pool_padding=(1, 1),
        ),
        _config(), (3, 5),
    ),
    "promoted_pool_conv_sum_padded": (
        lambda: _pool_conv_lif_graph(
            average=False, weight_seed=0, lif2_threshold=0.05,
            pool_kernel=(3, 3), pool_stride=(2, 2), pool_padding=(1, 1),
        ),
        _config(), (3, 5),
    ),
}

#: name -> (graph builder, `CompileConfig`): the same six shapes in `arch="spatial"`,
#: where `PoolPlan` is a single block.
FIXTURES_SPATIAL: dict[str, tuple[Callable[[], PopulationGraph], CompileConfig]] = {
    name: (fn, cfg) for name, (fn, cfg, _counts) in FIXTURES.items()
}

CASES = [(name, cores) for name, (_fn, _cfg, counts) in FIXTURES.items()
         for cores in counts]
SPATIAL_CASES = list(FIXTURES_SPATIAL)


def _build_cores(name: str, cores: int, out_dir: Path) -> list[str]:
    fn, cfg, _counts = FIXTURES[name]
    graph = fn()
    plan = v_lower(graph, cfg, arch="cores", cores=cores)
    emit_artifact(plan, out_dir)
    return sorted(p.name for p in out_dir.glob("*.v") if p.name != "net_tb.v")


def _build_spatial(name: str, out_dir: Path) -> list[str]:
    fn, cfg = FIXTURES_SPATIAL[name]
    graph = fn()
    plan = v_lower(graph, cfg, arch="spatial")
    emit_artifact(plan, out_dir)
    return sorted(p.name for p in out_dir.glob("*.v") if p.name != "net_tb.v")


@pytest.mark.parametrize(("name", "cores"), CASES)
def test_yosys_accepts_every_promoted_pool_cores_build(name: str, cores: int) -> None:
    yosys = shutil.which("yosys")
    if yosys is None:
        raise YosysNotFound()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        files = _build_cores(name, cores, out_dir)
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


@pytest.mark.parametrize(("name", "cores"), CASES)
def test_iverilog_accepts_every_promoted_pool_cores_build(name: str, cores: int) -> None:
    iverilog = shutil.which("iverilog")
    if iverilog is None:
        raise IverilogNotFound()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        files = _build_cores(name, cores, out_dir)
        result = subprocess.run(
            [iverilog, "-g2005", "-tnull", *files],
            capture_output=True, text=True, check=False, cwd=out_dir,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0:
            raise IverilogSyntaxError("\n".join(files), output)


@pytest.mark.parametrize("name", SPATIAL_CASES)
def test_yosys_accepts_every_promoted_pool_spatial_build(name: str) -> None:
    yosys = shutil.which("yosys")
    if yosys is None:
        raise YosysNotFound()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        files = _build_spatial(name, out_dir)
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


@pytest.mark.parametrize("name", SPATIAL_CASES)
def test_iverilog_accepts_every_promoted_pool_spatial_build(name: str) -> None:
    iverilog = shutil.which("iverilog")
    if iverilog is None:
        raise IverilogNotFound()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        files = _build_spatial(name, out_dir)
        result = subprocess.run(
            [iverilog, "-g2005", "-tnull", *files],
            capture_output=True, text=True, check=False, cwd=out_dir,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0:
            raise IverilogSyntaxError("\n".join(files), output)
