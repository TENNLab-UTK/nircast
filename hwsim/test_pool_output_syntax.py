"""Yosys and Icarus syntax checks for `_pool_output_lif_graph`.

The fixture is `Input -> LIF -> {Avg,Sum}Pool2d -> Output`, which exercises
`_boundary_cost`'s `ConvWeightMemory` branch. The other conv/pool fixtures are covered
by `test_conv_cores_syntax.py`. `average=True` and `False` are separate fixtures
because the RTL differs (only the average has a division). Single population, so core
counts start at 1.

Run with `uv run pytest hwsim/` after `source ~/tools/oss-cad-suite/environment`.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.test_verilog_lower import _config, _pool_output_lif_graph

from hwsim.iverilog_check import IverilogNotFound, IverilogSyntaxError
from hwsim.yosys_check import YosysNotFound, YosysSyntaxError
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

#: name -> (graph builder, `CompileConfig` for it, core counts to check), the same shape
#: as `test_conv_cores_syntax.py::FIXTURES`, so `test_conv_cores_synthesis.py` can merge
#: the two dicts.
FIXTURES: dict[
    str, tuple[Callable[[], PopulationGraph], CompileConfig, tuple[int, ...]]
] = {
    "pool_output_avg": (
        lambda: _pool_output_lif_graph(average=True), _config(), (1, 2, 3),
    ),
    "pool_output_sum": (
        lambda: _pool_output_lif_graph(average=False), _config(), (1, 2, 3),
    ),
}

CASES = [(name, cores) for name, (_fn, _cfg, counts) in FIXTURES.items()
         for cores in counts]


def _build(name: str, cores: int, out_dir: Path) -> list[str]:
    fn, cfg, _counts = FIXTURES[name]
    graph = fn()
    plan = v_lower(graph, cfg, arch="cores", cores=cores)
    emit_artifact(plan, out_dir)
    return sorted(p.name for p in out_dir.glob("*.v") if p.name != "net_tb.v")


@pytest.mark.parametrize(("name", "cores"), CASES)
def test_yosys_accepts_every_pool_output_build(name: str, cores: int) -> None:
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


@pytest.mark.parametrize(("name", "cores"), CASES)
def test_iverilog_accepts_every_pool_output_build(name: str, cores: int) -> None:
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
