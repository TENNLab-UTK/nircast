"""Yosys and Icarus syntax checks for conv/pool blocks at several core counts.

Fixtures come from `test_verilog_interp.py`/`test_verilog_lower_cores.py`: `conv2d`
(`_conv_lif_graph`), `conv1d` (`_conv1d_lif_graph`), `avg_pool`/`sum_pool`
(`_bare_pool_lif_graph`). The pool fixtures have two populations, so their core counts
start at 2, the minimum `_allocate_cores` accepts.

Run with `uv run pytest hwsim/` after `source ~/tools/oss-cad-suite/environment`.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.test_verilog_interp import _conv1d_lif_graph, _conv_lif_graph
from tests.test_verilog_lower import _config
from tests.test_verilog_lower_cores import _bare_pool_lif_graph

from hwsim.iverilog_check import IverilogNotFound, IverilogSyntaxError
from hwsim.yosys_check import YosysNotFound, YosysSyntaxError
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

#: name -> (graph builder, `CompileConfig` for it, core counts to check)
FIXTURES: dict[
    str, tuple[Callable[[], PopulationGraph], CompileConfig, tuple[int, ...]]
] = {
    "conv2d": (_conv_lif_graph, _config(), (1, 2, 3)),
    "conv1d": (_conv1d_lif_graph, _config(), (1, 2, 3)),
    "avg_pool": (
        lambda: _bare_pool_lif_graph(average=True), _config(), (2, 3, 4),
    ),
    "sum_pool": (
        lambda: _bare_pool_lif_graph(average=False), _config(), (2, 3, 4),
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
def test_yosys_accepts_every_conv_cores_build(name: str, cores: int) -> None:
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
def test_iverilog_accepts_every_conv_cores_build(name: str, cores: int) -> None:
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
