"""Yosys and Icarus syntax checks for the synthetic conv parameter-coverage fixtures
(`stride`/`dilation`/`groups`/asymmetric padding/non-square/`Conv1d`).

`FIXTURES` is a copy of `tests/test_verilog_conv_params.py`'s rather than an import,
because `tests/` must import cleanly without `hwsim/` on the path.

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
    _conv1d_param_lif_graph,
    _conv_param_lif_graph,
)

from hwsim.iverilog_check import IverilogNotFound, IverilogSyntaxError
from hwsim.yosys_check import YosysNotFound, YosysSyntaxError
from nircast.ir.populations import PopulationGraph
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

#: name -> (graph builder, core counts to check). `v_threshold`/`weight_scale`/
#: `weight_seed` match `tests/test_verilog_conv_params.py::FIXTURES`, chosen so both
#: files' `zlib.crc32`-seeded inputs make the network fire.
FIXTURES: dict[str, tuple[Callable[[], PopulationGraph], tuple[int, ...]]] = {
    "stride2": (
        lambda: _conv_param_lif_graph(
            in_shape=(1, 6, 6), weight_shape=(2, 1, 3, 3), stride=2, padding=1,
            v_threshold=0.05,
        ),
        (1, 2),
    ),
    "dilation2": (
        lambda: _conv_param_lif_graph(
            in_shape=(1, 6, 6), weight_shape=(2, 1, 3, 3), stride=1, padding=2,
            dilation=2, v_threshold=0.1,
        ),
        (1, 2),
    ),
    "depthwise": (
        lambda: _conv_param_lif_graph(
            in_shape=(4, 5, 5), weight_shape=(4, 1, 3, 3), stride=1, padding=1,
            groups=4, v_threshold=0.1,
        ),
        (1, 2, 4),
    ),
    "asymmetric_padding": (
        lambda: _conv_param_lif_graph(
            in_shape=(1, 5, 5), weight_shape=(2, 1, 2, 2), stride=1, padding="same",
            v_threshold=0.05,
        ),
        (1, 2),
    ),
    "non_square_input": (
        lambda: _conv_param_lif_graph(
            in_shape=(1, 4, 7), weight_shape=(2, 1, 3, 3), stride=1, padding=1,
            v_threshold=0.1,
        ),
        (1, 2),
    ),
    "conv1d": (
        lambda: _conv1d_param_lif_graph(
            in_shape=(1, 8), weight_shape=(2, 1, 3), stride=1, padding=1,
            v_threshold=0.05,
        ),
        (1, 2),
    ),
    "conv1d_depthwise": (
        lambda: _conv1d_param_lif_graph(
            in_shape=(3, 8), weight_shape=(3, 1, 3), stride=1, padding=1, groups=3,
            v_threshold=0.05,
        ),
        (1, 2),
    ),
}

CASES = [(name, cores) for name, (_fn, counts) in FIXTURES.items() for cores in counts]


def _build(name: str, cores: int, out_dir: Path) -> list[str]:
    fn, _counts = FIXTURES[name]
    graph = fn()
    plan = v_lower(graph, _config(), arch="cores", cores=cores)
    emit_artifact(plan, out_dir)
    return sorted(p.name for p in out_dir.glob("*.v") if p.name != "net_tb.v")


@pytest.mark.parametrize(("name", "cores"), CASES)
def test_yosys_accepts_every_conv_params_build(name: str, cores: int) -> None:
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
def test_iverilog_accepts_every_conv_params_build(name: str, cores: int) -> None:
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
