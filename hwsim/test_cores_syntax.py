"""Yosys and Icarus syntax checks for `arch="cores"` builds.

Covers every fixture `tests/test_verilog_emit_cores.py` uses, at several core counts,
plus the two hand-written memory wrappers (`nircast_ram_sp.v`/`nircast_ram_sdp.v`) that
every core-mode build instantiates.

A memory wrapper's `INIT_FILE` names a `.hex` file by a relative path, which both tools
resolve against their working directory. So this module calls `emit_artifact` into a
temporary build directory and runs each tool with that directory as `cwd`, rather than
checking an in-memory string.

Not part of the default `pytest` gate. Run with `uv run pytest hwsim/` after
`source ~/tools/oss-cad-suite/environment`.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from tests.test_verilog_emit_cores import FIXTURES
from tests.test_verilog_lower import _config

from hwsim.iverilog_check import IverilogNotFound, IverilogSyntaxError
from hwsim.yosys_check import YosysNotFound, YosysSyntaxError
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower


def _build(name: str, cores: int, out_dir: Path) -> list[str]:
    graph = FIXTURES[name]()
    plan = v_lower(graph, _config(), arch="cores", cores=cores)
    emit_artifact(plan, out_dir)
    return sorted(p.name for p in out_dir.glob("*.v") if p.name != "net_tb.v")


@pytest.mark.parametrize("cores", [2, 3])
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_yosys_accepts_every_fixtures_core_mode_build(name: str, cores: int) -> None:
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


@pytest.mark.parametrize("cores", [2, 3])
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_iverilog_accepts_every_fixtures_core_mode_build(name: str, cores: int) -> None:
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
