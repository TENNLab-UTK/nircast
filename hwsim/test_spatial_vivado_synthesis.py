"""Vivado synthesis smoke test for spatial builds.

Skips, rather than failing, on a machine without Vivado: unlike the open-source
toolchain the other `hwsim/` checks assume, Vivado is a multi-gigabyte, license-gated
install, and `uv run pytest hwsim/` must keep working without it. Run explicitly
(`uv run pytest hwsim/test_spatial_vivado_synthesis.py`) with Vivado on `PATH` (source
its `settings64.sh`) and `NIRCAST_VIVADO_PART` set to any Xilinx part (e.g.
`xc7a12ticsg325-1L`; see `vivado_synth_check.py` for why there is no default).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from tests.test_verilog_emit import FIXTURES

from hwsim.vivado_synth_check import check_synthesis
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

FRAC_BITS = 8
PART_ENV = "NIRCAST_VIVADO_PART"


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_vivado_synthesizes_every_fixture(name: str, tmp_path: Path) -> None:
    if shutil.which("vivado") is None:
        pytest.skip(
            "vivado not on PATH — source your Vivado install's own settings64.sh"
        )
    part = os.environ.get(PART_ENV)
    if not part:
        pytest.skip(f"{PART_ENV} not set — export it to any real Xilinx part")

    graph = FIXTURES[name]()
    plan = v_lower(
        graph,
        CompileConfig(
            target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
        ),
    )
    build_dir = tmp_path / name
    emit_artifact(plan, build_dir)

    report = check_synthesis(build_dir, top="net_top", part=part)
    print(f"\n--- {name} / {part} ---\n{report}")
