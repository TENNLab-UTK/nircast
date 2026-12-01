"""Vivado synthesis smoke test for CSR-scan cores.

Same fixture/core-count matrix as `test_sparse_cores_synthesis.py`; skips without
Vivado. Run explicitly with Vivado's `settings64.sh` sourced and `NIRCAST_VIVADO_PART`
set (see `vivado_synth_check.py`).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from hwsim.test_sparse_cores_syntax import FIXTURES
from hwsim.vivado_synth_check import check_synthesis
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

PART_ENV = "NIRCAST_VIVADO_PART"
CORE_COUNTS = (1, 2, 3)


@pytest.mark.parametrize("cores", CORE_COUNTS)
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_vivado_synthesizes_every_sparse_cores_config(
    name: str, cores: int, tmp_path: Path
) -> None:
    if shutil.which("vivado") is None:
        pytest.skip(
            "vivado not on PATH — source your Vivado install's own settings64.sh"
        )
    part = os.environ.get(PART_ENV)
    if not part:
        pytest.skip(f"{PART_ENV} not set — export it to any real Xilinx part")

    fn, cfg = FIXTURES[name]
    graph = fn()
    plan = v_lower(graph, cfg, arch="cores", cores=cores)
    build_dir = tmp_path / f"{name}_{cores}"
    emit_artifact(plan, build_dir)

    report = check_synthesis(build_dir, top="net_top", part=part)
    print(f"\n--- {name} (cores={cores}) / {part} ---\n{report}")
