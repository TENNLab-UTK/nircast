"""Vivado synthesis smoke test for conv/pool cores.

Same fixture matrix as `test_conv_cores_synthesis.py`; skips without Vivado. On Vivado
2024.1, `conv2d`'s `ConvWeightMemory.entries` ROM (kernel_size 9, up to 288 entries)
maps to a `RAMB18E1` block RAM at every core count tried (1, 2, 3), while the smaller
fixtures stay distributed `RAMS32`/`SRL16E`.

Run explicitly with Vivado's `settings64.sh` sourced and `NIRCAST_VIVADO_PART` set (see
`vivado_synth_check.py`).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from hwsim.test_conv_cores_syntax import FIXTURES as CONV_CORES_FIXTURES
from hwsim.test_pool_output_syntax import FIXTURES as POOL_OUTPUT_FIXTURES
from hwsim.vivado_synth_check import check_synthesis
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

PART_ENV = "NIRCAST_VIVADO_PART"

#: Same matrix as `test_conv_cores_synthesis.py`.
FIXTURES = {**CONV_CORES_FIXTURES, **POOL_OUTPUT_FIXTURES}

CASES = [(name, cores) for name, (_fn, _cfg, counts) in FIXTURES.items()
         for cores in counts]


@pytest.mark.parametrize(("name", "cores"), CASES)
def test_vivado_synthesizes_every_conv_pool_config(
    name: str, cores: int, tmp_path: Path
) -> None:
    if shutil.which("vivado") is None:
        pytest.skip(
            "vivado not on PATH — source your Vivado install's own settings64.sh"
        )
    part = os.environ.get(PART_ENV)
    if not part:
        pytest.skip(f"{PART_ENV} not set — export it to any real Xilinx part")

    fn, cfg, _counts = FIXTURES[name]
    graph = fn()
    plan = v_lower(graph, cfg, arch="cores", cores=cores)
    build_dir = tmp_path / f"{name}_{cores}"
    emit_artifact(plan, build_dir)

    report = check_synthesis(build_dir, top="net_top", part=part)
    print(f"\n--- {name} (cores={cores}) / {part} ---\n{report}")
