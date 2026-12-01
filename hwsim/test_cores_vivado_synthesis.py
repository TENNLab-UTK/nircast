"""Vivado synthesis smoke test for `arch="cores"` builds.

The Vivado counterpart of `test_cores_synthesis.py`, over the same fixture/core-count
matrix. Skips when Vivado is unavailable (a heavy, license-gated prerequisite) rather
than failing like the other `hwsim/` checks.

Vivado's `read_verilog` resolves a memory wrapper's bare-filename `INIT_FILE` against
the source file's directory, not the process's `cwd`, so `check_synthesis`'s
absolute-path file list works without `cwd=build_dir`. Unlike Yosys, Vivado does read
the `.hex` files at this scale.

No BRAM-inference assertion: at this scale Vivado maps weight/state memory to
`RAM16X1S`/`RAM32X1S` distributed RAM, which is correct for memories this small.

Run explicitly (`uv run pytest hwsim/test_cores_vivado_synthesis.py`) with Vivado on
`PATH` (source its `settings64.sh`) and `NIRCAST_VIVADO_PART` set; see
`vivado_synth_check.py` for why the part has no default.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from tests.test_verilog_emit_cores import FIXTURES
from tests.test_verilog_lower import _config

from hwsim.vivado_synth_check import check_synthesis
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

PART_ENV = "NIRCAST_VIVADO_PART"
CORE_COUNTS = (1, 2, 3)

#: Same matrix as `test_cores_synthesis.py` (`two_population` skips `cores=1`).
_CASES = [
    (name, cores)
    for name in sorted(FIXTURES)
    for cores in (CORE_COUNTS if name != "two_population" else (2, 3))
]


@pytest.mark.parametrize("name,cores", _CASES)
def test_vivado_synthesizes_every_core_mode_config(
    name: str, cores: int, tmp_path: Path
) -> None:
    if shutil.which("vivado") is None:
        pytest.skip(
            "vivado not on PATH — source your Vivado install's own settings64.sh"
        )
    part = os.environ.get(PART_ENV)
    if not part:
        pytest.skip(f"{PART_ENV} not set — export it to any real Xilinx part")

    graph = FIXTURES[name]()
    plan = v_lower(graph, _config(), arch="cores", cores=cores)
    build_dir = tmp_path / f"{name}_{cores}"
    emit_artifact(plan, build_dir)

    report = check_synthesis(build_dir, top="net_top", part=part)
    print(f"\n--- {name} (cores={cores}) / {part} ---\n{report}")
