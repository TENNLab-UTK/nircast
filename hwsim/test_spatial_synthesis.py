"""Yosys synthesis smoke test for `synth_ice40` and `synth_ecp5`.

The design must synthesize with no hand edits; `test_spatial_vivado_synthesis.py` covers
Vivado. Technology mapping only, no place-and-route; resource stats are printed but not
asserted (see `yosys_synth_check.py`). Reuses `tests/test_verilog_emit.py::FIXTURES`,
small designs covering identity/matrix/delay/per-neuron parameters/native integer/
multi-level/cross-population shapes.

Needs `yosys` on PATH (`source ~/tools/oss-cad-suite/environment`). Run with `-s` to see
resource counts per family.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.test_verilog_emit import FIXTURES

from hwsim.yosys_synth_check import FAMILIES, check_synthesis
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

FRAC_BITS = 8


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_yosys_synthesizes_every_fixture(
    name: str, family: str, tmp_path: Path
) -> None:
    graph = FIXTURES[name]()
    plan = v_lower(
        graph,
        CompileConfig(
            target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
        ),
    )
    build_dir = tmp_path / name
    emit_artifact(plan, build_dir)

    stats = check_synthesis(build_dir, top="net_top", family=family)
    print(f"\n--- {name} / {family} ---\n{stats}")
