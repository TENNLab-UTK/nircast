"""Open-source synthesis smoke test for `arch="cores"` builds.

Runs `yosys_synth_check.py`'s `synth_ice40`/`synth_ecp5` (technology mapping only,
resource stats printed but never asserted on), which checks that
`nircast_ram_sp.v`/`nircast_ram_sdp.v` synthesize, not merely elaborate.

The memory wrappers' `INIT_FILE` is a bare filename and `check_synthesis` runs `yosys`
without `cwd=build_dir`. At this corpus's scale `synth_ice40` optimizes each memory into
`SB_LUT4`/`SB_DFF` logic before `$readmemh` resolution matters, so no error or warning
appears.

No BRAM-inference assertion: the fixtures are a handful of neurons per population, and a
memory that small correctly maps to distributed RAM/LUTs (`matrix_lif` at 2 cores gives
`SB_LUT4`/`SB_DFF*` cells and no `$mem` cells under both families).

Same fixture/core-count matrix as `hwsim/test_cores_verilator.py`: 6 single-population
fixtures x `cores in (1, 2, 3)` plus `two_population` x `cores in (2, 3)`, 20 configs x
2 device families = 40 cases.

Needs `yosys` on PATH (`source ~/tools/oss-cad-suite/environment`, see
`hwsim/README.md`). Not part of the default `pytest` gate. Run with `-s` to see each
config's resource counts per family.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.test_verilog_emit_cores import FIXTURES
from tests.test_verilog_lower import _config

from hwsim.yosys_synth_check import FAMILIES, check_synthesis
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

CORE_COUNTS = (1, 2, 3)

#: `two_population` needs at least one core per population (`_allocate_cores`), so
#: `cores=1` is an expected refusal there; it runs at (2, 3) only.
_CASES = [
    (name, cores)
    for name in sorted(FIXTURES)
    for cores in (CORE_COUNTS if name != "two_population" else (2, 3))
]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("name,cores", _CASES)
def test_yosys_synthesizes_every_core_mode_config(
    name: str, cores: int, family: str, tmp_path: Path
) -> None:
    graph = FIXTURES[name]()
    plan = v_lower(graph, _config(), arch="cores", cores=cores)
    build_dir = tmp_path / f"{name}_{cores}"
    emit_artifact(plan, build_dir)

    stats = check_synthesis(build_dir, top="net_top", family=family)
    print(f"\n--- {name} (cores={cores}) / {family} ---\n{stats}")
