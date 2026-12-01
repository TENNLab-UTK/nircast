"""Open-source synthesis smoke test for the sparse cores-mode fixtures.

Runs `yosys_synth_check.py`'s `synth_ice40`/`synth_ecp5` (technology mapping only,
resource stats printed but never asserted on) on `test_sparse_cores_syntax.py`'s three
fixtures. This exercises a CSR-scan block's packed index+weight `nircast_ram_sp` word
and a matrix-fed output boundary's gather engine (`_build_boundary_gather_engine`,
inline in `net_top`).

Needs `yosys` on PATH (`source ~/tools/oss-cad-suite/environment`, see
`hwsim/README.md`). Not part of the default `pytest` gate. Run with `-s` to see each
config's resource counts per family.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hwsim.test_sparse_cores_syntax import FIXTURES
from hwsim.yosys_synth_check import FAMILIES, check_synthesis
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

CORE_COUNTS = (1, 2, 3)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("cores", CORE_COUNTS)
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_yosys_synthesizes_every_sparse_cores_config(
    name: str, cores: int, family: str, tmp_path: Path
) -> None:
    fn, cfg = FIXTURES[name]
    graph = fn()
    plan = v_lower(graph, cfg, arch="cores", cores=cores)
    build_dir = tmp_path / f"{name}_{cores}"
    emit_artifact(plan, build_dir)

    stats = check_synthesis(build_dir, top="net_top", family=family)
    print(f"\n--- {name} (cores={cores}) / {family} ---\n{stats}")
