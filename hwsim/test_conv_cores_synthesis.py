"""Open-source synthesis smoke test for the cores-mode conv and pool fixtures.

Runs `yosys_synth_check.py`'s `synth_ice40`/`synth_ecp5` (technology mapping only,
resource stats printed but never asserted on) on the core-fed and boundary-fed conv and
pool fixtures. This exercises the `nircast_ram_sp` ROM behind `ConvWeightMemory.entries`
and the `_indexed_select` mux tree against the shared `kernel` array.

Memory inference is not asserted. `ConvWeightMemory.entries` has depth
`core.n * kernel_size`, which can cross a device's distributed-vs-block-RAM threshold:
`conv2d` (kernel_size 9, `core.n` up to 32) infers `SB_RAM40_4K` under `synth_ice40` at
every core count and `DP16KD` under `synth_ecp5` with `cores=1`, but stays
`TRELLIS_DPR16X4` under `synth_ecp5` split across 3 cores (~96 entries each). Fixtures
with a smaller `kernel_size` stay distributed RAM under both families.

Needs `yosys` on PATH (`source ~/tools/oss-cad-suite/environment`, see
`hwsim/README.md`). Not part of the default `pytest` gate. Run with `-s` to see each
config's resource counts per family.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hwsim.test_conv_cores_syntax import FIXTURES as CONV_CORES_FIXTURES
from hwsim.test_pool_output_syntax import FIXTURES as POOL_OUTPUT_FIXTURES
from hwsim.yosys_synth_check import FAMILIES, check_synthesis
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower

#: The four core-fed shapes and the two boundary-fed ones. Both dicts map
#: `name -> (builder, config, core_counts)`.
FIXTURES = {**CONV_CORES_FIXTURES, **POOL_OUTPUT_FIXTURES}

CASES = [(name, cores) for name, (_fn, _cfg, counts) in FIXTURES.items()
         for cores in counts]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(("name", "cores"), CASES)
def test_yosys_synthesizes_every_conv_pool_config(
    name: str, cores: int, family: str, tmp_path: Path
) -> None:
    fn, cfg, _counts = FIXTURES[name]
    graph = fn()
    plan = v_lower(graph, cfg, arch="cores", cores=cores)
    build_dir = tmp_path / f"{name}_{cores}"
    emit_artifact(plan, build_dir)

    stats = check_synthesis(build_dir, top="net_top", family=family)
    print(f"\n--- {name} (cores={cores}) / {family} ---\n{stats}")
