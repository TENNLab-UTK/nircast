"""Verilator RTL simulation of an undelayed self-loop through a feedthrough-free
primitive in `arch="cores"` (`tests/test_verilog_interp.py::
_fires_first_self_loop_graph`; `tests/test_verilog_interp_cores.py` checks the same
fixture against `interp.py` alone).

The self-loop's gather must read `core_output`, not the population-wide `hist0`
register, which commits only at the end of the population's window. Each core with
the split runs an output-first pre-pass, whose budget includes one cycle for the
cross-core commit handshake register (`structure.py::core_needs_output_first_split`).
The sweep covers `cores == n` (every core needs the split) and cores of unequal size
within one population.

Needs Verilator. Run with `uv run pytest hwsim/` after
`source ~/tools/oss-cad-suite/environment`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.test_verilog_interp import _fires_first_self_loop_graph

from hwsim.verilator_check import run_rtl
from nircast.diagnostics import NircastWarning
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.structure import level_cycles

FRAC_BITS = 8
T = 20

#: (n, seed, cores): `cores == n` makes every core need the split (one row each);
#: `n=6, cores in (2, 3)` gives multi-row cores, equal or not, sharing one population,
#: each running its pre-pass on a different cycle before `_build_top_module`'s
#: cross-core AND commits; `cores=1` is the single-core case.
CASES = [
    (3, 0, 1),
    (6, 0, 1),
    (6, 1, 1),
    (6, 2, 1),
    (3, 0, 3),
    (6, 0, 2),
    (6, 0, 3),
    (4, 6, 4),
    (8, 3, 1),
    (8, 4, 2),
]


@pytest.mark.parametrize(("n", "seed", "cores"), CASES)
def test_rtl_matches_the_interp_model(
    n: int, seed: int, cores: int, tmp_path: Path,
) -> None:
    graph = _fires_first_self_loop_graph(n=n, seed=seed)
    vcfg = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32,
    )
    # `FiresFirstLIF.v` has no leak and no declared `range=`, so every compile warns
    # `assumed-bound`.
    with pytest.warns(NircastWarning, match="assumed-bound"):
        plan = v_lower(graph, vcfg, arch="cores", cores=cores)

    rng = np.random.default_rng(seed + 1000)
    inputs = {
        boundary.name: rng.uniform(-1.5, 1.5, size=(T, boundary.n))
        for boundary in graph.inputs()
    }

    plan_out = v_run(plan, inputs, T=T, probe=())
    assert plan_out["output"].sum() > 0, (
        f"n={n} seed={seed} cores={cores}: vacuous, this run never actually fired"
    )

    build_dir = tmp_path / f"self_loop_n{n}_seed{seed}_cores{cores}"
    emit_artifact(plan, build_dir)
    rtl_out, cycles = run_rtl(
        plan, build_dir, inputs, T=T, probe=(), measure_cycles=True,
    )

    np.testing.assert_array_equal(
        rtl_out["output"], plan_out["output"],
        err_msg=f"n={n} seed={seed} cores={cores}: output mismatch",
    )
    # Static for this fixture (no `EventWeightMemory` block): every timestep must cost
    # exactly `structure.py`'s prediction, so the `2 * core.n + 1` split budget is
    # neither short (truncating the schedule) nor long.
    expected_cycles = sum(level_cycles(plan)) + 1
    assert cycles == [expected_cycles] * T, (
        f"n={n} seed={seed} cores={cores}: measured cycles-per-timestep {cycles} != "
        f"structure.py's own prediction ({expected_cycles})"
    )
