"""Verilator RTL == plan checks for `arch="cores"` builds.

Runs the graphs of `test_verilog_emit_cores.py::FIXTURES` and checks the emitted RTL
against `interp.py` on outputs, and that measured cycles per timestep equal
`structure.py::level_cycles` (the schedule `net_seq` is built from). `run_rtl`'s
`measure_cycles` keyword reads the per-timestep `cycles.log` the testbench writes.

The testbench waits for `step_ready` before its first `step_valid`: a core's reset
sequencer needs `core.n` cycles that the level schedule does not budget for.

Needs Verilator (`hwsim/verilator_check.py`); not part of the default `pytest` gate.
Inputs are seeded-random, at a magnitude large enough to cross threshold.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from tests.test_verilog_interp import _v_key
from tests.test_verilog_lower import (
    _alif_graph,
    _config,
    _delayed_lif_graph,
    _integer_lif_graph,
    _lif_graph,
    _matrix_lif_graph,
)
from tests.test_verilog_lower_cores import _ranged_counter_graph, _two_population_graph

from hwsim.verilator_check import run_rtl
from nircast.ir.populations import PopulationGraph
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.structure import level_cycles

CORE_COUNTS = (1, 2, 3)

#: name -> (graph builder, integer-valued inputs?, a probe spec worth checking or None,
#: input range, timestep count).
FIXTURES: dict[
    str,
    tuple[Callable[[], PopulationGraph], bool, str, tuple[float, float], int],
] = {
    "lif": (_lif_graph, False, "lif.v", (-8.0, 8.0), 20),
    "matrix_lif": (lambda: _matrix_lif_graph(n=5), False, "lif.v", (-8.0, 8.0), 20),
    "delayed_lif": (
        lambda: _delayed_lif_graph(n=6, delay=3), False, "lif.v", (-8.0, 8.0), 20,
    ),
    "alif": (lambda: _alif_graph(n=5), False, "pop.v", (-8.0, 8.0), 20),
    "integer_lif": (_integer_lif_graph, True, "pop.v", (-4.0, 5.0), 20),
    "ranged_counter": (
        lambda: _ranged_counter_graph(n=5), True, "n1.v", (-4.0, 5.0), 20,
    ),
    "two_population": (
        lambda: _two_population_graph(n1=6, n2=2), False, "lif1.v", (-8.0, 8.0), 20,
    ),
}


#: `two_population` needs at least one core per population (`_allocate_cores`), so
#: `cores=1` is an expected refusal there; it runs at (2, 3) only.
_CASES = [
    (name, cores)
    for name in sorted(FIXTURES)
    for cores in (CORE_COUNTS if name != "two_population" else (2, 3))
]


@pytest.mark.parametrize("name,cores", _CASES)
def test_rtl_matches_the_plan_model(name: str, cores: int, tmp_path: Path) -> None:
    fn, int_inputs, probe_spec, (lo, hi), T = FIXTURES[name]
    graph = fn()
    probes = (probe_spec,)
    id_map = {n: pid for n, (pid, *_rest) in graph.identity_map().items()}
    v_probes = tuple(_v_key(spec, id_map) for spec in probes)

    cfg = _config(probes=probes)
    plan = v_lower(graph, cfg, arch="cores", cores=cores)

    # `zlib.crc32` rather than `hash(str)`, which is randomized per Python process and
    # would make the inputs non-reproducible.
    rng = np.random.default_rng(zlib.crc32(f"{name}:{cores}".encode()))
    inputs: dict[str, np.ndarray] = {}
    for boundary in graph.inputs():
        if int_inputs:
            inputs[boundary.name] = rng.integers(int(lo), int(hi), size=(T, boundary.n))
        else:
            inputs[boundary.name] = rng.uniform(lo, hi, size=(T, boundary.n))

    plan_out = v_run(plan, inputs, T=T, probe=v_probes)

    build_dir = tmp_path / f"{name}_{cores}"
    emit_artifact(plan, build_dir)
    rtl_out, cycles = run_rtl(
        plan, build_dir, inputs, T=T, probe=v_probes, measure_cycles=True,
    )

    for key in plan_out:
        np.testing.assert_array_equal(
            rtl_out[key], plan_out[key],
            err_msg=f"{name} cores={cores}: mismatch on {key!r}",
        )

    # +1: the drain cycle `_build_seq_module` adds for every `arch="cores"` build
    # (`drain=bool(plan.cores)`), so a population-wide `hist0` register can latch a
    # core's last-neuron write before `out_valid` fires.
    expected_cycles = sum(level_cycles(plan)) + 1
    assert cycles == [expected_cycles] * T, (
        f"{name} cores={cores}: measured cycles-per-timestep {cycles} != "
        f"structure.py::level_cycles's own prediction ({expected_cycles})"
    )
