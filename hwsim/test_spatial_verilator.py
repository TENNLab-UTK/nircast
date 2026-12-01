"""Verilator harness: the emitted spatial RTL matches the plan model.

Covers the 7 basic fixtures (identity/matrix/delay/per-neuron-varying-parameter/
native-integer/multi-block/declared-range-clip) plus `_two_level_graph`
(cross-population "full bus" wiring), `_self_recurrent_graph` (a population's `hist{k}`
chain, depth >= 1) and `_cross_population_delayed_feedback_graph` (a delayed connection
from a later-level population back to an earlier one).

Cases these fixtures guard:

- `analysis/ranges.py::word_length` at a bound that is a power of two: `1.0` at
  `frac_bits=8` quantizes to `256`, which needs 9 bits, not `ceil(log2(1.0))`-based 8.
- The fan-in gather must not sign-extend a tap whose source is unsigned
  (`WordLength.signed=False`), or the top magnitude bit reads as a sign bit
  (`ReadTap`/`read_tap` carry the source's `signed` flag).
- A state's declared `range=` clip must be written back into `_build_ast`'s `computed`
  table, so an aliased output (`self.output = self.v`) sees the clipped value
  (`RangedCounter`).
- A reader that commits no later than its source in a timestep (a self-read, or a
  read from a level >= its own) computes before the source commits, so it reads
  `hist_regs[depth - 1]` (`shifted_bus`), not `hist_regs[depth]`.

Needs Verilator. Inputs are seeded-random like `test_verilog_interp.py::_run_both`,
large enough to cross threshold.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest
from tests.test_verilog_emit import (
    _cross_population_delayed_feedback_graph,
    _self_recurrent_graph,
    _two_level_graph,
)
from tests.test_verilog_interp import (
    _alif_graph,
    _delayed_lif_graph,
    _integer_lif_graph,
    _lif_graph,
    _matrix_lif_graph,
    _ranged_counter_graph,
    _two_block_graph,
)

from hwsim.verilator_check import run_rtl
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower

FRAC_BITS = 8

#: name -> (graph builder, integer-valued inputs?, a probe spec worth checking, or
#: None, input range, timesteps). The probe checks a state as well as the outputs, since
#: a width or signedness bug can leave boundary outputs unaffected.
#: `cross_population_delayed_feedback` needs a wider, one-sided range and more
#: timesteps for `pop2` to fire, so the feedback path is exercised.
FIXTURES = {
    "lif": (_lif_graph, False, "lif.v", (-8.0, 8.0), 20),
    "matrix_lif": (_matrix_lif_graph, False, "lif.v", (-8.0, 8.0), 20),
    "delayed_lif": (_delayed_lif_graph, False, "lif.v", (-8.0, 8.0), 20),
    "alif": (_alif_graph, False, "pop.v", (-8.0, 8.0), 20),
    "integer_lif": (_integer_lif_graph, True, "pop.v", (-4.0, 5.0), 20),
    "two_block": (_two_block_graph, False, "pop.v", (-8.0, 8.0), 20),
    "ranged_counter": (_ranged_counter_graph, True, "n1.v", (-4.0, 5.0), 20),
    "two_level": (_two_level_graph, False, "pop1.fired", (-8.0, 8.0), 20),
    "self_recurrent": (_self_recurrent_graph, False, "pop.v", (-8.0, 8.0), 20),
    "cross_population_delayed_feedback": (
        _cross_population_delayed_feedback_graph, False, "pop2.fired", (10.0, 60.0), 30,
    ),
}


def _v_key(spec: str, id_map: dict[str, str]) -> str:
    """The same probe-name translation as `test_verilog_interp.py::_v_key`: a node name
    to the internal population id `lower.py::_resolve_probes` uses."""
    if spec in id_map or "." not in spec:
        node, name = spec, "output"
    else:
        node, _, name = spec.rpartition(".")
    return f"{id_map[node]}.{name}"


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_rtl_matches_the_plan_model(name: str, tmp_path: Path) -> None:
    fn, int_inputs, probe_spec, (lo, hi), T = FIXTURES[name]
    graph = fn()
    probes = (probe_spec,)
    id_map = {n: pid for n, (pid, *_rest) in graph.identity_map().items()}
    v_probes = tuple(_v_key(spec, id_map) for spec in probes)

    cfg = CompileConfig(
        target="verilog",
        domain="fixed",
        frac_bits=FRAC_BITS,
        max_width=32,
        probes=probes,
    )
    plan = v_lower(graph, cfg)

    # `hash(str)` is randomized per process (`PYTHONHASHSEED`); `zlib.crc32` of the
    # fixture name keeps the inputs reproducible.
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    inputs = {}
    for boundary in graph.inputs():
        if int_inputs:
            inputs[boundary.name] = rng.integers(int(lo), int(hi), size=(T, boundary.n))
        else:
            # Wide enough to cross threshold at least once, so real spikes occur.
            inputs[boundary.name] = rng.uniform(lo, hi, size=(T, boundary.n))

    plan_out = v_run(plan, inputs, T=T, probe=v_probes)

    build_dir = tmp_path / name
    emit_artifact(plan, build_dir)
    rtl_out = run_rtl(plan, build_dir, inputs, T=T, probe=v_probes)

    for key in plan_out:
        np.testing.assert_array_equal(
            rtl_out[key], plan_out[key], err_msg=f"{name}: mismatch on {key!r}"
        )
