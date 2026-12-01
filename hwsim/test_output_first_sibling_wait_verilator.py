"""An output-first population split over cores of unequal size, whose narrower core is
the slowest, is RTL == plan.

Fuzz seed 188's network at 5 cores, every block csr-scan: the Norse ALIF splits 19 / 18
rows and the 18-row core waits for the 19-row sibling's pre-pass. The level's ceiling
must include that wait, or the 18-row core's last row is cut off and every state of
neuron 36 stays at its reset value (seen at T=300;
`tests/test_output_first_sibling_wait.py` covers the cost model). Needs Verilator.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from tests.test_output_first_sibling_wait import seed_188_plan

from hwsim.fuzz_event import random_network
from hwsim.verilator_check import run_rtl
from nircast.diagnostics import collect
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run

T = 40


def test_every_state_matches_the_plan(tmp_path: Path) -> None:
    nir_graph, info = random_network(188 * 1000)
    with collect(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = normalize(import_graph(nir_graph))
    node_of: dict[str, str] = {}
    for name, (pid, *_rest) in graph.identity_map().items():
        node_of.setdefault(pid, name)
    plain = seed_188_plan()
    specs, probes = [], []
    for core in {c.population: c for c in plain.cores}.values():
        for state in core.state_widths:
            specs.append(f"{node_of[core.population]}.{state}")
            probes.append(f"{core.population}.{state}")
    plan = seed_188_plan(tuple(specs))
    x = (np.random.default_rng(3).random((T, info["n_in"])) < 0.4).astype(np.int64)
    expected = v_run(plan, {"input": x}, T=T, probe=tuple(probes))
    emit_artifact(plan, tmp_path)
    got = run_rtl(plan, tmp_path, {"input": x}, T=T, probe=tuple(probes))
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]),
            err_msg=key,
        )
