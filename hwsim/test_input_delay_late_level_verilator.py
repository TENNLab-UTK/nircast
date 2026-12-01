"""A "parallel" input boundary read with a delay by a population after level 0.

The boundary's delay chain shifts once per step at the end of level 0, so a later reader
must take delay `k` from `bhist{k+1}`; `bhist{k}` would integrate the input one step
early. Checked in a spatial build and in a cores build whose input is "parallel"
(pinned, or forced by an event block on it), with every traversal. Each case compares
the output and every state of the reading population at every timestep
(`tests/test_parallel_boundary_late_read.py` covers the structure and cost model). Needs
Verilator.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.test_parallel_boundary_late_read import late_input_graph, late_plan
from tests.test_verilog_overlap import normalized

from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run

T = 30


@pytest.mark.parametrize("delay", [1, 2])
@pytest.mark.parametrize(
    ("arch", "overrides", "event_lists"),
    [
        ("spatial", None, False),
        ("cores", {"*": "dense-scan", "input": "parallel"}, False),
        ("cores", {"*": "csr-scan", "input": "parallel"}, False),
        ("cores", {"*": "event-wide"}, False),
        ("cores", {"*": "event-driven"}, False),
        ("cores", {"*": "event-wide"}, True),
        ("cores", {"*": "event-driven"}, True),
    ],
)
def test_a_delayed_input_read_after_level_0_matches_the_plan(
    delay: int,
    arch: str,
    overrides: dict[str, str] | None,
    event_lists: bool,
    tmp_path: Path,
) -> None:
    graph = normalized(late_input_graph(delay))
    pid = {n: p for n, (p, *_r) in graph.identity_map().items()}["p2"]
    probes = (f"{pid}.v",)
    plan = late_plan(delay, arch, overrides, event_lists=event_lists, probes=("p2.v",))
    x = (np.random.default_rng(1).random((T, 12)) < 0.4).astype(np.int64)
    expected = v_run(plan, {"input": x}, T=T, probe=probes)
    assert np.asarray(expected["output"]).sum() > 0
    emit_artifact(plan, tmp_path)
    got = run_rtl(plan, tmp_path, {"input": x}, T=T, probe=probes)
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]),
            err_msg=key,
        )
