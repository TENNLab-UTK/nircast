"""A short slice of the randomized three-way differential check (`hwsim/fuzz_event.py`).

Each seed builds a random spiking network with a random per-block mix of dense-scan,
csr-scan, event-driven and event-wide traversals, then requires the Python artifact,
the plan model and the Verilator RTL to agree on the output and every state at every
timestep. For a long run set `NIRCAST_FUZZ_SEEDS=0:300`. A seed refused by name (a
documented unsupported shape) or whose network stays silent is not a failure.
"""

from __future__ import annotations

import os

import pytest

from hwsim.fuzz_event import run_seed

_RANGE = os.environ.get("NIRCAST_FUZZ_SEEDS", "0:6")
_LO, _HI = (int(v) for v in _RANGE.split(":"))


@pytest.mark.parametrize("seed", range(_LO, _HI))
def test_random_network_rtl_matches_the_plan_and_the_software_model(seed: int) -> None:
    result = run_seed(seed)
    assert result["status"] in {"ok", "silent", "no-spiking-draw"} or str(
        result["status"]
    ).startswith("refused:"), result


#: Regression seeds: 236 (graded memory-realized population over 4 cores where one
#: core's output word is narrower than the history word), 386 (the same through an
#: output-first `FirstLI`), 102 (an undelayed output-first self-loop, where the Python
#: target's scalar tier must read this step's output).
@pytest.mark.parametrize("seed", [102, 236, 386])
def test_fuzz_regression_seed(seed: int) -> None:
    result = run_seed(seed)
    assert result["status"] == "ok", result
