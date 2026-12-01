"""RTL == plan model, every state probed, for a graded population whose members mix
signed and unsigned output words.

From `hwsim/fuzz_event.py` seed 45 with every option off: two `FirstLI` populations, the
first split over 3+ cores of which one has only non-negative weights; reading the
unsigned word as signed turns 8.0 into -8.0 (`tests/test_unsigned_history_word.py`
covers the plan side). Both shapes (a signed member as wide as the unsigned one, and one
wider) on both archs, both history realizations (cores arch), with and without a
downstream reader, serial and overlap.

Needs Verilator (not in the default gate).
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pytest
from tests.test_unsigned_history_word import stimulus, unsigned_member_graph
from tests.test_verilog_lower import _config

from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower

T = 24


def _probes(graph) -> tuple[tuple[str, ...], tuple[str, ...]]:
    id_map = {name: pid for name, (pid, *_rest) in graph.identity_map().items()}
    specs, probes = [], []
    for name, pid in sorted(id_map.items()):
        if name in ("p0", "p1"):
            specs.append(f"{name}.v")
            probes.append(f"{pid}.v")
    return tuple(specs), tuple(probes)


def _check(plan, tmp_path: Path, probes: tuple[str, ...]) -> None:
    x = stimulus(T)
    want = v_run(plan, {"input": x}, T=T, probe=probes)
    assert np.asarray(want["output"]).max() == 8.0  # the clamp: raw 2048, top bit set
    emit_artifact(plan, tmp_path / "rtl")
    got, _ = run_rtl(plan, tmp_path / "rtl", {"input": x}, T=T, probe=probes,
                     measure_cycles=True)
    lag = plan.depth - 1 if getattr(plan, "overlap", False) else 0
    for key in ("output", *probes):
        a = np.asarray(got[key])
        b = np.asarray(want[key]).reshape(a.shape)
        assert np.array_equal(a, b), (key, np.argwhere(a != b)[:5].tolist(), lag)


@pytest.mark.parametrize("variant", ["equal", "narrower"])
@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize("history", ["auto", "shift-register"])
@pytest.mark.parametrize("overlap", [False, True])
def test_cores_unsigned_member_rtl_matches_plan(
    variant: str, reader: bool, history: str, overlap: bool, tmp_path: Path
) -> None:
    graph = unsigned_member_graph(variant, reader=reader)
    specs, probes = _probes(graph)
    overrides = {}
    if history == "shift-register":
        overrides = {pid.split(".")[0]: "shift-register" for pid in probes}
    cfg = _config(probes=specs, strategy_overrides=overrides)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = v_lower(graph, cfg, arch="cores", cores=3 if reader else 2,
                       overlap=overlap)
    _check(plan, tmp_path, probes)


@pytest.mark.parametrize("variant", ["equal", "narrower"])
@pytest.mark.parametrize("reader", [False, True])
def test_spatial_unsigned_member_rtl_matches_plan(
    variant: str, reader: bool, tmp_path: Path
) -> None:
    graph = unsigned_member_graph(variant, reader=reader)
    specs, probes = _probes(graph)
    plan = v_lower(graph, _config(probes=specs), arch="spatial")
    _check(plan, tmp_path, probes)


def test_fuzz_seed_45_with_every_option_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fuzz case: 7 cores, both populations output-first `FirstLI`, dense-scan.

    The fault is in the first population's 3 cores, not the output-first pre-pass.
    """
    from hwsim.fuzz_event import run_seed

    for key, value in {
        "NIRCAST_FUZZ_OVERLAP": "0", "NIRCAST_FUZZ_LISTS": "0",
        "NIRCAST_FUZZ_INPUT_WORD": "0", "NIRCAST_FUZZ_SPIKING": "shift-register",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("NIRCAST_FUZZ_T", raising=False)
    assert os.environ["NIRCAST_FUZZ_LISTS"] == "0"
    result = run_seed(45)
    assert result["status"] == "ok", result
