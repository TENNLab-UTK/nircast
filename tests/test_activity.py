"""`nircast.record`/`nircast.verify`.

A recorded activity log with one corrupted expected entry is caught by `verify`, and an
unmodified one passes silently, for both log kinds (spike activity only, and full
state + I/O traces). Logs are built with `record()` and then corrupted. Most tests use
the Python target; the dispatch tests at the bottom cover the setup errors of target
resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nircast.activity import ActivityLog, record, verify
from nircast.diagnostics import NircastError
from nircast.ir import PopulationGraph
from tests.test_target_python import _batched, _compile, _drive, _graph


def _build(build_dir: Path, name: str = "lif_chain", **config: object) -> Any:
    graph = _graph(name)
    return graph, _compile(graph, build_dir, **config)


def _inputs(graph: PopulationGraph, steps: int, seed: int) -> dict[str, np.ndarray]:
    """`record()` always uses `(T, n, B)` arrays, never the batch-1 shorthand `run()`
    tolerates, so the log format has one shape convention."""
    return _batched(_drive(graph, steps, seed), batch=1)


def _corrupted(log: ActivityLog, key: str, timestep: int, delta: float) -> ActivityLog:
    arrays = dict(log.arrays)
    array = arrays[key].copy()
    array[timestep] += delta
    arrays[key] = array
    return ActivityLog(arrays=arrays, inputs=log.inputs)


# -- full state + I/O trace (validation) ---------------------------------------------


def test_a_correct_full_trace_log_passes_silently(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    inputs = _inputs(graph, steps=10, seed=1)

    record(build_dir, inputs, probe=["lif.v"], out=tmp_path / "log.npz")
    report = verify(build_dir, tmp_path / "log.npz")

    assert report.ok
    assert report.divergences == ()


def test_a_deliberately_wrong_output_is_caught(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    inputs = _inputs(graph, steps=10, seed=1)

    log = record(build_dir, inputs, probe=["lif.v"])
    wrong = _corrupted(log, "output", timestep=3, delta=1000.0)
    report = verify(build_dir, wrong)

    assert not report.ok
    assert any(d.probe == "output" and d.timestep == 3 for d in report.divergences)


def test_a_deliberately_wrong_state_probe_is_caught(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    inputs = _inputs(graph, steps=10, seed=1)

    log = record(build_dir, inputs, probe=["lif.v"])
    wrong = _corrupted(log, "lif.v", timestep=5, delta=-1000.0)
    report = verify(build_dir, wrong)

    assert not report.ok
    assert any(d.probe == "lif.v" and d.timestep == 5 for d in report.divergences)


def test_wrong_replays_the_recorded_inputs_not_whatever_the_caller_has_lying_around(
    tmp_path: Path,
) -> None:
    """verify() replays the log's recorded inputs; a re-run on different inputs would be
    a different run.
    """
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    log = record(build_dir, _inputs(graph, steps=10, seed=1), probe=["lif.v"])

    # A log recorded on seed=1's inputs must still verify clean, regardless of what
    # another input trace would have produced.
    report = verify(build_dir, log)
    assert report.ok


# -- spike-activity-only (profiling) -------------------------------------------------


def test_a_correct_spike_only_log_passes_silently(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    inputs = _inputs(graph, steps=10, seed=2)

    record(build_dir, inputs, probe=["lif.fired"], out=tmp_path / "spikes.npz")
    report = verify(build_dir, tmp_path / "spikes.npz")

    assert report.ok
    assert report.divergences == ()


def test_a_deliberately_wrong_spike_only_log_is_caught(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    inputs = _inputs(graph, steps=10, seed=2)

    log = record(build_dir, inputs, probe=["lif.fired"])
    arrays = dict(log.arrays)
    fired = arrays["lif.fired"].copy()
    fired[0] = ~fired[0]  # flip one timestep's spikes; booleans don't take `+=`
    arrays["lif.fired"] = fired
    wrong = ActivityLog(arrays=arrays, inputs=log.inputs)
    report = verify(build_dir, wrong)

    assert not report.ok
    assert any(d.probe == "lif.fired" for d in report.divergences)


# -- setup problems, not verification results ----------------------------------------


def test_verify_raises_for_a_malformed_log_rather_than_reporting_a_divergence(
    tmp_path: Path,
) -> None:
    """An unresolvable probe name is a setup problem, distinct from "the artifact and
    the log disagree", which is `ok=False`.
    """
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    inputs = _inputs(graph, steps=10, seed=1)
    log = record(build_dir, inputs, probe=["lif.v"])

    bogus = ActivityLog(
        arrays={**log.arrays, "no_such_node.v": log.arrays["lif.v"]},
        inputs=log.inputs,
    )
    with pytest.raises(NircastError):
        verify(build_dir, bogus)


def test_verify_raises_when_the_log_misclassifies_its_own_inputs(
    tmp_path: Path,
) -> None:
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    inputs = _inputs(graph, steps=10, seed=1)
    log = record(build_dir, inputs, probe=["lif.v"])

    misclassified = ActivityLog(arrays=log.arrays, inputs=log.inputs | {"output"})
    with pytest.raises(NircastError):
        verify(build_dir, misclassified)


def test_activity_log_round_trips_through_disk(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    inputs = _inputs(graph, steps=6, seed=4)

    log = record(
        build_dir, inputs, probe=["lif.v", "lif.fired"], out=tmp_path / "log.npz"
    )
    reloaded = ActivityLog.load(tmp_path / "log.npz")

    assert reloaded.inputs == log.inputs
    assert set(reloaded.arrays) == set(log.arrays)
    for key in log.arrays:
        np.testing.assert_array_equal(reloaded.arrays[key], log.arrays[key])


# -- target dispatch ---------------------------------------------


def test_record_raises_for_a_build_naming_an_unregistered_target(
    tmp_path: Path,
) -> None:
    """`net.plan.json` names the build's target; `record`/`verify` resolve it through
    the `targets.base` registry, and an unknown name is a setup problem."""
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    inputs = _inputs(graph, steps=3, seed=1)
    plan_path = build_dir / "net.plan.json"
    plan_path.write_text(plan_path.read_text().replace('"python"', '"nonesuch"'))

    with pytest.raises(NircastError, match="nonesuch"):
        record(build_dir, inputs)


def test_verify_raises_for_a_build_whose_target_has_no_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered target with `runner = None` is a setup problem distinct from an
    unknown target name."""
    build_dir = tmp_path / "build"
    graph, _ = _build(build_dir)
    inputs = _inputs(graph, steps=3, seed=1)
    log = record(build_dir, inputs, probe=["lif.v"])

    from nircast.targets.python import PythonTarget

    monkeypatch.setattr(PythonTarget, "runner", None)
    with pytest.raises(NircastError, match="no way to replay"):
        verify(build_dir, log)
