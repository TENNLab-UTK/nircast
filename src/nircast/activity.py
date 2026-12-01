"""`nircast.record` and `nircast.verify`: record a build's activity and replay it.

Target-agnostic: the build's `net.plan.json` names the target that built it, and that
target supplies a `Runner` (`targets.base.Runner`).

A log is an `.npz` of `(T, width, B)` arrays, the shape `run()` returns for a probed
value, plus a JSON blob under `__meta__` naming the input-boundary traces. One format
covers spike-only logs (all keys are `.fired` probes) and full state and I/O traces.

Replay feeds the logged inputs back as `inputs=`, reads output boundaries from the
plain return dict, and requests everything else through `probe=`. Comparison is
bit-exact under `int`/`fixed` and `numpy.allclose` under `float64`; the domain comes
from the build's `net.plan.json`, not from the log.

`verify()` returns every content divergence in a `VerifyReport`. Setup problems
(unresolvable probe, shape mismatch, missing input trace, target without a `Runner`)
raise `NircastError`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nircast.diagnostics import NircastError
from nircast.targets.base import Runner, get_target

# Register every first-party target, so a fresh process (the bare CLI verbs) can
# resolve whichever target a build names.
from nircast.targets.python import PythonTarget  # noqa: F401
from nircast.targets.verilog import VerilogTarget  # noqa: F401

__all__ = [
    "ActivityLog",
    "Divergence",
    "VerifyReport",
    "check_fixed_tracks_float",
    "record",
    "verify",
]

_META_KEY = "__meta__"


@dataclass(frozen=True, slots=True)
class ActivityLog:
    """One replayable recording. Every array in `arrays` is `(T, width, B)`.

    `inputs` names the arrays that are input-boundary traces. `verify()` checks them
    against the build's boundary list and raises `NircastError` on a mismatch.
    """

    arrays: dict[str, np.ndarray]
    inputs: frozenset[str]

    def save(self, path: str | Path) -> None:
        meta = json.dumps({"inputs": sorted(self.inputs)})
        payload: dict[str, Any] = {_META_KEY: np.array(meta)}
        payload.update(self.arrays)
        np.savez(str(path), **payload)

    @staticmethod
    def load(path: str | Path) -> ActivityLog:
        try:
            data = np.load(str(path), allow_pickle=False)
        except FileNotFoundError:
            raise NircastError("missing-build", f"no activity log at {path}") from None
        with data:
            if _META_KEY not in data.files:
                raise NircastError(
                    "malformed-activity-log",
                    f"{path}: missing {_META_KEY!r} — not a file "
                    "`nircast.record` wrote",
                )
            meta = json.loads(str(data[_META_KEY]))
            arrays = {key: data[key] for key in data.files if key != _META_KEY}
        return ActivityLog(arrays=arrays, inputs=frozenset(meta["inputs"]))


@dataclass(frozen=True, slots=True)
class Divergence:
    """One `(probe, timestep)` where replay disagreed with the log."""

    probe: str
    timestep: int
    expected: np.ndarray
    actual: np.ndarray


@dataclass(frozen=True, slots=True)
class VerifyReport:
    ok: bool
    divergences: tuple[Divergence, ...] = field(default_factory=tuple)


# -- build-directory plumbing --------------------------------------------------------


def check_fixed_tracks_float(
    reference: Mapping[str, Any],
    fixed: Mapping[str, Any],
    *,
    low: float = 0.5,
    high: float = 2.0,
    min_events: float = 10.0,
    ratio_fatal: bool = True,
) -> str:
    """A loose sanity guard that a fixed-point run still computes the float64 function.

    ``reference`` and ``fixed`` map output-boundary names to arrays from the same
    inputs. For every boundary where float64 is active (non-zero total magnitude), the
    fixed run must be active too, and once float64 has at least ``min_events`` of
    activity, the fixed total must be within ``[low, high]`` times the reference's.
    This catches scale bugs (a network silent or far off in fixed point) and ignores
    ordinary quantization loss.

    With ``ratio_fatal=False`` only "float64 active, fixed silent" raises; a ratio
    violation is reported in the returned line instead. Raises `NircastError`
    (``fixed-diverges-from-float``).
    """
    parts: list[str] = []
    for name, ref in reference.items():
        ref_total = float(np.abs(np.asarray(ref, dtype=np.float64)).sum())
        if ref_total == 0.0:
            continue
        total = float(np.abs(np.asarray(fixed[name], dtype=np.float64)).sum())
        ratio = total / ref_total
        silent = total == 0.0
        off = ref_total >= min_events and not low <= ratio <= high
        if silent or (off and ratio_fatal):
            raise NircastError(
                "fixed-diverges-from-float",
                f"output {name!r}: fixed-point activity {total:g} against float64 "
                f"{ref_total:g} (ratio {ratio:.3f}, allowed {low:g}-{high:g}); the "
                f"fixed domain is not computing the float function",
            )
        flag = " WARNING: outside the allowed ratio" if off else ""
        parts.append(f"{name} {total:g}/{ref_total:g}{flag}")
    return "fixed vs float64 activity: " + (", ".join(parts) or "float64 silent")


def _read_plan(build_dir: Path) -> dict[str, Any]:
    path = build_dir / "net.plan.json"
    try:
        text = path.read_text()
    except FileNotFoundError:
        raise NircastError(
            "missing-build", f"no net.plan.json under {build_dir}"
        ) from None
    obj: dict[str, Any] = json.loads(text)
    return obj


def _new_runner(
    build_dir: Path, plan_obj: Mapping[str, Any], *, batch: int, seed: int | None
) -> Runner:
    target_name = plan_obj["target"]
    target = get_target(target_name)
    factory = getattr(target, "runner", None)
    if factory is None:
        raise NircastError(
            "unsupported-option",
            f"target {target_name!r} has no way to replay a build yet; "
            f"nircast record/verify cannot run {build_dir}",
        )
    return factory(build_dir, batch=batch, seed=seed)  # type: ignore[no-any-return]


def _boundary_kinds(plan_obj: Mapping[str, Any]) -> dict[str, str]:
    return {boundary["name"]: boundary["kind"] for boundary in plan_obj["boundaries"]}


def _batch_of(arrays: Mapping[str, np.ndarray]) -> int:
    for array in arrays.values():
        if array.ndim >= 1:
            return int(array.shape[-1])
    raise NircastError("malformed-activity-log", "no array to infer batch size from")


def _timesteps_of(arrays: Mapping[str, np.ndarray], label: str) -> int:
    lengths = {int(array.shape[0]) for array in arrays.values()}
    if len(lengths) > 1:
        raise NircastError(
            "malformed-activity-log",
            f"{label} arrays disagree on timestep count: {sorted(lengths)}",
        )
    return next(iter(lengths))


def _load_inputs(
    inputs: Mapping[str, np.ndarray] | str | Path,
) -> dict[str, np.ndarray]:
    if isinstance(inputs, (str, Path)):
        with np.load(str(inputs), allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    return {name: np.asarray(value) for name, value in inputs.items()}


# -- record ---------------------------------------------------------------------------


def record(
    build_dir: str | Path,
    inputs: Mapping[str, np.ndarray] | str | Path,
    *,
    probe: Sequence[str] = (),
    seed: int | None = None,
    T: int | None = None,
    out: str | Path | None = None,
) -> ActivityLog:
    """Run the build under `build_dir` on `inputs` and capture its activity.

    `inputs` is a `{boundary_name: array}` mapping, each array `(T, n, B)`, or a path to
    an `.npz` of the same. `probe` names anything beyond the output boundaries (state,
    `.fired`, ...). The returned `ActivityLog` includes the input traces, so it is
    self-contained; pass `out=` to also write it to disk.
    """
    directory = Path(build_dir)
    plan_obj = _read_plan(directory)
    input_arrays = _load_inputs(inputs)
    batch = _batch_of(input_arrays) if input_arrays else 1
    runner = _new_runner(directory, plan_obj, batch=batch, seed=seed)
    result = runner.run(inputs=input_arrays, probe=probe, T=T)

    arrays = dict(result)
    arrays.update(input_arrays)
    log = ActivityLog(arrays=arrays, inputs=frozenset(input_arrays))
    if out is not None:
        log.save(out)
    return log


# -- verify ---------------------------------------------------------------------------


def verify(
    build_dir: str | Path,
    activity_log: ActivityLog | str | Path,
    *,
    seed: int | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> VerifyReport:
    """Replay `activity_log` against the build under `build_dir` and diff the result.

    Logged inputs drive a fresh run's `inputs=`; output boundaries come from the run's
    return dict; everything else is requested via `probe=`. Comparison is bit-exact
    under `int`/`fixed` domains and `numpy.allclose(rtol, atol)` under `float64`, using
    the build's declared `domain`.
    """
    directory = Path(build_dir)
    plan_obj = _read_plan(directory)
    kinds = _boundary_kinds(plan_obj)
    domain = plan_obj["config"]["domain"]

    log = (
        activity_log
        if isinstance(activity_log, ActivityLog)
        else ActivityLog.load(activity_log)
    )
    unknown_inputs = log.inputs - set(log.arrays)
    if unknown_inputs:
        raise NircastError(
            "malformed-activity-log",
            f"log names {sorted(unknown_inputs)} as inputs but records no such array",
        )

    input_arrays = {name: log.arrays[name] for name in log.inputs}
    for name in log.inputs:
        if kinds.get(name) != "input":
            raise NircastError(
                "malformed-activity-log",
                f"log records {name!r} as an input, but this build's boundary of that "
                f"name is {kinds.get(name, 'undeclared')!r}",
            )

    T = _timesteps_of(log.arrays, "log")
    batch = _batch_of(log.arrays)
    runner = _new_runner(directory, plan_obj, batch=batch, seed=seed)

    to_check = {
        name: array for name, array in log.arrays.items() if name not in log.inputs
    }
    already_in_output = {name for name in to_check if kinds.get(name) == "output"}
    to_probe = sorted(set(to_check) - already_in_output)

    result = runner.run(inputs=input_arrays, probe=to_probe, T=T)

    divergences: list[Divergence] = []
    for name, expected in to_check.items():
        if name not in result:
            raise NircastError(
                "unknown-probe",
                f"log records {name!r}, which this build's boundaries/probes cannot "
                f"resolve",
            )
        actual = np.asarray(result[name])
        if expected.shape != actual.shape:
            raise NircastError(
                "shape-mismatch",
                f"{name!r}: log has shape {expected.shape}, replay produced "
                f"{actual.shape}",
            )
        for t in range(T):
            expected_t = expected[t]
            actual_t = actual[t]
            if domain == "float64":
                matches = np.allclose(expected_t, actual_t, rtol=rtol, atol=atol)
            else:
                matches = np.array_equal(expected_t, actual_t)
            if not matches:
                divergences.append(
                    Divergence(name, t, expected_t.copy(), actual_t.copy())
                )

    return VerifyReport(ok=not divergences, divergences=tuple(divergences))
