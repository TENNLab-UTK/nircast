"""The Verilog target's `Runner`: `nircast verify` through the plan model, no toolchain.

RTL cannot be loaded back, so the runner re-imports and re-lowers the source file named
in `net.plan.json` (lowering is deterministic, so this reproduces the compiled plan) and
replays it with `interp.run()`. A source file whose hash has changed is refused
(`error[stale-build]`), since the replayed plan would not be the one the RTL came from.
A build from an in-memory graph has no file to re-lower and is refused
(`error[missing-build]`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from nircast.diagnostics import NircastError
from nircast.targets.base import CompileConfig
from nircast.targets.verilog import interp
from nircast.targets.verilog.plan import VerilogPlan

__all__ = ["VerilogRunner", "make_runner"]


def _config_from_object(obj: Mapping[str, Any]) -> CompileConfig:
    """The inverse of `plan._config_object`.

    `profile` must round-trip: re-lowering a block pinned to event-driven traversal
    needs the same profile, or it fails with `error[missing-profile]`.
    """
    fields = dict(obj)
    fields["probes"] = tuple(fields.get("probes", ()))
    fields["strategy_overrides"] = dict(fields.get("strategy_overrides", {}))
    fields["target_options"] = dict(fields.get("target_options", {}))
    profile = fields.get("profile")
    fields["profile"] = Path(profile) if profile else None
    cost_constants = fields.get("cost_constants")
    fields["cost_constants"] = Path(cost_constants) if cost_constants else None
    return CompileConfig(**fields)


def _check_fresh(path: str, recorded_sha256: str | None) -> None:
    try:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as failure:
        raise NircastError(
            "missing-build",
            f"source {path!r} could not be read to replay this build: {failure}",
        ) from failure
    if digest != recorded_sha256:
        raise NircastError(
            "stale-build",
            f"{path} has changed since this build was compiled; recompile before "
            f"running nircast verify/record against it",
        )


class VerilogRunner:
    """A re-lowered `VerilogPlan`, replayed through `interp.run()`.

    The target has no batch axis, so any `batch` other than 1 is refused.
    """

    def __init__(self, build_dir: Path, *, batch: int, seed: int | None) -> None:
        if batch != 1:
            raise NircastError(
                "unsupported-option",
                f"the verilog target has no batch axis; got batch={batch}",
            )
        plan_obj = _read_plan_object(build_dir)
        source = plan_obj["source"]
        path = source.get("path")
        if path is None:
            raise NircastError(
                "missing-build",
                "this build was compiled from an in-memory graph, with no source "
                "file on disk to replay it from; nircast verify/record needs a build "
                "compiled from a file",
            )
        _check_fresh(path, source.get("sha256"))

        config = _config_from_object(plan_obj["config"])

        # Imported lazily so registering the runner does not pull in `nirx.semantics`
        # (pinned by `test_nircast_record_and_verify_are_reachable_the_same_way`).
        from nircast.passes.import_ import import_nir_file
        from nircast.passes.normalize import normalize

        node_graph = import_nir_file(
            path, semantics=config.semantics, implicit_delays=config.implicit_delays,
        )
        graph = normalize(node_graph)

        # Lazy: this package's `__init__` imports this module.
        from nircast.targets.verilog import VerilogTarget

        plan = VerilogTarget().lower(graph, config, source=Path(path))
        assert isinstance(plan, VerilogPlan)
        self._plan = plan

    def run(
        self,
        *,
        inputs: Mapping[str, np.ndarray],
        probe: Sequence[str],
        T: int | None,
    ) -> Mapping[str, np.ndarray]:
        """Replay the plan; `T` defaults to the first input's leading dimension."""
        if T is None:
            if not inputs:
                raise NircastError(
                    "missing-steps",
                    "this graph is free-running, so run() cannot infer T; pass T=",
                )
            T = int(next(iter(inputs.values())).shape[0])
        return interp.run(self._plan, inputs, T=T, probe=probe)


def _read_plan_object(build_dir: Path) -> dict[str, Any]:
    import json

    path = build_dir / "net.plan.json"
    try:
        text = path.read_text()
    except FileNotFoundError:
        raise NircastError(
            "missing-build", f"no net.plan.json under {build_dir}",
        ) from None
    return dict(json.loads(text))


def make_runner(build_dir: Path, *, batch: int, seed: int | None) -> VerilogRunner:
    return VerilogRunner(build_dir, batch=batch, seed=seed)
