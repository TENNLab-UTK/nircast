"""`nircast.compile(...)`, the Python entry point. The CLI's `compile` verb wraps it
with one flag per parameter.

For a Python-module target the return value is the generated `Network`, already
constructed at the compile-time batch size, with the artifact path on it. Importing the
artifact directly produces the same object without the compiler:

```python
sim = nircast.compile("net.nirx", target="python", batch=32)   # compiler present
from build.net import Network                               # compiler absent
sim = Network(batch=32)
```
"""

from __future__ import annotations

import importlib.util
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nir
from nirx.semantics import DEFAULT

from nircast.diagnostics import NircastError
from nircast.ir.populations import PopulationGraph
from nircast.passes.import_ import import_graph, import_nir_file
from nircast.passes.normalize import normalize
from nircast.targets import get_target
from nircast.targets.base import CompileConfig, resolve_options
from nircast.targets.python import PythonTarget  # noqa: F401 - registers "python"
from nircast.targets.verilog import VerilogTarget  # noqa: F401 - registers "verilog"

__all__ = ["CompiledArtifact", "compile"]


def _population_graph(
    source: str | Path | nir.NIRGraph | PopulationGraph, config: CompileConfig
) -> tuple[PopulationGraph, Path | None]:
    """Accept a file, an authoring graph, or an already-normalized graph."""
    if isinstance(source, PopulationGraph):
        return source, None
    if isinstance(source, nir.NIRGraph):
        node_graph = import_graph(
            source, semantics=config.semantics, implicit_delays=config.implicit_delays
        )
        return normalize(node_graph), None
    path = Path(source)
    node_graph = import_nir_file(
        path, semantics=config.semantics, implicit_delays=config.implicit_delays
    )
    return normalize(node_graph), path


def compile(
    source: str | Path | nir.NIRGraph | PopulationGraph,
    *,
    target: str = "python",
    domain: str = "float64",
    frac_bits: int = 8,
    max_width: int = 32,
    batch: int = 1,
    mode: str = "debug",
    probes: tuple[str, ...] = (),
    objective: str = "balanced",
    memory_cap: int | None = None,
    semantics: str = DEFAULT,
    strategy_overrides: dict[str, str] | None = None,
    rng_chunk: int = 256,
    deterministic: bool = False,
    max_statements: int = 8_000,
    cost_constants: str | Path | None = None,
    use_calibration: bool = True,
    out_dir: str | Path = "build",
    profile: str | Path | None = None,
    implicit_delays: bool = True,
    seed: int | None = None,
    target_options: dict[str, str] | None = None,
) -> Any:
    """Import, normalize, lower, emit, and return the constructed network.

    `mode` defaults to `debug` because the runtime checks are the point of a software
    reference target; `mode="release"` drops them.

    `target_options` are the options the target declares (`Target.options`). They are
    resolved and validated before `CompileConfig` is built, so `lower()` always sees a
    fully-defaulted mapping.
    """
    backend = get_target(target)
    resolved_options = resolve_options(backend, target_options or {})
    config = CompileConfig(
        target=target,
        domain=domain,
        frac_bits=frac_bits,
        max_width=max_width,
        batch=batch,
        mode=mode,
        probes=tuple(probes),
        objective=objective,
        memory_cap=memory_cap,
        semantics=semantics,
        strategy_overrides=dict(strategy_overrides or {}),
        rng_chunk=rng_chunk,
        deterministic=deterministic,
        max_statements=max_statements,
        cost_constants=None if cost_constants is None else Path(cost_constants),
        use_calibration=use_calibration,
        profile=None if profile is None else Path(profile),
        implicit_delays=implicit_delays,
        target_options=resolved_options,
    )
    graph, path = _population_graph(source, config)

    plan = backend.lower(graph, config, source=path)
    directory = Path(out_dir)
    module_path = backend.emit(plan, directory)

    if module_path.suffix != ".py":
        # A non-Python artifact (Verilog's `net_top.v`) has no `Network` class to
        # construct.
        return CompiledArtifact(artifact_path=module_path, plan=plan)

    module = _load(module_path)
    network = module.Network(batch=batch, seed=seed)
        # Compiler-side handles; the artifact itself never needs them.
    network.artifact_path = module_path
    network.artifact_module = module
    network.plan = plan
    return network


@dataclass(frozen=True, slots=True)
class CompiledArtifact:
    """What `nircast.compile()` returns when the artifact is not a Python module.

    Holds the entry-point path `.emit()` returned and the `Plan` that built it. Running
    the build is the job of `nircast.record`/`nircast.verify` through the target's
    `Runner`.
    """

    artifact_path: Path
    plan: object


def _load(module_path: Path) -> Any:
    """Import the module that was just written, under a unique name.

    A second compile into the same directory writes the same path with different
    contents, which a `sys.modules` cache hit would get wrong.
    """
    name = f"nircast_artifact_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:  # pragma: no cover - path just written
        raise NircastError("internal", f"cannot import the artifact at {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module
