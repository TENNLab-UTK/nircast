"""The target interface: `Protocol`, registry, capability descriptor, and the check.

A target has six pieces: capabilities, lowering, `Plan` type, emitter, cost model and
calibration. The last two are optional (a target may have one strategy, or
characterize its device offline); `nircast calibrate` reaches them through these slots.

Capabilities are declared rather than inferred from which emitters exist, so a
forgotten emitter is an inconsistency the tests catch, while a deliberate omission is
an error message.

The check runs after constant folding and the peephole pass, on the AST the target
executes. ``exp(-1/tau)`` folds to a literal when ``tau`` is constant, so a target with
no transcendental unit still compiles a standard LIF; only ``exp`` of a state variable
fails. The peephole only removes call sites, so checking its output is never less
safe.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from nirx.primitives.expr import PrimitiveDef
from nirx.primitives.ops import OPS

from nircast.diagnostics import NircastError, Severity, collect, emit, raise_if_errors
from nircast.ir.populations import Block, MatrixStage, Population, PopulationGraph

__all__ = [
    "Capabilities",
    "CompileConfig",
    "Option",
    "Runner",
    "Target",
    "check_capabilities",
    "get_target",
    "register_target",
    "resolve_options",
    "target_names",
]

_SHIFTS = frozenset({"shl", "shr"})


# -- what a caller asks for ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CompileConfig:
    """The compile-time parameters, in one place.

    A value a target cannot implement is rejected by the target, not here.

    ``profile`` is a path to an `nircast.activity.ActivityLog`-format ``.npz`` file,
    loaded lazily where a firing rate is needed (the Verilog target's event-driven
    traversal). A path rather than the log, so `CompileConfig` round-trips through
    ``net.plan.json``. The Python target ignores it.
    """

    target: str = "python"
    domain: str = "float64"
    frac_bits: int = 8
    max_width: int = 32
    batch: int = 1
    mode: str = "debug"
    probes: tuple[str, ...] = ()
    objective: str = "balanced"
    memory_cap: int | None = None
    semantics: str = "nir"
    strategy_overrides: Mapping[str, str] = field(default_factory=dict)
    rng_chunk: int = 256
    deterministic: bool = False
    profile: Path | None = None
    implicit_delays: bool = True
    #: The hard cap on emitted statements per population, which filters out the
    #: scalar strategy independently of cost. Per population, so an unrelated edit
    #: cannot flip a strategy elsewhere. The whole-artifact total is only reported.
    max_statements: int = 8_000
    #: An explicit cost-constants file, overriding the calibration cache and the
    #: shipped defaults.
    cost_constants: Path | None = None
    #: Whether a calibration cache matching this machine may be used. Tests set it
    #: `False` so results do not depend on whether `nircast calibrate` was run.
    use_calibration: bool = True
    #: Resolved values for the options `target` declares (`Target.options`).
    #: `resolve_options` fills in every default before `lower()` sees it.
    target_options: Mapping[str, str] = field(default_factory=dict)

    def with_overrides(self, **changes: object) -> CompileConfig:
        return replace(self, **changes)  # type: ignore[arg-type]


# -- what a target declares ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Capabilities:
    """What a target says it can build.

    ``shift_by_constant`` and ``shift_by_runtime_amount`` are separate because NIRX
    allows a runtime shift amount, and a target with a fixed shifter but no barrel
    shifter supports only the constant case. The check runs after folding, so an amount
    that folded to a constant is the constant case.
    """

    #: Op names from `primitives/ops.py` this target can emit. Leaves are never listed.
    ops: frozenset[str]
    #: `Stage` class names from `ir/populations.py` this target can emit.
    stages: frozenset[str]
    shift_by_constant: bool = True
    shift_by_runtime_amount: bool = True
    #: Whether a port may carry a value other than 0/1. A binary-event target says no.
    graded_events: bool = True
    stochastic: bool = True
    max_delay: int | None = None
    max_fan_in: int | None = None
    #: The probe transport. A software target can subset at runtime; an ILA whose
    #: capture width is fixed at synthesis cannot.
    runtime_probe_subsetting: bool = True

    def __post_init__(self) -> None:
        unknown = sorted(self.ops - set(OPS))
        if unknown:
            raise ValueError(
                f"target declares ops that are not in the core registry: {unknown}"
            )


@dataclass(frozen=True, slots=True)
class Option:
    """One target-declared, string-valued compile-time option.

    With non-empty ``choices`` it is an enum (Verilog's `arch`). With ``choices=()`` it
    is free-form: any string passes `resolve_options`, and the target's `lower()`
    validates the grammar. A free-form option may be ``repeatable``; the CLI then joins
    every occurrence with `,`, so `target_options` stays `Mapping[str, str]`. Verilog's
    `cores` uses this to combine a global `--cores N` budget with per-population
    `--cores pop=N` overrides.
    """

    name: str
    choices: tuple[str, ...]
    default: str
    help: str
    #: Free-form only (`choices == ()`): the CLI collects every occurrence of the flag
    #: and joins them with `,` into one string.
    repeatable: bool = False

    def __post_init__(self) -> None:
        if self.repeatable and self.choices:
            raise ValueError(
                f"option {self.name!r}: repeatable=True needs choices=() — an "
                f"enum-shaped option is never repeatable"
            )
        if self.choices and self.default not in self.choices:
            raise ValueError(
                f"option {self.name!r}: default {self.default!r} is not one of its "
                f"own declared choices {self.choices}"
            )


@runtime_checkable
class Runner(Protocol):
    """One build, ready to execute.

    Bound to a build directory, a batch size and a seed at construction (a target's
    ``runner`` slot is the factory); ``run`` executes it as many times as
    `nircast.record`/`nircast.verify` need. A target with several ways to execute a
    build chooses which ``Runner`` its factory returns.
    """

    def run(
        self,
        *,
        inputs: Mapping[str, np.ndarray],
        probe: Sequence[str],
        T: int | None,
    ) -> Mapping[str, np.ndarray]:
        """Run to completion and return every requested array, `(T, width, B)` each."""
        ...


@runtime_checkable
class Target(Protocol):
    """A compilation target. ``cost_model``, ``calibrate`` and ``runner`` are optional.

    Registered by name, so ``--target python`` resolves without core knowing the
    target, and a third party can add one without editing this module.
    """

    name: str
    capabilities: Capabilities
    #: The target's declared compile-time options, with unique names. Required: a
    #: target with none declares `options = ()`.
    options: tuple[Option, ...]

    def lower(
        self,
        graph: PopulationGraph,
        config: CompileConfig,
        *,
        source: Path | None = None,
    ) -> object:
        """`PopulationGraph` to this target's `Plan`: kernel and format selection.

        ``source`` is the file the graph came from, if any, so the `Plan` can record a
        digest and `nircast explain` can call a build stale. An in-memory graph is
        covered by the fingerprint alone.
        """
        ...

    def emit(self, plan: object, out_dir: Path) -> Path:
        """`Plan` to artifact. Returns the entry point that was written."""
        ...

    #: The cost model, objectives, and hard constraints.
    cost_model: object | None

    def calibrate(self) -> None:
        """Optional. Kernel microbenchmarks for software targets."""

    #: Optional factory ``(build_dir, *, batch, seed) -> Runner`` for
    #: `nircast.record`/`nircast.verify`. `None` means the target cannot replay a build.
    runner: object | None


_REGISTRY: dict[str, Target] = {}


def register_target(target: Target) -> Target:
    """Add a target to the registry. Re-registering one name is an error."""
    if target.name in _REGISTRY:
        raise ValueError(f"target {target.name!r} is already registered")
    _REGISTRY[target.name] = target
    return target


def get_target(name: str) -> Target:
    """Resolve a target by name, listing the alternatives on a miss."""
    try:
        return _REGISTRY[name]
    except KeyError:
        available = ", ".join(target_names()) or "none"
        raise NircastError(
            "unknown-target",
            f"no target named {name!r}; available targets: {available}",
        ) from None


def target_names() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def resolve_options(
    target: Target, overrides: Mapping[str, str]
) -> Mapping[str, str]:
    """Default and validate every option ``target`` declares.

    ``overrides`` is what the caller set explicitly. The result has every declared
    name, so `lower()` never re-derives defaults. A free-form option (``choices ==
    ()``) gets no membership check here; the target's `lower()` validates it.
    """
    schema = {option.name: option for option in target.options}
    with collect() as diagnostics:
        unknown = sorted(set(overrides) - set(schema))
        if unknown:
            available = ", ".join(sorted(schema)) or "none"
            emit(
                "unsupported-option",
                f"target {target.name!r} declares no option(s) named {unknown}; "
                f"available: {available}",
                severity=Severity.ERROR,
            )
        for key, value in overrides.items():
            option = schema.get(key)
            if option is None or not option.choices:
                continue
            if value not in option.choices:
                emit(
                    "unsupported-option",
                    f"target {target.name!r} option {key!r} must be one of "
                    f"{option.choices}; got {value!r}",
                    severity=Severity.ERROR,
                )
    raise_if_errors(diagnostics)
    resolved = {name: option.default for name, option in schema.items()}
    resolved.update(overrides)
    return resolved


# -- the check -------------------------------------------------------------------------


def _call_sites(ast: PrimitiveDef) -> Iterable[tuple[str, tuple[int, ...]]]:
    for node in ast.values:
        if node.op not in OPS or not node.args:
            continue
        yield node.op, node.args


def check_capabilities(
    graph: PopulationGraph,
    capabilities: Capabilities,
    *,
    target_name: str,
    asts: Mapping[str, PrimitiveDef] | None = None,
) -> None:
    """Check that what survives in the network is a subset of what the target declares.

    Runs as an explicit pass before codegen and reports every violation at once.

    ``asts`` maps population id to the AST the target executes (for the Python target,
    the peepholed one); by default ``specialized`` is used.

    Also emits ``warning[stochastic-primitive]`` for populations that pass the check,
    grouped by primitive name so one primitive used by several populations gets one
    message naming all of them.
    """
    executed = asts or {p.id: p.specialized for p in graph.populations}
    stochastic: dict[str, list[Population]] = {}

    with collect() as diagnostics:
        for population in graph.populations:
            ast = executed[population.id]
            _check_population_ops(ast, population.id, capabilities, target_name)
            if ast.stochastic:
                if not capabilities.stochastic:
                    emit(
                        "unsupported-primitive",
                        f"target {target_name!r} does not support stochastic "
                        f"primitives; population {population.id!r} draws "
                        f"{ast.rng_taps} value(s) per neuron per timestep",
                        severity=Severity.ERROR,
                    )
                else:
                    stochastic.setdefault(population.primitive.name, []).append(
                        population
                    )

        for block in graph.blocks:
            _check_block(block, capabilities, target_name)

        _check_stochastic(stochastic)

    raise_if_errors(diagnostics)


def _check_stochastic(stochastic: Mapping[str, list[Population]]) -> None:
    for name, populations in sorted(stochastic.items()):
        taps = populations[0].primitive.rng_taps
        affects = ", ".join(f"{p.id} ({p.n} neurons)" for p in populations)
        emit(
            "stochastic-primitive",
            f"primitive {name!r} draws from uniform() ({taps} taps)\n"
            f"  affects:  {affects}\n"
            f"  effect:   this network cannot be bit-compared across targets\n"
            f"  fallback: target validation uses statistical comparison",
            severity=Severity.WARNING,
        )


def _check_population_ops(
    ast: PrimitiveDef,
    population_id: str,
    capabilities: Capabilities,
    target_name: str,
) -> None:
    supported = ", ".join(sorted(capabilities.ops))
    for op, args in _call_sites(ast):
        if op not in capabilities.ops:
            emit(
                "unsupported-op",
                f"target {target_name!r} does not support {op!r} on a runtime value\n"
                f"  population: {population_id}\n"
                f"  note:       an op applied to compile-time constants is folded and "
                f"needs no support\n"
                f"  note:       target {target_name!r} supports: {supported}",
                severity=Severity.ERROR,
            )
            continue
        if op in _SHIFTS:
            _check_shift(ast, op, args, population_id, capabilities, target_name)


def _check_shift(
    ast: PrimitiveDef,
    op: str,
    args: tuple[int, ...],
    population_id: str,
    capabilities: Capabilities,
    target_name: str,
) -> None:
    """Check a shift's amount against the two shift capability bits."""
    constant = ast.values[args[1]].op == "const"
    if constant and not capabilities.shift_by_constant:
        emit(
            "unsupported-op",
            f"target {target_name!r} has no shifter; {op!r} in population "
            f"{population_id!r} shifts by a constant amount",
            severity=Severity.ERROR,
        )
    if not constant and not capabilities.shift_by_runtime_amount:
        emit(
            "unsupported-op",
            f"target {target_name!r} has a fixed shifter but no barrel shifter; "
            f"{op!r} in population {population_id!r} shifts by a runtime amount\n"
            f"  note:       a compile-time amount would fold and be accepted",
            severity=Severity.ERROR,
        )


def _check_block(block: Block, capabilities: Capabilities, target_name: str) -> None:
    for stage in block.stages:
        kind = type(stage).__name__
        if kind not in capabilities.stages:
            emit(
                "unsupported-stage",
                f"target {target_name!r} cannot emit {kind}\n"
                f"  block:      {block.src}:{block.src_port} -> "
                f"{block.dst}:{block.dst_port}\n"
                f"  note:       this target does not support convolution or pooling",
                severity=Severity.ERROR,
            )
    if capabilities.max_delay is not None and block.max_delay > capabilities.max_delay:
        emit(
            "unsupported-delay",
            f"target {target_name!r} supports delays up to "
            f"{capabilities.max_delay}; block {block.src} -> {block.dst} reaches "
            f"{block.max_delay}",
            severity=Severity.ERROR,
        )
    if capabilities.max_fan_in is not None:
        _check_fan_in(block, capabilities.max_fan_in, target_name)


def _check_fan_in(block: Block, cap: int, target_name: str) -> None:
    for stage in block.stages:
        if not isinstance(stage, MatrixStage):
            continue
        counts: Sequence[int] = stage.indptr[1:] - stage.indptr[:-1]
        widest = int(max(counts, default=0))
        if widest > cap:
            emit(
                "unsupported-fan-in",
                f"target {target_name!r} supports a fan-in of {cap}; a neuron in "
                f"block {block.src} -> {block.dst} has {widest} incoming connections",
                severity=Severity.ERROR,
            )
