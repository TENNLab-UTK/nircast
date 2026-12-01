"""Graphs containing custom primitives, which only a `.nirx` file can hold.

Each covers a property the vanilla builders cannot reach:

- `custom_alif` mixes a scalar and an array parameter on one node and overrides a
  state's initial value, so the scalar-versus-array distinction and the `init/` group
  both have to survive a round trip.
- `latch_net` wires a two-port primitive, unwireable in vanilla NIR: a bare edge
  cannot say which port it means (`error[ambiguous-port]`).
- `mixed_net` puts two nodes of one primitive, a second primitive, and a vanilla `LIF`
  in one graph, so `/primitives` has to deduplicate the first pair, carry both
  definitions, and leave the vanilla node alone.
- `noisy` holds the only primitive that draws random numbers, so it is the only network
  that reaches the evaluator's ξ taps and distinguishes a seeded run from an unseeded
  one.
- `narrowing_source` isolates a real-valued source reaching an `int`-declared port.
  Not in `NETWORKS`: the corpus-wide differential suite's `_drive` helper makes every
  boundary integer-valued whenever any population needs one, which would defeat a
  test driving it with a fractional value.

These are builders, not committed files, for the reason the package docstring gives.
"""

from __future__ import annotations

import nirx
import numpy as np
from nirx.library import ALIF, IntegerLIF

from tests.corpus.primitives.latch_lif import LatchLIF
from tests.corpus.primitives.noisy_lif import NoisyLIF

__all__ = [
    "custom_alif", "latch_net", "mixed_net", "narrowing_source", "noisy",
]


def custom_alif(*, n: int = 8, tau: float = 20.0, seed: int = 0) -> nirx.NIRGraph:
    """`Input → Affine → ALIF → Output`, per-neuron thresholds, and an init override.

    ``tau`` is one value for the whole population and ``v_th`` is one per neuron. A
    scalar means "this value for every neuron"; whether it becomes a hardwired constant
    is up to normalization, not the file.
    """
    rng = np.random.default_rng(seed)
    return nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([n])}),
            "fc": nirx.Affine(
                weight=rng.normal(size=(n, n)) / np.sqrt(n), bias=np.zeros(n)
            ),
            "pop": ALIF(
                tau=tau,
                tau_a=10 * tau,
                v_th=np.linspace(0.8, 1.2, n),
                beta=0.1,
                init={"v": 0.25},
            ),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "fc"), ("fc", "pop"), ("pop", "output")],
    )


def latch_net(*, n: int = 4, seed: int = 0) -> nirx.NIRGraph:
    """A `LatchLIF` whose two input ports are fed by two different sources.

    The edges name their ports (``"latch:gate"``); without that spelling the graph is
    not expressible, and with it the graph is unambiguous.

    The gate path carries no delay: ``gate`` reaches only a state variable, so it is not
    feedthrough and cycle breaking has nothing to break.
    """
    rng = np.random.default_rng(seed)
    return nirx.NIRGraph(
        nodes={
            "drive": nirx.Input(input_type={"input": np.array([n])}),
            "modulation": nirx.Input(input_type={"input": np.array([n])}),
            "weights": nirx.Linear(weight=rng.normal(size=(n, n)) / np.sqrt(n)),
            "latch": LatchLIF(tau=20.0, v_th=np.ones(n)),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[
            ("drive", "weights"),
            ("weights", "latch:input"),
            ("modulation", "latch:gate"),
            ("latch", "output"),
        ],
    )


def mixed_net(*, n: int = 4, seed: int = 0) -> nirx.NIRGraph:
    """Two `ALIF` populations, an `IntegerLIF`, and a vanilla `LIF`, side by side.

    Three custom nodes, two registry entries: the two `ALIF`s share one definition
    object and so one `/primitives` blob. The vanilla `LIF` stays a `LIF`; a file is
    only non-standard where it has to be.
    """
    rng = np.random.default_rng(seed)

    def fan() -> nirx.Linear:
        return nirx.Linear(weight=rng.normal(size=(n, n)) / np.sqrt(n))

    return nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([n])}),
            "w1": fan(),
            "w2": fan(),
            # Integer weights, because `integer`'s input port is declared `int`; a float
            # matrix into an int port is ill-typed, and nothing checks that until the
            # graph is evaluated.
            "w3": nirx.Linear(weight=rng.integers(-8, 9, size=(n, n)).astype(float)),
            "adaptive_a": ALIF(
                tau=20.0, tau_a=200.0, v_th=np.ones(n), beta=0.1
            ),
            "adaptive_b": ALIF(
                tau=20.0, tau_a=200.0, v_th=np.full(n, 1.5), beta=0.2
            ),
            # Every value scalar except one, and declared `int`: covers the coercion
            # path and an int parameter keeping its type through the file.
            "integer": IntegerLIF(leak_shift=3, v_th=np.full(n, 64), v_reset=0),
            "vanilla": nirx.LIF(
                tau=np.full(n, 20.0),
                r=np.ones(n),
                v_leak=np.zeros(n),
                v_threshold=np.ones(n),
            ),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[
            ("input", "w1"),
            ("input", "w2"),
            ("input", "w3"),
            ("w1", "adaptive_a"),
            ("w2", "adaptive_b"),
            ("w3", "integer"),
            ("adaptive_a", "vanilla"),
            ("vanilla", "output"),
            # Three producers into one boundary: axiom 2.2.2 sums them, and every
            # population stays reachable so the graph warns about nothing.
            ("adaptive_b", "output"),
            ("integer", "output"),
        ],
    )


def narrowing_source(*, n: int = 1) -> nirx.NIRGraph:
    """`Input → Linear → IntegerLIF → Output`, with a real-valued source on an `int`
    port.

    The weight is the identity, so integral (`error[fractional-weight]` checks weights
    at compile time). The source is not checked: `input` is a real-valued boundary with
    no declared `dtype`, so a fractional drive reaches `integer`'s `int`-declared port
    unchanged. `v_th` is out of reach so the neuron never fires during a short run; the
    fixture is about the value landing in `v`.
    """
    return nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([n])}),
            "w": nirx.Linear(weight=np.eye(n)),
            "integer": IntegerLIF(
                leak_shift=0, v_th=np.full(n, 10_000), v_reset=0
            ),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "w"), ("w", "integer"), ("integer", "output")],
    )


def noisy(*, n: int = 4, noise: float = 0.5, seed: int = 0) -> nirx.NIRGraph:
    """`Input → Linear → NoisyLIF → Output`: the only network that draws.

    `NoisyLIF` calls `uniform()` twice, in two different phases, so it exercises tap
    numbering as well as drawing. The weight is the identity, so any variation in the
    output is the noise rather than the matrix.

    A drawing primitive is not bit-comparable across targets, so compiling this network
    raises `warning[stochastic-primitive]` on every call. `test_plan.py::_plan` and
    `test_target_python.py::_compile` expect it (`pyproject.toml` turns an unhandled
    `NirxWarning` into a test failure), and any new helper that compiles or lowers this
    graph needs the same handling.
    """
    del seed  # deterministic by construction; kept for the uniform builder signature
    return nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([n])}),
            "weights": nirx.Linear(weight=np.eye(n)),
            "pop": NoisyLIF(
                tau=20.0, v_th=np.ones(n), noise=noise, jitter=0.05
            ),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "weights"), ("weights", "pop"), ("pop", "output")],
    )
