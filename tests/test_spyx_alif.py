"""`nirx.spyx_alif` (`nirx/library/spyx_alif.py`), Spyx's ALIF variant.

`_reference` below is an independent transcription of the module docstring's three
equations (fire-first order, dynamic-threshold subtractive reset, EMA adaptation), so
comparing the compiled primitive against it catches a DSL transcription bug. Comparison
against a real `spyx.nn.ALIF` forward pass needs Spyx and is not part of this suite.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import nir
import numpy as np
from nirx.library import SpyxALIF

from nircast.activity import record
from nircast.compiler import compile as nircast_compile


def _reference(
    x: np.ndarray, *, beta: float, gamma: float, threshold: float
) -> np.ndarray:
    """Scalar, one neuron, `x` shaped `(T,)`; the three equations verbatim.

    `thresh = threshold + a`; fire on the stored `v` (`v > thresh`, strict, matching the
    DSL's discretization); `v = beta*v + x - fired*thresh`;
    `a = gamma*a + (1-gamma)*fired`.
    """
    v, a = 0.0, 0.0
    fired = np.zeros_like(x)
    for t, xt in enumerate(x):
        thresh = threshold + a
        f = 1.0 if v > thresh else 0.0
        v = beta * v + xt - f * thresh
        a = gamma * a + (1 - gamma) * f
        fired[t] = f
    return fired


def _run(x: np.ndarray, *, beta: float, gamma: float, threshold: float) -> np.ndarray:
    n, t = 1, x.shape[0]
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([n])},
                metadata={
                    "nirx.dtype": "real", "nirx.range": np.array([-4.0, 4.0])
                },
            ),
            "pop": SpyxALIF(shape=(n,), beta=beta, gamma=gamma, threshold=threshold),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "pop"), ("pop", "output")],
        type_check=False,
    )
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = Path(tmp) / "build"
        nircast_compile(
            graph, out_dir=out, target="python", domain="float64",
            use_calibration=False, batch=1,
        )
        log = record(out, {"input": x.reshape(t, n, 1)}, T=t, seed=0)
    return log.arrays["output"][:, 0, 0]


def test_matches_the_reference_equations_under_sustained_drive() -> None:
    x = np.full(40, 1.5)
    expected = _reference(x, beta=0.9, gamma=0.8, threshold=1.0)
    actual = _run(x, beta=0.9, gamma=0.8, threshold=1.0)
    assert actual.tolist() == expected.tolist()
    assert expected.sum() > 0, "not vacuous"


def test_matches_the_reference_equations_under_random_drive() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, size=60)
    expected = _reference(x, beta=0.75, gamma=0.5, threshold=0.6)
    actual = _run(x, beta=0.75, gamma=0.5, threshold=0.6)
    assert actual.tolist() == expected.tolist()
    assert expected.sum() > 0, "not vacuous"


def test_fire_first_step_order_differs_from_decay_then_fire() -> None:
    """Firing on the stored `v` delays a boundary-crossing spike by one step.

    A single input spike at the reset-crossing boundary fires one step later under
    fire-first than under decay-then-compare, since the crossing step still fires on
    last step's value. `beta=1`, `gamma=1` removes any leak; `nirx.alif`'s
    decay-then-fire order would fire on t=0 for this input.
    """
    x = np.full(4, 1.5)
    fired = _run(x, beta=1.0, gamma=1.0, threshold=1.0)
    assert fired.tolist() == _reference(x, beta=1.0, gamma=1.0, threshold=1.0).tolist()
    assert fired[0] == 0.0, "fires on stored v=0 first, never on the same-step value"


def test_ema_adaptation_is_bounded_unlike_alifs_fixed_jump() -> None:
    """The EMA adaptation stays in `[0, 1]` under sustained firing.

    `nirx.alif`'s adaptation is a leaky integrator with a fixed `+1` jump on fire, which
    grows without bound under repeated firing. Checked on `_reference`'s `a` trace with
    a very low threshold.
    """
    x = np.full(30, 3.0)
    beta, gamma, threshold = 0.0, 0.5, 0.1
    v, a = 0.0, 0.0
    a_trace = []
    for xt in x:
        thresh = threshold + a
        f = 1.0 if v > thresh else 0.0
        v = beta * v + xt - f * thresh
        a = gamma * a + (1 - gamma) * f
        a_trace.append(a)
    assert max(a_trace) <= 1.0 + 1e-12
    assert a_trace[-1] > 0.9, a_trace
    actual = _run(x, beta=beta, gamma=gamma, threshold=threshold)
    expected = _reference(x, beta=beta, gamma=gamma, threshold=threshold)
    assert actual.tolist() == expected.tolist()
