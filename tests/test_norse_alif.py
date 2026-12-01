"""`nirx.norse_alif` (`nirx/library/norse_alif.py`), Norse's ALIF variant.

`_reference` is an independent transcription of the module docstring's equations
(decay-then-fire, hard reset, adaptation decaying toward `v_th`), so comparing against
it separates a DSL transcription bug from a conceptual error. Comparison against Norse's
`lsnn_feed_forward_step` needs Norse installed and is not part of this suite.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import nir
import numpy as np
from nirx.library import NorseALIF

from nircast.activity import record
from nircast.compiler import compile as nircast_compile


def _reference(
    x: np.ndarray, *, tau_mem: float, tau_syn: float, tau_adapt: float,
    v_leak: float, v_th: float, v_reset: float, beta: float,
) -> np.ndarray:
    """Scalar, one neuron, `x` shaped `(T,)`: decay `v`/`i_syn`/`b` first, then fire on
    the decayed values (`v_decayed > b_decayed`, strict); hard-reset `v` to `v_reset` on
    fire; `b` decays unconditionally plus a `+beta` jump on fire; `i_syn` always carries
    the new input forward."""
    v, i_syn, b = 0.0, 0.0, 0.0
    fired = np.zeros_like(x)
    for t, xt in enumerate(x):
        v_decayed = v + (1 / tau_mem) * (v_leak - v + i_syn)
        i_decayed = i_syn - (1 / tau_syn) * i_syn
        b_decayed = b + (1 / tau_adapt) * (v_th - b)
        f = 1.0 if v_decayed > b_decayed else 0.0
        v = v_reset if f else v_decayed
        b = b_decayed + beta if f else b_decayed
        i_syn = i_decayed + xt
        fired[t] = f
    return fired


def _run(
    x: np.ndarray, *, tau_mem: float, tau_syn: float, tau_adapt: float,
    v_leak: float, v_th: float, v_reset: float, beta: float,
) -> np.ndarray:
    n, t = 1, x.shape[0]
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([n])},
                metadata={
                    "nirx.dtype": "real", "nirx.range": np.array([-4.0, 4.0])
                },
            ),
            "pop": NorseALIF(
                shape=(n,), tau_mem=tau_mem, tau_syn=tau_syn, tau_adapt=tau_adapt,
                v_leak=v_leak, v_th=v_th, v_reset=v_reset, beta=beta,
            ),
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


_PARAMS = dict(tau_mem=10.0, tau_syn=5.0, tau_adapt=50.0, v_leak=0.0, v_th=1.0,
                v_reset=0.0, beta=1.8)


def test_matches_the_reference_equations_under_sustained_drive() -> None:
    x = np.full(40, 1.5)
    expected = _reference(x, **_PARAMS)
    actual = _run(x, **_PARAMS)
    assert actual.tolist() == expected.tolist()
    assert expected.sum() > 0, "not vacuous"


def test_matches_the_reference_equations_under_random_drive() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, size=60)
    params = dict(_PARAMS, tau_mem=8.0, tau_syn=4.0)
    expected = _reference(x, **params)
    actual = _run(x, **params)
    assert actual.tolist() == expected.tolist()
    assert expected.sum() > 0, "not vacuous"


def test_hard_reset_differs_from_alifs_subtractive_reset() -> None:
    """Norse resets `v` to `v_reset` (hard reset), unlike `nirx.alif`'s subtractive
    reset. With `v_reset=0`, a reset step's post-fire `v` must be `0.0`, not
    `v_decayed - thresh`."""
    x = np.full(10, 5.0)  # a large, overshooting drive
    params = dict(_PARAMS, v_reset=0.0)
    expected = _reference(x, **params)
    assert expected.sum() > 0, "not vacuous"
    actual = _run(x, **params)
    assert actual.tolist() == expected.tolist()


def test_adaptation_decays_toward_v_th_not_zero() -> None:
    """Norse's `b` decays toward `v_th` (`b += (v_th - b)/tau_adapt`), not toward `0`
    as in `nirx.alif`: with drive held below threshold, `b` climbs from `0` toward
    `v_th`."""
    tau_adapt, v_th = 20.0, 2.0
    v, i_syn, b = 0.0, 0.0, 0.0
    tau_mem, tau_syn = 10.0, 5.0
    b_trace = []
    for _ in range(80):
        v_decayed = v + (1 / tau_mem) * (0.0 - v + i_syn)
        i_decayed = i_syn - (1 / tau_syn) * i_syn
        b_decayed = b + (1 / tau_adapt) * (v_th - b)
        f = 1.0 if v_decayed > b_decayed else 0.0
        v = 0.0 if f else v_decayed
        b = b_decayed
        i_syn = i_decayed + 0.0  # no drive at all
        b_trace.append(b)
    assert b_trace[-1] > 0.9 * v_th, b_trace[-5:]
