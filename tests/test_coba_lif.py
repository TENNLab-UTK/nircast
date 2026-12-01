"""Dynamics of `nirx.coba_lif` (`nirx/library/coba_lif.py`), the custom primitive the
Vogels-Abbott COBA fixture is built from.

Every case uses leak-shifted coordinates (`e_l=0`), the fixture's convention. Every
primitive's state starts at 0 (`State(init=0.0)`), so a neuron whose resting potential
is `E_L != 0` shifts every potential-valued parameter by `-E_L`. Unshifted canonical
values (`v_th=-50`) would fire once at t=0 purely from `v` starting at `0 > -50`.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import nir
import numpy as np
from nirx.library import CobaLIF

from nircast.activity import record
from nircast.compiler import compile as nircast_compile

__all__ = ["main"]

# Canonical NEST `brette_et_al_2007/coba.py` values, shifted by `-e_l = +60` so the
# resting potential sits at the `v` init of `0.0`. `we`/`wi` are conductances in nS and
# are not shifted.
_C_M, _G_L = 200.0, 10.0
_E_L, _E_EXC, _E_INH = 0.0, 60.0, -20.0
_V_TH, _V_RESET = 10.0, 0.0
_TAU_EXC, _TAU_INH = 5.0, 10.0
_R_REF = 5
_WE, _WI = 6.0, 67.0


def _one_neuron_graph() -> nir.NIRGraph:
    """`exc_input -> exc_w -> pop:exc_in`, `inh_input -> inh_w -> pop:inh_in`.

    Two independent drive channels onto one neuron, no recurrence.
    """
    n = 1
    return nir.NIRGraph(
        nodes={
            "exc_input": nir.Input(
                input_type={"input": np.array([n])},
                metadata={
                    "nirx.dtype": "real", "nirx.range": np.array([0.0, 20.0])
                },
            ),
            "inh_input": nir.Input(
                input_type={"input": np.array([n])},
                metadata={
                    "nirx.dtype": "real", "nirx.range": np.array([0.0, 20.0])
                },
            ),
            "exc_w": nir.Linear(weight=np.eye(n) * _WE),
            "inh_w": nir.Linear(weight=np.eye(n) * _WI),
            "pop": CobaLIF(
                shape=(n,), c_m=_C_M, g_l=_G_L, e_l=_E_L, e_exc=_E_EXC, e_inh=_E_INH,
                v_th=_V_TH, v_reset=_V_RESET, tau_exc=_TAU_EXC, tau_inh=_TAU_INH,
                r_ref=_R_REF,
            ),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[
            ("exc_input", "exc_w"), ("exc_w", "pop:exc_in"),
            ("inh_input", "inh_w"), ("inh_w", "pop:inh_in"),
            ("pop", "output"),
        ],
        type_check=False,
    )


def _run(exc: np.ndarray, inh: np.ndarray, t: int) -> np.ndarray:
    graph = _one_neuron_graph()
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = Path(tmp) / "build"
        nircast_compile(
            graph, out_dir=out, target="python", domain="float64",
            use_calibration=False, batch=1,
        )
        log = record(out, {"exc_input": exc, "inh_input": inh}, T=t, seed=0)
    return log.arrays["output"][:, 0, 0]


def test_no_drive_never_fires() -> None:
    """At rest (`v` starts at the shifted `E_L = 0`) with no synaptic input, nothing
    pulls the membrane toward threshold.
    """
    t = 60
    zero = np.zeros((t, 1, 1))
    assert _run(zero, zero, t).sum() == 0.0


def test_sustained_excitation_fires_periodically_at_the_refractory_rate() -> None:
    """Constant excitation fires with period 6: the refractory counter (`r_ref=5`) holds
    5 steps.
    """
    t = 60
    exc = np.full((t, 1, 1), 2.0)
    zero = np.zeros((t, 1, 1))
    fired_at = np.flatnonzero(_run(exc, zero, t))
    assert len(fired_at) >= 3, "not vacuous"
    assert np.all(np.diff(fired_at) == 6)


def test_concurrent_inhibition_reduces_the_firing_rate() -> None:
    """Inhibition must reduce the firing rate, confirming the sign of
    `-g_inh * (v - e_inh)`.

    Conductance-based inhibition pulls `v` toward `E_inh`, well below threshold.
    """
    t = 60
    exc = np.full((t, 1, 1), 2.0)
    inh = np.full((t, 1, 1), 2.0)
    zero = np.zeros((t, 1, 1))
    exc_only = _run(exc, zero, t).sum()
    exc_and_inh = _run(exc, inh, t).sum()
    assert exc_only > 0, "not vacuous"
    assert exc_and_inh < exc_only


def main() -> int:  # pragma: no cover - manual sanity entry point, not the test gate
    t = 60
    exc = np.full((t, 1, 1), 2.0)
    zero = np.zeros((t, 1, 1))
    print("fired at:", np.flatnonzero(_run(exc, zero, t)).tolist())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
