"""Trained-network fixtures: trained in snnTorch, Spyx or Norse, exported to NIR, and
committed with an `ActivityLog` of the trained model's `float64` forward pass on
held-out examples (`tests/corpus/README.md`).

Replaying one needs only `nircast` (no `snntorch`/`torch`/`tonic`/`norse`/GPU), so this
file is in the default `pytest` gate.

The matrix: snnTorch x {LIF, CuBaLIF, IF} on NMNIST, SHD and DVS Gesture; Spyx x
{LIF, CuBaLIF, IF} on NMNIST and SHD; Norse x {LIF, CuBaLIF, IF} on NMNIST and DVS
Gesture (Norse's exporter has no recurrent neuron mapping, so there is no Norse SHD
fixture).

snnTorch x IF is an exact post-export correction. snnTorch's exporter cannot emit
`nir.IF` (`snn.Leaky`/`RLeaky` always export `nir.LIF`), but `Leaky`'s forward pass
computes `beta.clamp(0,1)*mem + input`, which at `beta=1.0` is `nir.IF`'s
`v = v + r*input` at `r=1`. The exporter's `tau = dt/(1-beta)` divides by zero there,
so the `inf`-valued `nir.LIF` node is replaced with the equivalent `nir.IF` node.

The Spyx fixtures run under the `spyx` semantics set.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import pytest

from nircast.activity import ActivityLog, verify
from nircast.compiler import compile as nircast_compile
from nircast.diagnostics import NircastWarning

_REAL_NETWORKS = Path(__file__).parent / "corpus" / "real_networks"


def _verify_fixture(
    name: str,
    build_dir: Path,
    *,
    atol: float,
    expect_warning: str | None = None,
    semantics: str = "nir",
) -> None:
    """`expect_warning` names a diagnostic code the compile is known to raise: SHD's
    recurrent `RLeaky` layer is a combinational cycle, so `warning[implicit-delay]`
    fires. `pyproject.toml` turns any other `NircastWarning` into a failure.

    `semantics` defaults to `"nir"` (snnTorch/Norse); the Spyx fixtures need `"spyx"`,
    whose reset value and step order differ (`nirx/semantics/spyx.py`)."""
    directory = _REAL_NETWORKS / name
    nir_path = directory / f"{name}.nir"
    log = ActivityLog.load(directory / f"{name}.activity.npz")
    batch = next(iter(log.arrays.values())).shape[-1]

    context: AbstractContextManager[object] = (
        pytest.warns(NircastWarning, match=expect_warning)
        if expect_warning is not None
        else nullcontext()
    )
    with context:
        nircast_compile(
            str(nir_path),
            out_dir=build_dir,
            target="python",
            domain="float64",
            use_calibration=False,
            batch=batch,
            semantics=semantics,
        )
    report = verify(build_dir, log, seed=0, atol=atol, rtol=0.0)

    assert report.ok, [
        (d.probe, d.timestep, float((d.expected - d.actual).max()))
        for d in report.divergences
    ]


def test_nmnist_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    _verify_fixture("nmnist", tmp_path / "build", atol=1e-5)


def test_shd_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    _verify_fixture(
        "shd", tmp_path / "build", atol=1e-5, expect_warning="implicit-delay"
    )


def test_dvs_gesture_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    _verify_fixture("dvs_gesture", tmp_path / "build", atol=1e-5)


def test_nmnist_cuba_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    _verify_fixture("nmnist_cuba", tmp_path / "build", atol=1e-5)


def test_shd_cuba_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    _verify_fixture(
        "shd_cuba", tmp_path / "build", atol=1e-5, expect_warning="implicit-delay"
    )


def test_dvs_gesture_cuba_fixture_matches_the_real_trained_model(
    tmp_path: Path,
) -> None:
    _verify_fixture("dvs_gesture_cuba", tmp_path / "build", atol=1e-5)


def test_norse_nmnist_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    _verify_fixture("norse_nmnist", tmp_path / "build", atol=1e-5)


def test_norse_nmnist_cuba_fixture_matches_the_real_trained_model(
    tmp_path: Path,
) -> None:
    _verify_fixture("norse_nmnist_cuba", tmp_path / "build", atol=1e-5)


def test_norse_nmnist_if_fixture_matches_the_real_trained_model(
    tmp_path: Path,
) -> None:
    _verify_fixture("norse_nmnist_if", tmp_path / "build", atol=1e-5)


def test_norse_dvs_gesture_fixture_matches_the_real_trained_model(
    tmp_path: Path,
) -> None:
    _verify_fixture("norse_dvs_gesture", tmp_path / "build", atol=1e-5)


def test_norse_dvs_gesture_cuba_fixture_matches_the_real_trained_model(
    tmp_path: Path,
) -> None:
    _verify_fixture("norse_dvs_gesture_cuba", tmp_path / "build", atol=1e-5)


def test_norse_dvs_gesture_if_fixture_matches_the_real_trained_model(
    tmp_path: Path,
) -> None:
    _verify_fixture("norse_dvs_gesture_if", tmp_path / "build", atol=1e-5)


def test_shd_if_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    _verify_fixture(
        "shd_if", tmp_path / "build", atol=1e-5, expect_warning="implicit-delay"
    )


def test_nmnist_if_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    _verify_fixture("nmnist_if", tmp_path / "build", atol=1e-5)


def test_shd_spyx_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    """No `expect_warning`: spyx's `RLIF` is feedthrough-free under `--semantics spyx`,
    so its self-loop closes no combinational cycle."""
    _verify_fixture("shd_spyx", tmp_path / "build", atol=1e-5, semantics="spyx")


def test_shd_spyx_cuba_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    """No `expect_warning`: spyx's `RCuBaLIF` is feedthrough-free under
    `--semantics spyx` too."""
    _verify_fixture("shd_spyx_cuba", tmp_path / "build", atol=1e-5, semantics="spyx")


def test_shd_spyx_if_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    """No `expect_warning`: spyx's `RIF` is feedthrough-free under `--semantics spyx`
    too."""
    _verify_fixture("shd_spyx_if", tmp_path / "build", atol=1e-5, semantics="spyx")


def test_nmnist_spyx_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    """A feed-forward network, so no `expect_warning`."""
    _verify_fixture("nmnist_spyx", tmp_path / "build", atol=1e-5, semantics="spyx")


def test_nmnist_spyx_cuba_fixture_matches_the_real_trained_model(
    tmp_path: Path,
) -> None:
    _verify_fixture(
        "nmnist_spyx_cuba", tmp_path / "build", atol=1e-5, semantics="spyx"
    )


def test_nmnist_spyx_if_fixture_matches_the_real_trained_model(tmp_path: Path) -> None:
    _verify_fixture("nmnist_spyx_if", tmp_path / "build", atol=1e-5, semantics="spyx")
