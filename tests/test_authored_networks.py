"""Authored fixtures, hand-built in NIR rather than exported from a training framework
(no framework produces a benchmark network like Vogels-Abbott CUBA).

Same replay pattern as `test_real_networks.py::_verify_fixture`: a committed `.nir` plus
a `nircast.verify`-replayable `ActivityLog`, replayed with only `nircast`, from
`tests/corpus/authored_networks/`. The ground truth each log replays against is
nircast's `domain="float64"` run (see `tests/corpus/README.md`), so these check
nircast-internal bit-exactness, not cross-framework agreement.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nircast.activity import ActivityLog, verify
from nircast.compiler import compile as nircast_compile

_AUTHORED_NETWORKS = Path(__file__).parent / "corpus" / "authored_networks"


def _verify_fixture(
    name: str, build_dir: Path, *, atol: float, subdir: str = ""
) -> None:
    directory = _AUTHORED_NETWORKS / subdir / name
    # A fixture with custom primitives is `.nirx`; a vanilla-only one stays `.nir`.
    nir_path = next(directory / f"{name}{ext}" for ext in (".nirx", ".nir")
                    if (directory / f"{name}{ext}").exists())
    log = ActivityLog.load(directory / f"{name}.activity.npz")
    batch = next(iter(log.arrays.values())).shape[-1]

    nircast_compile(
        str(nir_path),
        out_dir=build_dir,
        target="python",
        domain="float64",
        use_calibration=False,
        batch=batch,
    )
    report = verify(build_dir, log, seed=0, atol=atol, rtol=0.0)

    assert report.ok, [
        (d.probe, d.timestep, float((d.expected - d.actual).max()))
        for d in report.divergences
    ]


def test_vogels_abbott_cuba_fixture_matches_its_own_recorded_run(
    tmp_path: Path,
) -> None:
    _verify_fixture("vogels_abbott_cuba", tmp_path / "build", atol=1e-5)


def test_vogels_abbott_coba_fixture_matches_its_own_recorded_run(
    tmp_path: Path,
) -> None:
    """`nirx.coba_lif`, the conductance-based pair to `nir.CubaLIF` (see
    `tests/corpus/README.md`)."""
    _verify_fixture("vogels_abbott_coba", tmp_path / "build", atol=1e-5)


@pytest.mark.parametrize(
    "model", ["lif", "if", "alif", "izhikevich", "refractory_lif", "integer_lif"]
)
# IntegerLIF's recurrent spike output feeding its int accumulator is the normal shape
# `warning[narrowing-int-port]` describes; the other five have no int port, so the
# filter does nothing for them.
@pytest.mark.filterwarnings("ignore:.*narrowing-int-port.*")
def test_neuron_model_fixture_matches_its_own_recorded_run_and_is_not_silent(
    model: str, tmp_path: Path
) -> None:
    """The six neuron-model fixtures: the Vogels-Abbott topology with the neuron model
    swapped.

    Each must replay bit-exactly and still fire in the second half of the recorded run
    (a silent network would make every downstream check on it vacuous). The second half
    rather than the last few steps, because Izhikevich fires in volleys about 120 steps
    apart.
    """
    _verify_fixture(model, tmp_path / "build", atol=1e-5, subdir="neuron_models")
    log = ActivityLog.load(_AUTHORED_NETWORKS / "neuron_models" / model / f"{model}.activity.npz")
    out = log.arrays["output"]
    assert out[out.shape[0] // 2 :].sum() > 0
