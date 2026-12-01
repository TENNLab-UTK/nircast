"""The `nircast` command line.

`compile`/`calibrate` and `explain` work; `show` refuses by name, and the test of that
refusal fails once `show` is implemented.
"""

from __future__ import annotations

import argparse
import inspect
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from nirx.io.nirx import write_nirx

from nircast.cli import add_compile_arguments, main
from nircast.compiler import compile as compile_network
from nircast.diagnostics import NircastWarning
from nircast.targets import get_target, target_names
from nircast.targets.python.costs import CACHE_ENV, cache_path
from tests.corpus.networks import NETWORKS


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "model.nirx"
    write_nirx(path, NETWORKS["mixed_net"]())
    return path


#: `mixed_net`'s `IntegerLIF` triggers warning[narrowing-int-port] on every ``compile``.
#: `tests/test_plan.py` checks the warning's content; CLI tests using this fixture only
#: want the exit code and the printed report.
_EXPECTED_CLI_WARNINGS = ("narrowing-int-port",)


def _main(argv: list[str]) -> int:
    """`main(argv)`, swallowing the expected `mixed_net` warning, like `_compile`."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", NircastWarning)
        exit_code = main(argv)
    for warning in caught:
        message = str(warning.message)
        if any(f"warning[{diag}]" in message for diag in _EXPECTED_CLI_WARNINGS):
            continue
        warnings.warn_explicit(
            warning.message, warning.category, warning.filename, warning.lineno
        )
    return exit_code


#: Parameters of `nircast.compile()` with no flag, because a command line cannot carry
#: them.
_NO_FLAG = {
    "source": "the positional `model` argument is this",
    "seed": "a *run* argument, and the CLI deliberately has no `run` verb",
}


def test_every_compile_parameter_has_a_flag_and_every_flag_a_parameter() -> None:
    """Every registered target's declared options and every `nircast.compile()`
    parameter round-trip through the CLI, so neither surface can gain an option the
    other lacks.
    """
    parameters = set(inspect.signature(compile_network).parameters)
    # Represented per target below (one flag per declared option); `target_options` is
    # only the container.
    parameters.discard("target_options")

    for name in target_names():
        target = get_target(name)
        surface = argparse.ArgumentParser()
        add_compile_arguments(surface, target)
        flags = {
            action.dest for action in surface._actions if action.dest not in ("help",)
        }
        # Spellings that differ because the CLI shape differs, not the capability.
        renamed = {"model": "source", "probe": "probes", "pin": "strategy_overrides"}
        flags = {renamed.get(flag_name, flag_name) for flag_name in flags}
        # `-W` and `--quiet` are output control, not compilation.
        flags -= {"warnings", "quiet"}

        declared = {option.name for option in target.options}
        assert declared <= flags, f"{name}: missing flag(s) for {declared - flags}"
        flags -= declared

        assert parameters - flags == set(_NO_FLAG) - {"source"}, name
        assert flags - parameters == set(), (
            f"{name}: flags with no parameter: {flags - parameters}"
        )


def test_compile_writes_an_artifact_and_explains_itself(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "build"
    assert _main(["compile", str(model), "-o", str(out), "--no-calibration"]) == 0
    captured = capsys.readouterr()

    assert (out / "net.py").exists()
    assert (out / "net.npz").exists()
    assert (out / "net.plan.json").exists()
    assert "cost constants: shipped" in captured.out
    assert "scalar" in captured.out, "the chosen strategy is named"
    assert "score" in captured.out, "and the losing candidate's number is shown"
    assert str(out / "net.py") in captured.out


def test_quiet_suppresses_the_explanation_but_not_the_artifact(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "build"
    argv = ["compile", str(model), "-o", str(out), "--quiet", "--no-calibration"]
    assert _main(argv) == 0
    captured = capsys.readouterr()
    assert "score" not in captured.out
    assert (out / "net.py").exists()


def test_a_pin_reaches_the_selector(model: Path, tmp_path: Path) -> None:
    out = tmp_path / "build"
    assert (
        _main(
            [
                "compile",
                str(model),
                "-o",
                str(out),
                "--quiet",
                "--no-calibration",
                "--pin",
                "*=array",
            ]
        )
        == 0
    )
    plan = json.loads((out / "net.plan.json").read_text())
    assert all(p["selection"]["strategy"] == "array" for p in plan["populations"])


def test_a_malformed_pin_says_what_the_shape_is(model: Path) -> None:
    with pytest.raises(SystemExit):
        main(["compile", str(model), "--pin", "p0"])


def test_an_infeasible_pin_exits_nonzero_with_the_reason(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "compile",
            str(model),
            "-o",
            str(tmp_path / "build"),
            "--no-calibration",
            "--max-statements",
            "10",
            "--pin",
            "*=scalar",
        ]
    )
    assert code == 1
    assert "--max-statements" in capsys.readouterr().err


# -- explain -----------------------------------------------------------------------


def test_explain_reads_a_build_without_recompiling(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`nircast explain build/` after `nircast compile`, with no compiler in the loop
    for the second call."""
    out = tmp_path / "build"
    assert _main(["compile", str(model), "-o", str(out), "--no-calibration"]) == 0
    compiled = capsys.readouterr().out

    assert main(["explain", str(out)]) == 0
    explained = capsys.readouterr().out

    # Same report either way, except `compile`'s trailing "wrote <path>" line.
    compiled_lines = [
        line for line in compiled.splitlines() if not line.startswith("wrote ")
    ]
    assert explained.splitlines() == compiled_lines


def test_explain_on_a_missing_build_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["explain", str(tmp_path / "nowhere")]) == 1
    assert "error[missing-build]" in capsys.readouterr().err


def test_explain_notes_a_stale_source_but_still_reports(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "build"
    assert _main(["compile", str(model), "-o", str(out), "--no-calibration"]) == 0
    capsys.readouterr()

    write_nirx(model, NETWORKS["lif_chain"]())  # same path, different content
    assert main(["explain", str(out)]) == 0
    output = capsys.readouterr().out
    assert output.splitlines()[0].startswith("note:")
    assert "stale" in output
    assert "cost constants" in output, "the rest of the report still prints"


def test_explain_notes_an_unreadable_source_but_still_reports(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "build"
    assert _main(["compile", str(model), "-o", str(out), "--no-calibration"]) == 0
    capsys.readouterr()

    model.unlink()
    assert main(["explain", str(out)]) == 0
    output = capsys.readouterr().out
    assert output.splitlines()[0].startswith("note:")
    assert "could not be read" in output
    assert "cost constants" in output


def test_calibrate_measures_and_reports_where_it_cached(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CACHE_ENV, str(tmp_path))
    assert main(["calibrate", "--target", "python", "--quick"]) == 0
    output = capsys.readouterr().out
    assert cache_path().exists()
    assert str(cache_path()) in output
    assert "numpy_call" in output


def test_calibrate_on_an_unknown_target_lists_the_ones_there_are(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The registry's error is surfaced by the CLI, not swallowed."""
    assert main(["calibrate", "--target", "nonexistent"]) == 1
    error = capsys.readouterr().err
    assert "unknown-target" in error and "python" in error


def test_calibrate_on_verilog_names_the_missing_mechanism(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No device-profile mechanism exists, so `calibrate()` refuses by name rather than
    measuring nothing."""
    assert main(["calibrate", "--target", "verilog"]) == 2
    error = capsys.readouterr().err
    assert "unsupported-option" in error and "no calibration" in error


# -- record / verify -----------------------------------------------------


@pytest.fixture
def lif_model(tmp_path: Path) -> Path:
    """`lif_chain`: one input boundary `input`, one output `output`, one population
    `lif`, so probes and inputs can be named by hand.
    """
    path = tmp_path / "lif.nirx"
    write_nirx(path, NETWORKS["lif_chain"]())
    return path


@pytest.fixture
def lif_build(lif_model: Path, tmp_path: Path) -> Path:
    out = tmp_path / "build"
    assert main(["compile", str(lif_model), "-o", str(out), "--no-calibration"]) == 0
    return out


def _inputs_npz(path: Path, *, steps: int = 10, n: int = 4, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    np.savez(str(path), input=rng.random((steps, n, 1)))
    return path


def test_record_writes_a_log_and_verify_reports_it_ok(
    lif_build: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`nircast record` then `nircast verify` on its output, through the CLI."""
    inputs = _inputs_npz(tmp_path / "inputs.npz")
    log = tmp_path / "log.npz"

    assert (
        main(
            [
                "record",
                str(lif_build),
                "--inputs",
                str(inputs),
                "--probe",
                "lif.v",
                "--probe",
                "lif.fired",
                "-o",
                str(log),
            ]
        )
        == 0
    )
    assert log.exists()
    assert str(log) in capsys.readouterr().out

    assert main(["verify", str(lif_build), "--activity", str(log)]) == 0
    assert capsys.readouterr().out.strip() == "ok"


def test_verify_reports_every_divergence_in_a_corrupted_log(
    lif_build: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = _inputs_npz(tmp_path / "inputs.npz")
    log = tmp_path / "log.npz"
    assert (
        main(["record", str(lif_build), "--inputs", str(inputs), "-o", str(log)]) == 0
    )
    capsys.readouterr()

    data = dict(np.load(str(log), allow_pickle=False))
    data["output"][3] += 1000.0
    data["output"][7] += 1000.0
    np.savez(str(log), **data)

    assert main(["verify", str(lif_build), "--activity", str(log)]) == 1
    error = capsys.readouterr().err
    assert error.count("diverges: 'output'") == 2
    assert "t=3" in error and "t=7" in error


def test_verify_on_a_missing_build_says_so(
    lif_build: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI loads the log before checking the build, so this points a valid log at a
    build directory that does not exist. A malformed log is covered by
    `tests/test_verify.py`.
    """
    inputs = _inputs_npz(tmp_path / "inputs.npz")
    log = tmp_path / "log.npz"
    assert (
        main(["record", str(lif_build), "--inputs", str(inputs), "-o", str(log)]) == 0
    )
    capsys.readouterr()

    assert main(["verify", str(tmp_path / "nowhere"), "--activity", str(log)]) == 1
    assert "error[missing-build]" in capsys.readouterr().err


def test_record_on_a_missing_build_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = _inputs_npz(tmp_path / "inputs.npz")
    assert (
        main(
            [
                "record",
                str(tmp_path / "nowhere"),
                "--inputs",
                str(inputs),
                "-o",
                str(tmp_path / "log.npz"),
            ]
        )
        == 1
    )
    assert "error[missing-build]" in capsys.readouterr().err
