"""RTL == plan model for the `event-driven` strategy.

A sparse recurrent block pinned `event-driven` must match the plan model bit for bit,
the network must fire (an engine that never sees an event proves nothing), and the
cycle count must follow `net_seq`'s early exit: never above the static ceiling
(`resources.estimate_resources`), and data-dependent (a core's `event_done` is
`pipe_done`, which settles only once the scatter phase has finished). Needs Verilator.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import nir
import numpy as np
import pytest

import nircast
from hwsim.test_csr_scan_verilator import (
    T,
    _input,
    _input_to_pop,
    _lif,
    _output,
    _recurrent,
    _sparse,
)
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.structure import boundary_drain_cycles, level_cycles

#: The recurrent block of `_recurrent` (a population reading itself): the pinned one.
_RECURRENT_BLOCK = "nir.lif@L0:output->nir.lif@L0:input"
#: The event-driven strategy only checks that a profile path is given; the file is
#: never opened.
_PROFILE = Path("activity.npz")
_DENSITIES = (0.05, 0.4, 0.9)


def _compile(cores: int, strategy: str):
    graph = _recurrent(np.random.default_rng(11))
    overrides = {"*": "csr-scan"}
    extra: dict = {}
    if strategy == "event-driven":
        overrides[_RECURRENT_BLOCK] = "event-driven"
        extra["profile"] = _PROFILE
    with warnings.catch_warnings(), tempfile.TemporaryDirectory() as out:
        warnings.simplefilter("ignore")
        return nircast.compile(
            graph,
            target="verilog",
            domain="fixed",
            frac_bits=8,
            max_width=32,
            strategy_overrides=overrides,
            target_options={"arch": "cores", "cores": str(cores)},
            out_dir=out,
            **extra,
        )


def _ceiling(plan) -> int:
    """The static cycles per timestep `net_seq` is built from: every level's ceiling,
    the output-boundary drain, and the testbench's one-cycle step handshake."""
    return sum(level_cycles(plan)) + boundary_drain_cycles(plan) + 1


def _inputs(density: float) -> np.ndarray:
    rng = np.random.default_rng(7)
    return (rng.random((T, 32)) < density).astype(np.int64)


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_event_driven_rtl_matches_the_plan_model_and_exits_early(
    cores: int, tmp_path: Path
) -> None:
    plan = _compile(cores, "event-driven").plan
    ceiling = _ceiling(plan)
    means: list[float] = []
    for density in _DENSITIES:
        x = _inputs(density)
        expected = np.asarray(v_run(plan, {"input": x}, T=T, probe=())["output"])
        rtl = tmp_path / f"rtl_{density}"
        emit_artifact(plan, rtl)
        got, cycles = run_rtl(plan, rtl, {"input": x}, T=T, measure_cycles=True)
        assert expected.sum() > 0, "the engine must see events, or this proves nothing"
        np.testing.assert_array_equal(np.asarray(got["output"]), expected)
        assert max(cycles) <= ceiling, (
            f"{max(cycles)} cycles exceeds the static ceiling {ceiling}"
        )
        means.append(sum(cycles) / len(cycles))
    # Early exit is live: the cycle count follows activity (a sparse input finishes
    # sooner than a dense one) rather than always running to the ceiling.
    assert means[0] < means[-1]
    assert means[0] < ceiling


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_event_driven_matches_the_csr_scan_outputs(cores: int, tmp_path: Path) -> None:
    """Same network, same inputs: pinning the recurrent block event-driven must not
    change any output spike relative to csr-scan."""
    csr = _compile(cores, "csr-scan").plan
    event = _compile(cores, "event-driven").plan
    x = _inputs(0.4)
    csr_dir, event_dir = tmp_path / "csr", tmp_path / "event"
    emit_artifact(csr, csr_dir)
    emit_artifact(event, event_dir)
    got_csr = run_rtl(csr, csr_dir, {"input": x}, T=T)["output"]
    got_event = run_rtl(event, event_dir, {"input": x}, T=T)["output"]
    np.testing.assert_array_equal(np.asarray(got_event), np.asarray(got_csr))


def _two_branches(rng: np.random.Generator) -> nir.NIRGraph:
    """Two independent recurrent populations on the same level: a small LIF (branch A,
    its recurrent block pinned event-driven, so it finishes in a couple hundred
    cycles) and a large IF (branch B, csr-scan, ~2,100 cycles). Different primitives so
    `normalize` does not merge them into one population."""
    n_in = 32
    nodes: dict[str, nir.NIRNode] = {"input": _input(n_in)}
    edges: list[tuple[str, str]] = []
    for tag, n in (("A", 6), ("B", 48)):
        nodes.update(
            {
                f"w_in{tag}": nir.Linear(weight=_sparse(rng, (n, n_in), 0.5) + 1.0),
                f"pop{tag}": (
                    _lif(n, 4.0)
                    if tag == "A"
                    else nir.IF(r=np.ones(n), v_threshold=np.ones(n))
                ),
                f"w_rec{tag}": nir.Linear(weight=_sparse(rng, (n, n), 0.15)),
                f"delay{tag}": nir.Delay(delay=np.ones(n)),
                f"out{tag}": _output(n),
            }
        )
        edges += [
            ("input", f"w_in{tag}"), (f"w_in{tag}", f"pop{tag}"),
            (f"pop{tag}", f"out{tag}"), (f"pop{tag}", f"w_rec{tag}"),
            (f"w_rec{tag}", f"delay{tag}"), (f"delay{tag}", f"pop{tag}"),
        ]
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


def test_a_level_waits_for_its_slower_non_event_core(tmp_path: Path) -> None:
    """A level holding an event core and a slower csr-scan core must wait for both, not
    only the event cores' `event_done` (else it advances after ~225 cycles instead of
    2,122 and the large core's output is wrong)."""
    graph = _two_branches(np.random.default_rng(3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph,
            target="verilog",
            domain="fixed",
            frac_bits=8,
            max_width=32,
            strategy_overrides={"*": "csr-scan", _RECURRENT_BLOCK: "event-driven"},
            profile=_PROFILE,
            target_options={"arch": "cores", "cores": "2"},
            out_dir=tmp_path / "build",
        )
    plan = artifact.plan
    assert len({core.level for core in plan.cores}) == 1, "the cores must share a level"
    x = _inputs(0.4)
    expected = v_run(plan, {"input": x}, T=T, probe=())
    rtl = tmp_path / "rtl"
    emit_artifact(plan, rtl)
    got, cycles = run_rtl(plan, rtl, {"input": x}, T=T, measure_cycles=True)
    for name in ("outA", "outB"):
        assert np.asarray(expected[name]).sum() > 0
        np.testing.assert_array_equal(np.asarray(got[name]), np.asarray(expected[name]))
    assert max(cycles) <= _ceiling(plan)


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_a_binary_input_boundary_can_feed_an_event_block(
    cores: int, tmp_path: Path
) -> None:
    """The host-driven `{0, 1}` input (`boundary_is_binary`) is an event source: the
    boundary stays a flat `parallel` bus, the encoder walks only the set bits, and the
    cycle count follows the input density."""
    graph = _input_to_pop(np.random.default_rng(11), bias=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = nircast.compile(
            graph,
            target="verilog",
            domain="fixed",
            frac_bits=8,
            max_width=32,
            strategy_overrides={
                "*": "csr-scan",
                "input:output->nir.lif@L0:input": "event-driven",
            },
            profile=_PROFILE,
            target_options={"arch": "cores", "cores": str(cores)},
            out_dir=tmp_path / "build",
        ).plan
    ceiling = _ceiling(plan)
    means = []
    for density in (0.05, 0.4):
        x = (np.random.default_rng(7).random((T, 64)) < density).astype(np.int64)
        expected = np.asarray(v_run(plan, {"input": x}, T=T, probe=())["output"])
        rtl = tmp_path / f"rtl_{density}"
        emit_artifact(plan, rtl)
        got, cycles = run_rtl(plan, rtl, {"input": x}, T=T, measure_cycles=True)
        assert expected.sum() > 0
        np.testing.assert_array_equal(np.asarray(got["output"]), expected)
        assert max(cycles) <= ceiling
        means.append(sum(cycles) / len(cycles))
    assert means[0] < means[1] < ceiling


def _shd_like(rng: np.random.Generator, n_in: int = 64, n_h: int = 40) -> nir.NIRGraph:
    """The Norse ALIF topology in miniature: binary input -> recurrent LIF layer -> LIF
    readout, every block fully connected (the case wide dispatch is for), weights on the
    2^-8 grid the trained cells use."""
    n_o = 8

    def q(a: np.ndarray) -> np.ndarray:
        return np.round(a * 256) / 256

    return nir.NIRGraph(
        nodes={
            "input": _input(n_in),
            "w_in": nir.Linear(weight=q(rng.normal(0, 0.96, (n_h, n_in)))),
            "h": _lif(n_h, 4.0),
            "w_rec": nir.Linear(weight=q(rng.normal(0, 0.4, (n_h, n_h)))),
            "d": nir.Delay(delay=np.ones(n_h)),
            "w_out": nir.Linear(weight=q(rng.normal(0, 1.6, (n_o, n_h)))),
            "o": _lif(n_o, 4.0),
            "output": _output(n_o),
        },
        edges=[
            ("input", "w_in"), ("w_in", "h"), ("h", "w_rec"), ("w_rec", "d"),
            ("d", "h"), ("h", "w_out"), ("w_out", "o"), ("o", "output"),
        ],
        type_check=False,
    )


@pytest.mark.parametrize("cores", [2, 3, 5])
def test_wide_dispatch_matches_the_plan_model_and_is_faster_than_the_list_engine(
    cores: int, tmp_path: Path
) -> None:
    """`event-wide`: one active column per cycle, every row's weight in one ROM word.
    Bit-exact with the plan model on a fully connected recurrent network, far below the
    list engine's cycle count, and within the static ceiling."""
    measured: dict[str, float] = {}
    for strategy in ("event-driven", "event-wide"):
        graph = _shd_like(np.random.default_rng(5))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plan = nircast.compile(
                graph,
                target="verilog",
                domain="fixed",
                frac_bits=8,
                max_width=48,
                strategy_overrides={"*": strategy},
                profile=_PROFILE,
                target_options={"arch": "cores", "cores": str(cores)},
                out_dir=tmp_path / "build",
            ).plan
        x = (np.random.default_rng(1).random((T, 64)) < 0.15).astype(np.int64)
        expected = np.asarray(v_run(plan, {"input": x}, T=T, probe=())["output"])
        rtl = tmp_path / strategy
        emit_artifact(plan, rtl)
        got, cycles = run_rtl(plan, rtl, {"input": x}, T=T, measure_cycles=True)
        assert expected.sum() > 0, "the readout must spike or this proves nothing"
        np.testing.assert_array_equal(np.asarray(got["output"]), expected)
        assert max(cycles) <= _ceiling(plan)
        measured[strategy] = sum(cycles) / len(cycles)
    assert measured["event-wide"] < measured["event-driven"] / 2
