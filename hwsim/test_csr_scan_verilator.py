"""RTL == plan model for the `csr-scan` strategy reading a memory-realized source.

A CSR block's column index is read from its ROM, and a memory-realized source (a banked
population history, or an input boundary by default) is read through a registered
bank one cycle after the index is presented, so the index read must lead by a cycle as
in the dense and conv blocks. A CSR row with no entries has an empty accumulate window,
and the next block's finalize must not re-add the previous block's sum. Needs Verilator.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import nir
import numpy as np
import pytest

import nircast
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run

T = 60


def _lif(n: int, tau: float = 4.0) -> nir.LIF:
    return nir.LIF(
        tau=np.full(n, tau),
        r=np.ones(n),
        v_leak=np.zeros(n),
        v_threshold=np.ones(n),
        v_reset=np.zeros(n),
    )


def _sparse(
    rng: np.random.Generator, shape: tuple[int, int], density: float
) -> np.ndarray:
    values = rng.integers(-2, 4, shape).astype(np.float64)
    return values * (rng.random(shape) < density)


def _input(n: int) -> nir.Input:
    node = nir.Input(input_type={"input": np.array([n])})
    node.metadata = {"nirx.dtype": "int", "nirx.range": [0, 1]}
    return node


def _output(n: int) -> nir.Output:
    node = nir.Output(output_type={"output": np.array([n])})
    node.metadata = {"nirx.dtype": "real", "nirx.range": [0.0, 1.0]}
    return node


def _input_to_pop(rng: np.random.Generator, bias: bool) -> nir.NIRGraph:
    n_in, n = 64, 48
    w = _sparse(rng, (n, n_in), 0.15) + 1.0 * (rng.random((n, n_in)) < 0.1)
    layer: nir.NIRNode = (
        nir.Affine(weight=w, bias=rng.uniform(0.0, 0.4, n))
        if bias
        else nir.Linear(weight=w)
    )
    return nir.NIRGraph(
        nodes={"input": _input(n_in), "w": layer, "pop": _lif(n), "output": _output(n)},
        edges=[("input", "w"), ("w", "pop"), ("pop", "output")],
        type_check=False,
    )


def _recurrent(rng: np.random.Generator) -> nir.NIRGraph:
    """A population reading itself through a sparse block (a memory-realized population
    source), fed by a sparse input block."""
    n_in, n = 32, 40
    w_rec = _sparse(rng, (n, n), 0.15)
    # Rows with no entries: their accumulate window never opens, so the second block's
    # finalize must not re-add the first block's leftover sum.
    w_rec[[1, 3, 6, 9, 12, 15, 17, 21, 24, 28, 31, 33, 36, 38]] = 0.0
    return nir.NIRGraph(
        nodes={
            "input": _input(n_in),
            "w_in": nir.Linear(weight=_sparse(rng, (n, n_in), 0.2) + 1.0),
            "pop": _lif(n),
            "w_rec": nir.Linear(weight=w_rec),
            "delay": nir.Delay(delay=np.ones(n)),
            "output": _output(n),
        },
        edges=[
            ("input", "w_in"),
            ("w_in", "pop"),
            ("pop", "output"),
            ("pop", "w_rec"),
            ("w_rec", "delay"),
            ("delay", "pop"),
        ],
        type_check=False,
    )


def _pop_to_output(rng: np.random.Generator) -> nir.NIRGraph:
    """A sparse block feeding an output boundary from a population: the boundary gather
    engine's CSR branch."""
    n_in, n, n_out = 48, 36, 20
    return nir.NIRGraph(
        nodes={
            "input": _input(n_in),
            "w1": nir.Linear(weight=_sparse(rng, (n, n_in), 0.2) + 1.0),
            "pop": _lif(n),
            "w2": nir.Linear(weight=_sparse(rng, (n_out, n), 0.3)),
            "output": _output(n_out),
        },
        edges=[("input", "w1"), ("w1", "pop"), ("pop", "w2"), ("w2", "output")],
        type_check=False,
    )


_CASES = {
    "input_to_pop": lambda rng: _input_to_pop(rng, bias=False),
    "input_to_pop_bias": lambda rng: _input_to_pop(rng, bias=True),
    "recurrent_population": _recurrent,
    "population_to_output": _pop_to_output,
}


@pytest.mark.parametrize("cores", [1, 2, 3])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_csr_scan_rtl_matches_the_plan_model(
    case: str, cores: int, tmp_path: Path
) -> None:
    rng = np.random.default_rng(11)
    graph = _CASES[case](rng)
    n_in = int(graph.nodes["input"].input_type["input"][0])
    x = (rng.random((T, n_in)) < 0.4).astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph,
            target="verilog",
            domain="fixed",
            frac_bits=8,
            max_width=32,
            strategy_overrides={"*": "csr-scan"},
            target_options={"arch": "cores", "cores": str(cores)},
            out_dir=tmp_path / "build",
        )
    plan = artifact.plan
    expected = np.asarray(v_run(plan, {"input": x}, T=T, probe=())["output"])
    emit_artifact(plan, tmp_path / "rtl")
    top = (tmp_path / "rtl" / "net_top.v").read_text()
    assert "bank_" in top or any(
        "bank_" in p.read_text() for p in (tmp_path / "rtl").glob("net_core*.v")
    ), "the case must read a memory-realized source or it does not test the fix"
    got = np.asarray(run_rtl(plan, tmp_path / "rtl", {"input": x}, T=T)["output"])
    assert expected.sum() > 0, (
        "the fixture must fire so the sparse blocks are exercised"
    )
    np.testing.assert_array_equal(got, expected)
