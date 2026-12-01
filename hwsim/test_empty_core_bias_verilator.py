"""RTL == plan model, membrane state included, for cases where the output boundary can
match while internal state is wrong (the affected neurons never spike).

1. A core whose rows have no nonzero weight, in a block with a bias. `block_acc` must
   be sized with the bias included: sized from the weight terms alone (~7 bits for an
   all-zero block) with an int source, the bias (0.6 = 154 in 2**-8 units) wraps to 26
   (`structure.py::bias_fit_width`).
2. A state that range analysis proves non-negative is stored without a sign bit, so ops
   must zero-extend it; sign-extending reads it as negative once `v` passes half its
   range (raw 128 of 8 bits) (`emit.py::_state_operand`).
3. Above 64 rows a non-uniform bias is a ROM, and an event block's bias ROM needs its
   `INIT_FILE` from `_render_core_hex_files`.
4. The same all-zero core under `csr-scan`, realized with one zero-weight pad entry
   (`lower.py::_weight_memories`); `test_an_entirely_zero_csr_block_with_a_bias_...`
   covers a block that is empty on every core.

Needs Verilator (not in the default gate).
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

T = 48
N_IN, N = 16, 8
_V = "nir.lif@L0.v"
#: Event-driven traversal only checks that a profile path is given; the file is never
#: opened.
_PROFILE = Path("activity.npz")


def _lif(n: int) -> nir.LIF:
    return nir.LIF(
        tau=np.full(n, 4.0), r=np.ones(n), v_leak=np.zeros(n),
        v_threshold=np.ones(n), v_reset=np.zeros(n),
    )


def _graph(weight: np.ndarray, bias: np.ndarray | None) -> nir.NIRGraph:
    n, n_in = weight.shape
    inp = nir.Input(input_type={"input": np.array([n_in])})
    inp.metadata = {"nirx.dtype": "int", "nirx.range": [0, 1]}
    out = nir.Output(output_type={"output": np.array([n])})
    out.metadata = {"nirx.dtype": "real", "nirx.range": [0.0, 1.0]}
    w = (
        nir.Linear(weight=weight) if bias is None
        else nir.Affine(weight=weight, bias=bias)
    )
    return nir.NIRGraph(
        nodes={"input": inp, "w": w, "pop": _lif(n), "output": out},
        edges=[("input", "w"), ("w", "pop"), ("pop", "output")],
        type_check=False,
    )


def _empty_rows_graph() -> nir.NIRGraph:
    """Rows 0..3 have no nonzero weight, rows 4..7 are driven, every row has a bias.

    At two or more cores the first core is an all-zero block plus a bias.
    """
    weight = np.zeros((N, N_IN))
    weight[N // 2:] = np.eye(N // 2, N_IN) * 1.5
    return _graph(weight, np.full(N, 0.6))


def _run(graph: nir.NIRGraph, x: np.ndarray, tmp_path: Path, strategy: str,
         options: dict[str, str]) -> tuple[dict, dict]:
    extra = {"profile": _PROFILE} if strategy.startswith("event") else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = nircast.compile(
            graph, target="verilog", domain="fixed", frac_bits=8, max_width=32,
            strategy_overrides={"*": strategy}, probes=("pop.v",),
            target_options=options, **extra,
            out_dir=tmp_path / "build",
        ).plan
    expected = v_run(plan, {"input": x}, T=x.shape[0], probe=(_V,))
    emit_artifact(plan, tmp_path / "rtl")
    got = run_rtl(plan, tmp_path / "rtl", {"input": x}, T=x.shape[0], probe=(_V,))
    return {k: np.asarray(v) for k, v in expected.items()}, {
        k: np.asarray(v) for k, v in got.items()
    }


@pytest.mark.parametrize(
    # csr-scan pads an all-zero core with one zero-weight entry.
    "strategy", ["dense-scan", "csr-scan", "event-driven", "event-wide"],
)
@pytest.mark.parametrize("cores", [2, 3])
def test_an_all_zero_core_with_a_bias_matches_the_plan_model(
    strategy: str, cores: int, tmp_path: Path
) -> None:
    x = (np.random.default_rng(0).random((T, N_IN)) < 0.4).astype(np.int64)
    expected, got = _run(
        _empty_rows_graph(), x, tmp_path, strategy,
        {"arch": "cores", "cores": str(cores)},
    )
    v = expected[_V]
    assert v[:, : N // 2].min() > 0, "the bias must reach the zero-weight rows"
    assert v[:, : N // 2].max() >= 128, "v must cross its top unsigned bit"
    assert expected["output"].sum() > 0, "the driven rows must fire"
    np.testing.assert_array_equal(got[_V].reshape(v.shape), v)
    np.testing.assert_array_equal(
        got["output"].reshape(expected["output"].shape), expected["output"]
    )


@pytest.mark.parametrize("arch", ["spatial", "cores"])
def test_a_non_negative_state_past_its_top_bit_matches_the_plan_model(
    arch: str, tmp_path: Path
) -> None:
    """No bias, no empty core: an input of at most 0.6 sizes `v` at 8 unsigned bits, and
    a constant drive takes it to 151 (0.59)."""
    n = 4
    x = np.ones((T, n), dtype=np.int64)
    options = {"arch": arch} if arch == "spatial" else {"arch": arch, "cores": "1"}
    expected, got = _run(
        _graph(np.eye(n) * 0.6, None), x, tmp_path, "dense-scan", options
    )
    v = expected[_V]
    assert v.max() >= 128
    np.testing.assert_array_equal(got[_V].reshape(v.shape), v)


@pytest.mark.parametrize("strategy", ["event-driven", "event-wide"])
def test_an_event_blocks_bias_rom_matches_the_plan_model(
    strategy: str, tmp_path: Path
) -> None:
    """80 rows on one core with a non-uniform bias, so the event step's bias lookup is a
    ROM.
    """
    rng = np.random.default_rng(1)
    n = 80
    weight = rng.integers(1, 3, (n, N_IN)) * (rng.random((n, N_IN)) < 0.3) * 0.5
    x = (rng.random((T, N_IN)) < 0.4).astype(np.int64)
    expected, got = _run(
        _graph(weight, rng.normal(0, 0.2, n)), x, tmp_path, strategy,
        {"arch": "cores", "cores": "1"},
    )
    assert expected["output"].sum() > 0
    for key, value in expected.items():
        np.testing.assert_array_equal(got[key].reshape(value.shape), value, key)


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_an_entirely_zero_csr_block_with_a_bias_matches_the_plan_model(
    cores: int, tmp_path: Path
) -> None:
    """Every weight zero (no stored entry anywhere), only the bias drives `v`."""
    x = (np.random.default_rng(1).random((T, N_IN)) < 0.4).astype(np.int64)
    graph = _graph(np.zeros((N, N_IN)), np.full(N, 1.5))
    expected, got = _run(
        graph, x, tmp_path, "csr-scan", {"arch": "cores", "cores": str(cores)}
    )
    v = expected[_V]
    assert v[0].min() > 0, "the bias must reach every row"
    assert expected["output"].sum() > 0, "the bias alone must make the rows fire"
    np.testing.assert_array_equal(got[_V].reshape(v.shape), v)
    np.testing.assert_array_equal(
        got["output"].reshape(expected["output"].shape), expected["output"]
    )
