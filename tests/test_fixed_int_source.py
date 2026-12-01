"""The `fixed` domain with an integer-typed source.

A `dtype=int` boundary is at scale 1, not `2**f`, so a weighted sum over it is already
at scale `f` and must not be shifted by `frac_bits`. Every trained cell declares its
input as an integer in `[0, 1]`, so a wrong shift silences it in fixed point while
comparisons between fixed artifacts still pass.

- Exact: with weights on the `2**-f` grid and unit gain, the fixed-point first-layer
  current divided by `2**f` equals the float64 current bit for bit. Boundary-to-boundary
  graphs with an integer input and a `real` output isolate one block, for dense, CSR,
  conv and pool-into-conv.
- End to end: an integer-fed spiking network fires in fixed point about as much as in
  float64, on the Python artifact and the Verilog plan model.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import nir
import numpy as np
import pytest
from nirx.primitives.types import DType

import nircast
from nircast.diagnostics import NircastError
from nircast.ir.populations import (
    Block,
    Boundary,
    Conv2dStage,
    MatrixStage,
    PopulationGraph,
    SumPool2dStage,
)
from nircast.ir.scale import accumulate_shift, input_is_scale_f

F = 8
SCALE = 1 << F


def _grid(rng: np.random.Generator, shape: tuple[int, ...], scale: float) -> np.ndarray:
    """Weights on the `2**-F` grid, so quantization is lossless."""
    return np.round(rng.normal(0.0, scale, shape) * SCALE) / SCALE


def _csr(weight: np.ndarray, bias: np.ndarray | None) -> MatrixStage:
    n_out, n_in = weight.shape
    indptr, indices, data = [0], [], []
    for row in range(n_out):
        for col in range(n_in):
            if weight[row, col] != 0:
                indices.append(col)
                data.append(weight[row, col])
        indptr.append(len(indices))
    return MatrixStage(
        n_out=n_out,
        n_in=n_in,
        indptr=np.array(indptr, dtype=np.int64),
        indices=np.array(indices, dtype=np.int64),
        data=np.array(data),
        bias=bias,
    )


def _block_graph(stages: tuple, in_shape: tuple[int, ...], out_shape: tuple[int, ...]):
    """`Input(int, [0, 3]) -> stages -> Output(real)`, one block."""
    boundaries = (
        Boundary(
            name="in", kind="input", shape=in_shape, dtype=DType.INT, range=(0, 3)
        ),
        Boundary(
            name="out",
            kind="output",
            shape=out_shape,
            dtype=DType.REAL,
            range=(-64.0, 64.0),
        ),
    )
    n_in, n_out = int(np.prod(in_shape)), int(np.prod(out_shape))
    blocks = (Block("in", "output", "out", "input", stages, n_in, n_out),)
    return PopulationGraph((), boundaries, blocks)


def _run(
    graph: PopulationGraph, tmp_path: Path, domain: str, x: np.ndarray
) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = nircast.compile(
            graph,
            out_dir=tmp_path / domain,
            domain=domain,
            frac_bits=F,
            max_width=32,
            batch=x.shape[-1],
            use_calibration=False,
            strategy_overrides={"*": "array"},
        )
    return np.asarray(net.run({"in": x}, reset=True)["out"], dtype=np.float64)


def _assert_exact(graph: PopulationGraph, tmp_path: Path, x: np.ndarray) -> None:
    expected = _run(graph, tmp_path, "float64", x)
    got = _run(graph, tmp_path, "fixed", x)
    assert np.abs(expected).max() > 1.0, (
        "the fixture must produce a non-trivial current"
    )
    np.testing.assert_array_equal(got, expected)


def _ints(
    rng: np.random.Generator, n: int, steps: int = 6, batch: int = 2
) -> np.ndarray:
    return rng.integers(0, 4, size=(steps, n, batch)).astype(np.int64)


def test_dense_matrix_current_is_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    stage = _csr(_grid(rng, (5, 7), 1.5), _grid(rng, (5,), 0.5))
    _assert_exact(_block_graph((stage,), (7,), (5,)), tmp_path, _ints(rng, 7))


def test_sparse_matrix_current_is_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    weight = _grid(rng, (6, 20), 1.5) * (rng.random((6, 20)) < 0.15)
    stage = _csr(weight, None)
    graph = _block_graph((stage,), (20,), (6,))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = nircast.compile(
            graph,
            out_dir=tmp_path / "s",
            domain="fixed",
            frac_bits=F,
            max_width=32,
            batch=2,
            use_calibration=False,
            strategy_overrides={"*": "array", "b0": "sparse"},
        )
    x = _ints(rng, 20)
    got = np.asarray(net.run({"in": x}, reset=True)["out"], dtype=np.float64)
    np.testing.assert_array_equal(got, _run(graph, tmp_path, "float64", x))


def test_conv2d_current_is_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    stage = Conv2dStage(
        in_shape=(2, 5, 5),
        out_shape=(3, 5, 5),
        weight=_grid(rng, (3, 2, 3, 3), 0.8),
        bias=_grid(rng, (3,), 0.3),
        stride=(1, 1),
        padding=((1, 1), (1, 1)),
        dilation=(1, 1),
        groups=1,
    )
    _assert_exact(
        _block_graph((stage,), (2, 5, 5), (3, 5, 5)), tmp_path, _ints(rng, 50)
    )


def test_sum_pool_then_conv_keeps_the_integer_scale(tmp_path: Path) -> None:
    """A pool leaves the scale alone: the conv after it still reads scale-1 input."""
    rng = np.random.default_rng(3)
    pool = SumPool2dStage(
        in_shape=(2, 6, 6),
        out_shape=(2, 3, 3),
        kernel_size=(2, 2),
        stride=(2, 2),
        padding=((0, 0), (0, 0)),
    )
    conv = Conv2dStage(
        in_shape=(2, 3, 3),
        out_shape=(2, 3, 3),
        weight=_grid(rng, (2, 2, 3, 3), 0.5),
        bias=None,
        stride=(1, 1),
        padding=((1, 1), (1, 1)),
        dilation=(1, 1),
        groups=1,
    )
    _assert_exact(
        _block_graph((pool, conv), (2, 6, 6), (2, 3, 3)), tmp_path, _ints(rng, 72)
    )


def test_second_weighted_stage_reads_scale_f(tmp_path: Path) -> None:
    """Two matrices in one block: only the first sees the integer source; the second
    reads the first's scale-`f` output and keeps its shift (a mixed 1-then-2f case)."""
    rng = np.random.default_rng(4)
    first = _csr(_grid(rng, (6, 8), 1.0), None)
    second = _csr(_grid(rng, (4, 6), 1.0), None)
    graph = _block_graph((first, second), (8,), (4,))
    x = _ints(rng, 8)
    expected = _run(graph, tmp_path, "float64", x)
    got = _run(graph, tmp_path, "fixed", x)
    assert np.abs(expected).max() > 1.0
    # The second stage truncates (a scale-2f product shifted back), so allow one LSB
    # per accumulated term; this checks the scale, not the rounding.
    assert np.abs(got - expected).max() <= 6 / SCALE


# -- the shared helper ---------------------------------------------------------------


def _block(*stages: object) -> Block:
    return Block("a", "output", "b", "input", tuple(stages), 1, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("src_scale_f", "dst_generic_fixed", "expected"),
    # (True, False): a scale-f spike into a native-integer destination is shifted, or
    # it would reach the integer weights as 2**F.
    [(True, True, F), (False, True, 0), (True, False, F), (False, False, 0)],
)
def test_accumulate_shift_table(
    src_scale_f: bool, dst_generic_fixed: bool, expected: int
) -> None:
    stage = _csr(np.ones((1, 1)), None)
    block = _block(stage)
    assert (
        accumulate_shift(
            block,
            stage,
            frac_bits=F,
            src_scale_f=src_scale_f,
            dst_generic_fixed=dst_generic_fixed,
        )
        == expected
    )


def test_scale_survives_a_pool_but_not_a_weighted_stage() -> None:
    pool = SumPool2dStage(
        in_shape=(1, 2, 2),
        out_shape=(1, 1, 1),
        kernel_size=(2, 2),
        stride=(2, 2),
        padding=((0, 0), (0, 0)),
    )
    first, second = _csr(np.ones((1, 1)), None), _csr(np.ones((1, 1)), None)
    block = _block(pool, first, second)
    assert input_is_scale_f(block, pool, src_scale_f=False) is False
    assert input_is_scale_f(block, first, src_scale_f=False) is False
    assert input_is_scale_f(block, second, src_scale_f=False) is True
    # A native-integer destination's weighted stage emits scale 1 (integer weights).
    assert input_is_scale_f(
        block, second, src_scale_f=True, dst_generic_fixed=False
    ) is False


def _scale_f_into_int_graph(rng: np.random.Generator, *, identity: bool = False) -> nir.NIRGraph:
    """`input(int) -> Linear -> LIF (generic, scale f) -> Linear(int weights) ->
    IntegerLIF (native integer)`: the spike enters the integer neuron's integer
    weights. `identity=True` drops the second Linear (a direct spike edge)."""
    from nirx.library import IntegerLIF

    n, m = 8, 6
    nodes = {
        "input": nir.Input(
            input_type={"input": np.array([12])},
            metadata={"nirx.dtype": "int", "nirx.range": np.array([0, 1])},
        ),
        "l1": nir.Linear(weight=_grid(rng, (n, 12), 1.2) + 0.3),
        "n1": nir.LIF(
            tau=np.full(n, 4.0), r=np.ones(n), v_leak=np.zeros(n),
            v_threshold=np.full(n, 0.6),
        ),
        "n2": IntegerLIF(leak_shift=1, v_th=4, v_reset=0, shape=(n if identity else m,)),
        "output": nir.Output(output_type={"output": np.array([n if identity else m])}),
    }
    edges = [("input", "l1"), ("l1", "n1"), ("n2", "output")]
    if identity:
        edges.append(("n1", "n2"))
    else:
        nodes["l2"] = nir.Linear(weight=rng.integers(-1, 4, (m, n)).astype(float))
        edges += [("n1", "l2"), ("l2", "n2")]
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


def test_a_scale_f_spike_into_an_integer_neuron_fires_like_float64(
    tmp_path: Path,
) -> None:
    """The spike (`1 << F` in fixed point) must be shifted before the integer weights
    (`ir/scale.py`); fixed point, the Verilog plan model (both archs) and float64
    agree."""
    from nircast.targets.verilog import interp

    rng = np.random.default_rng(3)
    graph = _scale_f_into_int_graph(rng)
    x = (rng.random((80, 12, 1)) < 0.4).astype(np.int64)
    reference = _python_spikes(graph, x, "float64", tmp_path / "f")
    fixed = _python_spikes(graph, x, "fixed", tmp_path / "x")
    assert reference > 20
    assert abs(fixed - reference) <= 0.1 * reference
    for options in ({"arch": "spatial"}, {"arch": "cores", "cores": "2"}):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            artifact = nircast.compile(
                graph, target="verilog", domain="fixed", frac_bits=F, max_width=32,
                target_options=options,
                out_dir=tmp_path / "build",
            )
        out = interp.run(artifact.plan, {"input": x[..., 0]}, T=x.shape[0], probe=())
        assert int(np.asarray(out["output"]).sum()) == fixed, options


@pytest.mark.parametrize("target", ["python", "verilog"])
def test_an_unweighted_scale_f_edge_into_an_integer_neuron_is_refused(
    target: str, tmp_path: Path
) -> None:
    """No weighted stage, no accumulate to shift back: refused by name in fixed point
    (it would arrive `2**F` times too large); float64 has no scale and compiles."""
    graph = _scale_f_into_int_graph(np.random.default_rng(3), identity=True)
    with pytest.raises(NircastError) as caught, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nircast.compile(
            graph, target=target, domain="fixed", frac_bits=F, max_width=32,
            out_dir=tmp_path / "x",
        )
    assert caught.value.code == "unweighted-scale-f-into-int"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nircast.compile(graph, target="python", domain="float64", out_dir=tmp_path / "f")


# -- end to end ----------------------------------------------------------------------


def _spiking_graph(rng: np.random.Generator) -> nir.NIRGraph:
    def lif(n: int) -> nir.LIF:
        return nir.LIF(
            tau=np.full(n, 10.0),
            r=np.ones(n),
            v_leak=np.zeros(n),
            v_threshold=np.ones(n),
        )

    return nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([12])},
                metadata={"nirx.dtype": "int", "nirx.range": np.array([0, 1])},
            ),
            "l1": nir.Affine(weight=_grid(rng, (8, 12), 1.5) + 0.6, bias=np.zeros(8)),
            "n1": lif(8),
            "l2": nir.Affine(weight=_grid(rng, (3, 8), 1.0) + 0.8, bias=np.zeros(3)),
            "n2": lif(3),
            "output": nir.Output(output_type={"output": np.array([3])}),
        },
        edges=[
            ("input", "l1"),
            ("l1", "n1"),
            ("n1", "l2"),
            ("l2", "n2"),
            ("n2", "output"),
        ],
    )


@pytest.fixture(scope="module")
def spiking() -> tuple[nir.NIRGraph, np.ndarray]:
    rng = np.random.default_rng(5)
    return _spiking_graph(rng), (rng.random((200, 12, 2)) < 0.5).astype(np.int64)


def _python_spikes(graph: nir.NIRGraph, x: np.ndarray, domain: str, out: Path) -> int:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = nircast.compile(
            graph,
            out_dir=out,
            target="python",
            domain=domain,
            frac_bits=F,
            max_width=32,
            batch=x.shape[-1],
            use_calibration=False,
        )
    return int(np.asarray(net.run({"input": x}, reset=True, seed=0)["output"]).sum())


def test_python_fixed_fires_like_float64(spiking, tmp_path: Path) -> None:
    graph, x = spiking
    reference = _python_spikes(graph, x, "float64", tmp_path / "f")
    fixed = _python_spikes(graph, x, "fixed", tmp_path / "x")
    assert reference > 30  # the fixture is not silent in float64
    assert fixed > 0
    assert abs(fixed - reference) <= 0.1 * reference


@pytest.mark.parametrize(
    "options", [{"arch": "spatial"}, {"arch": "cores", "cores": "2"}]
)
def test_verilog_plan_model_fires_like_the_python_artifact(
    spiking, tmp_path: Path, options: dict[str, str]
) -> None:
    from nircast.targets.verilog import interp

    graph, x = spiking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph,
            target="verilog",
            domain="fixed",
            frac_bits=F,
            max_width=32,
            target_options=options,
            out_dir=tmp_path / "build",
        )
        net = nircast.compile(
            graph,
            out_dir=tmp_path / "p",
            target="python",
            domain="fixed",
            frac_bits=F,
            max_width=32,
            batch=1,
            use_calibration=False,
        )
    expected = int(
        np.asarray(net.run({"input": x[..., :1]}, reset=True)["output"]).sum()
    )
    got = interp.run(artifact.plan, {"input": x[..., 0]}, T=x.shape[0], probe=())[
        "output"
    ]
    assert expected > 0
    assert int(np.asarray(got).sum()) == expected


def _conv_pool_graph(rng: np.random.Generator) -> nir.NIRGraph:
    """`Input(int) -> Conv -> LIF -> SumPool -> Conv -> LIF`: the second conv reads a
    promoted pool, a synthetic vertex the scale lookup must see through."""

    def lif(shape: tuple[int, ...]) -> nir.LIF:
        return nir.LIF(
            tau=np.full(shape, 10.0),
            r=np.ones(shape),
            v_leak=np.zeros(shape),
            v_threshold=np.ones(shape),
        )

    return nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([1, 6, 6])},
                metadata={"nirx.dtype": "int", "nirx.range": np.array([0, 1])},
            ),
            "c0": nir.Conv2d(
                input_shape=(6, 6),
                weight=_grid(rng, (2, 1, 3, 3), 0.6) + 0.5,
                stride=1,
                padding=1,
                dilation=1,
                groups=1,
                bias=np.zeros(2),
            ),
            "l0": lif((2, 6, 6)),
            "pool": nir.SumPool2d(
                kernel_size=np.array([2, 2]),
                stride=np.array([2, 2]),
                padding=np.array([0, 0]),
            ),
            "c1": nir.Conv2d(
                input_shape=(3, 3),
                weight=_grid(rng, (2, 2, 3, 3), 0.5) + 0.35,
                stride=1,
                padding=1,
                dilation=1,
                groups=1,
                bias=np.zeros(2),
            ),
            "l1": lif((2, 3, 3)),
            "output": nir.Output(output_type={"output": np.array([2, 3, 3])}),
        },
        edges=[
            ("input", "c0"),
            ("c0", "l0"),
            ("l0", "pool"),
            ("pool", "c1"),
            ("c1", "l1"),
            ("l1", "output"),
        ],
    )


@pytest.mark.parametrize(
    "options", [{"arch": "spatial"}, {"arch": "cores", "cores": "4"}]
)
def test_conv_pool_conv_fires_like_float64_on_both_targets(
    tmp_path: Path, options: dict[str, str]
) -> None:
    from nircast.targets.verilog import interp

    rng = np.random.default_rng(7)
    graph = _conv_pool_graph(rng)
    x = (rng.random((100, 36, 1)) < 0.5).astype(np.int64)
    reference = _python_spikes(graph, x, "float64", tmp_path / "f")
    fixed = _python_spikes(graph, x, "fixed", tmp_path / "x")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph,
            target="verilog",
            domain="fixed",
            frac_bits=F,
            max_width=32,
            target_options=options,
            out_dir=tmp_path / "build",
        )
    plan = int(
        np.asarray(
            interp.run(artifact.plan, {"input": x[..., 0]}, T=x.shape[0], probe=())[
                "output"
            ]
        ).sum()
    )
    assert reference > 30
    assert abs(fixed - reference) <= 0.1 * reference
    assert plan == fixed


def test_trained_conv_fixture_keeps_its_predictions_in_fixed_point(
    tmp_path: Path,
) -> None:
    """The `snntorch_lif` fixture (trained, integer-typed DVS input, conv/pool) fires
    about as much in fixed point as float64's 207 spikes, with the same predictions."""
    from nircast.activity import ActivityLog

    name = "snntorch_lif"
    directory = Path(__file__).parent / "corpus" / "real_networks" / name
    log = ActivityLog.load(directory / f"{name}.activity.npz")
    x = log.arrays["input"]
    counts, votes = {}, {}
    for domain in ("float64", "fixed"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            net = nircast.compile(
                str(directory / f"{name}.nir"),
                out_dir=tmp_path / domain,
                target="python",
                domain=domain,
                frac_bits=F,
                max_width=32,
                batch=x.shape[-1],
                mode="release",
                use_calibration=False,
            )
        out = np.asarray(net.run({"input": x}, reset=True, seed=0)["output"])
        counts[domain], votes[domain] = int(out.sum()), out.sum(axis=0).argmax(axis=0)
    assert counts["float64"] > 0
    assert abs(counts["fixed"] - counts["float64"]) <= 0.1 * counts["float64"]
    np.testing.assert_array_equal(votes["fixed"], votes["float64"])


# -- the float-vs-fixed guard ----------------------------------------------------------


def test_guard_rejects_a_silent_fixed_run() -> None:
    from nircast.activity import check_fixed_tracks_float
    from nircast.diagnostics import NircastError

    reference = {"output": np.ones((10, 3, 2))}
    with pytest.raises(NircastError, match="fixed-diverges-from-float"):
        check_fixed_tracks_float(reference, {"output": np.zeros((10, 3, 2))})


@pytest.mark.parametrize("scale", [0.2, 3.0])
def test_guard_rejects_a_wildly_scaled_fixed_run(scale: float) -> None:
    from nircast.activity import check_fixed_tracks_float
    from nircast.diagnostics import NircastError

    reference = {"output": np.ones((10, 3, 2))}
    with pytest.raises(NircastError, match="ratio"):
        check_fixed_tracks_float(reference, {"output": np.ones((10, 3, 2)) * scale})


def test_guard_accepts_quantization_loss_and_a_silent_reference() -> None:
    from nircast.activity import check_fixed_tracks_float

    reference = {"output": np.ones((10, 3, 2))}
    assert "60/60" in check_fixed_tracks_float(reference, reference)
    check_fixed_tracks_float(reference, {"output": np.ones((10, 3, 2)) * 0.8})
    # a network that is silent in float64 too has nothing to compare
    check_fixed_tracks_float({"output": np.zeros(4)}, {"output": np.zeros(4)})


def test_guard_ignores_a_ratio_on_tiny_counts_and_can_warn_instead() -> None:
    from nircast.activity import check_fixed_tracks_float
    from nircast.diagnostics import NircastError

    check_fixed_tracks_float({"o": np.ones(3)}, {"o": np.ones(1)})  # noise at 3 events
    reference = {"o": np.ones(40)}
    off = {"o": np.ones(200)}
    assert "WARNING" in check_fixed_tracks_float(reference, off, ratio_fatal=False)
    with pytest.raises(NircastError):  # silent is fatal even when ratios only warn
        check_fixed_tracks_float(reference, {"o": np.zeros(40)}, ratio_fatal=False)


# -- an integer literal meeting a real operand (snnTorch ALIF) -----------------------


def test_alif_adaptation_step_is_one_in_fixed_point(tmp_path: Path) -> None:
    """`ALIF.step` does `self.a = self.a + 1`: the literal must be widened to a real, or
    fixed point adds 1/256 per spike and the adaptive threshold stays near zero."""
    from nirx.library import ALIF

    nodes = ALIF.primitive.values
    adds = [
        n
        for n in nodes
        if n.op == "add" and any(nodes[a].op == "const" for a in n.args)
    ]
    constants = [nodes[a] for n in adds for a in n.args if nodes[a].op == "const"]
    assert constants and all(c.type is DType.REAL for c in constants)


def test_alif_fixed_point_tracks_float64(tmp_path: Path) -> None:
    rng = np.random.default_rng(8)
    n = 20

    def alif(size: int) -> object:
        from nirx.library import ALIF

        return ALIF(
            shape=(size,),
            tau=np.full(size, 16.0),
            tau_a=np.full(size, 64.0),
            v_th=np.full(size, 1.0),
            beta=np.full(size, 0.5),
        )

    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([12])},
                metadata={"nirx.dtype": "int", "nirx.range": np.array([0, 1])},
            ),
            "l1": nir.Affine(weight=_grid(rng, (n, 12), 1.0) + 0.9, bias=np.zeros(n)),
            "n1": alif(n),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "l1"), ("l1", "n1"), ("n1", "output")],
    )
    x = (rng.random((300, 12, 2)) < 0.5).astype(np.int64)
    reference = _python_spikes(graph, x, "float64", tmp_path / "f")
    fixed = _python_spikes(graph, x, "fixed", tmp_path / "x")
    assert reference > 100
    assert abs(fixed - reference) <= 0.1 * reference

    # the Verilog plan model uses the same widened literal (one example)
    from nircast.targets.verilog import interp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph,
            target="verilog",
            domain="fixed",
            frac_bits=F,
            max_width=32,
            target_options={"arch": "cores", "cores": "2"},
            out_dir=tmp_path / "build",
        )
    one = _python_spikes(graph, x[..., :1], "fixed", tmp_path / "x1")
    plan = interp.run(artifact.plan, {"input": x[..., 0]}, T=x.shape[0], probe=())
    assert int(np.asarray(plan["output"]).sum()) == one


def test_a_runtime_int_mixed_into_a_real_op_is_refused(tmp_path: Path) -> None:
    """`real + int` with a *runtime* int has no safe fixed-point conversion."""
    import nirx as nc

    class Mixed(nc.NonSpikingPrimitive, primitive_name="test.mixed_scale"):
        v = nc.State(init=0.0)
        count = nc.State(dtype=int, init=0)
        i = nc.InputPort()

        def step(self) -> None:
            self.count = self.count + 1
            self.v = self.v + self.count + self.i
            self.output = self.v

    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([2])},
                metadata={"nirx.dtype": "real", "nirx.range": np.array([0, 1.0])},
            ),
            "n": Mixed(shape=(2,)),
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "n"), ("n", "output")],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NircastError, match="mixed-scale-operand"):
            nircast.compile(
                graph,
                out_dir=tmp_path,
                target="python",
                domain="fixed",
                frac_bits=F,
                max_width=32,
                use_calibration=False,
            )
