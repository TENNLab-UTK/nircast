"""The executable Verilog plan model.

No toolchain needed. The oracle is the Python target's `domain='fixed'` artifact,
compared bit-exactly on outputs and every probed state at every timestep. Fixtures are
hand-built graphs that declare `nirx.dtype`/`nirx.range` (the corpus builders are
`float64` fixtures that do not).

- `_two_block_graph`: a population fed by two separate blocks. Pooling every block into
  one sum with a single truncating shift is not bit-exact with the Python target (see
  `plan.py::FanInGroup`).
- `_ranged_counter_graph`: a declared-`range=` (no-leak) state whose output aliases it
  (`self.output = self.v`), exercising `NeuronPlan.state_clip` and the `escape_bound`
  sizing of that state's register.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

import nir
import nirx
import numpy as np
import pytest
from nirx.library import ALIF, IntegerLIF
from nirx.primitives.types import DType

from nircast.compiler import compile as nircast_compile
from nircast.diagnostics import collect
from nircast.ir import Edge as IREdge
from nircast.ir import Input as IRInput
from nircast.ir import Linear as IRLinear
from nircast.ir import NodeGraph, PrimitiveNode
from nircast.ir import Output as IROutput
from nircast.ir.populations import PopulationGraph
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from tests.corpus.primitives import FiresFirstLIF

FRAC_BITS = 8


def _normalized(graph: nir.NIRGraph) -> PopulationGraph:
    with collect():
        return normalize(import_graph(graph))


def _real_boundary(lo: float = -2.0, hi: float = 2.0) -> dict[str, object]:
    return {"nirx.dtype": "real", "nirx.range": np.array([lo, hi])}


def _lif_graph(n: int = 4) -> PopulationGraph:
    """`Input -> LIF -> Output`, no matrix, no delay."""
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "lif": nir.LIF(
                    tau=np.full(n, 10.0), r=np.ones(n), v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "lif"), ("lif", "output")],
        )
    )


def _matrix_lif_graph(n: int = 3) -> PopulationGraph:
    """`Input -> Affine(WEIGHT, BIAS) -> LIF -> Output`: one matrix block."""
    rng = np.random.default_rng(1)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    bias = rng.normal(size=n) * 0.1
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "w": nir.Affine(weight=weight, bias=bias),
                "lif": nir.LIF(
                    tau=np.full(n, 10.0), r=np.ones(n), v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "w"), ("w", "lif"), ("lif", "output")],
        )
    )


def _delayed_lif_graph(n: int = 4, delay: int = 3) -> PopulationGraph:
    """`Input -> Delay -> LIF -> Output`: a leading axonal `DelayStage`."""
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "d": nir.Delay(delay=np.full(n, delay)),
                "lif": nir.LIF(
                    tau=np.full(n, 10.0), r=np.ones(n), v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "d"), ("d", "lif"), ("lif", "output")],
        )
    )


def _alif_graph(n: int = 4) -> PopulationGraph:
    """`Input -> Affine -> ALIF -> Output`, per-neuron `v_th`."""
    rng = np.random.default_rng(2)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nirx.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "w": nirx.Affine(weight=weight, bias=np.zeros(n)),
                "pop": ALIF(
                    tau=20.0, tau_a=200.0, v_th=np.linspace(0.5, 1.5, n), beta=0.1,
                ),
                "output": nirx.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "w"), ("w", "pop"), ("pop", "output")],
        )
    )


def _integer_lif_graph(n: int = 4) -> PopulationGraph:
    """A native-integer population: no quantization anywhere."""
    return _normalized(
        nirx.NIRGraph(
            nodes={
                "input": nirx.Input(
                    input_type={"input": np.array([n])},
                    metadata={
                        "nirx.dtype": "int", "nirx.range": np.array([-8, 8])
                    },
                ),
                "pop": IntegerLIF(shape=(n,), leak_shift=1, v_th=4, v_reset=0),
                "output": nirx.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "pop"), ("pop", "output")],
        )
    )


def _two_block_graph(n: int = 3) -> PopulationGraph:
    """Two separate `Affine` blocks feeding one `LI` population's same port, which
    exercises per-block truncation order."""
    rng = np.random.default_rng(3)
    w1 = rng.normal(size=(n, n)) / np.sqrt(n)
    w2 = rng.normal(size=(n, n)) / np.sqrt(n)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "in1": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "in2": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "w1": nir.Affine(weight=w1, bias=np.zeros(n)),
                "w2": nir.Affine(weight=w2, bias=np.zeros(n)),
                "pop": nir.LI(
                    tau=np.full(n, 15.0), r=np.ones(n), v_leak=np.zeros(n),
                ),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[
                ("in1", "w1"), ("w1", "pop"),
                ("in2", "w2"), ("w2", "pop"),
                ("pop", "output"),
            ],
        )
    )


def _recurrent_two_population_graph(n1: int = 4, n2: int = 3) -> PopulationGraph:
    """`hidden -> recurrent -> hidden` (the `srnn` shape) feeding a second population in
    the same timestep, as in the `shd` fixture. Once the self-loop is retimed,
    dense-scan's zero padding gives the depth-0 columns a weight of `0`, and the
    interpreter must not read the source's not-yet-written buffer for them under
    `arch="cores"`.

    The delay is written explicitly (`nir.Delay`) rather than inserted by `normalize`,
    so no `pytest.warns` is needed.
    """
    rng = np.random.default_rng(5)
    w_in = rng.normal(size=(n1, n1)) / np.sqrt(n1)
    w_rec = rng.normal(size=(n1, n1)) / np.sqrt(n1)
    w_out = rng.normal(size=(n2, n1)) / np.sqrt(n1)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n1])}, metadata=_real_boundary()
                ),
                "w_in": nir.Affine(weight=w_in, bias=np.zeros(n1)),
                "hidden": nir.LIF(
                    tau=np.full(n1, 10.0), r=np.ones(n1), v_leak=np.zeros(n1),
                    v_threshold=np.ones(n1),
                ),
                "w_rec": nir.Linear(weight=w_rec),
                "d": nir.Delay(delay=np.full(n1, 1)),
                "w_out": nir.Affine(weight=w_out, bias=np.zeros(n2)),
                "readout": nir.LIF(
                    tau=np.full(n2, 10.0), r=np.ones(n2), v_leak=np.zeros(n2),
                    v_threshold=np.ones(n2),
                ),
                "output": nir.Output(output_type={"output": np.array([n2])}),
            },
            edges=[
                ("input", "w_in"), ("w_in", "hidden"),
                ("hidden", "w_rec"), ("w_rec", "d"), ("d", "hidden"),
                ("hidden", "w_out"), ("w_out", "readout"),
                ("readout", "output"),
            ],
            type_check=False,
        )
    )


_FIRES_FIRST_SELF_LOOP_PARAMS = {"tau": 2.0, "r": 1.0, "v_th": 0.5}


def _fires_first_self_loop_graph(n: int = 6, seed: int = 0) -> PopulationGraph:
    """`Input -> FiresFirstLIF -> Linear(weight) ->` back into `FiresFirstLIF`'s
    `input`: an undelayed self-loop through a feedthrough-free primitive. The gather
    must see this timestep's output, not last timestep's. The weight is not the identity,
    since identity feedback equals the spikes either way and could not tell the two
    apart.

    Built from `nircast.ir` because `FiresFirstLIF` is a corpus test primitive
    (`tests/corpus/primitives/fires_first_lif.py`), not a `nir.*` node."""
    rng = np.random.default_rng(seed)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    node = PrimitiveNode(
        name="lif", primitive=FiresFirstLIF.primitive,
        params=_FIRES_FIRST_SELF_LOOP_PARAMS, shape=(n,),
    )
    graph = NodeGraph(
        nodes=(
            IRInput(
                name="input", in_shape=(n,), out_shape=(n,),
                dtype=DType.REAL, range=(-2.0, 2.0),
            ),
            node,
            IRLinear(name="rec", in_shape=(n,), out_shape=(n,), weight=weight),
            IROutput(name="output", in_shape=(n,), out_shape=(n,)),
        ),
        edges=(
            IREdge("input", "output", "lif", "input"),
            IREdge("lif", "output", "rec", "input"),
            IREdge("rec", "output", "lif", "input"),
            IREdge("lif", "output", "output", "input"),
        ),
    )
    return normalize(graph)


class RangedCounter(nirx.NonSpikingPrimitive):
    """`test_int_domain.py`'s fixture: a declared-`range=` (no-leak) state whose output
    aliases the value the state commits."""

    v = nirx.State(dtype=int, init=0, range=(-10, 10))
    i = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.v = self.v + self.i
        self.output = self.v


def _ranged_counter_graph() -> PopulationGraph:
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1])},
                    metadata={
                        "nirx.dtype": "int",
                        "nirx.range": np.array([-1000, 1000]),
                    },
                ),
                "n1": RangedCounter(shape=(1,)),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )
    )


def _conv_lif_graph(
    in_shape: tuple[int, int, int] = (1, 4, 4), out_channels: int = 2,
) -> PopulationGraph:
    """`Input -> Conv2d -> LIF -> Output`, a single-stage spatial block. The threshold
    is low so `_run_both`'s random drive produces spikes; an all-zero output would
    make the comparison meaningless."""
    rng = np.random.default_rng(10)
    out_shape = (out_channels, *in_shape[1:])
    weight = rng.normal(size=(out_channels, in_shape[0], 3, 3)) * 0.8
    bias = rng.normal(size=(out_channels,)) * 0.1
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)}, metadata=_real_boundary()
                ),
                "conv": nir.Conv2d(
                    input_shape=in_shape[1:], weight=weight, bias=bias, stride=1,
                    padding=1, dilation=1, groups=1,
                ),
                "lif": nir.LIF(
                    tau=np.full(out_shape, 10.0), r=np.ones(out_shape),
                    v_leak=np.zeros(out_shape), v_threshold=np.full(out_shape, 0.05),
                ),
                "output": nir.Output(output_type={"output": np.array(out_shape)}),
            },
            edges=[("input", "conv"), ("conv", "lif"), ("lif", "output")],
        )
    )


def _conv1d_lif_graph(
    in_shape: tuple[int, int] = (1, 8), out_channels: int = 2,
) -> PopulationGraph:
    """`Input -> Conv1d -> LIF -> Output`, the 1-D sibling of `_conv_lif_graph`, with
    the same low threshold and 'same' padding (so boundary outputs have out-of-bounds
    taps)."""
    rng = np.random.default_rng(13)
    out_shape = (out_channels, in_shape[1])
    weight = rng.normal(size=(out_channels, in_shape[0], 3)) * 0.8
    bias = rng.normal(size=(out_channels,)) * 0.1
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)}, metadata=_real_boundary()
                ),
                "conv": nir.Conv1d(
                    input_shape=in_shape[1], weight=weight, bias=bias, stride=1,
                    padding=1, dilation=1, groups=1,
                ),
                "lif": nir.LIF(
                    tau=np.full(out_shape, 10.0), r=np.ones(out_shape),
                    v_leak=np.zeros(out_shape), v_threshold=np.full(out_shape, 0.05),
                ),
                "output": nir.Output(output_type={"output": np.array(out_shape)}),
            },
            edges=[("input", "conv"), ("conv", "lif"), ("lif", "output")],
        )
    )


def _pool_matrix_lif_graph(
    kernel: int = 2, average: bool = True, in_shape: tuple[int, int, int] = (2, 4, 4),
    out_n: int = 3,
) -> PopulationGraph:
    """`Input -> LIF -> {Avg,Sum}Pool2d -> Affine -> LIF -> Output`, the fused case in
    `nmnist`/`dvs_gesture`. ``kernel=3`` (a 3x3 pool over 6x6, `2K = 18`, not a power
    of two) exercises `lower.py::_round_div_by_k`'s reciprocal-multiply-and-shift
    fallback, which the corpus (`kernel=2`, `2K = 8`, an exact shift) never reaches."""
    rng = np.random.default_rng(11)
    spatial = in_shape[1]
    pooled = spatial // kernel
    pooled_shape = (in_shape[0], pooled, pooled)
    flat = int(np.prod(pooled_shape))
    lin_w = rng.normal(size=(out_n, flat)) * 0.8
    lin_b = rng.normal(size=(out_n,)) * 0.1
    pool_node = (
        nir.AvgPool2d(
            kernel_size=np.array([kernel, kernel]),
            stride=np.array([kernel, kernel]), padding=np.array([0, 0]),
        )
        if average
        else nir.SumPool2d(
            kernel_size=np.array([kernel, kernel]),
            stride=np.array([kernel, kernel]), padding=np.array([0, 0]),
        )
    )
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)}, metadata=_real_boundary()
                ),
                "lif1": nir.LIF(
                    tau=np.full(in_shape, 10.0), r=np.ones(in_shape),
                    v_leak=np.zeros(in_shape), v_threshold=np.full(in_shape, 0.05),
                ),
                "pool": pool_node,
                "flat": nir.Flatten(
                    input_type={"input": np.array(pooled_shape)}, start_dim=0,
                    end_dim=-1,
                ),
                "lin": nir.Affine(weight=lin_w, bias=lin_b),
                "lif2": nir.LIF(
                    tau=np.full(out_n, 10.0), r=np.ones(out_n),
                    v_leak=np.zeros(out_n), v_threshold=np.full(out_n, 0.05),
                ),
                "output": nir.Output(output_type={"output": np.array([out_n])}),
            },
            edges=[
                ("input", "lif1"), ("lif1", "pool"), ("pool", "flat"),
                ("flat", "lin"), ("lin", "lif2"), ("lif2", "output"),
            ],
        )
    )


def _pool_conv_lif_graph(in_shape: tuple[int, int, int] = (2, 6, 6)) -> PopulationGraph:
    """`Input -> LIF -> AvgPool2d -> Conv2d -> LIF -> Output`, `dvs_gesture`'s L1 shape:
    a `Pool2dStage` fused into a following `Conv2dStage`."""
    rng = np.random.default_rng(12)
    pooled_shape = (in_shape[0], in_shape[1] // 2, in_shape[2] // 2)
    out_channels = 2
    conv_out_shape = (out_channels, *pooled_shape[1:])
    weight = rng.normal(size=(out_channels, in_shape[0], 3, 3)) * 0.8
    bias = rng.normal(size=(out_channels,)) * 0.1
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)}, metadata=_real_boundary()
                ),
                "lif1": nir.LIF(
                    tau=np.full(in_shape, 10.0), r=np.ones(in_shape),
                    v_leak=np.zeros(in_shape), v_threshold=np.full(in_shape, 0.05),
                ),
                "pool": nir.AvgPool2d(
                    kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
                    padding=np.array([0, 0]),
                ),
                "conv": nir.Conv2d(
                    input_shape=pooled_shape[1:], weight=weight, bias=bias, stride=1,
                    padding=1, dilation=1, groups=1,
                ),
                "lif2": nir.LIF(
                    tau=np.full(conv_out_shape, 10.0), r=np.ones(conv_out_shape),
                    v_leak=np.zeros(conv_out_shape),
                    v_threshold=np.full(conv_out_shape, 0.05),
                ),
                "output": nir.Output(output_type={"output": np.array(conv_out_shape)}),
            },
            edges=[
                ("input", "lif1"), ("lif1", "pool"), ("pool", "conv"),
                ("conv", "lif2"), ("lif2", "output"),
            ],
        )
    )


# -- the differential driver ---------------------------------------------------------


def _run_both(
    graph: PopulationGraph,
    *,
    probes: tuple[str, ...] = (),
    T: int = 12,
    seed: int = 0,
    max_width: int = 32,
    int_inputs: bool = False,
    scalar: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, str]]:
    """Compile under both targets, drive with the same random inputs, and return each
    target's outputs/probes plus a `{user node name: internal population id}` map so a
    test can translate one `probes=` spec into the other target's probe key.

    ``scalar=False`` (the conv/pool fixtures) drops the `{"*": "scalar"}` override:
    the Python target's scalar codegen has no realization of structural nodes
    (`Conv1d`/`Conv2d`/`SumPool2d`/`AvgPool2d`)."""
    rng = np.random.default_rng(seed)
    input_arrays: dict[str, np.ndarray] = {}
    for boundary in graph.inputs():
        if int_inputs:
            input_arrays[boundary.name] = rng.integers(-4, 5, size=(T, boundary.n))
        else:
            input_arrays[boundary.name] = rng.uniform(-1.5, 1.5, size=(T, boundary.n))

    vcfg = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=max_width,
        probes=probes,
    )
    v_plan = v_lower(graph, vcfg)
    id_map = {name: pid for name, (pid, *_rest) in graph.identity_map().items()}
    v_probes = tuple(_v_key(spec, id_map) for spec in probes)
    v_out = v_run(v_plan, input_arrays, T=T, probe=v_probes)

    with tempfile.TemporaryDirectory() as tmp:
        net = nircast_compile(
            graph, target="python", domain="fixed", frac_bits=FRAC_BITS,
            max_width=max_width, probes=probes,
            strategy_overrides={"*": "scalar"} if scalar else {},
            out_dir=Path(tmp) / "build",
        )
        py_out = net.run(
            inputs={name: arr for name, arr in input_arrays.items()},
            reset=True, T=T, probe=list(probes),
        )
    return dict(py_out), dict(v_out), id_map


def _v_key(probes_spec: str, id_map: dict[str, str]) -> str:
    """`_resolve_probes`'s grammar (`targets/verilog/lower.py`): a bare node name means
    "output"; otherwise split at the last dot, since a population id contains dots
    (`nir.lif@L0`)."""
    if probes_spec in id_map or "." not in probes_spec:
        node, name = probes_spec, "output"
    else:
        node, _, name = probes_spec.rpartition(".")
    return f"{id_map[node]}.{name}"


# -- output-boundary bit-exactness ----------------------------------------------------


@pytest.mark.parametrize(
    "builder", [_lif_graph, _matrix_lif_graph, _delayed_lif_graph, _two_block_graph],
)
def test_output_matches_the_python_fixed_artifact_exactly(
    builder: Callable[[], PopulationGraph],
) -> None:
    graph = builder()
    py_out, v_out, _ = _run_both(graph, T=10)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])


def test_alif_output_matches_with_per_neuron_varying_threshold() -> None:
    graph = _alif_graph()
    py_out, v_out, _ = _run_both(graph, T=10)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])


def test_integer_lif_output_matches_with_no_quantization() -> None:
    graph = _integer_lif_graph()
    py_out, v_out, _ = _run_both(graph, T=10, int_inputs=True)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])


# -- state-variable bit-exactness, and the declared-range clip -------------------------


def test_lif_membrane_state_matches_at_every_timestep() -> None:
    graph = _lif_graph(n=3)
    py_out, v_out, id_map = _run_both(graph, probes=("lif.v",), T=10)
    np.testing.assert_array_equal(py_out["lif.v"], v_out[_v_key("lif.v", id_map)])


# -- convolution and pooling -----------------------------------------------------


def test_conv2d_output_matches_the_python_fixed_artifact_exactly() -> None:
    graph = _conv_lif_graph()
    py_out, v_out, _ = _run_both(graph, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"] != 0), (
        "the reference itself never spiked — this comparison would pass trivially "
        "on a wrong fan-in dispatch, exactly the false positive a small hand-built "
        "fixture once gave before the real nmnist check caught it"
    )


@pytest.mark.parametrize("average", [True, False])
def test_fused_pool_matrix_output_matches_the_python_fixed_artifact_exactly(
    average: bool,
) -> None:
    """`nmnist`'s L1 shape: a `Pool2dStage` fused into a `MatrixStage`."""
    graph = _pool_matrix_lif_graph(kernel=2, average=average)
    py_out, v_out, _ = _run_both(graph, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"] != 0)


def test_fused_pool_matrix_output_matches_with_a_non_power_of_two_kernel_area() -> None:
    """`kernel=3` (`2K = 18`) exercises `_round_div_by_k`'s
    reciprocal-multiply-and-shift fallback."""
    graph = _pool_matrix_lif_graph(
        kernel=3, average=True, in_shape=(2, 6, 6), out_n=3,
    )
    py_out, v_out, _ = _run_both(graph, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"] != 0)


def test_fused_pool_conv_output_matches_the_python_fixed_artifact_exactly() -> None:
    """`dvs_gesture`'s L1 shape: a `Pool2dStage` fused into a following
    `Conv2dStage`."""
    graph = _pool_conv_lif_graph()
    py_out, v_out, _ = _run_both(graph, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"] != 0)


def test_declared_range_state_saturates_and_output_sees_it() -> None:
    """Output and state both show the saturated value at every timestep, as
    `test_int_domain.py` checks for the Python target."""
    graph = _ranged_counter_graph()
    py_out, v_out, id_map = _run_both(
        graph, probes=("n1.v",), T=8, max_width=16, int_inputs=True,
    )
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    np.testing.assert_array_equal(py_out["n1.v"], v_out[_v_key("n1.v", id_map)])
    # The clip matters here: without it the counter would run past ±10 on a large push.
    assert np.max(np.abs(py_out["output"])) <= 10.0
