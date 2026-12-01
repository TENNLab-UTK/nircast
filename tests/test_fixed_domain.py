"""`domain='fixed'` under generic `fixed<w,f>`: constant quantization and boundary
units.

A real-valued population realizes under `domain='fixed'`, whether driven directly by a
boundary or through an `Affine`/`Linear`, for the affine-plus-multiply subset of ops
(`add`/`sub`/`neg`/`min`/`max`/`abs`/`clamp`/`select`/comparisons, plus `mul`,
truncated). Any other real-valued op (transcendentals, division, a real-to-int cast, a
stochastic draw) refuses by name; `test_int_domain.py` has those cases.

The oracle is hand-built, not `ir/eval.py`, which computes in exact `float64`/Python
arithmetic and knows nothing about scaling or truncation. `LI`'s forward-Euler update
(`nirx/semantics/nir.py`) is folded by hand into the sequence of quantize/truncate
operations the emitter should produce, and the two are compared bit-for-bit. The
matrix-fed oracle prepends the weight/bias quantization and truncating-shift-then-bias
sequence `lower.py`/`emit.py` should produce, feeding the result into the same `LI`
oracle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nir
import nirx
import numpy as np
import pytest
from nirx.primitives.dsl import NonSpikingPrimitive
from nirx.primitives.types import DType
from nirx.semantics import resolve

from nircast.diagnostics import NircastError, collect
from nircast.ir.populations import (
    AvgPool2dStage,
    Block,
    Boundary,
    Conv1dStage,
    Conv2dStage,
    PopulationGraph,
    SumPool2dStage,
)
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from tests.test_target_python import _compile, _pins

FRAC_BITS = 8
SCALE = 1 << FRAC_BITS


def _normalized(builder: nir.NIRGraph) -> PopulationGraph:
    with collect():
        return normalize(import_graph(builder))


def _quantize(value: float) -> int:
    return round(value * SCALE)


def _li_graph(n: int = 4) -> PopulationGraph:
    """`Input → LI → Output`, no matrix."""
    li = resolve("nir")["LI"]
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])},
                    metadata={
                        "nirx.dtype": "real", "nirx.range": np.array([-2.0, 2.0]),
                    },
                ),
                "n1": li(shape=(n,), tau=np.full(n, 10.0), r=np.ones(n),
                         v_leak=np.zeros(n)),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )
    )


def _oracle_li(inputs: np.ndarray) -> np.ndarray:
    """`LI`'s forward-Euler update, replayed in scaled-int64 arithmetic by hand.

    `self.v = self.v + (1/tau)*(v_leak - self.v + r*input)`, `self.output = self.v`.
    `k = 1/tau` folds to one compile-time literal; `r*input` and `k*inner` are the two
    real*real multiplies, each raw-product-then-`>>FRAC_BITS` with floor, as `emit.py`
    generates. `v_leak` is a folded zero literal, quantized by round-to-nearest like
    every other constant (a no-op here, but the same code path as a nonzero one).

    ``inputs`` is ``(T, N)`` real-valued; returns the int64 register trace ``(T, N)``
    the artifact should produce internally.
    """
    T, n = inputs.shape
    tau, r, v_leak = 10.0, 1.0, 0.0
    k_q = _quantize(1 / tau)
    r_q = _quantize(r)
    v_leak_q = _quantize(v_leak)

    v = np.zeros(n, dtype=np.int64)
    trace = np.zeros((T, n), dtype=np.int64)
    for t in range(T):
        x = np.rint(inputs[t] * SCALE).astype(np.int64)
        r_mul = (r_q * x) >> FRAC_BITS
        inner = v_leak_q - v + r_mul
        k_mul = (k_q * inner) >> FRAC_BITS
        v = v + k_mul
        trace[t] = v
    return trace


def _random_real_inputs(n: int, steps: int, batch: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-2.0, 2.0, size=(steps, n, batch))


# -- matches a hand-built fixed-point oracle, exactly -------------------------------


@pytest.mark.parametrize("strategy", ["array", "scalar"])
def test_matches_the_hand_built_fixed_point_oracle(
    tmp_path: Path, strategy: str
) -> None:
    graph = _li_graph(n=4)
    sim = _compile(
        graph, tmp_path / strategy, domain="fixed",
        strategy_overrides={"*": strategy},
    )
    inputs = _random_real_inputs(4, 40, 1, seed=0)
    sim.reset()
    got = np.zeros((40, 4), dtype=np.int64)
    for t in range(40):
        out = sim.step({"input": inputs[t]})
        got[t] = np.rint(out["output"][:, 0] * SCALE).astype(np.int64)

    expected = _oracle_li(inputs[:, :, 0])
    np.testing.assert_array_equal(got, expected)


def test_array_and_scalar_agree_under_generic_fixed(tmp_path: Path) -> None:
    graph = _li_graph(n=4)
    sim_array = _compile(graph, tmp_path / "array", domain="fixed",
                          strategy_overrides={"*": "array"})
    sim_scalar = _compile(graph, tmp_path / "scalar", domain="fixed",
                           strategy_overrides={"*": "scalar"})

    inputs = _random_real_inputs(4, 40, 1, seed=1)
    out_array = sim_array.run({"input": inputs}, reset=True)
    out_scalar = sim_scalar.run({"input": inputs}, reset=True)
    np.testing.assert_array_equal(out_array["output"], out_scalar["output"])


def test_agrees_across_batch_sizes(tmp_path: Path) -> None:
    """B=1 and every column of B=4 fed the same stream agree exactly.

    This is the only test of the boundary quantize/dequantize wrapping at B>1.
    """
    graph = _li_graph(n=4)
    single = _compile(graph, tmp_path / "b1", domain="fixed", batch=1)
    batched = _compile(graph, tmp_path / "b4", domain="fixed", batch=4)

    stream = _random_real_inputs(4, 30, 1, seed=2)
    wide = np.repeat(stream, 4, axis=2)
    out_single = single.run({"input": stream}, reset=True)
    out_batched = batched.run({"input": wide}, reset=True)
    for column in range(4):
        np.testing.assert_array_equal(
            out_single["output"][:, :, 0], out_batched["output"][:, :, column]
        )


class Multiplied(NonSpikingPrimitive):
    """`v * i`: a real*real multiply where neither operand is a compile-time constant.

    `LI`'s `k*inner`/`r*input` have one constant operand; nothing else in this file
    multiplies two runtime values.
    """

    v = nirx.State(init=0.5, range=(-1.0, 1.0))
    i = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.clamp(self.v * self.i, -1.0, 1.0)
        self.output = self.v


def _multiplied_graph(n: int = 1) -> PopulationGraph:
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])},
                    metadata={
                        "nirx.dtype": "real", "nirx.range": np.array([-1.0, 1.0]),
                    },
                ),
                "n1": Multiplied(shape=(n,)),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )
    )


def test_a_state_times_input_multiply_matches_the_oracle(tmp_path: Path) -> None:
    graph = _multiplied_graph(n=1)
    sim = _compile(graph, tmp_path, domain="fixed")
    inputs = _random_real_inputs(1, 20, 1, seed=3) * 0.5  # stay inside [-1, 1] robustly

    v = _quantize(0.5)
    expected = np.zeros(20, dtype=np.int64)
    got = np.zeros(20, dtype=np.int64)
    sim.reset()
    for t in range(20):
        x = round(float(inputs[t, 0, 0]) * SCALE)
        raw = (v * x) >> FRAC_BITS
        v = max(min(raw, _quantize(1.0)), _quantize(-1.0))
        expected[t] = v
        out = sim.step({"input": inputs[t]})
        got[t] = round(float(out["output"][0, 0]) * SCALE)

    np.testing.assert_array_equal(got, expected)


def test_boundary_stays_float64_regardless_of_domain(tmp_path: Path) -> None:
    """step()/run() accept and return real values, never the raw scaled int64.

    The artifact quantizes and dequantizes at the boundary.
    """
    graph = _li_graph(n=1)
    sim = _compile(graph, tmp_path, domain="fixed")
    out = sim.step({"input": [0.5]})
    assert out["output"].dtype == np.float64
    # The register is the scaled int64 the Python target realizes it as.
    assert sim._s_p0_v.dtype == np.int64


# -- connection-matrix weight quantization -------------------------------------------
#
# `lower.py::_weights` quantizes a `MatrixStage`'s `data`/`bias` by round-to-nearest,
# like any other folded constant. The matvec accumulates at scale `2f` (weight scale `f`
# times source scale `f` per term); `emit.py::_matvec` truncates the sum back to scale
# `f` with one `>>f`; the bias, quantized to scale `f`, adds after that shift.

WEIGHT = np.array([
    [0.5, -0.25, 1.0],
    [-1.0, 0.75, 0.0],
    [0.25, 0.25, -0.5],
])
BIAS = np.array([0.1, -0.2, 0.0])


def _matrix_li_graph(n: int = 3) -> PopulationGraph:
    """`Input -> Affine(WEIGHT, BIAS) -> LI -> Output`.

    `WEIGHT` is dense and off-diagonal, so every output element mixes more than one
    input and the accumulator sums more than one term.
    """
    assert n == WEIGHT.shape[0]
    li = resolve("nir")["LI"]
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])},
                    metadata={
                        "nirx.dtype": "real", "nirx.range": np.array([-2.0, 2.0]),
                    },
                ),
                "w": nir.Affine(weight=WEIGHT, bias=BIAS),
                "n1": li(shape=(n,), tau=np.full(n, 10.0), r=np.ones(n),
                         v_leak=np.zeros(n)),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "w"), ("w", "n1"), ("n1", "output")],
        )
    )


def _oracle_matrix_li(inputs: np.ndarray) -> np.ndarray:
    """The matrix's quantize/matvec/truncate/bias sequence, feeding `_oracle_li`'s
    recurrence.

    The matrix output is this population's input, already at scale `f`, so it replaces
    the quantized boundary value. ``inputs`` is ``(T, n)`` real-valued boundary values;
    returns the int64 register trace ``(T, n)`` the artifact should produce internally.
    """
    T, n = inputs.shape
    tau, r, v_leak = 10.0, 1.0, 0.0
    k_q = _quantize(1 / tau)
    r_q = _quantize(r)
    v_leak_q = _quantize(v_leak)
    weight_q = np.rint(WEIGHT * SCALE).astype(np.int64)
    bias_q = np.rint(BIAS * SCALE).astype(np.int64)

    v = np.zeros(n, dtype=np.int64)
    trace = np.zeros((T, n), dtype=np.int64)
    for t in range(T):
        x = np.rint(inputs[t] * SCALE).astype(np.int64)
        raw = weight_q @ x
        matvec_out = (raw >> FRAC_BITS) + bias_q
        r_mul = (r_q * matvec_out) >> FRAC_BITS
        inner = v_leak_q - v + r_mul
        k_mul = (k_q * inner) >> FRAC_BITS
        v = v + k_mul
        trace[t] = v
    return trace


@pytest.mark.parametrize("strategy", ["sparse", "dense", "scalar"])
def test_matrix_fed_matches_the_hand_built_fixed_point_oracle(
    tmp_path: Path, strategy: str
) -> None:
    graph = _matrix_li_graph(n=3)
    sim = _compile(
        graph, tmp_path / strategy, domain="fixed",
        strategy_overrides=_pins(graph, strategy),
    )
    inputs = _random_real_inputs(3, 40, 1, seed=4)
    sim.reset()
    got = np.zeros((40, 3), dtype=np.int64)
    for t in range(40):
        out = sim.step({"input": inputs[t]})
        got[t] = np.rint(out["output"][:, 0] * SCALE).astype(np.int64)

    expected = _oracle_matrix_li(inputs[:, :, 0])
    np.testing.assert_array_equal(got, expected)


def test_matrix_fed_agrees_across_batch_sizes(tmp_path: Path) -> None:
    """Matrix-fed: B=1 and every column of B=4 fed the same stream agree exactly."""
    graph = _matrix_li_graph(n=3)
    single = _compile(graph, tmp_path / "b1", domain="fixed", batch=1)
    batched = _compile(graph, tmp_path / "b4", domain="fixed", batch=4)

    stream = _random_real_inputs(3, 30, 1, seed=5)
    wide = np.repeat(stream, 4, axis=2)
    out_single = single.run({"input": stream}, reset=True)
    out_batched = batched.run({"input": wide}, reset=True)
    for column in range(4):
        np.testing.assert_array_equal(
            out_single["output"][:, :, 0], out_batched["output"][:, :, column]
        )


class Passthrough(NonSpikingPrimitive):
    """A real-valued no-op body.

    The only width hazard reaching this population is its input port, which isolates the
    connection-matrix accumulator check (`analysis/ranges.py::_check_matrix_widths`)
    from every other `max-width-exceeded` source (a state's bound, a primitive-body
    multiply).
    """

    x = nirx.InputPort()

    def step(self) -> None:
        self.output = self.x


def test_matrix_accumulator_width_is_checked_against_max_width(
    tmp_path: Path,
) -> None:
    """A matrix row's accumulated dot product (pre-truncation, scale `2f`) is
    width-checked.

    `_check_multiply_widths` only walks a primitive body's `mul` nodes, and
    `Passthrough` has none. A dense, off-diagonal weight row over a wide boundary needs
    more than the 20 bits allowed here once `2 * frac_bits` (16, at the default
    `--frac-bits 8`) is added, so only the matrix check can fire.
    """
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([2])},
                    metadata={
                        "nirx.dtype": "real",
                        "nirx.range": np.array([-100.0, 100.0]),
                    },
                ),
                "w": nir.Affine(
                    weight=np.array([[3.0, 2.0], [1.0, 3.0]]), bias=np.zeros(2),
                ),
                "n1": Passthrough(shape=(2,)),
                "output": nir.Output(output_type={"output": np.array([2])}),
            },
            edges=[("input", "w"), ("w", "n1"), ("n1", "output")],
        )
    )
    with pytest.raises(NircastError) as caught:
        _compile(graph, tmp_path, domain="fixed", max_width=20)
    assert caught.value.code == "max-width-exceeded"
    assert "connection matrix" in str(caught.value)


def test_matrix_accumulator_width_is_silent_when_it_fits(tmp_path: Path) -> None:
    graph = _matrix_li_graph(n=3)
    _compile(graph, tmp_path, domain="fixed")  # default --max-width 32; must not raise


# -- the safe-op-set refusal ---------------------------------------------------------


class RealSigmoidNeuron(NonSpikingPrimitive):
    """Applies `sigmoid` to a runtime real value.

    That is outside the affine-plus-multiply subset, so it must refuse by name rather
    than be mis-lowered as if it were affine.
    """

    v = nirx.State(init=0.0)
    i = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.sigmoid(self.v + self.i)
        self.output = self.v


def test_a_non_affine_real_op_is_refused_by_name(tmp_path: Path) -> None:
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1])},
                    metadata={
                        "nirx.dtype": "real", "nirx.range": np.array([-1.0, 1.0]),
                    },
                ),
                "n1": RealSigmoidNeuron(shape=(1,)),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )
    )
    with pytest.raises(NircastError) as caught:
        _compile(graph, tmp_path, domain="fixed")
    assert caught.value.code == "unsupported-option"
    assert "sigmoid" in str(caught.value)
    assert "RealSigmoidNeuron" in str(caught.value)


# -- structural nodes ---------------------------------------------------------
#
# The same generic fixed<w,f> realization for
# `Conv1dStage`/`Conv2dStage`/`SumPool2dStage`/`AvgPool2dStage`. A convolution's
# weight/bias quantize like a matrix's (`_weights`, shared via
# `targets/python/lower.py::_conv_kernel`); its GEMM accumulates at scale `2f` and
# truncates back to `f` with one shift before the bias add (`emit.py::_conv`).
# `SumPool2dStage` needs no truncation: a sum of scale-`f` terms is exact in `int64`.
# `AvgPool2dStage` divides the pooled sum by the kernel area, a runtime integer division
# unrelated to `frac_bits`, realized as round-to-nearest-ties-away-from-zero
# (`emit.py::_pool`).
#
# Every fixture below is a bare boundary-to-boundary `PopulationGraph`
# (`_spatial_graph`), which isolates a spatial stage's quantization from a population's.
# Fixtures are built directly rather than through `import_graph`.


def _spatial_graph(
    stage: Conv1dStage | Conv2dStage | SumPool2dStage | AvgPool2dStage,
    in_shape: tuple[int, ...],
    *,
    lo: float,
    hi: float,
) -> PopulationGraph:
    """One spatial stage, boundary to boundary.

    The `float64` sibling in `tests/test_target_python.py` leaves boundaries undeclared;
    here the input boundary must declare `Boundary.dtype`/`.range`, or `domain='fixed'`
    range inference refuses it before quantization is reached.
    """
    n_in = int(np.prod(in_shape))
    n_out = int(np.prod(stage.out_shape))
    boundaries = (
        Boundary(
            name="in", kind="input", shape=in_shape, dtype=DType.REAL, range=(lo, hi)
        ),
        Boundary(
            name="out", kind="output", shape=stage.out_shape, dtype=None, range=None
        ),
    )
    blocks = (Block("in", "output", "out", "input", (stage,), n_in, n_out),)
    return PopulationGraph((), boundaries, blocks)


def _check_spatial(
    name: str,
    stage: Conv1dStage | Conv2dStage | SumPool2dStage | AvgPool2dStage,
    in_shape: tuple[int, ...],
    oracle: Any,
    tmp_path: Path,
    *,
    lo: float = -2.0,
    hi: float = 2.0,
    steps: int = 12,
    seed: int = 0,
) -> None:
    graph = _spatial_graph(stage, in_shape, lo=lo, hi=hi)
    network = _compile(
        graph, tmp_path, domain="fixed", strategy_overrides={"*": "array"}
    )
    n_in = int(np.prod(in_shape))
    n_out = int(np.prod(stage.out_shape))
    inputs = np.random.default_rng(seed).uniform(lo, hi, size=(steps, n_in))

    got = np.zeros((steps, n_out), dtype=np.int64)
    network.reset()
    for t in range(steps):
        out = network.step({"in": inputs[t]})
        got[t] = np.rint(out["out"][:, 0] * SCALE).astype(np.int64)
    expected = oracle(inputs)
    np.testing.assert_array_equal(got, expected, err_msg=name)


def _check_spatial_batch_four(
    stage: Conv1dStage | Conv2dStage | SumPool2dStage | AvgPool2dStage,
    in_shape: tuple[int, ...],
    tmp_path: Path,
    *,
    lo: float = -2.0,
    hi: float = 2.0,
    steps: int = 8,
    seed: int = 1,
) -> None:
    """B=1 and every column of B=4 fed the same stream agree exactly, for a spatial
    stage.

    Checked against the artifact itself (batch 1 vs. batch 4) rather than a second
    oracle run.
    """
    graph = _spatial_graph(stage, in_shape, lo=lo, hi=hi)
    single = _compile(
        graph, tmp_path / "b1", domain="fixed", batch=1,
        strategy_overrides={"*": "array"},
    )
    batched = _compile(
        graph, tmp_path / "b4", domain="fixed", batch=4,
        strategy_overrides={"*": "array"},
    )
    n_in = int(np.prod(in_shape))
    stream = np.random.default_rng(seed).uniform(lo, hi, size=(steps, n_in, 1))
    wide = np.repeat(stream, 4, axis=2)
    out_single = single.run({"in": stream}, reset=True)
    out_batched = batched.run({"in": wide}, reset=True)
    for column in range(4):
        np.testing.assert_array_equal(
            out_single["out"][:, :, 0], out_batched["out"][:, :, column]
        )


def _oracle_conv1d(stage: Conv1dStage, inputs: np.ndarray) -> np.ndarray:
    """`ir/eval.py::_conv1d`'s loop, replayed in scaled-int64 arithmetic.

    The weight/bias quantize by round-to-nearest, the accumulation happens at scale `2f`
    (quantized weight times quantized source), and one `>> FRAC_BITS` truncates it back
    to `f` before the `f`-scaled bias adds in: the sequence
    `_conv_kernel`/`emit.py::_conv` should produce.
    """
    channels_in, length_in = stage.in_shape
    channels_out, length_out = stage.out_shape
    taps = stage.weight.shape[2]
    (stride,) = stage.stride
    ((pad_lo, _pad_hi),) = stage.padding
    (dilation,) = stage.dilation
    per_group_in = channels_in // stage.groups
    per_group_out = channels_out // stage.groups
    weight_q = np.rint(stage.weight * SCALE).astype(np.int64)
    bias_q = (
        None if stage.bias is None else np.rint(stage.bias * SCALE).astype(np.int64)
    )

    T = inputs.shape[0]
    trace = np.zeros((T, channels_out * length_out), dtype=np.int64)
    for t in range(T):
        x = np.rint(inputs[t] * SCALE).astype(np.int64)
        out = np.zeros(channels_out * length_out, dtype=np.int64)
        for channel in range(channels_out):
            first = (channel // per_group_out) * per_group_in
            bias_v = 0 if bias_q is None else int(bias_q[channel])
            for position in range(length_out):
                total = 0
                for offset in range(per_group_in):
                    base = (first + offset) * length_in
                    for tap in range(taps):
                        source = position * stride - pad_lo + tap * dilation
                        if 0 <= source < length_in:
                            total += int(weight_q[channel, offset, tap]) * int(
                                x[base + source]
                            )
                out[channel * length_out + position] = (total >> FRAC_BITS) + bias_v
        trace[t] = out
    return trace


def test_conv1d_matches_the_hand_built_oracle(tmp_path: Path) -> None:
    """No corpus network reaches `Conv1dStage` (`scnn` is 2-D throughout)."""
    rng = np.random.default_rng(11)
    channels_in, channels_out, taps = 3, 2, 3
    weight = rng.normal(scale=0.5, size=(channels_out, channels_in, taps))
    bias = rng.normal(scale=0.1, size=channels_out)
    stage = Conv1dStage(
        in_shape=(channels_in, 10), out_shape=(channels_out, 10), weight=weight,
        bias=bias, stride=(1,), padding=((1, 1),), dilation=(1,), groups=1,
    )
    oracle = lambda inputs: _oracle_conv1d(stage, inputs)  # noqa: E731
    _check_spatial("conv1d", stage, (channels_in, 10), oracle, tmp_path)


def _oracle_conv2d(stage: Conv2dStage, inputs: np.ndarray) -> np.ndarray:
    """`ir/eval.py::_conv2d`'s loop, replayed in scaled-int64 arithmetic (see
    `_oracle_conv1d`).
    """
    channels_in, height_in, width_in = stage.in_shape
    channels_out, height_out, width_out = stage.out_shape
    kernel_h, kernel_w = stage.weight.shape[2], stage.weight.shape[3]
    stride_h, stride_w = stage.stride
    (pad_h, _pad_h_hi), (pad_w, _pad_w_hi) = stage.padding
    dilation_h, dilation_w = stage.dilation
    per_group_in = channels_in // stage.groups
    per_group_out = channels_out // stage.groups
    plane_in, plane_out = height_in * width_in, height_out * width_out
    weight_q = np.rint(stage.weight * SCALE).astype(np.int64)
    bias_q = (
        None if stage.bias is None else np.rint(stage.bias * SCALE).astype(np.int64)
    )

    T = inputs.shape[0]
    trace = np.zeros((T, channels_out * plane_out), dtype=np.int64)
    for t in range(T):
        x = np.rint(inputs[t] * SCALE).astype(np.int64)
        out = np.zeros(channels_out * plane_out, dtype=np.int64)
        for channel in range(channels_out):
            first = (channel // per_group_out) * per_group_in
            bias_v = 0 if bias_q is None else int(bias_q[channel])
            for row in range(height_out):
                for column in range(width_out):
                    total = 0
                    for offset in range(per_group_in):
                        base = (first + offset) * plane_in
                        for tap_row in range(kernel_h):
                            source_row = row * stride_h - pad_h + tap_row * dilation_h
                            if not 0 <= source_row < height_in:
                                continue
                            for tap_column in range(kernel_w):
                                source_column = (
                                    column * stride_w
                                    - pad_w
                                    + tap_column * dilation_w
                                )
                                if not 0 <= source_column < width_in:
                                    continue
                                total += int(
                                    weight_q[channel, offset, tap_row, tap_column]
                                ) * int(x[base + source_row * width_in + source_column])
                    out[channel * plane_out + row * width_out + column] = (
                        total >> FRAC_BITS
                    ) + bias_v
        trace[t] = out
    return trace


def test_conv2d_matches_the_hand_built_oracle(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    weight = rng.normal(scale=0.5, size=(2, 2, 3, 3))
    bias = rng.normal(scale=0.1, size=2)
    stage = Conv2dStage(
        in_shape=(2, 6, 6), out_shape=(2, 6, 6), weight=weight, bias=bias,
        stride=(1, 1), padding=((1, 1), (1, 1)), dilation=(1, 1), groups=1,
    )
    oracle = lambda inputs: _oracle_conv2d(stage, inputs)  # noqa: E731
    _check_spatial("conv2d", stage, (2, 6, 6), oracle, tmp_path)


def test_conv2d_matches_the_hand_built_oracle_at_batch_four(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    weight = rng.normal(scale=0.5, size=(2, 2, 3, 3))
    bias = rng.normal(scale=0.1, size=2)
    stage = Conv2dStage(
        in_shape=(2, 6, 6), out_shape=(2, 6, 6), weight=weight, bias=bias,
        stride=(1, 1), padding=((1, 1), (1, 1)), dilation=(1, 1), groups=1,
    )
    _check_spatial_batch_four(stage, (2, 6, 6), tmp_path)


def test_grouped_conv2d_matches_the_hand_built_oracle(tmp_path: Path) -> None:
    """`groups > 1` (fully depthwise: `groups == channels_in == channels_out`), at the
    `Stage`/target-lowering layer directly.
    """
    rng = np.random.default_rng(14)
    channels, groups, taps = 4, 4, 3
    weight = rng.normal(scale=0.5, size=(channels, channels // groups, taps, taps))
    bias = rng.normal(scale=0.1, size=channels)
    stage = Conv2dStage(
        in_shape=(channels, 5, 5), out_shape=(channels, 5, 5), weight=weight,
        bias=bias, stride=(1, 1), padding=((1, 1), (1, 1)), dilation=(1, 1),
        groups=groups,
    )
    oracle = lambda inputs: _oracle_conv2d(stage, inputs)  # noqa: E731
    _check_spatial("grouped_conv2d", stage, (channels, 5, 5), oracle, tmp_path)


def test_asymmetric_same_padding_conv2d_matches_the_hand_built_oracle(
    tmp_path: Path,
) -> None:
    """Truncation composes with asymmetric padding under generic `fixed<w,f>`.

    Padding does not interact with quantization; this is cheap insurance that the two
    compose.
    """
    rng = np.random.default_rng(15)
    weight = rng.normal(scale=0.5, size=(2, 2, 4, 4))  # even kernel -> pad (1, 2)
    bias = rng.normal(scale=0.1, size=2)
    stage = Conv2dStage(
        in_shape=(2, 6, 6), out_shape=(2, 6, 6), weight=weight, bias=bias,
        stride=(1, 1), padding=((1, 2), (1, 2)), dilation=(1, 1), groups=1,
    )
    oracle = lambda inputs: _oracle_conv2d(stage, inputs)  # noqa: E731
    _check_spatial("asymmetric_same_fixed", stage, (2, 6, 6), oracle, tmp_path)


def _oracle_sumpool2d(stage: SumPool2dStage, inputs: np.ndarray) -> np.ndarray:
    """`ir/eval.py::_pool2d`'s summing half: no weight, no bias, no truncating shift.

    Every term is already at scale `f`, so a plain `int64` sum is exact.
    """
    channels, height_in, width_in = stage.in_shape
    _, height_out, width_out = stage.out_shape
    kernel_h, kernel_w = stage.kernel_size
    stride_h, stride_w = stage.stride
    (pad_h, _pad_h_hi), (pad_w, _pad_w_hi) = stage.padding
    plane_in, plane_out = height_in * width_in, height_out * width_out

    T = inputs.shape[0]
    trace = np.zeros((T, channels * plane_out), dtype=np.int64)
    for t in range(T):
        x = np.rint(inputs[t] * SCALE).astype(np.int64)
        out = np.zeros(channels * plane_out, dtype=np.int64)
        for channel in range(channels):
            base = channel * plane_in
            for row in range(height_out):
                for column in range(width_out):
                    total = 0
                    for tap_row in range(kernel_h):
                        source_row = row * stride_h - pad_h + tap_row
                        if not 0 <= source_row < height_in:
                            continue
                        for tap_column in range(kernel_w):
                            source_column = column * stride_w - pad_w + tap_column
                            if not 0 <= source_column < width_in:
                                continue
                            total += int(
                                x[base + source_row * width_in + source_column]
                            )
                    out[channel * plane_out + row * width_out + column] = total
        trace[t] = out
    return trace


def test_sumpool2d_matches_the_hand_built_oracle(tmp_path: Path) -> None:
    stage = SumPool2dStage(
        in_shape=(2, 4, 4), out_shape=(2, 2, 2), kernel_size=(2, 2), stride=(2, 2),
        padding=((0, 0), (0, 0)),
    )
    oracle = lambda inputs: _oracle_sumpool2d(stage, inputs)  # noqa: E731
    _check_spatial("sumpool2d", stage, (2, 4, 4), oracle, tmp_path)


def _round_half_away_from_zero(total: int, divisor: int) -> int:
    """Round-to-nearest, ties away from zero: ``sign(S) * ((|S|*2 + K) // (2*K))``.

    A plain rounded integer divide rather than a reciprocal-multiply-and-shift trick,
    which would be harder to verify. `emit.py::_pool`'s
    `sign`/`abs`/`*2`/`+K`/`//2K`/`*sign` sequence is this formula, one `out=` numpy
    call per step.
    """
    if total == 0:
        return 0
    sign = 1 if total > 0 else -1
    return sign * ((abs(total) * 2 + divisor) // (2 * divisor))


def _oracle_avgpool2d(stage: AvgPool2dStage, inputs: np.ndarray) -> np.ndarray:
    """`_oracle_sumpool2d`'s raw sum, then one rounded integer division by the kernel
    area.

    The divisor is a plain integer count, unrelated to `FRAC_BITS`: it divides a
    scale-`f` sum rather than correcting a multiply's doubled scale.
    """
    divisor = int(np.prod(stage.kernel_size))
    raw = _oracle_sumpool2d(
        SumPool2dStage(
            in_shape=stage.in_shape, out_shape=stage.out_shape,
            kernel_size=stage.kernel_size, stride=stage.stride, padding=stage.padding,
        ),
        inputs,
    )
    rounder = np.vectorize(lambda s: _round_half_away_from_zero(int(s), divisor))
    result: np.ndarray = rounder(raw).astype(np.int64)
    return result


def test_avgpool2d_matches_the_hand_built_oracle(tmp_path: Path) -> None:
    """Kernel area 9 (a 3x3 window) does not divide most sums evenly, so the rounding is
    exercised, which a power-of-two kernel would let slip by.
    """
    stage = AvgPool2dStage(
        in_shape=(2, 5, 5), out_shape=(2, 3, 3), kernel_size=(3, 3), stride=(1, 1),
        padding=((0, 0), (0, 0)),
    )
    oracle = lambda inputs: _oracle_avgpool2d(stage, inputs)  # noqa: E731
    _check_spatial("avgpool2d", stage, (2, 5, 5), oracle, tmp_path, steps=20)


def test_avgpool2d_matches_the_hand_built_oracle_at_batch_four(tmp_path: Path) -> None:
    stage = AvgPool2dStage(
        in_shape=(2, 5, 5), out_shape=(2, 3, 3), kernel_size=(3, 3), stride=(1, 1),
        padding=((0, 0), (0, 0)),
    )
    _check_spatial_batch_four(stage, (2, 5, 5), tmp_path, steps=10)


# -- the accumulator width check, extended to conv/pool -------------------------------


#: `analysis/ranges.py::_is_generic_fixed_destination` decides which blocks get the
#: accumulator check, so a block feeding an output boundary directly (the bare
#: `_spatial_graph` shape) is checked too; see
#: `test_conv_accumulator_width_is_checked_when_it_feeds_an_output_boundary_directly`.
#: The two fixtures below route through a `Passthrough` population like every other
#: width-check fixture here, so they exercise the accumulator formula itself.


def test_conv_accumulator_width_is_checked_against_max_width(tmp_path: Path) -> None:
    """A convolution's accumulator is width-checked like a `MatrixStage` row.

    A dense weight over a wide boundary needs more than the 20 bits allowed here once
    `2 * frac_bits` is added.
    """
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([2, 2])},
                    metadata={
                        "nirx.dtype": "real",
                        "nirx.range": np.array([-100.0, 100.0]),
                    },
                ),
                "conv": nir.Conv1d(
                    input_shape=2, weight=np.full((1, 2, 2), 3.0), bias=np.zeros(1),
                    stride=1, padding=0, dilation=1, groups=1,
                ),
                "n1": Passthrough(shape=(1, 1)),
                "output": nir.Output(output_type={"output": np.array([1, 1])}),
            },
            edges=[("input", "conv"), ("conv", "n1"), ("n1", "output")],
        )
    )
    with pytest.raises(NircastError) as caught:
        _compile(graph, tmp_path, domain="fixed", max_width=20)
    assert caught.value.code == "max-width-exceeded"
    assert "convolution" in str(caught.value)


def test_conv_accumulator_width_is_silent_when_it_fits(tmp_path: Path) -> None:
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([2, 2])},
                    metadata={
                        "nirx.dtype": "real",
                        "nirx.range": np.array([-100.0, 100.0]),
                    },
                ),
                "conv": nir.Conv1d(
                    input_shape=2, weight=np.full((1, 2, 2), 3.0), bias=np.zeros(1),
                    stride=1, padding=0, dilation=1, groups=1,
                ),
                "n1": Passthrough(shape=(1, 1)),
                "output": nir.Output(output_type={"output": np.array([1, 1])}),
            },
            edges=[("input", "conv"), ("conv", "n1"), ("n1", "output")],
        )
    )
    _compile(graph, tmp_path, domain="fixed")  # default --max-width 32; must not raise


def test_conv_accumulator_width_is_checked_when_it_feeds_an_output_boundary_directly(
    tmp_path: Path,
) -> None:
    """The conv accumulator is checked when it feeds an output boundary directly.

    The same accumulator as `test_conv_accumulator_width_is_checked_against_max_width`,
    with no population in between (`analysis/ranges.py::_is_generic_fixed_destination`).
    """
    weight = np.full((1, 2, 2), 3.0)
    stage = Conv1dStage(
        in_shape=(2, 2), out_shape=(1, 1), weight=weight, bias=None, stride=(1,),
        padding=((0, 0),), dilation=(1,), groups=1,
    )
    graph = _spatial_graph(stage, (2, 2), lo=-100.0, hi=100.0)
    with pytest.raises(NircastError) as caught:
        _compile(graph, tmp_path, domain="fixed", max_width=20)
    assert caught.value.code == "max-width-exceeded"
    assert "convolution" in str(caught.value)


def test_pool_accumulator_width_is_checked_against_max_width(tmp_path: Path) -> None:
    """A wide pool window's raw pre-division sum is width-checked.

    `SumPool2dStage`/`AvgPool2dStage` have no weight to double the scale, but a wide
    window still needs more integer bits than a tight `--max-width` allows for the raw
    sum (`_spatial_matrix(..., raw_sum=True)`). The averaged bound range inference
    reports is `kernel_area` times smaller and would not trip this.
    """
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1, 6, 6])},
                    metadata={
                        "nirx.dtype": "real",
                        "nirx.range": np.array([-100.0, 100.0]),
                    },
                ),
                "pool": nir.AvgPool2d(
                    kernel_size=np.array([6, 6]), stride=np.array([6, 6]),
                    padding=np.array([0, 0]),
                ),
                "n1": Passthrough(shape=(1, 1, 1)),
                "output": nir.Output(output_type={"output": np.array([1, 1, 1])}),
            },
            edges=[("input", "pool"), ("pool", "n1"), ("n1", "output")],
        )
    )
    with pytest.raises(NircastError) as caught:
        _compile(graph, tmp_path, domain="fixed", max_width=15)
    assert caught.value.code == "max-width-exceeded"
    assert "pooling" in str(caught.value)


def test_pool_accumulator_width_is_silent_when_it_fits(tmp_path: Path) -> None:
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1, 6, 6])},
                    metadata={
                        "nirx.dtype": "real",
                        "nirx.range": np.array([-100.0, 100.0]),
                    },
                ),
                "pool": nir.AvgPool2d(
                    kernel_size=np.array([6, 6]), stride=np.array([6, 6]),
                    padding=np.array([0, 0]),
                ),
                "n1": Passthrough(shape=(1, 1, 1)),
                "output": nir.Output(output_type={"output": np.array([1, 1, 1])}),
            },
            edges=[("input", "pool"), ("pool", "n1"), ("n1", "output")],
        )
    )
    _compile(graph, tmp_path, domain="fixed")  # default --max-width 32; must not raise


def test_spatial_accumulator_width_check_is_silent_under_float64(
    tmp_path: Path,
) -> None:
    """Gated on `needs_width` like every other width check: a `float64` build has no
    word length, so an enormous convolution accumulator must not raise.
    """
    weight = np.full((1, 2, 2), 3.0)
    stage = Conv1dStage(
        in_shape=(2, 2), out_shape=(1, 1), weight=weight, bias=None, stride=(1,),
        padding=((0, 0),), dilation=(1,), groups=1,
    )
    from tests.test_target_python import _spatial_graph as _spatial_graph_float64

    graph = _spatial_graph_float64(stage, (2, 2))
    _compile(graph, tmp_path)  # domain='float64' by default; must not raise
