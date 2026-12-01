"""The `VerilogPlan` schema and spatial-mode lowering.

No toolchain needed: the plan must be printable, diffable, and assertable with no
execution, so these tests assert structure (fan-in terms, history depth/width,
per-neuron widths, capability refusals, JSON stability), not simulated values.

Every fixture declares `nirx.dtype`/`nirx.range` metadata on its boundaries, which the
`tests/corpus/networks/` builders mostly do not (they are `float64`-domain fixtures).
"""

from __future__ import annotations

import nir
import nirx
import numpy as np
import pytest
from nirx.library import ALIF, IntegerLIF

from nircast.diagnostics import NircastError, NircastWarning, collect
from nircast.ir.populations import MatrixStage, PopulationGraph
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.structure import (
    hist_widths_and_signs,
    input_boundary_width,
    referenced_sources,
)
from tests.corpus.networks import noisy, scnn

FRAC_BITS = 8
SCALE = 1 << FRAC_BITS


def _normalized(graph: nir.NIRGraph) -> PopulationGraph:
    with collect():
        return normalize(import_graph(graph))


def _config(**overrides: object) -> CompileConfig:
    base = dict(target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32)
    base.update(overrides)
    return CompileConfig(**base)  # type: ignore[arg-type]


def _real_boundary(n: int) -> dict[str, object]:
    return {"nirx.dtype": "real", "nirx.range": np.array([-2.0, 2.0])}


def _binary_boundary(n: int) -> dict[str, object]:
    """A native-integer, provably-`{0, 1}` input boundary, which
    `structure.boundary_is_binary` narrows to one unsigned bit.
    """
    return {"nirx.dtype": "int", "nirx.range": np.array([0, 1])}


def _real_zero_one_boundary(n: int) -> dict[str, object]:
    """Looks binary (range `[0, 1]`) but stays `real`/generic-fixed, so it must not
    narrow.

    Quantizing `[0.0, 1.0]` at `frac_bits > 0` gives clip `(0, 2**frac_bits)`, never
    `(0, 1)`.
    """
    return {"nirx.dtype": "real", "nirx.range": np.array([0.0, 1.0])}


def _lif_graph(n: int = 4) -> PopulationGraph:
    """`Input -> LIF -> Output`, no matrix, no delay: the baseline case."""
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary(n)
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
    """`Input -> Affine(WEIGHT, BIAS) -> LIF -> Output`: MatrixStage fan-in, weight
    quantization, and bias.
    """
    rng = np.random.default_rng(0)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    bias = rng.normal(size=n) * 0.1
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary(n)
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


def _sparse_matrix_lif_graph(n: int = 6) -> PopulationGraph:
    """`Input -> Affine(sparse WEIGHT, bias) -> LIF -> Output`: the CSR-scan fixture.

    A hand-built irregular weight matrix (11 of 36 entries nonzero, row-nnz
    `[1, 3, 0, 2, 4, 1]`) for the row-varying gather-cycle machinery
    (`structure.py::core_row_gather_cycles`/`emit.py::_row_constant`). Row 2 has no
    connections (`MatrixStage.has_empty_rows`) but a nonzero bias, exercising the "0
    gather cycles, still a settle/bias cycle" floor of `core_row_neuron_cycles`; row 4
    is the widest, sizing the core's cycle_width/block_acc_width against a row-to-row
    maximum.
    """
    weight = np.zeros((n, n))
    weight[0, 0] = 0.5
    weight[1, 0], weight[1, 1], weight[1, 2] = 0.3, -0.4, 0.2
    weight[3, 2], weight[3, 5] = 0.6, -0.3
    weight[4, 0], weight[4, 1], weight[4, 3], weight[4, 5] = 0.1, 0.2, -0.5, 0.4
    weight[5, 4] = -0.6
    bias = np.array([0.1, -0.05, 0.15, 0.2, -0.1, 0.05])
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary(n)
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


def _matrix_output_lif_graph(n: int = 4) -> PopulationGraph:
    """`Input -> LIF -> Affine(WEIGHT, BIAS) -> Output`: a matrix block feeding an
    output boundary directly, with no population downstream.

    Covers `BoundaryPlan.weight_memory`, which `emit.py`, `interp.py` and `resources.py`
    must consume for a core-mode build. Dense, since `_sparse_matrix_lif_graph` covers
    sparsity.
    """
    rng = np.random.default_rng(1)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    bias = rng.normal(size=n) * 0.1
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary(n)
                ),
                "lif": nir.LIF(
                    tau=np.full(n, 10.0), r=np.ones(n), v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "w": nir.Affine(weight=weight, bias=bias),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "lif"), ("lif", "w"), ("w", "output")],
        )
    )


def _pool_output_lif_graph(
    in_shape: tuple[int, int, int] = (2, 4, 4), average: bool = True,
) -> PopulationGraph:
    """`Input -> LIF -> {Avg,Sum}Pool2d -> Output`: a bare pool block feeding an output
    boundary directly.

    The `ConvWeightMemory` counterpart of `_matrix_output_lif_graph`:
    `lower.py::_conv_weight_memories` wires a bare conv/pool block into
    `BoundaryPlan.weight_memory`. `average=True` (the default) also exercises
    `AvgPool2d`'s division on the boundary path.
    """
    rng = np.random.default_rng(2)
    out_shape = (in_shape[0], in_shape[1] // 2, in_shape[2] // 2)
    pool_node = (
        nir.AvgPool2d(
            kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
            padding=np.array([0, 0]),
        )
        if average
        else nir.SumPool2d(
            kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
            padding=np.array([0, 0]),
        )
    )
    v_threshold = rng.uniform(0.05, 0.1, size=in_shape)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)},
                    metadata=_real_boundary(int(np.prod(in_shape))),
                ),
                "lif": nir.LIF(
                    tau=np.full(in_shape, 10.0), r=np.ones(in_shape),
                    v_leak=np.zeros(in_shape), v_threshold=v_threshold,
                ),
                "pool": pool_node,
                "output": nir.Output(output_type={"output": np.array(out_shape)}),
            },
            edges=[("input", "lif"), ("lif", "pool"), ("pool", "output")],
        )
    )


def _delayed_lif_graph(n: int = 4, delay: int = 3) -> PopulationGraph:
    """`Input -> Delay -> LIF -> Output` — a leading (axonal) `DelayStage`."""
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary(n)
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
    """`Input -> Affine -> ALIF -> Output` with per-neuron `v_th`: per-neuron
    specialization end to end.
    """
    rng = np.random.default_rng(0)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nirx.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary(n)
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


def _binary_boundary_matrix_lif_graph(
    n: int = 3, *, boundary: str = "binary"
) -> PopulationGraph:
    """`_matrix_lif_graph`'s shape, generic fixed-point throughout, with the input
    boundary's metadata swapped to exercise the binary narrowing (or its `real` `[0, 1]`
    contrast).
    """
    rng = np.random.default_rng(0)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    bias = rng.normal(size=n) * 0.1
    metadata = (
        _binary_boundary(n) if boundary == "binary" else _real_zero_one_boundary(n)
    )
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=metadata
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


def _binary_boundary_delayed_lif_graph(n: int = 4, delay: int = 3) -> PopulationGraph:
    """`Input (binary) -> Delay -> LIF -> Output`: the same narrowing on
    `HistoryPlan.width`.

    Checks `lower.py`'s `boundary_is_binary(clip, frac_bits)` path, not just
    `input_boundary_width`.
    """
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_binary_boundary(n)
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


def _integer_lif_graph(n: int = 4) -> PopulationGraph:
    """A native-integer population — no quantization anywhere."""
    return _normalized(
        nirx.NIRGraph(
            nodes={
                "input": nirx.Input(
                    input_type={"input": np.array([n])},
                    metadata={
                        "nirx.dtype": "int", "nirx.range": np.array([-8, 8])
                    },
                ),
                "pop": IntegerLIF(
                    shape=(n,), leak_shift=1, v_th=4, v_reset=0,
                ),
                "output": nirx.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "pop"), ("pop", "output")],
        )
    )


def _conv_lif_graph(
    in_shape: tuple[int, int, int] = (1, 4, 4), out_channels: int = 2,
) -> PopulationGraph:
    """`Input -> Conv2d -> LIF -> Output`: a single-stage spatial block, no fusion.

    `LIF`'s leak bounds its state with no declared `range=` (unlike `scnn`'s un-ranged
    `IF`), so this compiles under `domain='fixed'` as authored.
    """
    rng = np.random.default_rng(0)
    out_shape = (out_channels, *in_shape[1:])
    weight = rng.normal(size=(out_channels, in_shape[0], 3, 3)) * 0.3
    bias = rng.normal(size=(out_channels,)) * 0.1
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)},
                    metadata=_real_boundary(int(np.prod(in_shape))),
                ),
                "conv": nir.Conv2d(
                    input_shape=in_shape[1:], weight=weight, bias=bias, stride=1,
                    padding=1, dilation=1, groups=1,
                ),
                "lif": nir.LIF(
                    tau=np.full(out_shape, 10.0), r=np.ones(out_shape),
                    v_leak=np.zeros(out_shape), v_threshold=np.full(out_shape, 0.3),
                ),
                "output": nir.Output(output_type={"output": np.array(out_shape)}),
            },
            edges=[("input", "conv"), ("conv", "lif"), ("lif", "output")],
        )
    )


def _conv_param_lif_graph(
    in_shape: tuple[int, int, int] = (1, 6, 6),
    weight_shape: tuple[int, int, int, int] = (2, 1, 3, 3),
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] | str = 1,
    dilation: int | tuple[int, int] = 1,
    groups: int = 1,
    v_threshold: float = 0.3,
    weight_seed: int = 0,
    weight_scale: float = 0.3,
) -> PopulationGraph:
    """`_conv_lif_graph` with general `stride`, `dilation`, `groups` and padding.

    The real corpus is all `stride=1, padding=2, dilation=1, groups=1`. This builder
    also covers asymmetric padding (``padding="same"`` with an even kernel/dilation
    product, the only way the importer produces a non-symmetric pad; see
    `passes/import_/transcribe.py::_resolve_padding`) and non-square input. These fields
    are live arithmetic in hardware, so each value needs coverage.

    ``weight_shape`` is ``(out_channels, in_channels // groups, *kernel_shape)``, the
    PyTorch convention `nir.Conv2d` uses; a depthwise fixture passes
    ``groups=in_shape[0]`` and ``weight_shape[1] == 1``.

    ``type_check=False`` is required for any ``groups > 1`` fixture: the upstream `nir`
    library's `NIRGraph.__init__` infers a `Conv2d`'s input channel count as
    `weight.shape[1]`, ignoring `groups`, and raises a `ValueError` before `nircast`'s
    importer runs (for any `groups > 1`, not only depthwise). `io/nir_file.py` always
    reads with `type_check=False` so nircast's own checks run first, so only graphs
    built directly in Python are affected. A `groups` that does not divide the channel
    counts is still refused downstream (`transcribe.py::_check_groups`,
    `error[invalid-nir]`).
    """
    rng = np.random.default_rng(weight_seed)
    weight = rng.normal(size=weight_shape) * weight_scale
    bias = rng.normal(size=(weight_shape[0],)) * 0.1
    conv = nir.Conv2d(
        input_shape=in_shape[1:], weight=weight, bias=bias, stride=stride,
        padding=padding, dilation=dilation, groups=groups,
    )
    out_shape = tuple(int(v) for v in conv.output_type["output"])
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)},
                    metadata=_real_boundary(int(np.prod(in_shape))),
                ),
                "conv": conv,
                "lif": nir.LIF(
                    tau=np.full(out_shape, 10.0), r=np.ones(out_shape),
                    v_leak=np.zeros(out_shape),
                    v_threshold=np.full(out_shape, v_threshold),
                ),
                "output": nir.Output(output_type={"output": np.array(out_shape)}),
            },
            edges=[("input", "conv"), ("conv", "lif"), ("lif", "output")],
            type_check=False,
        )
    )


def _conv1d_param_lif_graph(
    in_shape: tuple[int, int] = (1, 8),
    weight_shape: tuple[int, int, int] = (2, 1, 3),
    stride: int = 1,
    padding: int | str = 1,
    dilation: int = 1,
    groups: int = 1,
    v_threshold: float = 0.3,
    weight_seed: int = 0,
    weight_scale: float = 0.3,
) -> PopulationGraph:
    """`_conv_param_lif_graph`'s `Conv1d` sibling; the real corpus has no `Conv1d`.

    `nir.Conv1d.stride`/`.dilation` are bare `int`s rather than `nir.Conv2d`'s tuples
    (`transcribe.py::_spatial_tuple`), so this signature keeps them scalar. Needs
    `type_check=False` for any `groups > 1` fixture, for the same reason as
    `_conv_param_lif_graph`.
    """
    rng = np.random.default_rng(weight_seed)
    weight = rng.normal(size=weight_shape) * weight_scale
    bias = rng.normal(size=(weight_shape[0],)) * 0.1
    conv = nir.Conv1d(
        input_shape=in_shape[1], weight=weight, bias=bias, stride=stride,
        padding=padding, dilation=dilation, groups=groups,
    )
    out_shape = tuple(int(v) for v in conv.output_type["output"])
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)},
                    metadata=_real_boundary(int(np.prod(in_shape))),
                ),
                "conv": conv,
                "lif": nir.LIF(
                    tau=np.full(out_shape, 10.0), r=np.ones(out_shape),
                    v_leak=np.zeros(out_shape),
                    v_threshold=np.full(out_shape, v_threshold),
                ),
                "output": nir.Output(output_type={"output": np.array(out_shape)}),
            },
            edges=[("input", "conv"), ("conv", "lif"), ("lif", "output")],
            type_check=False,
        )
    )


def _pool_matrix_lif_graph(
    in_shape: tuple[int, int, int] = (2, 4, 4), out_n: int = 3, average: bool = True,
    weight_seed: int = 1, lif2_threshold: float = 0.3,
) -> PopulationGraph:
    """`Input -> LIF -> {Avg,Sum}Pool2d -> Affine -> LIF -> Output`: the fused case.

    Normalization fuses the pool into the following `Affine`'s `MatrixStage`, one block,
    as in `nmnist` and `dvs_gesture`.

    ``weight_seed``/``lif2_threshold`` default to values where `lif2` need not fire (the
    structural tests here do not care). `test_verilog_interp_cores.py`'s bit-exactness
    tests override both, since with the defaults `lif2` never crosses threshold under
    random input and an all-zero match would hide a bug.
    """
    rng = np.random.default_rng(weight_seed)
    pooled_shape = (in_shape[0], in_shape[1] // 2, in_shape[2] // 2)
    flat = int(np.prod(pooled_shape))
    lin_w = rng.normal(size=(out_n, flat)) * 0.3
    lin_b = rng.normal(size=(out_n,)) * 0.1
    pool_node = (
        nir.AvgPool2d(
            kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
            padding=np.array([0, 0]),
        )
        if average
        else nir.SumPool2d(
            kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
            padding=np.array([0, 0]),
        )
    )
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)},
                    metadata=_real_boundary(int(np.prod(in_shape))),
                ),
                "lif1": nir.LIF(
                    tau=np.full(in_shape, 10.0), r=np.ones(in_shape),
                    v_leak=np.zeros(in_shape), v_threshold=np.full(in_shape, 0.3),
                ),
                "pool": pool_node,
                "flat": nir.Flatten(
                    input_type={"input": np.array(pooled_shape)}, start_dim=0,
                    end_dim=-1,
                ),
                "lin": nir.Affine(weight=lin_w, bias=lin_b),
                "lif2": nir.LIF(
                    tau=np.full(out_n, 10.0), r=np.ones(out_n),
                    v_leak=np.zeros(out_n), v_threshold=np.full(out_n, lif2_threshold),
                ),
                "output": nir.Output(output_type={"output": np.array([out_n])}),
            },
            edges=[
                ("input", "lif1"), ("lif1", "pool"), ("pool", "flat"),
                ("flat", "lin"), ("lin", "lif2"), ("lif2", "output"),
            ],
        )
    )


# -- capability refusals ---------------------------------------------------------------


def test_scnn_is_refused_for_unbounded_boundary_not_unsupported_stage() -> None:
    """`scnn` still refuses under `domain='fixed'`, for its undeclared boundary.

    Spatial mode lowers `scnn`'s `Conv2d`/`SumPool2d` stages, but its hand-built `Input`
    declares no `nirx.dtype`/`nirx.range`, and `error[unbounded-boundary]` is a hard
    error: a boundary is the compiler's interchange contract, worse to guess at than a
    value internal to the artifact. `scnn`'s `IF` neurons have no leak and no declared
    `range=`, which gives `warning[assumed-bound]`, expected via `pytest.warns`
    alongside the error (`raise_if_errors` re-emits warnings before raising, and
    `filterwarnings` turns an unexpected one into a failure).
    """
    graph = _normalized(scnn())
    with (
        pytest.raises(NircastError) as caught,
        pytest.warns(NircastWarning, match="assumed-bound"),
    ):
        lower(graph, _config())
    assert caught.value.code == "unbounded-boundary"


def test_arch_cores_accepts_a_bare_conv_stage() -> None:
    """Cores mode lowers a bare (unfused) conv block (`ConvWeightMemory`).

    See `test_arch_cores_accepts_a_fused_pool_conv_block` for the fused case.
    """
    graph = _conv_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=1)
    assert plan.cores


def test_arch_cores_accepts_a_fused_pool_matrix_block() -> None:
    """A `Pool2dStage -> MatrixStage` block lowers under `arch='cores'`.

    The pool is promoted to its own workload-sharing `PoolPlan` participant
    (`_allocate_cores`), so the fixture's two populations plus the pool need three
    cores. See `test_arch_cores_accepts_a_fused_pool_conv_block` for the Pool->Conv
    flavor.
    """
    graph = _pool_matrix_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=3)
    assert plan.cores
    assert plan.pools and all(p.weight_memory is not None for p in plan.pools)


def test_arch_cores_refuses_a_fused_pool_matrix_block_feeding_a_boundary() -> None:
    """A fused `Pool2dStage -> MatrixStage` block feeding an output boundary directly is
    refused by name under `arch='cores'`.

    `emit.py::_build_boundary_module` does not handle `pool_taps`.
    """
    n = 4
    rng = np.random.default_rng(4)
    pooled = n // 2
    lin_w = rng.normal(size=(3, pooled)) * 0.3
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1, 1, n])},
                    metadata=_real_boundary(n),
                ),
                "lif1": nir.LIF(
                    tau=np.full((1, 1, n), 10.0), r=np.ones((1, 1, n)),
                    v_leak=np.zeros((1, 1, n)), v_threshold=np.full((1, 1, n), 0.3),
                ),
                "pool": nir.AvgPool2d(
                    kernel_size=np.array([1, 2]), stride=np.array([1, 2]),
                    padding=np.array([0, 0]),
                ),
                "flat": nir.Flatten(
                    input_type={"input": np.array([1, 1, pooled])}, start_dim=0,
                    end_dim=-1,
                ),
                "lin": nir.Affine(weight=lin_w, bias=np.zeros(3)),
                "output": nir.Output(output_type={"output": np.array([3])}),
            },
            edges=[
                ("input", "lif1"), ("lif1", "pool"), ("pool", "flat"),
                ("flat", "lin"), ("lin", "output"),
            ],
        )
    )
    with pytest.raises(NircastError, match="unsupported-stage-for-arch"):
        lower(graph, _config(), arch="cores", cores=1)


def _pool_conv_lif_graph(
    in_shape: tuple[int, int, int] = (1, 4, 4), c_out: int = 2, average: bool = True,
    weight_seed: int = 1, lif2_threshold: float = 0.3,
    pool_kernel: tuple[int, int] = (2, 2), pool_stride: tuple[int, int] | None = None,
    pool_padding: tuple[int, int] = (0, 0),
) -> PopulationGraph:
    """`dvs_gesture`'s L1 shape: a `Pool2dStage` fused into a following `Conv2dStage`.

    Feeds a downstream population (`lif2`). The default pool has no padding, so every
    window is full; a nonzero `pool_padding` gives a boundary-truncated window,
    exercising `ConvWeightMemory`'s `-1` padding-sentinel path
    (`test_verilog_interp_cores.py` overrides it).

    ``weight_seed``/``lif2_threshold`` work as in `_pool_matrix_lif_graph`.
    """
    rng = np.random.default_rng(weight_seed)
    c_in, h, w = in_shape
    stride = pool_stride or pool_kernel
    ph = (h + 2 * pool_padding[0] - pool_kernel[0]) // stride[0] + 1
    pw = (w + 2 * pool_padding[1] - pool_kernel[1]) // stride[1] + 1
    pool_node = (
        nir.AvgPool2d(
            kernel_size=np.array(pool_kernel), stride=np.array(stride),
            padding=np.array(pool_padding),
        )
        if average
        else nir.SumPool2d(
            kernel_size=np.array(pool_kernel), stride=np.array(stride),
            padding=np.array(pool_padding),
        )
    )
    conv_w = rng.normal(size=(c_out, c_in, 3, 3)) * 0.3
    conv_b = rng.normal(size=(c_out,)) * 0.1
    out_shape = (c_out, ph, pw)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)},
                    metadata=_real_boundary(int(np.prod(in_shape))),
                ),
                "lif1": nir.LIF(
                    tau=np.full(in_shape, 10.0), r=np.ones(in_shape),
                    v_leak=np.zeros(in_shape), v_threshold=np.full(in_shape, 0.3),
                ),
                "pool": pool_node,
                "conv": nir.Conv2d(
                    input_shape=(ph, pw), weight=conv_w, bias=conv_b, stride=1,
                    padding=1, dilation=1, groups=1,
                ),
                "lif2": nir.LIF(
                    tau=np.full(out_shape, 10.0), r=np.ones(out_shape),
                    v_leak=np.zeros(out_shape),
                    v_threshold=np.full(out_shape, lif2_threshold),
                ),
                "output": nir.Output(output_type={"output": np.array(out_shape)}),
            },
            edges=[
                ("input", "lif1"), ("lif1", "pool"), ("pool", "conv"),
                ("conv", "lif2"), ("lif2", "output"),
            ],
        )
    )


def test_arch_cores_accepts_a_fused_pool_conv_block() -> None:
    """A `Pool2dStage -> Conv2dStage` block lowers under `arch='cores'` (`dvs_gesture`'s
    L1).

    The promoted pool needs its own core, so three cores, as in
    `test_arch_cores_accepts_a_fused_pool_matrix_block`. See
    `test_arch_cores_refuses_a_fused_pool_conv_block_feeding_a_boundary` for the flavor
    that still refuses.
    """
    graph = _pool_conv_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=3)
    assert plan.cores
    assert plan.pools and all(p.weight_memory is not None for p in plan.pools)


def test_arch_cores_refuses_a_fused_pool_conv_block_feeding_a_boundary() -> None:
    """A fused `Pool2dStage -> Conv2dStage` block feeding an output boundary directly is
    refused by name under `arch='cores'`, like the Pool->Matrix flavor.
    """
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1, 4, 4])},
                    metadata=_real_boundary(16),
                ),
                "lif1": nir.LIF(
                    tau=np.full((1, 4, 4), 10.0), r=np.ones((1, 4, 4)),
                    v_leak=np.zeros((1, 4, 4)), v_threshold=np.full((1, 4, 4), 0.3),
                ),
                "pool": nir.AvgPool2d(
                    kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
                    padding=np.array([0, 0]),
                ),
                "conv": nir.Conv2d(
                    input_shape=(2, 2), weight=np.zeros((2, 1, 3, 3)),
                    bias=np.zeros(2), stride=1, padding=1, dilation=1, groups=1,
                ),
                "output": nir.Output(output_type={"output": np.array([2, 2, 2])}),
            },
            edges=[
                ("input", "lif1"), ("lif1", "pool"), ("pool", "conv"),
                ("conv", "output"),
            ],
        )
    )
    with pytest.raises(NircastError, match="unsupported-stage-for-arch"):
        lower(graph, _config(), arch="cores", cores=1)


def test_a_stochastic_primitive_is_refused_by_name() -> None:
    graph = _normalized(noisy())
    with pytest.raises(NircastError, match="unsupported-primitive"):
        lower(graph, _config())


def test_float64_domain_is_refused() -> None:
    graph = _lif_graph()
    with pytest.raises(NircastError, match="unsupported-option"):
        lower(graph, _config(domain="float64"))


def test_batch_other_than_one_is_refused() -> None:
    graph = _lif_graph()
    with pytest.raises(NircastError, match="unsupported-option"):
        lower(graph, _config(batch=2))


# -- per-neuron unrolling ----------------------------------------------------------


def test_every_neuron_gets_its_own_datapath() -> None:
    graph = _lif_graph(n=4)
    plan = lower(graph, _config())
    assert len(plan.neurons) == 4
    assert {n.id for n in plan.neurons} == {f"nir.lif@L0[{i}]" for i in range(4)}
    for neuron in plan.neurons:
        # No `param` leaf survives per-neuron fold: every declared parameter (tau, r,
        # v_leak, v_threshold) is uniform here, so `specialized` already folded them.
        assert all(node.op != "param" for node in neuron.ast.values)


def test_per_neuron_varying_parameters_fold_to_different_literals() -> None:
    """`v_th` differs per neuron in `ALIF`, and each neuron gets its own literal."""
    graph = _alif_graph(n=4)
    plan = lower(graph, _config())
    neurons = sorted(
        (n for n in plan.neurons if n.population.startswith("nirx.alif")),
        key=lambda n: n.index,
    )
    assert len(neurons) == 4
    assert all(node.op != "param" for neuron in neurons for node in neuron.ast.values)
    # `v_th` feeds `fired = v >= v_th + beta*a`; distinct neurons must end up with
    # distinct folded constants somewhere in the AST, showing the per-neuron slice was
    # used.
    consts = [
        frozenset(
            node.value for node in neuron.ast.values if node.op == "const"
        )
        for neuron in neurons
    ]
    assert len({frozenset(c) for c in consts}) > 1


# -- fan-in ------------------------------------------------------------------------


def test_identity_fan_in_is_a_unit_weight() -> None:
    """`lif -> output` with no matrix: weight exactly 1, never quantized (as
    `targets/python/lower.py::_one`).
    """
    graph = _lif_graph(n=3)
    plan = lower(graph, _config())
    boundary = next(b for b in plan.boundaries if b.kind == "output")
    assert boundary.fan_in is not None
    for fan_in in boundary.fan_in:
        assert len(fan_in.groups) == 1
        group = fan_in.groups[0]
        assert len(group.terms) == 1
        assert group.terms[0].weight == 1
        assert group.frac_bits == 0
        assert group.bias is None


def test_matrix_fan_in_matches_the_quantized_weight_matrix() -> None:
    n = 3
    graph = _matrix_lif_graph(n=n)
    plan = lower(graph, _config())
    lif_neurons = sorted(
        (nn for nn in plan.neurons if nn.population.startswith("nir.lif")),
        key=lambda nn: nn.index,
    )
    # Recover the weight/bias the graph was built with, from the block itself.
    block = next(
        b for b in graph.blocks
        if b.dst == lif_neurons[0].population and b.stages
    )
    matrix = block.stages[0]
    assert isinstance(matrix, MatrixStage)
    for row, neuron in enumerate(lif_neurons):
        fan_in = neuron.fan_in["input"]
        assert len(fan_in.groups) == 1
        group = fan_in.groups[0]
        assert len(group.terms) == n  # dense n x n
        assert group.frac_bits == FRAC_BITS
        by_index = {term.index: term.weight for term in group.terms}
        for col in range(n):
            expected = round(float(matrix.data[row * n + col]) * SCALE)
            assert by_index[col] == expected
        if matrix.bias is not None and matrix.bias[row] != 0:
            assert group.bias == round(float(matrix.bias[row]) * SCALE)


def test_axonal_delay_folds_into_the_fan_in_index_space() -> None:
    """A term at depth `d` over a width-`n` source lives at `d*n + local_index`, the
    same delay-expanded index `targets/python/lower.py`'s scalar path uses.
    """
    n, delay = 4, 3
    graph = _delayed_lif_graph(n=n, delay=delay)
    plan = lower(graph, _config())
    lif_neurons = sorted(
        (nn for nn in plan.neurons if nn.population.startswith("nir.lif")),
        key=lambda nn: nn.index,
    )
    for i, neuron in enumerate(lif_neurons):
        fan_in = neuron.fan_in["input"]
        assert len(fan_in.groups) == 1
        group = fan_in.groups[0]
        assert len(group.terms) == 1
        term = group.terms[0]
        assert term.weight == 1
        assert term.index == delay * n + i


def test_history_depth_and_width_for_a_delayed_event_port() -> None:
    n, delay = 4, 3
    graph = _delayed_lif_graph(n=n, delay=delay)
    plan = lower(graph, _config())
    history = {h.source: h for h in plan.history}
    assert "input" in history
    assert history["input"].depth == delay
    assert history["input"].n == n


def test_no_history_when_nothing_is_delayed() -> None:
    graph = _lif_graph()
    plan = lower(graph, _config())
    assert plan.history == ()


# -- binary input-boundary narrowing ------------------------------------------------


def test_binary_int_boundary_narrows_to_one_unsigned_bit_in_cores_mode() -> None:
    """A declared `int`, `[0, 1]` boundary into a generic fixed-point population reads
    one unsigned bit.

    `structure.input_boundary_width` takes the one-bit path and `_weighted_gather_term`
    uses its `elem_w == 1` add-if-set path instead of a multiply. Checked in
    `arch="cores"`; spatial mode has no gather term.
    """
    graph = _binary_boundary_matrix_lif_graph(n=3, boundary="binary")
    plan = lower(graph, _config(), arch="cores", cores=1)
    boundary = next(b for b in plan.boundaries if b.kind == "input")
    assert boundary.clip == (0, 1)
    assert boundary.frac_bits == 0
    assert input_boundary_width(boundary) == 1
    referenced = referenced_sources(plan)
    _, signs = hist_widths_and_signs(plan, referenced)
    assert signs["input"] is False


def test_real_dtype_zero_one_boundary_does_not_narrow() -> None:
    """A `real` boundary with range `[0.0, 1.0]` does not narrow.

    `generic_fixed` quantizes the clip to `(0, 2**frac_bits)`, so it stays wide and
    signed (see `boundary_is_binary`).
    """
    graph = _binary_boundary_matrix_lif_graph(n=3, boundary="real")
    plan = lower(graph, _config(), arch="cores", cores=1)
    boundary = next(b for b in plan.boundaries if b.kind == "input")
    assert boundary.clip == (0, 1 << FRAC_BITS)
    assert input_boundary_width(boundary) > 1
    referenced = referenced_sources(plan)
    _, signs = hist_widths_and_signs(plan, referenced)
    assert signs["input"] is True


def test_binary_int_boundary_history_is_also_one_bit() -> None:
    """`HistoryPlan.width` for a delayed boundary read agrees with
    `input_boundary_width`; both describe the same physical bus.
    """
    n, delay = 4, 3
    graph = _binary_boundary_delayed_lif_graph(n=n, delay=delay)
    plan = lower(graph, _config())
    history = {h.source: h for h in plan.history}
    assert history["input"].width == 1


# -- convolution and pooling -----------------------------------------------------


def test_conv2d_lif_graph_compiles() -> None:
    """A bare `Conv2dStage` block (no fused pool): every term is a raw tap, like a
    `MatrixStage` row but window-shaped.
    """
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=2)
    plan = lower(graph, _config())
    lif_neurons = [n for n in plan.neurons if n.population.startswith("nir.lif")]
    assert len(lif_neurons) == 2 * 4 * 4
    # A 3x3 kernel over a 1-channel input, same padding: an interior neuron's window is
    # fully in-bounds (9 taps), a corner neuron's is clipped by padding (4 taps).
    by_index = {n.index: n for n in lif_neurons}
    corner = by_index[0]  # (oc=0, oh=0, ow=0): top-left corner, 2x2 in-bounds window
    interior = by_index[1 * 4 + 1]  # (oc=0, oh=1, ow=1): fully interior
    for neuron in (corner, interior):
        fan_in = neuron.fan_in["input"]
        assert len(fan_in.groups) == 1
        group = fan_in.groups[0]
        assert all(term.expr is None for term in group.terms)
    assert len(corner.fan_in["input"].groups[0].terms) <= 4
    assert len(interior.fan_in["input"].groups[0].terms) == 9


def test_a_fused_pool_matrix_block_promotes_the_pool_to_its_own_vertex() -> None:
    """`nmnist`'s L1 shape: a `Pool2dStage` chained into a `MatrixStage` becomes a
    `PoolPlan`.

    The pool is computed once as its own vertex rather than recomputed in the matrix's
    fan-in. Its `expr` materialization (`plan.py::FanInTerm.expr`) lives on
    `PoolPlan.fan_in`, and the matrix's terms are raw taps reading the pool's synthetic
    source.
    """
    graph = _pool_matrix_lif_graph(in_shape=(2, 4, 4), out_n=3, average=True)
    plan = lower(graph, _config())
    assert len(plan.pools) == 1
    pool = plan.pools[0]
    assert pool.n == 2 * 2 * 2  # flattened pooled shape
    for fan_in in pool.fan_in:
        assert len(fan_in.groups) == 1
        term = fan_in.groups[0].terms[0]
        assert term.expr is not None
        # Each pooled window is 2x2 = 4 raw, unweighted taps.
        assert len(term.expr_taps) == 4
        assert all(tap.weight == 1 and tap.expr is None for tap in term.expr_taps)

    lif2_neurons = [n for n in plan.neurons if n.population.endswith("@L1")]
    assert len(lif2_neurons) == 3
    for neuron in lif2_neurons:
        fan_in = neuron.fan_in["input"]
        assert len(fan_in.groups) == 1
        group = fan_in.groups[0]
        assert len(group.terms) == 2 * 2 * 2  # dense matrix, one term per pool output
        for term in group.terms:
            assert term.expr is None
            assert term.source == pool.id


def test_a_fused_pool_sumpool_produces_expr_terms_with_no_division() -> None:
    """`SumPool2d` into a matrix also needs `expr` terms, but with no division.

    A flat weighted-tap list is unsound for either pool kind (see
    `plan.py::FanInTerm.expr`). The `PoolPlan` expression is just the tap sum, one `add`
    per extra tap.
    """
    graph = _pool_matrix_lif_graph(in_shape=(2, 4, 4), out_n=3, average=False)
    plan = lower(graph, _config())
    assert len(plan.pools) == 1
    term = plan.pools[0].fan_in[0].groups[0].terms[0]
    assert term.expr is not None
    assert not any(node.op in ("shr", "lt", "select") for node in term.expr.values)


def test_a_bare_pool_block_with_no_following_matrix_produces_one_expr_term() -> None:
    """A `Pool2dStage` feeding a destination with no following conv/matrix.

    The real corpus always follows pooling with a conv or matrix; covered directly since
    `_pool_only_block_groups` reuses `_pool_expr_term`.
    """
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1, 4, 4])},
                    metadata=_real_boundary(16),
                ),
                "lif1": nir.LIF(
                    tau=np.full((1, 4, 4), 10.0), r=np.ones((1, 4, 4)),
                    v_leak=np.zeros((1, 4, 4)), v_threshold=np.full((1, 4, 4), 0.3),
                ),
                "pool": nir.AvgPool2d(
                    kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
                    padding=np.array([0, 0]),
                ),
                "lif2": nir.LIF(
                    tau=np.full((1, 2, 2), 10.0), r=np.ones((1, 2, 2)),
                    v_leak=np.zeros((1, 2, 2)), v_threshold=np.full((1, 2, 2), 0.3),
                ),
                "output": nir.Output(output_type={"output": np.array([1, 2, 2])}),
            },
            edges=[("input", "lif1"), ("lif1", "pool"), ("pool", "lif2"),
                   ("lif2", "output")],
        )
    )
    plan = lower(graph, _config())
    lif2_neurons = [n for n in plan.neurons if n.population.endswith("@L1")]
    assert len(lif2_neurons) == 4
    for neuron in lif2_neurons:
        fan_in = neuron.fan_in["input"]
        assert len(fan_in.groups) == 1
        assert len(fan_in.groups[0].terms) == 1
        assert fan_in.groups[0].terms[0].expr is not None


# -- native integer ------------------------------------------------------------------


def test_native_integer_weights_are_not_quantized() -> None:
    graph = _integer_lif_graph(n=2)
    plan = lower(graph, _config())
    boundary = next(b for b in plan.boundaries if b.kind == "input")
    assert boundary.frac_bits == 0
    neurons = [
        n for n in plan.neurons if n.population.startswith("nirx.integer_lif")
    ]
    for neuron in neurons:
        fan_in = neuron.fan_in["i"]
        assert len(fan_in.groups) == 1
        group = fan_in.groups[0]
        assert len(group.terms) == 1
        assert group.terms[0].weight == 1  # identity, integer port
        assert group.frac_bits == 0


# -- probes --------------------------------------------------------------------------


def test_a_probed_state_survives_and_is_marked() -> None:
    graph = _lif_graph(n=2)
    population_id = graph.populations[0].id
    plan = lower(graph, _config(probes=("lif.v",)))
    neurons = [n for n in plan.neurons if n.population == population_id]
    assert neurons
    for neuron in neurons:
        assert "v" in neuron.probed
        assert "v" in {decl.name for decl in neuron.ast.state}


def test_an_unknown_probe_is_refused() -> None:
    graph = _lif_graph(n=2)
    with pytest.raises(NircastError, match="unknown-probe"):
        lower(graph, _config(probes=("nonexistent.v",)))


# -- printable, diffable, assertable without execution ------------------------------


def test_the_plan_is_json_serializable_and_deterministic() -> None:
    graph = _matrix_lif_graph()
    plan_a = lower(graph, _config())
    plan_b = lower(graph, _config())
    assert plan_a.to_json() == plan_b.to_json()


def test_depth_is_the_number_of_levels() -> None:
    graph = _matrix_lif_graph()
    plan = lower(graph, _config())
    assert plan.depth == graph.depth
