"""The executable Verilog plan model for `arch="cores"`.

No toolchain needed. As in `test_verilog_interp.py`, whose graph builders are reused,
the oracle is the Python target's `domain='fixed'` artifact, compared bit-exactly on
outputs and every probed state at every timestep. In addition, a network compiled in
`arch="spatial"` (per-neuron widths) and in `arch="cores"` (per-core widths, several
core counts) must produce identical values (`_run_all_three`).
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest

from nircast.compiler import compile as nircast_compile
from nircast.diagnostics import NircastWarning
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from tests.test_verilog_interp import (
    FRAC_BITS,
    _alif_graph,
    _conv1d_lif_graph,
    _conv_lif_graph,
    _delayed_lif_graph,
    _fires_first_self_loop_graph,
    _integer_lif_graph,
    _lif_graph,
    _matrix_lif_graph,
    _recurrent_two_population_graph,
    _two_block_graph,
    _v_key,
)
from tests.test_verilog_lower import _pool_conv_lif_graph, _pool_matrix_lif_graph
from tests.test_verilog_lower_cores import (
    _A_PROFILE,
    _bare_pool_lif_graph,
    _event_matrix_between_populations_graph,
    _ranged_counter_graph,
)


def _run_both_cores(
    graph: PopulationGraph,
    *,
    cores: int,
    core_overrides: dict[str, int] | None = None,
    probes: tuple[str, ...] = (),
    T: int = 12,
    seed: int = 0,
    max_width: int = 32,
    int_inputs: bool = False,
    scalar: bool = True,
    strategy_overrides: Mapping[str, str] | None = None,
    profile: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, str]]:
    """`test_verilog_interp.py::_run_both` with `arch="cores"`: same random inputs, same
    Python-target oracle. ``scalar=False`` (conv/pool fixtures) because the Python
    scalar codegen has no structural-node realization. ``strategy_overrides``/
    ``profile`` go only to the Verilog `CompileConfig`; the per-block traversal pin
    has no Python-target analogue."""
    rng = np.random.default_rng(seed)
    input_arrays: dict[str, np.ndarray] = {}
    for boundary in graph.inputs():
        if int_inputs:
            input_arrays[boundary.name] = rng.integers(-4, 5, size=(T, boundary.n))
        else:
            input_arrays[boundary.name] = rng.uniform(-1.5, 1.5, size=(T, boundary.n))

    vcfg = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=max_width,
        probes=probes, strategy_overrides=dict(strategy_overrides or {}),
        profile=profile,
    )
    v_plan = v_lower(
        graph, vcfg, arch="cores", cores=cores, core_overrides=core_overrides,
    )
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


def _run_all_three(
    graph: PopulationGraph,
    *,
    cores_list: tuple[int, ...],
    probes: tuple[str, ...] = (),
    T: int = 12,
    seed: int = 0,
    max_width: int = 32,
    int_inputs: bool = False,
    scalar: bool = True,
) -> None:
    """The Python artifact, the spatial plan model and the cores plan model at every
    core count in `cores_list` all agree exactly on outputs and probes; spatial and
    cores outputs are compared to each other directly."""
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
    id_map = {name: pid for name, (pid, *_rest) in graph.identity_map().items()}
    v_probes = tuple(_v_key(spec, id_map) for spec in probes)

    spatial_plan = v_lower(graph, vcfg)
    spatial_out = v_run(spatial_plan, input_arrays, T=T, probe=v_probes)

    with tempfile.TemporaryDirectory() as tmp:
        net = nircast_compile(
            graph, target="python", domain="fixed", frac_bits=FRAC_BITS,
            max_width=max_width, probes=probes,
            strategy_overrides={"*": "scalar"} if scalar else {},
            out_dir=Path(tmp) / "build",
        )
        py_out = net.run(
            inputs=dict(input_arrays), reset=True, T=T, probe=list(probes),
        )

    for key in ("output", *v_probes):
        np.testing.assert_array_equal(
            py_out.get(key, spatial_out[key]), spatial_out[key]
        )

    for cores in cores_list:
        cores_plan = v_lower(graph, vcfg, arch="cores", cores=cores)
        cores_out = v_run(cores_plan, input_arrays, T=T, probe=v_probes)
        for key in spatial_out:
            np.testing.assert_array_equal(
                spatial_out[key], cores_out[key],
                err_msg=f"cores={cores} diverged from spatial mode on {key!r}",
            )


# -- output-boundary bit-exactness against the Python artifact -------------------------


@pytest.mark.parametrize(
    "builder", [_lif_graph, _matrix_lif_graph, _delayed_lif_graph, _two_block_graph],
)
@pytest.mark.parametrize("cores", [1, 2, 3])
def test_output_matches_the_python_fixed_artifact_exactly(
    builder: Callable[[], PopulationGraph], cores: int,
) -> None:
    graph = builder()
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=10)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_alif_output_matches_with_per_neuron_varying_threshold(cores: int) -> None:
    """Per-neuron-varying parameters (`ParamMemory`), checked through values."""
    graph = _alif_graph()
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=10)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])


@pytest.mark.parametrize("cores", [1, 2])
def test_integer_lif_output_matches_with_no_quantization(cores: int) -> None:
    graph = _integer_lif_graph()
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=10, int_inputs=True)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])


# -- state-variable bit-exactness, and the declared-range clip -------------------------


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_lif_membrane_state_matches_at_every_timestep(cores: int) -> None:
    graph = _lif_graph(n=5)
    py_out, v_out, id_map = _run_both_cores(
        graph, cores=cores, probes=("lif.v",), T=10,
    )
    np.testing.assert_array_equal(py_out["lif.v"], v_out[_v_key("lif.v", id_map)])


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_declared_range_state_saturates_and_output_sees_it(cores: int) -> None:
    """The aliasing-clip fixture, widened to several neurons
    (`test_verilog_lower_cores.py::_ranged_counter_graph`) so it splits across cores,
    exercising `CorePlan.state_clip`."""
    graph = _ranged_counter_graph(n=4)
    py_out, v_out, id_map = _run_both_cores(
        graph, cores=cores, probes=("n1.v",), T=8, max_width=16, int_inputs=True,
    )
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    np.testing.assert_array_equal(py_out["n1.v"], v_out[_v_key("n1.v", id_map)])


# -- allocation across multiple cores of one population --------------------------------


def test_a_population_split_across_several_cores_still_matches() -> None:
    """`cores=4` against a 5-neuron population forces an uneven split
    (`_chunks(5, 4) == [(0,2),(2,1),(3,1),(4,1)]`), so the shared population buffer
    (`run()`'s `produced` array) is filled by more than one core before it commits."""
    graph = _matrix_lif_graph(n=5)
    py_out, v_out, _ = _run_both_cores(graph, cores=4, T=10)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])


def test_per_population_override_still_matches() -> None:
    graph = _matrix_lif_graph(n=5)
    pid = next(iter({p.id for p in graph.populations}))
    py_out, v_out, _ = _run_both_cores(
        graph, cores=3, core_overrides={pid: 2}, T=10,
    )
    np.testing.assert_array_equal(py_out["output"], v_out["output"])


# -- spatial and cores modes agree exactly -------------------------------------


@pytest.mark.parametrize(
    "builder", [_lif_graph, _matrix_lif_graph, _delayed_lif_graph, _two_block_graph],
)
def test_spatial_and_cores_modes_agree_exactly_at_several_core_counts(
    builder: Callable[[], PopulationGraph],
) -> None:
    graph = builder()
    _run_all_three(graph, cores_list=(1, 2, 3, 5))


# -- a retimed self-loop feeding a second population -----------------------------------


def test_a_retimed_self_loop_feeding_a_population_does_not_read_before_write() -> None:
    """With a retimed self-loop, `interp.py::_gather_dense` must not read depth 0 of a
    source before this timestep writes it (`error[internal]`), at the minimum core
    count (one core per population), as in `shd`. `_run_all_three` also checks spatial
    and cores modes agree.
    """
    graph = _recurrent_two_population_graph()
    py_out, v_out, _ = _run_both_cores(graph, cores=2, T=10)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    _run_all_three(graph, cores_list=(2, 3, 5))


def test_an_undelayed_self_loop_through_a_feedthrough_free_primitive_reads_fresh() -> None:  # noqa: E501
    """`interp.py::run()` must order populations so a self-loop through a
    feedthrough-free primitive (e.g. under `--semantics spyx`) reads this timestep's
    output, in both `arch="spatial"` and `arch="cores"`.

    The Python oracle is forced to `array`/`dense` (as in `test_target_python.py::
    _pins`); its cost model would otherwise pick `scalar` for so small a population.
    """
    graph = _fires_first_self_loop_graph()
    pins = {"*": "array"}
    pins.update({f"b{index}": "dense" for index in range(len(graph.blocks))})
    rng = np.random.default_rng(0)
    T = 20
    input_arrays = {
        boundary.name: rng.uniform(-1.5, 1.5, size=(T, boundary.n))
        for boundary in graph.inputs()
    }

    vcfg = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32,
    )
    # `FiresFirstLIF.v` has no leak and no declared `range=`, so every compile warns
    # `assumed-bound`.
    with pytest.warns(NircastWarning, match="assumed-bound"):
        spatial_out = v_run(v_lower(graph, vcfg), input_arrays, T=T, probe=())
        cores_out = v_run(
            v_lower(graph, vcfg, arch="cores", cores=1), input_arrays, T=T, probe=(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            net = nircast_compile(
                graph, target="python", domain="fixed", frac_bits=FRAC_BITS,
                max_width=32, strategy_overrides=pins, out_dir=Path(tmp) / "build",
            )
            py_out = net.run(inputs=dict(input_arrays), reset=True, T=T)

    assert py_out["output"].sum() > 0, "vacuous: this run never actually fired"
    np.testing.assert_array_equal(py_out["output"], spatial_out["output"])
    np.testing.assert_array_equal(py_out["output"], cores_out["output"])


def test_spatial_and_cores_modes_agree_with_per_neuron_varying_parameters() -> None:
    _run_all_three(_alif_graph(), cores_list=(1, 2, 3))


def test_spatial_and_cores_modes_agree_with_a_declared_range_clip() -> None:
    _run_all_three(
        _ranged_counter_graph(n=4), cores_list=(1, 2, 3),
        probes=("n1.v",), max_width=16, int_inputs=True,
    )


# -- convolution and pooling ------------------------------------------------
#
# Reuses test_verilog_interp.py's spike-friendly conv fixtures (an all-zero output would
# make the comparison meaningless) and `_conv1d_lif_graph`. `_conv_lif_graph`'s 'same'
# padding (`padding=1`, 3x3 kernel) exercises `ConvWeightMemory`'s reserved zero kernel
# slot at every edge pixel. Both bare pool fixtures have two populations (`lif1`,
# `lif2`), so `cores` starts at 2, the minimum `_allocate_cores` accepts.


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_conv2d_output_matches_the_python_fixed_artifact_exactly(cores: int) -> None:
    graph = _conv_lif_graph()
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=10, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_conv1d_output_matches_the_python_fixed_artifact_exactly(cores: int) -> None:
    graph = _conv1d_lif_graph()
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=10, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


@pytest.mark.parametrize("cores", [2, 3, 4])
def test_bare_avg_pool_output_matches_the_python_fixed_artifact_exactly(
    cores: int,
) -> None:
    graph = _bare_pool_lif_graph(average=True)
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=10, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


@pytest.mark.parametrize("cores", [2, 3, 4])
def test_bare_sum_pool_output_matches_the_python_fixed_artifact_exactly(
    cores: int,
) -> None:
    graph = _bare_pool_lif_graph(average=False)
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=10, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


@pytest.mark.parametrize(
    "builder", [_conv_lif_graph, _conv1d_lif_graph],
)
def test_spatial_and_cores_modes_agree_on_a_bare_conv_block(
    builder: Callable[[], PopulationGraph],
) -> None:
    _run_all_three(builder(), cores_list=(1, 2, 3), scalar=False)


@pytest.mark.parametrize("average", [True, False])
def test_spatial_and_cores_modes_agree_on_a_bare_pool_block(average: bool) -> None:
    _run_all_three(
        _bare_pool_lif_graph(average=average), cores_list=(2, 3, 4), scalar=False,
    )


# -- fused Pool2dStage -> MatrixStage, cores mode --------------------------------
#
# `nmnist`'s L1 shape (`plan.py::WeightMemory`, "Fused"). The pooled value is recomputed
# per entry rather than materialized, so a pooled column shared by several destination
# rows is read and re-averaged more than once.
#
# `_pool_matrix_lif_graph`'s defaults (`weight_seed=1`, `lif2_threshold=0.3`) never
# make `lif2` fire under random input, so an all-zero comparison would hide bugs.
# `weight_seed=0`, `lif2_threshold=0.05` fires for both `average` values.


@pytest.mark.parametrize("cores", [3, 4, 5])
def test_fused_pool_matrix_output_matches_the_python_fixed_artifact_exactly(
    cores: int,
) -> None:
    """`cores` includes one core for the promoted pool's `PoolPlan` participant
    (`_allocate_cores`) on top of the two populations."""
    graph = _pool_matrix_lif_graph(average=True, weight_seed=0, lif2_threshold=0.05)
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


@pytest.mark.parametrize("cores", [3, 4, 5])
def test_fused_pool_sumpool_matrix_output_matches_the_python_fixed_artifact_exactly(
    cores: int,
) -> None:
    graph = _pool_matrix_lif_graph(average=False, weight_seed=0, lif2_threshold=0.05)
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


@pytest.mark.parametrize("average", [True, False])
def test_spatial_and_cores_modes_agree_on_a_fused_pool_matrix_block(
    average: bool,
) -> None:
    graph = _pool_matrix_lif_graph(
        average=average, weight_seed=0, lif2_threshold=0.05,
    )
    _run_all_three(graph, cores_list=(3, 4, 5), scalar=False, T=20)


def test_a_core_serving_two_rows_reuses_a_shared_pooled_column_correctly() -> None:
    """A single core spanning several destination rows of the fused matrix, which all
    share the same pooled columns (a dense layer). At `cores=3` (two populations plus
    the promoted pool, the minimum) every `lif2` row lands on one core."""
    graph = _pool_matrix_lif_graph(
        out_n=3, weight_seed=0, lif2_threshold=0.05,
    )
    py_out, v_out, _ = _run_both_cores(graph, cores=3, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


# -- fused Pool2dStage -> Conv1dStage/Conv2dStage, cores mode ---------------------
#
# `dvs_gesture`'s L1 shape (`plan.py::ConvWeightMemory`, "Fused"). Recomputed per entry
# like the Pool->Matrix case, but with a fixed cycle count per row: every referenced
# window is padded to `pool_kernel_area` raw taps. Covers a padding-free window
# (`pool_padding=(0, 0)`, `dvs_gesture`'s shape, every window full) and a
# boundary-truncated one (`pool_padding=(1, 1)`, exercising `ConvWeightMemory`'s `-1`
# padding sentinel).
#
# As above, `weight_seed=0`, `lif2_threshold=0.05` (not the defaults) make `lif2` fire
# for every `(average, pool_padding)` combination below.


@pytest.mark.parametrize("cores", [3, 4, 5])
def test_fused_pool_conv_output_matches_the_python_fixed_artifact_exactly(
    cores: int,
) -> None:
    """`cores` includes one core for the promoted pool's `PoolPlan` participant on top
    of the two populations."""
    graph = _pool_conv_lif_graph(average=True, weight_seed=0, lif2_threshold=0.05)
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


@pytest.mark.parametrize("cores", [3, 4, 5])
def test_fused_pool_sumpool_conv_output_matches_the_python_fixed_artifact_exactly(
    cores: int,
) -> None:
    graph = _pool_conv_lif_graph(average=False, weight_seed=0, lif2_threshold=0.05)
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize("cores", [3, 4, 5])
def test_fused_pool_conv_with_a_boundary_truncated_window_matches_the_python_fixed_artifact_exactly(  # noqa: E501
    cores: int, average: bool,
) -> None:
    """`pool_padding=(1, 1)` (kernel `3x3`, stride `2x2`) truncates the pool window at
    every corner/edge position (4/9, 6/9 taps; 9/9 inside; see
    `tests/test_verilog_lower.py`), exercising the promoted pool's `ConvWeightMemory`
    bounds check (`_build_conv_bare_address`'s `valid`) end to end."""
    graph = _pool_conv_lif_graph(
        average=average, weight_seed=0, lif2_threshold=0.05,
        pool_kernel=(3, 3), pool_stride=(2, 2), pool_padding=(1, 1),
    )
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


@pytest.mark.parametrize("average", [True, False])
def test_spatial_and_cores_modes_agree_on_a_fused_pool_conv_block(
    average: bool,
) -> None:
    graph = _pool_conv_lif_graph(
        average=average, weight_seed=0, lif2_threshold=0.05,
    )
    _run_all_three(graph, cores_list=(3, 4, 5), scalar=False, T=20)


@pytest.mark.parametrize("average", [True, False])
def test_spatial_and_cores_modes_agree_on_a_fused_pool_conv_block_with_padding(
    average: bool,
) -> None:
    graph = _pool_conv_lif_graph(
        average=average, weight_seed=0, lif2_threshold=0.05,
        pool_kernel=(3, 3), pool_stride=(2, 2), pool_padding=(1, 1),
    )
    _run_all_three(graph, cores_list=(3, 4, 5), scalar=False, T=20)


def test_a_conv_core_serving_several_rows_reuses_a_shared_pooled_window_correctly() -> (
    None
):
    """`c_out=4` puts several `lif2` rows, which share the same pooled windows per
    spatial position and differ only by kernel weight, onto shared cores at `cores=3`
    (two populations plus the promoted pool, the minimum)."""
    graph = _pool_conv_lif_graph(c_out=4, weight_seed=0, lif2_threshold=0.05)
    py_out, v_out, _ = _run_both_cores(graph, cores=3, T=20, scalar=False)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert np.any(py_out["output"])


# -- event-driven traversal --------------------------------------------------------


def _self_loop_block_key(graph: PopulationGraph) -> str:
    """The `--pin` block key (`b{index}`, as `lower.py::_block_keys` numbers
    ``graph.blocks``) of the graph's unique self-loop block. Computed because block
    order need not follow source order, and `Block.src`/`.dst` are post-normalize
    population ids (e.g. `"nir.lif@L0"`), not NIR node names."""
    index = next(i for i, b in enumerate(graph.blocks) if b.src == b.dst)
    return f"b{index}"


@pytest.mark.parametrize("cores", [2, 3, 5])
def test_event_driven_output_matches_the_python_fixed_artifact_exactly(
    cores: int,
) -> None:
    """`_gather_event` matches the Python artifact on `Input -> LIF1 -> Affine(weight,
    event-driven) -> LIF2 -> Output`, where the matrix source is a population (`lif1`'s
    binary `fired`), not a boundary. Two populations, so `cores` starts at 2."""
    graph = _event_matrix_between_populations_graph()
    py_out, v_out, _ = _run_both_cores(
        graph, cores=cores, T=10,
        strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE,
    )
    np.testing.assert_array_equal(py_out["output"], v_out["output"])


@pytest.mark.parametrize("cores", [2, 3, 5])
def test_event_driven_self_loop_does_not_read_before_write(cores: int) -> None:
    """The event-driven counterpart of
    `test_a_retimed_self_loop_feeding_a_population_does_not_read_before_write`: with
    `hidden`'s recurrent block (`w_rec`, a binary population source) pinned
    event-driven and `w_out` left at dense-scan, `_gather_event` must establish
    membership before reading, so it never reads depth 0 of a source before this
    timestep writes it."""
    graph = _recurrent_two_population_graph()
    key = _self_loop_block_key(graph)
    py_out, v_out, _ = _run_both_cores(
        graph, cores=cores, T=10,
        strategy_overrides={key: "event-driven"}, profile=_A_PROFILE,
    )
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
