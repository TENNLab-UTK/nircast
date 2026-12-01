"""A pool fused directly onto an input boundary, Verilog target.

`Input -> {Avg,Sum}Pool2d -> Flatten -> Affine -> LIF -> Output`: normalization fuses
the pool into the `Affine`'s block, so its source is the input boundary itself.
`lower.py::_split_fused_pool_blocks` takes the pool's interval for an input boundary
from `analysis.ranges.boundary_source_bound` (`RangeReport.outputs` holds populations
only). With a binary `int` boundary a 1-bit tap into a pool's summation must read as
`0`/`1`, not signed `-1`, at any `event_frac_bits` (`emit.py::_resolve_term_value`);
`hwsim/test_pool_on_input_verilator.py` is the RTL == plan check. Here: lowering works
on both archs, the plan model equals the Python fixed-point artifact, and the cores
resource estimate matches the emitted RTL.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import nir
import numpy as np
import pytest

import nircast
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from tests.test_verilog_lower import _config, _normalized, _real_boundary
from tests.test_verilog_resources import _assert_matches_rtl

T = 30
N_IN = 32


def pool_on_input_graph(*, average: bool, binary: bool, seed: int = 0):
    in_shape, out_n = (2, 4, 4), 3
    rng = np.random.default_rng(seed)
    pooled = (in_shape[0], in_shape[1] // 2, in_shape[2] // 2)
    flat = int(np.prod(pooled))
    pool = (nir.AvgPool2d if average else nir.SumPool2d)(
        kernel_size=np.array([2, 2]), stride=np.array([2, 2]), padding=np.array([0, 0])
    )
    metadata = (
        {"nirx.dtype": "int", "nirx.range": np.array([0, 1])}
        if binary else _real_boundary(N_IN)
    )
    gain = 0.6 if binary else 1.5
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array(in_shape)}, metadata=metadata
                ),
                "pool": pool,
                "flat": nir.Flatten(
                    input_type={"input": np.array(pooled)}, start_dim=0, end_dim=-1
                ),
                "lin": nir.Affine(
                    weight=np.round(rng.normal(size=(out_n, flat)) * gain * 256) / 256,
                    bias=np.round(rng.normal(size=(out_n,)) * 0.1 * 256) / 256,
                ),
                "lif2": nir.LIF(
                    tau=np.full(out_n, 10.0), r=np.ones(out_n),
                    v_leak=np.zeros(out_n), v_threshold=np.full(out_n, 0.3),
                ),
                "output": nir.Output(output_type={"output": np.array([out_n])}),
            },
            edges=[
                ("input", "pool"), ("pool", "flat"), ("flat", "lin"),
                ("lin", "lif2"), ("lif2", "output"),
            ],
        )
    )


def stimulus(binary: bool) -> np.ndarray:
    rng = np.random.default_rng(1)
    if binary:
        return (rng.random((T, N_IN)) < 0.4).astype(np.int64)
    return rng.uniform(-1.5, 1.5, (T, N_IN))


CASES = [(a, b) for a in (True, False) for b in (True, False)]
ARCHS = [("spatial", None), ("cores", 3), ("cores", 5)]


@pytest.mark.parametrize(("average", "binary"), CASES)
def test_plan_model_equals_the_python_artifact(
    average: bool, binary: bool, tmp_path: Path
) -> None:
    graph = pool_on_input_graph(average=average, binary=binary)
    x = stimulus(binary)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = nircast.compile(
            graph, target="python", domain="fixed", frac_bits=8, max_width=48,
            out_dir=tmp_path / "py",
        )
        software = np.asarray(net.run(inputs={"input": x}, reset=True, T=T)["output"])
    assert software.sum() > 0, "the fixture must fire"
    for arch, cores in ARCHS:
        kwargs = {"arch": arch} if cores is None else {"arch": arch, "cores": cores}
        plan = v_lower(graph, _config(), **kwargs)
        out = np.asarray(v_run(plan, {"input": x}, T=T, probe=())["output"])
        np.testing.assert_array_equal(
            out, software.reshape(out.shape), err_msg=f"{arch} {cores}"
        )


@pytest.mark.parametrize(("average", "binary"), CASES)
@pytest.mark.parametrize("cores", [3, 5])
def test_cores_resource_estimate_matches_emitted_rtl(
    average: bool, binary: bool, cores: int
) -> None:
    graph = pool_on_input_graph(average=average, binary=binary)
    plan = v_lower(graph, _config(), arch="cores", cores=cores)
    assert plan.pools, "the pool should be promoted"
    _assert_matches_rtl(plan, (average, binary, cores))


def test_a_core_narrower_than_its_population_history_word_renders() -> None:
    """A core narrower than its population's history word renders.

    `hwsim/fuzz_event.py` seed 236: a memory-realized graded population split over 4
    cores where one core's neurons have a narrower output range (9 bits) than the
    history word (13). `commit_value` is extended to the history word (no node when they
    agree), by the core's own signedness (`tests/test_unsigned_history_word.py`). RTL ==
    plan: `hwsim/test_event_fuzz_verilator.py::test_fuzz_regression_seed`.
    """
    from hwsim.fuzz_event import _PROFILE, random_network

    from nircast.diagnostics import collect
    from nircast.passes.import_ import import_graph
    from nircast.passes.normalize import normalize
    from nircast.targets.base import CompileConfig
    from nircast.targets.verilog.emit import render_modules
    from nircast.targets.verilog.structure import history_realization_by_source

    nir_graph, _info = random_network(236 * 1000 + 1)
    with collect(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = normalize(import_graph(nir_graph))
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=8, max_width=64,
        strategy_overrides={"*": "dense-scan"}, profile=_PROFILE,
    )
    plan = v_lower(graph, config, arch="cores", cores=4)
    graded = [c for c in plan.cores if c.population.startswith("RangedLI")]
    assert history_realization_by_source(plan)[graded[0].population] == "memory"
    assert len({c.output_widths["output"].w for c in graded}) > 1
    render_modules(plan)
    _assert_matches_rtl(plan, "seed 236")
