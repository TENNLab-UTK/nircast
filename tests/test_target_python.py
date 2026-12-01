"""The Python target, executed.

The artifact must match the reference evaluator within tolerance on the corpus,
allocate nothing in the loop, and give an input-less neuron exactly zero.

The differential probes every state of every population at every timestep, so an
internal divergence is caught where it happens rather than levels downstream. Each
network runs under every forced strategy.

`noisy` is compared for determinism, never for value: the reference draws population →
neuron → tap from one generator, while the target draws an `(N, B)` block per
`(population, tap)`.

The fixture set is wider than `NETWORKS`, because nothing in `NETWORKS` produces a
synaptic `MatrixStage` (`hairball()`'s default delay is axonal), so the delay-expanded
matvec would otherwise go untested.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import textwrap
import tracemalloc
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import nir
import numpy as np
import pytest

from nircast.compiler import compile as nircast_compile
from nircast.diagnostics import NircastWarning, collect
from nircast.ir import (
    Edge,
    Evaluator,
    Input,
    Linear,
    MatrixStage,
    NodeGraph,
    Output,
    PopulationGraph,
    PrimitiveNode,
)
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.python.plan import ScalarBlockPlan, ScalarMatrix
from tests.corpus.networks import NETWORKS, hairball, narrowing_source
from tests.corpus.primitives import FiresFirstLIF

TIMESTEPS = 20

#: The graphs the target must reproduce. The two synaptic hairballs are added because
#: the corpus otherwise never builds an expanded matrix.
FIXTURES: dict[str, Callable[[], nir.NIRGraph]] = {
    name: builder for name, builder in sorted(NETWORKS.items()) if name != "scnn"
}
FIXTURES["hairball_synaptic"] = lambda: hairball(delay=(1, 5))
FIXTURES["hairball_synaptic_12"] = lambda: hairball(n=12, delay=(1, 5))

#: Compared for determinism, never for value.
STOCHASTIC = frozenset({"noisy"})


def _graph(name: str) -> PopulationGraph:
    with collect():
        return normalize(import_graph(FIXTURES[name]()))


def _drive(graph: PopulationGraph, steps: int, seed: int) -> dict[str, np.ndarray]:
    """Input for one run, at batch 1 and without the batch axis (the reference's shape).

    Integral where the graph declares an `int` input port: the reference raises on a
    fractional value reaching one (`ops.coerce_literal`), so the oracle would fail.
    """
    rng = np.random.default_rng(seed)
    integral = any(
        decl.dtype.value == "int"
        for population in graph.populations
        for decl in population.specialized.inputs
    )
    return {
        boundary.name: (
            rng.integers(0, 3, (steps, boundary.n)).astype(float)
            if integral
            else rng.random((steps, boundary.n))
        )
        for boundary in graph.inputs()
    }


def _probe_every_state(graph: PopulationGraph) -> list[str]:
    """One probe per state variable of every population, in the user's node names."""
    specs: list[str] = []
    for population in graph.populations:
        member = population.members[0].name
        specs.extend(f"{member}.{decl.name}" for decl in population.specialized.state)
    return specs


def _batched(inputs: dict[str, np.ndarray], batch: int) -> dict[str, np.ndarray]:
    return {name: np.repeat(x[:, :, None], batch, axis=2) for name, x in inputs.items()}


#: warning[stochastic-primitive] (`noisy`) and warning[narrowing-int-port]
#: (`mixed_net`'s `IntegerLIF`) fire unconditionally for these networks.
#: `tests/test_plan.py` checks their content; tests here only want the artifact.
_EXPECTED_COMPILE_WARNINGS = ("stochastic-primitive", "narrowing-int-port")


def _compile(graph: PopulationGraph, tmp_path: Path, **config: Any) -> Any:
    # Never the calibration cache: the chosen strategy must not depend on whether
    # someone ran `nircast calibrate` on this machine.
    config.setdefault("use_calibration", False)
    # A graph may trigger zero, one, or both of `_EXPECTED_COMPILE_WARNINGS`. Only
    # those are swallowed; anything else (e.g. `divide-by-zero-range`, which some
    # callers catch with their own `pytest.warns`) is re-emitted.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", NircastWarning)
        artifact = nircast_compile(graph, out_dir=tmp_path, **config)
    for warning in caught:
        message = str(warning.message)
        if any(f"warning[{code}]" in message for code in _EXPECTED_COMPILE_WARNINGS):
            continue
        warnings.warn_explicit(
            warning.message, warning.category, warning.filename, warning.lineno
        )
    return artifact


def _pins(graph: PopulationGraph, strategy: str) -> dict[str, str]:
    """Force one strategy everywhere, at whichever tier it belongs to.

    ``scalar`` is a population decision and ``sparse``/``dense`` are kernel ones, so
    forcing a kernel also pins the tier to `array`; otherwise the wildcard is filtered
    out at the population tier and the cost model (which picks scalar for this corpus)
    decides instead.
    """
    if strategy == "scalar":
        return {"*": "scalar"}
    pins = {"*": "array"}
    pins.update({f"b{index}": strategy for index in range(len(graph.blocks))})
    return pins


# -- convolution and pooling --------------------------------------------


def test_the_scnn_artifact_matches_the_reference(tmp_path: Path) -> None:
    """`scnn` matches the reference evaluator exactly, on outputs and every state.

    Only `array` is forced: a population fed by a spatial stage is array-only (there is
    no scalar codegen for Conv1d/Conv2d/SumPool2d/AvgPool2d).
    """
    from tests.corpus.networks import scnn

    with collect():
        graph = normalize(import_graph(scnn()))
    inputs = _drive(graph, TIMESTEPS, seed=17)
    probes = _probe_every_state(graph)

    reference = Evaluator(graph, seed=1)
    expected = reference.run(dict(inputs), reset=True)

    network = _compile(graph, tmp_path, batch=1, strategy_overrides={"*": "array"})
    actual = network.run(_batched(inputs, 1), reset=True, probe=probes)

    for port, values in expected.items():
        np.testing.assert_allclose(
            actual[port][..., 0], np.asarray(values), rtol=1e-9, atol=1e-12,
            err_msg=f"scnn: output {port}",
        )
    for spec in probes:
        node, _, variable = spec.rpartition(".")
        where = graph.identity_map()[node]
        live = reference.state[where[0]][variable]
        np.testing.assert_allclose(
            actual[spec][-1, :, 0], np.asarray(live[where[1]:where[2]], dtype=float),
            rtol=1e-9, atol=1e-12, err_msg=f"scnn: final {spec}",
        )


def test_the_scnn_artifact_matches_at_batch_four(tmp_path: Path) -> None:
    """The im2col+GEMM kernel agrees at batch 4."""
    from tests.corpus.networks import scnn

    with collect():
        graph = normalize(import_graph(scnn()))
    inputs = _drive(graph, TIMESTEPS, seed=21)

    network = _compile(graph, tmp_path, batch=4, strategy_overrides={"*": "array"})
    actual = network.run(_batched(inputs, 4), reset=True)

    reference = Evaluator(graph, seed=1)
    expected = reference.run(dict(inputs), reset=True)
    for port, values in expected.items():
        for column in range(4):
            np.testing.assert_allclose(
                actual[port][..., column], np.asarray(values), rtol=1e-9, atol=1e-12,
                err_msg=f"scnn: output {port}, batch column {column}",
            )


def test_the_scnn_loop_allocates_nothing(tmp_path: Path) -> None:
    """`ConvKernel`/`PoolKernel`'s padded and im2col scratch buffers are allocated once
    in `__init__`, never inside the loop.
    """
    from tests.corpus.networks import scnn

    with collect():
        graph = normalize(import_graph(scnn()))
    inputs = _drive(graph, TIMESTEPS, seed=5)
    network = _compile(
        graph, tmp_path, batch=1, mode="release", strategy_overrides={"*": "array"}
    )
    batched = _batched(inputs, 1)
    network.run(batched, reset=True)  # warm up

    tracemalloc.start()
    try:
        before = _numpy_snapshot()
        outputs = network.run(batched, reset=True)
        after = _numpy_snapshot()
        growth = [
            entry for entry in after.compare_to(before, "lineno") if entry.size_diff > 0
        ]
    finally:
        tracemalloc.stop()

    expected = sum(array.nbytes for array in outputs.values())
    total = sum(entry.size_diff for entry in growth)
    assert total <= expected, (
        f"the loop allocated {total - expected} bytes beyond the output arrays: "
        f"{[str(entry) for entry in growth]}"
    )


def _spatial_graph(stage: Any, in_shape: tuple[int, ...]) -> PopulationGraph:
    """One spatial stage, boundary to boundary, no population.

    Built directly rather than through `import_graph`, so `Conv1dStage`/`Conv2dStage`'s
    `groups` handling and `_check_groups`'s validation can be tested on stage
    combinations no corpus network uses.
    """
    from nircast.ir.populations import Block, Boundary

    n_in = int(np.prod(in_shape))
    n_out = int(np.prod(stage.out_shape))
    boundaries = (
        Boundary(name="in", kind="input", shape=in_shape, dtype=None, range=None),
        Boundary(
            name="out", kind="output", shape=stage.out_shape, dtype=None, range=None
        ),
    )
    blocks = (Block("in", "output", "out", "input", (stage,), n_in, n_out),)
    return PopulationGraph((), boundaries, blocks)


def _check_spatial(
    name: str, stage: Any, in_shape: tuple[int, ...], tmp_path: Path
) -> None:
    graph = _spatial_graph(stage, in_shape)
    values = np.random.default_rng(4).normal(size=int(np.prod(in_shape)))

    expected = Evaluator(graph, seed=1).step({"in": values.tolist()})["out"]
    network = _compile(graph, tmp_path, strategy_overrides={"*": "array"})
    actual = network.step({"in": values})["out"]
    np.testing.assert_allclose(
        actual[..., 0], np.asarray(expected), rtol=1e-9, atol=1e-12, err_msg=name
    )


def test_conv1d_matches_the_reference(tmp_path: Path) -> None:
    """No corpus network reaches `Conv1dStage`; `scnn` is 2-D throughout."""
    from nircast.ir.populations import Conv1dStage

    rng = np.random.default_rng(1)
    channels_in, channels_out, taps = 3, 2, 3
    weight = rng.normal(size=(channels_out, channels_in, taps))
    bias = rng.normal(size=channels_out)
    stage = Conv1dStage(
        in_shape=(channels_in, 10), out_shape=(channels_out, 10), weight=weight,
        bias=bias, stride=(1,), padding=((1, 1),), dilation=(1,), groups=1,
    )
    _check_spatial("conv1d", stage, (channels_in, 10), tmp_path)


def test_avgpool2d_matches_the_reference(tmp_path: Path) -> None:
    """No corpus network reaches `AvgPool2dStage`; `scnn` only builds `SumPool2d`."""
    from nircast.ir.populations import AvgPool2dStage

    stage = AvgPool2dStage(
        in_shape=(2, 4, 4), out_shape=(2, 2, 2), kernel_size=(2, 2), stride=(2, 2),
        padding=((0, 0), (0, 0)),
    )
    _check_spatial("avgpool2d", stage, (2, 4, 4), tmp_path)


def test_dilated_conv2d_matches_the_reference(tmp_path: Path) -> None:
    """Dilation is supported; `scnn`'s `Conv2d` uses `dilation=1`."""
    from nircast.ir.populations import Conv2dStage

    rng = np.random.default_rng(2)
    weight = rng.normal(size=(2, 2, 3, 3))
    bias = rng.normal(size=2)
    stage = Conv2dStage(
        in_shape=(2, 9, 9), out_shape=(2, 5, 5), weight=weight, bias=bias,
        stride=(1, 1), padding=((0, 0), (0, 0)), dilation=(2, 2), groups=1,
    )
    _check_spatial("dilated_conv2d", stage, (2, 9, 9), tmp_path)


def test_overlapping_pool_matches_the_reference(tmp_path: Path) -> None:
    """`stride < kernel_size`: `scnn`'s pools are non-overlapping."""
    from nircast.ir.populations import SumPool2dStage

    stage = SumPool2dStage(
        in_shape=(2, 5, 5), out_shape=(2, 3, 3), kernel_size=(3, 3), stride=(1, 1),
        padding=((0, 0), (0, 0)),
    )
    _check_spatial("overlapping_pool", stage, (2, 5, 5), tmp_path)


def test_asymmetric_same_padding_matches_the_reference(tmp_path: Path) -> None:
    """PyTorch's `padding='same'` with an even kernel pads one more pixel on the high
    (right/bottom) side, so `padding` carries a ``(low, high)`` pair per dimension.
    """
    from nircast.ir.populations import Conv2dStage

    rng = np.random.default_rng(3)
    weight = rng.normal(size=(2, 2, 4, 4))  # even kernel -> pad (1, 2) per side
    bias = rng.normal(size=2)
    stage = Conv2dStage(
        in_shape=(2, 6, 6), out_shape=(2, 6, 6), weight=weight, bias=bias,
        stride=(1, 1), padding=((1, 2), (1, 2)), dilation=(1, 1), groups=1,
    )
    _check_spatial("asymmetric_same", stage, (2, 6, 6), tmp_path)


def test_grouped_conv2d_matches_the_reference(tmp_path: Path) -> None:
    """`groups > 1` (fully depthwise: `groups == channels_in == channels_out`), at the
    stage/lowering layer directly.
    """
    from nircast.ir.populations import Conv2dStage

    rng = np.random.default_rng(0)
    channels, groups, taps = 4, 4, 3
    weight = rng.normal(size=(channels, channels // groups, taps, taps))
    bias = rng.normal(size=channels)
    stage = Conv2dStage(
        in_shape=(channels, 5, 5), out_shape=(channels, 5, 5), weight=weight,
        bias=bias, stride=(1, 1), padding=((1, 1), (1, 1)), dilation=(1, 1),
        groups=groups,
    )
    _check_spatial("grouped_conv2d", stage, (channels, 5, 5), tmp_path)


# -- matches the reference evaluator within tolerance ----------------------------------


@pytest.mark.parametrize("name", sorted(FIXTURES))
@pytest.mark.parametrize("strategy", ["sparse", "dense", "scalar"])
def test_the_artifact_matches_the_reference(
    name: str, strategy: str, tmp_path: Path
) -> None:
    """Outputs and every state variable match the reference.

    `rtol=1e-9` is a tolerance for potentials and exactness for spikes: a flipped spike
    is a difference of 1.

    Each strategy is forced in turn: the two array kernels and the scalar body.
    """
    graph = _graph(name)
    inputs = _drive(graph, TIMESTEPS, seed=17)
    probes = _probe_every_state(graph)

    reference = Evaluator(graph, seed=1)
    expected = reference.run(dict(inputs), reset=True)

    network = _compile(
        graph, tmp_path, batch=1, strategy_overrides=_pins(graph, strategy)
    )
    actual = network.run(_batched(inputs, 1), reset=True, probe=probes)

    if name in STOCHASTIC:
        assert set(expected) <= set(actual)
        return

    for port, values in expected.items():
        np.testing.assert_allclose(
            actual[port][..., 0], np.asarray(values), rtol=1e-9, atol=1e-12,
            err_msg=f"{name}/{strategy}: output {port}",
        )
    for spec in probes:
        # `rpartition`, not `partition`: flattening joins hierarchy with `.`,
        # so `outer.level1.lif.v` is the node `outer.level1.lif` and its `v`.
        node, _, variable = spec.rpartition(".")
        where = graph.identity_map()[node]
        live = reference.state[where[0]][variable]
        np.testing.assert_allclose(
            actual[spec][-1, :, 0], np.asarray(live[where[1]:where[2]], dtype=float),
            rtol=1e-9, atol=1e-12, err_msg=f"{name}/{strategy}: final {spec}",
        )


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_run_equals_a_loop_of_steps(name: str, tmp_path: Path) -> None:
    """The artifact emits the timestep twice (over locals in `run`'s loop, and over
    `self.` in `step`); both execute the same operations in the same order, so they
    must agree bit for bit.
    """
    graph = _graph(name)
    inputs = _drive(graph, TIMESTEPS, seed=5)
    network = _compile(graph, tmp_path, batch=1, seed=99)

    whole = network.run(_batched(inputs, 1), reset=True, seed=99)
    network.reset(seed=99)
    frames = [
        network.step({name: x[t][:, None] for name, x in inputs.items()} or None)
        for t in range(TIMESTEPS)
    ]
    for port, values in whole.items():
        stacked = np.stack([frame[port] for frame in frames])
        assert np.array_equal(values, stacked), f"{name}: {port} diverges"


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_a_batch_of_identical_samples_equals_batch_one(
    name: str, tmp_path: Path
) -> None:
    """Generated code is correct for any runtime batch size.

    The reference has no batch axis, so `B > 1` has no independent oracle; batching
    must not couple lanes, and a wrong broadcast in the batch dimension fails here.
    """
    graph = _graph(name)
    inputs = _drive(graph, TIMESTEPS, seed=11)
    if name in STOCHASTIC:
        pytest.skip("batch-size independence is not promised for stochastic taps")

    one = _compile(graph, tmp_path / "b1", batch=1)
    four = _compile(graph, tmp_path / "b4", batch=4)
    one = one.run(_batched(inputs, 1), reset=True)
    four = four.run(_batched(inputs, 4), reset=True)
    for port, values in one.items():
        for lane in range(4):
            assert np.array_equal(four[port][..., lane], values[..., 0])


# -- the empty-row test ----------------------------------------------------------------


def test_an_input_less_neuron_receives_exactly_zero(tmp_path: Path) -> None:
    """An input-less neuron's current is exactly zero.

    `np.add.reduceat` on an empty segment returns `prod[indptr[i]]`, a neighbouring
    neuron's current, not 0. Normalization adds the `input_less` neuron so the corpus
    contains one.
    """
    graph = _graph("input_less")
    inputs = _drive(graph, TIMESTEPS, seed=2)
    block = next(b for b in graph.blocks if b.has_empty_rows)
    stage = block.stages[0]
    assert isinstance(stage, MatrixStage)
    empty = int(np.flatnonzero(np.diff(stage.indptr) == 0)[0])

    network = _compile(
        graph, tmp_path, batch=1, strategy_overrides={"b0": "sparse"}
    )
    member = graph.populations[0].members[0].name
    traces = network.run(_batched(inputs, 1), reset=True, probe=[f"{member}.v"])

    assert np.all(traces[f"{member}.v"][:, empty, 0] == 0.0), (
        "a neuron with no incoming connection integrates exactly nothing"
    )
    assert np.any(traces[f"{member}.v"][:, :, 0] != 0.0), "not vacuous"


def test_reduceat_is_wrong_without_the_padding() -> None:
    """Without padding, `reduceat` gives the wrong answer for an empty row."""
    data = np.array([[2.0], [3.0], [5.0]])
    unpadded = np.array([0, 2, 2])  # row 1 is empty
    assert np.add.reduceat(data, unpadded, axis=0)[1, 0] == 5.0, (
        "the neighbouring value, not zero — this is the bug"
    )
    padded = np.array([0, 2, 3])
    with_zero = np.array([[2.0], [3.0], [0.0], [5.0]])
    assert np.add.reduceat(with_zero, padded, axis=0)[1, 0] == 0.0


# -- the zero-allocation rule ----------------------------------------------------------


def _census(network: Any) -> dict[str, tuple[int, int]]:
    """Object identity and data pointer for every buffer the compiler allocated."""
    return {
        buffer.name: (
            id(getattr(network, buffer.name)),
            getattr(network, buffer.name).__array_interface__["data"][0],
        )
        for buffer in network.plan.buffers
    }


def test_the_loop_rebinds_no_buffer(tmp_path: Path) -> None:
    """Array identities are stable across iterations.

    This localizes a failure to the rebound buffer, but proves only stability, not the
    absence of allocation.
    """
    graph = _graph("srnn")
    inputs = _drive(graph, TIMESTEPS, seed=8)
    network = _compile(graph, tmp_path, batch=1, mode="release")

    before = _census(network)
    network.run(_batched(inputs, 1), reset=True)
    assert _census(network) == before


def test_the_loop_allocates_nothing(tmp_path: Path) -> None:
    """No numpy allocation inside the loop.

    A temporary created and discarded in the loop rebinds nothing, so stability is not
    enough. `np.lib.tracemalloc_domain` sees numpy data buffers but not views, so ring
    windows and gather slices cost nothing.

    Release mode, because debug-mode integrality checks allocate.
    """
    graph = _graph("hairball_synaptic")
    inputs = _drive(graph, TIMESTEPS, seed=9)
    network = _compile(graph, tmp_path, batch=1, mode="release")
    batched = _batched(inputs, 1)
    network.run(batched, reset=True)  # warm up: first-touch pages, no measurement

    tracemalloc.start()
    try:
        before = _numpy_snapshot()
        outputs = network.run(batched, reset=True)
        after = _numpy_snapshot()
        growth = [
            entry for entry in after.compare_to(before, "lineno") if entry.size_diff > 0
        ]
    finally:
        tracemalloc.stop()

    expected = sum(array.nbytes for array in outputs.values())
    total = sum(entry.size_diff for entry in growth)
    assert total <= expected, (
        f"the loop allocated {total - expected} bytes beyond the output arrays: "
        f"{[str(entry) for entry in growth]}"
    )


def _numpy_snapshot() -> tracemalloc.Snapshot:
    return tracemalloc.take_snapshot().filter_traces(
        [tracemalloc.DomainFilter(True, np.lib.tracemalloc_domain)]
    )


def test_every_ufunc_in_the_timestep_writes_through_out(tmp_path: Path) -> None:
    """Every numpy call in `step()` either supplies ``out=`` or writes into a buffer it
    was handed. `step()` is the whole timestep with no pre-loop allocation, so
    intercepting numpy for a few steps checks the calls directly.
    """
    graph = _graph("biased_delay")
    inputs = _drive(graph, TIMESTEPS, seed=4)
    # Pinned to array: a scalar body makes almost no numpy calls, so it would pass
    # with nothing to inspect. Scalar allocation is checked separately below.
    network = _compile(
        graph,
        tmp_path,
        batch=1,
        mode="release",
        strategy_overrides=_pins(graph, "sparse"),
    )

    module = network.artifact_module
    recorder = _Recorder(module.np)
    module.np = recorder
    try:
        for step in range(3):
            network.step({name: x[step][:, None] for name, x in inputs.items()} or None)
    finally:
        module.np = recorder.real

    assert recorder.calls, "not vacuous: the timestep called numpy"
    assert not recorder.allocating, (
        f"these calls returned a fresh array: {sorted(set(recorder.allocating))}"
    )


#: Calls that write into a buffer the caller supplied, so they need no ``out=``.
_WRITES_IN_PLACE = frozenset({"copyto", "asarray", "array_equal", "rint"})


class _Recorder:
    """A numpy stand-in that records whether each call was given somewhere to write."""

    def __init__(self, real: Any) -> None:
        self.real = real
        self.calls: list[str] = []
        self.allocating: list[str] = []

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self.real, name)
        if not callable(attribute):
            return attribute
        return _Call(name, attribute, self)


class _Call:
    def __init__(self, name: str, real: Any, recorder: _Recorder) -> None:
        self._name = name
        self._real = real
        self._recorder = recorder

    def __getattr__(self, name: str) -> Any:
        # `np.add.reduceat`: a method on a ufunc, recorded under its own name.
        return _Call(f"{self._name}.{name}", getattr(self._real, name), self._recorder)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._recorder.calls.append(self._name)
        if kwargs.get("out") is None and self._name not in _WRITES_IN_PLACE:
            self._recorder.allocating.append(self._name)
        return self._real(*args, **kwargs)


# -- the artifact ----------------------------------------------------------------------


_STANDALONE = """
import sys

assert "nircast" not in sys.modules, "nircast was imported before the artifact"
sys.path.insert(0, {directory!r})

import numpy as np
from net import Network

assert "nircast" not in sys.modules, "importing the artifact pulled in nircast"

x = np.load({inputs!r})
sim = Network(batch=1)
out = sim.run({{"input": x}}, reset=True)
np.save({result!r}, out[{port!r}])
"""


def test_the_artifact_runs_where_nircast_was_never_imported(tmp_path: Path) -> None:
    """The artifact runs in a subprocess where `nircast` was never imported.

    Checked before and after the import, so the test cannot pass because something
    imported `nircast` transitively.
    """
    graph = _graph("lif_chain")
    inputs = _drive(graph, TIMESTEPS, seed=6)
    port = graph.outputs()[0].name
    network = _compile(graph, tmp_path / "build", batch=1)
    expected = network.run(_batched(inputs, 1), reset=True)[port]

    array = tmp_path / "x.npy"
    np.save(array, _batched(inputs, 1)["input"])
    result = tmp_path / "y.npy"
    script = tmp_path / "standalone.py"
    script.write_text(
        _STANDALONE.format(
            directory=str(tmp_path / "build"),
            inputs=str(array),
            result=str(result),
            port=port,
        )
    )
    completed = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert np.array_equal(np.load(result), expected)


def test_the_artifact_does_not_import_nircast() -> None:
    """No `nircast` import in the source, so a failure names the import."""
    graph = _graph("mixed_net")
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        network = _compile(graph, Path(directory), batch=1)
        source = Path(network.artifact_path).read_text()
    imports = [line for line in source.splitlines() if line.startswith("import ")]
    # `math` joins `os` as a standard-library import when a scalar population needs a
    # helper; what matters is that `nircast` is nowhere in the source.
    assert set(imports) <= {"import os", "import math as _math", "import numpy as np"}
    statements = [
        line
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) and "nircast" in line
    ]
    assert not statements, statements


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_two_compiles_of_one_graph_are_byte_identical(
    name: str, tmp_path: Path
) -> None:
    """Codegen is deterministic.

    Catches set or dict iteration order leaking into a buffer name or statement order.
    The `.npz` is excluded: it is a zip, and zips carry timestamps.
    """
    graph = _graph(name)
    first = _compile(graph, tmp_path / "a", batch=1)
    second = _compile(graph, tmp_path / "b", batch=1)
    assert (
        Path(first.artifact_path).read_text()
        == Path(second.artifact_path).read_text()
    )
    assert (tmp_path / "a" / "net.plan.json").read_text() == (
        tmp_path / "b" / "net.plan.json"
    ).read_text()


def test_the_plan_json_digests_match_the_npz(tmp_path: Path) -> None:
    """A stale `.npz` beside a newer `net.py` must be detectable, not silently wrong."""
    from nircast.targets.python.plan import digest

    graph = _graph("srnn")
    _compile(graph, tmp_path, batch=1)
    document = json.loads((tmp_path / "net.plan.json").read_text())
    stored = np.load(tmp_path / "net.npz")

    checked = 0
    for entry in _array_entries(document):
        assert entry["array"] in stored.files
        assert digest(stored[entry["array"]]) == entry["sha256"]
        checked += 1
    assert checked == len(stored.files), "every array is accounted for"


def test_the_plan_json_is_not_a_runtime_dependency(tmp_path: Path) -> None:
    """Delete it and the artifact still runs on numpy alone."""
    graph = _graph("lif_chain")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=3), 1)
    network = _compile(graph, tmp_path, batch=1)
    expected = network.run(inputs, reset=True)

    (tmp_path / "net.plan.json").unlink()
    again = _compile(graph, tmp_path, batch=1)
    (tmp_path / "net.plan.json").unlink()
    assert np.array_equal(again.run(inputs, reset=True)["output"], expected["output"])


def _array_entries(document: object) -> Iterator[dict[str, Any]]:
    if isinstance(document, dict):
        if "array" in document and "sha256" in document:
            yield document
            return
        for value in document.values():
            yield from _array_entries(value)
    elif isinstance(document, list):
        for value in document:
            yield from _array_entries(value)


# -- stochastic primitives -------------------------------------------------------------


def test_a_seeded_run_repeats_and_two_seeds_disagree(tmp_path: Path) -> None:
    """A seeded run repeats on one machine, and two seeds disagree.

    The second half keeps the first from passing on a `uniform()` that returns a
    constant.
    """
    graph = _graph("noisy")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=12), 1)
    network = _compile(graph, tmp_path, batch=1)

    first = network.run(inputs, reset=True, seed=7)["output"]
    second = network.run(inputs, reset=True, seed=7)["output"]
    other = network.run(inputs, reset=True, seed=8)["output"]

    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_a_seed_without_a_reset_is_refused(tmp_path: Path) -> None:
    """Reseeding mid-run would silently discontinue the stream."""
    graph = _graph("noisy")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=13), 1)
    network = _compile(graph, tmp_path, batch=1)
    with pytest.raises(ValueError, match="unsupported-option"):
        network.run(inputs, reset=False, seed=3)


class _CountingGenerator:
    """Wraps a `Generator` to count `.random()` calls, for `rng_chunk` below.

    `numpy.random.Generator` is a Cython type that rejects a patched `.random`, so the
    whole object is wrapped. `run()`/`step()` only read `self._rng_<key>_<tap>`, so
    swapping it after a manual `reset()` and before a `reset=False` run intercepts
    every draw.
    """

    def __init__(self, real: np.random.Generator) -> None:
        self._real = real
        self.calls = 0

    def random(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self._real.random(*args, **kwargs)


def test_rng_chunk_amortizes_the_draw_calls(tmp_path: Path) -> None:
    """`T` calls per tap become `ceil(T / chunk)`, not one per timestep."""
    graph = _graph("noisy")
    steps = 50
    chunk = 8
    inputs = _batched(_drive(graph, steps, seed=30), 1)
    network = _compile(graph, tmp_path, batch=1, rng_chunk=chunk)

    network.reset(seed=1)
    taps = [(p.key, tap) for p in network.plan.populations for tap in range(p.rng_taps)]
    assert taps, "not vacuous: noisy has rng taps"
    counters = []
    for key, tap in taps:
        attr = f"_rng_{key}_{tap}"
        counter = _CountingGenerator(getattr(network, attr))
        setattr(network, attr, counter)
        counters.append(counter)

    network.run(inputs, reset=False, T=steps)
    assert all(c.calls == math.ceil(steps / chunk) for c in counters)


def test_rng_chunk_size_does_not_affect_the_stream(tmp_path: Path) -> None:
    """`rng_chunk` is a speed knob only: it does not change the stream.

    Sweeps chunk sizes smaller than, larger than, and not evenly dividing `TIMESTEPS`,
    plus `chunk=1`.
    """
    graph = _graph("noisy")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=31), 1)
    baseline: np.ndarray | None = None
    for chunk in (1, 3, 7, 256):
        network = _compile(
            graph, tmp_path / f"chunk{chunk}", batch=1, rng_chunk=chunk
        )
        result = network.run(inputs, reset=True, seed=99)["output"]
        if baseline is None:
            baseline = result
        else:
            assert np.array_equal(result, baseline), f"chunk={chunk} disagrees"


def test_rng_chunking_still_allocates_nothing(tmp_path: Path) -> None:
    """The conditionally refilled rng block allocates nothing in the loop.

    `chunk=4` over `TIMESTEPS=20` crosses several chunk boundaries, so the refill and
    plain-read branches both run; `Generator.random(out=...)` writes into the
    preallocated block.

    Measured over a `reset=False` continuation, since `reset()` rebuilds each
    `(population, tap)`'s `Generator`, a one-time allocation outside the loop.
    """
    graph = _graph("noisy")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=32), 1)
    network = _compile(graph, tmp_path, batch=1, mode="release", rng_chunk=4)
    network.run(inputs, reset=True)  # warm up: first-touch pages, no measurement

    tracemalloc.start()
    try:
        before = _numpy_snapshot()
        outputs = network.run(inputs, reset=False)
        after = _numpy_snapshot()
        growth = [
            entry for entry in after.compare_to(before, "lineno") if entry.size_diff > 0
        ]
    finally:
        tracemalloc.stop()

    expected = sum(array.nbytes for array in outputs.values())
    total = sum(entry.size_diff for entry in growth)
    assert total <= expected, (
        f"the loop allocated {total - expected} bytes beyond the output arrays: "
        f"{[str(entry) for entry in growth]}"
    )


# -- narrowing into an int port --------------------------------------------------------


def _narrowing_graph() -> PopulationGraph:
    with collect():
        return normalize(import_graph(narrowing_source()))


@pytest.mark.parametrize("strategy", ["array", "scalar"])
def test_a_debug_build_raises_on_a_genuinely_fractional_source(
    tmp_path: Path, strategy: str
) -> None:
    """The check is debug-only, but must fire.

    `narrowing_source`'s weight is integral (`error[fractional-weight]` checks that at
    compile time), so the only source of a fraction is the undeclared-dtype real
    boundary.
    """
    graph = _narrowing_graph()
    network = _compile(
        graph, tmp_path, mode="debug", strategy_overrides={"*": strategy}
    )
    with pytest.raises(ValueError, match="error\\[non-integral-source\\]"):
        network.step({"input": [2.7]})


@pytest.mark.parametrize("strategy", ["array", "scalar"])
def test_a_release_build_rounds_rather_than_truncates(
    tmp_path: Path, strategy: str
) -> None:
    """`mode` gates checks, never numerics: release must round, not truncate toward
    zero. `round(2.7) == 3` but `int(2.7) == 2`, and `round(-2.7) == -3`, not `-2`.
    """
    graph = _narrowing_graph()
    network = _compile(
        graph,
        tmp_path,
        mode="release",
        probes=["integer.v"],
        strategy_overrides={"*": strategy},
    )
    positive = network.step({"input": [2.7]}, probe=["integer.v"])
    assert positive["integer.v"] == pytest.approx([3])

    network.reset()
    negative = network.step({"input": [-2.7]}, probe=["integer.v"])
    assert negative["integer.v"] == pytest.approx([-3])

    # An integral drive is unchanged either way.
    network.reset()
    exact = network.step({"input": [4.0]}, probe=["integer.v"])
    assert exact["integer.v"] == pytest.approx([4])


# -- the runtime API -------------------------------------------------------------------


def test_run_continues_where_step_left_off(tmp_path: Path) -> None:
    """`reset` is keyword-only and required, so continuing is a decision."""
    graph = _graph("lif_chain")
    inputs = _drive(graph, 2 * TIMESTEPS, seed=14)
    network = _compile(graph, tmp_path, batch=1)

    whole = network.run(_batched(inputs, 1), reset=True)["output"]
    head = {name: x[:TIMESTEPS] for name, x in inputs.items()}
    tail = {name: x[TIMESTEPS:] for name, x in inputs.items()}
    network.run(_batched(head, 1), reset=True)
    rest = network.run(_batched(tail, 1), reset=False)["output"]
    assert np.array_equal(rest, whole[TIMESTEPS:])


def test_reset_returns_the_registers_to_their_init_values(tmp_path: Path) -> None:
    graph = _graph("srnn")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=15), 1)
    network = _compile(graph, tmp_path, batch=1)
    first = network.run(inputs, reset=True)["output"]
    assert network.t == TIMESTEPS
    assert np.array_equal(network.run(inputs, reset=True)["output"], first)


def test_a_bare_array_works_when_the_graph_has_one_input(tmp_path: Path) -> None:
    graph = _graph("lif_chain")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=16), 1)
    network = _compile(graph, tmp_path, batch=1)
    assert np.array_equal(
        network.run(inputs["input"], reset=True)["output"],
        network.run(inputs, reset=True)["output"],
    )


def test_shape_agreement_is_by_element_count(tmp_path: Path) -> None:
    """A `(T, N)` drive is a `(T, N, 1)` one at batch 1."""
    graph = _graph("lif_chain")
    inputs = _drive(graph, TIMESTEPS, seed=18)
    network = _compile(graph, tmp_path, batch=1)
    assert np.array_equal(
        network.run(inputs, reset=True)["output"],
        network.run(_batched(inputs, 1), reset=True)["output"],
    )


@pytest.mark.parametrize(
    ("supplied", "code"),
    [
        ({"nope": np.zeros((3, 4, 1))}, "unknown-boundary"),
        (None, "unknown-boundary"),
        ({"input": np.zeros((3, 9, 1))}, "shape-mismatch"),
    ],
)
def test_a_caller_error_carries_its_code(
    supplied: object, code: str, tmp_path: Path
) -> None:
    """The artifact cannot import `nircast`, so the code travels in the message text.

    The spelling matches the reference's, so one script can drive both objects and
    compare failures as well as values.
    """
    network = _compile(_graph("lif_chain"), tmp_path, batch=1)
    with pytest.raises(ValueError, match=code):
        network.run(supplied, reset=True, T=3)


def test_a_free_running_graph_needs_an_explicit_length(tmp_path: Path) -> None:
    """A graph with no input needs `T=`, and forgetting it is `missing-steps`.
    """
    graph = _free_running()
    network = _compile(graph, tmp_path, batch=1)
    with pytest.raises(ValueError, match="missing-steps"):
        network.run(reset=True)
    assert network.run(reset=True, T=7)["output"].shape == (7, 2, 1)


def _free_running() -> PopulationGraph:
    """One population with a bias and no input boundary at all."""
    from nirx.semantics import DEFAULT, resolve

    from nircast.ir import Block, Boundary, MatrixStage, Member, Population

    lif = resolve(DEFAULT)["LIF"].primitive
    from nircast.analysis import fold

    bound = {"tau": 20.0, "r": 1.0, "v_leak": 0.0, "v_threshold": 1.0, "v_reset": 0.0}
    population = Population(
        id="nir.lif@L0",
        primitive=lif,
        specialized=fold(lif, bound),
        level=0,
        n=2,
        members=(Member("reservoir", (), 0, (2,)),),
        params=dict(bound),
        init={decl.name: decl.init for decl in lif.state},
    )
    feedback = MatrixStage(
        n_out=2,
        n_in=2,
        indptr=np.array([0, 1, 2]),
        indices=np.array([0, 1]),
        data=np.array([0.5, 0.5]),
        bias=np.array([0.4, 0.4]),
    )
    return PopulationGraph(
        (population,),
        (Boundary(name="output", kind="output", shape=(2,)),),
        (
            Block(
                "nir.lif@L0", "output", "nir.lif@L0", "input", (feedback,), 2, 2
            ),
            Block("nir.lif@L0", "output", "output", "input", (), 2, 2),
        ),
    )


# -- probes ----------------------------------------------------------------------------


def test_the_probe_grammar_resolves_the_three_spellings(tmp_path: Path) -> None:
    """Probes use the user's original node names, not population indices."""
    graph = _graph("lif_chain")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=19), 1)
    node = graph.populations[0].members[0].name
    network = _compile(graph, tmp_path, batch=1)

    traces = network.run(
        inputs, reset=True, probe=[node, f"{node}.v", f"{node}.fired"]
    )
    n = graph.populations[0].n
    assert traces[node].shape == (TIMESTEPS, n, 1)
    assert traces[f"{node}.fired"].dtype == np.bool_
    # `"node"` is the default output port, so the two agree.
    assert np.array_equal(traces[node], traces["output"])


def test_probing_something_that_does_not_exist_says_what_does(tmp_path: Path) -> None:
    graph = _graph("lif_chain")
    node = graph.populations[0].members[0].name
    network = _compile(graph, tmp_path, batch=1)
    inputs = _batched(_drive(graph, 2, seed=20), 1)

    with pytest.raises(ValueError, match="unknown-probe"):
        network.run(inputs, reset=True, probe=["nosuchnode"])
    with pytest.raises(ValueError, match="unknown-probe"):
        network.run(inputs, reset=True, probe=[f"{node}.nosuchname"])


def test_fired_is_an_error_on_a_non_spiking_primitive(tmp_path: Path) -> None:
    """A non-spiking primitive has no raster, so asking for one is a bug."""
    graph = _graph("srnn")
    non_spiking = next(
        population
        for population in graph.populations
        if population.specialized.fired is None
    )
    network = _compile(graph, tmp_path, batch=1)
    inputs = _batched(_drive(graph, 2, seed=21), 1)
    with pytest.raises(ValueError, match="unknown-probe"):
        network.run(
            inputs, reset=True, probe=[f"{non_spiking.members[0].name}.fired"]
        )


def test_a_probe_reaches_the_same_values_as_the_reference(tmp_path: Path) -> None:
    """The probe surface and the reference's live `.state` view agree.
    """
    graph = _graph("srnn")
    inputs = _drive(graph, TIMESTEPS, seed=22)
    reference = Evaluator(graph, seed=1)
    reference.run(dict(inputs), reset=True)

    network = _compile(graph, tmp_path, batch=1)
    population = graph.populations[0]
    node = population.members[0].name
    traces = network.run(_batched(inputs, 1), reset=True, probe=[f"{node}.v"])
    np.testing.assert_allclose(
        traces[f"{node}.v"][-1, :, 0],
        np.asarray(reference.state[population.id]["v"], dtype=float),
        rtol=1e-9,
        atol=1e-12,
    )


# -- the emitted source ----------------------------------------------------------------


def test_folded_constants_are_visible_in_the_source(tmp_path: Path) -> None:
    """Folded constants appear in the source.

    Scalars inline as literals so folding is visible, and the peephole removes
    `np.multiply(1.0, i, out=t0)`-style noise.
    """
    graph = _graph("lif_chain")
    network = _compile(graph, tmp_path, batch=1)
    source = Path(network.artifact_path).read_text()

    assert "0.05" in source, "1/tau folded to a literal and is in the source"
    assert "np.multiply(1.0," not in source, "the peephole removed the unit resistance"

    # Array mode emits `np.multiply(0.951, v, out=t0)` with the infix spelling in a
    # comment above it; a scalar statement is already infix. Both are checked.
    assert "_zv" in source, "scalar mode emits infix statements that need no gloss"
    forced = _compile(
        graph, tmp_path / "array", batch=1, strategy_overrides={"*": "array"}
    )
    array_source = Path(forced.artifact_path).read_text()
    assert "# _t_p0" in array_source, "array mode annotates each emitted line"


def test_the_source_is_valid_python_and_says_where_it_came_from(
    tmp_path: Path,
) -> None:
    graph = _graph("mixed_net")
    network = _compile(graph, tmp_path, batch=1)
    source = Path(network.artifact_path).read_text()
    compile(source, "net.py", "exec")
    assert graph and "Source fingerprint:" in source
    assert textwrap.dedent(source).startswith('"""Generated by nircast')


# -- every declared emitter ------------------------------------------------------------

#: The corpus reaches 14 of the 34 ops, so each op is compiled as a one-op network and
#: diffed against `ops.apply`, the reference semantics folding and the evaluator use.
_ARITY_DTYPES: dict[str, tuple[str, ...]] = {}


def _operand_dtypes(op: str) -> tuple[str, ...]:
    from nirx.primitives.ops import signature

    sig = signature(op)
    rule = sig.rule.name
    kind = {"INT_ONLY": "int64", "BOOL_ONLY": "bool"}.get(rule, "float64")
    if op == "select":
        # The one heterogeneous signature: a bool condition and two real arms.
        return ("bool", "float64", "float64")
    return tuple([kind] * sig.arity)


def _sample(op: str, position: int, dtype: str, rng: np.random.Generator, n: int
            ) -> np.ndarray:
    """Operands that avoid every NIRX domain error (`test_interp.py` covers those).
    """
    if dtype == "bool":
        return rng.integers(0, 2, n).astype(bool)
    if op in {"shl", "shr"} and position == 1:
        # A non-negative, modest amount: a negative one is an assertion, and numpy
        # leaves a shift of 64 or more undefined where the reference defines it.
        return rng.integers(0, 8, n)
    if op in {"floordiv", "mod", "div"} and position == 1:
        divisor = rng.integers(1, 9, n)
        return divisor if dtype == "int64" else divisor.astype(float)
    if op == "log":
        return rng.uniform(0.1, 8.0, n)
    if dtype == "int64":
        return rng.integers(-8, 9, n)
    return rng.uniform(-2.0, 2.0, n)


def _one_op_graph(op: str, dtypes: tuple[str, ...], n: int) -> PopulationGraph:
    """A population computing exactly one call site, fed one boundary per operand."""
    from nirx.primitives.expr import (
        Builder,
        InputDecl,
        OutputDecl,
        Phases,
        PrimitiveDef,
        prune,
    )
    from nirx.primitives.types import DType

    from nircast.ir import Block, Boundary, Member, Population

    kinds = {"bool": DType.BOOL, "int64": DType.INT, "float64": DType.REAL}
    names = ("a", "b", "c")[: len(dtypes)]
    ports = list(zip(names, dtypes, strict=True))
    builder = Builder()
    operands = [builder.input(name, kinds[dtype]) for name, dtype in ports]
    result = builder.op(op, *operands)
    ast = prune(
        PrimitiveDef(
            name=f"Op_{op}",
            kind="non_spiking",
            state=(),
            params=(),
            inputs=tuple(InputDecl(name, kinds[dtype]) for name, dtype in ports),
            outputs=(OutputDecl("output", builder.type_of(result)),),
            values=tuple(builder.nodes),
            phases=Phases(pre_fire=tuple(range(len(builder.nodes)))),
            state_next={},
            output_values={"output": result},
        )
    )
    population = Population(
        id=f"op.{op}@L0",
        primitive=ast,
        specialized=ast,
        level=0,
        n=n,
        members=(Member("node", (), 0, (n,)),),
        params={},
        init={},
    )
    boundaries = (
        *(
            Boundary(name=name, kind="input", shape=(n,), dtype=kinds[dtype])
            for name, dtype in ports
        ),
        Boundary(name="out", kind="output", shape=(n,), dtype=builder.type_of(result)),
    )
    blocks = (
        *(Block(name, "output", population.id, name, (), n, n) for name in names),
        Block(population.id, "output", "out", "input", (), n, n),
    )
    return PopulationGraph((population,), boundaries, blocks)


@pytest.mark.parametrize(
    "op", sorted(set(__import__("nircast").targets.python.EMITTERS))
)
def test_every_declared_emitter_matches_the_reference_semantics(
    op: str, tmp_path: Path
) -> None:
    """Every declared op is emitted correctly.

    The corpus exercises only 14 of the 34; an emitter that is present but wrong would
    otherwise go unnoticed until a user's primitive reaches it. `ops.apply` is the
    oracle, not another array implementation.
    """
    from nirx.primitives.ops import apply
    from nirx.primitives.types import DType

    n = 16
    dtypes = _operand_dtypes(op)
    graph = _one_op_graph(op, dtypes, n)
    rng = np.random.default_rng(hash(op) % 2**32)
    operands = {
        name: _sample(op, position, dtype, rng, n)
        for position, (name, dtype) in enumerate(
            zip(("a", "b", "c"), dtypes, strict=False)
        )
    }

    # `div`/`floordiv`/`mod` divide by an operand from an undeclared-range boundary, so
    # its inferred range is `[-inf, inf]` and the divide-by-zero-range warning is
    # expected.
    if op in {"div", "floordiv", "mod"}:
        with pytest.warns(NircastWarning, match="divide-by-zero-range"):
            network = _compile(graph, tmp_path, batch=1)
    else:
        network = _compile(graph, tmp_path, batch=1)
    frame = {name: values[:, None] for name, values in operands.items()}
    actual = network.step(frame)["out"][:, 0]

    result_type = graph.populations[0].specialized.outputs[0].dtype
    expected = [
        apply(op, [_as_literal(operands[name][i], dtypes[j])
                   for j, name in enumerate(("a", "b", "c")[: len(dtypes)])],
              result_type)
        for i in range(n)
    ]
    if result_type is DType.REAL:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    else:
        assert list(actual) == list(expected), f"{op} disagrees with ops.apply"


def _as_literal(value: Any, dtype: str) -> Any:
    if dtype == "bool":
        return bool(value)
    if dtype == "int64":
        return int(value)
    return float(value)


# -- the package surface ---------------------------------------------------------------


def test_the_package_exposes_its_verbs_in_a_fresh_interpreter() -> None:
    """`import nircast` alone gives `compile`, `record` and `verify`, with no import
    cycle through NIRX's semantics sets (whose definitions ``import nirx``)."""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import nircast

                assert callable(nircast.compile)
                assert callable(nircast.record)
                assert callable(nircast.verify)
                """
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_an_unknown_attribute_still_raises_attribute_error() -> None:
    """A module `__getattr__` that swallows everything hides typos."""
    import nircast

    with pytest.raises(AttributeError, match="no attribute 'nosuchthing'"):
        nircast.nosuchthing  # noqa: B018


def test_one_script_drives_the_reference_and_the_artifact(tmp_path: Path) -> None:
    """One script drives the reference and the artifact.

    The free-running length is `T=` and the seed is a
    per-run `seed=`, so the same call runs against both objects.
    """
    graph = _graph("noisy")
    inputs = _drive(graph, TIMESTEPS, seed=23)
    network = _compile(graph, tmp_path, batch=1)
    reference = Evaluator(graph)

    for target in (reference, network):
        drive = dict(inputs) if target is reference else _batched(inputs, 1)
        first = target.run(drive, reset=True, T=TIMESTEPS, seed=41)
        again = target.run(drive, reset=True, T=TIMESTEPS, seed=41)
        for port, values in first.items():
            assert np.array_equal(np.asarray(values), np.asarray(again[port]))
        with pytest.raises((ValueError, Exception), match="unsupported-option"):
            target.run(drive, reset=False, seed=41)


def test_an_unknown_probe_names_what_the_user_typed(tmp_path: Path) -> None:
    """An unknown probe reports what the user typed.

    A dotless spec is a node name with the default output port; only a spec containing
    a dot is split (`rpartition(".")` on a dotless string would report
    `no node named ''`).
    """
    graph = _graph("nested")
    inputs = _batched(_drive(graph, 2, seed=25), 1)
    network = _compile(graph, tmp_path, batch=1)
    node = next(iter(network.plan.identity))
    assert "." in node, "not vacuous: `nested` is the graph with dotted node names"

    with pytest.raises(ValueError, match="no node named 'nope'"):
        network.run(inputs, reset=True, probe=["nope"])
    with pytest.raises(ValueError, match=f"'{node}' has no 'nosuch'"):
        network.run(inputs, reset=True, probe=[f"{node}.nosuch"])


# -- the scalar strategy -----------------------------------------------------

#: Ops whose scalar and array spellings can differ in the last ulp (`math.exp` vs
#: `np.exp`), which the contract allows across strategies. Folding removes them from
#: the corpus at run time; `test_a_runtime_transcendental_is_the_documented_exception`
#: covers the case where one survives.
INEXACT_OPS = frozenset({"exp", "log", "tanh", "sigmoid", "div"})


def _runtime_ops(graph: PopulationGraph) -> set[str]:
    from nircast.analysis import peephole

    return {
        node.op
        for population in graph.populations
        for node in peephole(population.specialized).values
        if node.args
    }


def test_reduceat_sums_pairwise_which_is_why_bit_equality_is_not_claimed() -> None:
    """Why scalar and sparse are not claimed to agree bit for bit.

    `np.add.reduceat` sums pairwise, `(a+b)+(c+d)`, and disagrees with the scalar
    gather's sequential sum on roughly 40% of random four-term segments. Matching it
    would tie the generated source to numpy's private summation order, so the contract's
    last-ulp allowance across strategies is relied on instead.
    """
    values = np.array(
        [-0.5674, 1.0940, -0.2148, -0.0022], dtype=np.float64
    )
    sequential = ((values[0] + values[1]) + values[2]) + values[3]
    pairwise = (values[0] + values[1]) + (values[2] + values[3])
    reduced = np.add.reduceat(values, np.array([0]))[0]
    assert reduced == pairwise
    assert float(sum(values.tolist())) == sequential

    rng = np.random.default_rng(1)
    disagreements = 0
    for _ in range(2000):
        sample = rng.normal(size=4)
        straight = ((sample[0] + sample[1]) + sample[2]) + sample[3]
        if np.add.reduceat(sample, np.array([0]))[0] != straight:
            disagreements += 1
    assert disagreements > 200, "not a rare tie-break: a different order outright"


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_scalar_gather_is_exactly_the_sum_the_plan_describes(
    name: str, tmp_path: Path
) -> None:
    """The scalar gather matches a plain-Python recomputation from the plan's CSR
    arrays bit for bit.

    This checks that the emitted terms are the right ones, in the right order, with the
    right weights; a reordered row would hide under `rtol`.
    """
    graph = _graph(name)
    if name in STOCHASTIC:
        pytest.skip("stochastic primitives are not bit-comparable")

    inputs = _batched(_drive(graph, 1, seed=31), 1)
    scalar = _compile(
        graph, tmp_path / "scalar", batch=1, strategy_overrides=_pins(graph, "scalar")
    )
    reference = _compile(
        graph, tmp_path / "sparse", batch=1, strategy_overrides=_pins(graph, "sparse")
    )

    ports: list[tuple[str, str]] = [
        (population.members[0].name, decl.name)
        for population in graph.populations
        for decl in sorted(population.specialized.inputs, key=lambda d: d.name)
    ]
    if not ports:
        pytest.skip("nothing gathers")
    probes = [f"{node}.{port}" for node, port in ports]
    gathered = scalar.run(dict(inputs), reset=True, probe=probes)

    expected = _hand_gather(reference.plan, inputs, ports)
    for spec, values in expected.items():
        if values is None:
            continue
        np.testing.assert_array_equal(
            gathered[spec][0, :, 0], values, err_msg=f"{name}:{spec}"
        )


def _hand_gather(
    plan: Any, inputs: dict[str, np.ndarray], ports: list[tuple[str, str]]
) -> dict[str, np.ndarray | None]:
    """Recompute each port's first-timestep gather in plain Python, from the plan.

    Only the undelayed blocks fed directly by an input boundary are rebuilt: at
    `t = 0` every history is zero, so a delayed block contributes exactly nothing
    and the sum is over the direct ones alone.
    """
    from nircast.targets.python.plan import BlockPlan, DirectRead, MatvecStep

    node_of = {key: name for name, (key, _, _) in plan.identity.items()}
    boundary = {b.key: b.name for b in plan.boundaries if b.kind == "input"}
    results: dict[str, np.ndarray | None] = {}

    for population in plan.populations:
        node = node_of.get(population.key)
        for port in sorted(population.in_ports):
            if (node, port) not in ports:
                continue
            total = [0.0] * population.n
            reconstructed = True
            for block in plan.blocks:
                if block.dst != population.id or block.dst_port != port:
                    continue
                source = getattr(block, "read", None)
                if not isinstance(block, BlockPlan) or not isinstance(
                    source, DirectRead
                ):
                    reconstructed = False
                    break
                name = boundary.get(source.source.removeprefix("_o_"))
                if name is None:
                    reconstructed = False
                    break
                if any(not isinstance(step, MatvecStep) for step in block.steps):
                    # A `post` delay buffers this block's currents, so at t = 0 it
                    # contributes zero rather than its matrix product; modelling the
                    # ring would reimplement the target.
                    reconstructed = False
                    break
                values = inputs[name][0, :, 0]
                steps = [s for s in block.steps if isinstance(s, MatvecStep)]
                if not steps:
                    for index in range(block.n_out):
                        total[block.dst_offset + index] += float(
                            values[source.offset + index]
                        )
                    continue
                kernel = steps[0].kernel
                assert kernel.indptr is not None and kernel.indices is not None
                assert kernel.data is not None
                indptr = plan.arrays[kernel.indptr.key]
                indices = plan.arrays[kernel.indices.key]
                data = plan.arrays[kernel.data.key].reshape(-1)
                for row in range(kernel.n_out):
                    accumulated = 0.0
                    for entry in range(int(indptr[row]), int(indptr[row + 1])):
                        weight = float(data[entry])
                        if weight == 0.0:
                            continue
                        accumulated += weight * float(
                            values[source.offset + int(indices[entry])]
                        )
                    total[block.dst_offset + row] += accumulated
            results[f"{node}.{port}"] = (
                np.asarray(total, dtype=np.float64) if reconstructed else None
            )
    return results


def test_a_runtime_transcendental_is_the_documented_exception(tmp_path: Path) -> None:
    """A runtime transcendental is the exception to bit-exact cross-strategy agreement.

    `math.exp` and `np.exp` differ by up to one ulp. Routing scalar transcendentals
    through numpy would cost ~500 ns a call.
    """
    graph = _graph("custom_alif")
    assert "exp" not in _runtime_ops(graph), "folding consumed it, as expected"

    # Constructed: no corpus network keeps a transcendental to run time.
    values = np.linspace(-20.0, 20.0, 200_000)
    from_math = np.array([math.exp(value) for value in values])
    assert not np.array_equal(np.exp(values), from_math)
    difference = np.abs(np.exp(values).view(np.int64) - from_math.view(np.int64))
    assert difference.max() <= 1, "one ulp, which is what the contract allows"
    del tmp_path


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_scalar_strategy_is_what_the_model_picks_for_this_corpus(name: str) -> None:
    """Every corpus population is below the ~21-neuron crossover (the widest is 12), so
    a default build is scalar throughout. If that changes, the differential suite stops
    exercising scalar by default, and this test says so.
    """
    graph = _graph(name)
    from nircast.targets.python import lower as lower_plan

    config = CompileConfig(use_calibration=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", NircastWarning)
        plan = lower_plan(graph, config)
    for warning in caught:
        message = str(warning.message)
        if any(f"warning[{code}]" in message for code in _EXPECTED_COMPILE_WARNINGS):
            continue
        warnings.warn_explicit(
            warning.message, warning.category, warning.filename, warning.lineno
        )
    assert all(population.n < 21 for population in plan.populations)
    assert any(p.selection.strategy == "scalar" for p in plan.populations)


def test_a_scalar_population_inlines_its_constants_and_drops_the_arrays(
    tmp_path: Path,
) -> None:
    """Per-neuron specialization: exactly one of `params` and `scalar_params` is
    populated, so an inlined weight is not also shipped as an array.
    """
    graph = _graph("custom_alif")
    network = _compile(
        graph, tmp_path, batch=1, strategy_overrides={"*": "scalar"}
    )
    plan = network.plan
    population = plan.populations[0]
    assert population.selection.strategy == "scalar"
    assert population.scalar_params, "per-neuron parameters became literals"
    assert not population.params, "and did not also become arrays"
    assert not any(key.startswith(f"{population.key}.param.") for key in plan.arrays)

    source = Path(network.artifact_path).read_text()
    for values in population.scalar_params.values():
        assert repr(values[0]) in source, "the literal is really in the source"


def test_a_unit_weight_emits_no_multiply(tmp_path: Path) -> None:
    """A unit weight emits no multiply."""
    graph = _graph("lif_chain")
    network = _compile(graph, tmp_path, batch=1, strategy_overrides={"*": "scalar"})
    source = Path(network.artifact_path).read_text()
    assert "1.0 * _zl" not in source
    assert "-1.0 * _zl" not in source


def test_the_math_import_appears_only_when_a_helper_needs_it(tmp_path: Path) -> None:
    """The `math` import appears only when a helper uses it."""
    graph = _graph("lif_chain")
    pins = {"*": "scalar"}
    scalar = _compile(graph, tmp_path / "s", batch=1, strategy_overrides=pins)
    array = _compile(
        graph, tmp_path / "a", batch=1, strategy_overrides={"*": "array"}
    )
    assert "import math as _math" not in Path(array.artifact_path).read_text()
    assert "_sigmoid" not in Path(scalar.artifact_path).read_text()


@pytest.mark.parametrize("batch", [1, 3])
def test_scalar_is_correct_at_any_runtime_batch(batch: int, tmp_path: Path) -> None:
    """The artifact is correct for any runtime batch, whatever was compiled.

    Compiled at 1 and run at 3, exercising the inner `for _b in range(B)` loop. Every
    column gets the same input, so every column must give the same answer.
    """
    graph = _graph("mixed_net")
    inputs = _drive(graph, TIMESTEPS, seed=5)
    network = _compile(
        graph, tmp_path, batch=1, strategy_overrides={"*": "scalar"}
    )
    network.batch = batch
    reconstructed = _compile(
        graph, tmp_path / "again", batch=batch, strategy_overrides={"*": "scalar"}
    )
    outputs = reconstructed.run(_batched(inputs, batch), reset=True)
    for values in outputs.values():
        for column in range(1, batch):
            np.testing.assert_array_equal(values[..., column], values[..., 0])


def test_array_and_scalar_populations_interoperate_in_one_network(
    tmp_path: Path,
) -> None:
    """Rings and output buffers are numpy under either strategy.

    `mixed_net` has three populations across two levels, so pinning one to each strategy
    puts a scalar consumer downstream of an array producer and vice versa.
    """
    graph = _graph("mixed_net")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=11), 1)
    probes = _probe_every_state(graph)

    reference = Evaluator(graph, seed=1)
    expected = reference.run(
        {name: values[..., 0] for name, values in inputs.items()}, reset=True
    )

    ids = [population.id for population in graph.populations]
    mixed = {
        name: ("scalar" if index % 2 else "array")
        for index, name in enumerate(ids)
    }
    network = _compile(graph, tmp_path, batch=1, strategy_overrides=mixed)
    strategies = {p.id: p.selection.strategy for p in network.plan.populations}
    assert set(strategies.values()) == {"array", "scalar"}, "both are really present"

    actual = network.run(dict(inputs), reset=True, probe=probes)
    for port, values in expected.items():
        np.testing.assert_allclose(
            actual[port][..., 0], np.asarray(values), rtol=1e-9, atol=1e-12
        )


def test_the_empty_row_needs_no_padding_in_scalar_mode(tmp_path: Path) -> None:
    """A scalar row with no terms is the literal zero, so the input-less neuron's `v`
    stays 0 without `pad_empty_rows`.
    """
    graph = _graph("input_less")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=3), 1)
    network = _compile(graph, tmp_path, batch=1, strategy_overrides={"*": "scalar"})

    plan = network.plan
    rows = [
        row
        for block in plan.blocks
        if isinstance(block, ScalarBlockPlan)
        for stage in block.stages
        if isinstance(stage, ScalarMatrix)
        for row in stage.rows
    ]
    assert any(not row.terms for row in rows), "the input-less neuron has no terms"

    probes = _probe_every_state(graph)
    traces = network.run(dict(inputs), reset=True, probe=probes)
    membranes = np.concatenate([np.asarray(v) for v in traces.values()], axis=1)
    assert (membranes == 0.0).any(axis=(0, 2)).sum() >= 1, "one neuron never moves"
    assert not (membranes == 0.0).all(), "and the others do"


def test_the_scalar_loop_allocates_no_numpy_buffers(tmp_path: Path) -> None:
    """No numpy allocation per timestep in the scalar loop.

    Scalar arithmetic allocates Python floats; the rule is about numpy buffers. The
    state sync round-trips through `tolist()` and a sequence store, either of which
    could materialize an array; `np.lib.tracemalloc_domain` sees only numpy data.
    """
    graph = _graph("hairball_synaptic")
    inputs = _drive(graph, TIMESTEPS, seed=9)
    network = _compile(
        graph,
        tmp_path,
        batch=1,
        mode="release",
        strategy_overrides={"*": "scalar"},
    )
    assert all(p.selection.strategy == "scalar" for p in network.plan.populations)
    batched = _batched(inputs, 1)
    network.run(batched, reset=True)  # warm up: first-touch pages, no measurement

    tracemalloc.start()
    try:
        before = _numpy_snapshot()
        outputs = network.run(batched, reset=True)
        after = _numpy_snapshot()
        growth = [
            entry for entry in after.compare_to(before, "lineno") if entry.size_diff > 0
        ]
    finally:
        tracemalloc.stop()

    expected = sum(array.nbytes for array in outputs.values())
    total = sum(entry.size_diff for entry in growth)
    assert total <= expected, (
        f"the scalar loop allocated {total - expected} bytes beyond the outputs: "
        f"{[str(entry) for entry in growth]}"
    )


def test_scalar_buffer_identities_are_stable_across_timesteps(tmp_path: Path) -> None:
    """A scalar store `buffer[:, b] = (...)` mutates in place; an emitter that rebinds
    the attribute would still give the right numbers, so identities are checked.
    """
    graph = _graph("mixed_net")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=13), 1)
    network = _compile(
        graph, tmp_path, batch=1, mode="release", strategy_overrides={"*": "scalar"}
    )
    names = [buffer.name for buffer in network.plan.buffers]
    before = {name: id(getattr(network, name)) for name in names}
    network.run(inputs, reset=True)
    for name in names:
        assert id(getattr(network, name)) == before[name], f"{name} was rebound"


@pytest.mark.parametrize("batch", [1, 2])
def test_the_rng_stream_does_not_depend_on_the_strategy(
    batch: int, tmp_path: Path
) -> None:
    """The scalar body draws the same `(N, B)` block as the array body and indexes
    into it, so changing a selector threshold cannot change results.

    `batch=2` matters: at batch 1 a per-neuron draw and a block draw visit the same
    values in the same order, so per-neuron drawing would pass. With a second column
    the orders and the draw count per timestep differ.

    Unlike reference comparison, cross-strategy equality inside one target holds for
    stochastic primitives.
    """
    graph = _graph("noisy")
    inputs = _batched(_drive(graph, TIMESTEPS, seed=19), batch)
    probes = _probe_every_state(graph)

    runs = {}
    for strategy in ("scalar", "sparse", "dense"):
        network = _compile(
            graph,
            tmp_path / strategy,
            batch=batch,
            seed=1234,
            strategy_overrides=_pins(graph, strategy),
        )
        runs[strategy] = network.run(dict(inputs), reset=True, seed=1234, probe=probes)

    assert runs["sparse"], "not vacuous: there is something to compare"
    for key, expected in runs["sparse"].items():
        np.testing.assert_array_equal(
            runs["scalar"][key], expected, err_msg=f"scalar vs sparse: {key}"
        )
        np.testing.assert_allclose(
            runs["dense"][key], expected, rtol=1e-9, atol=1e-12, err_msg=key
        )


# -- an undelayed self-loop's gather timing ----------------------------------------


#: Not `BINDINGS["FiresFirstLIF"]` (`tau=20`), which never crosses `v_th` within 12
#: timesteps. `tau=2` with `v_th=0.5` and a large stimulus fires ~30% of the time.
_SELF_LOOP_PARAMS = {"tau": 2.0, "r": 1.0, "v_th": 0.5}


def _fires_first_self_loop_graph(weight: np.ndarray) -> NodeGraph:
    """A single `FiresFirstLIF`, self-looped through `weight`.

    The weight is not the identity: identity feedback equals the spikes either way, so
    it could not tell whether the gather read this timestep's output or last
    timestep's.
    """
    n = weight.shape[0]
    node = PrimitiveNode(
        name="lif", primitive=FiresFirstLIF.primitive, params=_SELF_LOOP_PARAMS,
        shape=(n,),
    )
    return NodeGraph(
        nodes=(
            Input(name="stim", in_shape=(n,), out_shape=(n,)),
            node,
            Linear(name="rec", in_shape=(n,), out_shape=(n,), weight=weight),
            Output(name="out", in_shape=(n,), out_shape=(n,)),
        ),
        edges=(
            Edge("stim", "output", "lif", "input"),
            Edge("lif", "output", "rec", "input"),
            Edge("rec", "output", "lif", "input"),
            Edge("lif", "output", "out", "input"),
        ),
    )


def _fires_first_reference(weight: np.ndarray, stim: np.ndarray) -> np.ndarray:
    """A numpy simulation of `FiresFirstLIF.step()`
    (`tests/corpus/primitives/fires_first_lif.py`), fire-before-integrate, using
    `_SELF_LOOP_PARAMS`. `stim`: `(T, n, B)`. Returns `(T, n, B)` fired."""
    tau = _SELF_LOOP_PARAMS["tau"]
    r = _SELF_LOOP_PARAMS["r"]
    v_th = _SELF_LOOP_PARAMS["v_th"]
    t, n, b = stim.shape
    v = np.zeros((n, b))
    fired_trace = np.zeros((t, n, b), dtype=bool)
    for step in range(t):
        fired = v > v_th
        v = np.where(fired, 0.0, v)
        feedback = weight @ fired.astype(np.float64)
        v = v + (1.0 / tau) * (r * (stim[step] + feedback) - v)
        fired_trace[step] = fired
    return fired_trace


def test_an_undelayed_self_loops_own_feedback_is_read_fresh_this_timestep(
    tmp_path: Path,
) -> None:
    """An undelayed self-loop through a feedthrough-free primitive reads this
    timestep's output, not last timestep's: the population's step must run before the
    gather that reads it. `analysis.recurrence.levels()` says the loop needs no delay;
    this checks execution honours it. Spyx's `RLIF` (`shd_spyx`) has this shape.
    """
    rng = np.random.default_rng(0)
    n, t, b = 6, 20, 3
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    population_graph = normalize(_fires_first_self_loop_graph(weight))

    stim = rng.normal(size=(t, n, b)) * 5.0
    expected = _fires_first_reference(weight, stim)
    assert expected.sum() > 0, "vacuous: this run never actually fired"

    # Forced to `array`: a population this small defaults to `scalar`, which is tested
    # separately below.
    network = _compile(
        population_graph, tmp_path, batch=b,
        strategy_overrides=_pins(population_graph, "dense"),
    )
    out = network.run({"stim": stim}, reset=True, T=t)
    np.testing.assert_array_equal(out["out"], expected)


def test_an_undelayed_self_loop_is_read_fresh_in_the_scalar_tier_too(
    tmp_path: Path,
) -> None:
    """The same shape under the `scalar` strategy: `_Scalar.population` needs an
    output-first split so the self-loop reads this timestep's output."""
    rng = np.random.default_rng(0)
    n, t, b = 6, 20, 3
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    population_graph = normalize(_fires_first_self_loop_graph(weight))
    stim = rng.normal(size=(t, n, b)) * 5.0
    expected = _fires_first_reference(weight, stim)
    assert expected.sum() > 0, "vacuous: this run never actually fired"
    network = _compile(
        population_graph, tmp_path, batch=b,
        strategy_overrides=_pins(population_graph, "scalar"),
    )
    out = network.run({"stim": stim}, reset=True, T=t)
    np.testing.assert_array_equal(out["out"], expected)
