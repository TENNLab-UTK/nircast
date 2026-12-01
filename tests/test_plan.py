"""Python target lowering: `PopulationGraph` → `PythonPlan`.

Every claim here is about the shape of a plan and none runs a kernel: inferring strategy
selection from timing, or from output that happens to be right, would make the selector
untestable.

Groups: the capability check (the only thing between an unbuildable graph and a failure
deep in a code generator); buffer typing and the narrowing seam; the four delay kinds
(a wrong `post` delay buffer gives a plausible artifact, not a broken one); and the
artifact metadata.
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import nir
import numpy as np
import pytest
from nirx.primitives.expr import PrimitiveDef
from nirx.semantics import DEFAULT, resolve

from nircast.diagnostics import NircastError, NircastWarning, collect
from nircast.ir import (
    Block,
    Boundary,
    DelayStage,
    MatrixStage,
    Member,
    Population,
    PopulationGraph,
)
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets import Capabilities, check_capabilities, get_target, target_names
from nircast.targets.base import CompileConfig
from nircast.targets.python import EMITTERS, PYTHON_CAPABILITIES, lower
from nircast.targets.python.lower import _liveness, _state_leaf
from nircast.targets.python.plan import (
    AnyBlockPlan,
    ArrayRef,
    BlockPlan,
    BufferSpec,
    DirectRead,
    ExpandedMatvec,
    MatrixKernel,
    MatvecStep,
    PostDelayStep,
    PythonPlan,
    Read,
    WindowGather,
)
from tests.conftest import load_primitive
from tests.corpus.networks import NETWORKS, hairball, narrowing_source
from tests.test_normalize import _nonuniform_biased_self_loop

#: Every corpus network the Python target can build.
BUILDABLE = tuple(sorted(NETWORKS))


#: Codes `lower()` may warn with unconditionally, for legitimate patterns: the
#: stochastic primitives, and a real source into an int port (`mixed_net`'s
#: `IntegerLIF`). This file checks each warning's content; other callers of
#: `_plan`/`_array_plan` only want the plan.
_EXPECTED_LOWERING_WARNINGS = ("stochastic-primitive", "narrowing-int-port")


def _plan(builder: Callable[[], nir.NIRGraph], **config: Any) -> PythonPlan:
    """Lower one corpus network, with the shipped cost constants.

    ``use_calibration=False`` everywhere: the Python target caches measured constants
    per machine, and an expected strategy must not depend on whether someone ran
    `nircast calibrate` on this machine.
    """
    config.setdefault("use_calibration", False)
    with collect():
        graph = normalize(import_graph(builder()))
    # A graph may trigger zero, one, or both of `_EXPECTED_LOWERING_WARNINGS`. Only
    # those are swallowed; anything else (e.g. `divide-by-zero-range`, which some
    # callers catch with their own `pytest.warns`) is re-emitted.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", NircastWarning)
        plan = lower(graph, CompileConfig(**config))
    for warning in caught:
        message = str(warning.message)
        if any(f"warning[{code}]" in message for code in _EXPECTED_LOWERING_WARNINGS):
            continue
        warnings.warn_explicit(
            warning.message, warning.category, warning.filename, warning.lineno
        )
    return plan


def _array_plan(builder: Callable[[], nir.NIRGraph], **config: Any) -> PythonPlan:
    """The same, pinned to array mode, for the assertions that are about kernels.

    The corpus populations are 3 to 12 neurons, below the measured crossover of ~21, so
    a default plan has no `MatrixKernel` at all.
    """
    overrides = dict(config.pop("strategy_overrides", {}))
    overrides.setdefault("*", "array")
    return _plan(builder, strategy_overrides=overrides, **config)


@pytest.fixture(params=BUILDABLE)
def corpus_plan(request: pytest.FixtureRequest) -> PythonPlan:
    return _plan(NETWORKS[request.param])


# -- the capability check --------------------------------------------------------------


def test_the_declared_op_set_is_the_emitter_table() -> None:
    """Support is declared, not read off "does an emitter exist", so a forgotten emitter
    is distinguishable from a deliberate omission.
    """
    assert set(PYTHON_CAPABILITIES.ops) == set(EMITTERS)


def test_the_declared_op_set_is_a_subset_of_the_core_registry() -> None:
    """The declared op set is a subset of the core registry
    (`Capabilities.__post_init__`)."""
    from nirx.primitives.ops import OPS

    assert set(PYTHON_CAPABILITIES.ops) <= set(OPS)
    with pytest.raises(ValueError, match="not in the core registry"):
        Capabilities(ops=frozenset({"add", "quantum_add"}), stages=frozenset())


def test_convolution_compiles() -> None:
    """`lower()` builds an im2col + GEMM plan for `Conv2dStage`/`SumPool2dStage`, so
    `scnn` lowers like any other network."""
    with collect():
        graph = normalize(import_graph(NETWORKS["scnn"]()))
    plan = lower(graph, CompileConfig(use_calibration=False))
    assert plan.populations
    assert plan.boundaries
    # A population fed by a spatial stage is array-only (there is no scalar codegen for
    # Conv1d/Conv2d/SumPool2d/AvgPool2d); asserted directly, not inferred from width.
    spatial_fed = {
        block.dst
        for block in graph.blocks
        if any(
            type(stage).__name__
            in {"Conv1dStage", "Conv2dStage", "SumPool2dStage", "AvgPool2dStage"}
            for stage in block.stages
        )
    }
    assert spatial_fed
    by_id = {p.id: p for p in plan.populations}
    for population_id in spatial_fed:
        population = by_id[population_id]
        assert population.selection.strategy == "array"
        scalar = population.selection.by_name("scalar")
        assert scalar is not None
        assert scalar.feasible is False
        assert "spatial stage" in scalar.note


def test_a_spatial_fed_population_cannot_be_forced_scalar() -> None:
    """Pinning 'scalar' onto a population a spatial stage feeds is refused by name, like
    pinning it past the statement cap."""
    with collect():
        graph = normalize(import_graph(NETWORKS["scnn"]()))
    with pytest.raises(NircastError) as caught:
        lower(
            graph,
            CompileConfig(use_calibration=False, strategy_overrides={"*": "scalar"}),
        )
    assert caught.value.code == "infeasible-strategy"
    assert "spatial stage" in str(caught.value)


def test_domain_fixed_accepts_a_spatial_stage() -> None:
    """The fixed domain does not refuse spatial stages (`test_fixed_domain.py` covers
    what compiles), so `scnn` reaches range inference and fails there: its `Input`
    declares no `nirx.dtype`/`nirx.range`, and `unbounded-boundary` is a hard error. Its IF state has no declared `range=` either, so `warning[assumed-bound]`
    fires first (`raise_if_errors` re-emits warnings before raising), hence the nested
    `pytest.warns`."""
    with collect():
        graph = normalize(import_graph(NETWORKS["scnn"]()))
    with (
        pytest.raises(NircastError) as caught,
        pytest.warns(NircastWarning, match="assumed-bound"),
    ):
        lower(graph, CompileConfig(use_calibration=False, domain="fixed"))
    assert caught.value.code == "unbounded-boundary"


def test_every_other_corpus_network_lowers(corpus_plan: PythonPlan) -> None:
    assert corpus_plan.populations
    assert corpus_plan.boundaries


def test_an_unsupported_op_names_what_the_target_does_support() -> None:
    """The error, including the second note.

    Without "an op applied to compile-time constants is folded and needs no support", a
    user who sees `exp` rejected assumes `exp(-1/tau)` is rejected too.
    """
    with collect():
        graph = normalize(import_graph(NETWORKS["lif_chain"]()))
    narrow = dataclasses.replace(
        PYTHON_CAPABILITIES, ops=PYTHON_CAPABILITIES.ops - {"mul"}
    )
    with pytest.raises(NircastError) as caught:
        check_capabilities(graph, narrow, target_name="toy")
    message = str(caught.value)
    assert "does not support 'mul'" in message
    assert "folded and needs no support" in message
    assert "toy' supports:" in message


def test_a_shift_needs_two_capability_bits() -> None:
    """A fixed shifter is not a barrel shifter.

    `IntegerLIF` shifts by a folded constant and `BarrelLIF` by a runtime amount, so the
    corpus distinguishes the two bits rather than asserting they exist.
    """
    from nirx.library import IntegerLIF

    from nircast.analysis import fold, peephole
    from tests.corpus import BINDINGS
    from tests.corpus.primitives import BarrelLIF

    constant = peephole(fold(IntegerLIF.primitive, BINDINGS["nirx.integer_lif"]))
    runtime = peephole(fold(BarrelLIF.primitive, BINDINGS["BarrelLIF"]))

    fixed_shifter = dataclasses.replace(
        PYTHON_CAPABILITIES, shift_by_runtime_amount=False
    )
    assert _rejects(constant, fixed_shifter) is False
    assert _rejects(runtime, fixed_shifter) is True

    no_shifter = dataclasses.replace(PYTHON_CAPABILITIES, shift_by_constant=False)
    assert _rejects(constant, no_shifter) is True


def _rejects(ast: PrimitiveDef, capabilities: Capabilities) -> bool:
    graph = _one_population_graph(ast)
    try:
        check_capabilities(
            graph, capabilities, target_name="toy", asts={"pop@L0": ast}
        )
    except NircastError:
        return True
    return False


def test_a_stochastic_primitive_is_rejected_by_a_target_that_declares_no_rng() -> None:
    with collect():
        graph = normalize(import_graph(NETWORKS["noisy"]()))
    deterministic = dataclasses.replace(PYTHON_CAPABILITIES, stochastic=False)
    with pytest.raises(NircastError) as caught:
        check_capabilities(graph, deterministic, target_name="toy")
    assert caught.value.code == "unsupported-primitive"


def test_a_stochastic_primitive_warns_by_name() -> None:
    """A target that can build a stochastic primitive still warns by name."""
    with collect():
        graph = normalize(import_graph(NETWORKS["noisy"]()))
    with pytest.warns(NircastWarning, match="stochastic-primitive") as caught:
        check_capabilities(graph, PYTHON_CAPABILITIES, target_name="toy")
    message = str(caught[0].message)
    assert "NoisyLIF" in message
    assert "2 taps" in message
    assert "4 neurons" in message
    assert "cannot be bit-compared across targets" in message
    assert "statistical comparison" in message


def test_one_warning_covers_every_population_sharing_a_primitive() -> None:
    """Grouped by primitive, not by population: one message names both."""
    from tests.corpus.primitives.noisy_lif import NoisyLIF

    ast = NoisyLIF.primitive
    port = ast.inputs[0].name
    out = ast.outputs[0].name
    populations = tuple(
        Population(
            id=f"pop{i}@L0",
            primitive=ast,
            specialized=ast,
            level=0,
            n=i + 1,
            members=(Member(f"n{i}", (), 0, ()),),
            params={},
            init={decl.name: decl.init for decl in ast.state},
        )
        for i in range(2)
    )
    boundaries = (
        Boundary(name="in", kind="input", shape=(2,)),
        Boundary(name="out", kind="output", shape=(2,)),
    )
    blocks = tuple(
        block
        for i in range(2)
        for block in (
            Block("in", "output", f"pop{i}@L0", port, (), 1, 1),
            Block(f"pop{i}@L0", out, "out", "input", (), 1, 1),
        )
    )
    graph = PopulationGraph(populations, boundaries, blocks)
    with pytest.warns(NircastWarning, match="stochastic-primitive") as caught:
        check_capabilities(graph, PYTHON_CAPABILITIES, target_name="toy")
    stochastic = [w for w in caught if "stochastic-primitive" in str(w.message)]
    assert len(stochastic) == 1
    message = str(stochastic[0].message)
    assert "pop0@L0 (1 neurons)" in message
    assert "pop1@L0 (2 neurons)" in message


def test_every_violation_is_reported_at_once() -> None:
    """A user rewriting a primitive wants the whole list, not one op per compile."""
    with collect():
        graph = normalize(import_graph(NETWORKS["srnn"]()))
    narrow = dataclasses.replace(
        PYTHON_CAPABILITIES, ops=PYTHON_CAPABILITIES.ops - {"mul", "add"}
    )
    with pytest.raises(NircastError) as caught:
        check_capabilities(graph, narrow, target_name="toy")
    assert len(getattr(caught.value, "diagnostics", ())) > 2


# -- the registry ----------------------------------------------------------------------


def test_the_python_target_is_registered() -> None:
    assert "python" in target_names()
    assert get_target("python").name == "python"


def test_an_unknown_target_lists_the_alternatives() -> None:
    with pytest.raises(NircastError) as caught:
        get_target("nonexistent")
    assert caught.value.code == "unknown-target"
    assert "python" in str(caught.value)


# -- buffer typing ---------------------------------------------------------------------


def test_dtypes_come_from_each_value_not_from_the_domain() -> None:
    """Dtype is per `State`, and `int` state stays exact.

    `mixed_net`'s `IntegerLIF` declares an `int` state and an `int` input port beside
    two populations that are entirely real.
    """
    plan = _plan(NETWORKS["mixed_net"])
    by_id = {population.id: population for population in plan.populations}

    integer = by_id["nirx.integer_lif@L0"]
    assert integer.in_ports == {"i": "int64"}
    assert _state_dtype(plan, integer.key, "v") == "int64"

    real = by_id["nir.lif@L1"]
    assert real.in_ports == {"input": "float64"}
    assert _state_dtype(plan, real.key, "v") == "float64"


def test_a_spiking_primitive_gets_a_bool_fired_buffer(corpus_plan: PythonPlan) -> None:
    for population in corpus_plan.populations:
        if population.ast.fired is None:
            continue
        buffer = _buffer(corpus_plan, f"_f_{population.key}")
        assert buffer.dtype == "bool"


def test_the_int_port_seam_is_the_only_narrowing_block() -> None:
    """The int port seam is the only narrowing block.

    The weights feeding an `int` port are proved integral at compile time, so the
    `float64` sum is exact below 2⁵³ and the single conversion at the port is lossless.
    Every other block accumulates directly in its port's dtype with no cast.
    """
    plan = _array_plan(NETWORKS["mixed_net"])
    narrowing = [
        block
        for block in _array_blocks(plan)
        if np.dtype(block.dtype).kind == "i"
        and np.dtype(_read_dtype(block)).kind == "f"
    ]
    assert len(narrowing) == 1
    block = narrowing[0]
    assert block.dst.startswith("nirx.integer_lif")

    kernel = _kernels(block)[0]
    assert kernel.weight is not None
    weights = plan.arrays[kernel.weight.key]
    assert np.all(weights == np.rint(weights)), "proved integral at compile time"


def test_a_fractional_weight_into_an_int_port_is_a_compile_error() -> None:
    """A fractional weight into an int port is refused, so the exactness claim holds."""
    with collect():
        graph = normalize(import_graph(NETWORKS["mixed_net"]()))
    with pytest.raises(NircastError) as caught:
        lower(_perturb_int_block(graph))
    assert caught.value.code == "fractional-weight"
    assert "declared int" in str(caught.value)


def test_narrowing_into_an_int_port_warns_by_name() -> None:
    """`lower.py::blocks()` classifies every block as narrowing or not (`_narrows`,
    also used by `emit.py`'s runtime check); this surfaces it as a warning,
    unconditionally, like `warning[stochastic-primitive]`.
    """
    with collect():
        graph = normalize(import_graph(narrowing_source()))
    with pytest.warns(NircastWarning, match="narrowing-int-port") as caught:
        lower(graph, CompileConfig(use_calibration=False))
    message = str(caught[0].message)
    assert "input:output -> nirx.integer_lif@L0:i" in message
    assert "error[non-integral-source]" in message
    assert "`mode` gates checks, not numerics" in message


def test_a_biased_nonuniform_self_loop_is_a_compile_error() -> None:
    """Normalization leaves this shape un-retimed
    (`test_normalize.py::test_a_biased_nonuniform_self_loop_normalizes_unretimed`);
    lowering refuses it via `analysis.ranges.check_delay_placement`, with a diagnostic
    rather than a `VerifyError`."""
    with pytest.raises(NircastError) as caught:
        _plan(_nonuniform_biased_self_loop)
    assert caught.value.code == "unsound-delay-placement"
    assert "no placement is sound" in str(caught.value)


# -- kernel selection ------------------------------------------------------------------


def test_cost_decides_the_kernel_and_says_so() -> None:
    """The reason string names the cost model.

    It is what a user sees before deciding whether to override, so it must explain the
    decision.
    """
    plan = _array_plan(NETWORKS["mixed_net"])
    kernels = _kernels(plan)
    assert kernels, "mixed_net has matrices to choose kernels for"
    for kernel in kernels:
        assert kernel.selection.strategy in ("sparse", "dense")
        assert kernel.selection.reason.startswith("cost(balanced):")
        assert kernel.selection.names == ("sparse", "dense")


def test_every_candidate_carries_a_cost_and_a_verdict(
    corpus_plan: PythonPlan,
) -> None:
    """The losers' numbers let `explain` say why.

    Every candidate is priced, the feasible ones scored, and the best score wins, at
    both the population and the kernel tier.
    """
    selections = [population.selection for population in corpus_plan.populations]
    selections += [
        boundary.selection
        for boundary in corpus_plan.boundaries
        if boundary.selection is not None
    ]
    selections += [kernel.selection for kernel in _kernels(corpus_plan)]
    assert selections

    for selection in selections:
        assert selection.candidates, "a decision records what it chose between"
        assert selection.strategy in selection.names
        for candidate in selection.candidates:
            assert candidate.time is not None and candidate.time >= 0.0
            assert candidate.memory is not None and candidate.memory >= 0
            if candidate.feasible:
                assert candidate.score is not None and candidate.score >= 1.0 - 1e-12
                assert not candidate.note
            else:
                # A filtered candidate never entered the ranking, so it has no rank, but
                # it still says which constraint removed it.
                assert candidate.score is None
                assert candidate.note

        feasible = [c for c in selection.candidates if c.feasible]
        best = min(feasible, key=lambda candidate: candidate.score or 0.0)
        assert best.score is not None
        # Every normalized axis is a ratio to the best, so every score is >= 1. It
        # equals 1 only where one candidate wins both axes: under `balanced`, a
        # candidate cheapest in time but larger in memory scores above 1 and still
        # wins.
        assert best.score >= 1.0 - 1e-12
        assert min(c.time or 0.0 for c in feasible) > 0.0
        if not selection.reason.startswith(("override", "array (forced")):
            assert selection.strategy == best.name


@pytest.mark.parametrize("strategy", ["sparse", "dense"])
def test_every_decision_is_individually_overridable(strategy: str) -> None:
    """Every decision can be overridden, which makes a provisional cost model safe."""
    plan = _plan(NETWORKS["mixed_net"], strategy_overrides={"b1": strategy})
    kernels = _kernels(_block(plan, "b1"))
    assert [k.selection.strategy for k in kernels] == [strategy]
    assert [k.selection.reason for k in kernels] == ["override"]


def test_an_override_is_addressable_by_endpoint_too() -> None:
    endpoint = "input:output->nirx.alif@L0:i"
    plan = _plan(NETWORKS["mixed_net"], strategy_overrides={endpoint: "sparse"})
    assert _kernels(_block(plan, "b1"))[0].selection.strategy == "sparse"


def test_an_unknown_strategy_is_rejected() -> None:
    with pytest.raises(NircastError) as caught:
        _plan(NETWORKS["lif_chain"], strategy_overrides={"b0": "quantum"})
    assert caught.value.code == "unknown-strategy"


# -- the empty-row fixup ---------------------------------------------------------------


def test_the_sparse_kernel_pads_empty_rows_and_the_dense_one_does_not() -> None:
    """`np.add.reduceat` on an empty segment returns a neighbouring value rather than 0,
    so an input-less neuron would receive another neuron's current. Only the
    segment-summed kernel needs strictly increasing offsets; a dense matmul handles a
    zero row unaided, so `pad_empty_rows` is applied only to the sparse kernel.
    """
    sparse = _plan(NETWORKS["input_less"], strategy_overrides={"b0": "sparse"})
    kernel = _kernels(_block(sparse, "b0"))[0]
    assert kernel.padded
    assert kernel.indptr is not None and kernel.data is not None
    indptr = sparse.arrays[kernel.indptr.key]
    assert np.all(np.diff(indptr) > 0), "strictly increasing, so no segment is empty"
    assert kernel.nnz == 3, "nnz still describes the network the user wrote"
    assert sparse.arrays[kernel.data.key].size == 4, "one structural zero was added"

    dense = _plan(NETWORKS["input_less"], strategy_overrides={"b0": "dense"})
    assert _kernels(_block(dense, "b0"))[0].padded is False


# -- the four delay kinds --------------------------------------------------------------


def test_the_four_delay_kinds_are_all_reachable() -> None:
    """The fixture set covers every delay kind."""
    kinds: set[str] = set()
    for name in BUILDABLE:
        kinds.update(block.delay_kind for block in _plan(NETWORKS[name]).blocks)
    kinds.update(
        block.delay_kind
        for block in _plan(lambda: hairball(delay=(1, 5))).blocks
    )
    assert kinds == {"none", "axonal", "synaptic", "post"}


def test_an_undelayed_source_gets_no_ring_at_all() -> None:
    """Most corpus blocks: the output buffer is enough."""
    plan = _array_plan(NETWORKS["lif_chain"])
    assert not [buffer for buffer in plan.buffers if buffer.role == "history"]
    assert all(isinstance(b.read, DirectRead) for b in _array_blocks(plan))


def test_an_identity_block_needs_no_scratch() -> None:
    """`lif -> output` is a view; no n-by-n matrix is materialized."""
    plan = _array_plan(NETWORKS["lif_chain"])
    identity = [block for block in _array_blocks(plan) if not block.steps]
    assert identity and all(block.result is None for block in identity)


def test_an_axonal_delay_with_one_depth_is_a_view_not_a_gather() -> None:
    """The uniform fast path: the SRNN's cut recurrent edge and every scalar-delay
    hairball."""
    plan = _array_plan(NETWORKS["srnn"])
    reads = [
        b.read for b in _array_blocks(plan) if isinstance(b.read, WindowGather)
    ]
    assert reads
    for read in reads:
        assert read.uniform_depth is not None
        assert read.index is None, "a uniform depth needs no index array"


def test_a_ring_is_doubled_and_one_slot_deeper_than_the_deepest_read() -> None:
    """Two writes and a contiguous window, so the moving origin costs no
    modulo and no copy."""
    plan = _array_plan(lambda: hairball(delay=(1, 5)))
    rings = [buffer for buffer in plan.buffers if buffer.role == "history"]
    assert len(rings) == 1
    depth = max(
        block.read.window_depth
        for block in _array_blocks(plan)
        if isinstance(block.read, (WindowGather, ExpandedMatvec))
    )
    assert rings[0].shape == (2 * (depth + 1), 8, None)


def test_a_synaptic_delay_folds_into_the_column_space() -> None:
    """`D` multiplies the index space, not the call count."""
    plan = _array_plan(lambda: hairball(delay=(1, 5)))
    reads = [b.read for b in _array_blocks(plan) if isinstance(b.read, ExpandedMatvec)]
    assert len(reads) == 1
    read = reads[0]
    assert read.kernel.n_in == (read.window_depth + 1) * read.n_src
    assert read.kernel.selection.strategy == "sparse", "expansion makes it very sparse"
    # One matvec, whatever the delay distribution is.
    block = _block(plan, read_of=read)
    assert not [s for s in block.steps if isinstance(s, MatvecStep)]


def test_a_block_slices_only_as_deep_as_it_reads() -> None:
    """Storage is shared per source; the window is per block.

    No corpus network has two readers of one source at different depths, so this builds
    one: a block reaching depth 1 over a ring sized 3 gathers across two blocks of
    columns, not four.
    """
    graph = _two_readers_at_different_depths()
    plan = lower(
        graph,
        CompileConfig(
            use_calibration=False, strategy_overrides={"*": "array"}
        ),
    )
    windows = {
        block.dst: block.read.window_depth
        for block in _array_blocks(plan)
        if isinstance(block.read, WindowGather)
    }
    assert set(windows.values()) == {1, 3}

    ring = _buffer(plan, "_h_p0_output")
    assert ring.shape[0] == 2 * (3 + 1), "sized by the deepest reader"


def test_a_post_delay_buffers_the_blocks_own_currents() -> None:
    """A `post` delay's buffer belongs to the block, not to a population.

    `biased_delay` is the only case: retiming does not move a delay across a bias, so
    the block buffers currents.
    """
    plan = _array_plan(NETWORKS["biased_delay"])
    post = [
        (block, step)
        for block in _array_blocks(plan)
        for step in block.steps
        if isinstance(step, PostDelayStep)
    ]
    assert len(post) == 1
    block, step = post[0]
    assert block.delay_kind == "post"
    assert step.buffer.startswith(f"_d_{block.key}_")
    assert _buffer(plan, step.buffer).role == "post"
    assert not [b for b in plan.buffers if b.role == "history"], (
        "the delay is on currents, so no population has a spike history"
    )


# -- liveness --------------------------------------------------------------------------


def test_a_register_is_written_in_place_when_nothing_reads_it_later() -> None:
    plan = _plan(NETWORKS["lif_chain"])
    assert plan.populations[0].commit == {"v": True}


def test_a_register_read_after_it_is_written_gets_a_shadow(tmp_path: Path) -> None:
    """The ping-pong case, which no corpus primitive reaches.

    `LatchLIF` also shadows, but because its `latched` register is assigned a bare input
    leaf, which must be copied whatever liveness says; a test relying on it would pass
    with the liveness comparison deleted.

    Here `self.prev.a` is read by a value that depends on the new `a`, so the read is
    forced after the write in topological order.
    """
    ast = load_primitive(
        """
class Ordered(nirx.NonSpikingPrimitive):
    a = nirx.State(init=0.0)
    b = nirx.State(init=0.0)
    i = nirx.InputPort()

    def step(self) -> None:
        self.a = self.i * 2.0
        self.b = self.prev.a + self.a
        self.output = self.b
""",
        tmp_path,
    )
    target = ast.state_next["a"]
    leaf = _state_leaf(ast, "a")
    readers = [i for i, node in enumerate(ast.values) if leaf in node.args]
    assert max(readers) > target, "not vacuous: the old value is read after the write"
    assert _liveness(ast)["a"] is False


def test_a_bare_leaf_result_is_copied_whatever_liveness_says() -> None:
    """The other reason to shadow, which `LatchLIF` exercises.

    ``self.latched = self.gate`` names an input leaf as the register's next value. There
    is no ufunc whose ``out=`` could be redirected, so the commit is a copy.
    """
    plan = _plan(NETWORKS["latch_net"])
    population = plan.populations[0]
    assert population.commit["latched"] is False
    assert not population.ast.values[population.ast.state_next["latched"]].args
    assert population.commit["v"] is True


def test_two_states_sharing_one_result_cannot_both_own_it(tmp_path: Path) -> None:
    """Hash-consing makes this reachable: one expression, two registers, one buffer."""
    ast = load_primitive(
        """
class Twinned(nirx.NonSpikingPrimitive):
    a = nirx.State(init=0.0)
    b = nirx.State(init=0.0)
    i = nirx.InputPort()

    def step(self) -> None:
        self.a = self.i * 2.0
        self.b = self.i * 2.0
        self.output = self.a + self.b
""",
        tmp_path,
    )
    assert ast.state_next["a"] == ast.state_next["b"], "hash-consed to one value"
    assert sorted(_liveness(ast).values()) == [False, True]


def test_an_in_place_register_is_not_also_given_a_temporary(
    corpus_plan: PythonPlan,
) -> None:
    """The register is the value's home; a temp beside it would be a wasted copy."""
    names = {buffer.name for buffer in corpus_plan.buffers}
    for population in corpus_plan.populations:
        for name, in_place in population.commit.items():
            if not in_place:
                continue
            target = population.ast.state_next[name]
            assert f"_t_{population.key}_{target}" not in names


# -- option validation ----------------------------------------------------------------


def test_rng_chunk_below_one_is_refused() -> None:
    with pytest.raises(NircastError) as caught:
        _plan(NETWORKS["lif_chain"], rng_chunk=0)
    assert caught.value.code == "unsupported-option"
    assert "rng_chunk" in str(caught.value)


@pytest.mark.parametrize("frac_bits", [-1, 64, 65])
def test_frac_bits_outside_0_to_63_is_refused(frac_bits: int) -> None:
    """`frac_bits` is passed straight to `np.right_shift`, which is platform-undefined
    at 64 and above. Checked with no graph in hand, like `rng_chunk`/`batch`."""
    with pytest.raises(NircastError) as caught:
        _plan(NETWORKS["lif_chain"], frac_bits=frac_bits)
    assert caught.value.code == "unsupported-option"
    assert "frac_bits" in str(caught.value)


def test_frac_bits_at_the_boundary_is_accepted() -> None:
    """63 is the largest value `np.right_shift` on an `int64` array still defines."""
    _plan(NETWORKS["lif_chain"], frac_bits=63, domain="float64")


def _ranged_li_graph() -> nir.NIRGraph:
    """`Input → LI → Output` with a declared boundary range, so range inference can
    analyze it (corpus networks declare none)."""
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([4])},
                metadata={
                    "nirx.dtype": "real", "nirx.range": np.array([-1.0, 1.0])
                },
            ),
            "li": nir.LI(
                tau=np.full(4, 10.0), r=np.ones(4), v_leak=np.zeros(4)
            ),
            "output": nir.Output(output_type={"output": np.array([4])}),
        },
        edges=[("input", "li"), ("li", "output")],
    )


def test_domain_fixed_reports_range_inference_before_the_stage_refusal() -> None:
    """`lif_chain`'s boundary declares no `nirx.range=`, so `domain='fixed'` reports
    range inference's `unbounded-boundary`."""
    with pytest.raises(NircastError) as caught:
        _plan(NETWORKS["lif_chain"], domain="fixed")
    assert caught.value.code == "unbounded-boundary"


def test_domain_fixed_on_an_analyzable_graph_realizes_generic_fixed() -> None:
    """Once range inference is satisfied, `domain='fixed'` compiles a real-valued `LI`
    driven directly by an unweighted boundary (`test_fixed_domain.py` covers more)."""
    plan = _plan(_ranged_li_graph, domain="fixed")
    assert plan.populations[0].frac_bits == 8


def test_a_profile_is_accepted_and_ignored() -> None:
    """`profile` is accepted and ignored by the Python target."""
    plan = _plan(NETWORKS["lif_chain"], profile=object())
    assert json.loads(plan.to_json())["config"]["profile"] is True


def test_every_documented_default_compiles() -> None:
    config = CompileConfig()
    assert config.target == "python"
    _plan(NETWORKS["lif_chain"])


# -- the plan as an artifact -----------------------------------------------------------


def test_every_array_reference_resolves(corpus_plan: PythonPlan) -> None:
    for reference in _array_refs(corpus_plan):
        stored = corpus_plan.arrays[reference.key]
        assert tuple(stored.shape) == reference.shape
        assert str(stored.dtype) == reference.dtype


def test_buffer_names_are_unique(corpus_plan: PythonPlan) -> None:
    """Buffer names become attributes on one generated class, so a collision is
    silent."""
    names = [buffer.name for buffer in corpus_plan.buffers]
    assert len(names) == len(set(names))


def test_the_plan_serializes_and_the_digests_are_present(
    corpus_plan: PythonPlan,
) -> None:
    document = json.loads(corpus_plan.to_json())
    assert document["schema"] == 1
    assert document["target"] == "python"
    for entry in _json_arrays(document):
        assert isinstance(entry["sha256"], str)
        assert len(entry["sha256"]) == 64


def test_lowering_is_deterministic() -> None:
    """The same graph produces the same plan, or `net.py` cannot be byte-identical
    across two compiles.
    """
    with collect():
        graph = normalize(import_graph(NETWORKS["mixed_net"]()))
    with warnings.catch_warnings():
        # mixed_net's warning[narrowing-int-port].
        warnings.simplefilter("ignore", NircastWarning)
        first, second = lower(graph), lower(graph)
    assert first.to_json() == second.to_json()
    assert set(first.arrays) == set(second.arrays)
    for key, array in first.arrays.items():
        assert np.array_equal(array, second.arrays[key])


def test_the_source_fingerprint_is_recorded_even_without_a_file(
    corpus_plan: PythonPlan,
) -> None:
    """`nircast explain` can call a build stale for an in-memory graph too."""
    assert len(corpus_plan.source.fingerprint) == 64
    assert corpus_plan.source.path is None


def test_the_identity_map_is_in_plan_keys(corpus_plan: PythonPlan) -> None:
    """The identity map uses the keys the buffers are named after."""
    keys = {population.key for population in corpus_plan.populations}
    assert corpus_plan.identity
    for _name, (key, start, stop) in corpus_plan.identity.items():
        assert key in keys
        assert 0 <= start < stop


def test_memory_scales_with_the_runtime_batch(corpus_plan: PythonPlan) -> None:
    """Shape is `(N, B)` and `B` is a constructor argument, not baked in."""
    one = corpus_plan.memory(1)
    assert corpus_plan.memory(4) > one
    per_batch = sum(
        buffer.nbytes(1) for buffer in corpus_plan.buffers if None in buffer.shape
    )
    assert corpus_plan.memory(4) - one == 3 * per_batch


def test_the_plan_carries_the_peepholed_ast_not_the_stored_one() -> None:
    """The plan carries the peepholed AST, which is the one the emitter sees."""
    plan = _plan(NETWORKS["lif_chain"])
    stored = resolve(DEFAULT)["LIF"].primitive
    executed = plan.populations[0].ast
    assert "exp" not in {node.op for node in executed.values}
    assert len(executed.values) < len(stored.values)
    assert "param" not in {node.op for node in executed.values}


# -- helpers ---------------------------------------------------------------------------


def _state_dtype(plan: PythonPlan, key: str, name: str) -> str:
    return _buffer(plan, f"_s_{key}_{name}").dtype


def _buffer(plan: PythonPlan, name: str) -> BufferSpec:
    for buffer in plan.buffers:
        if buffer.name == name:
            return buffer
    raise AssertionError(f"no buffer named {name!r}")


def _block(
    plan: PythonPlan, key: str = "", *, read_of: Read | None = None
) -> BlockPlan:
    for block in _array_blocks(plan):
        by_key = bool(key) and block.key == key
        by_read = read_of is not None and block.read is read_of
        if by_key or by_read:
            return block
    raise AssertionError(f"no block {key or read_of!r}")


def _array_blocks(plan: PythonPlan) -> list[BlockPlan]:
    """The blocks with an array pipeline. A scalar consumer's blocks have none."""
    return [block for block in plan.blocks if isinstance(block, BlockPlan)]


def _kernels(container: PythonPlan | AnyBlockPlan) -> list[MatrixKernel]:
    """Every array kernel in the container. A scalar block has none, by construction."""
    blocks = (
        container.blocks if isinstance(container, PythonPlan) else (container,)
    )
    kernels: list[MatrixKernel] = []
    for block in blocks:
        if not isinstance(block, BlockPlan):
            continue
        if isinstance(block.read, ExpandedMatvec):
            kernels.append(block.read.kernel)
        for step in block.steps:
            if isinstance(step, MatvecStep):
                kernels.append(step.kernel)
    return kernels


def _read_dtype(block: BlockPlan) -> str:
    read = block.read
    if isinstance(read, ExpandedMatvec):
        return read.kernel.dtype
    return read.dtype


def _array_refs(value: object) -> Iterator[ArrayRef]:
    if isinstance(value, ArrayRef):
        yield value
    elif isinstance(value, PythonPlan):
        for group in (value.populations, value.boundaries, value.blocks, value.buffers):
            yield from _array_refs(group)
    elif hasattr(value, "__dataclass_fields__"):
        for name in value.__dataclass_fields__:
            yield from _array_refs(getattr(value, name))
    elif isinstance(value, dict):
        for item in value.values():
            yield from _array_refs(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _array_refs(item)


def _json_arrays(document: object) -> Iterator[dict[str, object]]:
    if isinstance(document, dict):
        if "sha256" in document and "array" in document:
            yield document
            return
        for value in document.values():
            yield from _json_arrays(value)
    elif isinstance(document, list):
        for value in document:
            yield from _json_arrays(value)


def _perturb_int_block(graph: PopulationGraph) -> PopulationGraph:
    """Make the matrix feeding `IntegerLIF`'s `int` port fractional."""
    blocks = []
    for block in graph.blocks:
        if block.dst.startswith("nirx.integer_lif"):
            stage = block.stages[0]
            assert isinstance(stage, MatrixStage)
            broken = dataclasses.replace(stage, data=stage.data + 0.5)
            block = dataclasses.replace(block, stages=(broken,))
        blocks.append(block)
    return dataclasses.replace(graph, blocks=tuple(blocks))


def _one_population_graph(ast: PrimitiveDef) -> PopulationGraph:
    """A single population wired boundary-to-boundary, for capability tests."""
    port = ast.inputs[0].name
    out = ast.outputs[0].name
    population = Population(
        id="pop@L0",
        primitive=ast,
        specialized=ast,
        level=0,
        n=1,
        members=(Member("n0", (), 0, ()),),
        params={},
        init={decl.name: decl.init for decl in ast.state},
    )
    boundaries = (
        Boundary(name="in", kind="input", shape=(1,)),
        Boundary(name="out", kind="output", shape=(1,)),
    )
    blocks = (
        Block("in", "output", "pop@L0", port, (), 1, 1),
        Block("pop@L0", out, "out", "input", (), 1, 1),
    )
    return PopulationGraph((population,), boundaries, blocks)


def _two_readers_at_different_depths() -> PopulationGraph:
    """One source read at depth 1 by one block and depth 3 by another.

    Built by hand because no corpus network has this shape.
    """
    lif = resolve(DEFAULT)["LIF"].primitive
    populations = tuple(
        Population(
            id=f"nir.lif@L{level}",
            primitive=lif,
            specialized=lif,
            level=level,
            n=2,
            members=(Member(f"n{level}", (), 0, (2,)),),
            params={decl.name: 1.0 for decl in lif.params},
            init={decl.name: decl.init for decl in lif.state},
        )
        for level in (0, 1)
    )
    boundaries = (Boundary(name="out", kind="output", shape=(2,)),)
    source = "nir.lif@L0"
    blocks = (
        Block(
            source,
            "output",
            "nir.lif@L1",
            "input",
            (DelayStage(np.array([3, 3])),),
            2,
            2,
        ),
        Block(source, "output", "out", "input", (DelayStage(np.array([1, 1])),), 2, 2),
    )
    return PopulationGraph(populations, boundaries, blocks)
