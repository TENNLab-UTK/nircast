"""The reference evaluator.

First, the closed-form corpus, driven through the graph rather than one neuron,
reproduces the analytic potentials and spike times. A `Trajectory` is one neuron under
constant drive with no delay and no second population, so that alone covers only
`interp.step` plus boundary routing. The groups after it test what the evaluator adds:
the delay machinery, the ring-buffer discipline that decides whether a level sees this
timestep's spikes or last timestep's, and the gather.

The hairball's two renderings are not evaluated: they are already
`population_fingerprint`-equal, so evaluating both would compare a graph against itself.
"""

from __future__ import annotations

import nir
import nirx
import numpy as np
import pytest
import scipy.signal
from nirx.diagnostics import NirxError
from scipy.sparse import csr_matrix

from nircast.diagnostics import NircastError, collect
from nircast.ir import (
    Conv2dStage,
    DelayStage,
    Evaluator,
    MatrixStage,
    PopulationGraph,
    SumPool2dStage,
    VerifyError,
)
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from tests.corpus.closed_form import TRAJECTORIES, Trajectory
from tests.corpus.networks import (
    NETWORKS,
    biased_delay,
    hairball,
    input_less,
    lif_chain,
    mixed_net,
    narrowing_source,
    noisy,
    scnn,
    trajectory_net,
)


def _prepare(graph: nir.NIRGraph, **kwargs: object) -> PopulationGraph:
    """Import then normalize, swallowing the diagnostics import is entitled to."""
    with collect():
        return normalize(import_graph(graph, **kwargs))  # type: ignore[arg-type]


def _drive(evaluator: Evaluator, values: list[float], steps: int) -> list[list[float]]:
    """`steps` timesteps of one constant frame, returning the sole output each time."""
    name = evaluator.graph.outputs()[0].name
    return [evaluator.step({"input": values})[name] for _ in range(steps)]


# -- 1. the closed-form corpus, through the graph -------------------------------------


@pytest.mark.parametrize(
    "trajectory", TRAJECTORIES, ids=lambda t: t.primitive_name
)
def test_the_closed_form_holds_through_the_graph(trajectory: Trajectory) -> None:
    """Analytic potentials, and the spike time exactly.

    The expectations in `closed_form.py` import nothing from `nircast`, so this compares
    two derivations. The membrane closed form describes an unreset trajectory, so it is
    asserted only before the first spike; past that point the analytic statement is the
    spike time.
    """
    graph = _prepare(trajectory_net(trajectory))
    evaluator = Evaluator(graph, seed=0)
    (population,) = graph.populations
    spiking = trajectory.first_spike is not None

    fired_at: int | None = None
    for t in range(1, trajectory.steps + 1):
        outputs = evaluator.step({"input": [trajectory.drive]})
        registers = evaluator.state[population.id]

        if trajectory.first_spike is None or t < trajectory.first_spike:
            assert registers["v"][0] == pytest.approx(trajectory.membrane(t), abs=1e-12)
        if trajectory.synapse is not None:
            assert registers["i_syn"][0] == pytest.approx(
                trajectory.synapse(t), abs=1e-12
            )
        if spiking and fired_at is None and outputs["output"][0] != 0.0:
            fired_at = t

    assert fired_at == trajectory.first_spike


def test_the_threshold_is_still_strict_at_graph_level() -> None:
    """`nir.if`'s scenario lands exactly on its threshold at t = 4.

    Driving it through a graph checks strict `>` where a gather, a coercion, or a
    boundary could perturb the value by an ulp and move the spike a timestep; the
    scenario is arranged to be exactly representable for that reason.
    """
    (trajectory,) = [t for t in TRAJECTORIES if t.primitive_name == "nir.if"]
    evaluator = Evaluator(_prepare(trajectory_net(trajectory)))
    frames = _drive(evaluator, [trajectory.drive], 6)
    assert [frame[0] for frame in frames] == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def test_a_population_reproduces_the_single_neuron_trajectory() -> None:
    """Eight identical neurons under identical drive agree with the closed form.

    Checks that the per-neuron loop indexes its parameters and registers rather than
    reusing neuron 0's, a bug invisible at `n = 1`.
    """
    (trajectory,) = [t for t in TRAJECTORIES if t.primitive_name == "nir.lif"]
    graph = _prepare(trajectory_net(trajectory, n=8))
    evaluator = Evaluator(graph)
    (population,) = graph.populations

    for t in range(1, trajectory.first_spike or 10):
        evaluator.step({"input": [trajectory.drive] * 8})
        potentials = evaluator.state[population.id]["v"]
        assert potentials == pytest.approx([trajectory.membrane(t)] * 8, abs=1e-12)


def test_the_specialized_and_unfolded_asts_agree() -> None:
    """Folding is a specialization, so both ASTs must produce the same trajectory.

    Checked on a graph, where scope inference decided the parameters were uniform; that
    is where `fold` is called in practice (`passes/normalize/coalesce.py`).
    """
    from dataclasses import replace

    graph = _prepare(lif_chain(n=4))
    unfolded = PopulationGraph(
        populations=tuple(
            replace(population, specialized=population.primitive)
            for population in graph.populations
        ),
        boundaries=graph.boundaries,
        blocks=graph.blocks,
        nir_version=graph.nir_version,
        metadata=dict(graph.metadata),
    )

    drive = np.full((40, 4), 0.8)
    assert Evaluator(graph).run(drive, reset=True)["output"] == pytest.approx(
        Evaluator(unfolded).run(drive, reset=True)["output"]
    )


# -- 2. delay semantics, one claim per kind -------------------------------------------


def test_an_explicit_delay_shifts_the_signal_by_exactly_d() -> None:
    """A `Delay(d)` emits what arrived `d` timesteps ago, and zeros before that.

    Delay registers initialize to 0, so the first `d` outputs are zero.
    """
    graph = _prepare(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([1])}),
                "wait": nir.Delay(delay=np.array([3])),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "wait"), ("wait", "output")],
            type_check=False,
        )
    )
    ramp = np.arange(1.0, 9.0).reshape(8, 1)
    produced = Evaluator(graph).run(ramp, reset=True)["output"].ravel()
    assert produced.tolist() == [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_the_four_delay_kinds_are_all_reachable() -> None:
    """Every `delay_kind` the IR can produce is exercised by something below.

    The four dispatch to different reads: no history, source history at one depth per
    presynaptic neuron, source history indexed per connection, and a buffer on the
    block's output. Nothing else in the suite would notice if two of them were swapped.
    """
    found: set[str] = set()
    for graph in (
        _prepare(lif_chain(n=2)),
        _prepare(hairball(form="population", n=8, delay=1)),
        _prepare(hairball(form="population", n=8, delay=(1, 5))),
        _prepare(biased_delay()),
    ):
        found.update(block.delay_kind for block in graph.blocks)
    assert found == {"none", "axonal", "synaptic", "post"}


def test_an_axonal_delay_reads_the_source_at_one_depth_per_neuron() -> None:
    """The axonal case: all synapses out of `j` share `d(j)`.

    Two source neurons with different delays into one destination, so a read that used
    one depth for the whole block would be visibly wrong.
    """
    graph = _prepare(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([2])}),
                "wait": nir.Delay(delay=np.array([1, 3])),
                "fc": nir.Linear(weight=np.array([[1.0, 10.0]])),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "wait"), ("wait", "fc"), ("fc", "output")],
            type_check=False,
        )
    )
    (block,) = graph.blocks
    assert block.delay_kind == "axonal"

    frames = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0], [5.0, 5.0]])
    produced = Evaluator(graph).run(frames, reset=True)["output"].ravel()
    # At timestep t the block reads element 0 at t-1 (weight 1) and element 1 at t-3
    # (weight 10); anything before the run is a zero register.
    #   t=1: 0            t=2: 1            t=3: 2
    #   t=4: 3 + 10*1     t=5: 4 + 10*2
    assert produced.tolist() == [0.0, 1.0, 2.0, 13.0, 24.0]


def test_a_synaptic_delay_puts_the_depth_in_the_index_space() -> None:
    """Delays that vary within a fanout: `Σⱼ Wᵢⱼ · sⱼ(t - dᵢⱼ)`.

    Written in NIR as parallel `Delay(d) → Linear(W_d)` branches, which normalization
    re-fuses into one matrix carrying per-connection delays. One source reaching one
    destination twice at two depths is the smallest graph where an axonal read cannot
    stand in.
    """
    graph = _prepare(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([1])}),
                "d1": nir.Delay(delay=np.array([1])),
                "d4": nir.Delay(delay=np.array([4])),
                "w1": nir.Linear(weight=np.array([[1.0]])),
                "w4": nir.Linear(weight=np.array([[100.0]])),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[
                ("input", "d1"),
                ("input", "d4"),
                ("d1", "w1"),
                ("d4", "w4"),
                ("w1", "output"),
                ("w4", "output"),
            ],
            type_check=False,
        )
    )
    ramp = np.arange(1.0, 8.0).reshape(7, 1)
    produced = Evaluator(graph).run(ramp, reset=True)["output"].ravel()
    expected = [
        (ramp[t - 1, 0] if t >= 1 else 0.0)
        + 100.0 * (ramp[t - 4, 0] if t >= 4 else 0.0)
        for t in range(7)
    ]
    assert produced.tolist() == expected


def test_a_post_delay_buffers_currents_including_the_bias() -> None:
    """A post delay buffers currents, so the bias is delayed too.

    `biased_delay` is an identity `Affine` with `bias = 1` followed by `Delay(2)`, so
    what reaches the neuron is `input(t-2) + 1`, and 0 (not 1) for the first two
    timesteps. That startup transient is why retiming does not move this delay.
    """
    graph = _prepare(biased_delay(n=1, delay=2, bias=1.0))
    (block,) = [b for b in graph.blocks if b.src == "input"]
    assert block.delay_kind == "post"

    evaluator = Evaluator(graph)
    (population,) = graph.populations
    ramp = [3.0, 5.0, 7.0, 11.0, 13.0]
    arriving = [0.0, 0.0, 3.0 + 1.0, 5.0 + 1.0, 7.0 + 1.0]

    potential = 0.0
    for value, expected in zip(ramp, arriving, strict=True):
        evaluator.step({"input": [value]})
        # The LIF's update, from the parameters `shapes._lif` supplies.
        potential = potential + (1 / 20.0) * (0.0 - potential + expected)
        assert evaluator.state[population.id]["v"][0] == pytest.approx(potential)


def test_delays_in_series_add_when_executed() -> None:
    """Fusion collapses `Delay(2) → Delay(3)` to `Delay(5)`; running it agrees."""
    graph = _prepare(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([1])}),
                "a": nir.Delay(delay=np.array([2])),
                "b": nir.Delay(delay=np.array([3])),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "a"), ("a", "b"), ("b", "output")],
            type_check=False,
        )
    )
    ramp = np.arange(1.0, 10.0).reshape(9, 1)
    produced = Evaluator(graph).run(ramp, reset=True)["output"].ravel()
    assert produced.tolist() == [0.0] * 5 + [1.0, 2.0, 3.0, 4.0]


# -- 3. the ring-buffer discipline ----------------------------------------------------


def _chain(length: int, *, delay: int | None = None) -> nir.NIRGraph:
    """`Input → (Scale → )* Output`, optionally with one `Delay` in the middle.

    `nir.Scale` is feedthrough and stateless, so a chain of them is a pure combinational
    path: the boundary value must arrive at the output in the same timestep, multiplied.
    That makes the level structure observable in one number.
    """
    nodes: dict[str, nir.NIRNode] = {
        "input": nir.Input(input_type={"input": np.array([1])})
    }
    edges: list[tuple[str, str]] = []
    previous = "input"
    for index in range(length):
        name = f"scale{index}"
        nodes[name] = nir.Scale(scale=np.array([2.0]))
        edges.append((previous, name))
        previous = name
    if delay is not None:
        nodes["wait"] = nir.Delay(delay=np.array([delay]))
        edges.append((previous, "wait"))
        previous = "wait"
    nodes["output"] = nir.Output(output_type={"output": np.array([1])})
    edges.append((previous, "output"))
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


def test_feedthrough_propagates_within_one_timestep() -> None:
    """Three feedthrough neurons in series, at three levels, in one timestep.

    If a level read slot 0 before its producer wrote it, or read slot 1 by mistake, the
    input would take three timesteps to reach the output instead of arriving scaled by 8
    immediately. The failure looks like plausible lagging results, so it is tested by a
    number rather than a shape.
    """
    graph = _prepare(_chain(3))
    assert graph.depth == 3

    produced = Evaluator(graph).run(np.array([[1.0], [0.0], [0.0]]), reset=True)
    assert produced["output"].ravel().tolist() == [8.0, 0.0, 0.0]


def test_a_delay_on_the_same_chain_costs_a_timestep() -> None:
    """The control for the test above: same arithmetic, different timing."""
    graph = _prepare(_chain(3, delay=1))
    produced = Evaluator(graph).run(np.array([[1.0], [0.0], [0.0]]), reset=True)
    assert produced["output"].ravel().tolist() == [0.0, 8.0, 0.0]


def test_a_recurrent_edge_reads_last_timesteps_spikes() -> None:
    """The SRNN's cut edge: a level-1 population feeding a level-0 one.

    The consumer runs before the producer in the sweep, so its depth-1 read must be
    `t-1` rather than whatever slot 1 held before rotation. Rotating at the timestep
    boundary rather than lazily makes those the same thing.
    """
    graph = _prepare(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([1])}),
                "front": nir.Scale(scale=np.array([1.0])),
                "back": nir.Scale(scale=np.array([1.0])),
                "wait": nir.Delay(delay=np.array([1])),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[
                ("input", "front"),
                ("front", "back"),
                ("back", "wait"),
                ("wait", "front"),
                ("back", "output"),
            ],
            type_check=False,
        )
    )
    # front sums the boundary and last timestep's `back`; back is the identity, so the
    # output is the running sum of the drive.
    produced = Evaluator(graph).run(np.ones((5, 1)), reset=True)["output"].ravel()
    assert produced.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_reading_a_source_before_it_runs_is_a_compiler_bug() -> None:
    """A depth-0 read of an unwritten source raises `VerifyError`.

    Constructed by hand, because normalization cannot produce it. Such a read means a
    consumer ran before its producer, so it is a compiler bug rather than a diagnostic
    (`ir/verify.py`).
    """
    graph = _prepare(lif_chain(n=2))
    evaluator = Evaluator(graph)
    (population,) = graph.populations
    history = evaluator._history[population.id, "output"]

    history.rotate()
    with pytest.raises(VerifyError, match="depth 0 before it was written"):
        history.read(0)


# -- 4. the gather, reset, and determinism --------------------------------------------


def test_several_blocks_into_one_port_sum() -> None:
    """NIR axiom 2.2.2, at the boundary: `mixed_net` has three producers on `output`."""
    graph = _prepare(mixed_net(n=3))
    into_output = [b for b in graph.blocks if b.dst == "output"]
    assert len(into_output) == 3

    evaluator = Evaluator(graph)
    # Integral drive: one of the three producers is an `IntegerLIF` behind an integer
    # matrix, and its input port is declared `int`.
    drive = np.ones((12, 3))
    total = evaluator.run(drive, reset=True)["output"]

    # Each producer alone, by zeroing the other two blocks' contributions; the gather
    # must sum them.
    evaluator.reset()
    per_block = np.zeros_like(total)
    for t in range(12):
        evaluator.step({"input": [1.0] * 3})
        for index, block in enumerate(graph.blocks):
            if block.dst != "output":
                continue
            values = evaluator._eval_block(index, block)
            per_block[t, block.dst_offset : block.dst_offset + len(values)] += values
    assert total == pytest.approx(per_block)


def test_an_input_less_neuron_receives_exactly_zero() -> None:
    """An empty CSR row contributes nothing: no `pad_empty_rows`, no neighbour's value.

    The trap belongs to `add.reduceat`; a per-row loop does not iterate. Checking it
    here makes the fixup a target's choice rather than an obligation the IR imposes on
    everyone.
    """
    graph = _prepare(input_less(n=4, silent=1))
    (block,) = [b for b in graph.blocks if b.dst.startswith("nir.lif")]
    assert block.has_empty_rows

    evaluator = Evaluator(graph)
    (population,) = graph.populations
    # Four steps: enough for the connected neurons to charge visibly, short of the
    # fifth, where they cross the threshold and reset to 0 (making "still zero"
    # indistinguishable from "received nothing").
    for _ in range(4):
        evaluator.step({"input": [5.0, 5.0, 5.0, 5.0]})
    potentials = evaluator.state[population.id]["v"]
    assert potentials[1] == 0.0
    assert all(potentials[index] > 0.5 for index in (0, 2, 3))


def test_reset_restores_the_starting_state() -> None:
    graph = _prepare(lif_chain(n=4))
    evaluator = Evaluator(graph, seed=7)
    drive = np.full((15, 4), 0.9)

    first = evaluator.run(drive, reset=True)["output"]
    second = evaluator.run(drive, reset=True)["output"]
    assert first == pytest.approx(second)
    assert evaluator.t == 15


def test_run_without_reset_continues_where_step_left_off() -> None:
    """`reset` is required and keyword-only so continuing is an explicit choice."""
    graph = _prepare(lif_chain(n=4))
    drive = np.full((20, 4), 0.9)

    whole = Evaluator(graph).run(drive, reset=True)["output"]

    split = Evaluator(graph)
    first = split.run(drive[:8], reset=True)["output"]
    second = split.run(drive[8:], reset=False)["output"]
    assert np.vstack([first, second]) == pytest.approx(whole)


def test_a_seeded_stochastic_run_repeats_and_an_unseeded_one_reports_its_seed() -> None:
    """A seeded run repeats; an unseeded run reports its seed."""
    graph = _prepare(noisy(n=4))
    drive = np.full((25, 4), 0.4)

    seeded = Evaluator(graph, seed=11)
    assert seeded.run(drive, reset=True)["output"] == pytest.approx(
        seeded.run(drive, reset=True)["output"]
    )

    unseeded = Evaluator(graph)
    once = unseeded.run(drive, reset=True)["output"]
    assert Evaluator(graph, seed=unseeded.seed).run(drive, reset=True)[
        "output"
    ] == pytest.approx(once)


def test_two_seeds_disagree_so_the_taps_are_really_drawn() -> None:
    """Guards the test above, which would pass if `uniform()` returned a constant."""
    graph = _prepare(noisy(n=4, noise=2.0))
    drive = np.full((25, 4), 0.4)
    left = Evaluator(graph, seed=1).run(drive, reset=True)["output"]
    right = Evaluator(graph, seed=2).run(drive, reset=True)["output"]
    assert not np.allclose(left, right)


# -- 5. the independent oracles -------------------------------------------------------


def test_the_scalar_gather_agrees_with_scipy() -> None:
    """scipy's CSR matvec shares none of our code.

    A differential test between our reference and our target checks nothing about the
    kernel if both call the same numpy; here the other side is an independent
    implementation.
    """
    graph = _prepare(hairball(form="neurons", n=12, delay=None, density=0.3))
    matrices = [
        stage
        for block in graph.blocks
        for stage in block.stages
        if isinstance(stage, MatrixStage) and stage.delays is None
    ]
    assert matrices, "the fixture is supposed to contain an undelayed matrix"

    generator = np.random.default_rng(0)
    for stage in matrices:
        reference = csr_matrix(
            (stage.data, stage.indices, stage.indptr), shape=(stage.n_out, stage.n_in)
        )
        values = generator.normal(size=stage.n_in)
        expected = reference @ values
        if stage.bias is not None:
            expected = expected + stage.bias
        from nircast.ir.eval import _matvec

        assert _matvec(stage, values.tolist()) == pytest.approx(expected)


def test_the_convolution_agrees_with_scipy() -> None:
    """Cross-correlation, NCHW, C-order: the pinned conventions, checked.

    This shows the loop implements the convention, not that the convention is NIR's. A
    kernel flip looks like poor accuracy, and only the snnTorch comparison settles it.
    """
    from nircast.ir.eval import _conv2d

    graph = _prepare(scnn())
    stages = [
        stage
        for block in graph.blocks
        for stage in block.stages
        if isinstance(stage, Conv2dStage)
    ]
    assert stages

    generator = np.random.default_rng(1)
    for stage in stages:
        channels_in, height, width = stage.in_shape
        channels_out, _, _ = stage.out_shape
        values = generator.normal(size=(channels_in, height, width))
        (pad_h_lo, pad_h_hi), (pad_w_lo, pad_w_hi) = stage.padding
        padded = np.pad(
            values, ((0, 0), (pad_h_lo, pad_h_hi), (pad_w_lo, pad_w_hi))
        )

        expected = np.stack(
            [
                sum(
                    scipy.signal.correlate2d(
                        padded[channel_in],
                        stage.weight[channel_out, channel_in],
                        "valid",
                    )
                    for channel_in in range(channels_in)
                )
                for channel_out in range(channels_out)
            ]
        )
        if stage.bias is not None:
            expected = expected + stage.bias[:, None, None]

        assert _conv2d(stage, values.ravel().tolist()) == pytest.approx(
            expected.ravel()
        )


def test_pooling_sums_its_window() -> None:
    """`SumPool2d` against an explicit reshape-and-sum over non-overlapping windows."""
    from nircast.ir.eval import _pool2d

    graph = _prepare(scnn())
    stages = [
        stage
        for block in graph.blocks
        for stage in block.stages
        if isinstance(stage, SumPool2dStage)
    ]
    assert stages

    generator = np.random.default_rng(2)
    for stage in stages:
        channels, height, width = stage.in_shape
        kernel_h, kernel_w = stage.kernel_size
        assert stage.stride == stage.kernel_size
        assert stage.padding == ((0, 0), (0, 0))
        values = generator.normal(size=(channels, height, width))
        expected = values.reshape(
            channels, height // kernel_h, kernel_h, width // kernel_w, kernel_w
        ).sum(axis=(2, 4))
        assert _pool2d(stage, values.ravel().tolist(), average=False) == pytest.approx(
            expected.ravel()
        )


# -- 6. the API contract --------------------------------------------------------------


def test_every_corpus_network_runs() -> None:
    """Smoke test over the must-import set: normalize, run ten steps, stay finite.

    Catches a stage kind reaching the evaluator with no branch for it, which a
    hand-picked fixture list can miss.
    """
    for name, builder in NETWORKS.items():
        graph = _prepare(builder())
        evaluator = Evaluator(graph, seed=0)
        # Integral, because `mixed_net`'s `IntegerLIF` declares an `int` input port and
        # a fractional value reaching it is ill-typed.
        frame = {boundary.name: [1.0] * boundary.n for boundary in graph.inputs()}
        for _ in range(10):
            produced = evaluator.step(frame)
        assert all(
            np.isfinite(values).all() for values in produced.values()
        ), f"{name} produced a non-finite output"


def test_a_bare_array_is_accepted_when_there_is_one_input() -> None:
    graph = _prepare(lif_chain(n=4))
    keyed = Evaluator(graph).run({"input": np.full((6, 4), 0.7)}, reset=True)
    bare = Evaluator(graph).run(np.full((6, 4), 0.7), reset=True)
    assert keyed["output"] == pytest.approx(bare["output"])


def test_an_input_shape_is_checked_by_element_count() -> None:
    """`(2, 8, 8)` and `(128,)` are the same drive, and `(64,)` is not."""
    graph = _prepare(scnn())
    evaluator = Evaluator(graph)
    flat = evaluator.step({"input": np.full(128, 0.1)})
    evaluator.reset()
    shaped = evaluator.step({"input": np.full((2, 8, 8), 0.1)})
    assert flat["output"] == pytest.approx(shaped["output"])

    with pytest.raises(NircastError, match="shape-mismatch"):
        evaluator.step({"input": np.full(64, 0.1)})


def test_an_unknown_or_missing_input_is_reported() -> None:
    graph = _prepare(lif_chain(n=4))
    evaluator = Evaluator(graph)
    with pytest.raises(NircastError, match="unknown-boundary"):
        evaluator.step({"nope": [0.0] * 4})
    with pytest.raises(NircastError, match="unknown-boundary"):
        evaluator.step({})


def test_a_fractional_value_reaching_an_int_port_is_a_real_diagnostic() -> None:
    """`error[non-integral-source]`, not the bare `error[internal]` `coerce_literal`
    raises for an op-result bug.

    `narrowing_source`'s weight is integral (`error[fractional-weight]` checks that at
    compile time), but `input` is a real-valued boundary with no declared dtype, so a
    fractional drive reaches `integer`'s `int`-declared port unchanged.
    """
    graph = _prepare(narrowing_source())
    evaluator = Evaluator(graph)
    with pytest.raises(NirxError, match="non-integral-source") as caught:
        evaluator.step({"input": [2.7]})
    assert "input port 'i'" in str(caught.value)
    assert "2.7" in str(caught.value)

    # An exactly-integral drive is unaffected: the check is on the value, not the
    # boundary's dtype.
    evaluator.reset()
    assert evaluator.step({"input": [3.0]})["output"] == pytest.approx([0.0])


def test_a_free_running_graph_needs_steps() -> None:
    """No driven input means no first axis to infer `T` from."""
    graph = _prepare(
        nirx.NIRGraph(
            nodes={
                "pop": nirx.LIF(
                    tau=np.full(2, 20.0),
                    r=np.ones(2),
                    v_leak=np.full(2, 2.0),
                    v_threshold=np.ones(2),
                ),
                "output": nirx.Output(output_type={"output": np.array([2])}),
            },
            edges=[("pop", "output")],
        )
    )
    with pytest.raises(NircastError, match="missing-steps"):
        Evaluator(graph).run(reset=True)

    produced = Evaluator(graph).run(reset=True, T=80)["output"]
    assert produced.shape == (80, 2)
    assert produced.sum() > 0, "a self-driving leak above threshold should spike"


def test_a_delay_stage_reaches_the_evaluator_as_a_stage_not_a_special_case() -> None:
    """`DelayStage` at the head is a source read; anywhere else it is a buffer.

    Pinned by name because the dispatch depends on position, which a refactor could
    silently normalize away.
    """
    axonal = _prepare(hairball(form="population", n=8, delay=1))
    (recurrent,) = [b for b in axonal.blocks if b.src == b.dst]
    assert isinstance(recurrent.stages[0], DelayStage)

    post = _prepare(biased_delay())
    (block,) = [b for b in post.blocks if b.src == "input"]
    assert isinstance(block.stages[0], MatrixStage)
    assert isinstance(block.stages[1], DelayStage)
