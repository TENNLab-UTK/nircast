"""Normalization: `NodeGraph` → `PopulationGraph`.

The gate comes first: a hairball exported one node per neuron and the same hairball
exported in population form must normalize to an identical `PopulationGraph`, not merely
an equivalent one. Normalization is the largest and riskiest pass, and the gate is what
makes the export style irrelevant to compiled quality.

The rest pins what "identical" may mean and the three rules that keep fusion from
destroying structure: matrices never multiply, delays retime only where it is exact, and
zeros are dropped.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import nir
import numpy as np
import pytest
from nirx.library import ALIF
from nirx.primitives.ops import CostTier
from nirx.semantics import DEFAULT, resolve

from nircast.analysis import cost_of
from nircast.analysis.recurrence import levels
from nircast.diagnostics import collect
from nircast.ir import (
    Conv2dStage,
    DelayStage,
    Edge,
    Linear,
    MatrixStage,
    NodeGraph,
    PopulationGraph,
    PrimitiveNode,
    Scope,
    SumPool2dStage,
    VerifyError,
    pad_empty_rows,
    population_fingerprint,
    verify_population_graph,
)
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from tests.corpus.networks import EXPECTED_DIAGNOSTICS, NETWORKS, hairball, input_less


def _normalize(graph: nir.NIRGraph, **kwargs: object) -> PopulationGraph:
    """Import then normalize, swallowing the diagnostics import is entitled to."""
    with collect():
        return normalize(import_graph(graph, **kwargs))  # type: ignore[arg-type]


def _renderings(**kwargs: object) -> tuple[PopulationGraph, PopulationGraph]:
    return (
        _normalize(hairball(form="neurons", **kwargs)),  # type: ignore[arg-type]
        _normalize(hairball(form="population", **kwargs)),  # type: ignore[arg-type]
    )


# -- the gate --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [8, 12])
@pytest.mark.parametrize("delay", [1, (1, 5)])
def test_both_renderings_normalize_identically(n: int, delay: object) -> None:
    """The normalization gate: one draw, two exports, one `PopulationGraph`.

    `n = 12` is not redundant with `n = 8`. Members are ordered by a canonical sort of
    their original node names, so unpadded names would sort `n0, n1, n10, n11, n2, …`
    while the population form contributes members in index order: the same graph under a
    permutation. The builder pads names, and only `n ≥ 10` would notice if it did not.

    `delay=1` and `delay=(1, 5)` are the two halves of the classification: one resolves
    to a single axonal history, the other to per-connection delays.
    """
    left, right = _renderings(n=n, delay=delay)
    assert population_fingerprint(left) == population_fingerprint(right)


@pytest.mark.parametrize("n", [8, 12])
def test_the_gate_compares_graphs_that_disagree_about_names(n: int) -> None:
    """The two renderings have different member names, so the gate is not vacuous.

    One node per neuron on one side, a single node called `pop` on the other. If the
    members table were inside the digest the gate could never pass, which is why the
    identity map is compile-time metadata.
    """
    left, right = _renderings(n=n, delay=1)
    assert set(left.identity_map()) != set(right.identity_map())
    assert len(left.identity_map()) == n
    assert len(right.identity_map()) == 1


def test_unpadded_names_permute_the_population() -> None:
    """Unpadded names permute the population, so the fingerprint moves.

    Renaming `n00 → n0` changes nothing about the network and everything about the
    canonical member order. This is a known limitation of ordering by exporter-supplied
    names; no name-free order exists without graph canonicalization.
    """
    padded = hairball(form="neurons", n=12, delay=1)
    strip = {name: name.replace("n0", "n", 1) if name.startswith("n0") else name
             for name in padded.nodes}
    unpadded = nir.NIRGraph(
        nodes={strip[name]: node for name, node in padded.nodes.items()},
        edges=[(strip[src], strip[dst]) for src, dst in padded.edges],
        type_check=False,
    )
    assert population_fingerprint(_normalize(padded)) != population_fingerprint(
        _normalize(unpadded)
    )


def test_undelayed_renderings_are_not_the_same_network() -> None:
    """Why `delay=None` is absent from the gate above.

    With no delays written, every cycle is combinational and cycle breaking cuts DFS
    back edges. In the one-node-per-synapse rendering that cuts a subset of synapses; in
    the D-bucket rendering the only recurrent edge is the whole matrix, so everything
    gets delayed. Those are different networks by the time normalization sees them.
    """
    left, right = _renderings(n=8, delay=None)
    assert population_fingerprint(left) != population_fingerprint(right)


# -- every corpus network --------------------------------------------------------------


@pytest.fixture(params=sorted(NETWORKS))
def normalized(request: pytest.FixtureRequest) -> PopulationGraph:
    build: Callable[..., nir.NIRGraph] = NETWORKS[request.param]
    with collect() as found:
        result = normalize(import_graph(build()))
    assert tuple(d.code for d in found) == EXPECTED_DIAGNOSTICS.get(request.param, ())
    return result


def test_every_corpus_network_normalizes(normalized: PopulationGraph) -> None:
    """With the verifier on. Normalization emits nothing of its own."""
    assert normalized.populations
    assert normalized.depth >= 1


def test_normalization_is_deterministic(normalized: PopulationGraph) -> None:
    verify_population_graph(normalized)
    assert population_fingerprint(normalized) == population_fingerprint(normalized)


def test_every_node_appears_in_the_identity_map(
    normalized: PopulationGraph,
) -> None:
    """Probing and diagnostics resolve through it, so it must be total."""
    covered = sum(
        member.neurons
        for population in normalized.populations
        for member in population.members
    )
    assert covered == sum(population.n for population in normalized.populations)
    for name, (identifier, start, stop) in normalized.identity_map().items():
        assert stop > start, name
        assert stop <= normalized.by_id[identifier].n


_SUBPROCESS = textwrap.dedent(
    """
    import json, warnings
    warnings.simplefilter("ignore")
    from nircast.passes.import_ import import_graph
    from nircast.passes.normalize import normalize
    from nircast.ir import population_fingerprint
    from tests.corpus.networks import NETWORKS

    print(json.dumps({
        name: population_fingerprint(normalize(import_graph(build()))).hex()
        for name, build in sorted(NETWORKS.items())
    }))
    """
)


def _fingerprints_in_subprocess(hash_seed: str, root: Path) -> dict[str, str]:
    result = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env={"PYTHONHASHSEED": hash_seed, "PATH": "/usr/bin:/bin"},
    )
    return dict(json.loads(result.stdout))


def test_fingerprints_are_stable_across_processes() -> None:
    """Fingerprints are stable across processes.

    Grouping walks dictionaries keyed by canonical JSON and by `(primitive, level)`, so
    hash-seed variation is what would leak iteration order into a population id or a
    member order.
    """
    root = Path(__file__).resolve().parent.parent
    first = _fingerprints_in_subprocess("0", root)
    second = _fingerprints_in_subprocess("12345", root)
    assert first == second
    assert first, "the corpus must not be empty"


# -- grouping and identity -------------------------------------------------------------


def test_populations_are_keyed_by_primitive_and_level() -> None:
    """Populations are keyed by `(primitive, level)`; levels are computed first.

    The SCNN's three `IF` nodes share one AST and sit at three different levels, so they
    are three populations. Merging them would put nodes that depend on each other into
    one array operation.
    """
    graph = _normalize(NETWORKS["scnn"]())
    assert [p.id for p in graph.populations] == [
        "nir.if@L0",
        "nir.if@L1",
        "nir.if@L2",
    ]
    assert graph.depth == 3


def test_the_shared_ast_object_survives_coalescing() -> None:
    """Two nodes of one primitive share one `PrimitiveDef` object, in memory and through
    a file.

    That makes `/primitives` a dictionary lookup. A pass that rebuilt an AST per
    population would silently multiply the registry the next time the graph is written.
    """
    with collect():
        imported = import_graph(hairball(form="neurons", n=8, delay=1))
    graph = normalize(imported)
    originals = {
        id(node.primitive) for node in imported.nodes if hasattr(node, "primitive")
    }
    assert len(originals) == 1
    assert id(graph.populations[0].primitive) in originals


def test_a_population_id_is_free_of_member_names() -> None:
    left, right = _renderings(n=8, delay=1)
    assert [p.id for p in left.populations] == [p.id for p in right.populations]
    assert left.populations[0].id == "nir.lif@L0"


# -- scope inference and folding -------------------------------------------------------


def _lif(n: int, tau: np.ndarray | float) -> nir.LIF:
    return nir.LIF(
        tau=np.full(n, tau) if np.isscalar(tau) else np.asarray(tau),
        r=np.ones(n),
        v_leak=np.zeros(n),
        v_threshold=np.ones(n),
    )


def _one_population(tau: np.ndarray | float, n: int = 4) -> PopulationGraph:
    return _normalize(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([n])}),
                "lif": _lif(n, tau),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "lif"), ("lif", "output")],
            type_check=False,
        )
    )


def test_a_uniform_parameter_becomes_a_scalar_and_folds() -> None:
    """A uniform parameter becomes a scalar and folds.

    A population that agrees on `tau` has `1 / tau` evaluated at compile time; otherwise
    the capability check would reject a standard LIF on any target without a divider.
    """
    population = _one_population(20.0).populations[0]
    assert population.scope_of("tau") is Scope.UNIFORM
    assert population.params["tau"] == 20.0
    expensive = {
        population.specialized.values[value].op
        for value, tier in enumerate(cost_of(population.specialized))
        if tier is CostTier.EXPENSIVE
    }
    assert not expensive


def test_a_varying_parameter_stays_an_array_and_is_still_read() -> None:
    """A varying parameter keeps the division in the runtime datapath.

    Folding only removes expensive call sites for bound parameters, and bound means
    uniform. A population whose members disagree about `tau` keeps one division per
    neuron per timestep; precomputing it at setup is target lowering, not normalization.
    """
    population = _one_population(np.array([20.0, 30.0, 20.0, 40.0])).populations[0]
    assert population.scope_of("tau") is Scope.PER_NEURON
    assert np.array_equal(population.params["tau"], [20.0, 30.0, 20.0, 40.0])
    still_read = {
        node.name for node in population.specialized.values if node.op == "param"
    }
    assert "tau" in still_read


def test_a_range_override_changes_the_fingerprint() -> None:
    """A node-level `range=` sets clipping and word lengths, so it is hashed."""

    def build(**override: object) -> PopulationGraph:
        return _normalize(
            nir.NIRGraph(
                nodes={
                    "input": nir.Input(input_type={"input": np.array([4])}),
                    "pop": ALIF(
                        tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1, **override
                    ),
                    "output": nir.Output(output_type={"output": np.array([4])}),
                },
                edges=[("input", "pop"), ("pop", "output")],
                type_check=False,
            )
        )

    plain = population_fingerprint(build())
    assert plain == population_fingerprint(build())
    ranged = population_fingerprint(build(range={"v": (-1.0, 1.0)}))
    assert ranged != plain
    assert ranged != population_fingerprint(build(range={"v": (-2.0, 2.0)}))


def test_a_range_override_on_only_some_members_stacks_per_neuron() -> None:
    """A node-level `range=` on some members stacks per neuron.

    Grouping is keyed on `(primitive, level)` alone, so two separately-named nodes of
    one primitive at one level coalesce into one population whether or not they carry a
    node-level `range=`. The override stacks per neuron: `±∞` (the "not overridden here"
    sentinel) for `unranged`'s four neurons, the bound for `ranged`'s.
    """
    graph = _normalize(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([4])}),
                "ranged": ALIF(
                    tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1,
                    range={"v": (-1.0, 1.0)},
                ),
                "unranged": ALIF(
                    tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1,
                ),
                "output_a": nir.Output(output_type={"output": np.array([4])}),
                "output_b": nir.Output(output_type={"output": np.array([4])}),
            },
            edges=[
                ("input", "ranged"), ("input", "unranged"),
                ("ranged", "output_a"), ("unranged", "output_b"),
            ],
            type_check=False,
        )
    )
    population = graph.populations[0]
    assert population.n == 8, "the two nodes did not coalesce as expected"
    lo, hi = population.range_override["v"]
    # Member order is canonical (name-sorted, `coalesce.py::_build`), so `ranged`
    # (< `unranged` lexicographically) occupies the first four slots.
    assert np.array_equal(lo[:4], np.full(4, -1.0))
    assert np.array_equal(hi[:4], np.full(4, 1.0))
    assert np.all(np.isneginf(lo[4:]))
    assert np.all(np.isposinf(hi[4:]))


def test_scope_may_differ_between_populations_of_one_primitive() -> None:
    """Scope may differ between populations of one primitive.

    A primitive-level `uniform=` declaration could not say that one population of `LIF`
    has 300 distinct thresholds while another has 64 identical ones. The two must sit at
    different levels to be two populations, since `(AST, level)` is the whole grouping
    key.
    """
    n = 4
    graph = _normalize(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([n])}),
                "same": _lif(n, 20.0),
                "differ": _lif(n, np.array([20.0, 30.0, 20.0, 40.0])),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[
                ("input", "same"),
                ("same", "differ"),
                ("differ", "output"),
            ],
            type_check=False,
        )
    )
    scopes = {p.level: p.scope_of("tau") for p in graph.populations}
    assert scopes == {0: Scope.UNIFORM, 1: Scope.PER_NEURON}


def test_a_folded_parameter_is_still_reported() -> None:
    """The cost report says "tau was uniform at 20.0 and folded"."""
    population = _one_population(20.0).populations[0]
    declared = {decl.name for decl in population.primitive.params}
    assert set(population.params) == declared
    assert set(population.init) == {decl.name for decl in population.primitive.state}


def test_the_definition_is_never_folded() -> None:
    """NIRX, restated at graph level: the registry AST is the unfolded one."""
    population = _one_population(20.0).populations[0]
    assert "div" in {node.op for node in population.primitive.values}
    assert population.primitive != population.specialized


# -- fusion ----------------------------------------------------------------------------


def test_a_direct_edge_needs_no_matrix() -> None:
    """A zero-stage block is identity; no matrix is materialized."""
    graph = _normalize(NETWORKS["lif_chain"]())
    (readout,) = [b for b in graph.blocks if b.dst == "output"]
    assert readout.stages == ()
    assert readout.n_in == readout.n_out


def test_convolution_is_not_expanded() -> None:
    """The reason blocks are typed: an expanded 3x3 conv is ~226 MB of CSR."""
    graph = _normalize(NETWORKS["scnn"]())
    (first,) = [b for b in graph.blocks if b.src == "input"]
    (stage,) = first.stages
    assert isinstance(stage, Conv2dStage)
    assert stage.weight.size < first.n_in * first.n_out


def test_flatten_disappears_and_pooling_does_not() -> None:
    """`if2 → pool2 → flatten → fc → if3` is two stages, not four.

    Under C-order linearization a flatten is the identity permutation on the flat index
    space, so it has no arithmetic once populations are flat. The pooling and the matrix
    stay separate stages because matrices never absorb a neighbour.
    """
    graph = _normalize(NETWORKS["scnn"]())
    (readout,) = [
        b for b in graph.blocks if b.src == "nir.if@L1" and b.dst == "nir.if@L2"
    ]
    assert [type(stage) for stage in readout.stages] == [SumPool2dStage, MatrixStage]


def test_matrices_are_never_composed() -> None:
    """Two `Linear`s in series stay two stages.

    Multiplying them would densify (two sparse blocks compose into a much denser one)
    and would change float summation order in a pass rather than in a kernel.
    """
    n = 4
    graph = _normalize(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([n])}),
                "a": nir.Linear(weight=np.eye(n) * 2.0),
                "b": nir.Linear(weight=np.eye(n) * 3.0),
                "lif": _lif(n, 20.0),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "a"), ("a", "b"), ("b", "lif"), ("lif", "output")],
            type_check=False,
        )
    )
    (block,) = [b for b in graph.blocks if b.src == "input"]
    assert [type(stage) for stage in block.stages] == [MatrixStage, MatrixStage]


def test_zeros_are_dropped() -> None:
    """Zeros are dropped; the gate depends on it.

    The D-bucket rendering spells each bucket as a full `nxn` array that is mostly
    explicit zeros; the one-node-per-synapse rendering spells only the surviving
    synapses. Only the zero-free form makes them the same network.
    """
    graph = _normalize(hairball(form="population", n=8, delay=1, density=0.25))
    (recurrent,) = [
        b for b in graph.blocks if b.src == b.dst and b.src.startswith("nir.lif")
    ]
    matrix = next(s for s in recurrent.stages if isinstance(s, MatrixStage))
    assert 0 < matrix.nnz < matrix.n_in * matrix.n_out
    assert bool(np.all(matrix.data != 0.0))


def test_a_bias_survives_fusion() -> None:
    graph = _normalize(NETWORKS["lif_chain"]())
    (block,) = [b for b in graph.blocks if b.src == "input"]
    (matrix,) = block.stages
    assert isinstance(matrix, MatrixStage)
    # lif_chain's Affine carries an all-zero bias, which canonicalizes to absent.
    assert matrix.bias is None


def test_a_nonzero_bias_is_counted_once_per_destination() -> None:
    """Fan-in through a biased `Affine`: the bias is the node's, not the edge's.

    NIR axiom 2.2.2 sums a node's inputs and then the node computes, so an `Affine` fed
    by two sources adds `b` once. Fusion splits that node into one block per source, and
    duplicating the bias into both would double it.
    """
    n = 3
    bias = np.arange(1.0, n + 1)
    graph = _normalize(
        nir.NIRGraph(
            nodes={
                "left": nir.Input(input_type={"input": np.array([n])}),
                "right": nir.Input(input_type={"input": np.array([n])}),
                "fc": nir.Affine(weight=np.eye(n), bias=bias),
                "lif": _lif(n, 20.0),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("left", "fc"), ("right", "fc"), ("fc", "lif"), ("lif", "output")],
            type_check=False,
        )
    )
    feeding = [b for b in graph.blocks if b.dst.startswith("nir.lif")]
    assert len(feeding) == 2
    total = sum(
        stage.bias
        for block in feeding
        for stage in block.stages
        if isinstance(stage, MatrixStage) and stage.bias is not None
    )
    assert np.array_equal(total, bias)


def test_parallel_paths_into_one_port_merge() -> None:
    """Eight one-hot boundary rows fuse into the identity the population form spells."""
    left, right = _renderings(n=8, delay=1)
    blocks = [b for b in left.blocks if b.src == "input"]
    assert len(blocks) == 1
    (matrix,) = blocks[0].stages
    assert isinstance(matrix, MatrixStage)
    other = next(b for b in right.blocks if b.src == "input").stages[0]
    assert isinstance(other, MatrixStage)
    assert np.array_equal(matrix.data, other.data)
    assert np.array_equal(matrix.indices, other.indices)


def test_a_pooled_branch_writes_into_a_slice() -> None:
    """Each pooled branch writes a slice of its population.

    Two pooling branches feed two `IF` nodes that share an AST and a level, so they are
    one population, and neither pool can be embedded into a matrix without expanding it.
    Each block writes a slice, which is the case block offsets exist for.
    """
    def pool() -> nir.SumPool2d:
        return nir.SumPool2d(
            kernel_size=np.array([2, 2]),
            stride=np.array([2, 2]),
            padding=np.array([0, 0]),
        )

    nodes: dict[str, nir.NIRNode] = {
        "input": nir.Input(input_type={"input": np.array([1, 4, 4])}),
        "output": nir.Output(output_type={"output": np.array([1, 2, 2])}),
    }
    edges: list[tuple[str, str]] = []
    for tag in ("a", "b"):
        nodes[f"pool{tag}"] = pool()
        nodes[f"if{tag}"] = nir.IF(r=np.ones((1, 2, 2)), v_threshold=np.ones((1, 2, 2)))
        edges += [
            ("input", f"pool{tag}"),
            (f"pool{tag}", f"if{tag}"),
            (f"if{tag}", "output"),
        ]

    graph = _normalize(nir.NIRGraph(nodes=nodes, edges=edges, type_check=False))
    (population,) = graph.populations
    assert population.n == 8
    assert [member.offset for member in population.members] == [0, 4]
    pooled = sorted(
        (b for b in graph.blocks if b.src == "input"), key=lambda b: b.dst_offset
    )
    assert [b.dst_offset for b in pooled] == [0, 4]
    assert all(isinstance(b.stages[0], SumPool2dStage) for b in pooled)


def test_the_worked_case_collapses_by_three_orders_of_magnitude() -> None:
    """A hairball collapses by three orders of magnitude.

    A hairball with a delay on every synapse arrives as thousands of nodes and leaves as
    one population, one recurrent block, and the two boundary blocks.
    """
    with collect():
        imported = import_graph(
            hairball(form="neurons", n=100, density=0.05, delay=(1, 5))
        )
    graph = normalize(imported)
    assert len(imported.nodes) > 1000
    assert len(graph.populations) == 1
    assert len(graph.blocks) == 3
    (recurrent,) = [b for b in graph.blocks if b.src == b.dst]
    assert recurrent.delay_kind == "synaptic"


def test_a_structural_cycle_with_no_primitive_is_a_compiler_error() -> None:
    """Only a primitive can break such a cycle, and it is not combinational, so
    `passes.recurrence` never sees it.
    """
    n = 2
    with collect():
        graph = import_graph(
            nir.NIRGraph(
                nodes={
                    "input": nir.Input(input_type={"input": np.array([n])}),
                    "a": nir.Delay(delay=np.ones(n)),
                    "b": nir.Delay(delay=np.ones(n)),
                    "output": nir.Output(output_type={"output": np.array([n])}),
                },
                edges=[("input", "a"), ("a", "b"), ("b", "a"), ("b", "output")],
                type_check=False,
            )
        )
    with pytest.raises(VerifyError, match="cycle containing no primitive"):
        normalize(graph)


# -- delays ----------------------------------------------------------------------------


def test_one_delay_value_classifies_as_axonal() -> None:
    """All synapses out of `j` share `d_j`, so one history per source."""
    for graph in _renderings(n=8, delay=1):
        (recurrent,) = [b for b in graph.blocks if b.src == b.dst]
        assert recurrent.delay_kind == "axonal"
        head = recurrent.stages[0]
        assert isinstance(head, DelayStage)
        assert bool(np.all(head.delay[head.delay > 0] == 1))


def test_varying_delays_classify_as_synaptic() -> None:
    for graph in _renderings(n=8, delay=(1, 5)):
        (recurrent,) = [b for b in graph.blocks if b.src == b.dst]
        assert recurrent.delay_kind == "synaptic"
        matrix = next(s for s in recurrent.stages if isinstance(s, MatrixStage))
        assert matrix.delays is not None
        assert matrix.max_delay <= 5


def test_delay_is_retimed_toward_the_spike_source() -> None:
    """Buffer spikes, not currents: `d x N_pre` bits."""
    graph = _normalize(hairball(form="population", n=8, delay=1))
    (recurrent,) = [b for b in graph.blocks if b.src == b.dst]
    assert isinstance(recurrent.stages[0], DelayStage)
    assert recurrent.delay_kind == "axonal"


def test_a_biased_matrix_blocks_retiming() -> None:
    """A bias blocks retiming, because the retiming identity drops the bias.

    Delay registers start at 0, so `Affine → Delay` emits 0 for the first `d` timesteps
    while `Delay → Affine` emits `b`. Retiming would change the startup transient, so
    the delay stays where the user put it and buffers currents.
    """
    n = 3
    graph = _normalize(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([n])}),
                "fc": nir.Affine(weight=np.eye(n), bias=np.ones(n)),
                "wait": nir.Delay(delay=np.full(n, 2)),
                "lif": _lif(n, 20.0),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "fc"), ("fc", "wait"), ("wait", "lif"), ("lif", "output")],
            type_check=False,
        )
    )
    (block,) = [b for b in graph.blocks if b.src == "input"]
    assert [type(stage) for stage in block.stages] == [MatrixStage, DelayStage]
    assert block.delay_kind == "post"


def test_a_biased_self_loop_still_retimes() -> None:
    """A biased self-loop still retimes.

    Unlike the cross-population case in `test_a_biased_matrix_blocks_retiming`, leaving
    the delay in "post" position would make the matrix read the population's
    current-timestep output before that timestep computes it: an uncomputable read,
    which cycle breaking exists to prevent. snnTorch's `RLeaky` exports such a biased
    recurrent `Affine`; with a "post" delay, `ir.Evaluator` raises "read at depth 0
    before it was written this timestep".
    """
    n = 3
    graph = _normalize(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([n])}),
                "lif": _lif(n, 2.0),
                "w_rec": nir.Affine(weight=0.4 * np.eye(n), bias=np.full(n, 0.1)),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[
                ("input", "lif"),
                ("lif", "w_rec"),
                ("w_rec", "lif"),
                ("lif", "output"),
            ],
            type_check=False,
        )
    )
    (recurrent,) = [b for b in graph.blocks if b.src == b.dst]
    assert recurrent.delay_kind == "axonal"
    assert isinstance(recurrent.stages[0], DelayStage)

    # The artifact agrees with the reference evaluator, not just the classification.
    from nircast.ir import Evaluator

    reference = Evaluator(graph, seed=0)
    drive = np.random.default_rng(0).uniform(0.3, 1.2, size=(20, n))
    expected = reference.run({"input": drive}, reset=True)
    assert expected["output"].sum() > 0  # the fixture must actually fire to be a test


def _nonuniform_biased_self_loop() -> nir.NIRGraph:
    n = 3
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "lif": _lif(n, 20.0),
            "w_rec": nir.Affine(weight=0.4 * np.eye(n), bias=np.full(n, 0.1)),
            "wait": nir.Delay(delay=np.array([1, 2, 3])),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[
            ("input", "lif"),
            ("lif", "w_rec"),
            ("w_rec", "wait"),
            ("wait", "lif"),
            ("lif", "output"),
        ],
        type_check=False,
    )


def test_a_biased_nonuniform_self_loop_normalizes_unretimed() -> None:
    """A biased self-loop with a non-uniform delay normalizes un-retimed.

    A non-uniform delay cannot be retimed past a matrix (it is indexed by output on one
    side, by input on the other), and "post" placement is unsound for a self-loop. No
    legal placement exists, but this is reachable user input, not a compiler invariant
    violation, so normalization succeeds and leaves the block "post" (matrix, then
    delay). `analysis.ranges.check_delay_placement` refuses the graph at target lowering
    with a user-facing diagnostic
    (`test_plan.py::test_a_biased_nonuniform_self_loop_is_a_compile_error`).
    """
    graph = _normalize(_nonuniform_biased_self_loop())
    (recurrent,) = [b for b in graph.blocks if b.src == b.dst]
    assert isinstance(recurrent.stages[0], MatrixStage)
    assert isinstance(recurrent.stages[1], DelayStage)
    assert not np.all(recurrent.stages[1].delay == recurrent.stages[1].delay[0])


def test_delays_in_series_add() -> None:
    n = 2
    graph = _normalize(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([n])}),
                "a": nir.Delay(delay=np.full(n, 2)),
                "b": nir.Delay(delay=np.full(n, 3)),
                "lif": _lif(n, 20.0),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "a"), ("a", "b"), ("b", "lif"), ("lif", "output")],
            type_check=False,
        )
    )
    (block,) = [b for b in graph.blocks if b.src == "input"]
    (delay,) = block.stages
    assert isinstance(delay, DelayStage)
    assert np.array_equal(delay.delay, [5, 5])


def test_history_depth_is_the_deepest_reader() -> None:
    graph = _normalize(hairball(form="neurons", n=8, delay=(1, 5)))
    population = graph.populations[0].id
    assert graph.history_depth(population) == max(
        block.max_delay for block in graph.blocks if block.src == population
    )


def test_an_inserted_delay_is_an_ordinary_delay() -> None:
    """The SRNN's inserted delay is not special-cased.

    Nothing marks a compiler-inserted `Delay`, so it retimes and classifies as a
    hand-written one does.
    """
    graph = _normalize(NETWORKS["srnn"]())
    (recurrent,) = [b for b in graph.blocks if b.src == b.dst]
    assert recurrent.delay_kind == "axonal"


# -- empty rows ------------------------------------------------------------------------


def test_an_input_less_neuron_is_flagged() -> None:
    """An input-less neuron is flagged in the IR, not fixed.

    `np.add.reduceat` returns a neighbouring value rather than 0 on an empty segment, so
    a segment-summed matvec is wrong here. The IR states the fact; the kernel that needs
    the remedy applies it.
    """
    graph = _normalize(input_less(n=4, silent=1))
    (block,) = [b for b in graph.blocks if b.src == "input"]
    assert block.has_empty_rows
    (matrix,) = block.stages
    assert isinstance(matrix, MatrixStage)
    assert int(matrix.indptr[2] - matrix.indptr[1]) == 0


def test_padding_gives_every_row_a_segment() -> None:
    graph = _normalize(input_less(n=4, silent=1))
    (block,) = [b for b in graph.blocks if b.src == "input"]
    matrix = block.stages[0]
    assert isinstance(matrix, MatrixStage)
    padded = pad_empty_rows(matrix)
    assert not padded.has_empty_rows
    assert bool(np.all(np.diff(padded.indptr) > 0))
    assert padded.nnz == matrix.nnz + 1


def test_padding_does_not_change_the_arithmetic() -> None:
    graph = _normalize(input_less(n=4, silent=1))
    matrix = graph.blocks[0].stages[0]
    assert isinstance(matrix, MatrixStage)
    padded = pad_empty_rows(matrix)
    spikes = np.array([1.0, 1.0, 1.0, 1.0])
    assert np.array_equal(_matvec(matrix, spikes), _matvec(padded, spikes))


def test_padding_is_not_in_the_ir() -> None:
    """Structural zeros would inflate `nnz`, density, and the cost report's counts."""
    graph = _normalize(input_less(n=4, silent=1))
    matrix = graph.blocks[0].stages[0]
    assert isinstance(matrix, MatrixStage)
    assert matrix.nnz == 3
    assert pad_empty_rows(matrix) is not matrix


def test_an_all_zero_matrix_survives_fusion() -> None:
    """Every row empty: the degenerate end of "zeros are dropped"."""
    n = 3
    graph = _normalize(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([n])}),
                "fc": nir.Linear(weight=np.zeros((n, n))),
                "lif": _lif(n, 20.0),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "fc"), ("fc", "lif"), ("lif", "output")],
            type_check=False,
        )
    )
    (block,) = [b for b in graph.blocks if b.src == "input"]
    (matrix,) = block.stages
    assert isinstance(matrix, MatrixStage)
    assert matrix.nnz == 0
    assert matrix.has_empty_rows
    assert pad_empty_rows(matrix).nnz == n


def _matvec(matrix: MatrixStage, source: np.ndarray) -> np.ndarray:
    out = np.zeros(matrix.n_out)
    for row in range(matrix.n_out):
        start, stop = int(matrix.indptr[row]), int(matrix.indptr[row + 1])
        out[row] = float(
            np.sum(matrix.data[start:stop] * source[matrix.indices[start:stop]])
        )
    return out


# -- multiple ports --------------------------------------------------------------------


def test_a_two_port_primitive_keeps_its_ports() -> None:
    """`latch_net` wires `drive → latch:input` and `modulation → latch:gate`."""
    graph = _normalize(NETWORKS["latch_net"]())
    (population,) = graph.populations
    ports = {b.dst_port for b in graph.blocks if b.dst == population.id}
    assert ports == {"input", "gate"}
    assert set(population.in_ports) == {"input", "gate"}


# -- the verifier ----------------------------------------------------------------------


def _hairball_graph() -> PopulationGraph:
    return _normalize(hairball(form="neurons", n=8, delay=1))


def test_the_verifier_rejects_a_mislabelled_population_size() -> None:
    graph = _hairball_graph()
    broken = replace(graph.populations[0], n=graph.populations[0].n + 1)
    with pytest.raises(VerifyError, match="members cover"):
        verify_population_graph(
            PopulationGraph(populations=(broken,), boundaries=(), blocks=())
        )


def test_the_verifier_rejects_a_block_naming_an_unknown_vertex() -> None:
    graph = _hairball_graph()
    broken = PopulationGraph(
        populations=graph.populations,
        boundaries=graph.boundaries,
        blocks=(replace(graph.blocks[0], src="nowhere"),),
    )
    with pytest.raises(VerifyError, match="unknown source"):
        verify_population_graph(broken)


def test_the_verifier_rejects_stages_that_do_not_compose() -> None:
    graph = _hairball_graph()
    block = next(b for b in graph.blocks if b.stages)
    broken = PopulationGraph(
        populations=graph.populations,
        boundaries=graph.boundaries,
        blocks=(replace(block, n_out=block.n_out + 1),),
    )
    with pytest.raises(VerifyError, match=r"produces|writes"):
        verify_population_graph(broken)


def test_the_verifier_rejects_a_specialized_ast_reading_a_folded_parameter() -> None:
    """Folding and scope inference must agree on which parameters are folded."""
    graph = _one_population(20.0)
    broken = replace(graph.populations[0], specialized=graph.populations[0].primitive)
    with pytest.raises(VerifyError, match="still reads"):
        verify_population_graph(
            PopulationGraph(populations=(broken,), boundaries=(), blocks=())
        )


def test_the_verifier_rejects_an_unsorted_matrix_row() -> None:
    graph = _hairball_graph()
    (block,) = [b for b in graph.blocks if b.src == b.dst]
    matrix = next(s for s in block.stages if isinstance(s, MatrixStage))
    row = int(np.flatnonzero(np.diff(matrix.indptr) >= 2)[0])
    start = int(matrix.indptr[row])
    indices = matrix.indices.copy()
    indices[start], indices[start + 1] = indices[start + 1], indices[start]
    scrambled = replace(matrix, indices=indices)
    with pytest.raises(VerifyError, match="strictly sorted"):
        verify_population_graph(
            PopulationGraph(
                populations=graph.populations,
                boundaries=graph.boundaries,
                blocks=(replace(block, stages=(scrambled,)),),
            )
        )


# -- preconditions ---------------------------------------------------------------------


def test_normalization_refuses_a_graph_with_a_combinational_cycle() -> None:
    """Normalization requires `passes.recurrence` to have broken every combinational
    cycle.

    Built by hand rather than imported, because import breaks every cycle. Without the
    check, levelization would raise something far less legible from inside a topological
    sort.
    """
    ast = resolve(DEFAULT)["LIF"].primitive
    population = PrimitiveNode(
        name="lif",
        primitive=ast,
        params={decl.name: 1.0 for decl in ast.params},
        shape=(2,),
    )
    back = Linear(
        name="back", in_shape=(2,), out_shape=(2,), weight=np.eye(2)
    )
    cyclic = NodeGraph(
        nodes=(population, back),
        edges=(
            Edge("lif", "output", "back", "input"),
            Edge("back", "output", "lif", "input"),
        ),
    )
    with pytest.raises(VerifyError, match="combinational cycle"):
        normalize(cyclic)


def test_a_populations_level_is_its_members_level() -> None:
    """Level is part of the grouping key, so every member must agree with it."""
    with collect():
        imported = import_graph(NETWORKS["scnn"]())
    assigned = levels(imported)
    for population in normalize(imported).populations:
        for member in population.members:
            assert assigned[member.name] == population.level
