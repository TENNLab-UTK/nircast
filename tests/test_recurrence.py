"""Feedthrough, combinational cycles, inserted delays, and levelization.

The SRNN imports with a reported delay inserted on its recurrent edge,
`--no-implicit-delays` turns that into an error, and a fully-delayed hairball levelizes
to depth 1. Writing the delay by hand produces the same IR as letting the compiler
insert it; the inserted node carries no marker, so this is a fingerprint equality, and
the corpus builder spells the generated name for that test.
"""

from __future__ import annotations

import nir
import numpy as np
import pytest
from nirx.authoring import PrimitiveInstance
from nirx.primitives.dsl import Primitive
from nirx.semantics import DEFAULT, resolve

from nircast.analysis.recurrence import (
    comb_graph,
    combinational_cycles,
    cycle_through,
    depth,
    feedthrough,
    levels,
)
from nircast.diagnostics import NircastError, collect
from nircast.ir import (
    Delay,
    Edge,
    Input,
    Linear,
    NodeGraph,
    Output,
    PrimitiveNode,
    VerifyError,
    fingerprint,
    verify_no_combinational_cycles,
)
from nircast.passes.import_ import import_graph
from nircast.passes.recurrence import break_combinational_cycles
from tests.corpus import BINDINGS
from tests.corpus.networks import SRNN_DELAY, hairball, srnn
from tests.corpus.primitives import FiresFirstLIF, LatchLIF

FORMS = ["neurons", "population"]


def _import(graph: nir.NIRGraph, **kwargs: object) -> tuple[NodeGraph, list[str]]:
    with collect() as found:
        result = import_graph(graph, **kwargs)  # type: ignore[arg-type]
    return result, [d.code for d in found]


def _break(graph: NodeGraph, **kwargs: object) -> NodeGraph:
    """Run the pass, swallowing the warning the test is not about."""
    with collect():
        return break_combinational_cycles(graph, **kwargs)  # type: ignore[arg-type]


# -- the headline test ---------------------------------------------------------------


def test_the_srnn_recurrent_edge_gets_a_delay() -> None:
    """The SRNN's undelayed recurrent edge gets an inserted delay."""
    graph, codes = _import(srnn(hidden=8))
    assert codes == ["implicit-delay"]

    inserted = graph.by_name[SRNN_DELAY]
    assert isinstance(inserted, Delay)
    assert np.array_equal(inserted.delay, np.ones(8, dtype=np.int64))
    assert inserted.in_shape == inserted.out_shape == (8,)

    routed = {(edge.src, edge.dst) for edge in graph.edges}
    assert ("recurrent", SRNN_DELAY) in routed
    assert (SRNN_DELAY, "hidden") in routed
    assert ("recurrent", "hidden") not in routed, "the bare edge should be gone"


def test_the_warning_names_the_cycle_and_the_fix() -> None:
    """The warning names the cycle and the delay that was inserted."""
    with collect() as found:
        import_graph(srnn())
    message = found[0].message
    assert "hidden → recurrent → hidden" in message
    assert "recurrent.output → hidden.input" in message
    assert SRNN_DELAY in message
    assert "8 elements" in message
    assert "nir.Delay(delay=1)" in message
    # Elements, not bits: the word length belongs to range inference, so cycle
    # breaking cannot justify a bit count.
    assert "bits" not in message


def test_strict_mode_turns_the_warning_into_an_error() -> None:
    """`--no-implicit-delays` makes the inserted delay an error."""
    with pytest.raises(NircastError) as raised:
        import_graph(srnn(), implicit_delays=False)
    assert raised.value.code == "implicit-delay"


def test_an_explicit_delay_silences_it_and_produces_the_same_ir() -> None:
    """Writing the delay by hand gives the same graph as letting the compiler insert it:
    an inserted `Delay` carries no marker, so the fingerprints are equal.
    """
    inferred, codes = _import(srnn())
    explicit, quiet = _import(srnn(delay=1))
    assert codes == ["implicit-delay"]
    assert quiet == []
    assert fingerprint(inferred) == fingerprint(explicit)


@pytest.mark.parametrize("form", FORMS)
def test_a_fully_delayed_hairball_levelizes_to_depth_one(form: str) -> None:
    """Every path between neurons passes through a register, so the whole timestep is
    one level.
    """
    graph, codes = _import(hairball(form=form, delay=1, n=8))
    assert codes == [], "a fully delayed network has no combinational cycle"
    assert depth(graph) == 1

    assigned = levels(graph)
    populations = [n for n in graph.nodes if isinstance(n, PrimitiveNode)]
    assert populations
    assert {assigned[node.name] for node in populations} == {0}


@pytest.mark.parametrize("form", FORMS)
def test_an_undelayed_hairball_has_every_cycle_broken(form: str) -> None:
    graph, codes = _import(hairball(form=form, delay=None, n=8))
    assert codes and set(codes) == {"implicit-delay"}
    assert combinational_cycles(graph) == ()
    verify_no_combinational_cycles(graph)
    assert len([n for n in graph.nodes if isinstance(n, Delay)]) == len(codes)


# -- feedthrough -----------------------------------------------------------------------


def test_feedthrough_is_per_port_not_per_node() -> None:
    """`LatchLIF` passes `input` through to `output` in the same timestep while `gate`
    reaches only a state variable. A per-node answer would be wrong about one of them.
    """
    node = _primitive("latch", LatchLIF, shape=(4,))
    assert feedthrough(node) == frozenset({("input", "output")})


def test_a_stateful_neuron_still_feeds_through() -> None:
    """`LI` is stateful but has a combinational path from input to output, so an `LI`
    in a cycle does not break it; "every cycle must contain a stateful node" is wrong.
    """
    node = _primitive("li", resolve(DEFAULT)["LI"], shape=(2,))
    assert feedthrough(node) == frozenset({("input", "output")})


@pytest.mark.parametrize(
    ("delay", "feeds_through"),
    [(1, False), (0, True), ([0, 1], True), ([2, 3], False)],
)
def test_a_delay_breaks_a_cycle_only_when_no_element_is_zero(
    delay: int | list[int], feeds_through: bool
) -> None:
    """NIRX accepts `delay=0`; it is an identity node and breaks nothing.

    A mixed array is reported as feedthrough because a cut is per port, not per
    element; that is the conservative direction.
    """
    node = Delay(
        name="d",
        in_shape=(2,),
        out_shape=(2,),
        delay=np.full(2, delay) if isinstance(delay, int) else np.array(delay),
    )
    assert bool(feedthrough(node)) is feeds_through


def test_a_boundary_node_has_only_the_side_facing_the_graph() -> None:
    """An `Input` produces and does not consume, so it contributes no port pair."""
    boundary = Input(name="in", in_shape=(2,), out_shape=(2,))
    assert feedthrough(boundary) == frozenset()
    assert feedthrough(Output(name="out", in_shape=(2,), out_shape=(2,))) == frozenset()


def test_a_structural_node_feeds_through() -> None:
    weight = np.eye(2)
    assert feedthrough(
        Linear(name="w", in_shape=(2,), out_shape=(2,), weight=weight)
    ) == frozenset({("input", "output")})


# -- levelization ----------------------------------------------------------------------


def test_levels_count_neurons_and_ignore_connections() -> None:
    """Only a primitive's feedthrough advances the level.

    A `Linear` between two populations runs as part of the gather of the population
    reading it, not as a step of its own, so a network of feedthrough-free neurons is
    depth 1 regardless of topology.
    """
    graph, _ = _import(_chain(3))
    assigned = levels(graph)
    assert [assigned[f"lif{index}"] for index in range(3)] == [0, 1, 2]
    # The Affine feeding `lif1` sits at `lif1`'s level, not between it and `lif0`.
    assert assigned["fc1"] == 1
    assert depth(graph) == 3


def test_a_delay_resets_the_level() -> None:
    """Downstream of a register, the next timestep's work starts over at zero."""
    graph, _ = _import(_chain(2, delay_after=0))
    assigned = levels(graph)
    assert assigned["lif0"] == assigned["lif1"] == 0
    assert depth(graph) == 1


def test_levelization_requires_an_acyclic_graph() -> None:
    """A cyclic graph here is a compiler bug: cycle breaking must have run first."""
    cyclic = _cyclic_graph()
    with pytest.raises(VerifyError):
        levels(cyclic)
    with pytest.raises(VerifyError):
        verify_no_combinational_cycles(cyclic)


def test_a_single_feedthrough_free_neurons_self_loop_still_needs_no_delay() -> None:
    """`FiresFirstLIF`'s declared output depends on no input port, so a self-loop
    through it closes no combinational cycle and needs no delay.
    """
    graph = _fires_first_self_loop()
    assert combinational_cycles(graph) == ()
    assigned = levels(graph)
    assert assigned["lif"] == 0
    assert depth(graph) == 1


def test_two_different_feedthrough_free_neurons_in_series_get_increasing_levels() -> (
    None
):
    """Neither `a` nor `b`'s declared output depends on its own input, but `b`'s state
    update needs `a`'s output from this same timestep, so `b` must be placed strictly
    after `a` (`_population_deps` + `_topological_populations`).
    """
    graph = _fires_first_chain()
    assigned = levels(graph)
    assert assigned["a"] == 0
    assert assigned["b"] == 1
    assert depth(graph) == 2


def test_a_cycle_is_reported_as_a_path() -> None:
    """Tarjan finds the component; the diagnostic needs a concrete walk through it."""
    cycles = combinational_cycles(_cyclic_graph())
    assert len(cycles) == 1
    assert [(edge.src, edge.dst) for edge in cycles[0]] == [
        ("lif", "rec"),
        ("rec", "lif"),
    ]


# -- insertion -------------------------------------------------------------------------


def test_inserted_delays_are_named_for_the_edge_they_break() -> None:
    broken = _break(_cyclic_graph())
    assert "rec__to__lif__delay" in broken.by_name


def test_ports_are_spelled_out_only_when_an_endpoint_is_ambiguous() -> None:
    """The ordinary case reads `a__to__b__delay`; a multi-port node needs more.

    `LatchLIF` has two input ports, so the edge closing the loop names the one it
    entered. The cycle through `gate` is already broken, since that port does not feed
    through.
    """
    broken = _break(_latched_cycle())
    inserted = [node.name for node in broken.nodes if isinstance(node, Delay)]
    assert inserted == ["rec__output__to__latch__input__delay"]


def test_a_name_collision_takes_a_suffix() -> None:
    """A user may already have a node with the generated name."""
    broken = _break(_cyclic_graph(extra_name="rec__to__lif__delay"))
    assert "rec__to__lif__delay__2" in broken.by_name


def test_the_inserted_delay_belongs_to_the_subgraph_the_cycle_is_in() -> None:
    """Hierarchy is the endpoints' common prefix, so a nested cycle stays nested."""
    graph, codes = _import(_nested_cycle())
    assert codes == ["implicit-delay"]
    inserted = next(node for node in graph.nodes if isinstance(node, Delay))
    assert inserted.hierarchy == ("sub",)
    assert inserted.name == "sub.rec__to__sub.lif__delay"


def test_breaking_is_idempotent() -> None:
    """The pass establishes its own postcondition, so a second run changes nothing."""
    once = _break(_cyclic_graph())
    assert fingerprint(_break(once)) == fingerprint(once)


def test_insertion_is_deterministic() -> None:
    """Identical input gives byte-identical IR, placement included."""
    left, _ = _import(hairball(form="neurons", delay=None, n=6, seed=3))
    right, _ = _import(hairball(form="neurons", delay=None, n=6, seed=3))
    assert fingerprint(left) == fingerprint(right)


def test_a_cycle_broken_by_a_user_delay_gets_nothing_inserted() -> None:
    """`nir.Delay` lets a user control placement."""
    graph, codes = _import(_nir_cycle(delay=2))
    assert codes == []
    assert [n.name for n in graph.nodes if isinstance(n, Delay)] == ["reg"]


def test_the_cycle_reported_ends_on_the_edge_that_was_cut() -> None:
    graph = _cyclic_graph()
    comb = comb_graph(graph)
    edge = next(e for e in graph.edges if (e.src, e.dst) == ("rec", "lif"))
    walk = cycle_through(comb, edge)
    assert [(step.src, step.dst) for step in walk] == [
        ("lif", "rec"),
        ("rec", "lif"),
    ]


# -- fixtures --------------------------------------------------------------------------


def _primitive(
    name: str, cls: type[Primitive], shape: tuple[int, ...]
) -> PrimitiveNode:
    ast = cls.primitive
    return PrimitiveNode(
        name=name,
        primitive=ast,
        params={key: BINDINGS[ast.name][key] for key in BINDINGS[ast.name]},
        shape=shape,
    )


def _cyclic_graph(extra_name: str | None = None) -> NodeGraph:
    """`lif → rec → lif` built directly, so the pass is testable without a NIR file."""
    node = _primitive("lif", resolve(DEFAULT)["LIF"], shape=(2,))
    nodes: list[object] = [
        Input(name="stim", in_shape=(2,), out_shape=(2,)),
        node,
        Linear(name="rec", in_shape=(2,), out_shape=(2,), weight=np.eye(2)),
        Output(name="out", in_shape=(2,), out_shape=(2,)),
    ]
    if extra_name is not None:
        nodes.append(
            Linear(
                name=extra_name, in_shape=(2,), out_shape=(2,), weight=np.eye(2)
            )
        )
    return NodeGraph(
        nodes=tuple(nodes),  # type: ignore[arg-type]
        edges=(
            Edge("stim", "output", "lif", "input"),
            Edge("lif", "output", "rec", "input"),
            Edge("rec", "output", "lif", "input"),
            Edge("lif", "output", "out", "input"),
        ),
    )


def _latched_cycle() -> NodeGraph:
    """Two cycles into a two-port neuron; only the one through `input` is live."""
    latch = _primitive("latch", LatchLIF, shape=(2,))
    return NodeGraph(
        nodes=(
            Input(name="stim", in_shape=(2,), out_shape=(2,)),
            latch,
            Linear(name="rec", in_shape=(2,), out_shape=(2,), weight=np.eye(2)),
            Linear(name="mod", in_shape=(2,), out_shape=(2,), weight=np.eye(2)),
        ),
        edges=(
            Edge("stim", "output", "latch", "input"),
            Edge("latch", "output", "mod", "input"),
            Edge("latch", "output", "rec", "input"),
            Edge("mod", "output", "latch", "gate"),
            Edge("rec", "output", "latch", "input"),
        ),
    )


def _fires_first_self_loop() -> NodeGraph:
    """A single `FiresFirstLIF`'s self-loop, straight through a `Linear`.

    This primitive's declared output does not depend on its input, so the loop is not
    combinational and no delay is inserted.
    """
    node = _primitive("lif", FiresFirstLIF, shape=(2,))
    return NodeGraph(
        nodes=(
            Input(name="stim", in_shape=(2,), out_shape=(2,)),
            node,
            Linear(name="rec", in_shape=(2,), out_shape=(2,), weight=np.eye(2)),
            Output(name="out", in_shape=(2,), out_shape=(2,)),
        ),
        edges=(
            Edge("stim", "output", "lif", "input"),
            Edge("lif", "output", "rec", "input"),
            Edge("rec", "output", "lif", "input"),
            Edge("lif", "output", "out", "input"),
        ),
    )


def _fires_first_chain() -> NodeGraph:
    """Two different `FiresFirstLIF` instances, `a` feeding `b` through a `Linear`, with
    no cycle: `b` reads `a`'s output this same timestep, undelayed.
    """
    a = _primitive("a", FiresFirstLIF, shape=(2,))
    b = _primitive("b", FiresFirstLIF, shape=(2,))
    return NodeGraph(
        nodes=(
            Input(name="stim", in_shape=(2,), out_shape=(2,)),
            a,
            Linear(name="fc", in_shape=(2,), out_shape=(2,), weight=np.eye(2)),
            b,
            Output(name="out", in_shape=(2,), out_shape=(2,)),
        ),
        edges=(
            Edge("stim", "output", "a", "input"),
            Edge("a", "output", "fc", "input"),
            Edge("fc", "output", "b", "input"),
            Edge("b", "output", "out", "input"),
        ),
    )


def _lif(n: int) -> nir.LIF:
    return nir.LIF(
        tau=np.full(n, 20.0),
        r=np.ones(n),
        v_leak=np.zeros(n),
        v_threshold=np.ones(n),
    )


def _chain(count: int, *, n: int = 2, delay_after: int | None = None) -> nir.NIRGraph:
    """`count` LIF populations in a row, optionally with a `Delay` after one of them."""
    nodes: dict[str, nir.NIRNode] = {
        "input": nir.Input(input_type={"input": np.array([n])}),
        "output": nir.Output(output_type={"output": np.array([n])}),
    }
    edges: list[tuple[str, str]] = []
    previous = "input"
    for index in range(count):
        nodes[f"fc{index}"] = nir.Linear(weight=np.eye(n))
        nodes[f"lif{index}"] = _lif(n)
        edges += [(previous, f"fc{index}"), (f"fc{index}", f"lif{index}")]
        previous = f"lif{index}"
        if delay_after == index:
            nodes[f"reg{index}"] = nir.Delay(delay=np.ones(n))
            edges.append((previous, f"reg{index}"))
            previous = f"reg{index}"
    edges.append((previous, "output"))
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


def _nir_cycle(*, n: int = 2, delay: int | None = None) -> nir.NIRGraph:
    """A recurrent LIF, with the register the user is told to write."""
    nodes: dict[str, nir.NIRNode] = {
        "input": nir.Input(input_type={"input": np.array([n])}),
        "lif": _lif(n),
        "rec": nir.Linear(weight=np.eye(n)),
        "output": nir.Output(output_type={"output": np.array([n])}),
    }
    edges = [("input", "lif"), ("lif", "rec"), ("lif", "output")]
    if delay is None:
        edges.append(("rec", "lif"))
    else:
        nodes["reg"] = nir.Delay(delay=np.full(n, delay))
        edges += [("rec", "reg"), ("reg", "lif")]
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


def _nested_cycle(*, n: int = 2) -> nir.NIRGraph:
    """The same cycle, one subgraph down, so flattening has a prefix to record."""
    sub = nir.NIRGraph(
        nodes={
            "entry": nir.Input(input_type={"input": np.array([n])}),
            "lif": _lif(n),
            "rec": nir.Linear(weight=np.eye(n)),
            "exit": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[
            ("entry", "lif"),
            ("lif", "rec"),
            ("rec", "lif"),
            ("lif", "exit"),
        ],
        type_check=False,
    )
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "sub": sub,
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "sub"), ("sub", "output")],
        type_check=False,
    )


# -- loops the level schedule cannot order --------------------------------------------


def _mutual_loop(*, delayed: bool) -> nir.NIRGraph:
    """Two feedthrough-free neurons reading each other, optionally through a delay."""
    n = 2

    def neuron() -> PrimitiveInstance:
        node: PrimitiveInstance = FiresFirstLIF(tau=4.0, r=1.0, v_th=np.ones(n))
        return node

    def wire() -> nir.Linear:
        return nir.Linear(weight=np.eye(n))

    nodes: dict[str, nir.NIRNode] = {
        "input": nir.Input(input_type={"input": np.array([n])}),
        "a": neuron(),
        "b": neuron(),
        "ab": wire(),
        "ba": wire(),
        "output": nir.Output(output_type={"output": np.array([n])}),
    }
    back = [("b", "ba"), ("ba", "a")]
    if delayed:
        nodes["d"] = nir.Delay(delay=np.ones(n))
        back = [("b", "ba"), ("ba", "d"), ("d", "a")]
    return nir.NIRGraph(
        nodes=nodes,
        edges=[("input", "a"), ("a", "ab"), ("ab", "b"), *back, ("b", "output")],
        type_check=False,
    )


def test_an_undelayed_loop_of_feedthrough_free_neurons_is_refused_by_name() -> None:
    """Not combinational, so no delay is inserted, but it cannot be levelized."""
    with pytest.raises(NircastError, match="unschedulable-cycle") as caught:
        _import(_mutual_loop(delayed=False))
    assert "'a', 'b'" in str(caught.value)


def test_the_suggested_explicit_delay_makes_the_loop_schedulable() -> None:
    graph, codes = _import(_mutual_loop(delayed=True))
    assert "unschedulable-cycle" not in codes
    by_name = levels(graph)
    assert by_name["b"] > by_name["a"]
