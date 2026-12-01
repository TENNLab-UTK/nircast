"""Nested graphs are inlined and interior boundaries disappear.

After flattening, an `Input` node means a graph boundary and nothing else. The boundary
contract, the reachability warning and levelization all rely on that.
"""

from __future__ import annotations

import nir
import numpy as np
import pytest
from nirx.validate import RESERVED_CHARACTERS

from nircast.diagnostics import NircastError
from nircast.ir import Input, NodeGraph, Output, PrimitiveNode
from nircast.passes.import_ import import_graph
from nircast.passes.import_.flatten import SEPARATOR
from tests.corpus.networks import ambiguous_subgraph, nested


def test_no_subgraph_survives() -> None:
    graph = import_graph(nested(depth=2))
    assert all(not isinstance(node, nir.NIRGraph) for node in graph.nodes)


def test_names_are_prefixed_with_their_enclosing_subgraphs() -> None:
    graph = import_graph(nested(depth=2))
    assert "outer.level1.lif" in graph.by_name


def test_the_hierarchy_is_recorded_rather_than_discarded() -> None:
    """A repeated subgraph is a reusable Verilog module; recovering it should not need
    name prefixes."""
    node = import_graph(nested(depth=2)).by_name["outer.level1.lif"]
    assert node.hierarchy == ("outer", "level1")


def test_interior_boundaries_are_spliced_out() -> None:
    """`input -> outer.entry -> ... -> lif` collapses to `input -> lif`."""
    graph = import_graph(nested(depth=2))
    boundaries = [n for n in graph.nodes if isinstance(n, Input | Output)]
    assert [n.name for n in boundaries] == ["input", "output"]
    assert {(e.src, e.dst) for e in graph.edges} == {
        ("input", "outer.level1.lif"),
        ("outer.level1.lif", "output"),
    }


def test_surviving_boundaries_are_top_level() -> None:
    """The invariant `ir.verify` enforces."""
    for node in import_graph(nested(depth=3)).nodes:
        if isinstance(node, Input | Output):
            assert node.hierarchy == ()


def test_flattening_is_depth_independent() -> None:
    """Only the name gets longer; the topology is the same at every depth."""
    for depth in (1, 2, 3):
        graph = import_graph(nested(depth=depth))
        assert len(graph.nodes) == 3
        assert len(graph.edges) == 2


def test_a_boundary_with_several_consumers_fans_out() -> None:
    """Splicing is a cross product of incoming and outgoing edges, not a rewire.

    One interior `Input` feeding two populations must become two edges, or the second
    population loses its drive.
    """
    n = 4
    sub = nir.NIRGraph(
        nodes={
            "entry": nir.Input(input_type={"input": np.array([n])}),
            "a": _lif(n),
            "b": _lif(n),
            "exit": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("entry", "a"), ("entry", "b"), ("a", "exit"), ("b", "exit")],
        type_check=False,
    )
    graph = _wrap(sub, n)
    incoming = {(e.src, e.dst) for e in graph.edges if e.src == "input"}
    assert incoming == {("input", "sub.a"), ("input", "sub.b")}


def test_a_subgraph_with_two_entry_points_is_ambiguous() -> None:
    """A subgraph's ports are its interior `Input` names, so it is the one multi-port
    node a vanilla file can contain and the one way to reach `error[ambiguous-port]`.
    """
    with pytest.raises(NircastError) as caught:
        import_graph(ambiguous_subgraph())
    assert caught.value.code == "ambiguous-port"
    assert "left, right" in str(caught.value)


def test_the_separator_and_the_reserved_character_differ() -> None:
    """Flattening puts `.` in node names, so ports are addressed with `:`, which import
    therefore rejects in a source name.
    """
    assert SEPARATOR not in RESERVED_CHARACTERS


def _lif(n: int) -> nir.LIF:
    return nir.LIF(
        tau=np.full(n, 20.0),
        r=np.ones(n),
        v_leak=np.zeros(n),
        v_threshold=np.ones(n),
    )


def _wrap(sub: nir.NIRGraph, n: int) -> NodeGraph:
    return import_graph(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([n])}),
                "sub": sub,
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "sub"), ("sub", "output")],
            type_check=False,
        )
    )


def test_a_spliced_primitive_keeps_its_identity() -> None:
    """Flattening moves a node; it must not change what the node computes."""
    node = import_graph(nested(depth=2)).by_name["outer.level1.lif"]
    assert isinstance(node, PrimitiveNode)
    assert node.primitive.name == "nir.lif"
    assert node.origin == "nir.LIF"
