"""NIR files become a validated `NodeGraph`.

NIR's three example networks import and validate, and importing the same file twice
yields byte-identical IR. Two imports can agree on every node and edge while holding
them in a different order, which propagates into every downstream artifact;
`fingerprint` includes ordering, so a pass that iterates a dict instead of a sorted
tuple fails here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import nir
import numpy as np
import pytest
from nirx.io import check_version, write_nirx
from nirx.semantics import DEFAULT, resolve

from nircast.diagnostics import collect
from nircast.ir import (
    Affine,
    Conv2d,
    Delay,
    Flatten,
    Input,
    NodeGraph,
    Output,
    PrimitiveNode,
    fingerprint,
    port_shape,
)
from nircast.passes.import_ import import_graph, import_nir_file
from tests.corpus.networks import (
    EXPECTED_DIAGNOSTICS,
    NETWORKS,
    delayed,
    lif_chain,
    scnn,
    srnn,
    unreachable,
)


@dataclass(frozen=True)
class Network:
    """A corpus graph and the diagnostics importing it is supposed to produce.

    One network legitimately warns (cycle breaking inserts a delay on the SRNN's
    recurrent edge), so tests can still require every other network to be silent.
    """

    name: str
    graph: nir.NIRGraph

    @property
    def expected(self) -> tuple[str, ...]:
        return EXPECTED_DIAGNOSTICS.get(self.name, ())


@pytest.fixture(params=sorted(NETWORKS))
def network(request: pytest.FixtureRequest) -> Network:
    """Every graph that must import, one test per graph."""
    build: Callable[..., nir.NIRGraph] = NETWORKS[request.param]
    return Network(request.param, build())


def _import(
    graph: nir.NIRGraph, *, expect: tuple[str, ...] = (), **kwargs: object
) -> NodeGraph:
    """Import, asserting exactly `expect` is diagnosed and nothing else."""
    with collect() as found:
        result = import_graph(graph, **kwargs)  # type: ignore[arg-type]
    assert tuple(d.code for d in found) == expect
    return result


def _write(graph: nir.NIRGraph, path: Path) -> Path:
    """Written through nirx's writer, which handles custom nodes as well as vanilla.

    The `nir` library's `write` stores `graph.to_dict()` under `/node` with no
    `/primitives` registry, and its reader asserts on the node type string.
    """
    write_nirx(path, graph)
    return path


# -- the headline test ---------------------------------------------------------------


def test_every_corpus_network_imports(network: Network) -> None:
    """Import and validate, with the verifier on."""
    result = _import(network.graph, expect=network.expected)
    assert result.nodes
    assert result.edges


def test_reimporting_a_file_is_byte_identical(
    network: Network, tmp_path: Path
) -> None:
    """Importing the same file twice gives identical IR."""
    path = _write(network.graph, tmp_path / "graph.nir")
    with collect():
        assert fingerprint(import_nir_file(path)) == fingerprint(import_nir_file(path))


def test_a_file_imports_identically_to_the_graph_that_wrote_it(
    network: Network, tmp_path: Path
) -> None:
    """Round-tripping through HDF5 must not change the IR.

    HDF5 has neither tuples nor Python ints, so `stride=(1, 1)` comes back as
    `array([1, 1])` and `groups=1` as `np.int64(1)`; import normalizes them.
    """
    path = _write(network.graph, tmp_path / "graph.nir")
    with collect():
        from_file = import_nir_file(path)
        in_memory = import_graph(
            network.graph,
            nir_version=from_file.nir_version,
            # The file's declared versions, given to both sides: versions live in
            # graph metadata, which `fingerprint` covers, and an in-memory graph
            # declares none.
            nirx_version=from_file.nirx_version,
        )
    assert fingerprint(from_file) == fingerprint(in_memory)


def test_the_nir_version_is_recorded(tmp_path: Path) -> None:
    """The artifact records which nir version wrote it."""
    path = _write(lif_chain(), tmp_path / "graph.nir")
    assert import_nir_file(path).nir_version == nir.__version__


def test_a_major_nir_version_mismatch_warns() -> None:
    """Warn, never reject: nirx does not own `nir`'s semantics, and a renamed node type
    fails at node parsing with a more specific error anyway
    (`io/nir_file.py::check_version`).
    """
    installed_major = int(nir.__version__.split(".")[0])
    with collect() as found:
        check_version(f"{installed_major + 1}.0.0")
    assert [d.code for d in found] == ["nir-version"]
    assert str(installed_major + 1) in found[0].message


# -- desugaring ------------------------------------------------------------------------


def test_built_in_nodes_become_primitives() -> None:
    """Targets see exactly one kind of neuron."""
    graph = _import(lif_chain())
    node = graph.by_name["lif"]
    assert isinstance(node, PrimitiveNode)
    assert node.primitive is resolve(DEFAULT)["LIF"].primitive
    assert node.primitive.name == "nir.lif"
    assert node.origin == "nir.LIF"


def test_parameters_bind_by_name_with_no_translation() -> None:
    graph = _import(lif_chain(n=4))
    node = graph.by_name["lif"]
    assert isinstance(node, PrimitiveNode)
    assert set(node.params) == {"tau", "r", "v_leak", "v_threshold", "v_reset"}
    assert np.allclose(np.asarray(node.params["tau"]), 20.0)


def test_the_stored_definition_is_shared_and_unfolded() -> None:
    """Two nodes of one primitive share one `/primitives` definition, stored unfolded.

    Folding is per node and must wait until scope inference decides which parameters
    are uniform.
    """
    graph = _import(scnn())
    primitives = [n for n in graph.nodes if isinstance(n, PrimitiveNode)]
    assert len({id(n.primitive) for n in primitives}) == 1, "IF definition was copied"
    assert any(node.op == "div" for node in primitives[0].primitive.values) is False
    assert primitives[0].primitive is resolve(DEFAULT)["IF"].primitive


def test_a_per_node_semantics_override_is_honoured() -> None:
    """A per-node semantics override is applied."""
    graph = lif_chain()
    graph.nodes["lif"].metadata = {"nirx.semantics": "nir"}
    node = _import(graph).by_name["lif"]
    assert isinstance(node, PrimitiveNode)
    assert node.primitive.name == "nir.lif"


def test_the_semantics_set_is_recorded_on_the_graph() -> None:
    """The artifact records which semantics set was compiled."""
    assert _import(lif_chain()).metadata["nirx.semantics"] == DEFAULT


# -- structural nodes ------------------------------------------------------------------


def test_structural_nodes_keep_their_arrays() -> None:
    graph = _import(lif_chain(n=4, seed=3))
    node = graph.by_name["fc"]
    assert isinstance(node, Affine)
    assert node.weight.shape == (4, 4)
    assert node.bias.shape == (4,)


def test_a_convolutional_population_keeps_its_feature_map_shape() -> None:
    """An `IF` after a `Conv2d` is elementwise over `(C, H, W)`; `N` is the product."""
    graph = _import(scnn(channels=(2, 4), size=8))
    node = graph.by_name["if1"]
    assert isinstance(node, PrimitiveNode)
    assert node.shape == (2, 8, 8)
    assert node.neurons == 128


def test_a_grouped_conv2d_channel_count_is_corrected_at_import() -> None:
    """The `nir` library derives a Conv node's input-channel count from
    `weight.shape[1]`, which is `in_channels // groups` under PyTorch's convention.
    `passes/import_/desugar.py::_resolve_conv_extra` uses `weight.shape[1] * groups`,
    so a depthwise Conv2d (`groups == channels_in == channels_out`) passes the shape
    check and carries the true channel count."""
    channels, groups, taps = 4, 4, 3
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([channels, 5, 5])}),
            "conv": nir.Conv2d(
                input_shape=(5, 5),
                weight=np.zeros((channels, channels // groups, taps, taps)),
                bias=np.zeros(channels),
                stride=1,
                padding=1,
                dilation=1,
                groups=groups,
            ),
            "output": nir.Output(output_type={"output": np.array([channels, 5, 5])}),
        },
        edges=[("input", "conv"), ("conv", "output")],
        type_check=False,
    )
    result = _import(graph)
    node = result.by_name["conv"]
    assert isinstance(node, Conv2d)
    assert node.in_shape == (channels, 5, 5)
    assert node.groups == groups


def test_shape_changing_nodes_carry_both_shapes() -> None:
    """A single `shape` cannot describe an `Affine`, which is why there are two."""
    graph = _import(scnn(channels=(2, 4), size=8, classes=4))
    flatten = graph.by_name["flatten"]
    assert isinstance(flatten, Flatten)
    assert flatten.in_shape == (4, 2, 2)
    assert flatten.out_shape == (16,)
    assert port_shape(flatten, "in") == (4, 2, 2)
    assert port_shape(flatten, "out") == (16,)


def test_delays_are_whole_timesteps() -> None:
    graph = _import(delayed())
    node = graph.by_name["delay"]
    assert isinstance(node, Delay)
    assert node.delay.dtype.kind in "iu"
    assert np.array_equal(node.delay, np.full(4, 2))


def test_boundary_nodes_carry_the_contract() -> None:
    """The `(shape, dtype, range)` from `nircast.` metadata, as typed fields."""
    graph = lif_chain()
    graph.nodes["input"].metadata = {
        "nirx.dtype": "int", "nirx.range": [0.0, 1.0]
    }
    imported = _import(graph)
    boundary = imported.by_name["input"]
    assert isinstance(boundary, Input)
    assert boundary.dtype == "int"
    assert boundary.range == (0.0, 1.0)
    assert isinstance(imported.by_name["output"], Output)


def test_unknown_metadata_outside_our_namespace_is_carried() -> None:
    """Strict where we own the semantics, permissive where we do not."""
    graph = lif_chain()
    graph.nodes["lif"].metadata = {"snntorch.beta": 0.9}
    node = _import(graph).by_name["lif"]
    assert node.metadata == {"snntorch.beta": 0.9}


# -- edges and ports -------------------------------------------------------------------


def test_edges_are_port_qualified() -> None:
    """Vanilla NIR edges are bare `(src, dst)`; the IR resolves them."""
    graph = _import(lif_chain())
    assert all(edge.src_port == "output" for edge in graph.edges)
    assert all(edge.dst_port == "input" for edge in graph.edges)


def test_a_recurrent_graph_is_not_rejected() -> None:
    """The SRNN's `hidden -> recurrent -> hidden` cycle has no delay on it.

    Import accepts it; the last phase of import breaks the combinational cycle by
    splicing in a delay (see `test_recurrence.py`).
    """
    graph = _import(srnn(), expect=("implicit-delay",))
    assert ("hidden", "recurrent") in {(edge.src, edge.dst) for edge in graph.edges}


def test_nodes_and_edges_are_sorted() -> None:
    """Nodes and edges are held in sorted order."""
    graph = _import(scnn())
    names = [node.name for node in graph.nodes]
    assert names == sorted(names)
    keys = [(e.src, e.src_port, e.dst, e.dst_port) for e in graph.edges]
    assert keys == sorted(keys)


# -- warnings --------------------------------------------------------------------------


def test_an_orphaned_node_warns() -> None:
    """A warning, not an error: an unreachable node costs nothing once DCE runs.

    It can only fire because import undoes `nir.infer_types()`'s habit of wiring an
    `Input` and `Output` onto anything unconnected.
    """
    with collect() as found:
        import_graph(unreachable())
    assert [d.code for d in found] == ["unreachable-node"]
    assert "orphan" in found[0].message


def test_a_node_that_reaches_no_output_warns() -> None:
    """Reachable from an `Input` but dead-ending before any `Output`: the `elif` branch
    of `passes/import_/validate.py::_check_reachability`.
    """
    n = 4
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "lif": nir.LIF(
                tau=np.full(n, 20.0),
                r=np.ones(n),
                v_leak=np.zeros(n),
                v_threshold=np.ones(n),
            ),
            "dead_end": nir.LIF(
                tau=np.full(n, 20.0),
                r=np.ones(n),
                v_leak=np.zeros(n),
                v_threshold=np.ones(n),
            ),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "lif"), ("lif", "output"), ("input", "dead_end")],
        type_check=False,
    )
    with collect() as found:
        import_graph(graph)
    assert [d.code for d in found] == ["unreachable-node"]
    assert "dead_end" in found[0].message
    assert "no Output" in found[0].message


def test_a_time_constant_below_one_warns() -> None:
    """`warning[unstable-discretization]` — the seconds-in-timesteps trap."""
    graph = lif_chain()
    graph.nodes["lif"].tau = np.full(4, 0.01)  # type: ignore[attr-defined]
    with collect() as found:
        import_graph(graph)
    warning = next(d for d in found if d.code == "unstable-discretization")
    assert "seconds" in warning.message
    assert "100" in warning.message
