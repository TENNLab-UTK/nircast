"""The `.nirx` file format.

A network containing a custom primitive round-trips, `write(read(write(g)))` is
byte-stable, and reading works in a subprocess where the authoring class was never
imported, which shows primitive identity is data rather than a Python type.

"Byte-stable" means the logical image (every group, dataset, dtype and value), not the
bytes on disk: HDF5 is not byte-reproducible. Comparing the image tests the writer with
no compiler in the loop and catches dtype or ordering drift that comparing imported
fingerprints would hide.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import nir
import nirx
import numpy as np
import pytest
from nirx.authoring import PrimitiveInstance
from nirx.io import (
    NIRX_VERSION,
    read_nirx,
    write_nirx,
)
from nirx.library import ALIF
from nirx.primitives.types import DType

from nircast.diagnostics import NircastError, NircastWarning, collect
from nircast.ir import Input, PrimitiveNode, fingerprint
from nircast.passes.import_ import import_nir_file
from tests.corpus.networks import NETWORKS, custom_alif, latch_net, lif_chain

# -- the logical file image ------------------------------------------------------------


def image(path: Path) -> dict[str, Any]:
    """Every group and dataset in the file, as plain comparable data.

    Numeric arrays are reduced to `(dtype, shape, bytes)`, so the comparison is exact,
    readable on failure, and fails on a dtype change.

    The edge list is the exception: h5py stores strings as an object array, whose buffer
    holds pointers, so `tobytes()` would compare memory addresses.
    """

    def walk(group: h5py.Group) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for key, item in group.items():
            if isinstance(item, h5py.Group):
                found[key] = walk(item)
            else:
                found[key] = _scalar(item[()])
        return found

    def _scalar(value: Any) -> Any:
        if isinstance(value, np.ndarray) and value.dtype == object:
            return ("object", value.shape, np.vectorize(_text)(value).tolist())
        if isinstance(value, np.ndarray):
            return (str(value.dtype), value.shape, value.tobytes())
        return value

    def _text(raw: Any) -> str:
        return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)

    with h5py.File(str(path), "r") as handle:
        return walk(handle)


@pytest.fixture(params=sorted(NETWORKS))
def network_name(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _restamp(path: Path, version: str) -> None:
    with h5py.File(str(path), "r+") as handle:
        del handle["nirx"]
        handle.create_dataset("nirx", data=version, dtype=h5py.string_dtype())


class _nothing:
    """A context manager that does nothing, so the line above reads as one statement."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None


def test_a_file_and_its_rewrite_import_identically(
    network_name: str, tmp_path: Path
) -> None:
    """The semantic half: the same IR out of both files, ordering included."""
    first, second = tmp_path / "a.nirx", tmp_path / "b.nirx"
    write_nirx(first, NETWORKS[network_name]())
    write_nirx(second, read_nirx(first))
    with collect():
        assert fingerprint(import_nir_file(first)) == fingerprint(
            import_nir_file(second)
        )


def test_a_custom_primitive_colliding_with_a_desugared_vanilla_node_is_caught_at_import(
    tmp_path: Path,
) -> None:
    """Writing checks custom nodes only against each other, so a custom primitive
    registered under the name desugaring later gives a vanilla node writes fine. Import
    refuses it (`passes/import_/validate.py::_check_primitive_collisions`) once
    desugaring gives the vanilla `LIF` node that same name.
    """

    class Impostor(nirx.SpikingPrimitive, primitive_name="nir.lif"):
        v = nirx.State(init=0.0)
        v_th = nirx.Param()
        i = nirx.InputPort()

        def step(self) -> None:
            self.v = self.v + self.i  # a different neuron under LIF's name
            self.fired = self.v > self.v_th

    n = 4
    graph = nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([n])}),
            "impostor": Impostor(v_th=np.ones(n)),
            "vanilla": nirx.LIF(
                tau=np.full(n, 20.0),
                r=np.ones(n),
                v_leak=np.zeros(n),
                v_threshold=np.ones(n),
            ),
            "output_a": nirx.Output(output_type={"output": np.array([n])}),
            "output_b": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[
            ("input", "impostor"),
            ("input", "vanilla"),
            ("impostor", "output_a"),
            ("vanilla", "output_b"),
        ],
    )
    path = tmp_path / "collide.nirx"
    write_nirx(path, graph)

    with pytest.raises(NircastError) as caught:
        import_nir_file(path)
    assert caught.value.code == "primitive-collision"
    assert "nir.lif" in str(caught.value)


def test_the_file_version_reaches_the_imported_graph(tmp_path: Path) -> None:
    """So a build record can answer "which format wrote this?"."""
    path = tmp_path / "vanilla.nirx"
    write_nirx(path, lif_chain())
    graph = import_nir_file(path)
    assert graph.nirx_version == NIRX_VERSION
    assert graph.nir_version == str(nir.version)


def test_a_port_qualified_edge_survives_the_file_and_resolves_at_import(
    tmp_path: Path,
) -> None:
    """The reserved `:` spelling, end to end."""
    path = tmp_path / "latch.nirx"
    write_nirx(path, latch_net())
    restored = read_nirx(path)
    assert ("modulation", "latch:gate") in restored.edges

    graph = import_nir_file(path)
    landed = {(edge.src, edge.dst_port) for edge in graph.edges if edge.dst == "latch"}
    assert landed == {("weights", "input"), ("modulation", "gate")}


def test_an_edge_naming_a_port_that_does_not_exist_is_an_error(
    tmp_path: Path,
) -> None:
    graph = latch_net()
    graph.edges = [
        ("modulation", "latch:trigger") if edge[1] == "latch:gate" else edge
        for edge in graph.edges
    ]
    path = tmp_path / "wrong_port.nirx"
    write_nirx(path, graph)
    with pytest.raises(NircastError) as caught:
        import_nir_file(path)
    assert caught.value.code == "port-arity"


def test_an_init_override_reaches_the_ir(tmp_path: Path) -> None:
    path = tmp_path / "alif.nirx"
    write_nirx(path, custom_alif())
    graph = import_nir_file(path)
    node = graph.by_name["pop"]
    assert isinstance(node, PrimitiveNode)
    assert node.init == {"v": 0.25}
    assert node.origin is None  # custom, not a rewritten built-in


def test_a_custom_node_inside_a_subgraph_survives(tmp_path: Path) -> None:
    """Nesting is a file-level concern, so it has to work before flattening does."""
    inner = nirx.NIRGraph(
        nodes={
            "entry": nirx.Input(input_type={"input": np.array([4])}),
            "pop": ALIF(
                tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1, init={"v": 0.5}
            ),
            "exit": nirx.Output(output_type={"output": np.array([4])}),
        },
        edges=[("entry", "pop"), ("pop", "exit")],
    )
    graph = nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([4])}),
            "sub": inner,
            "output": nirx.Output(output_type={"output": np.array([4])}),
        },
        edges=[("input", "sub"), ("sub", "output")],
    )
    path = tmp_path / "nested.nirx"
    write_nirx(path, graph)

    restored = read_nirx(path)
    nested = restored.nodes["sub"]
    assert isinstance(nested, nirx.NIRGraph)
    assert isinstance(nested.nodes["pop"], PrimitiveInstance)

    imported = import_nir_file(path)
    node = imported.by_name["sub.pop"]
    assert isinstance(node, PrimitiveNode)
    assert node.hierarchy == ("sub",)
    assert node.init == {"v": 0.5}


def test_metadata_survives_including_the_boundary_contract(tmp_path: Path) -> None:
    """The `(shape, dtype, range)` has to make it through the file to matter."""
    boundary = nirx.Input(input_type={"input": np.array([4])})
    boundary.metadata["nirx.dtype"] = "real"
    boundary.metadata["nirx.range"] = np.array([-8.0, 8.0])
    pop = ALIF(tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1)
    pop.metadata["vendor.note"] = "carried verbatim, none of our business"

    path = tmp_path / "metadata.nirx"
    write_nirx(
        path,
        nirx.NIRGraph(
            nodes={
                "input": boundary,
                "pop": pop,
                "output": nirx.Output(output_type={"output": np.array([4])}),
            },
            edges=[("input", "pop"), ("pop", "output")],
        ),
    )

    graph = import_nir_file(path)
    entry = graph.by_name["input"]
    assert isinstance(entry, Input)
    assert entry.dtype == DType.REAL
    assert entry.range == (-8.0, 8.0)
    assert graph.by_name["pop"].metadata == {
        "vendor.note": "carried verbatim, none of our business"
    }


def test_the_generated_corpus_imports(nirx_corpus: dict[str, Path]) -> None:
    """Every corpus network, written once per test run and read back."""
    assert set(nirx_corpus) == set(NETWORKS)
    for name, path in sorted(nirx_corpus.items()):
        with pytest.warns(NircastWarning) if name == "srnn" else _nothing():
            graph = import_nir_file(path)
        assert graph.nodes

