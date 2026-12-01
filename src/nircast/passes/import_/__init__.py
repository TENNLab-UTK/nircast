"""Import: a NIR or NIRX graph to a validated `NodeGraph`.

Steps, in order:

    nirx.validate               names, edges, port references, `nirx.*` metadata
      |
    check_supported             node types nircast can compile
      |
    nirx.elaborate              shape inference; built-in neurons become primitives
      |                         under the chosen semantics set
    flatten                     inline subgraphs, prefix names, splice interior
      |                         boundaries, record the hierarchy
    transcribe                  nodes become IR types
      |
    validate_graph              port arity, shape agreement, reachability, scale guard
      |
    break_combinational_cycles  insert delays on DFS back edges
      |
    verify_node_graph           IR invariants

Each phase raises its collected errors before the next runs. Warnings pass through to
the caller. Cycle breaking runs last so every structural diagnostic names a node the
user wrote. The result never contains a combinational cycle.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import nir
import nirx
from nirx.io import check_version, read_nirx
from nirx.semantics import DEFAULT, SEMANTICS, resolve

from nircast.diagnostics import collect, raise_if_errors
from nircast.ir.nodes import Node, NodeGraph
from nircast.ir.verify import verify_node_graph
from nircast.passes.import_.flatten import flatten
from nircast.passes.import_.transcribe import transcribe_node
from nircast.passes.import_.validate import check_supported, validate_graph
from nircast.passes.recurrence import break_combinational_cycles

__all__ = ["import_graph", "import_nir_file"]


@contextmanager
def _phase() -> Iterator[None]:
    """Gather one phase's diagnostics, then report them together."""
    with collect() as found:
        yield
    raise_if_errors(found)


def import_nir_file(
    path: str | Path,
    *,
    semantics: str = DEFAULT,
    verify: bool = True,
    implicit_delays: bool = True,
) -> NodeGraph:
    """Read a file — `.nir` or `.nirx` — and import it.

    One reader handles both; NIRX is a superset of NIR.
    """
    graph = read_nirx(path)
    version = graph.nir_version
    with _phase():
        check_version(version)
    return import_graph(
        graph,
        semantics=semantics,
        verify=verify,
        implicit_delays=implicit_delays,
        nir_version=version,
        nirx_version=graph.nirx_version,
    )


def import_graph(
    graph: nir.NIRGraph,
    *,
    semantics: str = DEFAULT,
    verify: bool = True,
    implicit_delays: bool = True,
    nir_version: str | None = None,
    nirx_version: str | None = None,
) -> NodeGraph:
    """Convert a `nir` graph into a validated `NodeGraph`.

    ``semantics`` selects the graph-wide semantics set; individual nodes may override
    it with ``metadata["nirx.semantics"]``. ``verify`` runs the IR invariant checks.
    ``implicit_delays=False`` makes a combinational cycle an error instead of inserting
    a delay.

    ``nir_version`` and ``nirx_version`` are the versions a file declared, recorded
    only. They are arguments because an in-memory graph has none.
    """
    resolve(semantics)  # error[unknown-semantics], listing what exists

    with _phase():
        nirx.validate(graph)

    with _phase():
        check_supported(graph)

    with _phase():
        elaborated = nirx.elaborate(graph, semantics)

    flat = flatten(elaborated)

    with _phase():
        nodes: list[Node] = []
        for name in sorted(flat.nodes):
            node = transcribe_node(name, flat.nodes[name], flat.hierarchy[name])
            if node is not None:
                nodes.append(node)

    result = NodeGraph(
        nodes=tuple(nodes),
        edges=tuple(flat.edges),
        nir_version=nir_version,
        nirx_version=nirx_version,
        metadata=_graph_metadata(graph, semantics),
    )

    with _phase():
        validate_graph(result)

    with _phase():
        result = break_combinational_cycles(result, implicit_delays=implicit_delays)

    if verify:
        verify_node_graph(result)
    return result


def _graph_metadata(
    graph: nir.NIRGraph, semantics: str
) -> dict[str, object]:
    """The graph's metadata plus the semantics set it was compiled under."""
    carried = getattr(graph, "metadata", None)
    metadata: dict[str, object] = dict(carried) if isinstance(carried, dict) else {}
    metadata["nirx.semantics"] = semantics
    return metadata


assert DEFAULT in SEMANTICS
