"""Flattening: nested `NIRGraph` nodes are inlined and interior boundaries removed.

Names are prefixed with the enclosing subgraph names joined by ``.``, so a name may
contain dots; NIRX reserves ``:`` for port addressing. The hierarchy is recorded for
targets that want to share hardware between repeated subgraphs.

Interior `Input`/`Output` nodes are spliced out, so afterwards an `Input` always means
a graph boundary. An edge into a subgraph lands on one of its interior `Input`s (that
is how `nir` keys ``input_type``), and splicing rewrites `a -> sub.in -> lif` to
`a -> sub.lif`, fanning out to every consumer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import nir
from nirx.authoring import endpoint

from nircast.diagnostics import Severity, emit
from nircast.ir.nodes import Edge

__all__ = ["Flattened", "flatten"]

SEPARATOR = "."


@dataclass(slots=True)
class Flattened:
    """A graph with no `NIRGraph` nodes left, still holding `nir` node objects.

    Structure is settled; nodes are converted to IR types by transcription.
    """

    nodes: dict[str, nir.NIRNode] = field(default_factory=dict)
    hierarchy: dict[str, tuple[str, ...]] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)


def flatten(graph: nir.NIRGraph) -> Flattened:
    """Inline every nested graph, then remove the interior boundaries."""
    flat = Flattened()
    _inline(graph, (), flat)
    _splice_boundaries(flat)
    return flat


def _qualify(prefix: tuple[str, ...], name: str) -> str:
    return SEPARATOR.join((*prefix, name))


def _ports(node: nir.NIRNode, direction: str) -> list[str]:
    """The node's declared port names.

    An ordinary `nir` node has ``input``/``output``; a `NIRGraph` has one port per
    interior `Input`/`Output` node.
    """
    types = getattr(node, f"{direction}_type", None) or {}
    return list(types)


def _resolve_port(
    node: nir.NIRNode, name: str, direction: str, other: str, named: str | None = None
) -> str | None:
    """The port an edge end means: the one it names, or the only one there is.

    ``named`` is the port half of a qualified edge like ``"latch:gate"``. Unknown
    names were already reported by `validate_source`, so this just drops the edge.
    """
    ports = _ports(node, direction)
    if named is not None:
        return named if named in ports else None
    if len(ports) == 1:
        return ports[0]
    if not ports:
        emit(
            "port-arity",
            f"{name!r} declares no {direction} port, but an edge "
            f"{'from' if direction == 'output' else 'to'} it exists ({other!r})",
            severity=Severity.ERROR,
        )
        return None
    emit(
        "ambiguous-port",
        f"the edge between {other!r} and {name!r} names no port, but {name!r} has "
        f"{len(ports)} {direction} ports: {', '.join(sorted(ports))}",
        severity=Severity.ERROR,
    )
    return None


def _inline(graph: nir.NIRGraph, prefix: tuple[str, ...], flat: Flattened) -> None:
    for name, node in graph.nodes.items():
        qualified = _qualify(prefix, name)
        if isinstance(node, nir.NIRGraph):
            _inline(node, (*prefix, name), flat)
            continue
        flat.nodes[qualified] = node
        flat.hierarchy[qualified] = prefix

    for raw_src, raw_dst in graph.edges:
        src, named_src = endpoint(str(raw_src))
        dst, named_dst = endpoint(str(raw_dst))
        src_node, dst_node = graph.nodes.get(src), graph.nodes.get(dst)
        if src_node is None or dst_node is None:
            continue  # already reported by validate_source
        src_port = _resolve_port(src_node, src, "output", dst, named_src)
        dst_port = _resolve_port(dst_node, dst, "input", src, named_dst)
        if src_port is None or dst_port is None:
            continue

        # An edge touching a subgraph touches one of its interior boundary nodes,
        # whose name is the port name.
        if isinstance(src_node, nir.NIRGraph):
            src_endpoint, src_port = _qualify((*prefix, src), src_port), "output"
        else:
            src_endpoint = _qualify(prefix, src)
        if isinstance(dst_node, nir.NIRGraph):
            dst_endpoint, dst_port = _qualify((*prefix, dst), dst_port), "input"
        else:
            dst_endpoint = _qualify(prefix, dst)

        flat.edges.append(Edge(src_endpoint, src_port, dst_endpoint, dst_port))


def _splice_boundaries(flat: Flattened) -> None:
    """Remove `Input`/`Output` nodes that are not at the top level.

    A boundary may have several producers and consumers (incoming edges sum), so the
    splice is the cross product of incoming and outgoing edges.
    """
    interior = [
        name
        for name, node in flat.nodes.items()
        if flat.hierarchy[name] and isinstance(node, nir.Input | nir.Output)
    ]
    for name in interior:
        incoming = [edge for edge in flat.edges if edge.dst == name]
        outgoing = [edge for edge in flat.edges if edge.src == name]
        flat.edges = [
            edge for edge in flat.edges if edge.src != name and edge.dst != name
        ]
        flat.edges.extend(
            Edge(before.src, before.src_port, after.dst, after.dst_port)
            for before in incoming
            for after in outgoing
        )
        del flat.nodes[name]
        del flat.hierarchy[name]
