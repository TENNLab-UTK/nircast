"""Breaking combinational cycles by inserting delays.

NIR edges carry no delay, so a recurrent loop through feedthrough nodes is
combinational. Simulators supply an implicit one-step delay through their loop; this
pass makes it explicit by inserting a one-timestep `Delay` and reporting it.
``implicit_delays=False`` makes the report an error.

Placement is at DFS back edges, seeded from the graph's `Input` nodes, so the cut
edges are those against the feedforward direction. A minimum feedback arc set would
cut fewer edges but is NP-hard and not necessarily the intended cut.

The inserted node is an ordinary `Delay`, so writing an explicit ``nir.Delay`` to
silence the warning yields the same compiler input.
"""

from __future__ import annotations

import numpy as np

from nircast.analysis.recurrence import (
    CombGraph,
    Vertex,
    comb_graph,
    cycle_through,
    input_roots,
    population_cycles,
)
from nircast.diagnostics import Severity, emit
from nircast.ir.nodes import (
    Delay,
    Edge,
    Node,
    NodeGraph,
    declared_ports,
    port_shape,
)
from nircast.ir.verify import VerifyError, verify_no_combinational_cycles

__all__ = ["break_combinational_cycles"]


def break_combinational_cycles(
    graph: NodeGraph, *, implicit_delays: bool = True
) -> NodeGraph:
    """Give every combinational cycle a register. Returns a new graph.

    Delays are inserted under both settings; only the severity of `implicit-delay`
    changes.
    """
    comb = comb_graph(graph)
    back_edges = _back_edges(graph, comb)
    if not back_edges:
        _check_schedulable(graph)
        return graph

    severity = Severity.WARNING if implicit_delays else Severity.ERROR
    by_name = graph.by_name
    taken = set(by_name)
    inserted: list[Node] = []
    edges = [edge for edge in graph.edges if edge not in set(back_edges)]

    for edge in back_edges:
        source = by_name[edge.src]
        shape = port_shape(source, "out") or (1,)
        name = _delay_name(edge, source, by_name[edge.dst], taken)
        taken.add(name)
        inserted.append(
            Delay(
                name=name,
                in_shape=shape,
                out_shape=shape,
                hierarchy=_common_prefix(
                    source.hierarchy, by_name[edge.dst].hierarchy
                ),
                delay=np.ones(shape, dtype=np.int64),
            )
        )
        edges.append(Edge(edge.src, edge.src_port, name, "input"))
        edges.append(Edge(name, "output", edge.dst, edge.dst_port))
        emit(
            "implicit-delay",
            _report(comb, edge, name, shape),
            severity=severity,
        )

    broken = NodeGraph(
        nodes=tuple(graph.nodes) + tuple(inserted),
        edges=tuple(edges),
        nir_version=graph.nir_version,
        nirx_version=graph.nirx_version,
        metadata=dict(graph.metadata),
    )
    verify_no_combinational_cycles(broken)
    _check_schedulable(broken)
    return broken


def _check_schedulable(graph: NodeGraph) -> None:
    """`error[unschedulable-cycle]`: an undelayed loop through primitives that do not
    feed through.

    Such a loop is not combinational, since each output depends only on stored state,
    so no delay is inserted: that would change when each spike arrives. But every
    member's update reads another member's output from the same timestep, which the
    level schedule cannot order. A feedthrough-free self-loop is fine.
    """
    for group in population_cycles(graph):
        emit(
            "unschedulable-cycle",
            f"{', '.join(repr(name) for name in group)} read each other's output in "
            f"the same timestep through a loop with no delay. Each one's output "
            f"depends only on its stored state, so the loop is well defined, but "
            f"nircast cannot schedule it yet. Insert an explicit "
            f"nir.Delay(delay=1) on one edge of the loop",
            severity=Severity.ERROR,
        )


# -- placement -------------------------------------------------------------------------


_WHITE, _GRAY, _BLACK = 0, 1, 2


def _back_edges(graph: NodeGraph, comb: CombGraph) -> tuple[Edge, ...]:
    """DFS from the `Input` ports, then anything left, in canonical order.

    An arc to a vertex on the current path is a back edge. It is always inter-node: a
    node's output port is reached only through one of its input ports, which goes grey
    first. An intra-node back edge would be unbreakable, so it raises.
    """
    color = dict.fromkeys(comb.vertices, _WHITE)
    found: list[Edge] = []

    for root in (*input_roots(graph), *comb.vertices):
        if color[root] != _WHITE:
            continue
        color[root] = _GRAY
        stack: list[tuple[Vertex, int]] = [(root, 0)]
        while stack:
            vertex, position = stack[-1]
            successors = comb.successors[vertex]
            if position == len(successors):
                color[vertex] = _BLACK
                stack.pop()
                continue
            stack[-1] = (vertex, position + 1)
            successor = successors[position]
            if color[successor] == _GRAY:
                arc = comb.carrier.get((vertex, successor))
                if arc is None:
                    raise VerifyError(
                        f"the back edge {vertex} → {successor} is inside a node and so "
                        f"cannot carry a delay; the DFS seed order is supposed to make "
                        f"this unreachable"
                    )
                found.append(arc)
            elif color[successor] == _WHITE:
                color[successor] = _GRAY
                stack.append((successor, 0))

    return tuple(sorted(found, key=_edge_key))


def _edge_key(edge: Edge) -> tuple[str, str, str, str]:
    return (edge.src, edge.src_port, edge.dst, edge.dst_port)


def _common_prefix(left: tuple[str, ...], right: tuple[str, ...]) -> tuple[str, ...]:
    """The subgraph both endpoints are inside, if there is one.

    A delay on a cycle inside one subgraph belongs to it; otherwise it goes to the
    deepest common ancestor.
    """
    shared: list[str] = []
    for outer, inner in zip(left, right, strict=False):
        if outer != inner:
            break
        shared.append(outer)
    return tuple(shared)


def _delay_name(edge: Edge, source: Node, destination: Node, taken: set[str]) -> str:
    """A name derived from the endpoints, stable under unrelated edits.

    Usually `a__to__b__delay`; ports are included when an endpoint has several. Never
    contains `:`, which NIRX reserves for port addressing.
    """
    _, out_ports = declared_ports(source)
    in_ports, _ = declared_ports(destination)
    if len(out_ports) > 1 or len(in_ports) > 1:
        base = f"{edge.src}__{edge.src_port}__to__{edge.dst}__{edge.dst_port}__delay"
    else:
        base = f"{edge.src}__to__{edge.dst}__delay"

    name, suffix = base, 2
    while name in taken:
        name = f"{base}__{suffix}"
        suffix += 1
    return name


# -- the warning -----------------------------------------------------------------------


def _report(
    comb: CombGraph, edge: Edge, name: str, shape: tuple[int, ...]
) -> str:
    """The `implicit-delay` message.

    Width is in elements, not bits, since word length is not known yet.
    """
    cycle = cycle_through(comb, edge)
    walk = " → ".join([step.src for step in cycle] + [cycle[-1].dst]) if cycle else "—"
    elements = int(np.prod(shape))
    return (
        "combinational cycle broken by inserted delay\n"
        f"  cycle:    {walk}\n"
        f"  inserted: 1 timestep on edge  {edge.src}.{edge.src_port} → "
        f"{edge.dst}.{edge.dst_port}\n"
        f"            as node  {name}\n"
        f"  width:    {elements} elements, shape {shape}\n"
        "  latency:  feedback now arrives 1 timestep after emission\n"
        "  fix:      insert an explicit nir.Delay(delay=1) on this edge to silence"
    )
