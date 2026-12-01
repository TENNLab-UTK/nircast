"""Feedthrough, combinational cycles, and levelization over a `NodeGraph`.

NIR edges carry no delay, so every cycle is a combinational loop unless some node on
it breaks the path. What breaks it is not statefulness (`LI` is stateful but passes
input through in the same timestep) but feedthrough: whether output port Y depends on
input port X within one timestep. For a primitive this is reachability over its value
table; for a structural node, everything feeds through except a nonzero `Delay`.

Results are side tables, recomputed on demand and never stored on the IR.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from nirx.primitives.expr import PrimitiveDef

from nircast.ir.nodes import (
    Delay,
    Edge,
    Input,
    Node,
    NodeGraph,
    PrimitiveNode,
    declared_ports,
)
from nircast.ir.verify import VerifyError

__all__ = [
    "CombGraph",
    "Vertex",
    "comb_graph",
    "combinational_cycles",
    "cycle_through",
    "depth",
    "feedthrough",
    "input_roots",
    "levels",
    "output_dependencies",
    "population_cycles",
    "primitive_feedthrough",
]

#: A vertex of `G_comb`: one port of one node, e.g. ``("hidden", "in", "input")``.
#: Ports rather than nodes because feedthrough is per port pair.
Vertex = tuple[str, str, str]


# -- feedthrough -----------------------------------------------------------------------


def feedthrough(node: Node) -> frozenset[tuple[str, str]]:
    """The ``(input port, output port)`` pairs this node passes through in one timestep.

    A `Delay` feeds through when any element is zero; a mixed ``[0, 1]`` delay counts
    as feedthrough, since a cut is per port, not per element.
    """
    if isinstance(node, PrimitiveNode):
        return primitive_feedthrough(node.primitive)

    in_ports, out_ports = declared_ports(node)
    if isinstance(node, Delay) and not bool(np.any(np.asarray(node.delay) == 0)):
        return frozenset()
    return frozenset((entry, exit_) for entry in in_ports for exit_ in out_ports)


def primitive_feedthrough(ast: PrimitiveDef) -> frozenset[tuple[str, str]]:
    """The ``(input, output)`` port pairs connected through the primitive's DAG.

    ``state_next`` is not consulted: a path into a state register lands in the next
    timestep and cannot close a combinational loop. So a neuron whose spike is decided
    before the membrane update has no feedthrough.
    """
    reaching: list[frozenset[str]] = []
    for value in ast.values:
        if value.op == "input":
            assert value.name is not None
            reaching.append(frozenset({value.name}))
        elif value.args:
            reaching.append(frozenset[str]().union(*(reaching[a] for a in value.args)))
        else:
            reaching.append(frozenset())
    return frozenset(
        (name, port)
        for port, root in ast.output_values.items()
        for name in reaching[root]
    )


def output_dependencies(ast: PrimitiveDef) -> frozenset[int]:
    """The value ids needed to compute every output port and ``fired``.

    For a feedthrough-free primitive these can be computed before the population's
    gather, which an undelayed self-loop needs so the gather sees this timestep's
    output. Meaningful only when `primitive_feedthrough` is empty; the caller checks.
    """
    needed: set[int] = set()
    stack = list(ast.output_values.values())
    if ast.fired is not None:
        stack.append(ast.fired)
    while stack:
        value_id = stack.pop()
        if value_id in needed:
            continue
        needed.add(value_id)
        stack.extend(ast.values[value_id].args)
    return frozenset(needed)


# -- G_comb ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CombGraph:
    """`G_comb`: ports as vertices, feedthrough and edges as arcs.

    ``carrier`` maps each inter-node arc to its `Edge`, so ``(u, v) in carrier`` tests
    whether an arc can be given a delay. Intra-node arcs are the neuron's datapath.
    """

    vertices: tuple[Vertex, ...]
    successors: dict[Vertex, tuple[Vertex, ...]]
    carrier: dict[tuple[Vertex, Vertex], Edge]

    def is_inter(self, arc: tuple[Vertex, Vertex]) -> bool:
        return arc in self.carrier


def comb_graph(graph: NodeGraph) -> CombGraph:
    """Build `G_comb`. Vertices and adjacency lists are sorted, so walks are stable."""
    vertices: list[Vertex] = []
    for node in graph.nodes:
        in_ports, out_ports = declared_ports(node)
        vertices.extend((node.name, "in", port) for port in in_ports)
        vertices.extend((node.name, "out", port) for port in out_ports)
    vertices.sort()

    arcs: dict[Vertex, list[Vertex]] = {vertex: [] for vertex in vertices}
    for node in graph.nodes:
        for entry, exit_ in sorted(feedthrough(node)):
            arcs[(node.name, "in", entry)].append((node.name, "out", exit_))

    carrier: dict[tuple[Vertex, Vertex], Edge] = {}
    for edge in graph.edges:
        tail = (edge.src, "out", edge.src_port)
        head = (edge.dst, "in", edge.dst_port)
        if tail not in arcs or head not in arcs:
            raise VerifyError(
                f"edge {edge} names a port no node declares; graph validation should "
                f"have rejected it first"
            )
        arcs[tail].append(head)
        carrier[(tail, head)] = edge

    return CombGraph(
        vertices=tuple(vertices),
        successors={v: tuple(sorted(set(ws))) for v, ws in arcs.items()},
        carrier=carrier,
    )


# -- cycles ----------------------------------------------------------------------------


def combinational_cycles(graph: NodeGraph) -> tuple[tuple[Edge, ...], ...]:
    """One representative cycle per combinational loop, as the edges it traverses.

    Uses Tarjan's SCCs. The representative is the shortest cycle through the
    component's lowest-sorting vertex, so a diagnostic can name a concrete path.
    """
    comb = comb_graph(graph)
    found: list[tuple[Edge, ...]] = []
    for component in _sccs(comb):
        members = frozenset(component)
        if len(component) < 2 and not any(
            successor in members for successor in comb.successors[component[0]]
        ):
            continue
        start = min(component)
        for successor in comb.successors[start]:
            if successor not in members:
                continue
            path = _shortest_path(comb, successor, start, members)
            if path is not None:
                found.append(_arcs_to_edges(comb, (start, successor, *path)))
                break
    return tuple(sorted(found, key=_cycle_key))


def cycle_through(comb: CombGraph, edge: Edge) -> tuple[Edge, ...]:
    """The shortest cycle containing `edge`, ending on it. Empty if there is none."""
    tail = (edge.src, "out", edge.src_port)
    head = (edge.dst, "in", edge.dst_port)
    path = _shortest_path(comb, head, tail, None)
    if path is None:
        return ()
    return _arcs_to_edges(comb, (head, *path, head))


def _cycle_key(cycle: tuple[Edge, ...]) -> tuple[tuple[str, str, str, str], ...]:
    return tuple((e.src, e.src_port, e.dst, e.dst_port) for e in cycle)


def _arcs_to_edges(comb: CombGraph, walk: tuple[Vertex, ...]) -> tuple[Edge, ...]:
    """Keep the inter-node arcs of a walk. Intra-node steps carry no `Edge`."""
    return tuple(
        comb.carrier[(tail, head)]
        for tail, head in pairwise(walk)
        if (tail, head) in comb.carrier
    )


def _shortest_path(
    comb: CombGraph, src: Vertex, dst: Vertex, within: frozenset[Vertex] | None
) -> tuple[Vertex, ...] | None:
    """BFS, excluding `src` and including `dst`. Sorted adjacency makes ties stable."""
    if src == dst:
        return ()
    came_from: dict[Vertex, Vertex] = {src: src}
    queue = deque([src])
    while queue:
        vertex = queue.popleft()
        for successor in comb.successors[vertex]:
            if successor in came_from:
                continue
            if within is not None and successor not in within:
                continue
            came_from[successor] = vertex
            if successor == dst:
                walk = [dst]
                while walk[-1] != src:
                    walk.append(came_from[walk[-1]])
                return tuple(reversed(walk[:-1]))
            queue.append(successor)
    return None


def _sccs(comb: CombGraph) -> list[list[Vertex]]:
    """Iterative Tarjan; a deep `G_comb` would overflow the recursion limit."""
    index: dict[Vertex, int] = {}
    low: dict[Vertex, int] = {}
    on_stack: dict[Vertex, bool] = {}
    stack: list[Vertex] = []
    components: list[list[Vertex]] = []
    counter = 0

    for root in comb.vertices:
        if root in index:
            continue
        work: list[tuple[Vertex, int]] = [(root, 0)]
        while work:
            vertex, resume = work[-1]
            if resume == 0:
                index[vertex] = low[vertex] = counter
                counter += 1
                stack.append(vertex)
                on_stack[vertex] = True

            descended = False
            successors = comb.successors[vertex]
            for position in range(resume, len(successors)):
                successor = successors[position]
                if successor not in index:
                    work[-1] = (vertex, position + 1)
                    work.append((successor, 0))
                    descended = True
                    break
                if on_stack.get(successor, False):
                    low[vertex] = min(low[vertex], index[successor])
            if descended:
                continue

            if low[vertex] == index[vertex]:
                component: list[Vertex] = []
                while True:
                    member = stack.pop()
                    on_stack[member] = False
                    component.append(member)
                    if member == vertex:
                        break
                components.append(component)

            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[vertex])
    return components


# -- levelization ----------------------------------------------------------------------


def levels(graph: NodeGraph) -> dict[str, int]:
    """Each node's level: the longest chain of same-timestep dependencies reaching it.

    The level increments across a primitive that feeds through. Structural nodes are
    transparent, since normalization turns them into blocks executed by the reading
    population. A fully delayed network is depth 1, and a feedthrough-free neuron's
    self-loop needs no delay.

    A second pass orders distinct primitives connected by an undelayed path, even
    when neither feeds through: the downstream primitive's state update reads the
    upstream output computed in the same timestep. Without it, two feedthrough-free
    neurons in series could share a level, and normalization treats a shared level
    as independent.

    A node's level is the maximum over its input ports; a source sits at 0. Requires
    a graph with no combinational cycle (`passes.recurrence`'s postcondition).
    """
    comb = comb_graph(graph)
    increments = {
        node.name: isinstance(node, PrimitiveNode) for node in graph.nodes
    }
    level = dict.fromkeys(comb.vertices, 0)
    for vertex in _topological(comb):
        for successor in comb.successors[vertex]:
            step = 0 if comb.is_inter((vertex, successor)) else increments[vertex[0]]
            level[successor] = max(level[successor], level[vertex] + step)

    result: dict[str, int] = {}
    for node in graph.nodes:
        in_ports, _ = declared_ports(node)
        result[node.name] = max(
            (level[(node.name, "in", port)] for port in in_ports), default=0
        )

    # Second pass: order distinct primitives joined by an undelayed path. Acyclic
    # because import refuses a cycle here (`error[unschedulable-cycle]`) and
    # `_population_deps` excludes self-loops.
    prim_names = {node.name for node in graph.nodes if isinstance(node, PrimitiveNode)}
    deps = _population_deps(graph, comb, prim_names)
    for name in _topological_populations(prim_names, deps):
        for dep in deps[name]:
            result[name] = max(result[name], result[dep] + 1)

    return result


def _population_deps(
    graph: NodeGraph, comb: CombGraph, primitive_names: set[str]
) -> dict[str, set[str]]:
    """For each primitive, the other primitives that reach its input undelayed.

    Walks from every output port through structural nodes, stopping at the first
    primitive input. Self-loops are excluded.
    """
    deps: dict[str, set[str]] = {name: set() for name in primitive_names}
    for node in graph.nodes:
        if node.name not in primitive_names:
            continue
        _, out_ports = declared_ports(node)
        for port in out_ports:
            start: Vertex = (node.name, "out", port)
            seen: set[Vertex] = {start}
            queue: deque[Vertex] = deque([start])
            while queue:
                vertex = queue.popleft()
                for successor in comb.successors[vertex]:
                    if successor in seen:
                        continue
                    seen.add(successor)
                    succ_node, direction, _ = successor
                    if direction == "in" and succ_node in primitive_names:
                        if succ_node != node.name:
                            deps[succ_node].add(node.name)
                        continue  # stop at a primitive's input
                    queue.append(successor)
    return deps


def population_cycles(graph: NodeGraph) -> list[tuple[str, ...]]:
    """Groups of distinct primitives that read each other's output undelayed.

    Each group is a strongly connected component of `_population_deps`, sorted by
    name. `levels` cannot order such a group: every member's update needs another
    member's output from the same timestep. Empty for a schedulable graph.
    """
    names = {node.name for node in graph.nodes if isinstance(node, PrimitiveNode)}
    deps = _population_deps(graph, comb_graph(graph), names)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    found: list[tuple[str, ...]] = []

    def visit(name: str) -> None:
        index[name] = low[name] = len(index)
        stack.append(name)
        on_stack.add(name)
        for up in sorted(deps[name]):
            if up not in index:
                visit(up)
                low[name] = min(low[name], low[up])
            elif up in on_stack:
                low[name] = min(low[name], index[up])
        if low[name] == index[name]:
            group = []
            while True:
                member = stack.pop()
                on_stack.discard(member)
                group.append(member)
                if member == name:
                    break
            if len(group) > 1:
                found.append(tuple(sorted(group)))

    for name in sorted(names):
        if name not in index:
            visit(name)
    return sorted(found)


def _topological_populations(
    names: set[str], deps: dict[str, set[str]]
) -> tuple[str, ...]:
    """Kahn's algorithm over `_population_deps`, lowest-sorting name first."""
    incoming = dict.fromkeys(names, 0)
    successors: dict[str, list[str]] = {name: [] for name in names}
    for name, ups in deps.items():
        for up in ups:
            successors[up].append(name)
            incoming[name] += 1

    ready = sorted(name for name in names if incoming[name] == 0)
    order: list[str] = []
    while ready:
        name = ready.pop(0)
        order.append(name)
        freed: list[str] = []
        for successor in successors[name]:
            incoming[successor] -= 1
            if incoming[successor] == 0:
                freed.append(successor)
        if freed:
            ready = sorted(ready + freed)

    if len(order) != len(names):
        raise VerifyError(
            "population-dependency graph contains a cycle across distinct "
            "primitives; passes.recurrence should have already broken it"
        )
    return tuple(order)


def depth(graph: NodeGraph) -> int:
    """Number of levels the populations occupy, one sweep per level.

    Counted over primitive nodes, which normalization groups and executes. A network
    with a delay on every edge has depth 1.
    """
    assigned = levels(graph)
    populations = [
        assigned[node.name]
        for node in graph.nodes
        if isinstance(node, PrimitiveNode)
    ]
    return max(populations) + 1 if populations else 0


def _topological(comb: CombGraph) -> tuple[Vertex, ...]:
    """Kahn's algorithm, lowest-sorting ready vertex first, for reproducible order."""
    incoming = dict.fromkeys(comb.vertices, 0)
    for vertex in comb.vertices:
        for successor in comb.successors[vertex]:
            incoming[successor] += 1

    ready = sorted(v for v in comb.vertices if incoming[v] == 0)
    order: list[Vertex] = []
    while ready:
        vertex = ready.pop(0)
        order.append(vertex)
        freed: list[Vertex] = []
        for successor in comb.successors[vertex]:
            incoming[successor] -= 1
            if incoming[successor] == 0:
                freed.append(successor)
        if freed:
            ready = sorted(ready + freed)

    if len(order) != len(comb.vertices):
        raise VerifyError(
            "levelization needs an acyclic G_comb; this graph still contains a "
            "combinational cycle, so passes.recurrence has not run on it"
        )
    return tuple(order)


def input_roots(graph: NodeGraph) -> tuple[Vertex, ...]:
    """Cycle breaking seeds its walk from the graph's `Input` nodes, in canonical order.

    Which back edges a DFS finds depends on where it starts, so the seed order is part
    of the specification: from the inputs, a back edge is a connection against the
    feedforward direction.
    """
    return tuple(
        (node.name, "out", port)
        for node in graph.nodes
        if isinstance(node, Input)
        for port in sorted(declared_ports(node)[1])
    )
