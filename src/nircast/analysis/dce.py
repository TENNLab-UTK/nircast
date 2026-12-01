"""Dead-state elimination.

A state variable is removed when nothing live reads it, where the roots are the
primitive's declared outputs, ``fired``, and states named in ``probes=``. Liveness is
per primitive: whether the graph reads the population's output downstream is not
considered.

Unlike the syntactic dead-code warnings in `primitives/lower.py`, this catches a state
that only feeds its own recurrence (``self.v = self.v * 0.9``). It runs on the folded
per-population AST, because folding can remove the only read of a state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from nirx.primitives.expr import PrimitiveDef, prune

from nircast.diagnostics import NircastError
from nircast.ir.populations import PopulationGraph

__all__ = ["eliminate_dead_state", "resolve_probes"]


def eliminate_dead_state(
    ast: PrimitiveDef, keep: frozenset[str] = frozenset()
) -> tuple[PrimitiveDef, frozenset[str]]:
    """Drop every state name unreachable from outputs/``fired``/``keep``.

    ``keep`` is this population's probed state names, from `resolve_probes`. Returns
    the reduced AST and the set of dropped names.

    A state is live if its ``state_in`` node is reachable from a root, or if its
    ``state_next`` node is itself reachable. The second case matters because
    sequential SSA resolves ``self.b = self.a * 2.0; self.output = self.b`` to the
    same value node, so no ``state_in('b')`` is ever read. Iterated to a fixed point,
    since a newly live state's next value can reach further ``state_in`` leaves.
    """
    state_in_id = {
        node.name: value_id
        for value_id, node in enumerate(ast.values)
        if node.op == "state_in" and node.name
    }

    live_nodes: set[int] = set()

    def expand(root: int) -> None:
        stack = [root]
        while stack:
            value_id = stack.pop()
            if value_id in live_nodes:
                continue
            live_nodes.add(value_id)
            stack.extend(ast.values[value_id].args)

    for value_id in ast.output_values.values():
        expand(value_id)
    if ast.fired is not None:
        expand(ast.fired)

    live: set[str] = set()
    for name in keep:
        live.add(name)
        if name in ast.state_next:
            expand(ast.state_next[name])

    changed = True
    while changed:
        changed = False
        for decl in ast.state:
            name = decl.name
            if name in live:
                continue
            read = state_in_id.get(name) in live_nodes
            aliased = ast.state_next.get(name) in live_nodes
            if read or aliased:
                live.add(name)
                expand(ast.state_next[name])
                changed = True

    dead = frozenset(decl.name for decl in ast.state) - live
    if not dead:
        return ast, dead
    reduced = replace(
        ast,
        state=tuple(decl for decl in ast.state if decl.name not in dead),
        state_next={
            name: value for name, value in ast.state_next.items() if name not in dead
        },
    )
    return prune(reduced), dead


def resolve_probes(
    graph: PopulationGraph,
    probes: Sequence[str],
    asts: Mapping[str, PrimitiveDef],
) -> dict[str, frozenset[str]]:
    """The probe grammar, resolved at compile time against declared names.

    Returns population id -> probed state names. Probes of an output port, ``fired``
    or an input port are valid but contribute nothing, since those are never
    eliminated. Raises ``error[unknown-probe]`` for a name that does not exist.
    """
    identity = graph.identity_map()
    keep: dict[str, set[str]] = {}
    for spec in probes:
        node, name = _split(spec, identity)
        population_id, _, _ = identity[node]
        ast = asts[population_id]
        if name == "fired":
            if ast.fired is None:
                raise NircastError(
                    "unknown-probe",
                    f"{node!r} has no 'fired'; it is not a spiking primitive",
                )
            continue
        outputs = {decl.name for decl in ast.outputs}
        if name in outputs:
            continue
        states = {decl.name for decl in ast.state}
        if name in states:
            keep.setdefault(population_id, set()).add(name)
            continue
        inputs = {decl.name for decl in ast.inputs}
        if name in inputs:
            continue
        available = sorted(
            states | outputs | inputs | ({"fired"} if ast.fired is not None else set())
        )
        raise NircastError(
            "unknown-probe", f"{node!r} has no {name!r}; it has {available}"
        )
    return {population_id: frozenset(names) for population_id, names in keep.items()}


def _split(
    spec: str, identity: Mapping[str, tuple[str, int, int]]
) -> tuple[str, str]:
    """Try the whole string as a node name first, else split at the last dot.

    Must match `targets/python/emit.py::_resolve_probe`, which applies the same rule
    at run time against `NODE_INDEX`.
    """
    if spec in identity or "." not in spec:
        return spec, "output"
    node, _, name = spec.rpartition(".")
    if node not in identity:
        raise NircastError(
            "unknown-probe",
            f"no node named {node!r}; try one of {sorted(identity)[:8]}",
        )
    return node, name
