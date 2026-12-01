"""Derived-parameter hoisting: per-neuron compile-time subexpressions become parameters.

A compile-time subexpression such as ``exp(-1/tau)`` folds to a literal when its inputs
are uniform. When an input varies per neuron it stays in the datapath, and a target
without a divider or `exp` unit rejects the network. Hoisting evaluates such a
subexpression once per neuron at compile time and replaces it with a synthetic `param`
leaf whose per-neuron array is returned beside the AST.

Only maximal compile-time subtrees containing an op outside the target's ``supported``
set are hoisted; hoisting more would move where quantization happens. Values are
computed by `primitives.ops.apply`, the evaluator `fold` uses, so each equals the
literal `fold` would produce for that neuron.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace

import numpy as np
from nirx.diagnostics import NirxError
from nirx.primitives.expr import (
    Builder,
    ExprNode,
    Literal,
    ParamDecl,
    Phases,
    PrimitiveDef,
    prune,
)
from nirx.primitives.ops import apply, coerce_literal
from nirx.primitives.types import DType

from nircast.analysis.binding import Binding, classify
from nircast.diagnostics import NircastError
from nircast.ir.populations import PopulationGraph

__all__ = ["HOIST_PREFIX", "Hoisted", "hoist", "hoist_graph"]

#: Synthetic parameter names. A plain identifier so the RTL's memory-file naming needs
#: no escaping; skipped past any collision with a name the primitive already declares.
HOIST_PREFIX = "hoist"

_NUMPY_DTYPE = {DType.BOOL: np.bool_, DType.INT: np.int64, DType.REAL: np.float64}


@dataclass(frozen=True, slots=True)
class Hoisted:
    """The result: the rewritten AST and the arrays the new parameters stand for.

    ``params`` maps each synthetic name to its per-neuron array, to merge into the
    population's parameter table.
    """

    ast: PrimitiveDef
    params: dict[str, np.ndarray | Literal]


def hoist(
    ast: PrimitiveDef,
    params: Mapping[str, np.ndarray | Literal],
    n: int,
    *,
    supported: Collection[str],
) -> Hoisted:
    """Hoist per-neuron compile-time subexpressions of ``ast`` into parameters.

    ``params`` is the population's parameter table (scalar where uniform, length-``n``
    array where not); ``supported`` is the target's op set. Returns ``ast`` unchanged,
    with no new parameters, when nothing qualifies.
    """
    bindings = classify(ast)
    is_compile = [b is Binding.COMPILE for b in bindings]
    leaves = {"const", "param", "state_in", "input", "rng"}

    def varies(name: str) -> bool:
        return isinstance(params.get(name), np.ndarray)

    # Per compile-time value: the varying parameters it reads and the ops it contains.
    reads: list[frozenset[str]] = []
    ops_inside: list[frozenset[str]] = []
    for value_id, node in enumerate(ast.values):
        if not is_compile[value_id]:
            reads.append(frozenset())
            ops_inside.append(frozenset())
        elif node.op == "param":
            name = node.name or ""
            reads.append(frozenset({name}) if varies(name) else frozenset())
            ops_inside.append(frozenset())
        elif node.op in leaves:
            reads.append(frozenset())
            ops_inside.append(frozenset())
        else:
            reads.append(frozenset().union(*(reads[a] for a in node.args)))
            ops_inside.append(
                frozenset({node.op}).union(*(ops_inside[a] for a in node.args))
            )

    # A maximal compile-time subtree is one read by a runtime node or a result map.
    consumed = [False] * len(ast.values)
    for value_id, node in enumerate(ast.values):
        if not is_compile[value_id]:
            for arg in node.args:
                consumed[arg] = True
    for root in (*ast.state_next.values(), *ast.output_values.values()):
        consumed[root] = True
    if ast.fired is not None:
        consumed[ast.fired] = True

    def qualifies(value_id: int) -> bool:
        node = ast.values[value_id]
        if not (is_compile[value_id] and consumed[value_id]):
            return False
        if node.op in leaves or not reads[value_id]:
            return False
        return bool(ops_inside[value_id] - set(supported))

    roots = [i for i in range(len(ast.values)) if qualifies(i)]
    if not roots:
        return Hoisted(ast, {})

    taken = {decl.name for decl in ast.params}
    names: dict[int, str] = {}
    counter = 0
    for value_id in roots:
        while f"{HOIST_PREFIX}{counter}" in taken:
            counter += 1
        names[value_id] = f"{HOIST_PREFIX}{counter}"
        counter += 1

    arrays = {
        names[value_id]: _evaluate(ast, value_id, params, n) for value_id in roots
    }

    builder = Builder()
    mapping: dict[int, int] = {}
    phase_of: dict[int, str] = {}

    def record(new_id: int, phase: str) -> int:
        phase_of.setdefault(new_id, phase)
        return new_id

    for old_id, node in enumerate(ast.values):
        phase = ast.phases.of(old_id)
        span = ast.spans.get(old_id)
        if old_id in names:
            new_id = builder.param(names[old_id], node.type, span)
        elif node.op == "const":
            assert node.value is not None
            new_id = builder.const(node.value, span)
        elif node.op == "param":
            new_id = builder.param(node.name or "", node.type, span)
        elif node.op == "state_in":
            new_id = builder.state_in(node.name or "", node.type, span)
        elif node.op == "input":
            new_id = builder.input(node.name or "", node.type, span)
        elif node.op == "rng":
            new_id = builder.rng(span)
        else:
            new_id = builder.op(node.op, *(mapping[a] for a in node.args), span=span)
        mapping[old_id] = record(new_id, phase)

    rewritten = PrimitiveDef(
        name=ast.name,
        kind=ast.kind,
        state=ast.state,
        params=(
            *ast.params,
            *(ParamDecl(names[i], ast.values[i].type) for i in roots),
        ),
        inputs=ast.inputs,
        outputs=ast.outputs,
        values=tuple(builder.nodes),
        phases=Phases(
            pre_fire=tuple(sorted(i for i, p in phase_of.items() if p == "pre_fire")),
            fire=tuple(sorted(i for i, p in phase_of.items() if p == "fire")),
            post_fire=tuple(sorted(i for i, p in phase_of.items() if p == "post_fire")),
        ),
        state_next={k: mapping[v] for k, v in ast.state_next.items()},
        output_values={k: mapping[v] for k, v in ast.output_values.items()},
        fired=None if ast.fired is None else mapping[ast.fired],
        schema=ast.schema,
        spans=dict(builder.spans),
    )
    return Hoisted(prune(rewritten), arrays)


def _evaluate(
    ast: PrimitiveDef,
    root: int,
    params: Mapping[str, np.ndarray | Literal],
    n: int,
) -> np.ndarray | Literal:
    """``root``'s value for every neuron, by the same evaluator `fold` uses.

    A length-``n`` array, or a scalar if no parameter it reads varies. A domain error
    is reported with the neuron index.
    """
    live: list[int] = []
    seen: set[int] = set()
    stack = [root]
    while stack:
        value_id = stack.pop()
        if value_id in seen:
            continue
        seen.add(value_id)
        stack.extend(ast.values[value_id].args)
    live = sorted(seen)

    used = {ast.values[i].name for i in live if ast.values[i].op == "param"}
    per_neuron = any(isinstance(params[name or ""], np.ndarray) for name in used)
    count = n if per_neuron else 1
    node_type = ast.values[root].type

    out = np.empty(count, dtype=_NUMPY_DTYPE[node_type])
    for neuron in range(count):
        known: dict[int, Literal] = {}
        for value_id in live:
            node: ExprNode = ast.values[value_id]
            if node.op == "const":
                assert node.value is not None
                known[value_id] = coerce_literal(node.value, node.type)
            elif node.op == "param":
                raw = params[node.name or ""]
                value = raw[neuron].item() if isinstance(raw, np.ndarray) else raw
                known[value_id] = coerce_literal(value, node.type)
            else:
                try:
                    known[value_id] = apply(
                        node.op, [known[a] for a in node.args], node.type
                    )
                except NirxError as error:
                    raise NircastError(
                        error.code,
                        f"hoisting {node.op!r} for neuron {neuron}: {error.message}",
                    ) from error
        out[neuron] = known[root]
    return out if per_neuron else out[0].item()


def hoist_graph(
    graph: PopulationGraph,
    *,
    supported: Collection[str],
) -> PopulationGraph:
    """``graph`` with every population's ``specialized`` AST hoisted.

    A hoisted population's ``params`` gains the synthetic names but its ``primitive``
    is unchanged, so the result is for lowering only: do not serialize it or run
    `ir.verify` on it.
    """
    populations = []
    for population in graph.populations:
        base = population.specialized
        result = hoist(base, population.params, population.n, supported=supported)
        if result.ast is base:
            populations.append(population)
            continue
        populations.append(
            replace(
                population,
                specialized=result.ast,
                params={**population.params, **result.params},
            )
        )
    return replace(graph, populations=tuple(populations))
