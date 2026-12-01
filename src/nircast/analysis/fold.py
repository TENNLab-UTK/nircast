"""Constant folding: specializing a primitive against bound parameter values.

Folding is a pure function returning a new AST; the stored definition is never
changed. Parameter values are per node, so a folded AST is one node's specialization,
not a definition.

Two rewrites:

1. Evaluation. A call site whose operands are all compile-time known becomes a
   literal, via the same `ops.apply` the reference interpreter uses.
2. Constant-condition `select`. A `select` on a compile-time condition collapses to
   the taken arm, even when the arms are runtime values. Otherwise a switched-off
   feature would still pay for both predicated arms, and the capability check would
   reject an `exp` in a branch that cannot execute.

Algebraic identities are domain-dependent and live in `analysis/peephole.py`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from nirx.diagnostics import NirxError
from nirx.primitives.expr import (
    Builder,
    Literal,
    Phases,
    PrimitiveDef,
    prune,
)
from nirx.primitives.ops import apply, coerce_literal
from nirx.primitives.types import DType, widens_to

from nircast.diagnostics import NircastError, Span

__all__ = ["fold"]

_SHIFTS = frozenset({"shl", "shr"})


@dataclass(frozen=True, slots=True)
class _Poison:
    """A value that could not be evaluated, and where the failure came from.

    Domain errors (division by zero, ``log`` of a non-positive value, overflow, a
    negative shift) are not raised where found. Folding walks bottom-up, so it reaches
    ``1/0`` inside a guarded branch before deleting that branch. A failure poisons its
    value and propagates to consumers; only a poison reachable from a result is an
    error.

    Predication is unaffected: a poison propagates through a `select` with a runtime
    condition, and the untaken arm of a compile-time `select` is not part of the
    specialized primitive.
    """

    origin: int
    error: NircastError


def _binding_dtype(value: object) -> DType:
    if isinstance(value, bool):
        return DType.BOOL
    if isinstance(value, int):
        return DType.INT
    if isinstance(value, float):
        return DType.REAL
    raise NircastError(
        "type",
        f"parameter values must be bool, int or float; got {type(value).__name__}. "
        f"A per-neuron array is not a parameter *value* here — folding specializes one "
        f"neuron, and whether N values become one literal or an array is decided by "
        f"parameter stacking",
    )


def _check_bindings(
    ast: PrimitiveDef, params: Mapping[str, Literal]
) -> dict[str, Literal]:
    """Validate supplied values against the declarations, and widen them.

    Missing parameters are not an error: folding is partial and an unbound `param`
    leaf survives. Codegen reports missing values, since it knows which node lacks
    them.
    """
    declared = {decl.name: decl.dtype for decl in ast.params}
    bound: dict[str, Literal] = {}
    for name in sorted(params):
        if name not in declared:
            raise NircastError(
                "unknown-param", f"{name!r} is not a parameter of {ast.name!r}"
            )
        value = params[name]
        source = _binding_dtype(value)
        if not widens_to(source, declared[name]):
            raise NircastError(
                "type",
                f"parameter {name!r} is declared {declared[name]} but was bound to a "
                f"{source} value; narrowing is never implicit",
            )
        bound[name] = coerce_literal(value, declared[name])
    return bound


def fold(
    ast: PrimitiveDef,
    params: Mapping[str, Literal] | None = None,
    *,
    overrides: Mapping[int, Literal] | None = None,
) -> PrimitiveDef:
    """Specialize ``ast`` against ``params``, returning a new canonical AST.

    Bindings are partial and scalar: a name may be omitted, and every value must be a
    single ``bool``/``int``/``float`` widening to the declared dtype. With no bindings,
    const-rooted subtrees still fold.

    Every declaration survives, including parameters that are fully folded away, since
    the graph connects to ports and reports still name parameters.

    ``overrides`` forces value ids to a literal regardless of their op. It is a
    hypothetical used by `analysis.sparsity` to force ``fired``. It can expose a domain
    error that no real execution reaches, so such callers must expect a raise.

    Raises `NircastError` if a live value cannot be evaluated. Values reached only from
    a deleted branch never raise.
    """
    bound = _check_bindings(ast, params or {})
    forced = overrides or {}

    builder = Builder()
    known: dict[int, Literal] = {}
    symbolic: dict[int, int] = {}
    poisoned: dict[int, _Poison] = {}
    phase_of: dict[int, str] = {}

    def record(new_id: int, phase: str) -> int:
        # First definition wins. Old ids are ordered pre_fire, fire, post_fire, so a
        # node shared by hash-consing gets its earliest phase, and moving a pure value
        # earlier is always legal.
        phase_of.setdefault(new_id, phase)
        return new_id

    def materialize(old_id: int, phase: str, span: Span | None) -> int:
        if old_id in symbolic:
            return symbolic[old_id]
        return record(builder.const(known[old_id], span), phase)

    for old_id, node in enumerate(ast.values):
        phase = ast.phases.of(old_id)
        span = ast.spans.get(old_id)

        if old_id in forced:
            known[old_id] = coerce_literal(forced[old_id], node.type)
            continue
        if node.op == "const":
            if node.value is None:  # pragma: no cover - lowering guarantees it
                raise NircastError("internal", "const node carries no value")
            known[old_id] = coerce_literal(node.value, node.type)
            continue
        if node.op == "param":
            name = node.name or ""
            if name in bound:
                known[old_id] = bound[name]
            else:
                symbolic[old_id] = record(builder.param(name, node.type, span), phase)
            continue
        if node.op == "state_in":
            symbolic[old_id] = record(
                builder.state_in(node.name or "", node.type, span), phase
            )
            continue
        if node.op == "input":
            symbolic[old_id] = record(
                builder.input(node.name or "", node.type, span), phase
            )
            continue
        if node.op == "rng":
            symbolic[old_id] = record(builder.rng(span), phase)
            continue

        # Rewrite (2) runs before poison propagation so a deleted arm takes its
        # failures with it.
        if node.op == "select" and node.args[0] in known:
            taken = node.args[1] if known[node.args[0]] else node.args[2]
            if taken in poisoned:
                poisoned[old_id] = poisoned[taken]
            elif taken in known:
                # Coerce to the `select`'s result type so collapsing an arm never
                # turns a real value into an int.
                known[old_id] = coerce_literal(known[taken], node.type)
            else:
                symbolic[old_id] = record(
                    builder.coerce(symbolic[taken], node.type, span), phase
                )
            continue

        carried = next((arg for arg in node.args if arg in poisoned), None)
        if carried is not None:
            poisoned[old_id] = poisoned[carried]
            continue

        # A negative compile-time shift amount is an error even when the shifted
        # value is runtime, because it is provably reached.
        if node.op in _SHIFTS:
            amount = known.get(node.args[1])
            if amount is not None and amount < 0:
                poisoned[old_id] = _Poison(
                    old_id,
                    NircastError(
                        "negative-shift", f"shift amount {amount} is negative"
                    ),
                )
                continue

        if all(arg in known for arg in node.args):
            try:
                known[old_id] = apply(
                    node.op, [known[arg] for arg in node.args], node.type
                )
            except NirxError as error:
                poisoned[old_id] = _Poison(old_id, error)
            continue

        args = tuple(materialize(arg, phase, span) for arg in node.args)
        symbolic[old_id] = record(builder.op(node.op, *args, span=span), phase)

    roots = list(ast.state_next.values()) + list(ast.output_values.values())
    if ast.fired is not None:
        roots.append(ast.fired)

    survivors = [poisoned[root] for root in roots if root in poisoned]
    if survivors:
        # Report the lowest origin id so the error is deterministic.
        worst = min(survivors, key=lambda poison: poison.origin)
        raise NircastError(
            worst.error.code, worst.error.message, ast.spans.get(worst.origin)
        )

    def root(old_id: int) -> int:
        return materialize(old_id, ast.phases.of(old_id), ast.spans.get(old_id))

    # Resolve results before assembling the AST: a result folded to a literal creates
    # its `const` node here, which the value table and phases must include.
    state_next = {name: root(i) for name, i in ast.state_next.items()}
    output_values = {name: root(i) for name, i in ast.output_values.items()}
    fired = None if ast.fired is None else root(ast.fired)

    folded = PrimitiveDef(
        name=ast.name,
        kind=ast.kind,
        state=ast.state,
        params=ast.params,
        inputs=ast.inputs,
        # Port dtypes must not depend on parameter values, or two nodes of one
        # primitive would present different ports. A folded value may be narrower than
        # its port; consumers widen implicitly.
        outputs=ast.outputs,
        values=tuple(builder.nodes),
        phases=Phases(
            pre_fire=tuple(
                sorted(i for i, p in phase_of.items() if p == "pre_fire")
            ),
            fire=tuple(sorted(i for i, p in phase_of.items() if p == "fire")),
            post_fire=tuple(
                sorted(i for i, p in phase_of.items() if p == "post_fire")
            ),
        ),
        state_next=state_next,
        output_values=output_values,
        fired=fired,
        schema=ast.schema,
        spans=dict(builder.spans),
    )
    # Rewrite (2) leaves subtrees unreachable, so pruning is what makes the result
    # canonical and folding idempotent.
    return prune(folded)
