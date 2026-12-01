"""Binding-time analysis and the per-call-site cost rule it enables.

A leaf is compile-time if it is a `const` or `param`, runtime if it is a `state_in`,
`input` or `rng`; an operation is compile-time when all its operands are. Parameter
values are not needed, so the answer depends on the primitive definition alone.

The result is a side table parallel to ``ast.values`` rather than a field on
`ExprNode`, so it never becomes part of the primitive's identity or canonical JSON.
"""

from __future__ import annotations

from enum import StrEnum

from nirx.primitives.expr import PrimitiveDef
from nirx.primitives.ops import CostTier, signature

__all__ = ["COMPILE_TIME_LEAVES", "Binding", "classify", "cost_of"]


class Binding(StrEnum):
    COMPILE = "compile"
    RUNTIME = "runtime"


#: The leaf kinds known before the network runs. `state_in` is excluded even though a
#: state has an `init=`: that is its value at t = 0 only.
COMPILE_TIME_LEAVES = frozenset({"const", "param"})

#: Shifts are the only ops whose cost depends on which operand is compile-time.
_SHIFTS = frozenset({"shl", "shr"})


def classify(ast: PrimitiveDef) -> tuple[Binding, ...]:
    """Binding time for every value, in value-table order."""
    bindings: list[Binding] = []
    for node in ast.values:
        if not node.args:
            bindings.append(
                Binding.COMPILE
                if node.op in COMPILE_TIME_LEAVES
                else Binding.RUNTIME
            )
            continue
        compile_time = all(bindings[arg] is Binding.COMPILE for arg in node.args)
        bindings.append(Binding.COMPILE if compile_time else Binding.RUNTIME)
    return tuple(bindings)


def cost_of(ast: PrimitiveDef) -> tuple[CostTier, ...]:
    """The cost tier for every call site, in value-table order.

    Two rules on top of the registry's static tier:

    - A wholly compile-time call site is free, because it folds to a literal. This is
      why a target with no transcendental unit can still compile a standard LIF.
    - A shift by a compile-time amount is free even when the shifted value is not: it
      is wiring rather than a barrel shifter.

    Meaningful on an unfolded AST; on a folded one every compile-time node is already
    a `const`.
    """
    bindings = classify(ast)
    tiers: list[CostTier] = []
    for value_id, node in enumerate(ast.values):
        folds = bindings[value_id] is Binding.COMPILE
        fixed_shift = (
            node.op in _SHIFTS and bindings[node.args[1]] is Binding.COMPILE
        )
        tiers.append(
            CostTier.FREE if folds or fixed_shift else signature(node.op).cost
        )
    return tuple(tiers)
