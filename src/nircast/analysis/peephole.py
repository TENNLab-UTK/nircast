"""Algebraic identities and integer strength reduction, applied during target lowering.

Runs on a population's folded ``specialized`` AST and never on a stored definition.
Folding evaluates fully known call sites; this pass rewrites partly known ones.

Every rewrite is guarded on the result type. The AST has no cast op, so replacing a
real-typed ``div(x, 1)`` with an int-typed ``x`` would change a value's dtype.

Strength reduction (``x * 0 -> 0``, ``x * 2**k -> x << k``, and the two-shift form)
fires only on an int-typed ``mul``. Under `PROMOTE` that means every operand is
`int`/`bool`, where arithmetic is exact in every domain and the reference `shl` is
``int(value) * (1 << k)``, so the rewrite is domain-independent. Real-typed
multiplies by a quantized constant are reduced by the Verilog target itself
(`targets/verilog/emit.py::_const_real_mul`).

Not done here: ``0 - x -> neg(x)`` (no cost win, and it differs on signed zero) and
reassociation (changes float results and fixed-point overflow points).
"""

from __future__ import annotations

from collections.abc import Callable

from nirx.primitives.expr import (
    Builder,
    ExprNode,
    Literal,
    Phases,
    PrimitiveDef,
    prune,
)
from nirx.primitives.types import DType

from nircast.diagnostics import Span

__all__ = ["peephole"]

#: The unit of each commutative op, matched on either operand.
_COMMUTATIVE_UNITS: dict[str, Literal] = {
    "add": 0,
    "mul": 1,
    "and": True,
    "or": False,
}

#: The unit of each non-commutative op, matched on the **right** operand only.
_RIGHT_UNITS: dict[str, Literal] = {
    "sub": 0,
    "div": 1,
    "shl": 0,
    "shr": 0,
}

#: Ops that are their own inverse, so a doubled application cancels.
_INVOLUTIONS = frozenset({"neg", "not"})

#: Ops that are idempotent when both operands are the same value.
_IDEMPOTENT = frozenset({"min", "max"})


def _literal(builder: Builder, value_id: int) -> Literal | None:
    node = builder.node(value_id)
    return node.value if node.op == "const" else None


def _is_unit(value: Literal | None, unit: Literal) -> bool:
    """Whether ``value`` is the unit, without letting ``None`` compare equal to 0.

    ``False == 0`` is allowed: ``x + False`` is ``x``, and the type guard rejects the
    case where it would change the result type.
    """
    return value is not None and value == unit


def _collapse(builder: Builder, node: ExprNode, args: tuple[int, ...]) -> int | None:
    """The operand this call site collapses to, or `None` if nothing applies.

    ``args`` are ids in the new table, already rewritten, so one bottom-up pass reaches
    a fixpoint: ``mul(add(x, 0), 1)`` sees ``x`` on the outer call.
    """
    unit = _COMMUTATIVE_UNITS.get(node.op)
    if unit is not None and len(args) == 2:
        for position, other in ((0, 1), (1, 0)):
            if _is_unit(_literal(builder, args[position]), unit):
                return args[other]

    unit = _RIGHT_UNITS.get(node.op)
    if unit is not None and len(args) == 2:  # noqa: SIM102 - the guard reads as one rule
        if _is_unit(_literal(builder, args[1]), unit):
            return args[0]

    if node.op in _IDEMPOTENT and len(args) == 2 and args[0] == args[1]:
        return args[0]

    if node.op == "select" and len(args) == 3 and args[1] == args[2]:
        return args[1]

    if node.op in _INVOLUTIONS and len(args) == 1:
        inner = builder.node(args[0])
        if inner.op == node.op:
            return inner.args[0]

    return None


def _strength_reduce(
    builder: Builder,
    node: ExprNode,
    args: tuple[int, ...],
    span: Span | None,
    record: Callable[[int, str], int],
    phase: str,
) -> int | None:
    """Rewrite an int-typed multiply by a literal into shifts.

    ``x * 0 -> 0``, ``x * 2**k -> x << k``, and ``x * (2**a - 2**b) -> (x << a) -
    (x << b)``. The unit case ``x * 1`` is handled earlier by `_collapse`.

    The two-shift form covers a leak coefficient ``1 - 2**-k`` at ``frac_bits``
    fractional bits, which is ``2**frac_bits - 2**(frac_bits-k)``. A positive ``c`` is
    ``2**a - 2**b`` (``a > b >= 0``) when ``c + (c & -c)`` is a power of two; powers of
    two are taken by the single-shift case first.

    New nodes with no ``old_id`` (shift-amount consts, inner shifts) are registered
    with ``record`` here, since the main loop records only the returned node.
    """
    if node.op != "mul" or node.type is not DType.INT or len(args) != 2:
        return None
    for position, other in ((0, 1), (1, 0)):
        literal = _literal(builder, args[position])
        if not isinstance(literal, int):  # excludes float; bool is an int subtype
            continue
        if literal == 0:
            return record(builder.const(0, span), phase)
        if literal > 0 and literal & (literal - 1) == 0:
            shift = literal.bit_length() - 1
            amount = record(builder.const(shift, span), phase)
            return builder.op("shl", args[other], amount, span=span)
        if literal > 0:
            low = literal & -literal
            shifted = literal + low
            if shifted & (shifted - 1) == 0:
                a = shifted.bit_length() - 1
                b = low.bit_length() - 1
                amount_a = record(builder.const(a, span), phase)
                amount_b = record(builder.const(b, span), phase)
                high_term = record(
                    builder.op("shl", args[other], amount_a, span=span), phase
                )
                low_term = record(
                    builder.op("shl", args[other], amount_b, span=span), phase
                )
                return builder.op("sub", high_term, low_term, span=span)
    return None


def peephole(ast: PrimitiveDef) -> PrimitiveDef:
    """Apply the domain-independent identities, returning a new canonical AST.

    Idempotent and semantics-preserving in every domain. Declarations are carried
    through unchanged, so a parameter made unreachable still appears in the cost
    report.
    """
    builder = Builder()
    mapping: dict[int, int] = {}
    phase_of: dict[int, str] = {}

    def record(new_id: int, phase: str) -> int:
        # First definition wins, so a shared node gets its earliest phase (same rule
        # as `fold`; moving a pure value earlier is always legal).
        phase_of.setdefault(new_id, phase)
        return new_id

    for old_id, node in enumerate(ast.values):
        phase = ast.phases.of(old_id)
        span = ast.spans.get(old_id)
        name = node.name or ""

        if node.op == "const":
            if node.value is None:  # pragma: no cover - lowering guarantees it
                raise ValueError("const node carries no value")
            new_id = builder.const(node.value, span)
        elif node.op == "param":
            new_id = builder.param(name, node.type, span)
        elif node.op == "state_in":
            new_id = builder.state_in(name, node.type, span)
        elif node.op == "input":
            new_id = builder.input(name, node.type, span)
        elif node.op == "rng":
            new_id = builder.rng(span)
        else:
            args = tuple(mapping[arg] for arg in node.args)
            collapsed = _collapse(builder, node, args)
            # Refuse a collapse that would change the result type; there is no cast op.
            if collapsed is not None and builder.type_of(collapsed) is node.type:
                new_id = collapsed
            else:
                reduced = _strength_reduce(builder, node, args, span, record, phase)
                new_id = (
                    reduced if reduced is not None
                    else builder.op(node.op, *args, span=span)
                )

        mapping[old_id] = record(new_id, phase)

    rewritten = PrimitiveDef(
        name=ast.name,
        kind=ast.kind,
        state=ast.state,
        params=ast.params,
        inputs=ast.inputs,
        outputs=ast.outputs,
        values=tuple(builder.nodes),
        phases=Phases(
            pre_fire=tuple(sorted(i for i, p in phase_of.items() if p == "pre_fire")),
            fire=tuple(sorted(i for i, p in phase_of.items() if p == "fire")),
            post_fire=tuple(sorted(i for i, p in phase_of.items() if p == "post_fire")),
        ),
        state_next={name: mapping[i] for name, i in ast.state_next.items()},
        output_values={name: mapping[i] for name, i in ast.output_values.items()},
        fired=None if ast.fired is None else mapping[ast.fired],
        schema=ast.schema,
        spans=dict(builder.spans),
    )
    # Pruning orphaned nodes makes the result canonical and the pass idempotent.
    return prune(rewritten)
