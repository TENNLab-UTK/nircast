"""`AvgPool2d`'s round-to-nearest, ties-away-from-zero division as an expression.

`lower.py`, `emit.py`, `interp.py` and `resources.py` all use the one cached
`PrimitiveDef` from here, so the RTL, the plan model and the cost model agree. It is a
separate module to avoid an import cycle between `lower.py` and `resources.py`.
"""

from __future__ import annotations

from functools import cache

from nirx.primitives.expr import Builder, InputDecl, OutputDecl, Phases, PrimitiveDef
from nirx.primitives.types import DType

__all__ = ["avg_pool_div_ast", "round_div_by_k"]

#: Extra precision bits beyond the width of `2K` for the reciprocal fallback in
#: `round_div_by_k`; generous enough to be exact for any numerator up to `2**62`, the
#: `--max-width` ceiling.
_RECIPROCAL_GUARD = 66


def round_div_by_k(b: Builder, sum_id: int, k: int) -> int:
    """Record ``sign(S) * ((2|S| + K) // (2K))`` and return its node id.

    This is the Python target's `AvgPool2dStage` rounding. ``K`` is a compile-time
    kernel element count. When ``2K`` is a power of two the divide is an exact `shr`;
    otherwise it is a reciprocal multiply and shift with `_RECIPROCAL_GUARD` extra
    bits, exact for any in-range numerator (property-tested in
    `tests/test_verilog_lower.py`).
    """
    d = 2 * k
    is_neg = b.op("lt", sum_id, b.const(0))
    abs_s = b.op("abs", sum_id)
    doubled = b.op("mul", abs_s, b.const(2))
    numerator = b.op("add", doubled, b.const(k))
    if d & (d - 1) == 0:
        shift = d.bit_length() - 1
        quotient = b.op("shr", numerator, b.const(shift))
    else:
        precision = _RECIPROCAL_GUARD + d.bit_length()
        multiplier = ((1 << precision) + d // 2) // d
        product = b.op("mul", numerator, b.const(multiplier))
        quotient = b.op("shr", product, b.const(precision))
    return b.op("select", is_neg, b.op("neg", quotient), quotient)


@cache
def avg_pool_div_ast(kernel_area: int) -> PrimitiveDef:
    """The average-pool division as a one-input `PrimitiveDef`, cached per kernel area.

    A `ConvWeightMemory` stores only `kernel_area`, so the RTL, the plan model and the
    cost model each rebuild the division from it and must get the same AST.
    """
    b = Builder()
    total = b.input("sum", DType.INT)
    result = round_div_by_k(b, total, kernel_area)
    return PrimitiveDef(
        name="_avg_pool_div",
        kind="non_spiking",
        state=(),
        params=(),
        inputs=(InputDecl("sum", DType.INT),),
        outputs=(OutputDecl("out", DType.INT),),
        values=tuple(b.nodes),
        phases=Phases(pre_fire=tuple(range(len(b.nodes)))),
        state_next={},
        output_values={"out": result},
        fired=None,
    )
