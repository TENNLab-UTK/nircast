"""The scalar op table: one infix Python expression per op, over values held in locals.

The counterpart of the array table in `emitters.py`; both are checked against the core
registry. The expressions match those in `primitives/ops.py`, so where scalar and
array mode differ, scalar agrees with the reference:

- A transcendental that survives folding matches the reference bit-for-bit, since both
  call `math.exp`; `np.exp` may differ by 1 ulp.
- `select` is a branch, ``a if c else b``, so the untaken arm is not evaluated.
- Division by zero and `exp` overflow raise, as in the reference, instead of yielding
  ``inf``/``nan``.
"""

from __future__ import annotations

from dataclasses import dataclass

from nirx.primitives.ops import LEAVES, OPS

__all__ = ["SCALAR_EMITTERS", "SCALAR_HELPERS", "ScalarEmitter"]


@dataclass(frozen=True, slots=True)
class ScalarEmitter:
    """One op as a Python expression template over ``{0}``, ``{1}``, ``{2}``.

    ``uses`` names a helper the generated module must define. Only `sigmoid` needs one,
    because its stable form branches on the sign.
    """

    template: str
    uses: str | None = None


#: Helper definitions added to the artifact when a scalar population needs them. Every
#: other op is an expression, avoiding the ~50 ns cost of a call.
SCALAR_HELPERS: dict[str, str] = {
    "sigmoid": (
        "def _sigmoid(x):\n"
        '    """Branch on the sign so the exponent is never positive.\n'
        "\n"
        "    Identical to `primitives.ops._sigmoid`; the naive form\n"
        '    overflows at potentials that occur routinely."""\n'
        "    if x >= 0.0:\n"
        "        return 1.0 / (1.0 + _math.exp(-x))\n"
        "    positive = _math.exp(x)\n"
        "    return positive / (1.0 + positive)\n"
    ),
}


SCALAR_EMITTERS: dict[str, ScalarEmitter] = {
    # Arithmetic
    "add": ScalarEmitter("({0} + {1})"),
    "sub": ScalarEmitter("({0} - {1})"),
    "mul": ScalarEmitter("({0} * {1})"),
    "neg": ScalarEmitter("(-{0})"),
    "min": ScalarEmitter("min({0}, {1})"),
    "max": ScalarEmitter("max({0}, {1})"),
    "abs": ScalarEmitter("abs({0})"),
    # `low > high` is an empty interval and `high` wins, matching `ops._clamp`.
    "clamp": ScalarEmitter("min(max({0}, {1}), {2})"),
    # Real-valued
    "div": ScalarEmitter("({0} / {1})"),
    "exp": ScalarEmitter("_math.exp({0})"),
    "log": ScalarEmitter("_math.log({0})"),
    "tanh": ScalarEmitter("_math.tanh({0})"),
    "sigmoid": ScalarEmitter("_sigmoid({0})", uses="sigmoid"),
    # Integer-only. Python's `//`, `%` and `>>` floor, as NIRX specifies and as numpy's
    # `floor_divide`/`mod`/`right_shift` do, so both strategies agree on negative
    # operands.
    "floordiv": ScalarEmitter("({0} // {1})"),
    "mod": ScalarEmitter("({0} % {1})"),
    # A multiply by a power of two, as in `ops._shl`, so the result is an exact int.
    "shl": ScalarEmitter("({0} * (1 << {1}))"),
    "shr": ScalarEmitter("({0} >> {1})"),
    "bitand": ScalarEmitter("({0} & {1})"),
    "bitor": ScalarEmitter("({0} | {1})"),
    "bitxor": ScalarEmitter("({0} ^ {1})"),
    "bitnot": ScalarEmitter("(~{0})"),
    # Boolean. Both operands are already computed, so short-circuiting does not apply.
    # `&`/`|`/`^` keep the result a bool.
    "and": ScalarEmitter("({0} & {1})"),
    "or": ScalarEmitter("({0} | {1})"),
    "xor": ScalarEmitter("({0} ^ {1})"),
    "not": ScalarEmitter("(not {0})"),
    # Comparison
    "lt": ScalarEmitter("({0} < {1})"),
    "le": ScalarEmitter("({0} <= {1})"),
    "gt": ScalarEmitter("({0} > {1})"),
    "ge": ScalarEmitter("({0} >= {1})"),
    "eq": ScalarEmitter("({0} == {1})"),
    "ne": ScalarEmitter("({0} != {1})"),
    # The only real-to-int ops. Python returns an int, so no cast is needed.
    "floor": ScalarEmitter("_math.floor({0})"),
    "ceil": ScalarEmitter("_math.ceil({0})"),
    # Predication, as a branch.
    "select": ScalarEmitter("({1} if {0} else {2})"),
}


def _check_table() -> None:
    """Every non-leaf op has a scalar emitter, and no emitter names an unknown op."""
    expected = set(OPS) - set(LEAVES)
    missing = sorted(expected - set(SCALAR_EMITTERS))
    extra = sorted(set(SCALAR_EMITTERS) - expected)
    if missing or extra:  # pragma: no cover - a registry edit is what trips this
        raise RuntimeError(
            f"python scalar emitter table is out of step with the op registry: "
            f"missing={missing} extra={extra}"
        )
    unknown = sorted(
        {e.uses for e in SCALAR_EMITTERS.values() if e.uses} - set(SCALAR_HELPERS)
    )
    if unknown:  # pragma: no cover
        raise RuntimeError(f"scalar emitters name undefined helpers: {unknown}")


_check_table()
