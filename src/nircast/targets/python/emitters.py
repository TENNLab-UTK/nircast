"""The Python target's op emitter table: one entry per op, keyed by core registry name.

`Capabilities.ops` is derived from this table, and `_check_table` asserts at import that
it covers the registry exactly, so a forgotten emitter fails loudly.

Each entry's ``form`` says how the call becomes allocation-free numpy:

``ufunc``
    ``np.<numpy>(*args, out=result)``. Most ops. The type rules make an ``int`` result
    imply ``int`` operands, so no operand needs a narrowing cast.

``clip``
    ``np.clip(value, low, high, out=result)``. numpy applies ``maximum`` then
    ``minimum``, the same order as `ops._clamp`, so an empty interval yields ``high``.

``select``
    Two masked copies instead of ``np.where``, which allocates. Each element is written
    once, and an arm is overwritten only where its value is no longer needed, so the
    result buffer may alias an arm (as in ``self.v = v_reset if self.fired else
    self.v`` written in place).

``real_to_int``
    ``floor``/``ceil`` are the only real-to-int ops, and numpy returns a float.
    ``out=`` refuses the cast to the ``int64`` result, so the value goes through a float
    scratch and is copied unsafely. This is exact because the value is integral.

``sigmoid``
    No numpy ufunc exists, and ``1/(1+exp(-x))`` overflows at ordinary membrane
    potentials. ``exp(-logaddexp(0, -x))`` is stable over the whole range and needs no
    scratch.
"""

from __future__ import annotations

from dataclasses import dataclass

from nirx.primitives.ops import LEAVES, OPS

__all__ = ["EMITTERS", "SCRATCH_FORMS", "Emitter"]


@dataclass(frozen=True, slots=True)
class Emitter:
    """How one op becomes numpy. ``numpy`` is the function name, sans ``np.``."""

    numpy: str
    form: str = "ufunc"
    #: The readable spelling put in an annotation comment above each line.
    infix: str | None = None


#: Forms needing a scratch buffer beyond the value's own, and that buffer's dtype.
SCRATCH_FORMS = {"select": "bool", "real_to_int": "float64"}


EMITTERS: dict[str, Emitter] = {
    # Arithmetic
    "add": Emitter("add", infix="+"),
    "sub": Emitter("subtract", infix="-"),
    "mul": Emitter("multiply", infix="*"),
    "neg": Emitter("negative"),
    "min": Emitter("minimum"),
    "max": Emitter("maximum"),
    "abs": Emitter("abs"),
    "clamp": Emitter("clip", form="clip"),
    # Real-valued
    "div": Emitter("divide", infix="/"),
    "exp": Emitter("exp"),
    "log": Emitter("log"),
    "tanh": Emitter("tanh"),
    "sigmoid": Emitter("logaddexp", form="sigmoid"),
    # Integer-only. numpy's `floor_divide` and `mod` floor, as NIRX specifies, and
    # `right_shift` on signed integers is arithmetic, so `v >> 1` and `v // 2` agree
    # as in the reference.
    "floordiv": Emitter("floor_divide", infix="//"),
    "mod": Emitter("mod", infix="%"),
    "shl": Emitter("left_shift", infix="<<"),
    "shr": Emitter("right_shift", infix=">>"),
    "bitand": Emitter("bitwise_and", infix="&"),
    "bitor": Emitter("bitwise_or", infix="|"),
    "bitxor": Emitter("bitwise_xor", infix="^"),
    "bitnot": Emitter("invert"),
    # Boolean. These do not short-circuit, so the ufunc form is correct.
    "and": Emitter("logical_and"),
    "or": Emitter("logical_or"),
    "xor": Emitter("logical_xor"),
    "not": Emitter("logical_not"),
    # Comparison
    "lt": Emitter("less", infix="<"),
    "le": Emitter("less_equal", infix="<="),
    "gt": Emitter("greater", infix=">"),
    "ge": Emitter("greater_equal", infix=">="),
    "eq": Emitter("equal", infix="=="),
    "ne": Emitter("not_equal", infix="!="),
    # The only real-to-int ops.
    "floor": Emitter("floor", form="real_to_int"),
    "ceil": Emitter("ceil", form="real_to_int"),
    # Predication
    "select": Emitter("copyto", form="select"),
}


def _check_table() -> None:
    """Every non-leaf op has an emitter, and no emitter names an unknown op.

    Runs at import so a missing emitter fails before codegen.
    """
    expected = set(OPS) - set(LEAVES)
    missing = sorted(expected - set(EMITTERS))
    extra = sorted(set(EMITTERS) - expected)
    if missing or extra:  # pragma: no cover - a registry edit is what trips this
        raise RuntimeError(
            f"python emitter table is out of step with the op registry: "
            f"missing={missing} extra={extra}"
        )


_check_table()
