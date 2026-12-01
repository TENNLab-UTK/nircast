"""Native-integer domain detection.

A primitive qualifies when every `State`, `Param` and `InputPort` is declared
`int`/`bool` and every op in its DAG is integer-closed (`OpSig.integer_closed`). Only
declarations are read, never bound values, so one primitive types the same way in
every graph.

The op check alone suffices without inspecting literal types: a `float` literal is a
`const` leaf (always integer-closed), but it can reach an `int` value only through
`floor()`/`ceil()`, which are not integer-closed. A real literal that never crosses
back into an `int` value can only feed an output port, whose dtype is inferred and
does not gate detection.
"""

from __future__ import annotations

from nirx.primitives.expr import PrimitiveDef
from nirx.primitives.ops import signature
from nirx.primitives.types import DType

__all__ = ["is_native_integer"]


def is_native_integer(ast: PrimitiveDef) -> bool:
    """Whether `ast` qualifies for the native-integer domain."""
    if any(decl.dtype is DType.REAL for decl in ast.state):
        return False
    if any(decl.dtype is DType.REAL for decl in ast.params):
        return False
    if any(decl.dtype is DType.REAL for decl in ast.inputs):
        return False
    return all(signature(node.op).integer_closed for node in ast.values)
