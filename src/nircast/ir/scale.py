"""The fixed-point scale of an accumulating stage's input, and the shift it needs.

Under generic `fixed<w,f>` a quantized weight is a scale-`f` integer. A real-typed
source (a spike stored as `1 << f`, or a `real` boundary) is at scale `f`, so its
weighted sum is at scale `2f` and needs one truncating `>> f`. An integer-typed source
(a `dtype=int` boundary, a native-integer population) is at scale 1, so its weighted
sum is already at scale `f` and must not be shifted.

Only the first weighted stage of a block takes its scale from the block's source.
Pool and delay stages keep the scale; a matrix or convolution emits the
destination's scale (`f` for generic fixed, 1 for native integer). This module is the
single rule shared by both targets and `analysis/ranges.py`.

A scale-`f` input into a native-integer destination is also shifted: with integer
weights the sum is at scale `f`, and `>> f` returns it exactly to scale 1 (a spike
times an integer weight is a whole number). A block with no weighted stage between
such a source and destination cannot convert and is rejected
(``error[unweighted-scale-f-into-int]``).
"""

from __future__ import annotations

from nircast.diagnostics import NircastError
from nircast.ir.populations import (
    Block,
    Conv1dStage,
    Conv2dStage,
    MatrixStage,
    Stage,
)

_WEIGHTED = (MatrixStage, Conv1dStage, Conv2dStage)


def input_is_scale_f(
    block: Block, stage: Stage, *, src_scale_f: bool, dst_generic_fixed: bool = True
) -> bool:
    """Whether ``stage``'s input sits at scale `f` (as opposed to scale `1`).

    ``src_scale_f`` is whether the block's source port is generic-fixed REAL. A
    weighted stage before ``stage`` in the block has already produced the destination's
    scale: `f` for a generic-fixed destination, `1` for a native-integer one.
    """
    for earlier in block.stages:
        if earlier is stage:
            return src_scale_f
        if isinstance(earlier, _WEIGHTED):
            return dst_generic_fixed
    return src_scale_f  # pragma: no cover - ``stage`` is always one of the block's


def accumulate_shift(
    block: Block,
    stage: Stage,
    *,
    frac_bits: int,
    src_scale_f: bool,
    dst_generic_fixed: bool,
) -> int:
    """The truncating shift after ``stage``'s dot product: ``frac_bits`` if its input
    is at scale `f`, else 0.

    For either destination kind one `>> f` lands on the destination's scale: `2f` to
    `f` with scale-`f` weights, `f` to 1 with integer weights."""
    scale_f = input_is_scale_f(
        block, stage, src_scale_f=src_scale_f, dst_generic_fixed=dst_generic_fixed
    )
    return frac_bits if scale_f else 0


def check_unweighted_scale_f_into_int(
    block: Block, *, frac_bits: int, src_scale_f: bool, dst_generic_fixed: bool,
    dst_is_population: bool,
) -> None:
    """Reject a scale-`f` source reaching a native-integer port with no weighted stage.

    With no accumulator to shift, the value would arrive `2**f` times too large."""
    if not (frac_bits and src_scale_f and not dst_generic_fixed and dst_is_population):
        return
    if any(isinstance(stage, _WEIGHTED) for stage in block.stages):
        return
    raise NircastError(
        "unweighted-scale-f-into-int",
        f"block {block.src}:{block.src_port} -> {block.dst}:{block.dst_port} carries a "
        f"generic fixed<w,{frac_bits}> real value (stored times 2**{frac_bits}) into a "
        f"native-integer port with no weighted stage to rescale it, so it would "
        f"arrive 2**{frac_bits} times too large. Put a weighted stage on the edge (an "
        f"explicit nir.Linear, e.g. the identity: its accumulate is shifted back to "
        f"scale 1, exactly for a spike), or declare the destination's port real.",
    )
