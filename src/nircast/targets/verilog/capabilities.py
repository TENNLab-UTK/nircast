"""What the Verilog target declares it can build.

The op set is add, subtract, multiply, negate, comparisons, min/max/abs/clamp/select,
shifts, and the single-bit logic ops. It omits ops that are cheap in software but not
in gates: general divide, wide bitwise ops, runtime `floor`/`ceil`. Ops on
compile-time-only operands are folded away before this check, so `exp(-1/tau)` in a
LIF is fine.

This check runs before `arch` is known; `lower()` separately refuses conv/pool shapes
the chosen `arch` cannot build.
"""

from __future__ import annotations

from nircast.targets.base import Capabilities

__all__ = ["VERILOG_CAPABILITIES"]

VERILOG_CAPABILITIES = Capabilities(
    ops=frozenset({
        "add", "sub", "neg", "mul",
        "lt", "le", "gt", "ge", "eq", "ne",
        "select", "shl", "shr", "min", "max", "abs", "clamp",
        "and", "or", "xor", "not",
    }),
    stages=frozenset({
        "MatrixStage", "DelayStage",
        "Conv1dStage", "Conv2dStage", "SumPool2dStage", "AvgPool2dStage",
    }),
    # A barrel shifter is affordable in spatial mode; refusing either bit
    # would be arbitrary.
    shift_by_constant=True,
    shift_by_runtime_amount=True,
    graded_events=True,
    # `uniform()` would need LFSRs, and a stochastic network cannot be checked
    # bit-exactly against the other targets.
    stochastic=False,
    max_delay=None,
    max_fan_in=None,
    # The probe port set is fixed at synthesis. A software target can subset at
    # runtime; this one cannot.
    runtime_probe_subsetting=False,
)
