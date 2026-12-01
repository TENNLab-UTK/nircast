"""What the Python target declares it can build.

The op set is derived from the emitter table, which is itself the declaration:
`emitters._check_table` asserts at import that it covers the core registry exactly.
"""

from __future__ import annotations

from nircast.targets.base import Capabilities
from nircast.targets.python.emitters import EMITTERS

__all__ = ["PYTHON_CAPABILITIES"]

PYTHON_CAPABILITIES = Capabilities(
    ops=frozenset(EMITTERS),
    # Conv and pooling stages use im2col+GEMM and per-tap accumulation kernels. A
    # population fed by one is always built in array mode, since no scalar codegen
    # exists for them.
    stages=frozenset(
        {"MatrixStage", "DelayStage", "Conv1dStage", "Conv2dStage",
         "SumPool2dStage", "AvgPool2dStage"}
    ),
    # Python has a barrel shifter, so both bits are true. NIRX allows a runtime shift
    # amount, and a target with a fixed shifter supports only the constant case.
    shift_by_constant=True,
    shift_by_runtime_amount=True,
    graded_events=True,
    stochastic=True,
    max_delay=None,
    max_fan_in=None,
    # Runtime probe subsetting with no count or width cap. A hardware target whose
    # capture width is fixed at synthesis cannot offer this.
    runtime_probe_subsetting=True,
)
