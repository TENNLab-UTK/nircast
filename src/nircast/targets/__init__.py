"""Compilation targets: turn a `PopulationGraph` into an artifact.

`base.py` declares the six pieces of a target: capability descriptor, lowering pass,
`Plan` type, emitter, cost model and calibration.
"""

from nircast.targets.base import (
    Capabilities,
    Option,
    Target,
    check_capabilities,
    get_target,
    register_target,
    resolve_options,
    target_names,
)

__all__ = [
    "Capabilities",
    "Option",
    "Target",
    "check_capabilities",
    "get_target",
    "register_target",
    "resolve_options",
    "target_names",
]
