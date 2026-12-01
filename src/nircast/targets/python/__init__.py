"""The Python target: a `PopulationGraph` compiled to numpy-only generated source.

The target's compile-time knobs (`max_statements`, `rng_chunk`, ...) live on
`CompileConfig`, so its declared option schema is empty.
"""

from pathlib import Path

from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig, Option, register_target
from nircast.targets.python.capabilities import PYTHON_CAPABILITIES
from nircast.targets.python.costs import Costs, load_costs
from nircast.targets.python.costs import calibrate as calibrate_costs
from nircast.targets.python.emit import emit_artifact, render
from nircast.targets.python.emitters import EMITTERS
from nircast.targets.python.lower import lower
from nircast.targets.python.plan import PythonPlan
from nircast.targets.python.runner import make_runner

__all__ = [
    "EMITTERS",
    "PYTHON_CAPABILITIES",
    "Costs",
    "PythonPlan",
    "PythonTarget",
    "emit_artifact",
    "lower",
    "render",
]


class PythonTarget:
    """The registry entry for the Python target."""

    name = "python"
    capabilities = PYTHON_CAPABILITIES
    #: Declared options: none (see the module docstring).
    options: tuple[Option, ...] = ()
    #: The cost model: the analytic estimator plus this machine's constants. An object
    #: rather than a function so `nircast explain` can report which constants a build
    #: used.
    cost_model: object | None = staticmethod(load_costs)

    def lower(
        self, graph: object, config: object, *, source: Path | None = None
    ) -> object:
        assert isinstance(graph, PopulationGraph)
        assert isinstance(config, CompileConfig)
        return lower(graph, config, source=source)

    def emit(self, plan: object, out_dir: Path) -> Path:
        assert isinstance(plan, PythonPlan)
        return emit_artifact(plan, out_dir)

    def calibrate(self) -> None:
        """Kernel microbenchmarks, measured once and cached per machine."""
        calibrate_costs()

    #: Factory used by `nircast.record` and `nircast.verify`.
    runner: object | None = staticmethod(make_runner)


register_target(PythonTarget())
