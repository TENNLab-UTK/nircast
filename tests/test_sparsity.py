"""Event vs continuous output ports (`analysis/sparsity.py`).

Tests `classify_ports` on primitives shaped for each branch: an event port, a continuous
port, a non-spiking primitive (trivially continuous), and the fallback when the probe
itself fails.

Fixtures are loaded from source text (`tests.conftest.load_primitive`) because the DSL
typing stubs reject a float-literal ternary such as
``self.output = 2.0 if self.fired else 0.0`` in statically checked source.
"""

from __future__ import annotations

from pathlib import Path

from nircast.analysis.sparsity import Sparsity, classify_ports
from tests.conftest import load_primitive


def test_an_output_gated_by_fired_is_event(tmp_path: Path) -> None:
    """``self.output`` is ``f(v) if fired else 0``: nothing transmits on a non-fire
    timestep."""
    ast = load_primitive(
        """
class EventOutput(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    thresh = nirx.Param()

    def step(self) -> None:
        self.fired = self.v > self.thresh
        self.output = 2.0 if self.fired else 0.0
        self.v = 0.0 if self.fired else self.v + 1.0
""",
        tmp_path,
    )
    result = classify_ports(ast)
    assert result["output"] is Sparsity.EVENT


def test_an_unconditional_output_is_continuous(tmp_path: Path) -> None:
    """``self.output`` mirrors ``v`` unconditionally, so it transmits every timestep."""
    ast = load_primitive(
        """
class ContinuousOutput(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    thresh = nirx.Param()

    def step(self) -> None:
        self.fired = self.v > self.thresh
        self.output = self.v
        self.v = 0.0 if self.fired else self.v + 1.0
""",
        tmp_path,
    )
    result = classify_ports(ast)
    assert result["output"] is Sparsity.CONTINUOUS


def test_a_bool_output_gated_by_fired_is_event(tmp_path: Path) -> None:
    """``False`` is the "identically zero" value for a bool-dtype output
    (``False == 0``)."""
    ast = load_primitive(
        """
class BoolEventOutput(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    thresh = nirx.Param()

    def step(self) -> None:
        self.fired = self.v > self.thresh
        self.output = self.fired
        self.v = 0.0 if self.fired else self.v + 1.0
""",
        tmp_path,
    )
    result = classify_ports(ast)
    assert result["output"] is Sparsity.EVENT


def test_a_non_spiking_primitive_is_always_continuous(tmp_path: Path) -> None:
    """With no ``fired``, the probe has nothing to force."""
    ast = load_primitive(
        """
class NonSpikingWithOutput(nirx.NonSpikingPrimitive):
    v = nirx.State(init=0.0)

    def step(self) -> None:
        self.v = self.v + 1.0
        self.output = self.v
""",
        tmp_path,
    )
    assert ast.fired is None
    result = classify_ports(ast)
    assert result["output"] is Sparsity.CONTINUOUS


def test_two_output_ports_are_classified_independently(tmp_path: Path) -> None:
    ast = load_primitive(
        """
class TwoPorts(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    thresh = nirx.Param()
    other = nirx.OutputPort()

    def step(self) -> None:
        self.fired = self.v > self.thresh
        self.output = 1.0 if self.fired else 0.0
        self.other = self.v
        self.v = 0.0 if self.fired else self.v + 1.0
""",
        tmp_path,
    )
    result = classify_ports(ast)
    assert result["output"] is Sparsity.EVENT
    assert result["other"] is Sparsity.CONTINUOUS


def test_a_fold_failure_caused_only_by_the_probe_falls_back_to_continuous(
    tmp_path: Path,
) -> None:
    """``divisor`` is a runtime ``select`` under a normal fold, so ``1 // divisor``
    never fails a compile. The classifier's probe forces ``fired`` to a literal, which
    turns the division into ``1 // 0`` and makes `fold` raise. The classifier must catch
    that rather than report a compiler error caused by its own probe."""
    ast = load_primitive(
        """
class ProbeTriggeredPoison(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    thresh = nirx.Param()

    def step(self) -> None:
        self.fired = self.v > self.thresh
        divisor = 1 if self.fired else 0
        self.output = self.v if self.fired else 1 // divisor
        self.v = 0.0 if self.fired else self.v + 1.0
""",
        tmp_path,
    )
    result = classify_ports(ast)
    assert result["output"] is Sparsity.CONTINUOUS
