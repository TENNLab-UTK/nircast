"""Dead state is eliminated, not merely reported (`analysis/dce.py`).

The AST-level rule (`eliminate_dead_state`): a state that reads only itself is dropped,
one that feeds an output or `fired` survives, and a name in ``keep`` survives
regardless. Probe resolution (`resolve_probes`): a probe naming a declared state
resolves to it; one naming an output/`fired`/input port is valid but contributes
nothing; one naming nothing is `error[unknown-probe]`. The compiled artifact
(`targets.python.lower`): debug retains everything, release drops what nothing reads and
warns `warning[dead-state]`, and `probes=` keeps the state it names, checked by
compiling and probing at runtime.
"""

from __future__ import annotations

from pathlib import Path

import nir
import nirx
import numpy as np
import pytest
from nirx.primitives.dsl import NonSpikingPrimitive

from nircast.analysis.dce import eliminate_dead_state, resolve_probes
from nircast.diagnostics import NircastError, NircastWarning, collect
from nircast.ir.populations import PopulationGraph
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.python.lower import lower
from tests.conftest import load_primitive
from tests.test_target_python import _compile


def _normalized(builder: nir.NIRGraph) -> PopulationGraph:
    with collect():
        return normalize(import_graph(builder))


# -- the pure AST-level claim -----------------------------------------------------


_SELF_REFERENCING_DEAD = """
class SelfReferencingDead(nirx.NonSpikingPrimitive):
    v = nirx.State(init=1.0)
    w = nirx.State(init=0.0)
    x = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v * 0.9
        self.w = self.w + self.x
        self.output = self.w
"""


def test_a_state_reading_only_itself_is_dead(tmp_path: Path) -> None:
    ast = load_primitive(_SELF_REFERENCING_DEAD, tmp_path)
    assert {decl.name for decl in ast.state} == {"v", "w"}

    reduced, dead = eliminate_dead_state(ast)
    assert dead == frozenset({"v"})
    assert {decl.name for decl in reduced.state} == {"w"}
    assert "v" not in reduced.state_next


def test_keep_rescues_an_otherwise_dead_state(tmp_path: Path) -> None:
    ast = load_primitive(_SELF_REFERENCING_DEAD, tmp_path)
    reduced, dead = eliminate_dead_state(ast, frozenset({"v"}))
    assert dead == frozenset()
    assert reduced is ast


def test_a_state_read_by_another_live_state_is_live(tmp_path: Path) -> None:
    """`a` feeds `b`, `b` feeds the output — neither is dead even though only `b`
    reaches a root directly."""
    ast = load_primitive(
        """
class ChainedState(nirx.NonSpikingPrimitive):
    a = nirx.State(init=1.0)
    b = nirx.State(init=0.0)
    x = nirx.InputPort()

    def step(self) -> None:
        self.a = self.a + self.x
        self.b = self.a * 2.0
        self.output = self.b
""",
        tmp_path,
    )
    reduced, dead = eliminate_dead_state(ast)
    assert dead == frozenset()
    assert {decl.name for decl in reduced.state} == {"a", "b"}


def test_a_state_feeding_only_a_dead_state_is_also_dead(tmp_path: Path) -> None:
    """Transitivity: `a` feeds only `b`, and `b` itself reads only itself."""
    ast = load_primitive(
        """
class DoublyDead(nirx.NonSpikingPrimitive):
    a = nirx.State(init=1.0)
    b = nirx.State(init=0.0)
    w = nirx.State(init=0.0)
    x = nirx.InputPort()

    def step(self) -> None:
        self.a = self.a + 1.0
        self.b = self.a * self.b
        self.w = self.w + self.x
        self.output = self.w
""",
        tmp_path,
    )
    reduced, dead = eliminate_dead_state(ast)
    assert dead == frozenset({"a", "b"})
    assert {decl.name for decl in reduced.state} == {"w"}


def test_a_state_read_by_fired_is_live(tmp_path: Path) -> None:
    ast = load_primitive(
        """
class FiredReadsState(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    thresh = nirx.Param()

    def step(self) -> None:
        self.fired = self.v > self.thresh
        self.output = 1.0 if self.fired else 0.0
        self.v = self.v + 1.0
""",
        tmp_path,
    )
    _, dead = eliminate_dead_state(ast)
    assert dead == frozenset()


def test_nothing_dead_returns_the_same_object(tmp_path: Path) -> None:
    """No re-canonicalization when there is nothing to prune, so an already-live AST
    is not needlessly rebuilt."""
    ast = load_primitive(
        """
class AllLive(nirx.NonSpikingPrimitive):
    v = nirx.State(init=0.0)
    x = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v + self.x
        self.output = self.v
""",
        tmp_path,
    )
    reduced, dead = eliminate_dead_state(ast)
    assert dead == frozenset()
    assert reduced is ast


# -- probe resolution ---------------------------------------------------------------


class _Counter(NonSpikingPrimitive):
    v = nirx.State(init=0.0)
    i = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v + self.i
        self.output = self.v


def _counter_graph() -> PopulationGraph:
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([1])}),
                "n1": _Counter(shape=(1,)),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )
    )


def test_resolve_probes_finds_a_declared_state() -> None:
    graph = _counter_graph()
    asts = {p.id: p.specialized for p in graph.populations}
    pid = graph.populations[0].id
    keep = resolve_probes(graph, ("n1.v",), asts)
    assert keep == {pid: frozenset({"v"})}


def test_resolve_probes_ignores_output_and_bare_node_names() -> None:
    graph = _counter_graph()
    asts = {p.id: p.specialized for p in graph.populations}
    assert resolve_probes(graph, ("n1", "n1.output"), asts) == {}


def test_resolve_probes_rejects_an_unknown_node() -> None:
    graph = _counter_graph()
    asts = {p.id: p.specialized for p in graph.populations}
    with pytest.raises(NircastError, match="unknown-probe"):
        resolve_probes(graph, ("nope.v",), asts)


def test_resolve_probes_rejects_an_unknown_name_on_a_real_node() -> None:
    graph = _counter_graph()
    asts = {p.id: p.specialized for p in graph.populations}
    with pytest.raises(NircastError, match="unknown-probe"):
        resolve_probes(graph, ("n1.nonsense",), asts)


def test_resolve_probes_rejects_fired_on_a_non_spiking_primitive() -> None:
    graph = _counter_graph()
    asts = {p.id: p.specialized for p in graph.populations}
    with pytest.raises(NircastError, match="unknown-probe"):
        resolve_probes(graph, ("n1.fired",), asts)


# -- the compiled artifact ------------------------------------------------------------


class DeadStateCounter(NonSpikingPrimitive):
    """`decay` reads only itself; `v` is the live accumulator."""

    decay = nirx.State(init=1.0)
    v = nirx.State(init=0.0)
    i = nirx.InputPort()

    def step(self) -> None:
        self.decay = self.decay * 0.9
        self.v = self.v + self.i
        self.output = self.v


def _dead_state_graph() -> PopulationGraph:
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([1])}),
                "n1": DeadStateCounter(shape=(1,)),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )
    )


def test_debug_mode_retains_dead_state() -> None:
    config = CompileConfig(mode="debug", use_calibration=False)
    plan = lower(_dead_state_graph(), config)
    assert {decl.name for decl in plan.populations[0].ast.state} == {"decay", "v"}


def test_release_mode_eliminates_dead_state_and_warns() -> None:
    with pytest.warns(NircastWarning, match="dead-state"):
        plan = lower(
            _dead_state_graph(), CompileConfig(mode="release", use_calibration=False)
        )
    assert {decl.name for decl in plan.populations[0].ast.state} == {"v"}


def test_probes_rescues_the_named_state_in_release_mode() -> None:
    plan = lower(
        _dead_state_graph(),
        CompileConfig(mode="release", probes=("n1.decay",), use_calibration=False),
    )
    assert {decl.name for decl in plan.populations[0].ast.state} == {"decay", "v"}


def test_a_probed_state_actually_probes_at_runtime(tmp_path: Path) -> None:
    """A state named in ``probes=`` survives DCE in a release build and can be read
    back.
    """
    sim = _compile(
        _dead_state_graph(), tmp_path, mode="release", probes=("n1.decay",),
    )
    sim.reset()
    out = sim.step({"input": [2.0]}, probe=["n1.decay"])
    np.testing.assert_allclose(out["n1.decay"], [[0.9]])


def test_an_unprobed_eliminated_state_cannot_be_probed_at_runtime(
    tmp_path: Path,
) -> None:
    with pytest.warns(NircastWarning, match="dead-state"):
        sim = _compile(_dead_state_graph(), tmp_path, mode="release")
    sim.reset()
    with pytest.raises(ValueError, match="unknown-probe"):
        sim.step({"input": [2.0]}, probe=["n1.decay"])
