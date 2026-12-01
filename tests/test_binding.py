"""Binding-time classification and the per-call-site cost rule."""

from __future__ import annotations

from pathlib import Path

from nirx.library import IntegerLIF
from nirx.primitives.dsl import Primitive
from nirx.primitives.ops import CostTier

from nircast.analysis import Binding, classify, cost_of
from tests.conftest import load_primitive
from tests.corpus.primitives import BarrelLIF, GatedLIF


def test_every_value_is_classified(corpus_primitive: type[Primitive]) -> None:
    ast = corpus_primitive.primitive
    assert len(classify(ast)) == len(ast.values)
    assert len(cost_of(ast)) == len(ast.values)


def test_leaf_kind_decides_binding_time(corpus_primitive: type[Primitive]) -> None:
    ast = corpus_primitive.primitive
    bindings = classify(ast)
    for value_id, node in enumerate(ast.values):
        if node.op in {"const", "param"}:
            assert bindings[value_id] is Binding.COMPILE
        elif node.op in {"state_in", "input", "rng"}:
            assert bindings[value_id] is Binding.RUNTIME


def test_an_op_is_compile_time_exactly_when_its_operands_are(
    corpus_primitive: type[Primitive],
) -> None:
    ast = corpus_primitive.primitive
    bindings = classify(ast)
    for value_id, node in enumerate(ast.values):
        if not node.args:
            continue
        operands_known = all(bindings[arg] is Binding.COMPILE for arg in node.args)
        assert (bindings[value_id] is Binding.COMPILE) is operands_known


def test_exp_of_a_parameter_is_free() -> None:
    """Folding a parameter-only `exp` leaves no runtime exponential.

    Uses `GatedLIF` because `nirx.alif` uses forward-Euler decay and has no `exp`.
    """
    ast = GatedLIF.primitive
    tiers = cost_of(ast)
    exponentials = [i for i, node in enumerate(ast.values) if node.op == "exp"]
    assert exponentials, "GatedLIF is supposed to contain exp(-1/tau)"
    assert all(tiers[i] is CostTier.FREE for i in exponentials)


def test_exp_of_a_state_variable_is_expensive(tmp_path: Path) -> None:
    ast = load_primitive(
        """
class Escape(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    tau = nirx.Param()
    i = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.exp(-1 / self.tau) * self.v + self.i
        self.fired = nirx.exp(self.v) >= 2.0
""",
        tmp_path,
    )
    tiers = cost_of(ast)
    bindings = classify(ast)
    exponentials = [i for i, node in enumerate(ast.values) if node.op == "exp"]
    assert len(exponentials) == 2
    # Same operator and syntax, ~100x the area; only binding time differs.
    assert {tiers[i] for i in exponentials} == {CostTier.FREE, CostTier.EXPENSIVE}
    runtime = next(i for i in exponentials if bindings[i] is Binding.RUNTIME)
    assert tiers[runtime] is CostTier.EXPENSIVE


def test_a_shift_by_a_parameter_is_a_wire() -> None:
    ast = IntegerLIF.primitive
    tiers = cost_of(ast)
    shifts = [i for i, node in enumerate(ast.values) if node.op == "shr"]
    assert shifts, "IntegerLIF is supposed to shift"
    assert all(tiers[i] is CostTier.FREE for i in shifts)


def test_a_shift_by_a_runtime_amount_is_a_barrel_shifter() -> None:
    """A shift by a runtime amount sets both capability bits."""
    ast = BarrelLIF.primitive
    tiers = cost_of(ast)
    bindings = classify(ast)
    shifts = [i for i, node in enumerate(ast.values) if node.op == "shr"]
    by_constant = [
        i for i in shifts if bindings[ast.values[i].args[1]] is Binding.COMPILE
    ]
    by_runtime = [
        i for i in shifts if bindings[ast.values[i].args[1]] is Binding.RUNTIME
    ]
    assert by_constant and by_runtime
    assert all(tiers[i] is CostTier.FREE for i in by_constant)
    assert all(tiers[i] is CostTier.CHEAP for i in by_runtime)


def test_state_is_runtime_despite_having_an_init(
    corpus_primitive: type[Primitive],
) -> None:
    """`init` is the value at t = 0, not a compile-time constant."""
    ast = corpus_primitive.primitive
    bindings = classify(ast)
    for value_id, node in enumerate(ast.values):
        if node.op == "state_in":
            assert bindings[value_id] is Binding.RUNTIME
