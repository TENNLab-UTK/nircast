"""Reference semantics and the per-neuron kernel, plus the property that folding
preserves meaning.

Structural tests pass with a wrong ``shr``; these do not.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from nirx.primitives.dsl import Primitive
from nirx.primitives.expr import Literal, PrimitiveDef
from nirx.primitives.interp import StepResult, step
from nirx.primitives.types import DType

from nircast.analysis import fold
from tests.conftest import load_primitive
from tests.corpus import BINDINGS

TRIALS = 25


def _random_value(dtype: DType, rng: random.Random) -> Literal:
    match dtype:
        case DType.BOOL:
            return rng.choice([True, False])
        case DType.INT:
            return rng.randint(-8, 8)
        case DType.REAL:
            return rng.uniform(-2.0, 2.0)
    raise AssertionError(dtype)  # pragma: no cover


def _random_environment(
    ast: PrimitiveDef, rng: random.Random
) -> tuple[dict[str, Literal], dict[str, Literal], list[float]]:
    state = {decl.name: _random_value(decl.dtype, rng) for decl in ast.state}
    inputs = {decl.name: _random_value(decl.dtype, rng) for decl in ast.inputs}
    taps = [rng.random() for _ in range(ast.rng_taps)]
    return state, inputs, taps


def _agree(left: StepResult, right: StepResult) -> None:
    assert left.fired == right.fired
    assert set(left.state) == set(right.state)
    for name, value in left.state.items():
        assert value == pytest.approx(right.state[name])
    for name, value in left.outputs.items():
        assert value == pytest.approx(right.outputs[name])


def test_folding_preserves_meaning(corpus_primitive: type[Primitive]) -> None:
    """Fold, then evaluate, versus evaluate directly, over random environments.

    Both paths run the same `ops.apply`, so agreement is exact; `approx` is here only
    because a folded literal may be multiplied in a different association order than the
    unfolded expression.
    """
    ast = corpus_primitive.primitive
    params = BINDINGS[corpus_primitive.primitive_name]
    folded = fold(ast, params)
    rng = random.Random(1234)

    for _ in range(TRIALS):
        state, inputs, taps = _random_environment(ast, rng)
        _agree(
            step(ast, params=params, state=state, inputs=inputs, rng=taps),
            step(folded, params=params, state=state, inputs=inputs, rng=taps),
        )


def test_deleting_an_arm_preserves_meaning(tmp_path: Path) -> None:
    """Deleting an arm removes runtime work; checked the same way."""
    ast = load_primitive(
        """
class Gated(nirx.NonSpikingPrimitive):
    v = nirx.State(init=0.0)
    gate = nirx.Param(dtype=int)
    decay = nirx.Param()
    i = nirx.InputPort()

    def step(self) -> None:
        if self.gate > 0:
            self.v = self.decay * self.v + self.i
        else:
            self.v = self.i
        self.output = self.v
""",
        tmp_path,
    )
    rng = random.Random(7)
    for gate in (0, 1):
        params: dict[str, Literal] = {"gate": gate, "decay": 0.9}
        folded = fold(ast, params)
        for _ in range(TRIALS):
            state, inputs, taps = _random_environment(ast, rng)
            _agree(
                step(ast, params=params, state=state, inputs=inputs, rng=taps),
                step(folded, params=params, state=state, inputs=inputs, rng=taps),
            )


def test_an_integer_primitive_folds_exactly(tmp_path: Path) -> None:
    """No word length exists yet, so folding must not clip."""
    ast = load_primitive(
        """
class Big(nirx.NonSpikingPrimitive):
    k = nirx.Param(dtype=int)
    i = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = (self.k << 40) + self.i
""",
        tmp_path,
    )
    folded = fold(ast, {"k": 3})
    assert 3 * 2**40 in [node.value for node in folded.values if node.op == "const"]

