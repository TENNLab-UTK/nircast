"""Constant folding: what folds, what survives, what is deleted, and what is reported.

The property that folding preserves meaning is in `test_interp.py`, where there is an
evaluator to check it with.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from nirx.diagnostics import NirxError
from nirx.library import ALIF
from nirx.primitives import decode, encode
from nirx.primitives.dsl import Primitive
from nirx.primitives.expr import PrimitiveDef, canonicalize

from nircast.analysis import fold
from tests.conftest import load_primitive
from tests.corpus import BINDINGS
from tests.corpus.primitives import DualExpDecay, GatedLIF


def _ops(ast: PrimitiveDef) -> set[str]:
    return {node.op for node in ast.values}


def _consts(ast: PrimitiveDef) -> list[bool | int | float | None]:
    return [node.value for node in ast.values if node.op == "const"]


# -- what folds ------------------------------------------------------------------------


def test_exp_of_a_bound_parameter_becomes_a_literal() -> None:
    """Uses `GatedLIF` (`exp(-1/tau)` on `v`); `nirx.alif` uses forward-Euler decay and
    no `exp`.
    """
    folded = fold(GatedLIF.primitive, BINDINGS["GatedLIF"])
    assert "exp" not in _ops(folded)
    assert "param" not in _ops(folded)
    assert any(
        isinstance(value, float) and math.isclose(value, math.exp(-1 / 20.0))
        for value in _consts(folded)
    )


def test_the_stored_definition_is_untouched() -> None:
    """Folding is a specialization, and `tau` is a per-node value.

    Were it otherwise, two nodes with different `tau` would produce two `/primitives`
    entries and the one-definition/N-instantiations model would collapse.
    """
    before = encode(GatedLIF.primitive)
    fold(GatedLIF.primitive, BINDINGS["GatedLIF"])
    assert encode(GatedLIF.primitive) == before
    assert "exp" in _ops(GatedLIF.primitive)


def test_folding_is_idempotent(corpus_primitive: type[Primitive]) -> None:
    bindings = BINDINGS[corpus_primitive.primitive_name]
    once = fold(corpus_primitive.primitive, bindings)
    assert fold(once, bindings) == once
    assert fold(once) == once


def test_folding_with_no_bindings_is_also_idempotent(
    corpus_primitive: type[Primitive],
) -> None:
    once = fold(corpus_primitive.primitive)
    assert fold(once) == once


def test_a_folded_ast_is_canonical_and_serializable(
    corpus_primitive: type[Primitive],
) -> None:
    folded = fold(corpus_primitive.primitive, BINDINGS[corpus_primitive.primitive_name])
    assert canonicalize(folded) == folded
    assert decode(encode(folded)) == folded


def test_bindings_may_be_partial() -> None:
    """`DualExpDecay` has two independent `exp` calls."""
    folded = fold(DualExpDecay.primitive, {"tau": 20.0})
    assert "exp" in _ops(folded), "exp(-1/tau_a) has no value to fold against"
    surviving = {node.name for node in folded.values if node.op == "param"}
    assert surviving == {"tau_a", "v_th"}


def test_declarations_survive_folding(corpus_primitive: type[Primitive]) -> None:
    """Ports because edges attach to them, params for provenance."""
    ast = corpus_primitive.primitive
    folded = fold(ast, BINDINGS[corpus_primitive.primitive_name])
    assert folded.params == ast.params
    assert folded.inputs == ast.inputs
    assert folded.outputs == ast.outputs
    assert folded.state == ast.state
    assert folded.name == ast.name and folded.kind == ast.kind


# -- constant-condition select ---------------------------------------------------------


def test_a_compile_time_condition_deletes_the_untaken_arm() -> None:
    # `tau` is bound too, so the only division that could survive is `1/adapt`.
    off = fold(GatedLIF.primitive, {"gate": 0, "tau": 20.0})
    assert "div" not in _ops(off), "the gated arm should be gone, not merely unused"
    assert not any(
        node.op == "param" and node.name == "adapt" for node in off.values
    )


def test_a_compile_time_condition_keeps_the_taken_arm() -> None:
    on = fold(GatedLIF.primitive, {"gate": 1, "tau": 20.0})
    assert "div" in _ops(on), "adapt is unbound, so 1/adapt stays a runtime division"


def test_a_runtime_condition_keeps_both_arms() -> None:
    """`self.fired` is runtime, so its reset is predication and both arms survive."""
    on = fold(GatedLIF.primitive, BINDINGS["GatedLIF"])
    assert "select" in _ops(on)


def test_deleting_an_arm_deletes_its_rng_taps_and_renumbers(tmp_path: Path) -> None:
    ast = load_primitive(
        """
class TwoDraws(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    gate = nirx.Param(dtype=int)
    i = nirx.InputPort()

    def step(self) -> None:
        if self.gate > 0:
            self.v = self.v + nirx.uniform()
        else:
            self.v = self.v + self.i
        self.fired = self.v >= nirx.uniform()
""",
        tmp_path,
    )
    assert ast.rng_taps == 2

    folded = fold(ast, {"gate": 0})
    assert folded.rng_taps == 1
    # A hole in the tap indices would misalign the chunked pre-draw.
    assert [node.index for node in folded.values if node.op == "rng"] == [0]


def test_an_arm_that_narrows_the_type_keeps_the_declared_type(tmp_path: Path) -> None:
    ast = load_primitive(
        """
class Mixed(nirx.NonSpikingPrimitive):
    v = nirx.State(init=0.0)
    gate = nirx.Param(dtype=int)
    n = nirx.InputPort(dtype=int)
    x = nirx.InputPort()

    def step(self) -> None:
        if self.gate > 0:
            self.v = self.n
        else:
            self.v = self.x
        self.output = self.v
""",
        tmp_path,
    )
    folded = fold(ast, {"gate": 1})
    # The surviving arm is an int input, but the port stays real: a port dtype is the
    # primitive's interface and must not depend on a parameter value.
    assert folded.outputs == ast.outputs
    assert decode(encode(folded)) == folded


# -- domain errors ---------------------------------------------------------------------


def test_a_domain_error_in_a_deleted_branch_is_not_reported() -> None:
    """Poisoning rather than raising in place lets a deleted branch's error go
    unreported.
    """
    folded = fold(GatedLIF.primitive, {"gate": 0, "tau": 20.0, "adapt": 0.0})
    assert "div" not in _ops(folded)


def test_a_domain_error_in_a_live_branch_is_reported() -> None:
    with pytest.raises(NirxError) as caught:
        fold(GatedLIF.primitive, {"gate": 1, "adapt": 0.0})
    assert caught.value.code == "division-by-zero"
    assert caught.value.span is not None
    assert caught.value.span.file.endswith("gated_lif.py")


def test_log_of_a_non_positive_constant_is_reported(tmp_path: Path) -> None:
    ast = load_primitive(
        """
class Logged(nirx.NonSpikingPrimitive):
    scale = nirx.Param()
    i = nirx.InputPort()

    def step(self) -> None:
        self.output = nirx.log(self.scale) * self.i
""",
        tmp_path,
    )
    with pytest.raises(NirxError) as caught:
        fold(ast, {"scale": 0.0})
    assert caught.value.code == "log-domain"


def test_a_negative_shift_amount_is_reported(tmp_path: Path) -> None:
    ast = load_primitive(
        """
class Shifted(nirx.NonSpikingPrimitive):
    k = nirx.Param(dtype=int)
    i = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = self.i >> self.k
""",
        tmp_path,
    )
    # The shifted value is a runtime input, so nothing here folds to a literal; a
    # compile-time amount is enough.
    with pytest.raises(NirxError) as caught:
        fold(ast, {"k": -1})
    assert caught.value.code == "negative-shift"
    assert "shr" in _ops(fold(ast, {"k": 3}))


def test_an_overflow_to_infinity_is_reported(tmp_path: Path) -> None:
    ast = load_primitive(
        """
class Blown(nirx.NonSpikingPrimitive):
    scale = nirx.Param()
    i = nirx.InputPort()

    def step(self) -> None:
        self.output = nirx.exp(self.scale) * self.i
""",
        tmp_path,
    )
    with pytest.raises(NirxError) as caught:
        fold(ast, {"scale": 1000.0})
    assert caught.value.code == "non-finite"


# -- binding validation ----------------------------------------------------------------


def test_an_unknown_parameter_name_is_rejected() -> None:
    with pytest.raises(NirxError) as caught:
        fold(ALIF.primitive, {"taus": 20.0})
    assert caught.value.code == "unknown-param"


def test_narrowing_a_binding_is_rejected() -> None:
    with pytest.raises(NirxError) as caught:
        fold(GatedLIF.primitive, {"gate": 1.5})
    assert caught.value.code == "type"


def test_widening_a_binding_is_allowed() -> None:
    """An int written where a real is declared is exact, so it is admitted."""
    folded = fold(GatedLIF.primitive, {"tau": 20})
    assert any(
        isinstance(value, float) and math.isclose(value, math.exp(-1 / 20.0))
        for value in _consts(folded)
    )


def test_an_array_valued_binding_is_rejected() -> None:
    """Scope is a per-population question, decided by parameter stacking."""
    with pytest.raises(NirxError) as caught:
        fold(ALIF.primitive, {"tau": [20.0, 25.0]})  # type: ignore[dict-item]
    assert caught.value.code == "type"
    assert "parameter stacking" in caught.value.message
