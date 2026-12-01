"""Algebraic identities: `analysis/peephole.py`, the Python target.

- It preserves meaning: a wrong rewrite bakes a wrong constant into every artifact,
  and no structural test would notice.
- It is idempotent: the single bottom-up pass reaches a fixpoint.
- It fires where it should and nowhere else, including the type guard that keeps a
  rewrite from narrowing a value.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from nirx.primitives import encode
from nirx.primitives.dsl import Primitive
from nirx.primitives.expr import PrimitiveDef
from nirx.primitives.interp import step
from nirx.primitives.types import DType

from nircast.analysis import fold, peephole
from tests.conftest import load_primitive
from tests.corpus import BINDINGS
from tests.test_fold_meaning import TRIALS, _agree, _random_environment


def _ops(ast: PrimitiveDef) -> list[str]:
    return [node.op for node in ast.values]


# -- the point of the pass -------------------------------------------------------------


def test_peephole_preserves_meaning(corpus_primitive: type[Primitive]) -> None:
    """Rewrite then evaluate, versus evaluate directly, over random environments.

    Runs on the folded AST, where the Python target applies the pass; most identities it
    removes are ones folding created.
    """
    ast = corpus_primitive.primitive
    params = BINDINGS[corpus_primitive.primitive_name]
    folded = fold(ast, params)
    rewritten = peephole(folded)
    rng = random.Random(4321)

    for _ in range(TRIALS):
        state, inputs, taps = _random_environment(ast, rng)
        _agree(
            step(folded, params=params, state=state, inputs=inputs, rng=taps),
            step(rewritten, params=params, state=state, inputs=inputs, rng=taps),
        )


def test_peephole_on_an_unfolded_ast_preserves_meaning(
    corpus_primitive: type[Primitive],
) -> None:
    """The same property without folding first, so parameters stay symbolic.

    An unfolded AST has `param` leaves where the folded one has literals, which
    exercises the guard rather than the rewrite.
    """
    ast = corpus_primitive.primitive
    params = BINDINGS[corpus_primitive.primitive_name]
    rewritten = peephole(ast)
    rng = random.Random(99)

    for _ in range(TRIALS):
        state, inputs, taps = _random_environment(ast, rng)
        _agree(
            step(ast, params=params, state=state, inputs=inputs, rng=taps),
            step(rewritten, params=params, state=state, inputs=inputs, rng=taps),
        )


def test_peephole_is_idempotent(corpus_primitive: type[Primitive]) -> None:
    ast = fold(corpus_primitive.primitive, BINDINGS[corpus_primitive.primitive_name])
    once = peephole(ast)
    assert encode(peephole(once)) == encode(once)


def test_the_stored_definition_is_untouched(
    corpus_primitive: type[Primitive],
) -> None:
    """A `.nirx` file's `/primitives` entry must not depend on this pass, or identical
    primitives would stop deduplicating whenever a rule is added.
    """
    before = encode(corpus_primitive.primitive)
    peephole(corpus_primitive.primitive)
    assert encode(corpus_primitive.primitive) == before


# -- what it removes -------------------------------------------------------------------


def test_it_removes_the_multiply_by_one_that_folding_leaves() -> None:
    """`nir.lif` spells the resistance term `self.r * self.input`, and exporters emit
    `r = 1.0` for a network with no resistance. Folding leaves `mul(1.0, input)`, which
    would otherwise reach the generated source as `np.multiply(1.0, i, out=t0)`.
    """
    from nirx.semantics import resolve

    ast = resolve("nir")["LIF"].primitive
    folded = fold(ast, BINDINGS["nir.lif"])
    assert _ops(folded).count("mul") == 2, "not vacuous: both multiplies survive"

    rewritten = peephole(folded)
    assert _ops(rewritten).count("mul") == 1, "the unit resistance collapses"
    # `v_leak - v` with `v_leak = 0.0` is the `0 - x` case, which is left alone.
    assert "sub" in _ops(rewritten)


@pytest.mark.parametrize(
    ("expression", "removed"),
    [
        ("self.i + 0.0", "add"),
        ("self.i - 0.0", "sub"),
        ("self.i * 1.0", "mul"),
        ("self.i / 1.0", "div"),
        ("min(self.i, self.i)", "min"),
        ("max(self.i, self.i)", "max"),
        ("-(-self.i)", "neg"),
    ],
)
def test_each_real_identity_fires(
    expression: str, removed: str, tmp_path: Path
) -> None:
    ast = load_primitive(
        f"""
class Unit(nirx.NonSpikingPrimitive):
    i = nirx.InputPort()

    def step(self) -> None:
        self.output = {expression}
""",
        tmp_path,
    )
    assert removed in _ops(ast), "not vacuous"
    assert removed not in _ops(peephole(ast))


@pytest.mark.parametrize(
    ("expression", "removed"),
    [
        ("self.k + 0", "add"),
        ("self.k - 0", "sub"),
        ("self.k * 1", "mul"),
        ("self.k << 0", "shl"),
        ("self.k >> 0", "shr"),
    ],
)
def test_each_integer_identity_fires(
    expression: str, removed: str, tmp_path: Path
) -> None:
    ast = load_primitive(
        f"""
class Unit(nirx.NonSpikingPrimitive):
    k = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = {expression}
""",
        tmp_path,
    )
    assert removed in _ops(ast), "not vacuous"
    assert removed not in _ops(peephole(ast))


@pytest.mark.parametrize(
    ("expression", "removed"),
    [
        ("self.b and True", "and"),
        ("self.b or False", "or"),
        ("not (not self.b)", "not"),
    ],
)
def test_each_boolean_identity_fires(
    expression: str, removed: str, tmp_path: Path
) -> None:
    ast = load_primitive(
        f"""
class Unit(nirx.NonSpikingPrimitive):
    b = nirx.InputPort(dtype=bool)

    def step(self) -> None:
        self.output = {expression}
""",
        tmp_path,
    )
    assert removed in _ops(ast), "not vacuous"
    assert removed not in _ops(peephole(ast))


def test_a_select_with_identical_arms_collapses(tmp_path: Path) -> None:
    """NIRX lowers `if` to predication, so both arms are always evaluated.

    A reset written as `self.v = self.v - self.v_th if fired else self.v - 0.0` becomes
    a `select` with identical arms once `sub(x, 0)` collapses.
    """
    ast = load_primitive(
        """
class Same(nirx.NonSpikingPrimitive):
    i = nirx.InputPort()
    c = nirx.InputPort(dtype=bool)

    def step(self) -> None:
        if self.c:
            self.output = self.i * 1.0
        else:
            self.output = self.i - 0.0
""",
        tmp_path,
    )
    assert "select" in _ops(ast), "not vacuous"
    rewritten = peephole(ast)
    assert "select" not in _ops(rewritten)
    assert "c" not in {node.name for node in rewritten.values}


def test_nested_identities_collapse_in_one_pass(tmp_path: Path) -> None:
    """`mul(add(x, 0), 1)` must reach `x`, not `mul(x, 1)`.

    Each rewrite sees operands that are already rewritten, so one bottom-up walk is a
    fixpoint.
    """
    ast = load_primitive(
        """
class Nested(nirx.NonSpikingPrimitive):
    i = nirx.InputPort()

    def step(self) -> None:
        self.output = ((self.i + 0.0) * 1.0 - 0.0) / 1.0
""",
        tmp_path,
    )
    rewritten = peephole(ast)
    assert _ops(rewritten) == ["input"]


# -- what it refuses -------------------------------------------------------------------


def test_the_type_guard_refuses_a_narrowing_collapse(tmp_path: Path) -> None:
    """`div(int_k, 1)` is real-typed while `k` is int, so the collapse is refused.

    The AST has no cast op, so substituting the operand would hand an `int` value to a
    port declared `real`.
    """
    ast = load_primitive(
        """
class Narrowing(nirx.NonSpikingPrimitive):
    k = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = self.k / 1
""",
        tmp_path,
    )
    assert ast.outputs[0].dtype is DType.REAL
    rewritten = peephole(ast)
    assert "div" in _ops(rewritten), "the collapse must not fire"
    assert rewritten.outputs[0].dtype is DType.REAL


def test_a_real_unit_against_an_integer_value_is_refused(tmp_path: Path) -> None:
    """`k * 1.0` promotes to real; collapsing to `k` would narrow it back."""
    ast = load_primitive(
        """
class Promoted(nirx.NonSpikingPrimitive):
    k = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = self.k * 1.0
""",
        tmp_path,
    )
    rewritten = peephole(ast)
    assert "mul" in _ops(rewritten)


@pytest.mark.parametrize(
    ("expression", "kept"),
    [
        ("0.0 - self.i", "sub"),
        ("self.i * 0.0", "mul"),
        ("1.0 / self.i", "div"),
        ("self.i * 2.0", "mul"),
    ],
)
def test_the_deliberately_absent_rewrites_do_not_fire(
    expression: str, kept: str, tmp_path: Path
) -> None:
    """`0 - x` is never rewritten; `x * 0` and strength reduction do not fire because
    `i` is `real`-typed.

    `x * 0 → 0` and `x * 2**k → x << k` require an int-typed result (see
    `test_each_strength_reduction_identity_fires`), and `mul` is `real` when either
    operand is. `0 - x → neg(x)` gains nothing and disagrees over signed zero.
    """
    ast = load_primitive(
        f"""
class Kept(nirx.NonSpikingPrimitive):
    i = nirx.InputPort()

    def step(self) -> None:
        self.output = {expression}
""",
        tmp_path,
    )
    assert kept in _ops(peephole(ast))


@pytest.mark.parametrize(
    "expression",
    [
        "self.k * 0",
        "0 * self.k",
        "self.k * 8",
        "8 * self.k",
        "self.k * False",  # the unit rule catches True; this is the zero case
    ],
)
def test_each_strength_reduction_identity_fires(
    expression: str, tmp_path: Path
) -> None:
    """`x * 0 → 0` and `x * 2**k → x << k` fire on int-typed multiplies."""
    ast = load_primitive(
        f"""
class Reduced(nirx.NonSpikingPrimitive):
    k = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = {expression}
""",
        tmp_path,
    )
    assert "mul" in _ops(ast), "not vacuous"
    assert "mul" not in _ops(peephole(ast))


def test_strength_reduction_produces_the_same_shift_ops_computes(
    tmp_path: Path,
) -> None:
    """`x * 8 → x << 3`, with the shift amount `ops._shl` needs to reproduce the
    multiply."""
    ast = load_primitive(
        """
class Reduced(nirx.NonSpikingPrimitive):
    k = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = self.k * 8
""",
        tmp_path,
    )
    rewritten = peephole(ast)
    shifts = [node for node in rewritten.values if node.op == "shl"]
    assert len(shifts) == 1
    amount = rewritten.values[shifts[0].args[1]]
    assert amount.op == "const"
    assert amount.value == 3


def test_strength_reduction_leaves_a_non_power_of_two_alone(tmp_path: Path) -> None:
    """``5`` (``0b101``) is neither a power of two nor a contiguous run of ones (unlike
    ``3``, ``0b11``), so it stays a `mul`."""
    ast = load_primitive(
        """
class Kept(nirx.NonSpikingPrimitive):
    k = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = self.k * 5
""",
        tmp_path,
    )
    assert "mul" in _ops(peephole(ast))


@pytest.mark.parametrize(
    "expression",
    ["self.k * 240", "240 * self.k", "self.k * 3"],
)
def test_strength_reduction_claims_two_shift_literals(
    expression: str, tmp_path: Path
) -> None:
    """``x * (2**a - 2**b) -> (x << a) - (x << b)``. ``240 = 2**8 - 2**4`` is the
    literal for a folded `beta = 0.9375` at `frac_bits=8, k=4`; ``3 = 2**2 - 2**0`` is
    the smallest case, with ``b == 0``."""
    ast = load_primitive(
        f"""
class Reduced(nirx.NonSpikingPrimitive):
    k = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = {expression}
""",
        tmp_path,
    )
    rewritten = peephole(ast)
    assert "mul" not in _ops(rewritten)
    assert "sub" in _ops(rewritten)
    shifts = [node for node in rewritten.values if node.op == "shl"]
    assert len(shifts) == 2


def test_strength_reduction_two_shift_case_produces_the_exact_value(
    tmp_path: Path,
) -> None:
    """The rewrite computes `240 * k` exactly, across a sweep that includes negative
    `k` (arithmetic shift)."""
    ast = load_primitive(
        """
class Reduced(nirx.NonSpikingPrimitive):
    k = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = self.k * 240
""",
        tmp_path,
    )
    rewritten = peephole(ast)
    for k in (-1000, -7, -1, 0, 1, 7, 1000):
        before = step(ast, params={}, state={}, inputs={"k": k}, rng=[])
        after = step(rewritten, params={}, state={}, inputs={"k": k}, rng=[])
        assert before.outputs == after.outputs, k


def test_strength_reduction_preserves_meaning_over_negative_operands(
    tmp_path: Path,
) -> None:
    """`shl` on a negative int is the arithmetic shift, so `x * 2**k` matches it exactly
    for negative `x`, where a bitwise reading of `<<` would not."""
    ast = load_primitive(
        """
class Reduced(nirx.NonSpikingPrimitive):
    k = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = self.k * 8
""",
        tmp_path,
    )
    rewritten = peephole(ast)
    for k in (-1000, -7, -1, 0, 1, 7, 1000):
        before = step(ast, params={}, state={}, inputs={"k": k}, rng=[])
        after = step(rewritten, params={}, state={}, inputs={"k": k}, rng=[])
        assert before.outputs == after.outputs, k


def test_a_stochastic_primitives_taps_stay_dense() -> None:
    """Collapsing a call site must not orphan a `uniform()` draw into a gap.

    `prune` renumbers ξ densely and this pass ends with it. The pre-draw reads taps as
    `0..k-1`, so a hole would misalign every later draw.
    """
    from tests.corpus.primitives import NoisyLIF

    rewritten = peephole(fold(NoisyLIF.primitive, BINDINGS["NoisyLIF"]))
    indices = sorted(
        node.index for node in rewritten.values if node.op == "rng" and node.index
        is not None
    )
    assert indices == list(range(len(indices)))
    assert indices, "not vacuous: NoisyLIF draws"


def test_declarations_survive_a_rewrite_that_deletes_their_last_use(
    tmp_path: Path,
) -> None:
    """A report still says "gate was uniform at 0 and folded away"."""
    ast = load_primitive(
        """
class Vanishing(nirx.NonSpikingPrimitive):
    i = nirx.InputPort()
    scale = nirx.Param()

    def step(self) -> None:
        self.output = self.i * self.scale
""",
        tmp_path,
    )
    rewritten = peephole(fold(ast, {"scale": 1.0}))
    assert "mul" not in _ops(rewritten)
    assert [decl.name for decl in rewritten.params] == ["scale"]
    assert [decl.name for decl in rewritten.inputs] == ["i"]


def test_a_folded_literal_result_is_left_alone(tmp_path: Path) -> None:
    """Nothing to collapse when the whole expression already folded to a constant."""
    ast = load_primitive(
        """
class Constant(nirx.NonSpikingPrimitive):
    scale = nirx.Param()

    def step(self) -> None:
        self.output = self.scale * 1.0
""",
        tmp_path,
    )
    folded = fold(ast, {"scale": 3.0})
    assert _ops(folded) == ["const"]
    assert encode(peephole(folded)) == encode(folded)
