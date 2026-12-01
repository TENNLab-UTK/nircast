"""The built-in desugarings compute what the documentation says they compute.

1. The equations are right. Checked against the closed-form solutions in
   `tests.corpus.closed_form`, which are derived by hand and import nothing from the
   compiler. A structural test ("`LI` has a state variable and an output") passes with
   the leak term dropped; this does not.
2. They fold. Every built-in is written in terms of ``tau``, and the target capability
   check runs on the folded AST. A definition that left a division in the runtime
   datapath would be rejected by every target without a divider.
3. They bind by name. Parameter names are checked against the installed `nir`
   package's dataclass fields, so there is no translation table. This one would fail
   silently.

The eight primitives are also in `tests.corpus.CORPUS`, so round-trip, canonical JSON
stability, fold idempotence, and fold-then-evaluate agreement already cover them.
"""

from __future__ import annotations

import pytest
from nirx.primitives.dsl import Primitive
from nirx.primitives.interp import StepResult, initial_state, step
from nirx.primitives.ops import CostTier
from nirx.semantics import NODE_TYPES, resolve

from nircast.analysis import cost_of, fold
from tests.corpus import BINDINGS
from tests.corpus.closed_form import TRAJECTORIES, Trajectory

#: `NIRNode` gives every node these three; they are shape and metadata, not parameters.
STRUCTURAL_FIELDS = frozenset({"input_type", "output_type", "metadata"})


BUILTIN = resolve("nir")


TOLERANCE = {"rel_tol": 1e-9, "abs_tol": 1e-12}


def _drive(cls: type[Primitive], trajectory: Trajectory) -> list[StepResult]:
    """Run one trajectory through the reference kernel under constant input."""
    ast = cls.primitive
    state = initial_state(ast)
    history: list[StepResult] = []
    for _ in range(trajectory.steps):
        result = step(
            ast,
            params=trajectory.params,
            state=state,
            inputs={"input": trajectory.drive},
        )
        state = result.state
        history.append(result)
    return history


def _by_name(name: str) -> type[Primitive]:
    return next(cls for cls in BUILTIN.values() if cls.primitive_name == name)


@pytest.fixture(params=TRAJECTORIES, ids=lambda tr: tr.primitive_name)
def trajectory(request: pytest.FixtureRequest) -> Trajectory:
    return request.param  # type: ignore[no-any-return]


@pytest.mark.parametrize("node_type", NODE_TYPES)
def test_every_builtin_folds_to_a_cheap_dag(node_type: str) -> None:
    """No built-in reaches the expensive tier once its parameters are bound.

    ``1 / tau`` is a division, the most expensive tier, and it must be a literal by the
    time a target sees it, or the capability check rejects a standard LIF on any
    hardware without a divider.
    """
    cls = BUILTIN[node_type]
    folded = fold(cls.primitive, BINDINGS[cls.primitive_name])

    offenders = sorted(
        {
            folded.values[value_id].op
            for value_id, tier in enumerate(cost_of(folded))
            if tier is CostTier.EXPENSIVE
        }
    )
    assert not offenders, f"{cls.primitive_name} still computes {offenders} at runtime"

