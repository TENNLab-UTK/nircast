"""Range inference and word-length selection.

The soundness fuzzer drives each of a handful of adversarial primitive shapes through
many timesteps of the reference kernel (`primitives/interp.py`) with random parameter
and input bindings, and asserts every concrete value stays inside `solve_population`'s
inferred bound. It runs per primitive, since the state fixed point is what
`solve_population` computes; a graph-level case runs through `ir/eval.py`.

Example-based cases: a non-leaky integrator warns and assumes a bound in `fixed` mode
while compiling fine in `float64`, and a value whose integer bits alone exceed
`--max-width` produces that specific error rather than a silent truncation.
"""

from __future__ import annotations

import warnings
from typing import Any

import nir
import nirx
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from nirx.library import Izhikevich
from nirx.primitives.dsl import NonSpikingPrimitive, SpikingPrimitive
from nirx.primitives.interp import initial_state
from nirx.primitives.interp import step as step_primitive
from nirx.primitives.interval import Interval

from nircast.analysis.ranges import (
    assumed_bound,
    escape_bound,
    infer_ranges,
    node_override_bound,
    solve_population,
    word_length,
)
from nircast.diagnostics import NircastError, NircastWarning, collect
from nircast.ir.eval import Evaluator
from nircast.ir.populations import PopulationGraph
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from tests.test_plan import _plan


def _normalized(builder: nir.NIRGraph) -> PopulationGraph:
    with collect():
        return normalize(import_graph(builder))


# -- adversarial primitive shapes --------------------------------------------------
#
# Each reads `state_in` more than once in its update, or targets a specific corner of
# `analysis/ranges.py`. They stay local to this file rather than joining the shared
# corpus, since an unbounded primitive is not something the rest of the property suite
# should have to skip around.


class FuzzLeaky(NonSpikingPrimitive):
    """Euler integration of a leak, `state_in` read twice: the built-in shape, which
    `_AffineForm` handles.
    """

    v = nirx.State(init=0.0)
    decay = nirx.Param()
    x = nirx.InputPort()

    def step(self) -> None:
        self.v = self.decay * self.v + (1.0 - self.decay) * self.x
        self.output = self.v


class FuzzNonLeaky(NonSpikingPrimitive):
    """A pure integrator: no leak, unbounded under any nonzero drive."""

    v = nirx.State(init=0.0)
    x = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v + self.x
        self.output = self.v


class FuzzNonLeakyDeclared(NonSpikingPrimitive):
    """`FuzzNonLeaky` plus a declared `range=`, the escape hatch for a state inference
    cannot bound.
    """

    v = nirx.State(init=0.0, range=(-50.0, 50.0))
    x = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v + self.x
        self.output = self.v


class FuzzReset(SpikingPrimitive):
    """A LIF-shaped leak with a `select`-based reset, to exercise the point where the
    affine tracker collapses back to a plain interval."""

    v = nirx.State(init=0.0)
    decay = nirx.Param()
    v_th = nirx.Param()
    x = nirx.InputPort()

    def step(self) -> None:
        self.v = self.decay * self.v + (1.0 - self.decay) * self.x
        self.fired = self.v > self.v_th
        if self.fired:
            self.v = 0.0


class FuzzCoupled(NonSpikingPrimitive):
    """Two states, each read by the other's update — the affine tracker's coefficient
    map must carry both symbols through `add`/`sub`/scalar-`mul` correctly."""

    v = nirx.State(init=0.0)
    u = nirx.State(init=0.0)
    decay = nirx.Param()
    coupling = nirx.Param()
    x = nirx.InputPort()

    def step(self) -> None:
        drive = (1.0 - self.decay) * self.x
        self.v = self.decay * self.v + self.coupling * self.u + drive
        self.u = self.decay * self.u - self.coupling * self.v
        self.output = self.v


class FuzzWronglyDeclared(NonSpikingPrimitive):
    """`FuzzLeaky`'s dynamics with a declared `range=` disjoint from the true bound."""

    v = nirx.State(init=0.0, range=(100.0, 200.0))
    decay = nirx.Param()
    x = nirx.InputPort()

    def step(self) -> None:
        self.v = self.decay * self.v + (1.0 - self.decay) * self.x
        self.output = self.v


class FuzzClamped(NonSpikingPrimitive):
    """A hard-clamped update: saturation regardless of decay.

    The interval `clamp` semantics should recover the bound exactly, independent of the
    affine tracker.
    """

    v = nirx.State(init=0.0)
    decay = nirx.Param()
    bound = nirx.Param()
    x = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.clamp(self.decay * self.v + self.x, -self.bound, self.bound)
        self.output = self.v


def _bounds_hold_over_a_run(
    primitive_cls: type[nirx.Primitive],
    params: dict[str, float],
    input_bounds: tuple[float, float],
    *,
    steps: int,
    seed: int,
) -> None:
    ast = primitive_cls.primitive
    init = initial_state(ast)
    init_bounds = {name: Interval.point(value) for name, value in init.items()}
    param_bounds = {name: Interval.point(value) for name, value in params.items()}
    lo, hi = input_bounds
    port_bounds = {decl.name: Interval.of(lo, hi) for decl in ast.inputs}

    solved = solve_population(
        ast, params=param_bounds, inputs=port_bounds, init=init_bounds
    )

    rng = np.random.default_rng(seed)
    state = dict(init)
    for _ in range(steps):
        inputs = {decl.name: float(rng.uniform(lo, hi)) for decl in ast.inputs}
        taps = [float(rng.random()) for _ in range(ast.rng_taps)]
        result = step_primitive(
            ast, params=params, state=state, inputs=inputs, rng=taps
        )
        state = result.state
        for name, value in state.items():
            assert solved.state[name].contains(value), (
                primitive_cls.__name__, name, value, solved.state[name], params
            )


_MODEST = settings(max_examples=30, deadline=None)


@_MODEST
@given(
    decay=st.floats(0.0, 0.9999),
    input_bound=st.floats(0.1, 20.0),
    seed=st.integers(0, 2**16),
)
def test_leaky_bounds_hold(decay: float, input_bound: float, seed: int) -> None:
    _bounds_hold_over_a_run(
        FuzzLeaky, {"decay": decay}, (-input_bound, input_bound), steps=500, seed=seed
    )


@_MODEST
@given(input_bound=st.floats(0.1, 20.0), seed=st.integers(0, 2**16))
def test_non_leaky_bounds_hold(input_bound: float, seed: int) -> None:
    # Unbounded in truth, so `solve_population` reports [-inf, inf]; trivially sound,
    # but the fuzzer still runs it.
    _bounds_hold_over_a_run(
        FuzzNonLeaky, {}, (-input_bound, input_bound), steps=200, seed=seed
    )


@_MODEST
@given(
    decay=st.floats(0.0, 0.999),
    v_th=st.floats(0.5, 10.0),
    input_bound=st.floats(0.1, 20.0),
    seed=st.integers(0, 2**16),
)
def test_reset_bounds_hold(
    decay: float, v_th: float, input_bound: float, seed: int
) -> None:
    _bounds_hold_over_a_run(
        FuzzReset,
        {"decay": decay, "v_th": v_th},
        (-input_bound, input_bound),
        steps=500,
        seed=seed,
    )


@_MODEST
@given(
    decay=st.floats(0.0, 0.9),
    coupling=st.floats(-0.05, 0.05),
    input_bound=st.floats(0.1, 10.0),
    seed=st.integers(0, 2**16),
)
def test_coupled_bounds_hold(
    decay: float, coupling: float, input_bound: float, seed: int
) -> None:
    _bounds_hold_over_a_run(
        FuzzCoupled,
        {"decay": decay, "coupling": coupling},
        (-input_bound, input_bound),
        steps=300,
        seed=seed,
    )


def test_coupled_bounds_hold_subnormal_coupling_regression() -> None:
    """Subnormal coupling must not underflow the inferred dependency to zero.

    Pinned directly because Hypothesis's example database is local and gitignored.
    `coupling=5e-324` is the smallest positive subnormal `float64`; composed with
    `decay=0.5` inside `_AffineForm`'s coefficient tracking, the product underflows to
    `0.0` under round-to-nearest, dropping a nonzero dependency and giving a
    `[0.0, 0.0]` bound for `u` that a 300-step replay violates (`u` reaches `5e-324`).
    `primitives/interval.py::multiply` rounds corners outward to prevent this.
    """
    _bounds_hold_over_a_run(
        FuzzCoupled,
        {"decay": 0.5, "coupling": 5e-324},
        (-1.0, 1.0),
        steps=300,
        seed=0,
    )


@_MODEST
@given(
    decay=st.floats(0.0, 1.5),  # includes decay >= 1: the clamp must
    bound=st.floats(0.5, 10.0),  # hold regardless of the leak's stability
    input_bound=st.floats(0.1, 50.0),
    seed=st.integers(0, 2**16),
)
def test_clamped_bounds_hold(
    decay: float, bound: float, input_bound: float, seed: int
) -> None:
    _bounds_hold_over_a_run(
        FuzzClamped,
        {"decay": decay, "bound": bound},
        (-input_bound, input_bound),
        steps=300,
        seed=seed,
    )


def test_clamp_bound_is_tight() -> None:
    """`clamp` is exact, so the inferred bound is exactly `[-bound, bound]`."""
    ast = FuzzClamped.primitive
    init_bounds = {"v": Interval.point(0.0)}
    param_bounds = {"decay": Interval.point(2.0), "bound": Interval.point(5.0)}
    port_bounds = {"x": Interval.of(-1000.0, 1000.0)}
    solved = solve_population(
        ast, params=param_bounds, inputs=port_bounds, init=init_bounds
    )
    assert solved.state["v"].lo == -5.0
    assert solved.state["v"].hi == 5.0


# -- a graph-level integration case, driven through the reference evaluator ---------


def test_bounds_hold_through_a_whole_graph() -> None:
    """The outer (graph-level) fixed point, checked against `ir/eval.py` end to end.

    A small recurrent hairball exercises the outer loop rather than a single
    population's state.
    """
    from tests.corpus.networks.hairball import hairball

    graph = hairball(n=12, density=0.3, delay=1, seed=3)
    for node in graph.nodes.values():
        if isinstance(node, nir.Input):
            node.metadata["nirx.dtype"] = "real"
            node.metadata["nirx.range"] = np.array([-1.0, 1.0])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        population_graph = normalize(import_graph(graph))

    report = infer_ranges(population_graph)

    evaluator = Evaluator(population_graph, seed=0)
    rng = np.random.default_rng(1)
    for _ in range(300):
        evaluator.step({"input": rng.uniform(-1.0, 1.0, size=12)})
        for population_id, registers in evaluator.state.items():
            for name, values in registers.items():
                bound = report.state[population_id][name]
                array = np.asarray(values)
                assert np.all(array >= bound.lo) and np.all(array <= bound.hi), (
                    population_id, name, array, bound
                )


# -- example-based cases ------------------------------------------------------------


def _ranged_graph(
    primitive_cls: type[nirx.Primitive], **params: Any
) -> nir.NIRGraph:
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([4])},
                metadata={
                    "nirx.dtype": "real", "nirx.range": np.array([-1.0, 1.0])
                },
            ),
            "n1": primitive_cls(shape=(4,), **params),
            "output": nir.Output(output_type={"output": np.array([4])}),
        },
        edges=[("input", "n1"), ("n1", "output")],
    )


def test_a_non_leaky_integrator_warns_and_assumes_a_bound_in_fixed() -> None:
    """A non-leaky integrator with no declared `range=` compiles under `fixed`, with a
    warning.

    `escape_bound` always has a word-length-derived default to fall back to. See
    `test_declaring_range_unblocks_an_otherwise_unbounded_state` for the tighter escape
    hatch.
    """
    builder = lambda: _ranged_graph(FuzzNonLeaky)  # noqa: E731

    _plan(builder)  # float64: compiles fine

    with pytest.warns(NircastWarning, match="assumed-bound"):
        _plan(builder, domain="fixed")


# -- node-level range overrides --------------------------------------------------------


def test_a_node_level_range_silences_the_assumed_bound_warning() -> None:
    """A node-level `range=` covering every neuron is a declaration, so it does not
    warn.

    `warning[assumed-bound]` is only for an implicit bound. Node-level `range=` beats
    the default, and both node- and definition-level ranges count as declared.
    """
    builder = lambda: _ranged_graph(  # noqa: E731
        FuzzNonLeaky, range={"v": (-2.0, 2.0)},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", NircastWarning)
        _plan(builder, domain="fixed")  # must not warn at all


def test_a_node_level_range_narrows_the_word_length_below_h2as_default() -> None:
    """A node-level `range=(-2, 2)` needs far fewer integer bits than the default.

    The `--max-width`-wide default is `i_max = 32 - 8 - 1 = 23` bits (~8M magnitude).
    Checked against `analysis.ranges.word_length`, the function
    `check_ranges`/`state_clip` size a register from.
    """
    graph = _normalized(
        _ranged_graph(FuzzNonLeaky, range={"v": (-2.0, 2.0)})
    )
    report = infer_ranges(graph)
    population = next(iter(graph.populations))
    inferred = report.state[population.id]["v"]
    node_override = node_override_bound(population, "v")
    decl = next(d for d in population.specialized.state if d.name == "v")
    bound, assumed = escape_bound(
        decl, inferred, max_width=32, frac_bits=8, node_override=node_override,
    )
    assert assumed
    word = word_length(bound, frac_bits=8, max_width=32)
    default_word = word_length(
        assumed_bound(max_width=32, frac_bits=8), frac_bits=8,
        max_width=32,
    )
    assert word.i < default_word.i


def test_a_node_level_range_beats_a_definition_level_default() -> None:
    """A tighter node-level override beats `FuzzNonLeakyDeclared`'s definition-level
    `range=(-50, 50)`.
    """
    graph = _normalized(
        _ranged_graph(FuzzNonLeakyDeclared, range={"v": (-2.0, 2.0)})
    )
    report = infer_ranges(graph)
    population = next(iter(graph.populations))
    inferred = report.state[population.id]["v"]
    node_override = node_override_bound(population, "v")
    decl = next(d for d in population.specialized.state if d.name == "v")
    bound, _assumed = escape_bound(
        decl, inferred, max_width=32, frac_bits=8, node_override=node_override,
    )
    assert float(np.max(bound.hi)) == 2.0


def test_a_node_level_range_disjoint_from_inference_is_range_violated() -> None:
    """A node-level `range=` disjoint from the inferred bound is caught.

    Same semantics as a definition-level `range=`
    (`test_declaring_a_range_disjoint_from_inference_errors`). `FuzzLeaky`'s decay makes
    its inferred bound provably tight, so an override well outside it is a provable
    violation.
    """
    builder = lambda: _ranged_graph(  # noqa: E731
        FuzzLeaky, decay=0.5, range={"v": (100.0, 200.0)},
    )
    with pytest.raises(NircastError, match="range-violated"):
        _plan(builder, domain="fixed")


def test_shipped_izhikevich_compiles_unedited_under_fixed() -> None:
    """The shipped `Izhikevich` compiles unedited under `fixed`, warning once per state.

    `nirx/library/izhikevich.py` declares no `range=` on `v` or `u`: a non-leaky
    quadratic system range inference cannot bound.
    """
    builder = lambda: _ranged_graph(  # noqa: E731
        Izhikevich, a=0.02, b=0.2, c=-65.0, d=8.0, v_th=30.0, dt=1.0,
    )

    with pytest.warns(NircastWarning, match="assumed-bound"):
        _plan(builder, domain="fixed")


def test_izhikevich_range_inference_raises_no_runtime_warning() -> None:
    """Range inference on `Izhikevich` raises no bare numpy `RuntimeWarning`.

    The `v*v` multiply in `primitives/interval.py::_multiply_corner` overflows on the
    unstable quadratic before `widen` forces termination (operands around
    `-6e303`/`-2e302`). IEEE 754 rounds the product to signed infinity, which is the
    sound over-approximating direction, so the warning is suppressed (`over="ignore"`,
    next to `invalid="ignore"`). The two `assumed-bound` warnings must still fire.
    """
    builder = lambda: _ranged_graph(  # noqa: E731
        Izhikevich, a=0.02, b=0.2, c=-65.0, d=8.0, v_th=30.0, dt=1.0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _plan(builder, domain="fixed")
    # `NircastWarning` subclasses `UserWarning`, not `RuntimeWarning` (diagnostics.py),
    # so this only catches a bare numpy warning.
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings, [str(w.message) for w in runtime_warnings]


def test_a_value_exceeding_max_width_names_the_range_not_a_truncation() -> None:
    """A state whose magnitude alone needs more integer bits than `--max-width`
    allows must error naming that, not silently truncate."""
    builder = lambda: _ranged_graph(FuzzLeaky, decay=0.5)  # noqa: E731

    with pytest.raises(NircastError) as caught:
        _plan(builder, domain="fixed", max_width=2)
    assert caught.value.code == "max-width-exceeded"
    assert "exceeding --max-width 2" in str(caught.value)


# -- the declared-range= escape hatch, both directions -------------------------------


def test_declaring_range_unblocks_an_otherwise_unbounded_state() -> None:
    """A declared `range=` gets the same dynamics past range inference, and compiles.

    The declared range becomes the state's saturating clip.
    """
    builder = lambda: _ranged_graph(FuzzNonLeakyDeclared)  # noqa: E731
    plan = _plan(builder, domain="fixed")
    assert plan.populations[0].state_clip["v"] == (-50 * 256, 50 * 256)


def test_a_disjoint_declared_range_is_provably_violated() -> None:
    """A declared `range=` disjoint from the inferred bound is a bug in the user's
    assertion.

    Caught regardless of domain: unlike the other range checks, this one does not depend
    on needing a word length.
    """
    builder = lambda: _ranged_graph(FuzzWronglyDeclared, decay=0.5)  # noqa: E731

    with pytest.raises(NircastError) as caught:
        _plan(builder, domain="float64")
    assert caught.value.code == "range-violated"


# -- division and product-width diagnostics -------------------------------------


class FuzzDivByInput(NonSpikingPrimitive):
    """`1/x` with `x` fed from a boundary: no state, so the divisor's range is the
    boundary's.
    """

    x = nirx.InputPort()

    def step(self) -> None:
        self.output = 1.0 / self.x


class FuzzModByPositiveInput(NonSpikingPrimitive):
    """`x % 3`, with `x` from a strictly positive boundary.

    The divisor is the constant `3`, whose interval never contains zero, so this must
    stay silent even though the primitive divides.
    """

    x = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.output = self.x % 3


def test_divide_by_zero_range_warns_when_the_divisor_spans_zero() -> None:
    """`_ranged_graph`'s boundary declares range [-1, 1], which contains zero.

    `divide`'s transfer function computes the unbounded result the message reports.
    """
    builder = lambda: _ranged_graph(FuzzDivByInput)  # noqa: E731
    with pytest.warns(NircastWarning, match="divide-by-zero-range"):
        _plan(builder)


def test_divide_by_zero_range_stays_silent_when_the_divisor_cannot_be_zero() -> None:
    """A `mod` by the constant `3` never warns; the divisor inspected is `3`, not `x`.
    """
    builder = lambda: _ranged_graph(FuzzModByPositiveInput)  # noqa: E731
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _plan(builder)
    assert not any("divide-by-zero-range" in str(w.message) for w in caught)


def test_divide_by_zero_range_fires_regardless_of_domain() -> None:
    """Not gated on a finite word length: `float64` can divide by zero at runtime too.
    """
    builder = lambda: _ranged_graph(FuzzDivByInput)  # noqa: E731
    with pytest.warns(NircastWarning, match="divide-by-zero-range"):
        _plan(builder, domain="float64")


class FuzzIntSquare(NonSpikingPrimitive):
    """An int-declared state fed from an int-declared boundary, then squared.

    The product needs about twice the boundary's integer bits, which is the width
    `_check_multiply_widths` prices.
    """

    v = nirx.State(dtype=int, init=0)
    x = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.v = self.x
        self.output = self.v * self.v


def test_multiply_product_width_is_checked_against_max_width() -> None:
    """Squaring a wide boundary past `--max-width` errors naming the product, not
    wrapping.
    """

    def builder() -> nir.NIRGraph:
        return nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1])},
                    metadata={
                        "nirx.dtype": "int",
                        "nirx.range": np.array([-1000.0, 1000.0]),
                    },
                ),
                "n1": FuzzIntSquare(shape=(1,)),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )

    # -1000..1000 needs 10 integer bits; squared needs ~20, over 12.
    with pytest.raises(NircastError) as caught:
        _plan(builder, domain="fixed", max_width=12)
    assert caught.value.code == "max-width-exceeded"
    assert "multiply" in str(caught.value)


def test_multiply_product_width_is_silent_when_it_fits() -> None:
    def builder() -> nir.NIRGraph:
        return nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1])},
                    metadata={
                        "nirx.dtype": "int", "nirx.range": np.array([-4.0, 4.0]),
                    },
                ),
                "n1": FuzzIntSquare(shape=(1,)),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _plan(builder, domain="fixed", max_width=32)
    assert not any("max-width-exceeded" in str(w.message) for w in caught)


class FuzzPassthrough(NonSpikingPrimitive):
    """A real-valued no-op body: no `mul` node and no `State`.

    The only width hazard reaching it is its input port, which isolates the
    connection-matrix accumulator check (`_check_matrix_widths`) from
    `_check_multiply_widths` and the per-state check.
    """

    x = nirx.InputPort()

    def step(self) -> None:
        self.output = self.x


def _matrix_fed_graph(weight: np.ndarray, bound: float) -> nir.NIRGraph:
    n = weight.shape[0]
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([n])},
                metadata={
                    "nirx.dtype": "real", "nirx.range": np.array([-bound, bound]),
                },
            ),
            "w": nir.Affine(weight=weight, bias=np.zeros(n)),
            "n1": FuzzPassthrough(shape=(n,)),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "w"), ("w", "n1"), ("n1", "output")],
    )


def test_matrix_accumulator_width_is_checked_against_max_width() -> None:
    """A connection matrix's accumulated dot product (pre-truncation, scale `2f`) is
    checked.

    `_check_multiply_widths` only walks a primitive body's `mul` nodes, and
    `FuzzPassthrough` has none. A dense, off-diagonal weight row over this boundary
    needs more than the 20 bits allowed here once `2 * frac_bits` (16, at the default
    `--frac-bits 8`) is added.
    """
    weight = np.array([[3.0, 2.0], [1.0, 3.0]])
    builder = lambda: _matrix_fed_graph(weight, bound=100.0)  # noqa: E731

    with pytest.raises(NircastError) as caught:
        _plan(builder, domain="fixed", max_width=20)
    assert caught.value.code == "max-width-exceeded"
    assert "connection matrix" in str(caught.value)


def test_matrix_accumulator_width_is_silent_when_it_fits() -> None:
    weight = np.array([[3.0, 2.0], [1.0, 3.0]])
    builder = lambda: _matrix_fed_graph(weight, bound=100.0)  # noqa: E731

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _plan(builder, domain="fixed", max_width=32)
    assert not any("max-width-exceeded" in str(w.message) for w in caught)


def test_matrix_accumulator_width_check_is_silent_under_float64() -> None:
    """Gated on `needs_width`: a `float64` build has no word length, so an enormous
    matrix row must not raise.
    """
    weight = np.array([[3.0, 2.0], [1.0, 3.0]])
    builder = lambda: _matrix_fed_graph(weight, bound=100.0)  # noqa: E731
    _plan(builder, domain="float64")  # must not raise


def test_matrix_accumulator_width_check_ignores_native_integer_destinations() -> None:
    """A native-integer destination is skipped by the matrix width check.

    It is forced to `frac_bits=0`, so the truncating shift the check exists for is a
    no-op; `is_native_integer` routes it out before `_matrix_bound` is called.
    """

    class FuzzIntPassthrough(NonSpikingPrimitive):
        x = nirx.InputPort(dtype=int)

        def step(self) -> None:
            self.output = self.x

    def builder() -> nir.NIRGraph:
        return nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([2])},
                    metadata={
                        "nirx.dtype": "int",
                        "nirx.range": np.array([-100.0, 100.0]),
                    },
                ),
                "w": nir.Affine(
                    weight=np.array([[3.0, 2.0], [1.0, 3.0]]), bias=np.zeros(2),
                ),
                "n1": FuzzIntPassthrough(shape=(2,)),
                "output": nir.Output(output_type={"output": np.array([2])}),
            },
            edges=[("input", "w"), ("w", "n1"), ("n1", "output")],
        )

    _plan(builder, domain="fixed", max_width=20)  # must not raise


def test_boundary_missing_dtype_is_unbounded_boundary_too() -> None:
    """A boundary with a declared `range=` but no `dtype=` still cannot be sized."""

    def builder() -> nir.NIRGraph:
        return nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([4])},
                    metadata={"nirx.range": np.array([-1.0, 1.0])},
                ),
                "n1": FuzzLeaky(shape=(4,), decay=0.5),
                "output": nir.Output(output_type={"output": np.array([4])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )

    with pytest.raises(NircastError) as caught:
        _plan(builder, domain="fixed")
    assert caught.value.code == "unbounded-boundary"
    assert "dtype" in str(caught.value)
