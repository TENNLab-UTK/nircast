"""`domain='fixed'` under native-integer auto-detection.

The closed-form corpus matches exactly in `int` mode, and results are bit-identical
across strategies, batch sizes, and machines. `IntegerLIF` (no fractional bits, no
rounding, no scaling factor) anchors every claim here.

Four groups. Compiles and agrees with `float64`: a native-integer primitive has nothing
for the two domains to disagree about, so output must be bit-identical. Array and scalar
agree, in the exact `int`/`fixed` column. The saturating-register pattern: a boundary
and a declared-`range=` state, both clipped and agreeing across strategies, plus the
output-aliases-state case where clip placement matters. Mixed graphs of native-integer
and matrix-fed real-valued populations.
"""

from __future__ import annotations

from pathlib import Path

import nir
import nirx
import numpy as np
from nirx.library import IntegerLIF
from nirx.primitives.dsl import NonSpikingPrimitive
from nirx.semantics import resolve

from nircast.diagnostics import collect
from nircast.ir.populations import PopulationGraph
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.python.lower import lower
from tests.test_target_python import _compile


def _normalized(builder: nir.NIRGraph) -> PopulationGraph:
    with collect():
        return normalize(import_graph(builder))


def _integer_lif_graph(n: int = 8) -> PopulationGraph:
    """One `IntegerLIF` population, fed from a boundary wide enough that its declared
    range, not `--max-width`, is the binding constraint.
    """
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])},
                    metadata={
                        "nirx.dtype": "int",
                        "nirx.range": np.array([-64.0, 64.0]),
                    },
                ),
                "n1": IntegerLIF(
                    shape=(n,), leak_shift=1, v_th=np.full(n, 64), v_reset=0,
                ),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )
    )


def _random_int_inputs(
    n: int, steps: int, batch: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(-64, 65, size=(steps, n, batch))


# -- compiles, and agrees with float64 --------------------------------------------


def test_native_integer_compiles_under_fixed(tmp_path: Path) -> None:
    _compile(_integer_lif_graph(), tmp_path, domain="fixed")


def test_native_integer_matches_float64_bit_for_bit(tmp_path: Path) -> None:
    """No fractional bits, truncation or rounding, so the two artifacts compute
    identically, not merely within tolerance.
    """
    graph = _integer_lif_graph()
    sim_fixed = _compile(graph, tmp_path / "fixed", domain="fixed")
    sim_float = _compile(graph, tmp_path / "float", domain="float64")

    inputs = _random_int_inputs(8, 50, 1, seed=0)
    out_fixed = sim_fixed.run({"input": inputs}, reset=True)
    out_float = sim_float.run({"input": inputs}, reset=True)
    np.testing.assert_array_equal(out_fixed["output"], out_float["output"])


# -- array and scalar agree, exactly -----------------------------------------


def test_array_and_scalar_agree_under_fixed(tmp_path: Path) -> None:
    graph = _integer_lif_graph()
    sim_array = _compile(graph, tmp_path / "array", domain="fixed",
                          strategy_overrides={"*": "array"})
    sim_scalar = _compile(graph, tmp_path / "scalar", domain="fixed",
                           strategy_overrides={"*": "scalar"})

    inputs = _random_int_inputs(8, 50, 1, seed=1)
    out_array = sim_array.run({"input": inputs}, reset=True)
    out_scalar = sim_scalar.run({"input": inputs}, reset=True)
    np.testing.assert_array_equal(out_array["output"], out_scalar["output"])


def test_agrees_across_batch_sizes(tmp_path: Path) -> None:
    """B=1 and every column of B=4 fed the same stream agree exactly."""
    graph = _integer_lif_graph()
    single = _compile(graph, tmp_path / "b1", domain="fixed", batch=1)
    batched = _compile(graph, tmp_path / "b4", domain="fixed", batch=4)

    stream = _random_int_inputs(8, 30, 1, seed=2)
    wide = np.repeat(stream, 4, axis=2)
    out_single = single.run({"input": stream}, reset=True)
    out_batched = batched.run({"input": wide}, reset=True)
    for column in range(4):
        np.testing.assert_array_equal(
            out_single["output"][:, :, 0], out_batched["output"][:, :, column]
        )


# -- the saturating-register pattern -------------------------------------


def test_boundary_saturates_at_its_declared_range(tmp_path: Path) -> None:
    """An input outside the boundary's declared range saturates rather than carrying the
    raw value in a wider `int64` container; array and scalar must agree on the clamp.
    """
    graph = _integer_lif_graph(n=1)
    sim_array = _compile(graph, tmp_path / "array", domain="fixed",
                          strategy_overrides={"*": "array"})
    sim_scalar = _compile(graph, tmp_path / "scalar", domain="fixed",
                           strategy_overrides={"*": "scalar"})

    for sim in (sim_array, sim_scalar):
        sim.reset()
        sim.step({"input": [999]})
        np.testing.assert_array_equal(sim._o_bd0, [[64]])
        sim.reset()
        sim.step({"input": [-999]})
        np.testing.assert_array_equal(sim._o_bd0, [[-64]])


class RangedCounter(NonSpikingPrimitive):
    """A declared-`range=` state whose output reads the value the state commits.

    This aliasing makes clip placement a correctness question, not just whether a clip
    exists.
    """

    v = nirx.State(dtype=int, init=0, range=(-10, 10))
    i = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.v = self.v + self.i
        self.output = self.v


def _ranged_counter_graph() -> PopulationGraph:
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1])},
                    metadata={
                        "nirx.dtype": "int",
                        "nirx.range": np.array([-1000.0, 1000.0]),
                    },
                ),
                "n1": RangedCounter(shape=(1,)),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )
    )


def test_declared_state_range_saturates_and_output_sees_it(tmp_path: Path) -> None:
    """`self.output = self.v` must see the clipped value.

    If the clip ran after the output was copied, the output would see the unclipped
    value while the next timestep's state read the clipped one.
    """
    graph = _ranged_counter_graph()
    sim_array = _compile(graph, tmp_path / "array", domain="fixed", max_width=16,
                          strategy_overrides={"*": "array"})
    sim_scalar = _compile(graph, tmp_path / "scalar", domain="fixed", max_width=16,
                           strategy_overrides={"*": "scalar"})

    for sim in (sim_array, sim_scalar):
        sim.reset()
        out = sim.step({"input": [999]})
        np.testing.assert_array_equal(out["output"], [[10]])
        # A second full-scale push should hold at the ceiling, not climb past it.
        out = sim.step({"input": [999]})
        np.testing.assert_array_equal(out["output"], [[10]])
        out = sim.step({"input": [-999]})
        np.testing.assert_array_equal(out["output"], [[-10]])


def test_no_clip_survives_when_nothing_is_declared() -> None:
    """`IntegerLIF` declares no `range=`, so `state_clip` is empty: saturation is
    opt-in.
    """
    plan = lower(
        _integer_lif_graph(), CompileConfig(domain="fixed", use_calibration=False)
    )
    assert all(not p.state_clip for p in plan.populations)


# -- matrix-fed populations ----------------------------------------------------------


def test_a_real_declared_primitive_behind_a_matrix_compiles_under_fixed(
    tmp_path: Path,
) -> None:
    """A `LIF` reached through a weighted `Affine` compiles under generic fixed<w,f>.

    `lower.py::_weights`/`_matrix_kernel` quantize the matrix's `data`/`bias` and
    `emit.py` truncates the accumulated dot product back to scale `f`.
    `test_fixed_domain.py`'s matrix-fed oracle tests carry the bit-exact claim.
    """
    lif = resolve("nir")["LIF"]
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1])},
                    metadata={
                        "nirx.dtype": "real", "nirx.range": np.array([-1.0, 1.0]),
                    },
                ),
                "w": nir.Affine(weight=np.eye(1), bias=np.zeros(1)),
                "n1": lif(
                    shape=(1,), tau=np.full(1, 20.0), r=np.ones(1),
                    v_leak=np.zeros(1), v_threshold=np.ones(1), v_reset=np.zeros(1),
                ),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", "w"), ("w", "n1"), ("n1", "output")],
        )
    )

    sim = _compile(graph, tmp_path, domain="fixed")
    out = sim.step({"input": [0.5]})
    assert out["output"].dtype == np.float64


def test_a_mixed_native_int_and_matrix_fed_generic_fixed_graph_compiles(
    tmp_path: Path,
) -> None:
    """A native-integer population beside a matrix-fed real-valued one: both compile.

    The native-integer half stays bit-identical to `float64`, and the matrix-fed half
    realizes as scaled `int64`. Detection is per primitive, so each population is
    decided independently.
    """
    lif = resolve("nir")["LIF"]
    graph = _normalized(
        nir.NIRGraph(
            nodes={
                "int_in": nir.Input(
                    input_type={"input": np.array([1])},
                    metadata={
                        "nirx.dtype": "int",
                        "nirx.range": np.array([-64.0, 64.0]),
                    },
                ),
                "int_lif": IntegerLIF(
                    shape=(1,), leak_shift=1, v_th=[64], v_reset=0,
                ),
                "int_out": nir.Output(output_type={"output": np.array([1])}),
                "real_in": nir.Input(
                    input_type={"input": np.array([1])},
                    metadata={
                        "nirx.dtype": "real", "nirx.range": np.array([-1.0, 1.0]),
                    },
                ),
                "w": nir.Affine(weight=np.eye(1), bias=np.zeros(1)),
                "real_lif": lif(
                    shape=(1,), tau=np.full(1, 20.0), r=np.ones(1),
                    v_leak=np.zeros(1), v_threshold=np.ones(1), v_reset=np.zeros(1),
                ),
                "real_out": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[
                ("int_in", "int_lif"), ("int_lif", "int_out"),
                ("real_in", "w"), ("w", "real_lif"), ("real_lif", "real_out"),
            ],
        )
    )

    sim_fixed = _compile(graph, tmp_path / "fixed", domain="fixed")
    sim_float = _compile(graph, tmp_path / "float64", domain="float64")

    inputs = {"int_in": [3], "real_in": [0.5]}
    out_fixed = sim_fixed.step(inputs)
    out_float = sim_float.step(inputs)
    # Only the native-integer half is held to bit-for-bit agreement; the matrix-fed real
    # half is quantized.
    np.testing.assert_array_equal(out_fixed["int_out"], out_float["int_out"])
    assert out_fixed["real_out"].dtype == np.float64
