"""`arch="cores"` lowering and its `VerilogPlan` fields.

Structure only: the plan is printable, diffable and assertable with no execution.
Values are checked in `test_verilog_interp_cores.py`. Reuses `test_verilog_lower.py`'s
graph builders and `_config`.
"""

from __future__ import annotations

from pathlib import Path

import nir
import nirx
import numpy as np
import pytest

from nircast.diagnostics import NircastError, collect
from nircast.ir.populations import MatrixStage, PopulationGraph
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import (
    ConvWeightMemory,
    CSRWeightMemory,
    EventWeightMemory,
    VerilogPlan,
    WeightMemory,
)
from nircast.targets.verilog.structure import history_realization_by_source
from tests.test_verilog_interp import _recurrent_two_population_graph
from tests.test_verilog_lower import (
    FRAC_BITS,
    SCALE,
    _alif_graph,
    _config,
    _conv_lif_graph,
    _delayed_lif_graph,
    _integer_lif_graph,
    _lif_graph,
    _matrix_lif_graph,
    _matrix_output_lif_graph,
    _pool_matrix_lif_graph,
    _real_boundary,
    _sparse_matrix_lif_graph,
)


def _normalized(graph: nir.NIRGraph) -> PopulationGraph:
    with collect():
        return normalize(import_graph(graph))


def _two_population_graph(n1: int = 6, n2: int = 2) -> PopulationGraph:
    """Two independent, differently-sized populations fed by their own dense matrices:
    `n1`'s larger fan-in should pull most of a shared `--cores` budget, while `n2` still
    gets its guaranteed minimum. Two different primitives (`LIF`, `ALIF`), because two
    same-primitive populations at the same level fuse into one."""
    from nirx.library import ALIF

    rng = np.random.default_rng(0)
    w1 = rng.normal(size=(n1, n1)) / np.sqrt(n1)
    w2 = rng.normal(size=(n2, n2)) / np.sqrt(n2)
    return _normalized(
        nirx.NIRGraph(
            nodes={
                "in1": nirx.Input(
                    input_type={"input": np.array([n1])}, metadata=_real_boundary(n1)
                ),
                "w1": nirx.Affine(weight=w1, bias=np.zeros(n1)),
                "lif1": nir.LIF(
                    tau=np.full(n1, 10.0), r=np.ones(n1), v_leak=np.zeros(n1),
                    v_threshold=np.ones(n1),
                ),
                "out1": nirx.Output(output_type={"output": np.array([n1])}),
                "in2": nirx.Input(
                    input_type={"input": np.array([n2])}, metadata=_real_boundary(n2)
                ),
                "w2": nirx.Affine(weight=w2, bias=np.zeros(n2)),
                "alif2": ALIF(
                    tau=20.0, tau_a=200.0, v_th=np.linspace(0.5, 1.5, n2), beta=0.1,
                ),
                "out2": nirx.Output(output_type={"output": np.array([n2])}),
            },
            edges=[
                ("in1", "w1"), ("w1", "lif1"), ("lif1", "out1"),
                ("in2", "w2"), ("w2", "alif2"), ("alif2", "out2"),
            ],
        )
    )


def _conv_and_light_matrix_graph(
    in_shape: tuple[int, int, int] = (1, 4, 4), out_channels: int = 2,
    n_light: int = 3,
) -> PopulationGraph:
    """A conv-fed population alongside a much smaller dense-matrix-fed one.
    `_population_workload` must charge the conv population its per-row gather cost
    (kernel-walk cycles, `structure.py::_memory_row_cycles`), or the shared budget's
    proportional remainder all goes to the small matrix population. `LIF`/`ALIF` keep
    the two populations from fusing."""
    from nirx.library import ALIF

    rng = np.random.default_rng(21)
    out_shape = (out_channels, *in_shape[1:])
    weight = rng.normal(size=(out_channels, in_shape[0], 3, 3)) * 0.3
    bias = rng.normal(size=(out_channels,)) * 0.1
    w_light = rng.normal(size=(n_light, n_light)) / np.sqrt(n_light)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "in_conv": nir.Input(
                    input_type={"input": np.array(in_shape)},
                    metadata=_real_boundary(int(np.prod(in_shape))),
                ),
                "conv": nir.Conv2d(
                    input_shape=in_shape[1:], weight=weight, bias=bias, stride=1,
                    padding=1, dilation=1, groups=1,
                ),
                "lif_conv": nir.LIF(
                    tau=np.full(out_shape, 10.0), r=np.ones(out_shape),
                    v_leak=np.zeros(out_shape), v_threshold=np.full(out_shape, 0.3),
                ),
                "out_conv": nir.Output(output_type={"output": np.array(out_shape)}),
                "in_light": nirx.Input(
                    input_type={"input": np.array([n_light])},
                    metadata=_real_boundary(n_light),
                ),
                "w_light": nirx.Affine(weight=w_light, bias=np.zeros(n_light)),
                "alif_light": ALIF(
                    tau=20.0, tau_a=200.0, v_th=np.linspace(0.5, 1.5, n_light),
                    beta=0.1,
                ),
                "out_light": nirx.Output(
                    output_type={"output": np.array([n_light])}
                ),
            },
            edges=[
                ("in_conv", "conv"), ("conv", "lif_conv"), ("lif_conv", "out_conv"),
                ("in_light", "w_light"), ("w_light", "alif_light"),
                ("alif_light", "out_light"),
            ],
        )
    )


class RangedCounter(nirx.NonSpikingPrimitive):
    """`test_verilog_interp.py`'s fixture widened to `n` neurons: a declared-`range=`
    (no-leak) state whose output aliases the value the state commits, exercising
    `CorePlan.state_clip` and the `escape_bound` sizing of its register."""

    v = nirx.State(dtype=int, init=0, range=(-10, 10))
    i = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.v = self.v + self.i
        self.output = self.v


def _ranged_counter_graph(n: int = 4) -> PopulationGraph:
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])},
                    metadata={
                        "nirx.dtype": "int",
                        "nirx.range": np.array([-1000, 1000]),
                    },
                ),
                "n1": RangedCounter(shape=(n,)),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "n1"), ("n1", "output")],
        )
    )


def _event_matrix_between_populations_graph(
    n1: int = 3, n2: int = 2,
) -> PopulationGraph:
    """`Input -> LIF1 -> Affine(weight) -> LIF2 -> Output`: a population source
    (`lif1`'s binary `fired`) feeding a `MatrixStage`. Event-driven traversal has
    nothing to scatter from a boundary source (`_source_is_event`, `lower.py`).
    Hand-built, small and irregular so the CSC transpose is easy to check against
    `WeightMemory`."""
    weight = np.zeros((n2, n1))
    weight[0, 0], weight[0, 2] = 0.5, -0.3
    weight[1, 1] = 0.4
    bias = np.array([0.1, -0.05])
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n1])}, metadata=_real_boundary(n1)
                ),
                "lif1": nir.LIF(
                    tau=np.full(n1, 10.0), r=np.ones(n1), v_leak=np.zeros(n1),
                    v_threshold=np.ones(n1),
                ),
                "w": nir.Affine(weight=weight, bias=bias),
                "lif2": nir.LIF(
                    tau=np.full(n2, 10.0), r=np.ones(n2), v_leak=np.zeros(n2),
                    v_threshold=np.ones(n2),
                ),
                "output": nir.Output(output_type={"output": np.array([n2])}),
            },
            edges=[
                ("input", "lif1"), ("lif1", "w"), ("w", "lif2"), ("lif2", "output"),
            ],
        )
    )


def _continuous_source_matrix_graph(n1: int = 3, n2: int = 2) -> PopulationGraph:
    """`Input -> LI -> Affine(weight) -> LIF -> Output`: `nir.LI` never spikes, so
    `classify_ports` returns `Sparsity.CONTINUOUS` and `_source_is_event` must refuse
    it."""
    weight = np.zeros((n2, n1))
    weight[0, 0], weight[0, 2] = 0.5, -0.3
    weight[1, 1] = 0.4
    bias = np.array([0.1, -0.05])
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n1])}, metadata=_real_boundary(n1)
                ),
                "li": nir.LI(
                    tau=np.full(n1, 10.0), r=np.ones(n1), v_leak=np.zeros(n1),
                ),
                "w": nir.Affine(weight=weight, bias=bias),
                "lif": nir.LIF(
                    tau=np.full(n2, 10.0), r=np.ones(n2), v_leak=np.zeros(n2),
                    v_threshold=np.ones(n2),
                ),
                "output": nir.Output(output_type={"output": np.array([n2])}),
            },
            edges=[("input", "li"), ("li", "w"), ("w", "lif"), ("lif", "output")],
        )
    )


# -- option checking -----------------------------------------------------------------


def test_cores_requires_a_positive_core_count() -> None:
    graph = _lif_graph()
    with pytest.raises(NircastError, match="unsupported-option"):
        lower(graph, _config(), arch="cores", cores=None)
    with pytest.raises(NircastError, match="unsupported-option"):
        lower(graph, _config(), arch="cores", cores=0)


def test_unknown_arch_is_refused() -> None:
    graph = _lif_graph()
    with pytest.raises(NircastError, match="unsupported-option"):
        lower(graph, _config(), arch="quantum")


# -- partitioning ----------------------------------------------------------------------


def test_cores_partition_the_population_contiguously_with_no_gaps() -> None:
    graph = _lif_graph(n=7)
    plan = lower(graph, _config(), arch="cores", cores=3)
    cores = sorted(plan.cores, key=lambda c: c.start)
    assert [(c.start, c.n) for c in cores] == [(0, 3), (3, 2), (5, 2)]
    assert sum(c.n for c in cores) == 7
    assert plan.neurons == ()


def test_more_cores_than_neurons_drops_the_excess_not_idle_cores() -> None:
    graph = _lif_graph(n=2)
    plan = lower(graph, _config(), arch="cores", cores=5)
    assert len(plan.cores) == 2
    assert sum(c.n for c in plan.cores) == 2


def test_spatial_plan_has_no_cores() -> None:
    graph = _lif_graph(n=3)
    plan = lower(graph, _config())
    assert plan.cores == ()
    assert len(plan.neurons) == 3


# -- allocation -------------------------------------------------------------------


def test_allocation_favors_the_heavier_population_but_guarantees_one_each() -> None:
    graph = _two_population_graph(n1=6, n2=2)
    plan = lower(graph, _config(), arch="cores", cores=4)
    by_pop: dict[str, int] = {}
    for core in plan.cores:
        by_pop[core.population] = by_pop.get(core.population, 0) + 1
    # Identify populations by neuron count rather than id text.
    counts = {
        pid: sum(c.n for c in plan.cores if c.population == pid) for pid in by_pop
    }
    heavy = max(counts, key=lambda pid: counts[pid])
    light = min(counts, key=lambda pid: counts[pid])
    assert counts[heavy] == 6 and counts[light] == 2
    assert by_pop[light] == 1  # guaranteed minimum, no workload-proportional share
    assert by_pop[heavy] >= by_pop[light]
    assert sum(by_pop.values()) == 4


def test_conv_population_receives_the_bulk_of_extra_cores() -> None:
    """`_population_workload` charges a bare conv block its kernel-walk cost, so a
    conv-fed population competes for the shared `--cores` remainder; at zero cost the
    light matrix population would absorb it all."""
    graph = _conv_and_light_matrix_graph(
        in_shape=(1, 4, 4), out_channels=2, n_light=3,
    )
    plan = lower(graph, _config(), arch="cores", cores=6)
    by_pop: dict[str, int] = {}
    for core in plan.cores:
        by_pop[core.population] = by_pop.get(core.population, 0) + 1
    counts = {
        pid: sum(c.n for c in plan.cores if c.population == pid) for pid in by_pop
    }
    conv_pop = next(pid for pid, n in counts.items() if n == 2 * 4 * 4)
    light_pop = next(pid for pid, n in counts.items() if n == 3)
    assert by_pop[light_pop] == 1  # guaranteed minimum, no workload-proportional share
    assert by_pop[conv_pop] > by_pop[light_pop]
    assert sum(by_pop.values()) == 6


def test_allocation_raises_when_budget_cannot_cover_one_core_each() -> None:
    graph = _two_population_graph(n1=6, n2=2)
    with pytest.raises(NircastError, match="unsupported-option"):
        lower(graph, _config(), arch="cores", cores=1)


def test_per_population_override_is_pulled_out_of_the_shared_budget() -> None:
    graph = _two_population_graph(n1=6, n2=2)
    light_id = next(p.id for p in graph.populations if p.n == 2)
    heavy_id = next(p.id for p in graph.populations if p.n == 6)
    plan = lower(
        graph, _config(), arch="cores", cores=3, core_overrides={light_id: 1}
    )
    light_cores = [c for c in plan.cores if c.population == light_id]
    heavy_cores = [c for c in plan.cores if c.population == heavy_id]
    assert len(light_cores) == 1
    # The override consumed exactly 1 of the 3-core budget, leaving 2 for the heavy
    # population rather than splitting the whole budget proportionally over both.
    assert len(heavy_cores) == 2


def test_a_zero_or_negative_override_is_refused() -> None:
    graph = _two_population_graph()
    light_id = next(p.id for p in graph.populations if p.n == 2)
    with pytest.raises(NircastError, match="unsupported-option"):
        lower(graph, _config(), arch="cores", cores=4, core_overrides={light_id: 0})


# -- shared datapath ---------------------------------------------------------------


def test_every_core_of_a_population_shares_one_ast_object() -> None:
    """Every core serving one population shares the identical population-level AST; no
    per-neuron fold, unlike spatial mode."""
    graph = _lif_graph(n=6)
    plan = lower(graph, _config(), arch="cores", cores=3)
    asts = {id(c.ast) for c in plan.cores}
    assert len(asts) == 1


def test_uniform_parameters_are_still_folded_to_literals() -> None:
    graph = _lif_graph(n=4)
    plan = lower(graph, _config(), arch="cores", cores=2)
    for core in plan.cores:
        assert all(node.op != "param" for node in core.ast.values)
        assert core.param_memory == {}


def test_per_neuron_varying_parameters_become_param_memory_not_a_fold() -> None:
    """Per-neuron-varying parameters (`v_th` in `ALIF`) become per-neuron parameter
    memory in core mode, not per-neuron literals."""
    graph = _alif_graph(n=4)
    plan = lower(graph, _config(), arch="cores", cores=2)
    cores = [c for c in plan.cores if c.population.startswith("nirx.alif")]
    assert cores
    for core in cores:
        assert any(
            node.op == "param" and node.name == "v_th" for node in core.ast.values
        )
        assert "v_th" in core.param_memory
        assert len(core.param_memory["v_th"].values) == core.n
    expected = np.linspace(0.5, 1.5, 4)
    got = {}
    for core in sorted(cores, key=lambda c: c.start):
        for i, v in enumerate(core.param_memory["v_th"].values):
            got[core.start + i] = v
    for i in range(4):
        assert got[i] == pytest.approx(expected[i])


# -- weight memory (dense-scan) -------------------------------------------------------


def test_weight_memory_is_dense_and_matches_the_quantized_weight_matrix() -> None:
    n = 5
    graph = _matrix_lif_graph(n=n)
    plan = lower(graph, _config(), arch="cores", cores=2)
    block = next(
        b for b in graph.blocks if b.dst.startswith("nir.lif") and b.stages
    )
    matrix = block.stages[0]
    assert isinstance(matrix, MatrixStage)
    dense = np.zeros((n, n))
    for row in range(matrix.n_out):
        for e in range(int(matrix.indptr[row]), int(matrix.indptr[row + 1])):
            dense[row, int(matrix.indices[e])] = matrix.data[e]
    lif_cores = [c for c in plan.cores if c.population.startswith("nir.lif")]
    assert lif_cores
    for core in lif_cores:
        memories = core.weight_memory["input"]
        assert len(memories) == 1
        memory = memories[0]
        assert isinstance(memory, WeightMemory)  # dense-scan, the default (no --pin)
        assert memory.source_width == n  # no delay: source_width == source_n
        assert memory.frac_bits == FRAC_BITS
        assert len(memory.weights) == core.n
        for local_row in range(core.n):
            global_row = core.start + local_row
            for col in range(n):
                expected = round(float(dense[global_row, col]) * SCALE)
                assert memory.weights[local_row][col] == expected


def test_weight_memory_stores_explicit_zeros_dense_never_drops_a_column() -> None:
    """Dense-scan keeps every column, zero or not, unlike spatial mode's `FanInGroup`,
    which drops a zero-weight connection."""
    n = 4
    graph = _matrix_lif_graph(n=n)
    plan = lower(graph, _config(), arch="cores", cores=1)
    core = next(c for c in plan.cores if c.population.startswith("nir.lif"))
    memory = core.weight_memory["input"][0]
    assert isinstance(memory, WeightMemory)  # dense-scan, the default (no --pin)
    for row in memory.weights:
        assert len(row) == n  # every column present, dense


def test_identity_connections_cost_no_memory() -> None:
    graph = _lif_graph(n=4)
    plan = lower(graph, _config(), arch="cores", cores=2)
    for core in plan.cores:
        assert core.weight_memory.get("input", ()) == ()
        wired = core.wired_fan_in["input"]
        assert len(wired) == core.n
        for fan_in in wired:
            assert len(fan_in.groups) == 1
            group = fan_in.groups[0]
            assert len(group.terms) == 1
            assert group.terms[0].weight == 1


def test_axonal_delay_folds_into_the_index_space_per_core() -> None:
    n, delay = 6, 3
    graph = _delayed_lif_graph(n=n, delay=delay)
    plan = lower(graph, _config(), arch="cores", cores=2)
    lif_cores = sorted(
        (c for c in plan.cores if c.population.startswith("nir.lif")),
        key=lambda c: c.start,
    )
    for core in lif_cores:
        wired = core.wired_fan_in["input"]
        for local_row, fan_in in enumerate(wired):
            term = fan_in.groups[0].terms[0]
            global_row = core.start + local_row
            assert term.index == delay * n + global_row


def test_native_integer_weights_are_not_quantized_in_core_mode() -> None:
    graph = _integer_lif_graph(n=4)
    plan = lower(graph, _config(), arch="cores", cores=2)
    boundary = next(b for b in plan.boundaries if b.kind == "input")
    assert boundary.frac_bits == 0
    cores = [c for c in plan.cores if c.population.startswith("nirx.integer_lif")]
    for core in cores:
        assert core.weight_memory.get("i", ()) == ()
        for fan_in in core.wired_fan_in["i"]:
            assert fan_in.groups[0].terms[0].weight == 1
            assert fan_in.groups[0].frac_bits == 0


# -- init and state clip -------------------------------------------------------------


def test_uniform_init_is_a_single_literal() -> None:
    graph = _lif_graph(n=5)
    plan = lower(graph, _config(), arch="cores", cores=2)
    for core in plan.cores:
        for value in core.init.values():
            assert not isinstance(value, tuple)


def test_state_clip_is_recorded_per_core() -> None:
    graph = _ranged_counter_graph(n=4)
    plan = lower(graph, _config(domain="fixed", frac_bits=0), arch="cores", cores=2)
    for core in plan.cores:
        assert "v" in core.state_clip
        assert core.state_clip["v"] == (-10, 10)
        # The aliased output ("self.output = self.v") reuses the state's resolved width
        # instead of failing on the escape-hatch bound, like spatial mode's
        # `alias_width`.
        assert core.output_widths["output"] == core.state_widths["v"]


# -- probes ----------------------------------------------------------------------------


def test_a_probed_state_survives_in_every_core_it_appears_in() -> None:
    graph = _lif_graph(n=4)
    population_id = graph.populations[0].id
    plan = lower(
        graph, _config(probes=("lif.v",)), arch="cores", cores=2
    )
    cores = [c for c in plan.cores if c.population == population_id]
    assert cores
    for core in cores:
        assert "v" in core.probed
        assert "v" in {decl.name for decl in core.ast.state}


# -- history (shared with spatial mode, population-level) ------------------------------


def test_history_depth_and_width_match_spatial_mode() -> None:
    """History belongs to the source population, not its realization:
    `history_for_population` is the same for both `arch` values."""
    n, delay = 4, 3
    graph = _delayed_lif_graph(n=n, delay=delay)
    spatial_plan = lower(graph, _config())
    cores_plan = lower(graph, _config(), arch="cores", cores=2)
    spatial_history = {h.source: (h.depth, h.width) for h in spatial_plan.history}
    cores_history = {h.source: (h.depth, h.width) for h in cores_plan.history}
    assert spatial_history == cores_history


# -- printable, diffable, assertable without execution --------------------------------


def test_the_plan_is_json_serializable_and_deterministic() -> None:
    graph = _matrix_lif_graph()
    plan_a = lower(graph, _config(), arch="cores", cores=2)
    plan_b = lower(graph, _config(), arch="cores", cores=2)
    assert plan_a.to_json() == plan_b.to_json()


def _memory_kinds(plan: VerilogPlan) -> set[str]:
    return {
        type(m).__name__
        for core in plan.cores for ms in core.weight_memory.values() for m in ms
    }


def test_cores_mode_defaults_to_dense_scan() -> None:
    plan = lower(_matrix_lif_graph(), _config(), arch="cores", cores=2)
    assert _memory_kinds(plan) == {"WeightMemory"}


def test_a_csr_scan_pin_reaches_the_plan() -> None:
    from tests.test_verilog_lower import _sparse_matrix_lif_graph

    graph = _sparse_matrix_lif_graph()
    pinned = lower(
        graph, _config(strategy_overrides={"b0": "csr-scan"}), arch="cores", cores=1,
    )
    assert _memory_kinds(pinned) == {"CSRWeightMemory"}


# -- per-source spike-history realization ---------------------------------------
#
# The choice is `structure.py::history_realization_by_source`, computed from the
# finished plan.


def test_history_realization_defaults_to_memory_for_a_non_event_population() -> None:
    """`RangedCounter@L0` is a `NonSpikingPrimitive`, never event-classified, so the
    cores-mode default (`memory`) applies."""
    graph = _ranged_counter_graph()
    plan = lower(graph, _config(), arch="cores", cores=2)
    assert history_realization_by_source(plan) == {"RangedCounter@L0": "memory"}


def test_history_realization_stays_shift_register_for_an_event_population() -> None:
    """An event-classified population's history is already one bit, and the event
    scatter engine needs combinational whole-bus visibility a banked replica cannot
    give, so it stays `shift-register`."""
    graph = _event_matrix_between_populations_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=2,
    )
    choices = history_realization_by_source(plan)
    assert choices == {
        "nir.lif@L0": "shift-register", "nir.lif@L1": "shift-register",
    }


def test_history_realization_is_shift_register_unconditionally_in_spatial_mode() -> None:
    """`arch="spatial"` has no `"memory"` realization: every source is
    `"shift-register"` regardless of event classification or pin."""
    graph = _ranged_counter_graph()
    plan = lower(graph, _config(), arch="spatial")
    assert history_realization_by_source(plan) == {"RangedCounter@L0": "shift-register"}


def test_history_pin_overrides_the_cores_mode_default() -> None:
    graph = _ranged_counter_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"RangedCounter@L0": "shift-register"}),
        arch="cores", cores=2,
    )
    assert history_realization_by_source(plan) == {"RangedCounter@L0": "shift-register"}


def test_history_pin_rejects_an_unknown_strategy() -> None:
    """The bad pin is refused by `lower()` itself."""
    graph = _ranged_counter_graph()
    with pytest.raises(NircastError) as excinfo:
        lower(
            graph,
            _config(strategy_overrides={"RangedCounter@L0": "bogus"}),
            arch="cores", cores=2,
        )
    assert excinfo.value.code == "unknown-strategy"


def test_history_pin_rejects_memory_on_an_event_population() -> None:
    graph = _event_matrix_between_populations_graph()
    with pytest.raises(NircastError) as excinfo:
        lower(
            graph,
            _config(
                strategy_overrides={"nir.lif@L0": "memory"}, profile=_A_PROFILE,
            ),
            arch="cores", cores=2,
        )
    assert excinfo.value.code == "unsupported-stage-for-arch"


def test_history_pin_ignores_a_wildcard_meant_for_another_choice() -> None:
    """`'*'` is one wildcard key every `--pin` axis reads, so `'*=event-driven'` (meant
    for weight traversal) must not make the history realization raise. The wildcard is
    used only when it is a valid value for this axis and ignored otherwise, as in
    `_traversal_choice`."""
    graph = _event_matrix_between_populations_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=2,
    )
    assert history_realization_by_source(plan) == {
        "nir.lif@L0": "shift-register", "nir.lif@L1": "shift-register",
    }


def test_depth_still_reflects_levels_in_cores_mode() -> None:
    graph = _matrix_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=2)
    assert plan.depth == graph.depth


def test_resources_is_real_for_cores() -> None:
    """`lower()` fills `resources` for `arch="cores"`; the exact match against emitted
    RTL is in `tests/test_verilog_resources.py`."""
    graph = _lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=2)
    assert plan.resources.register_bits > 0
    assert plan.resources.memory_bits > 0
    assert plan.resources.memory_instances > 0


# -- convolution and pooling --------------------------------------------------


def _bare_pool_lif_graph(average: bool = True) -> PopulationGraph:
    """`Input -> LIF -> {Avg,Sum}Pool2d -> LIF -> Output`, no following matrix (the
    spatial fixture of `test_verilog_lower.py`, reused for cores mode).

    Both thresholds are `0.05` so `lif1` spikes and the pool has nonzero activity in
    the interp-level bit-exactness tests; the structural assertions do not depend on
    the threshold."""
    pool_node = (
        nir.AvgPool2d(
            kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
            padding=np.array([0, 0]),
        )
        if average
        else nir.SumPool2d(
            kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
            padding=np.array([0, 0]),
        )
    )
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([1, 4, 4])},
                    metadata=_real_boundary(16),
                ),
                "lif1": nir.LIF(
                    tau=np.full((1, 4, 4), 10.0), r=np.ones((1, 4, 4)),
                    v_leak=np.zeros((1, 4, 4)), v_threshold=np.full((1, 4, 4), 0.05),
                ),
                "pool": pool_node,
                "lif2": nir.LIF(
                    tau=np.full((1, 2, 2), 10.0), r=np.ones((1, 2, 2)),
                    v_leak=np.zeros((1, 2, 2)), v_threshold=np.full((1, 2, 2), 0.05),
                ),
                "output": nir.Output(output_type={"output": np.array([1, 2, 2])}),
            },
            edges=[
                ("input", "lif1"), ("lif1", "pool"), ("pool", "lif2"),
                ("lif2", "output"),
            ],
        )
    )


def test_arch_cores_accepts_a_bare_conv_stage() -> None:
    """A bare (unfused) `Conv2dStage` block lowers under `arch='cores'`."""
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=2)
    plan = lower(graph, _config(), arch="cores", cores=1)
    lif_cores = [c for c in plan.cores if c.population.startswith("nir.lif")]
    assert lif_cores
    for core in lif_cores:
        memories = core.weight_memory["input"]
        assert len(memories) == 1
        assert isinstance(memories[0], ConvWeightMemory)


def test_a_fused_pool_matrix_block_is_not_handled_as_a_bare_conv_block() -> None:
    """`_conv_weight_memories` skips a block containing a `MatrixStage` (that is
    `_weight_memories`'s job). The pool is promoted, so the core serving `lif2` reads it
    as an ordinary source through exactly one `WeightMemory`/`CSRWeightMemory`, never a
    `ConvWeightMemory`, and the pool needs its own `PoolPlan` core (`cores=3`)."""
    graph = _pool_matrix_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=3)
    lif2_cores = [c for c in plan.cores if c.population.endswith("@L1")]
    assert lif2_cores
    for core in lif2_cores:
        memories = core.weight_memory["input"]
        assert len(memories) == 1
        assert isinstance(memories[0], (WeightMemory, CSRWeightMemory))


def test_conv_weight_memory_every_row_has_the_fixed_kernel_size() -> None:
    """Every row gets exactly `kernel_size` gather cycles regardless of how many of its
    taps are in-bounds nonzero connections, unlike `CSRWeightMemory`'s per-row
    `row_nnz`. Address storage is `O(1)` in `n_out`; the single `kernel_size` is the
    invariant."""
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=2)
    plan = lower(graph, _config(), arch="cores", cores=1)
    core = next(c for c in plan.cores if c.population.startswith("nir.lif"))
    memory = core.weight_memory["input"][0]
    assert isinstance(memory, ConvWeightMemory)
    assert memory.kernel_size == 9  # 1 in-channel x 3x3 kernel
    assert memory.row_count == core.n


def test_conv_kernel_is_shared_across_rows_not_replicated() -> None:
    """The kernel's weight values are stored once, not once per output row."""
    graph = _conv_lif_graph(in_shape=(1, 8, 8), out_channels=2)
    plan = lower(graph, _config(), arch="cores", cores=1)
    core = next(c for c in plan.cores if c.population.startswith("nir.lif"))
    memory = core.weight_memory["input"][0]
    assert isinstance(memory, ConvWeightMemory)
    assert core.n == 2 * 8 * 8  # far more rows than kernel slots
    # 2 output channels x 1 in-channel x 3x3 kernel = 18 distinct weight values at
    # most, plus the reserved zero slot for padding/exactly-zero taps.
    assert len(memory.kernel) <= 2 * 1 * 3 * 3 + 1


def test_out_of_bounds_taps_are_excluded_by_affine_geometry() -> None:
    """A corner neuron's window is clipped by padding; an interior neuron's is fully
    in-bounds. Tap validity is affine arithmetic (`plan.py::ConvWeightMemory`), so this
    re-derives a row's spatial base from `resources.py::_unravel_w`, the compile-time
    geometry `_conv_odometer_geometry_w`'s `reset_pos` uses, at an arbitrary row."""
    from itertools import product

    from nircast.targets.verilog.resources import _unravel_w

    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=2)
    plan = lower(graph, _config(), arch="cores", cores=1)
    core = next(c for c in plan.cores if c.population.startswith("nir.lif"))
    memory = core.weight_memory["input"][0]
    assert isinstance(memory, ConvWeightMemory)

    def in_bounds_taps(row: int) -> int:
        ndim = len(memory.kernel_shape)
        pos = _unravel_w(memory.row_start + row, memory.out_shape)
        spatial_pos = pos[1:]
        bases = [
            spatial_pos[d] * memory.stride[d] - memory.padding[d][0]
            for d in range(ndim)
        ]
        count = 0
        for offsets in product(*(range(k) for k in memory.kernel_shape)):
            ok = all(
                0
                <= bases[d] + offsets[d] * memory.dilation[d]
                < memory.in_shape[1 + d]
                for d in range(ndim)
            )
            count += ok
        return count

    corner_row = 0  # (oc=0, oh=0, ow=0)
    interior_row = 1 * 4 + 1  # (oc=0, oh=1, ow=1): fully interior
    assert in_bounds_taps(corner_row) == 4  # 3x3 kernel, top-left corner: a 2x2 window
    assert in_bounds_taps(interior_row) == 9


def test_wired_fan_in_excludes_bare_conv_blocks() -> None:
    """A bare conv block is realized entirely through `ConvWeightMemory`;
    `_wired_fan_in` must not also treat its output as an identity/wire connection."""
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=2)
    plan = lower(graph, _config(), arch="cores", cores=1)
    core = next(c for c in plan.cores if c.population.startswith("nir.lif"))
    for fan_in in core.wired_fan_in["input"]:
        assert fan_in.groups == ()


def test_bare_avg_pool_only_block_produces_conv_weight_memory() -> None:
    """A pool-only block's accumulate is an exact gain of 1 on every in-bounds tap
    (as for identity/axonal-delay connections in `FanInGroup`), realized as an implicit
    compile-time mux in the RTL with no kernel ROM. The marker is an empty `kernel`
    (`()`; see `plan.py::ConvWeightMemory`)."""
    graph = _bare_pool_lif_graph(average=True)
    plan = lower(graph, _config(), arch="cores", cores=2)
    core = next(c for c in plan.cores if c.population.endswith("@L1"))
    memory = core.weight_memory["input"][0]
    assert isinstance(memory, ConvWeightMemory)
    assert memory.average is True
    assert memory.kernel_area == 4
    assert memory.frac_bits == 0
    assert memory.kernel == ()
    assert memory.kernel_size == 4
    assert memory.per_group_in == 1  # pooling never mixes channels: depthwise
    assert memory.groups == memory.in_shape[0]


def test_bare_sum_pool_only_block_has_average_false() -> None:
    graph = _bare_pool_lif_graph(average=False)
    plan = lower(graph, _config(), arch="cores", cores=2)
    core = next(c for c in plan.cores if c.population.endswith("@L1"))
    memory = core.weight_memory["input"][0]
    assert isinstance(memory, ConvWeightMemory)
    assert memory.average is False


def test_a_conv_plan_is_json_serializable_and_deterministic() -> None:
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=2)
    plan_a = lower(graph, _config(), arch="cores", cores=1)
    plan_b = lower(graph, _config(), arch="cores", cores=1)
    assert plan_a.to_json() == plan_b.to_json()


# -- event-driven traversal -----------------------------------------------------

_A_PROFILE = Path("activity.npz")  # never loaded; only its presence is checked


def test_event_driven_is_a_traversal_candidate() -> None:
    graph = _event_matrix_between_populations_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=2,
    )
    core = next(c for c in plan.cores if c.weight_memory.get("input"))
    [memory] = core.weight_memory["input"]
    assert isinstance(memory, EventWeightMemory)


def test_event_driven_requires_a_profile() -> None:
    graph = _event_matrix_between_populations_graph()
    with pytest.raises(NircastError) as excinfo:
        lower(
            graph, _config(strategy_overrides={"*": "event-driven"}),
            arch="cores", cores=2,
        )
    assert excinfo.value.code == "missing-profile"


def test_event_driven_self_loop_stores_only_its_live_delay_window() -> None:
    """A self-loop's source is delay-expanded to 2N columns, of which the depth-0 half
    is never read (`normalize` always retimes the loop by one step). The event block
    stores only the live half: `col_offset == N`, `source_width == N`, and the history
    depth `structure` sizes the source for is unchanged."""
    from nircast.targets.verilog.structure import event_scatter_worst_case_cycles

    graph = _recurrent_two_population_graph(n1=4, n2=3)
    key = next(f"b{i}" for i, b in enumerate(graph.blocks) if b.src == b.dst)
    plan = lower(
        graph, _config(strategy_overrides={key: "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=2,
    )
    events = [
        m for c in plan.cores for ms in c.weight_memory.values() for m in ms
        if isinstance(m, EventWeightMemory)
    ]
    assert events, "the self-loop block must be event-driven"
    for memory in events:
        assert memory.col_offset == 4
        assert memory.source_width == 4
        assert memory.last_index == 7
        assert len(memory.entries) == memory.source_width
        assert event_scatter_worst_case_cycles(memory) == 4 * 3 + memory.nnz + 4


def test_event_wide_pin_selects_the_wide_dispatch_and_event_driven_stays_list() -> None:
    graph = _event_matrix_between_populations_graph()
    for pin, dispatch in (("event-driven", "list"), ("event-wide", "wide")):
        plan = lower(
            graph, _config(strategy_overrides={"*": pin}, profile=_A_PROFILE),
            arch="cores", cores=2,
        )
        core = next(c for c in plan.cores if c.weight_memory.get("input"))
        [memory] = core.weight_memory["input"]
        assert isinstance(memory, EventWeightMemory)
        assert memory.dispatch == dispatch


def test_event_wide_needs_a_profile_like_event_driven() -> None:
    graph = _event_matrix_between_populations_graph()
    with pytest.raises(NircastError) as excinfo:
        lower(
            graph, _config(strategy_overrides={"*": "event-wide"}),
            arch="cores", cores=2,
        )
    assert excinfo.value.code == "missing-profile"


def test_event_driven_refuses_a_continuous_source() -> None:
    graph = _continuous_source_matrix_graph()
    cfg = _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE)
    with pytest.raises(NircastError) as excinfo:
        lower(graph, cfg, arch="cores", cores=2)
    assert excinfo.value.code == "event-driven-requires-binary-source"


def test_event_driven_refuses_a_boundary_source() -> None:
    """An input boundary has no primitive AST and no `fired`-gated classification, so it
    is never an eligible event-driven source (`_source_is_event`, `lower.py`)."""
    graph = _sparse_matrix_lif_graph()
    cfg = _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE)
    with pytest.raises(NircastError) as excinfo:
        lower(graph, cfg, arch="cores", cores=1)
    assert excinfo.value.code == "event-driven-requires-binary-source"


def test_event_driven_refuses_a_fused_pool_matrix_block() -> None:
    """The pool is promoted, so the remaining block's source is the pool, whose
    average/sum output is multi-valued, not binary. The refusal is therefore
    `event-driven-requires-binary-source` (`_source_is_event` is `False` for a synthetic
    pool id). The pool's `PoolPlan` needs its own core (`cores=3`)."""
    graph = _pool_matrix_lif_graph()
    cfg = _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE)
    with pytest.raises(NircastError) as excinfo:
        lower(graph, cfg, arch="cores", cores=3)
    assert excinfo.value.code == "event-driven-requires-binary-source"


def test_event_driven_entries_are_the_exact_transpose_of_dense_scan() -> None:
    """`EventWeightMemory.entries[col]` holds exactly the nonzero `(row, weight)` pairs
    of `WeightMemory.weights[row][col]` (dense-scan's form) and nothing else: a scatter
    reorganizes the data a gather reads, never a different set of connections."""
    graph = _event_matrix_between_populations_graph()
    dense_plan = lower(graph, _config(), arch="cores", cores=2)
    event_plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=2,
    )
    dense_core = next(c for c in dense_plan.cores if c.weight_memory.get("input"))
    event_core = next(c for c in event_plan.cores if c.weight_memory.get("input"))
    [dense_mem] = dense_core.weight_memory["input"]
    [event_mem] = event_core.weight_memory["input"]
    assert isinstance(dense_mem, WeightMemory)
    assert isinstance(event_mem, EventWeightMemory)
    assert event_mem.source == dense_mem.source
    assert event_mem.source_width == dense_mem.source_width
    assert event_mem.bias == dense_mem.bias
    assert len(event_mem.entries) == dense_mem.source_width

    expected: dict[int, set[tuple[int, int]]] = {}
    for row_idx, row in enumerate(dense_mem.weights):
        for col_idx, w in enumerate(row):
            if w != 0:
                expected.setdefault(col_idx, set()).add((row_idx, int(w)))
    for col_idx, col_entries in enumerate(event_mem.entries):
        assert set(col_entries) == expected.get(col_idx, set())


def test_event_driven_reaches_an_output_boundary_too() -> None:
    """`_weight_memories` is shared between a core's in-port and an output boundary's,
    so `EventWeightMemory` must reach both."""
    graph = _matrix_output_lif_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=1,
    )
    boundary = next(b for b in plan.boundaries if b.kind == "output")
    assert boundary.weight_memory is not None
    assert any(isinstance(m, EventWeightMemory) for m in boundary.weight_memory)


def test_event_weight_memory_nnz_matches_entry_count() -> None:
    graph = _event_matrix_between_populations_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=2,
    )
    core = next(c for c in plan.cores if c.weight_memory.get("input"))
    [memory] = core.weight_memory["input"]
    assert isinstance(memory, EventWeightMemory)
    assert memory.nnz == sum(len(col) for col in memory.entries)
    assert memory.col_nnz == tuple(len(col) for col in memory.entries)


def test_an_event_driven_plan_is_json_serializable_and_deterministic() -> None:
    graph = _event_matrix_between_populations_graph()
    cfg = _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE)
    plan_a = lower(graph, cfg, arch="cores", cores=2)
    plan_b = lower(graph, cfg, arch="cores", cores=2)
    assert plan_a.to_json() == plan_b.to_json()


def test_event_driven_reaches_the_interp_dispatch_table() -> None:
    """An `EventWeightMemory`-bearing plan runs through `interp.py::run()` and produces
    output without a refusal. Bit-exactness is checked in
    `tests/test_verilog_interp_cores.py`."""
    graph = _event_matrix_between_populations_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=2,
    )
    out = v_run(plan, {"input": np.zeros((2, 3, 1))}, T=2)
    assert out["output"].shape == (2, 2, 1)
