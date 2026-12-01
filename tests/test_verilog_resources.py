"""The neutral-unit resource model, cross-checked against emitted RTL.

`resources.py::estimate_resources` computes `register_bits`/`logic_bits`/
`multiplier_bit_products` analytically from `VerilogPlan` alone, a second description of
the arithmetic `emit.py` builds. This walks the `Module`s `emit.py` builds, recomputes
the same numbers from the RTL's declared registers and `ExprNode`s, and asserts they
match the estimate exactly.

No toolchain needed: `render_modules` builds the typed AST in Python, so this lives in
`tests/`, not `hwsim/`.

Two things are not asserted (see `resources.py`'s module docstring):

- `multiplier_bit_products` is not recomputed from RTL: a `mul` node's operands are
  already extended to one common width there, so the pre-extension `w_a x w_b` is gone.
  The `mul`-node count is checked, which catches a missed or spurious multiply.
- No fixture uses a uniform weight matrix. `Builder`'s hash-consing collapses two
  neurons' fan-in into one shared entry when weight and source index coincide (as in
  `tests/test_verilog_emit.py::_cross_population_delayed_feedback_graph`'s `w1`),
  which makes the estimate a safe over-estimate rather than an exact match. Fixtures
  use distinct seeded-random per-entry weights instead.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import nir
import numpy as np
import pytest
from nirx.primitives.expr import PrimitiveDef
from nirx.primitives.types import DType

from nircast.analysis.native_int import is_native_integer
from nircast.analysis.recurrence import output_dependencies
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import render_modules
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import (
    ConvWeightMemory,
    CSRWeightMemory,
    EventWeightMemory,
    FanInTerm,
    VerilogPlan,
    WeightMemory,
)
from nircast.targets.verilog.pool_div import avg_pool_div_ast
from nircast.targets.verilog.resources import estimate_resources
from nircast.targets.verilog.structure import (
    PIPELINED_GATHER_LATENCY,
    const_real_mul,
    conv_lane_shape,
    core_cycles,
    core_is_event_streaming,
    core_needs_output_first_split,
    core_pipeline_depth,
    core_row_gather_cycles,
    core_row_neuron_cycles,
    event_queue_depth,
    event_scatter_worst_case_cycles,
    event_wide_group_scatter_cycles,
    event_wide_merge_groups,
    hist_widths_and_signs,
    level_cycles,
    min_width,
    referenced_sources,
)
from tests.test_verilog_emit import _self_recurrent_graph, _two_level_graph
from tests.test_verilog_emit_cores import FIXTURES as CORE_FIXTURES
from tests.test_verilog_interp import (
    _alif_graph,
    _conv1d_lif_graph,
    _conv_lif_graph,
    _matrix_lif_graph,
    _pool_conv_lif_graph,
    _pool_matrix_lif_graph,
    _two_block_graph,
)
from tests.test_verilog_lower_cores import _bare_pool_lif_graph
from tests.test_verilog_lower_cores import _normalized as _lower_cores_normalized

FRAC_BITS = 8

#: Op names `rtl.py` prints, bucketed as `resources.py::ResourceEstimate.logic_bits`
#: does. Shifts are absent: a constant-amount shift is wire-only and this target never
#: builds a runtime-amount one, so the "shifter" bucket is always `0`.
_ADDERS = frozenset({"add", "sub", "neg"})
#: `rtl.py`'s two comparator families (`_COMPARE_SIGNED`/`_COMPARE_UNSIGNED`):
#: `slt`/`sle`/`sgt`/`sge` for a primitive body's signed comparisons (`gt`/`lt`/... in
#: `primitives/ops.py`), and `lt`/`le`/`gt`/`ge`/`eq`/`ne` for unsigned administrative
#: comparisons against a runtime address or index, built by `emit.py::_indexed_select`
#: (core mode's gather engine and wired-fan-in lookup).
_COMPARATORS = frozenset(
    {"slt", "sle", "sgt", "sge", "eq", "ne", "lt", "le", "gt", "ge"}
)


def _rtl_costs(plan: VerilogPlan) -> tuple[int, dict[str, int], int]:
    """Recompute `register_bits`, `logic_bits`, and the `mul`-node count from the typed
    AST.

    No `resources.py` code is reused, so this is an independent recomputation. A
    comparator's declared width is `1` (its result is boolean); its gate cost is its
    operands' width, read off `args[0]` (the AST guarantees `args[1]` matches).
    """
    modules = render_modules(plan)
    register_bits = sum(reg.width for module in modules.values() for reg in module.regs)
    logic_bits: Counter[str] = Counter()
    mul_count = 0
    for module in modules.values():
        for value in module.values:
            if value.op in _ADDERS:
                logic_bits["adder"] += value.width
            elif value.op == "mux":
                logic_bits["mux"] += value.width
            elif value.op in _COMPARATORS:
                logic_bits["comparator"] += module.values[value.args[0]].width
            elif value.op == "mul":
                mul_count += 1
    return register_bits, dict(logic_bits), mul_count


def _rtl_memory_costs(plan: VerilogPlan) -> tuple[int, int]:
    """`(memory_bits, memory_instances)`, recomputed from every `nircast_ram_sp`/
    `nircast_ram_sdp` instance `emit.py` declares, independent of `resources.py`.
    """
    modules = render_modules(plan)
    memory_bits = 0
    memory_instances = 0
    for module in modules.values():
        for instance in module.instances:
            if instance.module not in ("nircast_ram_sp", "nircast_ram_sdp", "nircast_ram_rom2"):
                continue
            params = {p.name: p.value for p in instance.parameters}
            memory_bits += int(params["WIDTH"]) * int(params["DEPTH"])
            memory_instances += 1
    return memory_bits, memory_instances


def _avg_pool_div_mul_count(kernel_area: int) -> int:
    """`round_div_by_k`'s `mul` nodes for one distinct `kernel_area`.

    At least one (`doubled = abs_s * 2` is never specialized to a `shl`, even when the
    quotient step is a plain `shr` for a power-of-two area), plus one for the
    non-power-of-two reciprocal-multiply fallback (`numerator * multiplier`). Counted
    off the cached `PrimitiveDef`'s node list rather than a re-derived formula.
    """
    return sum(1 for node in avg_pool_div_ast(kernel_area).values if node.op == "mul")


def _block_mul_count(
    memory: WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory,
    hist_widths: dict[str, int],
) -> int:
    """One contributing block's multiplies.

    Dense-scan (`WeightMemory`) costs two: `row * source_width` for address generation
    and `weight * source` for the accumulate; core mode's dense-scan gather never
    specializes a `±1` weight or a 1-bit tap. CSR-scan (`CSRWeightMemory`) costs one:
    its address (`row_base_lookup(row) + col_issue`) is a per-row lookup
    (`_row_constant`), leaving only `weight * source`. An empty CSR-scan block
    (`nnz == 0`) costs zero, since `_gather_schedule` builds no step for it.
    `ConvWeightMemory` costs one (`_build_conv_bare_address` uses `_const_mul`
    shift-and-add for addresses), plus `_avg_pool_div_mul_count` when `average` is set.

    `EventWeightMemory` builds its one `weight * value` term through
    `_weighted_gather_term`, so it follows the event-tap rule below: `0` for the binary
    source every event block has, `1` for a multi-bit one; its gather-time readback adds
    a settled sum with no multiply. A `dispatch == "wide"` block is `0` the same way (a
    bare weight add per lane); a multi-bit source would cost one per lane, which is not
    modeled since no such block can be built.

    Event taps: the `weight * source` term is a mux, not a multiply, when the source is
    narrowed to one bit (`hist_widths[memory.source] == 1`; see
    `emit.py::_weighted_gather_term`).
    """
    one_bit_source = hist_widths[memory.source] == 1
    if isinstance(memory, EventWeightMemory):
        return 0 if one_bit_source else 1
    if isinstance(memory, CSRWeightMemory):
        if memory.nnz == 0 or one_bit_source:
            return 0
        return 1
    if isinstance(memory, ConvWeightMemory):
        base = 0 if one_bit_source else 1
        if memory.average:
            base += _avg_pool_div_mul_count(memory.kernel_area)
        return base
    return 1 if one_bit_source else 2


def _body_mul_count(
    plan: VerilogPlan, ast: PrimitiveDef, only: frozenset[int] | None = None
) -> int:
    """A primitive body's `mul` nodes: every AST `mul` except a real x constant multiply
    realized as shift-and-subtract (the shared rule `structure.const_real_mul`).
    """
    frac_bits = 0 if is_native_integer(ast) else plan.config.frac_bits
    count = 0
    for value_id, node in enumerate(ast.values):
        if node.op != "mul" or (only is not None and value_id not in only):
            continue
        both_real = all(ast.values[a].type is DType.REAL for a in node.args)
        if (
            node.type is DType.REAL and frac_bits and both_real
            and const_real_mul(ast, node, frac_bits) is not None
        ):
            continue
        count += 1
    return count


def _expected_mul_count_cores(plan: VerilogPlan) -> int:
    """`_expected_mul_count` for `arch="cores"`.

    Every primitive-body `mul` (`CorePlan.ast` uses the same `_build_ast`), plus
    `_block_mul_count` per contributing block, over every core's `weight_memory` and
    every matrix-fed output boundary's `weight_memory` (`_build_boundary_gather_engine`
    has the same gather-engine shape). A promoted pool's chunk (`weight_memory` set) is
    the bare `ConvWeightMemory` case: `weight * source` plus, when `average` is set,
    `_avg_pool_div_mul_count`.
    """
    referenced = referenced_sources(plan)
    hist_widths, _ = hist_widths_and_signs(plan, referenced)
    body = sum(_body_mul_count(plan, core.ast) for core in plan.cores)
    # The output-only pre-pass evaluates `output_dependencies(ast)` a second time,
    # off the raw state reads (`emit.py::_build_ast_subset`).
    body += sum(
        _body_mul_count(plan, core.ast, frozenset(output_dependencies(core.ast)))
        for core in plan.cores if core_needs_output_first_split(core)
    )
    # Conv output-channel lanes: one `weight * source` per lane (`emit.py`'s laned
    # accumulate section), so a laned core's block counts `lanes` times.
    gather = sum(
        _block_mul_count(memory, hist_widths)
        * (shape.lanes if (shape := conv_lane_shape(core)) is not None else 1)
        # A dense block's `row * source_width` address multiply is one hash-consed node
        # per core and source width (two blocks of one core whose sources have the same
        # width share it): `_block_mul_count` charges it per block, so take it back and
        # add one per distinct width below.
        - (1 if isinstance(memory, WeightMemory) else 0)
        for core in plan.cores
        for memories in core.weight_memory.values()
        for memory in memories
    ) + sum(
        len({
            m.source_width
            for memories in core.weight_memory.values()
            for m in memories if isinstance(m, WeightMemory)
        })
        for core in plan.cores
    )
    boundary_gather = sum(
        _block_mul_count(memory, hist_widths)
        for boundary in plan.boundaries
        for memory in (boundary.weight_memory or ())
    )
    pool_gather = sum(
        _block_mul_count(memory, hist_widths)
        for pool in plan.pools
        for memory in (pool.weight_memory or ())
    )
    return body + gather + boundary_gather + pool_gather


def _term_mul_count(term: FanInTerm, hist_widths: dict[str, int]) -> int:
    """One term's multiply count: the outer weight multiply plus every `mul` in its
    `expr`.

    `_build_fan_in`'s `tap_w == 1` mux-not-mul rule applies only to a 1-bit source tap,
    never to an `expr` result. The `expr` is recounted recursively through `expr_taps`.
    """
    if term.expr is not None:
        outer = 0 if int(term.weight) in (1, -1) else 1
        inner = sum(1 for node in term.expr.values if node.op == "mul")
        nested = sum(_term_mul_count(t, hist_widths) for t in term.expr_taps)
        return outer + inner + nested
    if hist_widths[term.source] == 1 or int(term.weight) in (1, -1):
        return 0
    return 1


def _expected_mul_count(plan: VerilogPlan) -> int:
    """An independent recount of the `mul` nodes `emit.py` should build.

    Every primitive-body `mul` op (`_build_ast` always emits one) plus every fan-in
    term's multiply count (`_term_mul_count`). A promoted pool's materialization (its
    `AvgPool2dStage` round-divide, with `mul` nodes for a non-power-of-2 kernel area)
    lives on `PoolPlan.fan_in`, not the consuming neuron's raw-tap terms, so it is
    walked too.
    """
    referenced = referenced_sources(plan)
    hist_widths, _ = hist_widths_and_signs(plan, referenced)
    body = sum(_body_mul_count(plan, neuron.ast) for neuron in plan.neurons)
    fan_in = sum(
        _term_mul_count(term, hist_widths)
        for neuron in plan.neurons
        for fan_in in neuron.fan_in.values()
        for group in fan_in.groups
        for term in group.terms
    )
    pool_fan_in = sum(
        _term_mul_count(term, hist_widths)
        for pool in plan.pools
        for fan_in in pool.fan_in
        for group in fan_in.groups
        for term in group.terms
    )
    return body + fan_in + pool_fan_in


FIXTURES: dict[str, Callable[[], PopulationGraph]] = {
    "matrix_lif": _matrix_lif_graph,
    "alif": _alif_graph,
    "two_level": _two_level_graph,
    "self_recurrent": _self_recurrent_graph,
    # A bare conv block (no fused pool) has only raw taps, so it gets the exact-match
    # bar. The fused shapes (Pool -> Matrix, Pool -> Conv) do not; see
    # `test_a_fused_pool_blocks_resource_estimate_is_a_safe_over_estimate`.
    "conv_lif": _conv_lif_graph,
}


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_resource_estimate_matches_emitted_rtl(name: str) -> None:
    graph: PopulationGraph = FIXTURES[name]()
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
    )
    plan = lower(graph, config)
    estimate = estimate_resources(plan)

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)

    assert estimate.register_bits == rtl_register_bits, name
    assert dict(estimate.logic_bits) == rtl_logic_bits, name
    assert _expected_mul_count(plan) == rtl_mul_count, name


@pytest.mark.parametrize(
    "name", ["pool_matrix_lif", "pool_conv_lif"],
)
def test_a_fused_pool_blocks_resource_estimate_is_a_safe_over_estimate(
    name: str,
) -> None:
    """A fused pool block's resource estimate over-estimates, never under-estimates.

    `resources.py`'s per-term cost walk (`_resolve_term_width`/`_term_depth`/
    `_term_mul_count`) counts a fused block's pool `expr` once per (destination neuron,
    pool window) term, but `emit.py::_build_population_module` builds every neuron of a
    population through one shared `rtl.py::Builder`, so a pool window shared between
    neurons is built once and hash-consed. `pool_matrix_lif`'s 3 output neurons share
    all 8 pool windows (24 terms, 8 distinct expressions).

    A sharing-aware model would deduplicate pool expressions by structural identity
    across a population. Until then this checks the gap stays one-sided:
    `nircast explain` never reports a fused conv/pool build as cheaper than it is.
    """
    fused_fixtures: dict[str, Callable[[], PopulationGraph]] = {
        "pool_matrix_lif": _pool_matrix_lif_graph,
        "pool_conv_lif": _pool_conv_lif_graph,
    }
    graph = fused_fixtures[name]()
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
    )
    plan = lower(graph, config)
    estimate = estimate_resources(plan)
    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)

    assert estimate.register_bits == rtl_register_bits, name  # registers: not shared
    for kind, bits in rtl_logic_bits.items():
        assert estimate.logic_bits.get(kind, 0) >= bits, (name, kind)
    assert _expected_mul_count(plan) >= rtl_mul_count, name


def test_memory_and_toggle_are_the_documented_placeholders() -> None:
    """Spatial mode never instantiates RAM (memory is always 0), and `toggle_estimate`
    stays `None` until an activity profile exists to weight it.
    """
    graph = _matrix_lif_graph()
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
    )
    estimate = estimate_resources(lower(graph, config))
    assert estimate.memory_bits == 0
    assert estimate.memory_instances == 0
    assert estimate.toggle_estimate is None


# -- the same exact-match bar for `arch="cores"` -----------------------------------

CORES_CONFIG = CompileConfig(
    target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
)


@pytest.mark.parametrize("name", sorted(CORE_FIXTURES))
@pytest.mark.parametrize("cores", [1, 2, 3])
def test_core_resource_estimate_matches_emitted_rtl(name: str, cores: int) -> None:
    if name == "two_population" and cores < 2:
        pytest.skip("two populations each need >= 1 core")
    graph: PopulationGraph = CORE_FIXTURES[name]()
    plan = lower(graph, CORES_CONFIG, arch="cores", cores=cores)
    estimate = estimate_resources(plan)

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits, (name, cores)
    assert dict(estimate.logic_bits) == rtl_logic_bits, (name, cores)
    assert _expected_mul_count_cores(plan) == rtl_mul_count, (name, cores)
    assert estimate.memory_bits == rtl_memory_bits, (name, cores)
    assert estimate.memory_instances == rtl_memory_instances, (name, cores)
    assert estimate.toggle_estimate is None


def test_core_resource_estimate_with_a_per_population_override() -> None:
    """An uneven per-population `--cores` split also matches.

    `lower.py::_allocate_cores` gives a guaranteed base of 1 plus a proportional
    remainder, unlike the balanced default the other cases use.
    """
    graph = CORE_FIXTURES["two_population"]()
    (p1, p2) = sorted(p.id for p in graph.populations)
    plan = lower(
        graph, CORES_CONFIG, arch="cores", cores=4, core_overrides={p1: 3, p2: 1}
    )
    estimate = estimate_resources(plan)

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits
    assert dict(estimate.logic_bits) == rtl_logic_bits
    assert _expected_mul_count_cores(plan) == rtl_mul_count
    assert estimate.memory_bits == rtl_memory_bits
    assert estimate.memory_instances == rtl_memory_instances


def test_core_cycles_per_timestep_matches_the_real_schedule() -> None:
    """`ResourceEstimate.cycles_per_timestep` for `arch="cores"` is the sum of
    `structure.py::level_cycles`, the schedule Verilator matches.
    """
    from nircast.targets.verilog.structure import level_cycles

    graph = CORE_FIXTURES["two_population"]()
    plan = lower(graph, CORES_CONFIG, arch="cores", cores=3)
    estimate = estimate_resources(plan)
    assert estimate.cycles_per_timestep == sum(level_cycles(plan))


# -- CSR-scan and matrix-fed boundaries ---------------------------------------------


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_csr_scan_resource_estimate_matches_emitted_rtl(cores: int) -> None:
    """`_sparse_matrix_lif_graph` pinned to `csr-scan` on its one block (`'b0'`).

    Covers row-varying gather cycles, a combined index+weight memory, and an empty row
    (row 2, bias only).
    """
    from tests.test_verilog_lower import _config, _sparse_matrix_lif_graph

    graph = _sparse_matrix_lif_graph()
    cfg = _config(strategy_overrides={"b0": "csr-scan"})
    plan = lower(graph, cfg, arch="cores", cores=cores)
    estimate = estimate_resources(plan)

    core = plan.cores[0]
    assert any(
        isinstance(m, CSRWeightMemory)
        for memories in core.weight_memory.values() for m in memories
    ), "the pin did not take — every block is still WeightMemory"

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits, cores
    assert dict(estimate.logic_bits) == rtl_logic_bits, cores
    assert _expected_mul_count_cores(plan) == rtl_mul_count, cores
    assert estimate.memory_bits == rtl_memory_bits, cores
    assert estimate.memory_instances == rtl_memory_instances, cores


def test_csr_scan_pin_is_opt_in_dense_scan_is_the_default() -> None:
    """Without `--pin` the block stays dense-scan (`WeightMemory`): csr-scan is opt-in,
    not a density heuristic.
    """
    from tests.test_verilog_lower import _config, _sparse_matrix_lif_graph

    graph = _sparse_matrix_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=1)
    core = plan.cores[0]
    memories = [m for memories in core.weight_memory.values() for m in memories]
    assert memories and all(isinstance(m, WeightMemory) for m in memories)


def test_csr_scan_wildcard_pin() -> None:
    """`'*'` sets a floor for every block at once (`lower.py::_traversal_choice`)."""
    from tests.test_verilog_lower import _config, _sparse_matrix_lif_graph

    graph = _sparse_matrix_lif_graph()
    cfg = _config(strategy_overrides={"*": "csr-scan"})
    plan = lower(graph, cfg, arch="cores", cores=1)
    core = plan.cores[0]
    memories = [m for memories in core.weight_memory.values() for m in memories]
    assert memories and all(isinstance(m, CSRWeightMemory) for m in memories)


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_boundary_weight_memory_resource_estimate_matches_emitted_rtl(
    cores: int,
) -> None:
    """A `MatrixStage` feeding the output boundary directly: `_boundary_cost` against
    `_build_boundary_gather_engine`'s RTL.
    """
    from tests.test_verilog_lower import _config, _matrix_output_lif_graph

    graph = _matrix_output_lif_graph()
    plan = lower(graph, _config(), arch="cores", cores=cores)
    estimate = estimate_resources(plan)

    boundary = next(b for b in plan.boundaries if b.kind == "output")
    assert boundary.weight_memory, "the fixture's own matrix contribution is missing"

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits, cores
    assert dict(estimate.logic_bits) == rtl_logic_bits, cores
    assert _expected_mul_count_cores(plan) == rtl_mul_count, cores
    assert estimate.memory_bits == rtl_memory_bits, cores
    assert estimate.memory_instances == rtl_memory_instances, cores


def test_boundary_with_no_weight_memory_is_unchanged() -> None:
    """A wired-only boundary (no `weight_memory`) costs nothing extra
    (`_boundary_cost`'s all-zero path).
    """
    graph = CORE_FIXTURES["lif"]()
    plan = lower(graph, CORES_CONFIG, arch="cores", cores=2)
    boundary = next(b for b in plan.boundaries if b.kind == "output")
    assert boundary.weight_memory is None
    estimate = estimate_resources(plan)
    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    assert estimate.register_bits == rtl_register_bits
    assert dict(estimate.logic_bits) == rtl_logic_bits
    assert _expected_mul_count_cores(plan) == rtl_mul_count


# -- cores-mode conv/pool cycle accounting ---------------------------------------
#
# These check `structure.py`'s cycle formula for `ConvWeightMemory` directly,
# independent of `resources.py`, which
# `test_bare_conv_cycles_per_timestep_reads_the_real_schedule` checks separately.


def _conv_memories(plan: VerilogPlan) -> list[tuple[object, ConvWeightMemory]]:
    return [
        (core, m)
        for core in plan.cores
        for memories in core.weight_memory.values()
        for m in memories
        if isinstance(m, ConvWeightMemory)
    ]


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_bare_conv_row_gather_cycles_is_kernel_size_plus_one(cores: int) -> None:
    """A `ConvWeightMemory` row costs `kernel_size + PIPELINED_GATHER_LATENCY + 1`
    cycles.

    Pipelined reads (the memory's DO_REG plus the registered DSP product) make the drain
    `PIPELINED_GATHER_LATENCY` (3), plus the once-per-row port_total settle cycle, since
    the core's single conv block is always the last step (see
    `structure.py::core_row_gather_cycles`). `kernel_size` here is `1 * 3 * 3 = 9` (one
    input channel, a 3x3 kernel), not the source's delay-expanded width. Every row costs
    the same, unlike `CSRWeightMemory`'s row-varying `row_nnz`.
    """
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=2)
    plan = lower(graph, CORES_CONFIG, arch="cores", cores=cores)
    conv_memories = _conv_memories(plan)
    assert conv_memories, "the fixture's own conv block produced no ConvWeightMemory"
    for core, memory in conv_memories:
        assert memory.kernel_size == 9
        expected = tuple(
            [memory.kernel_size + PIPELINED_GATHER_LATENCY + 1] * core.n
        )
        assert core_row_gather_cycles(core) == expected, (cores, core.id)


def test_conv_address_storage_is_o1_in_n_out() -> None:
    """Conv address storage does not grow with the number of output rows.

    One ROM entry per `(output row, tap)` is `O(n_out)` and fails Vivado DRC at scale
    (`nmnist` L0: 9,248 rows x 50 taps = 462,400 entries). `kernel` is the only
    per-block storage array, addressed arithmetically, with length
    `out_channels x per_group_in x kernel_area`.

    Same 3x3 kernel and 2 output channels with the spatial size doubled (4x4 -> 8x8,
    `n_out` 32 -> 128), so `kernel` must stay byte-identical. `bias` is excluded: it is
    a legitimate `O(n_out)` per-neuron value, not address storage.
    """
    small = lower(
        _conv_lif_graph(in_shape=(1, 4, 4), out_channels=2), CORES_CONFIG,
        arch="cores", cores=1,
    )
    large = lower(
        _conv_lif_graph(in_shape=(1, 8, 8), out_channels=2), CORES_CONFIG,
        arch="cores", cores=1,
    )
    small_memories = _conv_memories(small)
    large_memories = _conv_memories(large)
    assert small_memories and large_memories, "fixture produced no ConvWeightMemory"
    small_entries = sum(len(m.kernel) for _core, m in small_memories)
    large_entries = sum(len(m.kernel) for _core, m in large_memories)
    assert small_entries == large_entries == 18, (
        f"conv kernel storage grew with n_out: {small_entries} entries at "
        f"n_out=32 -> {large_entries} entries at n_out=128 (4x4 vs 8x8 input, "
        f"same 3x3 kernel / 2-channel geometry) -- address storage is no longer "
        f"O(1) in n_out"
    )


@pytest.mark.parametrize("cores", [2, 3, 4])
def test_bare_pool_row_gather_cycles_is_kernel_size_plus_one(cores: int) -> None:
    """A `2x2` pool's `kernel_size` is 4, for `SumPool2d` and `AvgPool2d` alike."""
    graph = _bare_pool_lif_graph(average=True)
    plan = lower(graph, CORES_CONFIG, arch="cores", cores=cores)
    conv_memories = _conv_memories(plan)
    assert conv_memories, "the fixture's own pool block produced no ConvWeightMemory"
    for core, memory in conv_memories:
        assert memory.kernel_size == 4
        expected = tuple([memory.kernel_size + 1] * core.n)
        assert core_row_gather_cycles(core) == expected, (cores, core.id)


@pytest.mark.parametrize("cores", [2, 3, 4])
def test_avg_pool_costs_the_same_gather_cycles_as_sum_pool(cores: int) -> None:
    """`AvgPool2d` costs no more gather cycles than `SumPool2d`.

    Its reciprocal-multiply-and-shift finalize composes combinationally into the
    existing drain cycle, like every other memory type's frac_bits-shift-then-bias
    finalize.
    """
    avg_plan = lower(
        _bare_pool_lif_graph(average=True), CORES_CONFIG, arch="cores", cores=cores,
    )
    sum_plan = lower(
        _bare_pool_lif_graph(average=False), CORES_CONFIG, arch="cores", cores=cores,
    )
    avg_cycles = sorted(
        core_row_gather_cycles(core) for core, _ in _conv_memories(avg_plan)
    )
    sum_cycles = sorted(
        core_row_gather_cycles(core) for core, _ in _conv_memories(sum_plan)
    )
    assert avg_cycles == sum_cycles


@pytest.mark.parametrize(
    "graph_builder",
    [
        lambda: _conv_lif_graph(in_shape=(1, 4, 4), out_channels=2),
        lambda: _bare_pool_lif_graph(average=True),
        lambda: _bare_pool_lif_graph(average=False),
    ],
)
def test_bare_conv_cycles_per_timestep_reads_the_real_schedule(
    graph_builder: Callable[[], PopulationGraph],
) -> None:
    """`ResourceEstimate.cycles_per_timestep` reflects the `ConvWeightMemory` schedule,
    since it reads `structure.py::level_cycles` unconditionally.
    """
    plan = lower(graph_builder(), CORES_CONFIG, arch="cores", cores=2)
    estimate = estimate_resources(plan)
    assert estimate.cycles_per_timestep == sum(level_cycles(plan))
    assert estimate.cycles_per_timestep > 0


# -- `ConvWeightMemory` exact-match accounting ----------------------------------------

_CONV_CORE_FIXTURES: dict[str, Callable[[], PopulationGraph]] = {
    "conv2d": lambda: _conv_lif_graph(in_shape=(1, 4, 4), out_channels=2),
    "conv1d": _conv1d_lif_graph,
}
_POOL_CORE_FIXTURES: dict[str, Callable[[], PopulationGraph]] = {
    "pool_avg": lambda: _bare_pool_lif_graph(average=True),
    "pool_sum": lambda: _bare_pool_lif_graph(average=False),
}


@pytest.mark.parametrize("name", sorted(_CONV_CORE_FIXTURES))
@pytest.mark.parametrize("cores", [1, 2, 3])
def test_conv_core_resource_estimate_matches_emitted_rtl(
    name: str, cores: int
) -> None:
    """The `ConvWeightMemory` address-generation branch and the small `_indexed_select`
    against the shared `kernel` array match the RTL.
    """
    graph = _CONV_CORE_FIXTURES[name]()
    plan = lower(graph, CORES_CONFIG, arch="cores", cores=cores)
    estimate = estimate_resources(plan)
    assert _conv_memories(plan), (name, "the fixture produced no ConvWeightMemory")

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits, (name, cores)
    assert dict(estimate.logic_bits) == rtl_logic_bits, (name, cores)
    assert _expected_mul_count_cores(plan) == rtl_mul_count, (name, cores)
    assert estimate.memory_bits == rtl_memory_bits, (name, cores)
    assert estimate.memory_instances == rtl_memory_instances, (name, cores)


@pytest.mark.parametrize("name", sorted(_POOL_CORE_FIXTURES))
@pytest.mark.parametrize("cores", [2, 3, 4])
def test_pool_core_resource_estimate_matches_emitted_rtl(name: str, cores: int) -> None:
    """Pool-only blocks: `average=True` (`pool_avg`) adds `avg_pool_div_ast`'s division
    cost and its extra `mul` node (`_avg_pool_div_mul_count`); `average=False`
    (`pool_sum`) skips that path.
    """
    graph = _POOL_CORE_FIXTURES[name]()
    plan = lower(graph, CORES_CONFIG, arch="cores", cores=cores)
    estimate = estimate_resources(plan)
    assert _conv_memories(plan), (name, "the fixture produced no ConvWeightMemory")

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits, (name, cores)
    assert dict(estimate.logic_bits) == rtl_logic_bits, (name, cores)
    assert _expected_mul_count_cores(plan) == rtl_mul_count, (name, cores)
    assert estimate.memory_bits == rtl_memory_bits, (name, cores)
    assert estimate.memory_instances == rtl_memory_instances, (name, cores)


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize("cores", [1, 2, 3])
def test_conv_boundary_resource_estimate_matches_emitted_rtl(
    cores: int, average: bool,
) -> None:
    """A bare pool block feeding the output boundary directly
    (`_pool_output_lif_graph`).

    Covers `lower.py::_conv_weight_memories` wiring a bare conv/pool block into
    `BoundaryPlan.weight_memory`. `average` runs both `AvgPool2d` (the division on the
    boundary path) and `SumPool2d`.
    """
    from tests.test_verilog_lower import _config, _pool_output_lif_graph

    graph = _pool_output_lif_graph(average=average)
    plan = lower(graph, _config(), arch="cores", cores=cores)
    estimate = estimate_resources(plan)

    boundary = next(b for b in plan.boundaries if b.kind == "output")
    assert boundary.weight_memory, "the fixture's own pool contribution is missing"
    assert all(isinstance(m, ConvWeightMemory) for m in boundary.weight_memory)

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits, (cores, average)
    assert dict(estimate.logic_bits) == rtl_logic_bits, (cores, average)
    assert _expected_mul_count_cores(plan) == rtl_mul_count, (cores, average)
    assert estimate.memory_bits == rtl_memory_bits, (cores, average)
    assert estimate.memory_instances == rtl_memory_instances, (cores, average)


def test_fused_pool_matrix_csr_scan_pin_resource_estimate_matches_emitted_rtl() -> None:
    """The CSR-scan-pinned remainder block of a split `Pool2dStage -> MatrixStage`.

    Covers `row_base` cumulative addressing, row-varying tap counts, and
    `_build_pool_entry_counter`'s per-row `total_cycles` branch, plus the promoted
    pool's `PoolPlan` cores-mode cost (`_pool_core_cost`). The L1 core's CSR-scan memory
    reads the promoted pool as an ordinary source, and the pool needs one more core.
    """
    from tests.test_verilog_lower import _config, _pool_matrix_lif_graph

    graph = _pool_matrix_lif_graph()
    cfg = _config(strategy_overrides={"*": "csr-scan"})
    plan = lower(graph, cfg, arch="cores", cores=3)
    estimate = estimate_resources(plan)

    l1_cores = [c for c in plan.cores if c.population.endswith("@L1")]
    assert l1_cores, "the fixture produced no L1 core"
    assert plan.pools and all(p.weight_memory is not None for p in plan.pools)
    assert all(
        isinstance(m, CSRWeightMemory)
        for core in l1_cores for m in core.weight_memory["input"]
    ), "the fixture's own L1 core should read the promoted pool, never fused"

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits
    assert dict(estimate.logic_bits) == rtl_logic_bits
    assert _expected_mul_count_cores(plan) == rtl_mul_count
    assert estimate.memory_bits == rtl_memory_bits
    assert estimate.memory_instances == rtl_memory_instances


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize("cores", [2, 3, 4])
def test_fused_pool_matrix_resource_estimate_matches_emitted_rtl(
    cores: int, average: bool,
) -> None:
    """`_pool_matrix_lif_graph`'s `Pool2dStage -> MatrixStage` block (`nmnist`'s L1
    shape).

    Includes per-column-shared pooled taps (`out_n=3` rows sharing one pooled-column
    set) and cross-checks the promoted pool's `PoolPlan` cost (`_pool_core_cost`)
    against the RTL. `_split_fused_pool_blocks` makes the pool its own participant, so
    `cores` is one higher than the populations alone need.
    `weight_seed`/`lif2_threshold` stay at their defaults: this compares gate counts,
    not firing activity.
    """
    from tests.test_verilog_lower import _pool_matrix_lif_graph

    graph = _pool_matrix_lif_graph(average=average)
    plan = lower(graph, CORES_CONFIG, arch="cores", cores=cores + 1)
    estimate = estimate_resources(plan)

    l1_cores = [c for c in plan.cores if c.population.endswith("@L1")]
    assert l1_cores, "the fixture produced no L1 core"
    assert plan.pools and all(p.weight_memory is not None for p in plan.pools)
    assert all(
        isinstance(m, (WeightMemory, CSRWeightMemory))
        for core in l1_cores for m in core.weight_memory["input"]
    ), (cores, average, "the fixture's own L1 core should read the promoted pool")

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits, (cores, average)
    assert dict(estimate.logic_bits) == rtl_logic_bits, (cores, average)
    assert _expected_mul_count_cores(plan) == rtl_mul_count, (cores, average)
    assert estimate.memory_bits == rtl_memory_bits, (cores, average)
    assert estimate.memory_instances == rtl_memory_instances, (cores, average)


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize("cores", [2, 3, 4])
def test_fused_pool_conv_resource_estimate_matches_emitted_rtl(
    cores: int, average: bool,
) -> None:
    """`_pool_conv_lif_graph`'s `Pool2dStage -> Conv2dStage` block (`dvs_gesture`'s L1
    shape).

    Every window is full (`pool_padding=(0, 0)`, the default). Cross-checks the promoted
    pool's `PoolPlan` cost against the RTL; the L1 core's bare `ConvWeightMemory` reads
    the pool as an ordinary source, and `cores` is one higher for the pool's
    participant. `weight_seed`/`lif2_threshold` stay at their defaults: this compares
    gate counts.
    """
    # Local import: this module already imports a different, spatial-mode-only
    # `_pool_conv_lif_graph` from `test_verilog_interp.py`.
    from tests.test_verilog_lower import _pool_conv_lif_graph

    graph = _pool_conv_lif_graph(average=average)
    plan = lower(graph, CORES_CONFIG, arch="cores", cores=cores + 1)
    estimate = estimate_resources(plan)

    l1_cores = [c for c in plan.cores if c.population.endswith("@L1")]
    assert l1_cores, "the fixture produced no L1 core"
    assert plan.pools and all(p.weight_memory is not None for p in plan.pools)
    assert all(
        isinstance(m, ConvWeightMemory)
        for core in l1_cores for m in core.weight_memory["input"]
    ), (cores, average, "the fixture's own L1 core should read the promoted pool")

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits, (cores, average)
    assert dict(estimate.logic_bits) == rtl_logic_bits, (cores, average)
    assert _expected_mul_count_cores(plan) == rtl_mul_count, (cores, average)
    assert estimate.memory_bits == rtl_memory_bits, (cores, average)
    assert estimate.memory_instances == rtl_memory_instances, (cores, average)


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize("cores", [2, 3, 4])
def test_fused_pool_conv_with_a_boundary_truncated_window_resource_estimate_matches_emitted_rtl(  # noqa: E501
    cores: int, average: bool,
) -> None:
    """A boundary-truncated pooling window costs what the RTL builds.

    `pool_kernel=(3, 3)`/`pool_stride=(2, 2)`/`pool_padding=(1, 1)` truncates every
    corner/edge pooled position (the shape `tests/test_verilog_interp_cores.py`'s
    bit-exactness test uses). The truncation lives on the promoted pool's bare
    `ConvWeightMemory` (`_build_conv_bare_address`'s `valid` bounds check), costed
    through `_pool_core_cost`.
    """
    from tests.test_verilog_lower import _pool_conv_lif_graph

    graph = _pool_conv_lif_graph(
        average=average, pool_kernel=(3, 3), pool_stride=(2, 2), pool_padding=(1, 1),
    )
    plan = lower(graph, CORES_CONFIG, arch="cores", cores=cores + 1)
    estimate = estimate_resources(plan)

    l1_cores = [c for c in plan.cores if c.population.endswith("@L1")]
    assert l1_cores, "the fixture produced no L1 core"
    assert plan.pools, "the fixture produced no promoted pool"
    for pool in plan.pools:
        assert pool.weight_memory is not None
        for memory in pool.weight_memory:
            assert isinstance(memory, ConvWeightMemory)
    # `pool_padding != (0, 0)` triggers a truncated window. A promoted pool's bare
    # `ConvWeightMemory` carries that geometry on `padding`
    # (`lower.py::_conv_weight_memories` uses `pool.stride, pool.padding`).
    assert any(
        any(p != (0, 0) for p in memory.padding)
        for pool in plan.pools
        for memory in (pool.weight_memory or ())
        if isinstance(memory, ConvWeightMemory)
    ), (cores, average, "the fixture produced no padded promoted-pool ConvWeightMemory")

    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)

    assert estimate.register_bits == rtl_register_bits, (cores, average)
    assert dict(estimate.logic_bits) == rtl_logic_bits, (cores, average)
    assert _expected_mul_count_cores(plan) == rtl_mul_count, (cores, average)
    assert estimate.memory_bits == rtl_memory_bits, (cores, average)
    assert estimate.memory_instances == rtl_memory_instances, (cores, average)


# -- the queue-depth sizing fact -------------------------------------------------


def test_event_queue_depth_is_source_width() -> None:
    """`event_queue_depth` returns `source_width`: the queue cannot overflow by
    construction.
    """
    from tests.test_verilog_lower import _config
    from tests.test_verilog_lower_cores import (
        _A_PROFILE,
        _event_matrix_between_populations_graph,
    )

    graph = _event_matrix_between_populations_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=2,
    )
    core = next(c for c in plan.cores if c.weight_memory.get("input"))
    [memory] = core.weight_memory["input"]
    assert isinstance(memory, EventWeightMemory)
    assert event_queue_depth(memory) == memory.source_width


# -- `EventWeightMemory` exact-match accounting -------------------------------------

#: Strategy pins and profiles are the only event-driven inputs; the profile file is
#: never opened (`tests/test_verilog_lower_cores.py::_A_PROFILE`).
_EVENT_PROFILE = Path("activity.npz")
#: The one recurrent population every fixture below pins (LIF is canonicalized to
#: `nir.lif`; `_two_branch_graph`'s other population is an IF, so this names only the
#: LIF's self-loop there too).
_LIF_SELF_LOOP = "nir.lif@L0:output->nir.lif@L0:input"


def _sparse_weights(
    rng: np.random.Generator, shape: tuple[int, int], density: float
) -> np.ndarray:
    """Seeded-random small integer weights at `density`, distinct per entry."""
    values = rng.integers(-2, 4, shape).astype(np.float64)
    return values * (rng.random(shape) < density)


def _event_lif(n: int) -> nir.LIF:
    return nir.LIF(
        tau=np.full(n, 4.0), r=np.ones(n), v_leak=np.zeros(n),
        v_threshold=np.ones(n), v_reset=np.zeros(n),
    )


def _binary_input(n: int) -> nir.Input:
    """A native-integer `{0, 1}` input: binary, so it may feed an event block too."""
    node = nir.Input(input_type={"input": np.array([n])})
    node.metadata = {"nirx.dtype": "int", "nirx.range": [0, 1]}
    return node


def _real_output(n: int) -> nir.Output:
    node = nir.Output(output_type={"output": np.array([n])})
    node.metadata = {"nirx.dtype": "real", "nirx.range": [0.0, 1.0]}
    return node


def _event_recurrent_graph(n_in: int = 12, n: int = 10) -> PopulationGraph:
    """`hwsim/test_event_driven_verilator.py`'s recurrent shape, smaller.

    A LIF population reading itself through a sparse, delayed block (pinned
    event-driven), fed by a sparse block from a binary input. Both blocks land on the
    population's one `input` port, so the event block shares its port and the serial
    gather schedule with a csr-scan step. Rows with no recurrent entries and a column
    with no fan-out exercise the empty-row and dead-column paths.
    """
    rng = np.random.default_rng(11)
    w_rec = _sparse_weights(rng, (n, n), 0.3)
    w_rec[[1, 4]] = 0.0  # destination rows nothing scatters into
    w_rec[:, 2] = 0.0  # a dead source column: a constant-0 eligible bit
    return _lower_cores_normalized(
        nir.NIRGraph(
            nodes={
                "input": _binary_input(n_in),
                "w_in": nir.Linear(weight=_sparse_weights(rng, (n, n_in), 0.3) + 1.0),
                "pop": _event_lif(n),
                "w_rec": nir.Linear(weight=w_rec),
                "delay": nir.Delay(delay=np.ones(n)),
                "output": _real_output(n),
            },
            edges=[
                ("input", "w_in"), ("w_in", "pop"), ("pop", "output"),
                ("pop", "w_rec"), ("w_rec", "delay"), ("delay", "pop"),
            ],
            type_check=False,
        )
    )


def _two_branch_graph() -> PopulationGraph:
    """`hwsim/test_event_driven_verilator.py::_two_branches`, smaller: two independent
    recurrent populations on the same level, a LIF (its self-loop pinned event-driven)
    and an IF (csr-scan) — so the IF's cores carry no event block of their own but
    still export `event_done` (`_build_core_module`'s `export_done`)."""
    rng = np.random.default_rng(3)
    n_in = 16
    nodes: dict[str, nir.NIRNode] = {"input": _binary_input(n_in)}
    edges: list[tuple[str, str]] = []
    for tag, n in (("A", 6), ("B", 9)):
        nodes.update(
            {
                f"w_in{tag}": nir.Linear(
                    weight=_sparse_weights(rng, (n, n_in), 0.5) + 1.0
                ),
                f"pop{tag}": (
                    _event_lif(n) if tag == "A"
                    else nir.IF(r=np.ones(n), v_threshold=np.ones(n))
                ),
                f"w_rec{tag}": nir.Linear(weight=_sparse_weights(rng, (n, n), 0.3)),
                f"delay{tag}": nir.Delay(delay=np.ones(n)),
                f"out{tag}": _real_output(n),
            }
        )
        edges += [
            ("input", f"w_in{tag}"), (f"w_in{tag}", f"pop{tag}"),
            (f"pop{tag}", f"out{tag}"), (f"pop{tag}", f"w_rec{tag}"),
            (f"w_rec{tag}", f"delay{tag}"), (f"delay{tag}", f"pop{tag}"),
        ]
    return _lower_cores_normalized(
        nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)
    )


def _event_plan(
    graph: PopulationGraph, overrides: dict[str, str], cores: int,
    max_width: int = 32,
) -> VerilogPlan:
    return lower(
        graph,
        CompileConfig(
            target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=max_width,
            strategy_overrides=overrides, profile=_EVENT_PROFILE,
        ),
        arch="cores", cores=cores,
    )


def _event_memories(plan: VerilogPlan) -> list[EventWeightMemory]:
    return [
        m
        for core in plan.cores
        for memories in core.weight_memory.values()
        for m in memories
        if isinstance(m, EventWeightMemory)
    ]


def _assert_matches_rtl(plan: VerilogPlan, label: object) -> None:
    estimate = estimate_resources(plan)
    rtl_register_bits, rtl_logic_bits, rtl_mul_count = _rtl_costs(plan)
    rtl_memory_bits, rtl_memory_instances = _rtl_memory_costs(plan)
    assert estimate.register_bits == rtl_register_bits, label
    assert dict(estimate.logic_bits) == rtl_logic_bits, label
    assert _expected_mul_count_cores(plan) == rtl_mul_count, label
    assert estimate.memory_bits == rtl_memory_bits, label
    assert estimate.memory_instances == rtl_memory_instances, label


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_event_self_loop_resource_estimate_matches_emitted_rtl(cores: int) -> None:
    """The recurrent block pinned event-driven, everything else csr-scan.

    Covers the scatter engine (priority encoder, column table, entries ROM, accumulator
    memory, dispatch pipeline), its one-cycle gather-time readback, and a csr-scan step
    on the same port. Over 3 cores the population is split, so each core's engine
    scatters into its own row range.
    """
    plan = _event_plan(
        _event_recurrent_graph(), {"*": "csr-scan", _LIF_SELF_LOOP: "event-driven"},
        cores,
    )
    events = _event_memories(plan)
    assert events, "the pin did not take"
    assert all(m.col_offset > 0 for m in events), "the self-loop window is compacted"
    assert any(
        isinstance(m, CSRWeightMemory)
        for core in plan.cores for m in core.weight_memory["input"]
    ), "the event block should share its port with a csr-scan block"
    _assert_matches_rtl(plan, cores)


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_two_event_blocks_on_one_port_resource_estimate_matches_emitted_rtl(
    cores: int,
) -> None:
    """Every block event-driven: two engines in one core (one scattering the binary
    input, one the self-loop), two accumulator readbacks back to back."""
    plan = _event_plan(_event_recurrent_graph(), {"*": "event-driven"}, cores)
    for core in plan.cores:
        assert sum(
            isinstance(m, EventWeightMemory) for m in core.weight_memory["input"]
        ) == 2
    _assert_matches_rtl(plan, cores)


@pytest.mark.parametrize("cores", [2, 3])
def test_event_feedforward_resource_estimate_matches_emitted_rtl(cores: int) -> None:
    """The population-to-population fixture (with a bias), where the event block is the
    only weight memory of its destination core.
    """
    from tests.test_verilog_lower_cores import _event_matrix_between_populations_graph

    plan = _event_plan(
        _event_matrix_between_populations_graph(), {"*": "event-driven"}, cores
    )
    events = _event_memories(plan)
    assert events and any(m.bias is not None for m in events)
    _assert_matches_rtl(plan, cores)


@pytest.mark.parametrize("cores", [2, 3])
def test_event_core_beside_a_non_event_core_resource_estimate_matches_emitted_rtl(
    cores: int,
) -> None:
    """An event core and csr-scan-only cores on one level: `net_seq` gains its
    `event_done` input, and every core at the level exports the port."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the IF's `assumed-bound` notice
        plan = _event_plan(
            _two_branch_graph(), {"*": "csr-scan", _LIF_SELF_LOOP: "event-driven"},
            cores,
        )
    assert len({core.level for core in plan.cores}) == 1
    with_event = [
        any(
            isinstance(m, EventWeightMemory)
            for memories in core.weight_memory.values() for m in memories
        )
        for core in plan.cores
    ]
    assert any(with_event) and not all(with_event)
    _assert_matches_rtl(plan, cores)


def test_event_resource_estimate_matches_emitted_rtl_above_64_rows() -> None:
    """80 rows on one core: every non-uniform per-row lookup is a ROM, not a mux tree.

    The ROM's row-advance logic is the core sequencer's, shared (`_row_lookup_cost`'s
    `row_advance_priced`).
    """
    plan = _event_plan(
        _event_recurrent_graph(n_in=20, n=80),
        {"*": "csr-scan", _LIF_SELF_LOOP: "event-driven"}, 1,
    )
    assert _event_memories(plan)
    _assert_matches_rtl(plan, "80 rows")


def test_event_memory_is_the_entries_rom_plus_the_accumulator() -> None:
    """`memory_bits`/`memory_instances` for an event block, by hand.

    One entries ROM word (`dst_row` + `weight`) per nonzero and one accumulator word per
    destination row, two instances: the figure the exact-match tests check against the
    `nircast_ram_sp`/`nircast_ram_sdp` parameters.
    """
    from nircast.targets.verilog.resources import (
        _event_acc_width,
        _event_entry_weight_width,
    )

    pinned = {"*": "csr-scan", _LIF_SELF_LOOP: "event-driven"}
    graph = _event_recurrent_graph()
    plan = _event_plan(graph, pinned, 1)
    baseline = _event_plan(graph, {"*": "csr-scan"}, 1)
    [memory] = _event_memories(plan)
    [core] = plan.cores
    row_w = max(1, (core.n - 1).bit_length())
    entries_bits = (row_w + _event_entry_weight_width(memory)) * memory.nnz
    acc_bits = _event_acc_width(memory, core.n, 1) * core.n
    csr_rec = next(
        m for m in baseline.cores[0].weight_memory["input"]
        if m.source == core.population
    )
    assert isinstance(csr_rec, CSRWeightMemory)
    csr_rom_bits = (
        max(1, (csr_rec.source_width - 1).bit_length())
        + max(min_width(int(w)) for row in csr_rec.entries for _i, w in row)
    ) * csr_rec.nnz
    event_estimate = estimate_resources(plan)
    csr_estimate = estimate_resources(baseline)
    assert (
        event_estimate.memory_bits - csr_estimate.memory_bits
        == entries_bits + acc_bits - csr_rom_bits
    )
    assert event_estimate.memory_instances == csr_estimate.memory_instances + 1


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_event_cycles_per_timestep_is_the_static_ceiling(cores: int) -> None:
    """For an event block `cycles_per_timestep` is a worst-case ceiling.

    The actual count is data-dependent (`net_seq` exits early on `event_done`); the
    ceiling is `level_cycles`'s sum, which includes each core's
    `event_scatter_worst_case_cycles`.
    """
    from nircast.targets.verilog.structure import event_scatter_worst_case_cycles

    event = _event_plan(
        _event_recurrent_graph(), {"*": "csr-scan", _LIF_SELF_LOOP: "event-driven"},
        cores,
    )
    estimate = estimate_resources(event)
    assert estimate.cycles_per_timestep == sum(level_cycles(event))
    assert estimate.cycles_per_timestep >= max(
        event_scatter_worst_case_cycles(m) for m in _event_memories(event)
    )


# -- the "wide" event-dispatch engine (`event-wide`) ---------------------


def _shd_like(
    rng: np.random.Generator, n_in: int = 64, n_h: int = 40
) -> PopulationGraph:
    """`hwsim/test_event_driven_verilator.py::_shd_like`: binary input -> recurrent LIF
    -> LIF readout, every block fully connected, weights on the 2^-8 grid.
    """
    n_o = 8

    def q(a: np.ndarray) -> np.ndarray:
        return np.round(a * 256) / 256

    return _lower_cores_normalized(
        nir.NIRGraph(
            nodes={
                "input": _binary_input(n_in),
                "w_in": nir.Linear(weight=q(rng.normal(0, 0.96, (n_h, n_in)))),
                "h": _event_lif(n_h),
                "w_rec": nir.Linear(weight=q(rng.normal(0, 0.4, (n_h, n_h)))),
                "d": nir.Delay(delay=np.ones(n_h)),
                "w_out": nir.Linear(weight=q(rng.normal(0, 1.6, (n_o, n_h)))),
                "o": _event_lif(n_o),
                "output": _real_output(n_o),
            },
            edges=[
                ("input", "w_in"), ("w_in", "h"), ("h", "w_rec"), ("w_rec", "d"),
                ("d", "h"), ("h", "w_out"), ("w_out", "o"), ("o", "output"),
            ],
            type_check=False,
        )
    )


def _dispatches(plan: VerilogPlan) -> Counter[str]:
    return Counter(m.dispatch for m in _event_memories(plan))


@pytest.mark.parametrize("cores", [2, 3, 5])
def test_wide_event_resource_estimate_matches_emitted_rtl(cores: int) -> None:
    """Every block `event-wide` on a fully connected recurrent network.

    Covers per-row accumulator registers, the wide ROM, the per-lane add/clear logic,
    the registered readback select, and the constant-`touched` readback (one shared mux
    tree per core, however many wide blocks it has).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = _event_plan(
            _shd_like(np.random.default_rng(5)), {"*": "event-wide"}, cores,
            max_width=48,
        )
    dispatches = _dispatches(plan)
    assert dispatches["wide"] and not dispatches["list"], dispatches
    assert any(
        sum(isinstance(m, EventWeightMemory) for m in memories) > 1
        for core in plan.cores for memories in core.weight_memory.values()
    ), "a core should carry two wide blocks (input + self-loop) on one port"
    _assert_matches_rtl(plan, cores)


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_wide_event_beside_csr_scan_on_one_port_matches_emitted_rtl(cores: int) -> None:
    """The self-loop `event-wide`, the input block csr-scan, sharing one port."""
    plan = _event_plan(
        _event_recurrent_graph(), {"*": "csr-scan", _LIF_SELF_LOOP: "event-wide"},
        cores,
    )
    assert _dispatches(plan) == Counter({"wide": len(plan.cores)})
    assert all(
        any(isinstance(m, CSRWeightMemory) for m in core.weight_memory["input"])
        for core in plan.cores
    )
    _assert_matches_rtl(plan, cores)


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_wide_and_list_event_blocks_in_one_core_match_emitted_rtl(cores: int) -> None:
    """A wide engine (the self-loop) and a list engine (the binary input) in one core:
    the two readbacks' `touched` trees are distinct (a register vs a constant)."""
    plan = _event_plan(
        _event_recurrent_graph(),
        {"*": "event-driven", _LIF_SELF_LOOP: "event-wide"}, cores,
    )
    for core in plan.cores:
        assert sorted(
            m.dispatch for m in core.weight_memory["input"]
            if isinstance(m, EventWeightMemory)
        ) == ["list", "wide"]
    _assert_matches_rtl(plan, cores)


def test_wide_event_resource_estimate_matches_emitted_rtl_above_64_rows() -> None:
    """80 rows on one core: an 80-lane readback select and the row lookups as ROMs."""
    plan = _event_plan(
        _event_recurrent_graph(n_in=20, n=80),
        {"*": "csr-scan", _LIF_SELF_LOOP: "event-wide"}, 1,
    )
    assert _dispatches(plan) == Counter({"wide": 1})
    _assert_matches_rtl(plan, "80 rows, wide")


def test_wide_event_memory_is_one_rom_word_per_source_column() -> None:
    """`memory_bits`/`memory_instances` for a wide block, by hand.

    One ROM word per source column holding every row's weight (`core.n * weight_w`
    bits), one instance, and no accumulator memory (the lanes are registers).
    """
    pinned = {"*": "csr-scan", _LIF_SELF_LOOP: "event-wide"}
    graph = _event_recurrent_graph()
    plan = _event_plan(graph, pinned, 1)
    baseline = _event_plan(graph, {"*": "csr-scan"}, 1)
    [memory] = _event_memories(plan)
    [core] = plan.cores
    weight_w = max(min_width(int(w)) for col in memory.entries for _row, w in col)
    wide_bits = core.n * weight_w * memory.source_width
    csr_rec = next(
        m for m in baseline.cores[0].weight_memory["input"]
        if m.source == core.population
    )
    assert isinstance(csr_rec, CSRWeightMemory)
    csr_rom_bits = (
        max(1, (csr_rec.source_width - 1).bit_length())
        + max(min_width(int(w)) for row in csr_rec.entries for _i, w in row)
    ) * csr_rec.nnz
    wide_estimate = estimate_resources(plan)
    csr_estimate = estimate_resources(baseline)
    assert (
        wide_estimate.memory_bits - csr_estimate.memory_bits
        == wide_bits - csr_rom_bits
    )
    assert wide_estimate.memory_instances == csr_estimate.memory_instances


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_wide_event_cycles_per_timestep_is_the_static_ceiling(cores: int) -> None:
    """The wide ceiling (`source_width + 4` per block) is what `level_cycles` sums,
    and it is below the list engine's for the same plan."""
    from nircast.targets.verilog.structure import event_scatter_worst_case_cycles

    wide = _event_plan(
        _event_recurrent_graph(), {"*": "csr-scan", _LIF_SELF_LOOP: "event-wide"},
        cores,
    )
    listed = _event_plan(
        _event_recurrent_graph(), {"*": "csr-scan", _LIF_SELF_LOOP: "event-driven"},
        cores,
    )
    estimate = estimate_resources(wide)
    assert estimate.cycles_per_timestep == sum(level_cycles(wide))
    assert estimate.cycles_per_timestep >= max(
        event_scatter_worst_case_cycles(m) for m in _event_memories(wide)
    )
    assert estimate.cycles_per_timestep < estimate_resources(listed).cycles_per_timestep


def _empty_core_bias_graph() -> PopulationGraph:
    """`hwsim/test_empty_core_bias_verilator.py`'s shape.

    A binary input into an `Affine` whose first four rows have no nonzero weight but
    every row has a bias, so at two or more cores the first core's block is all zeros
    plus a bias. The bias alone sizes that core's `block_acc`
    (`structure.py::bias_fit_width`), and the LIF's `v` is non-negative, so it is read
    with `_state_operand`'s guard bit.
    """
    rng = np.random.default_rng(5)
    n_in, n = 16, 8
    weight = np.zeros((n, n_in))
    # Distinct positive weights, so `v` stays non-negative.
    weight[n // 2:] = rng.integers(1, 4, (n - n // 2, n_in)) * (
        rng.random((n - n // 2, n_in)) < 0.5
    )
    return _lower_cores_normalized(
        nir.NIRGraph(
            nodes={
                "input": _binary_input(n_in),
                "w": nir.Affine(weight=weight, bias=np.full(n, 0.6)),
                "pop": _event_lif(n),
                "output": _real_output(n),
            },
            edges=[("input", "w"), ("w", "pop"), ("pop", "output")],
            type_check=False,
        )
    )


@pytest.mark.parametrize("strategy", ["dense-scan", "event-driven", "event-wide"])
@pytest.mark.parametrize("cores", [2, 3])
def test_empty_core_with_bias_resource_estimate_matches_emitted_rtl(
    strategy: str, cores: int
) -> None:
    plan = _event_plan(_empty_core_bias_graph(), {"*": strategy}, cores)
    assert not plan.cores[0].state_widths["v"].signed
    _assert_matches_rtl(plan, (strategy, cores))


@pytest.mark.parametrize("strategy", ["event-driven", "event-wide"])
def test_an_event_blocks_bias_rom_gets_its_init_file(
    strategy: str, tmp_path: Path
) -> None:
    """80 rows on one core with a non-uniform bias: the event step's bias lookup is a
    ROM (`_row_lookup_kind`), and `_render_core_hex_files` must write its `INIT_FILE`.
    """
    import re

    from nircast.targets.verilog.emit import emit_artifact

    rng = np.random.default_rng(1)
    n_in, n = 16, 80
    weight = rng.integers(1, 3, (n, n_in)) * (rng.random((n, n_in)) < 0.3) * 0.5
    graph = _lower_cores_normalized(
        nir.NIRGraph(
            nodes={
                "input": _binary_input(n_in),
                "w": nir.Affine(weight=weight, bias=rng.normal(0, 0.2, n)),
                "pop": _event_lif(n),
                "output": _real_output(n),
            },
            edges=[("input", "w"), ("w", "pop"), ("pop", "output")],
            type_check=False,
        )
    )
    plan = _event_plan(graph, {"*": strategy}, 1)
    assert _event_memories(plan)
    emit_artifact(plan, tmp_path)
    rtl = "".join(path.read_text() for path in tmp_path.glob("*.v"))
    referenced = set(re.findall(r'INIT_FILE\("([^"]+)"\)', rtl))
    assert any("_bias_" in name for name in referenced)
    assert {name for name in referenced if not (tmp_path / name).exists()} == set()


# -- the streaming event readback (one row per cycle) ---------------------------


def _event_affine_graph(n_h: int, n_in: int = 24) -> PopulationGraph:
    """Binary input -> `Affine` (per-row bias) -> recurrent LIF -> output.

    With `n_h` above 64 the bias column is a ROM, read through the prefetch row.
    """
    rng = np.random.default_rng(9)

    def q(a: np.ndarray) -> np.ndarray:
        return np.round(a * 256) / 256

    return _lower_cores_normalized(
        nir.NIRGraph(
            nodes={
                "input": _binary_input(n_in),
                "w_in": nir.Affine(
                    weight=q(rng.normal(0, 0.9, (n_h, n_in))),
                    bias=q(rng.normal(0, 0.3, n_h)),
                ),
                "h": _event_lif(n_h),
                "w_rec": nir.Linear(weight=q(rng.normal(0, 0.3, (n_h, n_h)))),
                "d": nir.Delay(delay=np.ones(n_h)),
                "output": _real_output(n_h),
            },
            edges=[
                ("input", "w_in"), ("w_in", "h"), ("h", "output"),
                ("h", "w_rec"), ("w_rec", "d"), ("d", "h"),
            ],
            type_check=False,
        )
    )


@pytest.mark.parametrize("strategy", ["event-driven", "event-wide"])
@pytest.mark.parametrize(("n_h", "cores"), [(20, 1), (20, 3), (80, 1), (150, 2)])
def test_streaming_event_core_resource_estimate_matches_emitted_rtl(
    strategy: str, n_h: int, cores: int
) -> None:
    """Every block event-driven / event-wide, with a bias (a ROM above 64 rows per
    core).

    Covers the streaming sequencer: no `gather_cycle`, `block_acc` or `port_total`; a
    primed flag; the bias ROM read through the prefetch row; a combinational port sum.
    """
    plan = _event_plan(_event_affine_graph(n_h), {"*": strategy}, cores)
    assert any(core_is_event_streaming(core) for core in plan.cores)
    assert any(m.bias is not None for m in _event_memories(plan))
    _assert_matches_rtl(plan, (strategy, n_h, cores))


def test_core_is_event_streaming_needs_every_block_to_be_an_event_block() -> None:
    graph = _event_recurrent_graph()
    every = _event_plan(graph, {"*": "event-driven"}, 1)
    mixed = _event_plan(graph, {"*": "csr-scan", _LIF_SELF_LOOP: "event-driven"}, 1)
    plain = _event_plan(graph, {"*": "csr-scan"}, 1)
    assert [core_is_event_streaming(c) for c in every.cores] == [True]
    assert [core_is_event_streaming(c) for c in mixed.cores] == [False]
    assert [core_is_event_streaming(c) for c in plain.cores] == [False]


@pytest.mark.parametrize("strategy", ["event-driven", "event-wide"])
def test_streaming_core_cycles_are_one_row_per_cycle(strategy: str) -> None:
    """The cost model: one cycle per row, one priming cycle, the pipeline drain and the
    scatter ceiling; the generic per-row window is `max(g, 1) + 1` with `g` the event
    steps' 2 cycles each."""
    plan = _event_plan(_event_recurrent_graph(), {"*": strategy}, 2)
    for core in plan.cores:
        assert core_is_event_streaming(core)
        assert core_row_gather_cycles(core) == (1,) * core.n
        assert core_row_neuron_cycles(core) == (1,) * core.n
        merged = event_wide_merge_groups(core)
        ceilings = [
            event_scatter_worst_case_cycles(m)
            for port, ms in core.weight_memory.items()
            for i, m in enumerate(ms)
            if not any(i in g for g in merged.get(port, ()))
        ] + [
            event_wide_group_scatter_cycles([core.weight_memory[port][i] for i in g])
            for port, groups in merged.items() for g in groups
        ]
        scatter = max(ceilings)
        assert core_cycles(core) == 1 + core.n + core_pipeline_depth(core) + scatter
    if strategy == "event-wide":  # the input and recurrent blocks share one engine
        assert any(event_wide_merge_groups(core) for core in plan.cores)


def _wired_event_graph(source: str, n: int = 12) -> PopulationGraph:
    """An event block from the binary input plus an identity edge from ``a`` (a LIF:
    shift-register history, or a leaky integrator: memory-realized history)."""
    rng = np.random.default_rng(4)
    a = (
        _event_lif(n) if source == "lif"
        else nir.LI(tau=np.full(n, 4.0), r=np.ones(n), v_leak=np.zeros(n))
    )
    return _lower_cores_normalized(
        nir.NIRGraph(
            nodes={
                "input": _binary_input(n),
                "w_a": nir.Linear(weight=_sparse_weights(rng, (n, n), 0.5) + 1.0),
                "a": a,
                "w_b": nir.Linear(weight=_sparse_weights(rng, (n, n), 0.5) + 1.0),
                "b": _event_lif(n),
                "output": _real_output(n),
            },
            edges=[
                ("input", "w_a"), ("w_a", "a"), ("input", "w_b"), ("w_b", "b"),
                ("a", "b"), ("b", "output"),
            ],
            type_check=False,
        )
    )


@pytest.mark.parametrize("source", ["lif", "li"])
@pytest.mark.parametrize("strategy", ["event-driven", "event-wide"])
def test_streaming_core_with_wired_fan_in_matches_emitted_rtl(
    source: str, strategy: str
) -> None:
    from nircast.targets.verilog.structure import history_realization_by_source

    plan = _event_plan(_wired_event_graph(source), {"*": strategy}, 3)
    wired = [
        core for core in plan.cores
        if any(f.groups for fans in core.wired_fan_in.values() for f in fans)
    ]
    assert wired and all(core_is_event_streaming(core) for core in wired)
    memory_sources = {
        s for s, kind in history_realization_by_source(plan).items() if kind == "memory"
    }
    assert bool(memory_sources) == (source == "li")
    _assert_matches_rtl(plan, (source, strategy))


#: Output-first (fire-first) shapes, `(kinds, chain_graph kwargs)`.
_OUTPUT_FIRST_SHAPES = {
    "alif_undelayed": (["lif", "alif", "lif"], {"recurrence": {1: 0}}),
    "alif_delay_1": (["lif", "alif", "lif"], {"recurrence": {1: 1}}),
    "alif_delay_2_skip": (
        ["alif", "lif", "lif"], {"recurrence": {0: 2}, "skip": (0, 2, 1)}
    ),
    "memory_output_first_undelayed": (["lif", "fli", "lif"], {"recurrence": {1: 0}}),
    "memory_output_first_delay_2": (["lif", "fli", "lif"], {"recurrence": {1: 2}}),
}


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("cores", [3, 5])
@pytest.mark.parametrize(
    "strategy", ["dense-scan", "csr-scan", "event-driven", "event-wide"]
)
@pytest.mark.parametrize("shape", sorted(_OUTPUT_FIRST_SHAPES))
def test_output_first_core_resource_estimate_matches_emitted_rtl(
    shape: str, strategy: str, cores: int, overlap: bool
) -> None:
    """A core that needs the output-only pre-pass (`core_needs_output_first_split`).

    Covers its sequencer, the `output_dependencies` subset of the body evaluated off the
    raw state reads, the per-row capture select and (memory-realized) the commit muxes,
    plus the population's `output_ready_prev`.
    """
    from tests.test_verilog_overlap import chain_graph, overlap_plan

    kinds, kw = _OUTPUT_FIRST_SHAPES[shape]
    if "fli" in kinds and strategy.startswith("event"):
        pytest.skip("a graded source cannot feed an event block")
    plan = overlap_plan(chain_graph(kinds, **kw), strategy, cores, overlap=overlap)
    assert any(core_needs_output_first_split(c) for c in plan.cores)
    _assert_matches_rtl(plan, (shape, strategy, cores, overlap))


@pytest.mark.parametrize("cores", [1, 3])
def test_two_dense_blocks_of_one_port_share_their_address_multiply(cores: int) -> None:
    """Two dense blocks of one port with same-width sources share one address multiply.

    The Builder hash-conses `row * source_width`, so there is one multiply, not one per
    block.
    """
    from tests.test_verilog_lower import _config

    plan = lower(_two_block_graph(), _config(), arch="cores", cores=cores)
    assert sum(
        isinstance(m, WeightMemory)
        for core in plan.cores for ms in core.weight_memory.values() for m in ms
    ) >= 2
    _assert_matches_rtl(plan, ("two-block", cores))
