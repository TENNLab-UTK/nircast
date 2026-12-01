"""`VerilogPlan` structure facts shared by `emit.py` and `resources.py`.

Every function here reads only plan objects, never a `Builder` or RTL. The emitter
uses them to size the wires and registers it builds, the cost model to count them, so
the two cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from nirx.primitives.expr import Literal, PrimitiveDef
from nirx.primitives.types import DType

from nircast.analysis.ranges import WordLength
from nircast.analysis.recurrence import primitive_feedthrough
from nircast.diagnostics import NircastError
from nircast.targets.verilog.plan import (
    BoundaryPlan,
    ConvWeightMemory,
    CorePlan,
    CSRWeightMemory,
    EventWeightMemory,
    FanIn,
    NeuronPlan,
    PoolPlan,
    VerilogPlan,
    WeightMemory,
)

__all__ = [
    "FIRE_FIRST_PREPASS_MODES",
    "PIPELINED_GATHER_LATENCY",
    "SPIKING_HISTORY_AUTO_MIN_N",
    "SPIKING_HISTORY_MODES",
    "UNPIPELINED_GATHER_LATENCY",
    "ConvLaneShape",
    "EventListPlan",
    "EventListSegment",
    "EventListSource",
    "OverlapReads",
    "boundary_drain_cycles",
    "boundary_gather_cycles",
    "boundary_is_binary",
    "boundary_realization_by_name",
    "check_overlap",
    "const_real_mul",
    "conv_lane_shape",
    "core_cycles",
    "core_has_undelayed_self_read",
    "core_is_conv_laned",
    "core_is_event_streaming",
    "core_needs_output_first_split",
    "core_pipeline_depth",
    "core_row_gather_cycles",
    "core_row_neuron_cycles",
    "event_list_count_width",
    "event_list_index_width",
    "event_list_plan",
    "event_list_replica_depth",
    "event_queue_depth",
    "event_scatter_worst_case_cycles",
    "event_source_frac_bits",
    "event_wide_group_scatter_cycles",
    "event_wide_merge_groups",
    "gather_term_width",
    "history_realization_by_source",
    "input_boundary_width",
    "level_cycles",
    "levels_with_pools",
    "memory_is_pipelined",
    "min_width",
    "output_wired_sources",
    "overlap_output_lag",
    "overlap_physical_depths",
    "overlap_reads",
    "overlap_source_levels",
    "parallel_boundary_chain_depth",
    "parallel_boundary_late_depths",
    "pool_cycles",
    "population_commits_early",
    "population_hist_signed",
    "population_hist_width",
    "referenced_sources",
    "serial_bank_offsets",
    "source_n",
    "spiking_history_bus_readers",
    "timestep_cycle_ceiling",
    "two_shift_form",
    "walker_uses_lookahead",
    "wl",
]

# Pipelined weight reads: a ROM-backed weight read with a multiply (dense
# `WeightMemory`, `CSRWeightMemory`, or a `ConvWeightMemory` with a kernel) gets a
# memory output register (DO_REG) plus a registered DSP product, so its
# address-to-accumulate latency is 3 cycles instead of 1, and its finalize
# (frac-shift, bias, port_total add) runs one cycle later on a settled `block_acc`.
# `EventWeightMemory` (no ROM, no multiply) and a kernel-less `ConvWeightMemory` (an
# implicit-gain mux) have no chain worth pipelining and keep the 1-cycle latency.
# Shared by `_memory_row_cycles` here and `emit.py`'s `_gather_schedule`,
# `_build_core_module` and `_build_boundary_gather_engine`.
PIPELINED_GATHER_LATENCY = 3
UNPIPELINED_GATHER_LATENCY = 1


def memory_is_pipelined(
    memory: WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory,
) -> bool:
    """Whether reads from ``memory`` use the pipelined gather latency.

    True for a ROM-backed weight feeding a multiply, false for `EventWeightMemory` and
    a kernel-less `ConvWeightMemory` (see `PIPELINED_GATHER_LATENCY`)."""
    if isinstance(memory, EventWeightMemory):
        return False
    if isinstance(memory, ConvWeightMemory):
        return bool(memory.kernel)
    return True


#: `NeuronPlan` and `CorePlan` both carry `output_widths` as
#: `Mapping[str, WordLength]`, which is all `population_hist_width` and
#: `population_hist_signed` need. A union rather than a `Protocol`: a `Protocol` with
#: a mutable attribute is invariant for structural matching, so mypy would reject
#: `Sequence[NeuronPlan]` and `Sequence[CorePlan]`.
_HasOutputWidths = NeuronPlan | CorePlan


def two_shift_form(c: int) -> tuple[int, int | None] | None:
    """``c`` as ``2**a`` (returned ``(a, None)``) or ``2**a - 2**b`` (``(a, b)``), else
    ``None``. Same test as `analysis/peephole.py::_strength_reduce`: a positive ``c``
    whose lowest set bit ``low`` satisfies ``c + low == 2**a`` is a contiguous run of
    one-bits."""
    if c <= 0:
        return None
    if c & (c - 1) == 0:
        return c.bit_length() - 1, None
    low = c & -c
    top = c + low
    if top & (top - 1) == 0:
        return top.bit_length() - 1, low.bit_length() - 1
    return None


def const_real_mul(
    ast: PrimitiveDef, node: object, frac_bits: int
) -> tuple[int, int, int | None, int] | None:
    """Whether a `mul` node is a ``generic fixed<w,f>`` multiply by a REAL constant
    that quantizes to a power of two or a contiguous run of one-bits.

    `emit.py` realizes such a multiply as shift-and-subtract and `resources.py` costs
    it the same way (`analysis/peephole.py` only reduces INT-typed multiplies). Returns
    ``(other, high, low, c_raw)``: the operand position of the non-constant side and
    the constant's two-shift form (``low`` is ``None`` for a single power of two). The
    caller checks the REAL x REAL / ``frac_bits`` precondition."""
    for position, other in ((0, 1), (1, 0)):
        cnode = ast.values[node.args[position]]  # type: ignore[attr-defined]
        if cnode.op != "const" or cnode.type is not DType.REAL:
            continue
        c_raw = round(float(cnode.value) * (1 << frac_bits))
        form = two_shift_form(c_raw)
        if form is not None:
            return other, form[0], form[1], c_raw
    return None


def min_width(value: int) -> int:
    """The smallest `w >= 1` such that ``value`` fits in a signed `w`-bit field.

    The emitter's literal-sizing rule, shared so `resources.py` sizes literals the same
    way."""
    if value == 0:
        return 1
    if value > 0:
        return value.bit_length() + 1
    return (-value - 1).bit_length() + 1


def wl(word_length: WordLength) -> int:
    """A declared `WordLength.w`, floored at 1 bit.

    `word_length()` returns `w=0` for a value proven always 0, but Verilog has no 0-bit
    signal."""
    return max(word_length.w, 1)


def population_hist_width(neurons: Sequence[_HasOutputWidths]) -> int:
    """The population-wide history width: the max over neurons of the output port's
    width, derived from `output_widths` alone.

    Takes a population's `NeuronPlan`s (spatial) or `CorePlan`s (cores). An
    event-classified population (`is_event`, uniform across the population) narrows to
    one bit. This function, not `HistoryPlan.width`, is what `emit.py` and
    `resources.py` size the history register and bus from."""
    if neurons[0].is_event:
        return 1
    words = [next(iter(n.output_widths.values())) for n in neurons]
    if not any(w.signed for w in words):
        return max(wl(w) for w in words)
    # A signed history word must also hold every unsigned member's word
    # zero-extended: `word_length` reserves no sign bit for a non-negative range, so a
    # w-bit unsigned value needs w + 1 signed bits.
    return max(wl(w) + (0 if w.signed else 1) for w in words)


def population_hist_signed(neurons: Sequence[_HasOutputWidths]) -> bool:
    """Whether this population's history bus is read as signed.

    `any` of the members' `WordLength.signed`. An event population's one bit is always
    unsigned."""
    if neurons[0].is_event:
        return False
    return any(next(iter(n.output_widths.values())).signed for n in neurons)


def gather_term_width(weight_w: int, elem_w: int, frac_bits: int) -> int:
    """The bit-growth width of one `weight * source` gather term.

    Used by `emit.py` for `product_w` (dense, CSR, conv, boundary and event-scatter
    terms) and by `resources.py`.

    A 1-bit (event) source term is a mux plus a free `weight << frac_bits` shift (see
    `emit.py::_build_fan_in`), which restores the scale a `weight_fixed * 2**frac_bits`
    multiply would give, so its width is `weight_w + frac_bits`. Using the 1-bit
    storage width instead would undersize the accumulator by `frac_bits + 1` bits.
    Reduces to `weight_w + elem_w` when `elem_w != 1` or `frac_bits == 0`.

    ``frac_bits`` must be the source's pre-narrowing scale,
    `event_source_frac_bits(...)[memory.source]`, not the reading block's
    `memory.frac_bits`/`group.frac_bits`. They differ for identity/wired connections and
    bare pools, which force the block's `frac_bits` to 0 (see `plan.py::FanInGroup`).
    `interp.py` never reads register widths, so only RTL simulation would catch a
    mismatch.
    """
    return weight_w + (frac_bits if elem_w == 1 else elem_w)


def bias_fit_width(
    acc_width: int, bias: Sequence[int] | None, frac_bits: int
) -> int:
    """The serial gather's `block_acc` width once the block's bias must also fit.

    The finalize adds the bias to the `frac_bits`-shifted sum inside `block_acc`'s
    width, which is otherwise sized from the weight terms alone. A core with no nonzero
    weights gets a narrow accumulator, so a large bias would wrap.

    Widens only when the bias dominates the shifted sum (its natural signed width is at
    least ``acc_width - frac_bits``); then ``bias_w + 1`` bits hold the sum exactly.
    Otherwise returns ``acc_width`` unchanged.
    """
    if bias is None:
        return acc_width
    bias_w = max((min_width(int(v)) for v in bias), default=1)
    if bias_w < acc_width - frac_bits:
        return acc_width
    return max(acc_width, bias_w + 1)


def boundary_is_binary(clip: tuple[Literal, Literal] | None, frac_bits: int) -> bool:
    """Whether a declared input boundary's clip is exactly ``{0, 1}``.

    True for a native-integer (``frac_bits == 0``) boundary with range ``[0, 1]``, or
    ``dtype=bool`` (``(False, True)`` compares equal to ``(0, 1)``). The clip is the
    user's declared contract, so no inference is involved. A ``frac_bits > 0``
    boundary quantizes its clip to ``(0, 2**frac_bits)``, so it never takes the
    one-bit path; the input dtype must be a native ``int``.
    """
    return frac_bits == 0 and clip == (0, 1)


def input_boundary_width(boundary: BoundaryPlan) -> int:
    assert boundary.clip is not None
    if boundary_is_binary(boundary.clip, boundary.frac_bits):
        return 1
    lo, hi = boundary.clip
    return max(min_width(int(lo)), min_width(int(hi)))


def source_n(plan: VerilogPlan) -> dict[str, int]:
    counts: dict[str, int] = {pid: len(ns) for pid, ns in plan.by_population().items()}
    counts.update(
        {pid: sum(c.n for c in cs) for pid, cs in plan.cores_by_population().items()}
    )
    for boundary in plan.boundaries:
        counts[boundary.name] = boundary.n
    # Cores mode: a promoted pool's `n` is per chunk (like `CorePlan.n`), so the
    # whole-pool source width is the sum over chunks sharing one `.population`. A
    # spatial pool groups to a one-element list.
    for pool_id, chunks in plan.pools_by_pool().items():
        counts[pool_id] = sum(p.n for p in chunks)
    return counts


def referenced_sources(plan: VerilogPlan) -> dict[str, int]:
    """Source name -> deepest delay depth read by any consumer.

    Consumers are neuron/core fan-ins, weight memories, output boundaries and pools.
    Only these sources get a history register. A `WeightMemory`'s `source_width`
    already encodes the delay-expanded index space `FanInTerm.index` uses (see
    `plan.py::WeightMemory`).
    """
    counts = source_n(plan)
    depths: dict[str, int] = {}

    def note(fan_in: FanIn) -> None:
        for group in fan_in.groups:
            for term in group.terms:
                for source, index in term.leaf_taps():
                    depth, _ = divmod(index, counts[source])
                    depths[source] = max(depths.get(source, 0), depth)

    def note_memory(
        memory: WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory,
    ) -> None:
        max_index = (
            memory.last_index
            if isinstance(memory, EventWeightMemory)
            else memory.source_width - 1
        )
        depth, _ = divmod(max_index, counts[memory.source])
        depths[memory.source] = max(depths.get(memory.source, 0), depth)

    for neuron in plan.neurons:
        for fan_in in neuron.fan_in.values():
            note(fan_in)
    for core in plan.cores:
        for fan_ins in core.wired_fan_in.values():
            for fan_in in fan_ins:
                note(fan_in)
        for memories in core.weight_memory.values():
            for memory in memories:
                note_memory(memory)
    for boundary in plan.boundaries:
        if boundary.fan_in is not None:
            for fan_in in boundary.fan_in:
                note(fan_in)
        if boundary.weight_memory is not None:
            for memory in boundary.weight_memory:
                note_memory(memory)
    for pool in plan.pools:
        # A pool consumes its raw source: through `fan_in` under spatial, through
        # each chunk's `weight_memory` under cores. A pool's own id is found as a
        # referenced source by the loops above, via whatever block reads it.
        if pool.fan_in is not None:
            for fan_in in pool.fan_in:
                note(fan_in)
        if pool.weight_memory is not None:
            for memory in pool.weight_memory:
                note_memory(memory)
    return depths


def pool_read_sources(plan: VerilogPlan) -> set[str]:
    """Sources a promoted pool chunk reads through its `weight_memory` (cores mode).

    A memory-realized one needs the commit-cycle read slot
    (`emit.py::_MemorySource.read_slot`): the pool issues its first read in the cycle
    the source's slot advances."""
    return {
        memory.source
        for pool in plan.pools
        for memory in pool.weight_memory or ()
    }


_HISTORY_REALIZATIONS = ("shift-register", "memory")

#: `VerilogPlan.spiking_history`'s values (`target_options["spiking_history"]`).
SPIKING_HISTORY_MODES = ("shift-register", "memory", "auto")
#: `target_options["fire_first_prepass"]`: `"always"` (default) runs the output-only
#: pre-pass for every fire-first population that reads itself; `"undelayed"` only
#: for one with a nonzero undelayed self-read (`core_needs_output_first_split`,
#: `core_has_undelayed_self_read`).
FIRE_FIRST_PREPASS_MODES = ("always", "undelayed")
#: `spiking_history=auto` banks an eligible event-classified population only from
#: this many neurons up: below it the flat bus (`n * (D + 2)` flip-flops and an `n:1`
#: select per reader) costs less than one ring-buffer replica per reader plus its
#: address arithmetic (`resources.py`'s model).
SPIKING_HISTORY_AUTO_MIN_N = 512


def spiking_history_bus_readers(plan: VerilogPlan) -> dict[str, str]:
    """Event-classified population -> the first block (core id or boundary name) that
    reads it through an event engine.

    An `EventWeightMemory` reader (scatter search, list walker or streaming core) needs
    the flat `hist` bus or the population's event lists, so the population must stay
    ``"shift-register"``. Every other reader has a memory-source read path, so a
    population absent from this map may be banked."""
    event_pops = {
        pid for pid, cores in plan.cores_by_population().items() if cores[0].is_event
    }
    found: dict[str, str] = {}
    for core in sorted(plan.cores, key=lambda c: c.id):
        for memories in core.weight_memory.values():
            for memory in memories:
                if (
                    isinstance(memory, EventWeightMemory)
                    and memory.source in event_pops
                ):
                    found.setdefault(memory.source, core.id)
    for boundary in plan.boundaries:
        for memory in boundary.weight_memory or ():
            if isinstance(memory, EventWeightMemory) and memory.source in event_pops:
                found.setdefault(memory.source, boundary.name)
    return found


def output_wired_sources(plan: VerilogPlan) -> set[str]:
    """Sources an output boundary reads through its wired (identity) fan-in.

    A memory-realized one would need one ring-buffer replica per output element
    (`emit.py::_build_top_module`'s `top_read_tap`), so `spiking_history=auto` never
    banks one."""
    found: set[str] = set()
    for boundary in plan.boundaries:
        for fan_in in boundary.fan_in or ():
            for group in fan_in.groups:
                for term in group.terms:
                    found.update(source for source, _index in term.leaf_taps())
    return found


def history_realization_by_source(plan: VerilogPlan) -> dict[str, str]:
    """The spike-history realization per source: ``"memory"`` (producer-banked,
    reader-replicated) or ``"shift-register"`` (flat bus).

    Keyed by every population and pool id `referenced_sources` finds a reader for.
    `plan.history` covers only sources with `history_depth() >= 1`; this function
    also covers depth-0 feedforward populations, and is what `emit.py` and
    `resources.py` use. Boundaries are excluded (see `boundary_realization_by_name`).

    An event-classified population defaults to ``"shift-register"``: its history is
    already one bit wide, and the event-scatter engine
    (`emit.py::_event_priority_find`) needs whole-bus visibility to find the lowest
    fired column. `spiking_history` may bank it when no reader needs the bus
    (`spiking_history_bus_readers`). A pool is never event-classified.

    Under `arch="spatial"` (no cores) every source is ``"shift-register"``.

    A ``--pin`` outside `_HISTORY_REALIZATIONS`, or ``"memory"`` for an event-classified
    population that must stay on the bus, raises `NircastError`.
    """
    boundary_names = {boundary.name for boundary in plan.boundaries}
    sources = [s for s in referenced_sources(plan) if s not in boundary_names]
    if not plan.cores:
        return dict.fromkeys(sources, "shift-register")
    is_event_by_population = {
        pid: cores[0].is_event for pid, cores in plan.cores_by_population().items()
    }
    overrides = plan.config.strategy_overrides
    mode = plan.spiking_history
    bus_readers = spiking_history_bus_readers(plan) if mode != "shift-register" else {}
    counts = source_n(plan) if mode == "auto" else {}
    output_wired = output_wired_sources(plan) if mode == "auto" else set()
    result: dict[str, str] = {}
    for source in sources:
        is_event = is_event_by_population.get(source, False)
        if is_event and mode != "shift-register":
            direct = overrides.get(source)
            if direct is not None and direct not in _HISTORY_REALIZATIONS:
                raise NircastError(
                    "unknown-strategy",
                    f"strategy {direct!r} is not one of {list(_HISTORY_REALIZATIONS)}",
                )
            if direct == "memory" and source in bus_readers:
                raise NircastError(
                    "spiking-history-needs-bus",
                    f"population {source!r} is read by event block "
                    f"{bus_readers[source]!r}, which needs its flat history bus; it "
                    f"cannot be pinned 'memory' (pin 'shift-register' or drop the pin)",
                )
            if direct is not None:
                result[source] = direct
            elif source in bus_readers:
                result[source] = "shift-register"
            elif mode == "memory" or (
                counts[source] >= SPIKING_HISTORY_AUTO_MIN_N
                and source not in output_wired
            ):
                result[source] = "memory"
            else:
                result[source] = "shift-register"
            continue
        # A source-named pin is validated strictly: `source` is never a weight
        # traversal block key, so it cannot collide with another axis. The `'*'`
        # wildcard is shared by every axis's `--pin`, so a `'*=event-driven'` meant
        # for weight traversal must not raise here; it is honored only when it is a
        # valid history value (same tolerance as `_traversal_choice`).
        pin = overrides.get(source)
        if pin is not None and pin not in _HISTORY_REALIZATIONS:
            raise NircastError(
                "unknown-strategy",
                f"strategy {pin!r} is not one of {list(_HISTORY_REALIZATIONS)}",
            )
        if pin is None:
            wildcard = overrides.get("*")
            pin = wildcard if wildcard in _HISTORY_REALIZATIONS else None
        if is_event:
            if pin == "memory":
                raise NircastError(
                    "unsupported-stage-for-arch",
                    f"population {source!r} is event-classified and must stay "
                    f"'shift-register' — pin 'shift-register' for it, or leave the "
                    f"spike-history choice unpinned (or compile with "
                    f"spiking_history=memory)",
                )
            result[source] = "shift-register"
        elif pin is not None:
            result[source] = pin
        else:
            result[source] = "memory"
    return result


_BOUNDARY_REALIZATIONS = ("parallel", "memory")


def boundary_realization_by_name(plan: VerilogPlan) -> dict[str, str]:
    """The boundary realization per boundary name: ``"memory"`` or ``"parallel"``.

    ``"memory"`` is a write port into a producer-banked, reader-replicated bank for an
    input boundary and a registered, addressed read port for an output boundary.
    ``"parallel"`` is the flat bus. Both `emit.py` and `resources.py` read this;
    `BoundaryPlan.style` is unused.

    Under `arch="spatial"` every boundary is ``"parallel"``. A `--pin` outside
    `_BOUNDARY_REALIZATIONS` raises `NircastError`.
    """
    overrides = plan.config.strategy_overrides
    result: dict[str, str] = {}
    # An event-driven block reads its source as one flat bus (the priority encoder sees
    # every column at once), so an input boundary feeding one stays `"parallel"`.
    event_fed = {
        memory.source
        for core in plan.cores
        for memories in core.weight_memory.values()
        for memory in memories
        if isinstance(memory, EventWeightMemory)
    }
    for boundary in plan.boundaries:
        if not plan.cores:
            result[boundary.name] = "parallel"
            continue
        pin = overrides.get(boundary.name)
        if pin is not None and pin not in _BOUNDARY_REALIZATIONS:
            raise NircastError(
                "unknown-strategy",
                f"strategy {pin!r} is not one of {list(_BOUNDARY_REALIZATIONS)}",
            )
        if boundary.kind == "input" and boundary.name in event_fed:
            if pin == "memory":
                raise NircastError(
                    "event-driven-boundary-needs-parallel",
                    f"input boundary {boundary.name!r} feeds an event-driven block, "
                    f"which reads its source as a flat bus; it cannot be pinned "
                    f"'memory' (drop the pin or use 'parallel')",
                )
            result[boundary.name] = "parallel"
            continue
        if pin is None:
            wildcard = overrides.get("*")
            pin = wildcard if wildcard in _BOUNDARY_REALIZATIONS else None
        result[boundary.name] = pin if pin is not None else "memory"
    return result


def hist_widths_and_signs(
    plan: VerilogPlan, referenced: Mapping[str, int]
) -> tuple[dict[str, int], dict[str, bool]]:
    """History width and signedness of every referenced population, input boundary
    and pool, as `render_modules` computes them before building anything."""
    by_population = plan.by_population()
    widths: dict[str, int] = {}
    signs: dict[str, bool] = {}
    for pid, neurons in by_population.items():
        if pid in referenced:
            widths[pid] = population_hist_width(neurons)
            signs[pid] = population_hist_signed(neurons)
    for pid, cores in plan.cores_by_population().items():
        if pid in referenced:
            widths[pid] = population_hist_width(cores)
            signs[pid] = population_hist_signed(cores)
    for boundary in plan.boundaries:
        if boundary.kind == "input":
            widths[boundary.name] = input_boundary_width(boundary)
            # `input_boundary_width` reserves a sign bit, so the bus reads as signed,
            # except the one-bit binary case, whose bit holds `{0, 1}`, not `{0, -1}`.
            signs[boundary.name] = not boundary_is_binary(
                boundary.clip, boundary.frac_bits
            )
    for pool_id, chunks in plan.pools_by_pool().items():
        # A pool has no `output_widths`; `lower.py` computed its width and
        # signedness once, identically on every chunk, so read them directly.
        if pool_id in referenced:
            widths[pool_id] = chunks[0].width
            signs[pool_id] = chunks[0].signed
    return widths, signs


def event_source_frac_bits(
    plan: VerilogPlan, referenced: Mapping[str, int]
) -> dict[str, int]:
    """`frac_bits` of each event-narrowed population source before narrowing.

    That is the shift that reconstructs the true value (`0` or `1 << frac_bits`) from
    the stored bit. Boundaries are never event-classified.

    The consuming block's `memory.frac_bits`/`group.frac_bits` cannot be used: an
    identity/wired connection has `frac_bits == 0` by convention (see
    `plan.py::FanInGroup`), which is right for a full-width tap but wrong for a
    narrowed one, whose bit still needs rescaling to the source's scale. `interp.py`
    never reads register widths, so only RTL simulation would catch a mismatch.

    Read from the output word's `WordLength.f`."""
    result: dict[str, int] = {}
    for pid, neurons in plan.by_population().items():
        if pid in referenced and neurons[0].is_event:
            result[pid] = max(
                next(iter(n.output_widths.values())).f for n in neurons
            )
    for pid, cores in plan.cores_by_population().items():
        if pid in referenced and cores[0].is_event:
            result[pid] = max(
                next(iter(c.output_widths.values())).f for c in cores
            )
    return result


def _memory_row_cycles(
    memories: Sequence[
        WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory
    ],
    row: int,
) -> int:
    """One row's gather-cycle cost over every block feeding one port (or a boundary's
    whole block list).

    Each block costs one address-issue cycle per stored entry plus its drain latency
    (a registered read: address in cycle *k*, data valid in *k+1*). Entries per block:

    - dense `WeightMemory`: every delay-expanded column, zeros included
      (`source_width`);
    - `CSRWeightMemory`: this row's nonzeros (`row_nnz[row]`), which varies by row, so
      the function takes an explicit `row`;
    - `ConvWeightMemory`: every kernel tap (`kernel_size`), out-of-bounds and zero taps
      included. `AvgPool2d`'s division composes combinationally off the accumulator
      in the drain cycle, like every other finalize;
    - `EventWeightMemory`: 1, the destination accumulator's readback. The scatter
      phase runs once per core, not per row, so its cost is
      `event_scatter_worst_case_cycles`, added once in `core_cycles`.

    A pipelined block drains in `PIPELINED_GATHER_LATENCY` cycles. The row's trailing
    settle cycle (port_total's register) is a once-per-row cost, so it is not added
    here; `core_row_gather_cycles` and `boundary_gather_cycles` add it once, based on
    `_schedule_tail_is_pipelined`.
    """
    total = 0
    for memory in memories:
        drain = (
            PIPELINED_GATHER_LATENCY if memory_is_pipelined(memory)
            else UNPIPELINED_GATHER_LATENCY
        )
        if isinstance(memory, EventWeightMemory):
            total += 1 + drain
        elif isinstance(memory, ConvWeightMemory):
            total += memory.kernel_size + drain
        elif isinstance(memory, CSRWeightMemory):
            total += memory.row_nnz[row] + drain
        else:
            total += memory.source_width + drain
    return total


def _schedule_tail_is_pipelined(
    memories: Sequence[
        WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory
    ],
) -> bool:
    """True iff the last scheduled block in ``memories`` is pipelined.

    Order matches `emit.py::_gather_schedule`/`_build_boundary_gather_engine` (list
    order; for a core, each port's list in `sorted(core.weight_memory)` order). A
    zero-`nnz` `CSRWeightMemory` gets no schedule step, so it is skipped. `False` for
    an empty schedule, which needs no settle cycle beyond the `max(g, 1) + 1` floor."""
    for memory in reversed(memories):
        if isinstance(memory, CSRWeightMemory) and memory.nnz == 0:
            continue
        return memory_is_pipelined(memory)
    return False


def event_queue_depth(memory: EventWeightMemory) -> int:
    """Depth of an event block's queue: one slot per delay-expanded source column.

    That is the worst case, so the queue cannot overflow. Named so `emit.py`'s scatter
    engine and `resources.py`'s queue-register cost share one definition."""
    return memory.source_width


def event_scatter_worst_case_cycles(memory: EventWeightMemory) -> int:
    """Compile-time worst-case cycles of one `EventWeightMemory` scatter phase.

    The engine finishes on a dynamic `done` signal, but `net_seq`'s static per-level
    counter (`_build_seq_module`'s `level_targets`/`count_width`) needs a ceiling to
    size the counter and to make `event_queue_depth`'s no-overflow guarantee hold.

    A safe bound, not a tight one. The priority encoder visits at most `source_width`
    columns, each costing up to 3 cycles (search, registered column-index ROM read,
    return to search); each `(dst_row, weight)` pair (`memory.nnz`) adds one cycle in
    the 3-stage dispatch pipeline; `+4` covers that pipeline's fill and drain. For an
    expected cost, use the profile-based estimate in `activity_cost.py`."""
    if memory.dispatch == "wide":
        # One column per cycle (search is combinational, the ROM read and the lane adds
        # are a pipeline behind it), then two cycles to see nothing left and latch.
        return memory.source_width + 4
    return memory.source_width * 3 + memory.nnz + 4


def core_is_event_streaming(core: CorePlan) -> bool:
    """True when every weight-memory block of ``core`` is an `EventWeightMemory` (and
    at least one exists).

    Such a core's readback has nothing to multiply or accumulate serially: each block's
    settled accumulator row goes straight into the port sum, so the gather sequencer
    streams one row per cycle (`emit.py::_build_core_module`, "streaming readback").
    The state RAM, parameter ROM, accumulator select and bias ROM addresses are driven
    one row ahead (`next_gather_row`), and one priming cycle follows the scatter phase.

    Wired fan-in is allowed: a wire from a shift-register source is a combinational
    select on the committing row, and one from a memory-realized source is addressed
    with the prefetch row like the state RAM, so both are valid on the commit cycle. A
    core that mixes event blocks with other block types keeps the generic sequencer."""
    memories = [m for ms in core.weight_memory.values() for m in ms]
    return bool(memories) and all(isinstance(m, EventWeightMemory) for m in memories)


def event_wide_merge_groups(core: CorePlan) -> dict[str, tuple[tuple[int, ...], ...]]:
    """Per port, the groups of two or more `dispatch == "wide"` blocks that `emit.py`
    realizes as one engine (one concatenated ROM, one lane bank, searches run in
    sequence).

    Each group lists memory indices in list order. The first is the leader (it owns the
    engine, the ROM file and the readback); the followers contribute only their bias.
    Only in a `core_is_event_streaming` core. A wide lane fed by a one-bit source holds
    the plain sum of fired weights, and each block's readback `<< frac_bits` and
    finalize `>> frac_bits` cancel, so the merged engine applies no shift whatever the
    blocks' `frac_bits`."""
    if not core_is_event_streaming(core):
        return {}
    result: dict[str, tuple[tuple[int, ...], ...]] = {}
    for port, memories in core.weight_memory.items():
        wide = tuple(
            index for index, memory in enumerate(memories)
            if isinstance(memory, EventWeightMemory) and memory.dispatch == "wide"
        )
        if len(wide) > 1:
            result[port] = (wide,)
    return result


def event_wide_group_scatter_cycles(memories: Sequence[EventWeightMemory]) -> int:
    """A merged group's scatter ceiling: the blocks' columns are walked in turn (one
    column per cycle, one idle cycle per block switch), then the usual fill/drain."""
    return sum(m.source_width for m in memories) + 4 + (len(memories) - 1)


def core_row_gather_cycles(core: CorePlan) -> tuple[int, ...]:
    """Gather cycles of every core-local row (`core.n` entries): `_memory_row_cycles`
    summed over every in-port's blocks.

    Entries differ only when a CSR-scan block's per-row nonzero count varies. One
    settle cycle is added per row when the last scheduled block across all ports (in
    `sorted(core.weight_memory)` order, as `emit.py::_gather_schedule` walks them) is
    pipelined; see `_memory_row_cycles` for why it is not per block.

    A `core_is_event_streaming` core reads one row per cycle: `1` for every row."""
    if core_is_conv_laned(core):
        raise NircastError(
            "internal",
            "core_row_gather_cycles is per-row and has no meaning for a conv-lane core "
            "(use structure.core_cycles / conv_lane_shape)",
        )
    if core_is_event_streaming(core):
        return (1,) * core.n
    ordered = [
        memory
        for port in sorted(core.weight_memory)
        for memory in core.weight_memory[port]
    ]
    settle = 1 if _schedule_tail_is_pipelined(ordered) else 0
    return tuple(
        sum(
            _memory_row_cycles(memories, row)
            for memories in core.weight_memory.values()
        )
        + settle
        for row in range(core.n)
    )


def core_row_neuron_cycles(core: CorePlan) -> tuple[int, ...]:
    """Gather window of every core-local row: its weight-memory issue and drain cycles
    plus the state-memory read's registered latency.

    This is only the gather phase. The primitive body is a separate
    `core_pipeline_depth(core)`-stage pipeline overlapped with later rows' gathers (see
    `core_cycles`).

    Each row costs ``max(g, 1) + 1``. The state-memory read (the neuron's previous
    state) has the same one-cycle registered latency as a weight read, and a port fed
    only by wired connections has no gather cycles to hide it behind, hence the floor
    of 1. The `+ 1` is the cycle `gathered[port]`'s port-total register settles, which
    is also when `emit.py::_build_pipelined_ast`'s stage-1 registers capture the row's
    leaves (`state_in`/`input`/`param`).

    A `core_is_event_streaming` core streams rows one per cycle (`1` each), reading the
    leaves one row ahead of the commit.
    """
    if core_is_conv_laned(core):
        raise NircastError(
            "internal",
            "core_row_neuron_cycles is per-row and has no meaning for a conv-lane core "
            "(use structure.core_cycles / conv_lane_shape)",
        )
    if core_is_event_streaming(core):
        return (1,) * core.n
    return tuple(max(g, 1) + 1 for g in core_row_gather_cycles(core))


def core_needs_output_first_split(core: CorePlan) -> bool:
    """True when this core's population feeds itself undelayed into a
    feedthrough-free primitive, so the core needs an output-only pre-pass.

    The RTL counterpart of `interp.py::_self_loop_needs_split`, checked per `CorePlan`
    (every neuron of a core shares `core.ast`). Unlike that check it does not require
    depth 0: the pre-pass only computes this step's output early for the undelayed
    self-read (via the live `core_output` bus), while the history still commits once at
    the end of the phase (`emit.py::_build_top_module`). A pre-pass on a population
    with only delayed self-reads is therefore a harmless extra `2n + 1` cycles, traded
    for not walking every row's fan-in to rule it out.

    With `fire_first_prepass="undelayed"`, lowering walks the fan-in once
    (`core_has_undelayed_self_read`) and clears `CorePlan.output_first_split` for a
    population whose self-reads are all delayed. That population is then wired like a
    LIF with a delayed self-loop: delayed reads take the committed history and the main
    pass computes the output from the same old state the pre-pass would have read.
    Example: the Norse ALIF, which reads itself through a one-step `nir.Delay`."""
    if not core.output_first_split:
        return False
    if primitive_feedthrough(core.ast):
        return False
    for fan_ins in core.wired_fan_in.values():
        for fan_in in fan_ins:
            for group in fan_in.groups:
                for term in group.terms:
                    if term.source == core.population:
                        return True
    return any(
        memory.source == core.population
        for memories in core.weight_memory.values()
        for memory in memories
    )


def core_has_undelayed_self_read(core: CorePlan, population_n: int) -> bool:
    """Whether ``core`` reads its own population at delay 0 through a nonzero weight.

    ``population_n`` is the population's neuron count; a delay-expanded index below it
    is depth 0. This is `fire_first_prepass="undelayed"`'s test. A zero weight needs no
    pre-pass, since the hardwired zero makes the stale read harmless. A conv or pool
    read of itself is conservatively treated as undelayed."""
    pid = core.population
    for fan_ins in core.wired_fan_in.values():
        for fan_in in fan_ins:
            for group in fan_in.groups:
                for term in group.terms:
                    if term.weight == 0:
                        continue
                    for source, index in term.leaf_taps():
                        if source == pid and index < population_n:
                            return True
    for memories in core.weight_memory.values():
        for memory in memories:
            if memory.source != pid:
                continue
            if isinstance(memory, WeightMemory):
                if any(w != 0 for row in memory.weights for w in row[:population_n]):
                    return True
            elif isinstance(memory, CSRWeightMemory):
                if any(
                    col < population_n and w != 0
                    for row in memory.entries for col, w in row
                ):
                    return True
            elif isinstance(memory, EventWeightMemory):
                for c, column in enumerate(memory.entries):
                    if memory.col_offset + c >= population_n:
                        break
                    if any(w != 0 for _row, w in column):
                        return True
            else:
                return True
    return False


def core_pipeline_depth(core: CorePlan) -> int:
    """The number of pipeline stages `core.ast`'s primitive body needs: its
    critical-path depth (the algorithm of `cost_report.py::_header`).

    Every leaf (`state_in`/`input`/`param`/`const`) is captured into the first stage
    when the row's gather settles, so the wired fan-in's upstream combinational depth
    never adds a stage. `resources.py::_ast_depth`'s `input_extra` still prices that
    depth separately, as an Fmax estimate rather than a stage count."""
    depth = [0] * len(core.ast.values)
    for value_id, node in enumerate(core.ast.values):
        depth[value_id] = 1 + max((depth[a] for a in node.args), default=0)
    return max(depth, default=1)


# -- conv output-channel lanes --------
#
# With `CorePlan.conv_lanes = P > 1` a conv core computes P output channels at the same
# spatial position at once (one address generator, one source read, one wide kernel read
# per tap, P multiply-accumulate lanes) and feeds the P finished sums, one per cycle,
# through its single neuron body. A SLOT is one (lane group, spatial position); slot `j`
# occupies `W = max(K + 4, P)` cycles, and rows commit slot-major, lane-minor
# (`row(g * S + s, l) = (g * P + l) * S + s`), so the LAST committed row is still
# `n - 1`. Cycles: `slots * W + P_last + Pd`.


@dataclass(frozen=True, slots=True)
class ConvLaneShape:
    """The constants of a laned conv core."""

    lanes: int  # P, effective lanes of the core
    groups: int  # G = ceil(C / P)
    last: int  # P_last = C - (G - 1) * P
    channels: int  # C, output channels in this core
    spatial: int  # S = prod(out_shape[1:])
    kernel: int  # K, taps per output
    window: int  # W = max(K + PIPELINED_GATHER_LATENCY + 1, P)
    slots: int  # G * S


def core_is_conv_laned(core: CorePlan) -> bool:
    return core.conv_lanes > 1


def conv_lane_shape(core: CorePlan) -> ConvLaneShape | None:
    """`None` unless `core_is_conv_laned(core)`; asserts the eligibility invariants of
    `lower.py::_conv_lane_eligibility`."""
    if core.conv_lanes <= 1:
        return None
    memories = [m for ms in core.weight_memory.values() for m in ms]
    convs = [m for m in memories if isinstance(m, ConvWeightMemory) and m.kernel]
    assert len(convs) == 1 and len(memories) == 1, "a laned core has exactly one conv block"
    memory = convs[0]
    assert memory.groups == 1
    spatial = 1
    for dim in memory.out_shape[1:]:
        spatial *= int(dim)
    assert core.n % spatial == 0, "a laned core owns whole channels"
    channels = core.n // spatial
    lanes = min(core.conv_lanes, channels)
    groups = -(-channels // lanes)
    return ConvLaneShape(
        lanes=lanes,
        groups=groups,
        last=channels - (groups - 1) * lanes,
        channels=channels,
        spatial=spatial,
        kernel=memory.kernel_size,
        window=max(memory.kernel_size + PIPELINED_GATHER_LATENCY + 1, lanes),
        slots=groups * spatial,
    )


def core_cycles(core: CorePlan) -> int:
    """A core's total cycles for one timestep.

    The sum of every row's `core_row_neuron_cycles` window (rows can differ under
    CSR-scan), plus one trailing drain of `P = core_pipeline_depth(core)` cycles for the
    last row's primitive-body pipeline. Gathers and the body pipeline overlap: row
    *i+1*'s gather starts the cycle after row *i*'s settles, while row *i* still drains,
    so only the last row's drain is exposed. The drain is a full `P`, not `P - 1`,
    because `emit.py::_build_pipelined_ast`'s stage 1 is itself a register (it gives
    the row-tag/valid shift register in `_build_core_module` a first stage), distinct
    from the settle cycle `core_row_neuron_cycles` already counts.

    Added once per core:

    - scatter: a core with `EventWeightMemory` blocks first runs the scatter phase to
      completion. Blocks on different ports scatter concurrently (independent
      accumulators, each reads only its own source), so this is the `max` of their
      `event_scatter_worst_case_cycles`, with merged wide groups counted as one.
    - output-first pre-pass: when `core_needs_output_first_split`, `core.n` rows at 2
      cycles each (the `max(g, 1) + 1` floor at `g = 0`) plus one cycle for
      `_build_top_module`'s cross-core commit handshake (the registered `prev_ready`,
      same reasoning as `pool_done` in `level_cycles`), all before the gather starts.
    - streaming: a `core_is_event_streaming` core adds one priming cycle (`emit.py`'s
      `gather_primed`) and its rows cost 1 each, so its total is
      `output_first + 1 + n + P + scatter`.

    A laned conv core costs `slots * window + last + P` (see `ConvLaneShape`)."""
    laned = conv_lane_shape(core)
    if laned is not None:
        return (
            laned.slots * laned.window + laned.last + core_pipeline_depth(core)
        )
    merged = event_wide_merge_groups(core)
    ceilings = [
        event_scatter_worst_case_cycles(memory)
        for port, memories in core.weight_memory.items()
        for index, memory in enumerate(memories)
        if isinstance(memory, EventWeightMemory)
        and not any(index in g for g in merged.get(port, ()))
    ]
    ceilings += [
        event_wide_group_scatter_cycles([core.weight_memory[port][i] for i in group])
        for port, groups in merged.items()
        for group in groups
    ]
    scatter_ceiling = max(ceilings, default=0)
    output_first_ceiling = 2 * core.n + 1 if core_needs_output_first_split(core) else 0
    prime = 1 if core_is_event_streaming(core) else 0
    return (
        output_first_ceiling
        + prime
        + sum(core_row_neuron_cycles(core))
        + core_pipeline_depth(core)
        + scatter_ceiling
    )


def pool_cycles(pool: PoolPlan) -> int:
    """Total cycles for one timestep of one cores-mode `PoolPlan` chunk: every row's
    `_memory_row_cycles` (drain included), summed.

    No extra `+ 1`, unlike `core_row_neuron_cycles` and `boundary_gather_cycles`: those
    pay for a second registered read (a core's state memory, a multi-block port-total
    register) that a pool lacks. `emit.py::_build_pool_core_module` captures its
    output straight from the combinational `finalized` value (including the average's
    divide) as soon as the row's gather settles. `0` for a spatial pool
    (`weight_memory` is `None`)."""
    memories = pool.weight_memory or ()
    if not memories:
        return 0
    return sum(_memory_row_cycles(memories, row) for row in range(pool.n))


def boundary_gather_cycles(boundary: BoundaryPlan) -> int:
    """Gather-engine cycles for one timestep of a matrix-fed cores-mode output
    boundary.

    Each of the boundary's `n` rows costs ``max(_memory_row_cycles + settle, 1) + 1``,
    the same floor as `core_row_neuron_cycles`: a boundary has no state memory, but its
    port-total accumulator has the same registered settle. No trailing `+ P` term, since
    a boundary has no primitive body. `settle` is the once-per-row cycle of
    `core_row_gather_cycles`, over the boundary's flat block list. `0` for a boundary
    with no `weight_memory` (wired-only or spatial), which settles combinationally."""
    memories = boundary.weight_memory or ()
    if not memories:
        return 0
    settle = 1 if _schedule_tail_is_pipelined(memories) else 0
    return sum(
        max(_memory_row_cycles(memories, row) + settle, 1) + 1
        for row in range(boundary.n)
    )


def boundary_drain_cycles(plan: VerilogPlan) -> int:
    """Length of the trailing phase `net_seq` (`emit.py::_build_seq_module`) appends
    after every level (and after the `hist0` drain) for the matrix-fed output
    boundaries' gather engines.

    `0` when there are none, and then `net_seq` adds no phase. The engines run
    concurrently on settled history with no shared resources, so the phase lasts as
    long as the slowest, `max` over `boundary_gather_cycles`."""
    costs = [
        boundary_gather_cycles(boundary)
        for boundary in plan.boundaries
        if boundary.kind == "output"
    ]
    return max(costs, default=0)


def levels_with_pools(plan: VerilogPlan) -> frozenset[int]:
    """Every level a cores-mode promoted-pool chunk occupies.

    Keys `emit.py::_build_core_module`'s `needs_pool_done` gate: a same-level core
    waits for the level's pools before its gather starts (see `level_cycles`). Empty
    for a spatial plan (its pools have `weight_memory=None`)."""
    return frozenset(
        pool.level for pool in plan.pools if pool.weight_memory is not None
    )


def level_cycles(plan: VerilogPlan) -> list[int]:
    """Cycles per level (`plan.depth` entries).

    `1` per level for a spatial plan. For a cores plan, the `max` of `core_cycles` over
    the level's cores. A plan is wholly one `arch` or the other, so the two cost models
    never combine.

    A promoted pool runs as a prologue sub-phase of its level: its `hist0` commits on
    the falling edge of the level's `enable`, so a same-level consumer that gathered
    during the same window would read the previous timestep. The level therefore lasts
    the pool phase (`max` over the level's pool chunks, which run concurrently) plus
    one cycle plus the core's `core_cycles`. The extra cycle is because
    `emit.py::_build_top_module`'s `pool_done` is `prev_ready`, a registered copy of the
    pools' `ready`, kept aligned with `hist0`'s one-cycle write latency. Each core's
    `pool_done` input gates its `gather_active`, so its row counters hold during the
    pool phase. Without the extra cycle a long core's last row would be cut off by the
    level's static ceiling.
    """
    depth = plan.depth
    if not plan.cores:
        return [1] * depth
    targets = [1] * depth
    pool_phase = [0] * depth
    for pool in plan.pools:
        pool_phase[pool.level] = max(pool_phase[pool.level], pool_cycles(pool))
    for level, phase in enumerate(pool_phase):
        # Defensive floor: every promoted pool has a same-level consumer (lowering
        # refuses a pool feeding a boundary directly), so the core loop below normally
        # sets the binding value. No `+ 1` here, since that cycle is `pool_done`'s
        # registration delay before a consumer starts.
        targets[level] = max(targets[level], phase)
    # An output-first population's cores all start gathering on `output_ready_in`, the
    # AND of every sibling's pre-pass (`emit.py::_build_top_module`), so a core with
    # fewer rows than its widest sibling waits `2 * (widest - n)` cycles beyond its
    # own pre-pass term. This matters when the narrower core is the slowest (e.g.
    # csr-scan rows); for uniform-row designs the widest core is also the slowest.
    widest = {c.population: 0 for c in plan.cores}
    for core in plan.cores:
        widest[core.population] = max(widest[core.population], core.n)
    for core in plan.cores:
        wait = pool_phase[core.level] + (1 if pool_phase[core.level] else 0)
        if core_needs_output_first_split(core):
            wait += 2 * (widest[core.population] - core.n)
        targets[core.level] = max(targets[core.level], wait + core_cycles(core))
    return targets


# -- Timestep overlap across levels -------------------------------------
#
# With `VerilogPlan.overlap` set, `net_seq` (`emit.py::_build_overlap_seq_module`)
# runs every level in one shared compute phase per step: in phase `j`, level `k`
# processes timestep `j - k` (level 0 the newest, the last level the oldest). Every
# population (and every "parallel" input boundary's delay chain) commits its history
# once, at the end of the phase, on the falling edge of its level's `enable`, which
# falls for all levels on the same cycle. An output-first (fire-first) population
# does not commit early; its undelayed self-read takes the live `core_output` bus
# (`emit.py::_build_top_module`), as in serial builds. Reads are remapped at the top
# level, never in a core: a reader at level `L` of a source committed at level `S`
# reads history slot `d + (L - S - 1)` for logical delay `d` (`d - 1` for a self
# read, `d` for the adjacent level, `d + 1` or more for a skip connection); a reader
# of an input boundary reads slot `d + L` (the host's pin holds the newest step); an
# output boundary, which reads after the phase-end commit and reports the last
# level's step, reads slot `d + (depth - 1 - S)` / `d + depth - 1`. `interp.py` is
# unaffected: outputs are identical, only `overlap_output_lag` steps later.


#: `(reader, source)` -> `(offset, min_depth, max_depth)`. ``reader`` is a population
#: id (every core of one population shares its level), a pool chunk id, or an output
#: boundary name. ``min_depth`` counts only the reads that can affect a value (a dense
#: row's zero weights read whatever the slot holds, times zero); ``max_depth`` is the
#: structural bound `referenced_sources` uses.
OverlapReads = dict[tuple[str, str], tuple[int, int, int]]


def overlap_output_lag(plan: VerilogPlan) -> int:
    """How many steps late an output appears: `depth - 1` with overlap, else 0."""
    return plan.output_lag


def timestep_cycle_ceiling(plan: VerilogPlan) -> int:
    """Static RTL cycles per step (`step_valid` to `out_valid`).

    The sum (serial) or max (overlap) of the level cycles, plus the output-boundary
    phase and the one-cycle `hist0` drain/handshake. An upper bound for an event plan,
    whose `net_seq` exits early. A memory-realized output boundary's host scan is host
    time and not counted: the host presents the first `out_addr` on the edge after the
    one that samples `out_valid` high and one address per edge, so the last of n
    elements is out n + 1 cycles after `out_valid` rises."""
    levels = level_cycles(plan)
    body = max(levels, default=0) if plan.overlap else sum(levels)
    return body + boundary_drain_cycles(plan) + 1


#: `_memory_depth_range`'s minimum for a block with no nonzero weight.
_NO_LIVE_READ = 1 << 30


def _memory_depth_range(
    memory: WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory,
    n: int,
) -> tuple[int, int]:
    """`(min depth with a nonzero weight, max structural depth)` of one block."""
    if isinstance(memory, ConvWeightMemory):
        return memory.delay_offset, memory.delay_offset
    if isinstance(memory, EventWeightMemory):
        live = [
            memory.col_offset + c for c, col in enumerate(memory.entries)
            if any(w != 0 for _, w in col)
        ]
        hi = memory.last_index // n
    elif isinstance(memory, CSRWeightMemory):
        live = [i for row in memory.entries for i, w in row if w != 0]
        hi = (memory.source_width - 1) // n
    else:
        live = [
            c for row in memory.weights for c, w in enumerate(row) if w != 0
        ]
        hi = (memory.source_width - 1) // n
    # A block with no nonzero weight reads nothing that matters, so it puts no lower
    # bound on the delay.
    lo = min(live) // n if live else _NO_LIVE_READ
    return lo, hi


def _fan_in_depth_range(
    fan_in: FanIn, counts: Mapping[str, int]
) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for group in fan_in.groups:
        for term in group.terms:
            for source, index in term.leaf_taps():
                d = index // counts[source]
                lo, hi = out.get(source, (d, d))
                out[source] = (min(lo, d), max(hi, d))
    return out


def _merge_range(
    table: dict[str, tuple[int, int]], source: str, rng: tuple[int, int]
) -> None:
    lo, hi = table.get(source, rng)
    table[source] = (min(lo, rng[0]), max(hi, rng[1]))


def overlap_source_levels(plan: VerilogPlan) -> dict[str, int]:
    """Population/pool level by source key; an input boundary is ``-1``."""
    levels: dict[str, int] = {c.population: c.level for c in plan.cores}
    levels.update({p.population: p.level for p in plan.pools})
    levels.update({b.name: -1 for b in plan.boundaries if b.kind == "input"})
    return levels


def overlap_reads(plan: VerilogPlan) -> OverlapReads:
    """Every history read of an overlap plan with its slot offset (see the section
    comment above). Empty without `overlap`."""
    if not plan.overlap:
        return {}
    counts = source_n(plan)
    src_level = overlap_source_levels(plan)
    depth = plan.depth
    ranges: dict[tuple[str, int, bool], dict[str, tuple[int, int]]] = {}

    def reader(key: str, level: int, after_commit: bool) -> dict[str, tuple[int, int]]:
        return ranges.setdefault((key, level, after_commit), {})

    for core in plan.cores:
        table = reader(core.population, core.level, False)
        for fan_ins in core.wired_fan_in.values():
            for fan_in in fan_ins:
                for s, rng in _fan_in_depth_range(fan_in, counts).items():
                    _merge_range(table, s, rng)
        for memories in core.weight_memory.values():
            for memory in memories:
                _merge_range(
                    table, memory.source,
                    _memory_depth_range(memory, counts[memory.source]),
                )
    for pool in plan.pools:
        table = reader(pool.id, pool.level, False)
        for memory in pool.weight_memory or ():
            _merge_range(
                table, memory.source, _memory_depth_range(memory, counts[memory.source])
            )
        for fan_in in pool.fan_in or ():
            for s, rng in _fan_in_depth_range(fan_in, counts).items():
                _merge_range(table, s, rng)
    for boundary in plan.boundaries:
        if boundary.kind != "output":
            continue
        table = reader(boundary.name, depth, True)
        for fan_in in boundary.fan_in or ():
            for s, rng in _fan_in_depth_range(fan_in, counts).items():
                _merge_range(table, s, rng)
        for memory in boundary.weight_memory or ():
            _merge_range(
                table, memory.source, _memory_depth_range(memory, counts[memory.source])
            )

    pool_keys = {p.population for p in plan.pools}
    result: OverlapReads = {}
    for (key, level, after_commit), table in ranges.items():
        for source, (lo, hi) in table.items():
            s = src_level[source]
            if source in pool_keys:
                # A pool commits mid-phase, before its same-level consumer gathers
                # (`pool_done`), as in a serial build, so no remapping.
                # `check_overlap` refuses every other reader of a pool.
                offset = 0
            elif s < 0:  # an input boundary: its newest slot is this phase's step
                offset = (depth - 1) if after_commit else level
            elif after_commit:
                offset = depth - 1 - s
            else:
                offset = level - s - 1
            result[(key, source)] = (offset, lo, hi)
    return result


def overlap_physical_depths(plan: VerilogPlan) -> dict[str, int]:
    """Source -> the deepest physical history slot any overlap reader needs
    (`max(max_depth + offset)`, at least 0).

    Replaces `referenced_sources`' depth for an overlap plan's history registers and
    ring buffers. A reader's port keeps `referenced_sources`' width; slots past this
    depth are never read."""
    phys: dict[str, int] = {}
    for (_reader, source), (offset, _lo, hi) in overlap_reads(plan).items():
        phys[source] = max(phys.get(source, 0), hi + offset)
    return phys


def population_commits_early(plan: VerilogPlan, pid: str) -> bool:
    """Whether ``pid`` runs the output-only pre-pass (computes this step's output
    before its gather). Despite the name, no population's history commits early."""
    return any(
        core_needs_output_first_split(c) for c in plan.cores if c.population == pid
    )


def serial_bank_offsets(plan: VerilogPlan) -> dict[tuple[str, str], int]:
    """`(reader, source) -> slot offset` for a serial plan's memory-realized population
    reads whose offset is not 0.

    This is `emit.py::_resolve_bank_source`'s `delay_offset`; a reader key is a core's
    population or a pool chunk's id, as in `overlap_reads`. A ring buffer's newest
    written slot is `slot - 1`. A reader at a later level than its source runs after the
    source commits, so delay `d` is `slot - 1 - d` (offset 0). A reader at the same or
    an earlier level (self-loop, backward edge) runs before the source commits this
    step, so delay `d` is `slot - d` (offset -1). For an output-first population's
    self-read, the undelayed read (`d = 0`) lands on `slot`, which its pre-pass has just
    written. Empty for an overlap plan (`overlap_reads` carries the offsets), and pools
    and input boundaries never appear as sources, since they commit before any reader
    runs."""
    if plan.overlap:
        return {}
    pop_level = {c.population: c.level for c in plan.cores}
    readers: dict[str, tuple[int, set[str]]] = {}

    def add_fan_in(sources: set[str], fan_in: FanIn) -> None:
        for group in fan_in.groups:
            for term in group.terms:
                sources.update(source for source, _index in term.leaf_taps())

    for core in plan.cores:
        _lvl, sources = readers.setdefault(core.population, (core.level, set()))
        for memories in core.weight_memory.values():
            sources.update(m.source for m in memories)
        for fan_ins in core.wired_fan_in.values():
            for fan_in in fan_ins:
                add_fan_in(sources, fan_in)
    for pool in plan.pools:
        _lvl, sources = readers.setdefault(pool.id, (pool.level, set()))
        sources.update(m.source for m in pool.weight_memory or ())
        for fan_in in pool.fan_in or ():
            add_fan_in(sources, fan_in)
    out: dict[tuple[str, str], int] = {}
    for reader, (level, sources) in readers.items():
        for source in sources:
            if source not in pop_level or level > pop_level[source]:
                continue
            out[(reader, source)] = -1
    return out


def _memory_live_max_depth(
    memory: WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory,
    n: int,
) -> int:
    """The deepest history slot a block reads with a nonzero weight (`-1`: none)."""
    if isinstance(memory, ConvWeightMemory):
        return memory.delay_offset
    if isinstance(memory, EventWeightMemory):
        live = [
            memory.col_offset + c for c, col in enumerate(memory.entries)
            if any(w != 0 for _, w in col)
        ]
    elif isinstance(memory, CSRWeightMemory):
        live = [i for row in memory.entries for i, w in row if w != 0]
    else:
        live = [c for row in memory.weights for c, w in enumerate(row) if w != 0]
    return max(live) // n if live else -1


def parallel_boundary_late_depths(plan: VerilogPlan) -> dict[str, int]:
    """Per input boundary, the deepest delay read by a reader that runs after level 0.

    Serial plans only (empty with `overlap`). Counts reads with a nonzero weight or a
    wired tap by a neuron, core or pool at level >= 1, or by an output boundary. A
    "parallel" boundary's delay chain (`bhist1..`) shifts once per step at the end of
    level 0 (`commit0`, or `level0` in a spatial build), so such a reader finds the
    input of `k` steps ago in `bhist{k+1}`, not `bhist{k}` (the late bus in
    `emit.py::_build_top_module`; the chain is one register deeper when needed)."""
    if plan.overlap:
        return {}
    counts = source_n(plan)
    names = {b.name for b in plan.boundaries if b.kind == "input"}
    late: dict[str, int] = {}

    def note(source: str, depth: int) -> None:
        if source in names and depth >= 1:
            late[source] = max(late.get(source, 0), depth)

    def note_fan_in(fan_in: FanIn) -> None:
        for source, (_lo, hi) in _fan_in_depth_range(fan_in, counts).items():
            note(source, hi)

    def note_memory(memory: object) -> None:
        source = memory.source  # type: ignore[attr-defined]
        if source in names:
            note(source, _memory_live_max_depth(memory, counts[source]))  # type: ignore[arg-type]

    for neuron in plan.neurons:
        if neuron.level >= 1:
            for fan_in in neuron.fan_in.values():
                note_fan_in(fan_in)
    for core in plan.cores:
        if core.level >= 1:
            for fan_ins in core.wired_fan_in.values():
                for fan_in in fan_ins:
                    note_fan_in(fan_in)
            for memories in core.weight_memory.values():
                for memory in memories:
                    note_memory(memory)
    for pool in plan.pools:
        if pool.level >= 1:
            for fan_in in pool.fan_in or ():
                note_fan_in(fan_in)
            for memory in pool.weight_memory or ():
                note_memory(memory)
    for boundary in plan.boundaries:
        if boundary.kind == "output":
            for fan_in in boundary.fan_in or ():
                note_fan_in(fan_in)
            for memory in boundary.weight_memory or ():
                note_memory(memory)
    return late


def parallel_boundary_chain_depth(
    plan: VerilogPlan, name: str, depth: int
) -> int:
    """The `bhist1..` registers a serial "parallel" input boundary needs: its referenced
    depth, or one more than its deepest late read (`parallel_boundary_late_depths`)."""
    late = parallel_boundary_late_depths(plan).get(name, 0)
    return max(depth, late + 1) if late else depth


def check_overlap(plan: VerilogPlan) -> None:
    """Refuse, by name, every shape the overlap schedule cannot run correctly."""
    if not plan.overlap:
        return
    if not plan.cores:
        raise NircastError(
            "overlap-needs-cores",
            "timestep overlap (overlap=on) is an arch='cores' axis; a spatial "
            "build already runs one cycle per level",
        )
    src_level = overlap_source_levels(plan)
    pool_keys = {p.population for p in plan.pools}
    pool_levels = {p.population: p.level for p in plan.pools}
    pop_level = {c.population: c.level for c in plan.cores}
    pool_ids = {p.id for p in plan.pools}
    for (reader, source), (offset, lo, hi) in sorted(overlap_reads(plan).items()):
        if source in pool_keys:
            same_level = pop_level.get(reader) == pool_levels[source]
            if not same_level or hi != 0 or reader in pool_ids:
                raise NircastError(
                    "overlap-unsupported-shape",
                    f"pool {source!r} is read by {reader!r} other than undelayed at "
                    f"its own level; a pool commits mid-phase, so overlap=on supports "
                    f"only its same-level consumer (compile with overlap=off)",
                )
            continue
        if lo + offset >= 0:
            continue
        early_self = (
            reader == source and offset == -1 and lo == 0
            and population_commits_early(plan, source)
        )
        if early_self:
            # Its undelayed read takes the live `core_output` bus, and an event
            # block's scatter waits for the pre-pass (`emit.py`'s `start_gate`).
            continue
        where = (
            f"level {src_level[source]}" if src_level[source] >= 0 else "the input"
        )
        raise NircastError(
            "overlap-cross-level-recurrence",
            f"{reader!r} reads {source!r} ({where}) with delay {lo}, which overlap=on "
            f"cannot schedule: a level runs one step AHEAD of every later level, so a "
            f"read back from a later level needs at least that many steps of delay "
            f"(offset {offset}); keep the recurrence inside one level or compile with "
            f"overlap=off",
        )


# -- Producer-written event lists (`event_lists=on`) ---------------------------------
#
# With `VerilogPlan.event_lists` set, an event block (`EventWeightMemory`, either
# dispatch) does not search its source bus with a `visited` register and priority
# encoder. Instead every producer appends the index of each row that fires to a
# per-history-slot list as it commits (at most one append per producer core per
# cycle, since a core commits at most one row per cycle), and each consumer engine
# walks the lists that make up its column window, one entry per cycle.
#
# - A population source: one list per (physical history slot, producer core), so
#   simultaneous commits by several cores never contend. A population's lists live in
#   a ring of `banks = max slot read + 2` banks that rotates on the population's
#   history commit, like `hist0..histD` shift (slot `j`'s list always describes
#   `hist_j`), and the bank being written is never one being read.
# - An input boundary ("parallel"): one shared search per boundary at the top level
#   (its own `visited` and encoder, replacing one per consumer core) appends the fired
#   columns to the live list (slot 0) while level 0 runs; level-0 consumers chase it.
#   Its ring (`banks = max slot read + 1`) rotates at the start of each step, so the
#   live list stays valid for the whole step.
# - Each consumer core keeps a replica of every list it reads (an asynchronous-read
#   LUTRAM, `rtl/nircast_ram_lut.v`), written by the producer's append port.
# - Two columns (`event_columns=2`): a source read by a wide engine is split into two
#   parity lanes, so the engine can take two fired columns per cycle. Each list becomes
#   two (rows `r % 2 == lane`, stored as `r // 2`, engine column `2 * entry +
#   offset`), appended by net_top from the producer's single `(evl_we, evl_row)` port;
#   an input boundary gets one shared search per lane. The engine runs one walker per
#   lane over one dual-read ROM (`nircast_ram_rom2`, with one extra all-zero word that
#   an idle lane reads, so the adders need no valid gating). Segments carry `lane` and
#   `stride`; their `producer` index is `real producer * 2 + lane`. A list-dispatch
#   engine reading a split source walks every lane in one walker.
# - `event_pipeline=on` (`EventListPlan.pipeline`): a list-walking wide engine
#   registers the walker's column before its ROM address, so its `done` is one cycle
#   later. The static ceilings are not raised: a pipelined list engine takes at most
#   the cycles of the search engine it replaces (the walker saves one per engine, plus
#   a merged group's phase switches), which `event_scatter_worst_case_cycles` bounds
#   (tested with every input column firing, `hwsim/test_event_pipeline_verilator.py`).
# - `event_pipeline=deep` (`EventListPlan.deep`): additionally, every list-walking wide
#   engine uses the lookahead walker and starts one cycle later (a second settle cycle,
#   so a list a serial source commits on the edge into the engine's second cycle is in
#   the lookahead registers), each such engine clears its accumulators from a local
#   registered enable, and an input boundary's shared search appends through a
#   register (its count and `fin` appear one cycle later, hidden behind the second
#   settle). +1 cycle per level phase over `on`. The static ceilings are still not
#   raised: a lone wide block takes exactly `event_scatter_worst_case_cycles`'s
#   `source_width + 4` when every column fires.
#
# A block is served by lists only when every history slot of its slot-aligned window
# maps to a committed history register; an output-first population's undelayed
# self-read (the live `core_output` bus) keeps its search. A merged wide group is
# served only when all its members are. Opt-in, per block.


class EventListSegment(NamedTuple):
    """One list a consumer engine walks: the list of `source`'s physical slot `slot`
    written by producer `producer`.

    Entry `e` (a producer-local row or a boundary column) is engine column `e + offset`
    (a wide engine's ROM address, a list engine's window column). `live`: the input
    boundary's slot 0, still being written by the shared search while it is walked (its
    count grows; `fin` marks it complete)."""

    source: str
    slot: int
    producer: int
    cap: int
    offset: int
    live: bool
    #: Two columns (`event_columns=2`): the list holds one parity lane of its producer
    #: (`row % stride == lane`), each row stored as `row // stride`; engine column is
    #: `entry * stride + offset` (`offset` includes the lane). `producer` is then the
    #: virtual producer index `real producer * stride + lane`.
    stride: int = 1
    lane: int = 0


class EventListSource(NamedTuple):
    """A source whose readers walk lists.

    `producers`: `(core id, start, n)` per producer core in `start` order (one
    `("", 0, n)` for an input boundary). `max_slot`: the deepest physical slot any list
    reader walks. `mask`: for an input boundary, which columns the shared search may
    find (a column with no list-reader fan-out is never listed); `None` for a
    population."""

    source: str
    boundary: bool
    n: int
    producers: tuple[tuple[str, int, int], ...]
    max_slot: int
    mask: tuple[bool, ...] | None
    #: `2` when every list of this source is split into an even-row and an odd-row
    #: lane (`event_columns=2` and a wide engine reads the source); `1` otherwise.
    lanes: int = 1

    @property
    def lane_producers(self) -> tuple[tuple[str, int, int, int], ...]:
        """`(core id, start, cap, lane)` per virtual producer, in `p{index}` name order
        (`real producer * lanes + lane`); `cap` is the lane's row count."""
        return tuple(
            (cid, start, (n - lane + self.lanes - 1) // self.lanes, lane)
            for cid, start, n in self.producers
            for lane in range(self.lanes)
        )

    @property
    def banks(self) -> int:
        return self.max_slot + (1 if self.boundary else 2)

    @property
    def bank_w(self) -> int:
        return max(1, (self.banks - 1).bit_length())


def walker_uses_lookahead(segs: Sequence[object]) -> bool:
    """Whether a walker uses the lookahead (`emit.py::_build_event_list_walker`).

    Under `event_pipeline=deep`: true for a walker over more than one segment where
    only the first may be live. ``segs``: `emit.py::_ListSegmentPorts` (``fin``) or
    `EventListSegment` (``live``)."""
    def live(s: object) -> bool:
        return bool(getattr(s, "live", False)) or getattr(s, "fin", None) is not None

    return len(segs) > 1 and not any(live(s) for s in segs[1:])


def event_list_index_width(cap: int) -> int:
    """A list's entry (and index field) width: a producer-local row `0..cap-1`."""
    return max(1, (cap - 1).bit_length())


def event_list_count_width(cap: int) -> int:
    """A list's count width: `0..cap`."""
    return max(1, cap.bit_length())


def event_list_replica_depth(source: EventListSource, cap: int) -> int:
    """Words in one reader replica: banks of `2**index_w` words, the last one only as
    deep as the list (the address is `{bank, index}`)."""
    return (source.banks - 1) * (1 << event_list_index_width(cap)) + cap


class EventListPlan(NamedTuple):
    sources: Mapping[str, EventListSource]
    #: `(core id, port, engine memory index)` -> the engine's segments, live first.
    #: The index is the block's, or a merged group's leader's.
    walkers: Mapping[tuple[str, str, int], tuple[EventListSegment, ...]]
    #: `plan.event_pipeline`: every list-walking wide engine registers the walker's
    #: column before its ROM address (`emit.py::_build_event_wide_list_engine`), so
    #: its `done` is one cycle later. List-dispatch engines are unchanged.
    pipeline: bool = False
    #: `plan.event_pipeline_deep` (`event_pipeline=deep`, implies `pipeline`): every
    #: list-walking wide engine uses the lookahead walker
    #: (`emit.py::_build_event_list_walker`'s ``lookahead``: the next pending segment,
    #: the current count and "on the first segment" are registers, so `found` does not
    #: run through the segment priority encoder), starts one cycle later (`settled2`)
    #: and clears its accumulators from a local registered enable. Every input
    #: boundary's shared search appends through one register. +1 cycle per level phase
    #: over `pipeline`.
    deep: bool = False


_NO_EVENT_LISTS = EventListPlan({}, {})


def _event_list_view(
    plan: VerilogPlan,
    core: CorePlan,
    source: str,
    referenced: Mapping[str, int],
    boundary_names: frozenset[str],
    ov_reads: OverlapReads,
    phys: Mapping[str, int],
) -> list[int | None]:
    """For each slot `k` of `core`'s `in_<source>` bus, the physical history slot it
    carries, or `None` for the live `core_output` bus.

    Population: `hist_j`; input boundary: `0` is the live pin, `j` is `bhist_j`. Must
    match the bus selection in `emit.py::_build_top_module` (`full_bus`,
    `shifted_bus`, the output-first live bus, `_ov_bus`)."""
    depth = referenced[source]
    if plan.overlap:
        offset = ov_reads[(core.population, source)][0]
        top = phys.get(source, 0)
        out: list[int | None] = []
        for k in range(depth + 1):
            j = k + offset
            if j < 0:
                out.append(None if source == core.population else 0)
            else:
                out.append(min(j, top))
        return out
    if source in boundary_names:
        return list(range(depth + 1))
    pop_level = {c.population: c.level for c in plan.cores}
    if source == core.population and population_commits_early(plan, source):
        return [None, *range(depth)]
    if pop_level[source] >= core.level:
        return [0, *range(depth)]
    return list(range(depth + 1))


def event_list_plan(plan: VerilogPlan) -> EventListPlan:
    """Which event engines walk lists and what they walk (see the section comment).

    Empty unless `plan.event_lists`. Shared by `emit.py` and `resources.py`."""
    if not plan.event_lists or not plan.cores:
        return _NO_EVENT_LISTS
    referenced = referenced_sources(plan)
    widths, _signs = hist_widths_and_signs(plan, referenced)
    counts = source_n(plan)
    history_kinds = history_realization_by_source(plan)
    boundary_kinds = boundary_realization_by_name(plan)
    boundary_names = frozenset(
        b.name for b in plan.boundaries if b.kind == "input"
    )
    ov_reads = overlap_reads(plan)
    phys = overlap_physical_depths(plan)
    producers_of: dict[str, tuple[tuple[str, int, int], ...]] = {
        pid: tuple((c.id, c.start, c.n) for c in sorted(cores, key=lambda c: c.start))
        for pid, cores in plan.cores_by_population().items()
    }

    wide_sources = {
        m.source
        for c in plan.cores
        for ms in c.weight_memory.values()
        for m in ms
        if isinstance(m, EventWeightMemory) and m.dispatch == "wide"
    }

    def lanes_of(source: str) -> int:
        if plan.event_columns != 2 or source not in wide_sources:
            return 1
        sizes = (
            [counts[source]] if source in boundary_names
            else [n for _cid, _start, n in producers_of.get(source, ())]
        )
        return 2 if sizes and min(sizes) >= 2 else 1

    def block_segments(
        core: CorePlan, memory: EventWeightMemory, base: int
    ) -> list[EventListSegment] | None:
        source = memory.source
        if widths.get(source) != 1:
            return None
        boundary = source in boundary_names
        if boundary:
            if boundary_kinds.get(source) != "parallel":
                return None
        elif history_kinds.get(source, "shift-register") != "shift-register" or (
            source not in producers_of
        ):
            return None
        n = counts[source]
        if memory.col_offset % n or memory.source_width % n:
            return None  # `lower.py` aligns windows when `event_lists` is on
        k_lo = memory.col_offset // n
        k_hi = (memory.col_offset + memory.source_width - 1) // n
        view = _event_list_view(
            plan, core, source, referenced, boundary_names, ov_reads, phys
        )
        slots = [view[k] for k in range(k_lo, k_hi + 1)]
        if any(j is None for j in slots):
            return None
        producers = ((("", 0, n),) if boundary else producers_of[source])
        lanes = lanes_of(source)
        out = []
        for k, j in zip(range(k_lo, k_hi + 1), slots, strict=True):
            assert j is not None
            for p, (_cid, start, count) in enumerate(producers):
                for lane in range(lanes):
                    out.append(EventListSegment(
                        source, j, p * lanes + lane, (count - lane + lanes - 1) // lanes,
                        base + (k - k_lo) * n + start + lane, boundary and j == 0,
                        lanes, lane,
                    ))
        return out

    walkers: dict[tuple[str, str, int], tuple[EventListSegment, ...]] = {}
    served: list[tuple[CorePlan, EventWeightMemory]] = []
    for core in plan.cores:
        groups = event_wide_merge_groups(core)
        for port, memories in core.weight_memory.items():
            grouped = {i for g in groups.get(port, ()) for i in g}
            units: list[tuple[int, ...]] = list(groups.get(port, ()))
            units += [
                (i,) for i, m in enumerate(memories)
                if isinstance(m, EventWeightMemory) and i not in grouped
            ]
            for unit in units:
                segments: list[EventListSegment] = []
                base = 0
                for i in unit:
                    memory = memories[i]
                    assert isinstance(memory, EventWeightMemory)
                    seg = block_segments(core, memory, base)
                    if seg is None:
                        segments = []
                        break
                    segments += seg
                    base += memory.source_width
                if not segments:
                    continue
                # The live list first: its walker chases the shared search.
                segments.sort(key=lambda s: not s.live)
                walkers[(core.id, port, unit[0])] = tuple(segments)
                served += [(core, memories[i]) for i in unit]  # type: ignore[misc]

    sources: dict[str, EventListSource] = {}
    for source in sorted({s.source for segs in walkers.values() for s in segs}):
        boundary = source in boundary_names
        n = counts[source]
        max_slot = max(
            s.slot for segs in walkers.values() for s in segs if s.source == source
        )
        mask = None
        if boundary:
            live = [False] * n
            for _core, memory in served:
                if memory.source != source:
                    continue
                for c, col in enumerate(memory.entries):
                    if col:
                        live[(memory.col_offset + c) % n] = True
            mask = tuple(live)
        sources[source] = EventListSource(
            source, boundary, n,
            (("", 0, n),) if boundary else producers_of[source], max_slot, mask,
            lanes_of(source),
        )
    return EventListPlan(
        sources, walkers, plan.event_pipeline, plan.event_pipeline_deep
    )
