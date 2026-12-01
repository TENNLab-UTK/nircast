"""Analytic resource model for `arch="spatial"` and `arch="cores"` plans.

Computes `VerilogPlan.resources` from the plan alone, without building RTL, so
`nircast explain` can print it from `net.plan.json`. Each cost function is a width-only
mirror of an `emit.py` builder (`_fan_in_cost` of `_build_fan_in`/`_balanced_sum`,
`_body_cost` of `_build_ast`, `_core_cost` of `_build_core_module`, the event engine
costs of the event engine builders), reading the same plan fields in the same order;
a change to one needs the same change to the other. `tests/test_verilog_resources.py`
checks `register_bits`, `logic_bits` and the `mul` count against the emitted RTL.

Known over-estimates, never under-counts: `rtl.py`'s `Builder` hash-conses, so two
neurons that read the same source index with the same weight literal share one value,
and in a fused pool block every neuron reading the same pooled window shares that
window's logic. This module costs each term independently. Structural sharing that
does not depend on weight values (the core gather's duplicate `finalizing` comparator,
the padded `_indexed_select` tree) is priced exactly.

`critical_path_levels` is not cross-checked. For spatial it is ceil(log2 fan-in) plus
the primitive body depth. For cores it is the worst single-cycle combinational depth
of the core datapath (`_core_critical_path`), excluding `_indexed_select` trees. It is
an Fmax-risk indicator, not a synthesis result.

`toggle_estimate` is always `None`. Spatial plans use no RAM, so `memory_bits` and
`memory_instances` are 0 there; cores plans count every `nircast_ram_*` instance
(weight, parameter, state, conv entries, event ROMs and accumulators). A conv kernel
is compile-time constants plus a mux tree, so it counts as logic. Event engine cycle
counts are static ceilings (`structure.event_scatter_worst_case_cycles`); `net_seq`
advances early on `event_done`.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from nirx.primitives.expr import Literal, PrimitiveDef
from nirx.primitives.types import DType

from nircast.analysis.native_int import is_native_integer
from nircast.analysis.ranges import WordLength
from nircast.analysis.recurrence import output_dependencies
from nircast.diagnostics import NircastError
from nircast.targets.verilog.plan import (
    BoundaryPlan,
    ConvWeightMemory,
    CorePlan,
    CSRWeightMemory,
    EventWeightMemory,
    FanIn,
    FanInTerm,
    PoolPlan,
    ResourceEstimate,
    VerilogPlan,
    WeightMemory,
)
from nircast.targets.verilog.pool_div import avg_pool_div_ast
from nircast.targets.verilog.structure import (
    PIPELINED_GATHER_LATENCY,
    UNPIPELINED_GATHER_LATENCY,
    ConvLaneShape,
    EventListPlan,
    EventListSegment,
    bias_fit_width,
    boundary_drain_cycles,
    boundary_realization_by_name,
    const_real_mul,
    conv_lane_shape,
    core_is_event_streaming,
    core_needs_output_first_split,
    core_pipeline_depth,
    event_list_count_width,
    event_list_index_width,
    event_list_plan,
    event_list_replica_depth,
    event_source_frac_bits,
    event_wide_merge_groups,
    gather_term_width,
    hist_widths_and_signs,
    history_realization_by_source,
    level_cycles,
    memory_is_pipelined,
    min_width,
    overlap_physical_depths,
    overlap_reads,
    parallel_boundary_chain_depth,
    pool_read_sources,
    referenced_sources,
    serial_bank_offsets,
    source_n,
    walker_uses_lookahead,
    wl,
)

__all__ = ["estimate_resources"]

#: Default for callers that pass no spike-history realization; mirrors
#: `emit.py::_NO_HISTORY_REALIZATION`.
_NO_HISTORY_REALIZATION: Mapping[str, str] = {}

#: `(source, depth, local) -> (width, signed, event_frac_bits)`, the width-only
#: stand-in for `emit.py`'s `ReadTap`. `depth` and `local` select where a term reads
#: from but never change the result; they stay in the signature to match the emitter.
_TapWidth = Callable[[str, int, int], "tuple[int, bool, int]"]


@dataclass
class _Cost:
    logic_bits: Counter[str] = field(default_factory=Counter)
    multiplier_bit_products: int = 0
    #: The list replicas (`nircast_ram_lut`), priced apart from `memory_bits`.
    lutram_bits: int = 0
    lutram_instances: int = 0

    def add(self, kind: str, bits: int) -> None:
        self.logic_bits[kind] += bits


def _uwidth(max_value: int) -> int:
    """Bits for an unsigned value in `0..max_value` (no sign bit); mirrors
    `emit.py::_uwidth`."""
    return max(1, max(max_value, 0).bit_length())


def _balanced_sum_cost(widths: Sequence[int], cost: _Cost) -> int:
    """Mirrors `emit.py::_balanced_sum`/`_add_grow`.

    Same pairing order (pair `items[i]`/`items[i+1]`, carry an odd one to the next
    round), so every individual add's width matches the emitted adder tree, not just the
    final width.
    """
    items = list(widths)
    if not items:
        return 1
    while len(items) > 1:
        nxt: list[int] = []
        i = 0
        while i + 1 < len(items):
            w = max(items[i], items[i + 1]) + 1
            cost.add("adder", w)
            nxt.append(w)
            i += 2
        if i < len(items):
            nxt.append(items[i])
        items = nxt
    return items[0]


def _linear_sum_cost(widths: Sequence[int], cost: _Cost) -> int:
    """Mirrors the `wired_total` accumulation in `emit.py::_build_core_module`: a
    linear `_add_grow` chain over a port's wired groups, not a balanced tree.

    Returns the final width; `1` with no cost for an empty sequence, matching
    `wired_total`'s `group_count == 0` branch."""
    if not widths:
        return 1
    acc_w = widths[0]
    for w in widths[1:]:
        acc_w = max(acc_w, w) + 1
        cost.add("adder", acc_w)
    return acc_w


def _indexed_select_node_count(count: int) -> int:
    """Exact number of hash-consed mux nodes in `emit.py::_indexed_select`'s padded
    tree for ``count`` leaves.

    Not simply ``p - 1`` (``p = 2**k``, ``k = ceil(log2(count))``): when ``count`` is
    not a power of two, the padding ``[count, p)`` repeats ``elem(count - 1)``, so some
    nodes near that boundary become identical ``(bit, right, left)`` triples that
    `rtl.py` interns once. Replays `emit.py`'s `build` recursion (same
    ``(lo, span, bit)`` parameters and ``mux(sel, right, left)`` order) with each leaf's
    index as its identity. Distinct indices always select distinct bit ranges, so the
    collapse is purely structural and is priced exactly.
    """
    if count <= 1:
        return 0
    k = _uwidth(count - 1)

    def leaf(i: int) -> tuple[str, int]:
        return ("leaf", i if i < count else count - 1)

    seen: set[tuple[str, int, object, object]] = set()

    def build(lo: int, span: int, bit: int) -> object:
        if span == 1:
            return leaf(lo)
        half = span // 2
        left = build(lo, half, bit - 1)
        right = build(lo + half, half, bit - 1)
        node = ("mux", bit, right, left)
        seen.add(node)
        return node

    build(0, 1 << k, k - 1)
    return len(seen)


def _indexed_select_cost(
    count: int,
    elem_width: int,
    index_width: int,
    cost: _Cost,
    *,
    primed: set[tuple[str, int]] | None = None,
    key: str = "",
) -> None:
    """Mirrors `emit.py::_indexed_select`.

    Pads `count` to `p = 2**k` and builds an index-bit mux tree of
    `_indexed_select_node_count(count)` nodes, no comparators. Its depth `k` is not
    tracked by `critical_path_levels`. `count == 1` returns the bus with no hardware.

    The mux nodes depend on the bus, so they are priced per call. The overflow guard
    on `index`'s high bits depends only on the index and `count`, so calls sharing one
    index (usually `gather_row`) share it through hash-consing; ``primed``/``key``
    dedupe it. `None` prices every call independently, for an index unique to its call
    site.
    """
    if count <= 1:
        return
    k = _uwidth(count - 1)
    nodes = _indexed_select_node_count(count)
    cost.add("mux", elem_width * nodes)
    if index_width > k:
        if primed is None or (key, count) not in primed:
            cost.add("comparator", index_width - k)
            if primed is not None:
                primed.add((key, count))
        cost.add("mux", elem_width)


def _resolve_term_width(
    term: FanInTerm, tap: _TapWidth, counts: Mapping[str, int], cost: _Cost,
) -> tuple[int, bool, int]:
    """Mirrors `emit.py::_resolve_term_value`: a raw history read, or a fused block's
    pooled sub-expression costed through `_body_cost`.

    An `expr` result is always signed (as in `_build_ast`) and never a narrowed 1-bit
    tap, so its `event_frac_bits` is 0."""
    if term.expr is not None:
        gathered: dict[str, int] = {}
        for input_decl, sub_tap in zip(term.expr.inputs, term.expr_taps, strict=True):
            w, _signed, frac = _resolve_term_width(sub_tap, tap, counts, cost)
            # Same reconstruction as `emit.py::_resolve_term_value`, with `+ 2` rather
            # than `_fan_in_cost`'s `+ 1`: `gathered` has no signedness channel and
            # `_body_cost` treats inputs as signed, so the value needs a guard bit.
            if w == 1:  # any 1-bit tap, `frac == 0` included
                cost.add("mux", frac + 2)
                w = frac + 2
            gathered[input_decl.name] = w
        computed = _body_cost(term.expr, {}, gathered, 0, cost)
        w, _dtype = computed[term.expr.output_values["out"]]
        return w, True, 0
    n = counts[term.source]
    depth, local = divmod(term.index, n)
    return tap(term.source, depth, local)


def _term_depth(term: FanInTerm) -> int:
    """A term's combinational depth beyond being one fan-in leaf: 0 for a raw history
    read, else `_ast_depth` of its `expr` with each input's depth passed as
    `input_extra`, so nested `expr`s compose."""
    if term.expr is None:
        return 0
    extra = {
        input_decl.name: _term_depth(sub_tap)
        for input_decl, sub_tap in zip(term.expr.inputs, term.expr_taps, strict=True)
    }
    return _ast_depth(term.expr, extra)


def _fan_in_cost(
    fan_in: FanIn, tap: _TapWidth, counts: Mapping[str, int], cost: _Cost
) -> int:
    """Mirrors `emit.py::_build_fan_in`; returns the port's final width.

    Same per-term branches (a 1-bit tap is a mux, a `±1` weight is a wire or negation,
    anything else is a multiply) and the same two-level balanced sum of groups of terms.
    A 1-bit tap is reconstructed with `event_frac_bits`, the source's pre-narrowing
    scale, never `group.frac_bits` (see `structure.gather_term_width`). A `±1` weight
    on such a tap reconstructs to `event_frac_bits + 1` bits and then costs like a
    wire or negation; any other weight costs one mux of
    `min_width(weight) + event_frac_bits` bits and no multiplier."""
    group_widths: list[int] = []
    for group in fan_in.groups:
        term_widths: list[int] = []
        for term in group.terms:
            tap_w, tap_signed, event_frac_bits = _resolve_term_width(
                term, tap, counts, cost
            )
            weight = int(term.weight)
            if tap_w == 1 and weight not in (1, -1):
                w_lit = min_width(weight) + event_frac_bits
                cost.add("mux", w_lit)
                term_widths.append(w_lit)
                continue
            if tap_w == 1 and event_frac_bits:
                cost.add("mux", event_frac_bits + 1)
                tap_w, tap_signed = event_frac_bits + 1, False
            if weight == 1:
                term_widths.append(tap_w if tap_signed else tap_w + 1)
            elif weight == -1:
                w_out = tap_w + 1
                cost.add("adder", w_out)  # the specialized negation
                term_widths.append(w_out)
            else:
                w_lit = min_width(weight)
                cost.multiplier_bit_products += tap_w * w_lit
                term_widths.append(tap_w + w_lit)
        group_w = _balanced_sum_cost(term_widths, cost)
        # `group.frac_bits`'s constant `ashr_const` is wire-only and does not change
        # the group's width.
        if group.bias is not None:
            bias_w = min_width(int(group.bias))
            group_w = max(group_w, bias_w) + 1
            cost.add("adder", group_w)
        group_widths.append(group_w)
    return _balanced_sum_cost(group_widths, cost)


def _fan_in_count(fan_in: FanIn) -> int:
    """Number of adder inputs a port's fan-in tree sums: every term plus one per
    biased group. The `N` in ceil(log2(fan-in))."""
    return sum(
        len(group.terms) + (1 if group.bias is not None else 0)
        for group in fan_in.groups
    )


def _ast_depth(
    ast: PrimitiveDef, input_extra: Mapping[str, int] | None = None
) -> int:
    """Critical-path depth (the algorithm of `analysis/cost_report.py::_header`) of a
    neuron's folded AST, which can differ per neuron.

    ``input_extra``: per-port depth added at an `input` leaf. A core's input ports are
    driven within the same cycle by an upstream combinational chain (a wired fan-in
    sum, optionally added to the registered weight-memory port total; see
    `_core_wired_ports_cost`), so this turns the walk into the per-cycle depth of the
    core's commit cycle. Other leaves (`const`/`state_in`/`param`) are registered or
    constant. `None` for spatial callers.
    """
    extra = input_extra or {}
    depth = [0] * len(ast.values)
    for value_id, node in enumerate(ast.values):
        if node.args:
            depth[value_id] = 1 + max(depth[a] for a in node.args)
        elif node.op == "input" and node.name is not None:
            depth[value_id] = 1 + extra.get(node.name, 0)
        else:
            depth[value_id] = 1
    return max(depth, default=0)


def _body_cost(
    ast: PrimitiveDef,
    state_widths: Mapping[str, WordLength],
    gathered: Mapping[str, int],
    frac_bits: int,
    cost: _Cost,
    params: Mapping[str, int] | None = None,
    only: frozenset[int] | set[int] | None = None,
) -> list[tuple[int, DType]]:
    """Mirrors `emit.py::_build_ast` op by op.

    Extension and narrowing (`emit.py::_extend`) are wire-only and uncosted. Returns
    the per-value-id `(width, dtype)` table, which callers need to cost a declared
    `state_clip` on `state_next`'s raw pre-clamp width.

    ``params``: widths of a `CorePlan.ast`'s `param` leaves, which `_build_ast` wires
    to the `ParamMemory`'s registered `dout` at no cost. Spatial ASTs are fully folded
    and have none. A `param` leaf missing from ``params`` is refused as in `emit.py`.

    ``only``: price only these value ids, as `emit.py::_build_ast_subset` does for the
    output-only pre-pass (`output_dependencies(ast)` is closed under arguments). Other
    ids get a placeholder width that no priced node reads.
    """
    params = params or {}
    computed: list[tuple[int, DType]] = []
    for value_id, node in enumerate(ast.values):
        dtype = node.type
        if only is not None and value_id not in only:
            computed.append((0, dtype))
            continue
        match node.op:
            case "const":
                assert node.value is not None
                if dtype is DType.REAL and frac_bits:
                    raw = round(float(node.value) * (1 << frac_bits))
                elif dtype is DType.BOOL:
                    raw = int(bool(node.value))
                else:
                    raw = int(node.value)
                w = 1 if dtype is DType.BOOL else min_width(raw)
                computed.append((w, dtype))
            case "state_in":
                assert node.name is not None
                word = state_widths[node.name]
                # `emit.py::_state_operand`: an unsigned non-bool state is read with
                # one zero guard bit (a free extend that widens every op above it).
                guard = 0 if word.signed or dtype is DType.BOOL else 1
                computed.append((wl(word) + guard, dtype))
            case "input":
                assert node.name is not None
                computed.append((gathered[node.name], dtype))
            case "param":
                assert node.name is not None
                if node.name not in params:  # pragma: no cover - defensive
                    raise NircastError(
                        "internal",
                        f"a 'param' leaf ({node.name!r}) has no ParamMemory width "
                        f"— mirrors emit.py's own identical refusal",
                    )
                computed.append((params[node.name], dtype))
            case "neg":
                (a,) = node.args
                aw, _ = computed[a]
                w = aw + 1
                cost.add("adder", w)
                computed.append((w, dtype))
            case "abs":
                (a,) = node.args
                aw, _ = computed[a]
                w = aw + 1
                cost.add("adder", w)  # the internal negation
                cost.add("comparator", w)
                cost.add("mux", w)
                computed.append((w, dtype))
            case "add" | "sub":
                a, c = node.args
                aw, _ = computed[a]
                cw, _ = computed[c]
                w = max(aw, cw) + 1
                cost.add("adder", w)
                computed.append((w, dtype))
            case "min" | "max":
                a, c = node.args
                aw, _ = computed[a]
                cw, _ = computed[c]
                w = max(aw, cw)
                cost.add("comparator", w)
                cost.add("mux", w)
                computed.append((w, dtype))
            case "clamp":
                a, lo, hi = node.args
                aw, _ = computed[a]
                low_w, _ = computed[lo]
                hi_w, _ = computed[hi]
                computed.append((_clamp_cost(aw, low_w, hi_w, cost), dtype))
            case "select":
                _cond, a, c = node.args
                aw, _ = computed[a]
                cw, _ = computed[c]
                w = max(aw, cw)
                cost.add("mux", w)
                computed.append((w, dtype))
            case "lt" | "le" | "gt" | "ge" | "eq" | "ne":
                a, c = node.args
                aw, _ = computed[a]
                cw, _ = computed[c]
                cost.add("comparator", max(aw, cw))
                computed.append((1, DType.BOOL))
            case "and" | "or" | "xor" | "not":
                # `TypeRule.BOOL_ONLY`: operands are 1 bit, so this is a single gate.
                cost.add("gate", 1)
                computed.append((1, dtype))
            case "mul":
                a, c = node.args
                aw, _ = computed[a]
                cw, _ = computed[c]
                w_raw = aw + cw
                both_real = (
                    ast.values[a].type is DType.REAL
                    and ast.values[c].type is DType.REAL
                )
                reduced = (
                    const_real_mul(ast, node, frac_bits)
                    if dtype is DType.REAL and frac_bits and both_real
                    else None
                )
                if reduced is not None:
                    # `emit.py::_const_real_mul`: shift-and-subtract, no multiplier.
                    # The subtract (two-term constants only) is one adder at the full
                    # pre-shift width; shifts and extends are wires.
                    other, high, low, _c_raw = reduced
                    other_w = (aw, cw)[other]
                    if low is not None:
                        cost.add("adder", max(other_w + high + 1, frac_bits + 1))
                    computed.append((max(w_raw - frac_bits, 1), dtype))
                    continue
                cost.multiplier_bit_products += aw * cw
                if dtype is DType.REAL and frac_bits and both_real:
                    computed.append((max(w_raw - frac_bits, 1), dtype))
                else:
                    computed.append((w_raw, dtype))
            case "shl" | "shr":
                a, amount_vid = node.args
                aw, _ = computed[a]
                amount_node = ast.values[amount_vid]
                if amount_node.op != "const":  # pragma: no cover - emit.py refuses this
                    raise NircastError(
                        "internal",
                        f"{node.op!r} with a non-constant shift amount has no "
                        f"resource model yet — mirrors emit.py's own refusal",
                    )
                amount = int(amount_node.value)  # type: ignore[arg-type]
                # A constant-amount shift is wire-only: no cost.
                computed.append((aw + amount if node.op == "shl" else aw, dtype))
            case _:  # pragma: no cover - VERILOG_CAPABILITIES already refused this
                raise NircastError("internal", f"op {node.op!r} has no resource model")
    return computed


def _state_clip_cost(
    ast: PrimitiveDef,
    state_clip: Mapping[str, tuple[Literal, Literal]],
    computed: Sequence[tuple[int, DType]],
    cost: _Cost,
) -> None:
    """Cost of a declared `state_clip` clamp on `state_next`'s raw value.

    Mirrors the post-`_build_ast` clamp in `emit.py`'s `_build_population_module`
    (spatial) and `_build_core_module` (cores). This is a plan-level range bound, not
    the AST `clamp` op that `_body_cost` already prices."""
    for name, (lo, hi) in state_clip.items():
        value_w, _ = computed[ast.state_next[name]]
        _clamp_cost(value_w, min_width(int(lo)), min_width(int(hi)), cost)


def _pipeline_register_cost(
    ast: PrimitiveDef, computed: Sequence[tuple[int, DType]]
) -> int:
    """Register bits `emit.py::_build_pipelined_ast` builds for the primitive body.

    One register per non-`const` node at its native stage, plus a delay-line register
    per extra stage needed to carry a value to a later consumer. A node's chain is
    shared by all consumers, so its length is (deepest consumer stage) - (native
    stage). Widths come from `_body_cost`'s table. Excludes the row-tag/valid shift
    register, which `_core_cost` prices."""
    depth = [0] * len(ast.values)
    for value_id, node in enumerate(ast.values):
        depth[value_id] = 1 + max((depth[a] for a in node.args), default=0)
    p = max(depth, default=1)

    def _is_const(value_id: int) -> bool:
        node = ast.values[value_id]
        return node.op == "const" and not node.args

    register_bits = sum(
        computed[value_id][0]
        for value_id in range(len(ast.values))
        if not _is_const(value_id)
    )

    deepest_use: dict[int, int] = {}
    for value_id, node in enumerate(ast.values):
        for a in node.args:
            if _is_const(a):
                continue
            deepest_use[a] = max(deepest_use.get(a, depth[a]), depth[value_id] - 1)
    roots: set[int] = set(ast.state_next.values()) | set(ast.output_values.values())
    if ast.fired is not None:
        roots.add(ast.fired)
    for r in roots:
        if _is_const(r):
            continue
        deepest_use[r] = max(deepest_use.get(r, depth[r]), p)

    for value_id, deepest in deepest_use.items():
        extra_stages = deepest - depth[value_id]
        if extra_stages > 0:
            register_bits += computed[value_id][0] * extra_stages
    return register_bits


def _clamp_cost(value_w: int, lo_w: int, hi_w: int, cost: _Cost) -> int:
    """Mirrors `emit.py::_clamp_value`: `min(max(value, lo), hi)`, two compare-select
    stages."""
    w1 = max(value_w, lo_w)
    cost.add("comparator", w1)
    cost.add("mux", w1)
    w2 = max(w1, hi_w)
    cost.add("comparator", w2)
    cost.add("mux", w2)
    return w2


def _weight_memory_width(memory: WeightMemory) -> int:
    """Mirrors `emit.py::_weight_memory_width`: the widest literal in the dense weight
    table."""
    return max(
        (min_width(int(v)) for row in memory.weights for v in row), default=1
    )


def _csr_weight_width(memory: CSRWeightMemory) -> int:
    """Mirrors `emit.py::_csr_weight_width`."""
    return max(
        (min_width(int(w)) for row in memory.entries for _idx, w in row), default=1
    )


def _csr_index_width(memory: CSRWeightMemory) -> int:
    """Mirrors `emit.py::_csr_index_width`."""
    return _uwidth(max(memory.source_width - 1, 0))


def _conv_kernel_width(memory: ConvWeightMemory) -> int:
    """Mirrors `emit.py::_conv_kernel_width`: the widest literal in the shared `kernel`
    array (entries store a `kernel_slot`, not a weight).

    `default=1` for a pool-only block is only a floor for ROM sizing behind
    `if memory.kernel:`; the accumulate loop's weight width is
    `_conv_bare_weight_width`."""
    return max((min_width(int(v)) for v in memory.kernel), default=1)


def _conv_bare_weight_width(memory: ConvWeightMemory) -> int:
    """The bare (unfused) accumulate loop's `weight_w` for a `ConvWeightMemory`.

    Mirrors the bare-case `memory_dout` in `emit.py`'s `_build_core_module` and
    `_build_boundary_gather_engine`: `_conv_kernel_width` for a conv, or 2 bits for a
    pool's constant gain 1, because a 1-bit `1` sign-extends to `-1` in the signed
    multiply/mux."""
    return _conv_kernel_width(memory) if memory.kernel else 2


def _row_lookup_cost(
    values: Sequence[int],
    row_width: int,
    cost: _Cost,
    *,
    primed: set[tuple[str, int]] | None = None,
    key: str = "gather_row",
    signed: bool = False,
    row_advance_priced: bool = False,
    prefetch: bool = False,
) -> tuple[int, int, int, int]:
    """Mirrors `emit.py::_row_lookup`.

    Returns `(width, register_bits, memory_bits, memory_instances)`. The three-way
    split must agree with `emit.py::_row_lookup_kind`, which reads the same
    `len(values)` and `len(set(values))`: a free `const` when every row shares one
    value; an `_indexed_select` mux tree up to 64 rows; above that a `nircast_ram_sp`
    ROM plus one comparator (`at_last_row`), one adder and mux at `row_width` bits
    (`next_row`), a `width`-bit mux (`next_held`) and a `width`-bit holding register.

    ``row_advance_priced``: in a core, `at_last_row`/`next_row` are the same nodes as
    the `next_gather_row` sequencer, so the `Builder` interns them once per core.
    `_core_cost` passes `True`; other callers pay per lookup.

    ``prefetch`` (streaming event readback): the ROM is read through the prefetch row
    with no holding register (`emit.py::_row_lookup`'s ``prefetch_row``).

    ``signed`` sizes values with `min_width` instead of `_uwidth`.

    ``primed``/``key`` pass through to `_indexed_select_cost` for the mux case. The ROM
    path needs no overflow guard: its address is `row_width` bits, like `gather_row`.
    """
    width = (
        max((min_width(v) for v in values), default=1) if signed
        else _uwidth(max(values))
    )
    count = len(values)
    if len(set(values)) <= 1:
        return width, 0, 0, 0
    if count <= 64:
        _indexed_select_cost(count, width, row_width, cost, primed=primed, key=key)
        return width, 0, 0, 0
    if prefetch:
        # Read straight through the prefetch row: no `_held` register, no
        # `next_held` mux, no row-advance arithmetic.
        return width, 0, width * count, 1
    if not row_advance_priced:
        cost.add("comparator", row_width)  # at_last_row
        cost.add("adder", row_width)  # next_row
        cost.add("mux", row_width)  # next_row's own mux
    cost.add("mux", width)  # next_held's own mux
    return width, width, width * count, 1


def _const_mul_cost(value_w: int, const: int, cost: _Cost) -> int:
    """Mirrors `emit.py::_const_mul`: `value * const` for a non-negative compile-time
    `const`, as a shift-and-add over its set bits, with no multiplier.

    Each set bit is one term sign-extended to `value_w + const.bit_length() - 1`
    bits; extends and shifts are wires, so the cost is the balanced adder tree over
    `popcount(const)` equal-width terms."""
    if const == 0:
        return 1
    max_shift = const.bit_length() - 1
    result_w = value_w + max_shift
    n_terms = bin(const).count("1")
    return _balanced_sum_cost([result_w] * n_terms, cost)


def _unravel_w(index: int, shape: Sequence[int]) -> tuple[int, ...]:
    """Mirrors `lower.py::_unravel`, `emit.py::_unravel_local` and
    `interp.py::_unravel`."""
    pos: list[int] = []
    for dim in reversed(shape):
        pos.append(index % dim)
        index //= dim
    return tuple(reversed(pos))


def _conv_odometer_geometry_w(
    memory: ConvWeightMemory,
) -> tuple[tuple[int, ...], tuple[int, ...], int, int]:
    """Mirrors `emit.py::_conv_odometer_geometry`."""
    out_shape = memory.out_shape
    out_n = int(np.prod(out_shape))
    per_group_out = out_shape[0] // memory.groups
    virtual_shape = (memory.groups, per_group_out, *out_shape[1:])
    reset_pos = _unravel_w(memory.row_start, virtual_shape)
    block_lo = max(0, -memory.row_start)
    block_hi = min(memory.row_count, out_n - memory.row_start)
    return virtual_shape, reset_pos, block_lo, block_hi


def _sub_const_cost(value_w: int, k: int, cost: _Cost) -> int:
    """Mirrors `sub_const` in `emit.py::_build_conv_bare_address`: no cost when
    `k == 0`, else one `_add_grow` adder."""
    if k == 0:
        return value_w
    kw = min_width(-k)
    return _balanced_sum_cost([value_w, kw], cost)


def _conv_odometer_cost(
    memory: ConvWeightMemory, row_width: int, cost: _Cost,
) -> tuple[list[int], int, int, int]:
    """Mirrors the live per-row odometer of `emit.py::_build_conv_bare_address`.

    Returns `(base_widths, ic_base_w, oc_rel_w, register_bits)`. Each `virtual_shape`
    dimension (`group`, `per_group_out`, every spatial dim) costs one comparator, one
    adder and three muxes, the same ripple-carry-with-override shape as the kernel-walk
    counters. `register_bits` is the counters' total width; the caller adds it to
    `_conv_bare_address_registers`.

    `wrap_pass`'s `at_last_core_row` (`eq(gather_row, memory.row_count - 1)`) is free:
    `memory.row_count` equals the core's `n`, so it hash-conses with the control
    logic's already-priced `at_last_gather_row`.
    """
    virtual_shape, _reset_pos, _block_lo, _block_hi = _conv_odometer_geometry_w(
        memory
    )
    odometer_widths = [_uwidth(max(dim - 1, 0)) for dim in virtual_shape]
    for w in odometer_widths:
        cost.add("comparator", w)  # at_max
        cost.add("adder", w)  # counter + 1
        cost.add("mux", w)  # normal_next's own outer mux (advance)
        cost.add("mux", w)  # normal_next's own inner mux (wrap_this)
        cost.add("mux", w)  # next_val's own outer mux (wrap_pass)
    group_w, oc_in_group_w, *spatial_widths = odometer_widths
    per_group_in = memory.per_group_in
    per_group_out = virtual_shape[1]
    ndim = len(memory.kernel_shape)

    base_widths = [
        _sub_const_cost(
            _const_mul_cost(spatial_widths[d] + 1, memory.stride[d], cost),
            memory.padding[d][0], cost,
        )
        for d in range(ndim)
    ]
    ic_base_w = _const_mul_cost(group_w + 1, per_group_in, cost)
    oc_wide_w = _balanced_sum_cost(
        [_const_mul_cost(group_w + 1, per_group_out, cost), oc_in_group_w + 1], cost
    )
    oc_rel_w = _sub_const_cost(oc_wide_w, memory.kernel_oc_start, cost)
    register_bits = sum(odometer_widths)
    return base_widths, ic_base_w, oc_rel_w, register_bits


def _conv_bare_address_cost(
    memory: ConvWeightMemory, row_width: int, cycle_width: int, cost: _Cost,
    *, primed: set[tuple[str, int]] | None = None,
) -> tuple[int, int, int]:
    """Mirrors `emit.py::_build_conv_bare_address`, in the same order.

    Returns `(source_w, kernel_w, odometer_register_bits)`: the address widths the
    caller needs for the kernel ROM and history-bus select, and the odometer's register
    bits for `_conv_bare_address_registers`. ``primed`` is unused by the odometer,
    which has no `_indexed_select` overflow guard.
    """
    ndim = len(memory.kernel_shape)
    in_spatial = memory.in_shape[1:]
    kernel_shape = memory.kernel_shape
    dilation = memory.dilation
    per_group_in = memory.per_group_in

    # -- window/reset sequencing (in_window, window_first_cycle, pre_window) ------
    cost.add("adder", cycle_width)  # window_end
    cost.add("comparator", cycle_width)  # in_window's own "ge"
    cost.add("comparator", cycle_width)  # in_window's own "lt"
    cost.add("comparator", cycle_width)  # window_first_cycle (exposed to caller)
    cost.add("adder", cycle_width + 1)  # gather_cycle_plus_1
    cost.add("comparator", cycle_width + 1)  # pre_window

    # -- one small wrapping counter per spatial dim, plus one for ic_local --------
    dim_widths = [_uwidth(max(kernel_shape[d] - 1, 0)) for d in range(ndim)]
    ic_w = _uwidth(max(per_group_in - 1, 0))
    for w in (*dim_widths, ic_w):
        cost.add("comparator", w)  # at_max
        cost.add("adder", w)  # counter + 1
        cost.add("mux", w)  # next_val's own outer mux (pre_window)
        cost.add("mux", w)  # next_val's own middle mux (advance)
        cost.add("mux", w)  # next_val's own inner mux (wrap_this)

    # The live per-row odometer (see `_conv_odometer_cost`).
    base_widths, ic_base_w, oc_rel_w, odometer_register_bits = _conv_odometer_cost(
        memory, row_width, cost,
    )
    # `row_valid`'s `[block_lo, block_hi)` check is one bit wider than `gather_row`:
    # `block_hi` can equal `memory.row_count`, which does not fit `gather_row`'s
    # `core.n - 1` domain unsigned.
    cost.add("comparator", row_width + 1)  # row_valid's own "ge"
    cost.add("comparator", row_width + 1)  # row_valid's own "lt"

    # -- pos_values + valid (source-space bounds check) ----------------------------
    pos_widths: list[int] = []
    for d in range(ndim):
        scaled_w = _const_mul_cost(dim_widths[d] + 1, dilation[d], cost)
        pos_w = _balanced_sum_cost([base_widths[d], scaled_w], cost)
        pos_widths.append(pos_w)
        dim = in_spatial[d]
        cmp_w = max(pos_w, min_width(dim) + 1)
        cost.add("comparator", cmp_w)  # lo_ok
        cost.add("comparator", cmp_w)  # hi_ok
    ic_vw = _balanced_sum_cost([ic_base_w, ic_w + 1], cost)

    # -- source address -------------------------------------------------------------
    ic_stride = int(np.prod(in_spatial))
    source_term_widths = [_const_mul_cost(ic_vw, ic_stride, cost)]
    for d in range(ndim):
        stride = int(np.prod(in_spatial[d + 1 :]))
        source_term_widths.append(_const_mul_cost(pos_widths[d], stride, cost))
    source_w = _balanced_sum_cost(source_term_widths, cost)

    # -- kernel address ---------------------------------------------------------------
    kernel_per_oc = per_group_in * int(np.prod(kernel_shape))
    kernel_size_per_ic = int(np.prod(kernel_shape))
    k_term_widths = [
        _const_mul_cost(oc_rel_w, kernel_per_oc, cost),
        _const_mul_cost(ic_w + 1, kernel_size_per_ic, cost),
    ]
    for d in range(ndim):
        stride = int(np.prod(kernel_shape[d + 1 :]))
        k_term_widths.append(_const_mul_cost(dim_widths[d] + 1, stride, cost))
    kernel_w = _balanced_sum_cost(k_term_widths, cost)

    return source_w, kernel_w, odometer_register_bits


def _conv_bare_address_registers(
    memory: ConvWeightMemory, source_w: int, odometer_register_bits: int = 0,
    *, pipelined: bool = False,
) -> int:
    """Register bits of `emit.py::_build_conv_bare_address`'s per-step counters
    (`dim_counters` + `ic_reg`) plus the caller's delay registers.

    `_conv_bare_address_cost` prices only combinational logic, so the counters are
    counted here. They are dedicated per schedule step, so the caller adds this once
    per bare `ConvWeightMemory` step.

    The caller delays `source_addr`/`valid` by one cycle (`_delay1`'s `valid_d` and
    `src_d`, `1 + source_w` bits) to match the kernel ROM's registered read. With a
    kernel the ROM is `PIPELINE=1` (DO_REG), so `emit.py` uses `_delay2` and
    ``pipelined`` doubles those bits. When pipelined, `entry_index_early`'s bank
    address also needs one more `_delay1` (`source_w` bits) to keep leading
    `source_addr_d` by one cycle. `rtl.py` never elides an unreferenced register, so
    these are counted even when a memory-realized source does not use them."""
    ndim = len(memory.kernel_shape)
    dim_widths = [_uwidth(max(memory.kernel_shape[d] - 1, 0)) for d in range(ndim)]
    ic_w = _uwidth(max(memory.per_group_in - 1, 0))
    delay_bits = (1 + source_w) * (2 if pipelined else 1)
    early_bits = source_w if pipelined else 0
    return sum(dim_widths) + ic_w + delay_bits + early_bits + odometer_register_bits


class _Interned:
    """A symbolic mirror of `rtl.py::Builder`'s hash-consing for one sub-circuit.

    Each value is a structural key, and a priced node is charged only the first time
    its key appears. Used for the conv-lane address generator, whose `_const_mul`
    expansions can coincide (the same counter times the same constant in the source and
    kernel addresses, or two constants sharing their lowest set-bit pair). Mirrors
    `emit.py::_extend`/`_add_grow`/`_balanced_sum`/`_const_mul` step for step.
    """

    def __init__(self, cost: _Cost) -> None:
        self.cost = cost
        self.seen: set[tuple[object, ...]] = set()

    def node(
        self, kind: str | None, width: int, key: tuple[object, ...]
    ) -> tuple[object, ...]:
        if key not in self.seen:
            self.seen.add(key)
            if kind is not None:
                self.cost.add(kind, width)
        return key

    @staticmethod
    def const(width: int, value: int) -> tuple[object, ...]:
        return ("const", width, value)

    def extend(
        self, value: tuple[object, ...], width: int, target: int, *, signed: bool
    ) -> tuple[object, ...]:
        if target == width:
            return value
        if target < width:
            return ("bits", value, target - 1, 0)
        return ("sext" if signed else "zext", value, target)

    def add_grow(
        self, a: tuple[tuple[object, ...], int], c: tuple[tuple[object, ...], int]
    ) -> tuple[tuple[object, ...], int]:
        (ak, aw), (ck, cw) = a, c
        w = max(aw, cw) + 1
        key = (
            "add",
            self.extend(ak, aw, w, signed=True),
            self.extend(ck, cw, w, signed=True),
        )
        return self.node("adder", w, key), w

    def balanced_sum(
        self, items: Sequence[tuple[tuple[object, ...], int]]
    ) -> tuple[tuple[object, ...], int]:
        items = list(items)
        if not items:
            return self.const(1, 0), 1
        while len(items) > 1:
            nxt = []
            i = 0
            while i + 1 < len(items):
                nxt.append(self.add_grow(items[i], items[i + 1]))
                i += 2
            if i < len(items):
                nxt.append(items[i])
            items = nxt
        return items[0]

    def const_mul(
        self, value: tuple[tuple[object, ...], int], const: int
    ) -> tuple[tuple[object, ...], int]:
        if const == 0:
            return self.const(1, 0), 1
        vk, vw = value
        result_w = vw + const.bit_length() - 1
        terms = []
        shift = 0
        remaining = const
        while remaining:
            if remaining & 1:
                ext = self.extend(vk, vw, result_w, signed=True)
                terms.append(((ext if shift == 0 else ("shl", ext, shift)), result_w))
            remaining >>= 1
            shift += 1
        return self.balanced_sum(terms)

    def cmp(
        self, op: str, a: tuple[object, ...], b: tuple[object, ...], width: int
    ) -> None:
        self.node("comparator", width, (op, a, b))


def _conv_lane_address_cost(
    memory: ConvWeightMemory, shape: ConvLaneShape, cycle_width: int, cost: _Cost,
) -> tuple[int, int, int]:
    """Mirrors `emit.py::_build_conv_lane_address`; returns `(source_w, kernel_w,
    register_bits)`.

    Each digit of the tap counters and slot odometer is one comparator, one
    incrementer and two muxes (no `pre_window`/`wrap_pass` override, unlike
    `_conv_bare_address_cost`). The address arithmetic goes through `_Interned` so
    shared `_const_mul` nodes are priced once."""
    s = _Interned(cost)
    ndim = len(memory.kernel_shape)
    in_spatial = memory.in_shape[1:]
    kernel_shape = memory.kernel_shape
    s.cmp("lt", ("gather_cycle",), s.const(cycle_width, shape.kernel), cycle_width)

    def counter(name: str, width: int) -> None:
        cost.add("comparator", width)  # at_max
        cost.add("adder", width)  # + 1
        cost.add("mux", width)  # advance
        cost.add("mux", width)  # wrap

    dim_widths = [_uwidth(max(kernel_shape[d] - 1, 0)) for d in range(ndim)]
    ic_w = _uwidth(max(memory.per_group_in - 1, 0))
    for d in range(ndim):
        counter(f"k{d}", dim_widths[d])
    counter("ic", ic_w)
    out_spatial = tuple(int(d) for d in memory.out_shape[1:])
    digits = ((shape.groups,) if shape.groups > 1 else ()) + out_spatial
    slot_widths = [_uwidth(max(dim - 1, 0)) for dim in digits]
    for w in slot_widths:
        counter("slot", w)
    first_spatial = len(digits) - len(out_spatial)

    def unsigned(name: str, width: int) -> tuple[tuple[object, ...], int]:
        return ("zext", ("reg", name), width + 1), width + 1

    pos_values = []
    for d in range(ndim):
        base = s.const_mul(
            unsigned(f"slot{first_spatial + d}", slot_widths[first_spatial + d]),
            memory.stride[d],
        )
        pad = memory.padding[d][0]
        if pad:
            kw = min_width(-pad)
            base = s.add_grow(base, (s.const(kw, (-pad) & ((1 << kw) - 1)), kw))
        scaled = s.const_mul(unsigned(f"k{d}", dim_widths[d]), memory.dilation[d])
        pos = s.add_grow(base, scaled)
        pos_values.append(pos)
        cmp_w = max(pos[1], min_width(in_spatial[d]) + 1)
        pos_ext = s.extend(pos[0], pos[1], cmp_w, signed=True)
        s.cmp("sge", pos_ext, s.const(cmp_w, 0), cmp_w)
        s.cmp("slt", pos_ext, s.const(cmp_w, in_spatial[d]), cmp_w)
    source_terms = [s.const_mul(unsigned("ic", ic_w), int(np.prod(in_spatial)))]
    for d in range(ndim):
        source_terms.append(
            s.const_mul(pos_values[d], int(np.prod(in_spatial[d + 1 :])))
        )
    _source_key, source_w = s.balanced_sum(source_terms)
    k_terms = []
    if shape.groups > 1:
        k_terms.append(s.const_mul(unsigned("slot0", slot_widths[0]), shape.kernel))
    k_terms.append(s.const_mul(unsigned("ic", ic_w), int(np.prod(kernel_shape))))
    for d in range(ndim):
        k_terms.append(
            s.const_mul(
                unsigned(f"k{d}", dim_widths[d]), int(np.prod(kernel_shape[d + 1 :]))
            )
        )
    _kernel_key, kernel_w = s.balanced_sum(k_terms)
    register_bits = sum(dim_widths) + ic_w + sum(slot_widths)
    return source_w, kernel_w, register_bits


def _conv_lane_core_cost(
    core: CorePlan,
    shape: ConvLaneShape,
    memory: ConvWeightMemory,
    *,
    row_width: int,
    slot_width: int,
    cycle_width: int,
    acc_width: int,
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    event_frac_bits: Mapping[str, int],
    referenced: Mapping[str, int],
    counts: Mapping[str, int],
    history_realization: Mapping[str, str],
    bank_reads: list[tuple[str, int, tuple[int, int] | None]] | None,
    cost: _Cost,
) -> tuple[int, int, int]:
    """Mirrors what `emit.py::_build_core_module` builds for a laned conv core in place
    of the generic gather sequencer, conv step and accumulator.

    Covers the slot sequencer, `_conv_lane_address_cost`, the feeder, tap delays and
    source read, packed kernel ROM, per-lane term/product/accumulator, hold chain,
    strobes and channel-bias finalize. Returns `(register_bits, memory_bits,
    memory_instances)`; the parts shared with other cores (reset walk, pipeline
    sequencer, state/param memories, body, captures) stay in `_core_cost`."""
    p, k = shape.lanes, shape.kernel
    register_bits = 0
    memory_bits = 0
    memory_instances = 0
    # -- slot sequencer: gather_done, gather_row (slot index), gather_cycle --------
    register_bits += 1 + slot_width + cycle_width
    cost.add("comparator", cycle_width)  # at_last_gather_cycle
    cost.add("comparator", slot_width)  # at_last_gather_row (last slot)
    cost.add("adder", cycle_width)  # gather_cycle + 1
    cost.add("mux", 2 * cycle_width)  # next_gather_cycle
    cost.add("adder", slot_width)  # gather_row + 1
    cost.add("mux", 2 * slot_width)  # next_gather_row
    cost.add("mux", 1)  # next_gather_done
    # -- address generator ----------------------------------------------------------
    source_w, _kernel_w, address_bits = _conv_lane_address_cost(
        memory, shape, cycle_width, cost
    )
    register_bits += address_bits
    # -- feeder ---------------------------------------------------------------------
    feed_left_w = _uwidth(p)
    register_bits += feed_left_w + row_width  # feed_left, feed_row
    cost.add("comparator", feed_left_w)  # feed_valid = feed_left != 0
    if shape.last != p:
        cost.add("mux", feed_left_w)  # lane_len (last group's P_last)
    cost.add("adder", feed_left_w)  # feed_left - 1
    cost.add("mux", 2 * feed_left_w)  # next_feed_left
    if shape.groups > 1:
        register_bits += row_width  # slot_base
        cost.add("adder", 2 * row_width)  # + 1, + (P - 1) * S + 1
        cost.add("mux", 3 * row_width)
    cost.add("adder", row_width)  # feed_row + S
    cost.add("mux", 2 * row_width)  # next_feed_row
    bias = None
    if memory.bias is not None:
        values = [int(v) for v in memory.bias]
        bias = [values[c * shape.spatial] for c in range(shape.channels)]
    oc_w = _uwidth(shape.channels - 1)
    if bias is not None and _row_lookup_kind(bias) != "const":
        register_bits += oc_w  # feed_oc
        cost.add("adder", oc_w)  # feed_oc + 1
        cost.add("mux", 2 * oc_w)
        if shape.groups > 1:
            register_bits += oc_w  # slot_oc
            cost.add("adder", oc_w)  # slot_oc + P
            cost.add("mux", 3 * oc_w)
    # -- memory side: tap delays, the source read, the packed kernel ROM ------------
    source = memory.source
    is_memory = history_realization.get(source, "shift-register") == "memory"
    register_bits += 2  # valid_d (two stages)
    register_bits += source_w if is_memory else 2 * source_w  # src_early_d / src_d
    total_source_n = (referenced[source] + 1) * counts[source]
    select_width = _uwidth(max(total_source_n - 1, 0))
    elem_w = hist_widths[source]
    if not is_memory:
        _indexed_select_cost(total_source_n, elem_w, select_width, cost)
    elif bank_reads is not None:
        bank_reads.append((source, select_width, None))
    weight_w = _conv_kernel_width(memory)
    memory_bits += p * weight_w * shape.groups * k
    memory_instances += 1
    # -- accumulate side -----------------------------------------------------------
    if elem_w != 1:
        cost.add("mux", elem_w)  # s_eff = valid_d ? s: 0 (an AND for a 1-bit source)
    register_bits += 2  # acc_clr_r, acc_en_r
    cost.add("comparator", 3 * cycle_width)  # eq 3, ge 3, lt K + 3
    product_w = gather_term_width(weight_w, elem_w, event_frac_bits.get(source, 0))
    if elem_w == 1:
        cost.add("mux", p * product_w)
    else:
        cost.multiplier_bit_products += p * weight_w * elem_w
    register_bits += p * (product_w + acc_width)  # product regs, lane accumulators
    cost.add("mux", 2 * p * acc_width)  # acc_base, enable
    cost.add("adder", p * acc_width)  # acc_base + product
    register_bits += p * acc_width  # hold chain
    cost.add("mux", (2 * p - 1) * acc_width)  # load / shift
    if bias is not None:
        _width, rb, m_bits, m_inst = _row_lookup_cost(
            bias, oc_w, cost, signed=True, prefetch=True
        )
        register_bits += rb
        memory_bits += m_bits
        memory_instances += m_inst
        cost.add("adder", acc_width)  # shifted + bias
    return register_bits, memory_bits, memory_instances


def _quantize_param(value: float, dtype: DType, frac_bits: int) -> int:
    """Mirrors `emit.py::_quantize_for_core`: the quantized parameter-memory word."""
    if dtype is DType.REAL and frac_bits:
        return round(float(value) * (1 << frac_bits))
    return int(value)


def _param_dtype(core: CorePlan, name: str) -> DType:
    """Mirrors `emit.py::_param_dtype`: a `param` leaf's declared type."""
    return next(n.type for n in core.ast.values if n.op == "param" and n.name == name)


def _param_widths(core: CorePlan, frac_bits: int) -> dict[str, int]:
    """Quantized memory-word width per varying-parameter name, used by `_core_cost`
    for `memory_bits` and for `_body_cost`'s `params`."""
    widths: dict[str, int] = {}
    for name, param_memory in sorted(core.param_memory.items()):
        dtype = _param_dtype(core, name)
        quantized = [_quantize_param(v, dtype, frac_bits) for v in param_memory.values]
        natural = max((min_width(v) for v in quantized), default=1)
        widths[name] = natural
    return widths


def _row_lookup_kind(values: Sequence[int]) -> str:
    """Mirrors `emit.py::_row_lookup_kind`: `"const"`, `"mux"` up to 64 rows, `"rom"`
    above. Must agree with `_row_lookup_cost`."""
    if len(set(values)) <= 1:
        return "const"
    return "mux" if len(values) <= 64 else "rom"


# -- `EventWeightMemory` scatter engines ----------------------------------------
#
# `_event_engine_cost` mirrors `emit.py::_build_event_scatter_engine`, built once per
# event block in its core's module ahead of the gather sequencer: a priority encoder
# over the source's fired bits, a compile-time `(base, count)` column table, an
# entries ROM, an accumulator memory and a 3-stage dispatch pipeline with one
# forwarding slot. `_event_wide_engine_cost` mirrors the `dispatch == "wide"` engine,
# `emit.py::_build_event_wide_engine`: the same search, one wide ROM word per column
# and one accumulator register per row instead of the dispatch pipeline.


def _event_entry_weight_width(memory: EventWeightMemory) -> int:
    """Mirrors `emit.py::_event_entry_weight_width`."""
    natural = max(
        (min_width(int(w)) for col in memory.entries for _row, w in col), default=1
    )
    return natural


def _event_acc_width(
    memory: EventWeightMemory, row_count: int, elem_w: int,
) -> int:
    """The engine's accumulator word (`emit.py`'s `acc_width`): the product width plus
    a guard sized by the busiest destination row's fan-in. Uses `memory.frac_bits`,
    not `event_source_frac_bits`, as `_build_event_scatter_engine` does."""
    fanin = [0] * row_count
    for col in memory.entries:
        for dst_row, _w in col:
            fanin[dst_row] += 1
    guard = max(1, max(fanin, default=1).bit_length())
    weight_w = _event_entry_weight_width(memory)
    return gather_term_width(weight_w, elem_w, memory.frac_bits) + guard


def _event_priority_find_cost(width: int, cost: _Cost) -> int:
    """Mirrors `emit.py::_event_priority_find`'s balanced tree; returns its depth
    (`ceil(log2(width))` levels).

    A node spanning `n > 2` columns costs one `(bit_length(n - 1) - 1)`-bit mux (the
    low index bits, chosen by the lower half's `found`); a two-column node costs none
    (its index is `not found_lo`), and `found` is an untracked `or`. Every node reads a
    distinct column range, so nothing hash-conses."""
    memo: dict[int, int] = {}

    def bits(n: int) -> int:
        if n <= 2:
            return 0
        if n not in memo:
            w = (n - 1).bit_length()
            n_lo = 1 << (w - 1)
            memo[n] = bits(n_lo) + bits(n - n_lo) + (w - 1)
        return memo[n]

    cost.add("mux", bits(max(width, 1)))
    return _uwidth(max(width - 1, 0)) if width > 1 else 0


def _acc_zeroing_cost(row_w: int, acc_width: int, cost: _Cost) -> None:
    """Mirrors `emit.py::_drive_acc_zeroing`: the write address (init sweep, commit
    row, scatter row: two muxes) and the data (zero vs the new sum)."""
    cost.add("mux", row_w)
    cost.add("mux", row_w)
    cost.add("mux", acc_width)


def _event_engine_cost(
    memory: EventWeightMemory, row_count: int, elem_w: int, cost: _Cost, acc_clear: bool = False,
) -> tuple[int, int, int, int]:
    """Mirrors `emit.py::_build_event_scatter_engine`, in the same order.

    Returns `(register_bits, memory_bits, memory_instances, depth)`. `depth` is the
    search cycle's combinational chain: the encoder tree, then the `next_entry_end` add
    and its mux (the column-table select's depth is not added, as elsewhere).

    Every `_indexed_select` here is indexed by a register exactly `ceil(log2(count))`
    bits wide (`col_idx`/`disp_col`/`dst_row_c`), so none builds an overflow guard, and
    every node reads one of this engine's `ev_*` registers, so nothing is shared with
    the rest of the core. Exception, over-counted: two event blocks in one core reading
    the same source over the same column window build identical `ne(column, 0)` tests,
    which the `Builder` interns once."""
    sw = memory.source_width
    col_idx_w = _uwidth(max(sw - 1, 0))
    row_w = _uwidth(max(row_count - 1, 0))
    weight_w = _event_entry_weight_width(memory)
    entry_word_w = row_w + weight_w
    ptr_w = _uwidth(memory.nnz)
    entry_depth = max(memory.nnz, 1)
    col_nnz = memory.col_nnz
    count_w = _uwidth(max(col_nnz, default=0))
    col_word_w = ptr_w + count_w
    product_w = gather_term_width(weight_w, elem_w, memory.frac_bits)
    acc_width = _event_acc_width(memory, row_count, elem_w)

    # visited, entry_ptr, entry_end, done, valid_r, valid_c, dst_row_c, weight_c,
    # disp_col, value_c, touched, fwd_valid, fwd_data, settled.
    register_bits = (
        sw + 2 * ptr_w + 1 + 1 + 1 + row_w + weight_w + col_idx_w + elem_w
        + (0 if acc_clear else row_count) + 1 + acc_width + 1
    )
    # The entries ROM (`nircast_ram_sp`, one `(dst_row, weight)` word per nonzero) and
    # the accumulator (`nircast_ram_sdp`, one word per destination row).
    memory_bits = entry_word_w * entry_depth + acc_width * row_count
    memory_instances = 2

    # -- search ---------------------------------------------------------------------
    # `lt(entry_ptr, entry_end)`: `dispatching`, `valid_e` and `next_entry_ptr`'s inner
    # select all build the same node.
    cost.add("comparator", ptr_w)
    # One `ne(column, 0)` per column with fan-out; a dead column is a constant.
    cost.add("comparator", elem_w * sum(1 for c in col_nnz if c))
    encoder_depth = _event_priority_find_cost(sw, cost)
    _indexed_select_cost(max(sw, 1), col_word_w, col_idx_w, cost)  # col_word
    cost.add("adder", ptr_w)  # entry_ptr + 1
    cost.add("mux", ptr_w)  # next_entry_ptr's own inner mux
    cost.add("mux", ptr_w)  # next_entry_ptr's own outer mux (found_now)
    cost.add("adder", ptr_w)  # base + count
    cost.add("mux", ptr_w)  # next_entry_end
    cost.add("mux", sw)  # next_visited
    cost.add("mux", 1)  # next_done
    cost.add("mux", col_idx_w)  # next_disp_col

    # -- dispatch -------------------------------------------------------------------
    cost.add("mux", row_w)  # combined_raddr (scatter dispatch vs gather readback)
    _indexed_select_cost(sw, elem_w, col_idx_w, cost)  # source_value at disp_col
    cost.add("comparator", row_w)  # fwd_hit's own eq
    cost.add("mux", acc_width)  # raw_value (forwarded vs read)
    if not acc_clear:
        _indexed_select_cost(row_count, 1, row_w, cost)  # touched_c
    if elem_w == 1:
        cost.add("mux", product_w)  # add-if-set, `_weighted_gather_term`
    else:
        cost.multiplier_bit_products += weight_w * elem_w
    cost.add("adder", acc_width)  # raw_value + term
    if acc_clear:
        _acc_zeroing_cost(row_w, acc_width, cost)
    else:
        cost.add("mux", acc_width)  # new_val (touched ? sum: term)
        if row_count > 1:
            cost.add("comparator", row_w * row_count)  # touched_decode, one eq per row
        cost.add("mux", 2 * row_count)  # next_touched's two muxes

    # -- scatter_active/enable gating of the register updates ---------------------
    cost.add("mux", sw)  # visited
    cost.add("mux", 2 * ptr_w)  # entry_ptr, entry_end
    cost.add("mux", 1)  # settled
    cost.add("mux", 2)  # valid_r, valid_c
    cost.add("mux", col_idx_w)  # disp_col
    cost.add("mux", 1)  # fwd_valid

    return register_bits, memory_bits, memory_instances, encoder_depth + 2


def _event_wide_lane_width(
    memory: EventWeightMemory, row_count: int, elem_w: int,
) -> int:
    """The per-row accumulator width (`lane_w`) of `emit.py::_build_event_wide_engine`.

    For a one-bit source, the bare weight plus the destination-row guard (the
    `<< frac_bits` is applied once, on readback); otherwise the full `acc_width`."""
    acc_width = _event_acc_width(memory, row_count, elem_w)
    if elem_w != 1:
        return acc_width
    weight_w = _event_entry_weight_width(memory)
    product_w = gather_term_width(weight_w, elem_w, memory.frac_bits)
    return weight_w + (acc_width - product_w)


def _event_wide_engine_cost(
    memory: EventWeightMemory, row_count: int, elem_w: int, cost: _Cost,
) -> tuple[int, int, int, int]:
    """Mirrors `emit.py::_build_event_wide_engine` (`dispatch == "wide"`), in the same
    order; returns the same shape as `_event_engine_cost`.

    The search matches the list engine (same encoder, `ne` per live column,
    `visited`/`done`), without the dispatch pipeline, column table, entries ROM,
    accumulator RAM or forwarding. Instead there is one wide ROM (`nircast_ram_sp`,
    `row_count * weight_w` bits by `max(source_width, 1)` words, addressed by
    `col_idx`) and one `lane_w`-bit accumulator register per row (an adder plus a
    clear-while-disabled mux; the hold is the register's clock enable), read back
    through a registered `_indexed_select` over the lanes by `gather_row` (`acc_dout`).

    Both runtime indices (`col_idx`, `gather_row`) are exactly `ceil(log2(count))` bits,
    so no overflow guard is built. Nothing is shared with the rest of the core except
    the `ne(column, 0)` tests noted in `_event_engine_cost` and the constant
    `acc_touched` readback (priced in `_core_cost`). `depth` is the search cycle's
    chain: the encoder tree, then `next_visited`'s mux and its `scatter_active` gate.
    """
    sw = memory.source_width
    col_idx_w = _uwidth(max(sw - 1, 0))
    row_w = _uwidth(max(row_count - 1, 0))
    weight_w = _event_entry_weight_width(memory)
    acc_width = _event_acc_width(memory, row_count, elem_w)
    lane_w = _event_wide_lane_width(memory, row_count, elem_w)

    # visited, done, valid_c, value_c, settled, one acc{r} per row, acc_dout.
    register_bits = sw + 1 + 1 + elem_w + 1 + row_count * lane_w + acc_width
    # The wide ROM: every row's weight for one column per word.
    memory_bits = row_count * weight_w * max(sw, 1)
    memory_instances = 1

    # -- search ---------------------------------------------------------------------
    cost.add("comparator", elem_w * sum(1 for c in memory.col_nnz if c))
    encoder_depth = _event_priority_find_cost(sw, cost)
    cost.add("mux", sw)  # next_visited
    cost.add("mux", 1)  # next_done
    _indexed_select_cost(sw, elem_w, col_idx_w, cost)  # source_value at col_idx

    # -- scatter_active/enable gating of the register updates ---------------------
    cost.add("mux", sw)  # visited
    cost.add("mux", 1)  # valid_c
    cost.add("mux", 1)  # settled

    # -- the lanes: acc{r} <= enable ? acc{r} + term: 0, clock-enabled -------------
    if elem_w != 1:
        # `_weighted_gather_term`'s multiply, one per lane. Unreachable while
        # `EventWeightMemory` requires a binary source.
        cost.multiplier_bit_products += row_count * weight_w * elem_w
    cost.add("adder", row_count * lane_w)
    cost.add("mux", row_count * lane_w)

    # -- the registered readback select (`shl_const` by frac_bits is wire-only) ------
    _indexed_select_cost(row_count, lane_w, row_w, cost)

    return register_bits, memory_bits, memory_instances, encoder_depth + 2


def _event_group_lane_width(
    memories: Sequence[EventWeightMemory], row_count: int,
) -> int:
    """Lane and readback width of `emit.py::_build_event_wide_merged_engine`: the
    widest block weight plus a guard sized by the busiest destination row's total
    fan-in over the group."""
    weight_w = max(_event_entry_weight_width(m) for m in memories)
    fanin = [0] * row_count
    for memory in memories:
        for col in memory.entries:
            for dst_row, _w in col:
                fanin[dst_row] += 1
    return weight_w + max(1, max(fanin, default=1).bit_length())


def _event_wide_merged_engine_cost(
    memories: Sequence[EventWeightMemory], row_count: int, cost: _Cost,
) -> tuple[int, int, int, int]:
    """Mirrors `emit.py::_build_event_wide_merged_engine`; returns the same shape as
    `_event_wide_engine_cost`.

    Per block: a `visited` register, an eligibility `ne` per live column and a priority
    encoder. Shared: a `phase` register walking the blocks, the phase-selected `found`
    and ROM address (`pick` muxes; block ``g > 0`` adds its ROM offset), one
    concatenated ROM, one lane bank and one registered readback select. The
    `eq(phase, g)` selectors are hash-consed across the picks, `last_phase` and the
    `visited` updates, so they cost one comparator per block."""
    groups = len(memories)
    widths = [m.source_width for m in memories]
    depth = max(sum(widths), 1)
    rom_addr_w = _uwidth(depth - 1)
    phase_w = _uwidth(groups - 1)
    row_w = _uwidth(max(row_count - 1, 0))
    weight_w = max(_event_entry_weight_width(m) for m in memories)
    lane_w = _event_group_lane_width(memories, row_count)

    # visited{g}, done, valid_c, settled, phase, acc{r}, acc_dout.
    register_bits = sum(widths) + 1 + 1 + 1 + phase_w + row_count * lane_w + lane_w
    memory_bits = row_count * weight_w * depth
    memory_instances = 1

    encoder_depth = 0
    for memory in memories:
        cost.add("comparator", sum(1 for c in memory.col_nnz if c))  # one-bit `ne`
        encoder_depth = max(encoder_depth, _event_priority_find_cost(memory.source_width, cost))
        cost.add("mux", memory.source_width)  # next_visited
        cost.add("mux", memory.source_width)  # visited's scatter_active gate
    cost.add("comparator", phase_w * groups)  # eq(phase, g)
    cost.add("mux", (groups - 1) * 1)  # pick(found)
    cost.add("mux", (groups - 1) * rom_addr_w)  # pick(addr)
    cost.add("adder", (groups - 1) * rom_addr_w)  # block offsets
    cost.add("adder", phase_w)  # phase + 1
    cost.add("mux", phase_w)  # next_phase
    cost.add("mux", phase_w)  # phase's scatter_active gate
    cost.add("mux", 1)  # next_done
    cost.add("mux", 1)  # valid_c
    cost.add("mux", 1)  # settled
    cost.add("adder", row_count * lane_w)
    cost.add("mux", row_count * lane_w)
    _indexed_select_cost(row_count, lane_w, row_w, cost)  # registered readback
    return register_bits, memory_bits, memory_instances, encoder_depth + 3


def _event_list_walker_cost(
    lists: EventListPlan,
    segs: Sequence[EventListSegment],
    col_w: int,
    cost: _Cost,
    cnt_seen: set[tuple[str, int, int]],
    lookahead: bool = False,
) -> tuple[int, int, int]:
    """Mirrors `emit.py::_build_event_list_walker`; returns `(register_bits,
    lutram_bits, lutram_instances)`.

    ``cnt_seen``: the core's `ne(count, 0)` pend tests already priced; there is one per
    count input port, shared by every walker of the core reading that list.
    ``lookahead`` (`event_pipeline=deep`): price
    `_build_event_list_walker_lookahead` when `walker_uses_lookahead`."""
    count = len(segs)
    idx_w = max(event_list_count_width(s.cap) for s in segs)
    seg_w = _uwidth(count - 1)
    lookahead = lookahead and walker_uses_lookahead(segs)
    registers = idx_w + (seg_w if count > 1 else 0)
    if lookahead:
        registers += seg_w + 1 + idx_w + 1  # lnseg, lnhas, lccnt, lon0
    lutram_bits = 0
    for s in segs:
        lutram_bits += event_list_index_width(s.cap) * event_list_replica_depth(
            lists.sources[s.source], s.cap
        )
        if s.offset:
            cost.add("adder", col_w)  # entry + offset
    if lookahead:
        cost.add("mux", idx_w)  # on0 ? cnt0: lccnt
        cost.add("comparator", idx_w)  # at_end
        cost.add("mux", 1)  # found
        cost.add("mux", idx_w)  # eidx
        _indexed_select_cost(count, col_w, seg_w, cost)  # col of lnseg
        _indexed_select_cost(count, col_w, seg_w, cost)  # col of lseg
        cost.add("mux", col_w)  # col
        cost.add("comparator", (count - 1) * seg_w)  # eq(lseg, i), i >= 1
        cost.add("mux", count * idx_w)  # each replica's read index
        for i in range(1, count):
            s = segs[i]
            key = (s.source, s.slot, s.producer)
            if key not in cnt_seen:
                cnt_seen.add(key)
                cost.add("comparator", event_list_count_width(s.cap))  # ne(cnt, 0)
        for _k in range(2):  # the segment after lseg and after lnseg
            cost.add("comparator", (count - 1) * seg_w)  # lt(k, i)
            _event_priority_find_cost(count, cost)
        cost.add("adder", idx_w)  # eidx + 1
        cost.add("mux", 2 * idx_w)  # lidx's pop and active muxes
        cost.add("mux", 2 * seg_w)  # lseg's advance and active muxes
        cost.add("mux", seg_w + 1)  # lnseg, lnhas
        _indexed_select_cost(count, idx_w, seg_w, cost)  # count of lnseg
        _indexed_select_cost(count, idx_w, seg_w, cost)  # count of lseg
        cost.add("mux", idx_w)  # lccnt
        cost.add("mux", 2)  # lon0
        return registers, lutram_bits, count
    if count == 1:
        cost.add("comparator", idx_w)  # at_end = eq(idx, cnt)
        cost.add("comparator", idx_w)  # found = lt(idx, cnt)
    else:
        _indexed_select_cost(count, idx_w, seg_w, cost)  # cur_cnt
        cost.add("comparator", idx_w)  # at_end
        if any(s.live for s in segs):
            _indexed_select_cost(count, 1, seg_w, cost)  # fin of the current segment
        for i in range(1, count):
            s = segs[i]
            key = (s.source, s.slot, s.producer)
            if key not in cnt_seen:
                cnt_seen.add(key)
                cost.add("comparator", event_list_count_width(s.cap))  # ne(cnt, 0)
            cost.add("comparator", seg_w)  # lt(seg, i)
        _event_priority_find_cost(count, cost)
        cost.add("mux", seg_w)  # eseg
        cost.add("mux", 1)  # has
        cost.add("mux", idx_w)  # eidx
        _indexed_select_cost(count, idx_w, seg_w, cost)  # ecnt
        cost.add("comparator", idx_w)  # lt(eidx, ecnt)
        _indexed_select_cost(count, col_w, seg_w, cost)  # col
        cost.add("mux", 2 * seg_w)  # lseg's pop and active muxes
    cost.add("adder", idx_w)  # eidx + 1
    cost.add("mux", 2 * idx_w)  # lidx's pop and active muxes
    return registers, lutram_bits, count


def _event_wide_list_engine_cost(
    lists: EventListPlan,
    memories: Sequence[EventWeightMemory],
    segs: Sequence[EventListSegment],
    row_count: int,
    merged: bool,
    cost: _Cost,
    cnt_seen: set[tuple[str, int, int]],
    pipeline: bool = False,
    deep: bool = False,
) -> tuple[int, int, int, int, int, int]:
    """Mirrors `emit.py::_build_event_wide_list_engine`: a lone wide block or merged
    group whose search is replaced by the list walker.

    Returns `(register_bits, memory_bits, memory_instances, depth, lutram_bits,
    lutram_instances)`. ``pipeline`` (`event_pipeline=on`): `xdone` plus one registered
    ROM address per lane (plus `valid_p` with one lane); the exported `done` becomes
    `mux(enable, xdone, 0)`. ``deep`` (`event_pipeline=deep`): lookahead walkers, the
    accumulators' local enable register `en_r` and the second settle `settled2`."""
    weight_w = max(_event_entry_weight_width(m) for m in memories)
    depth = max(sum(m.source_width for m in memories), 1)
    rom_addr_w = _uwidth(depth - 1)
    row_w = _uwidth(max(row_count - 1, 0))
    lane_w = _event_group_lane_width(memories, row_count)
    acc_width = (
        lane_w if merged
        else _event_acc_width(memories[0], row_count, 1)
    )
    # Two parity lanes use two walkers over a dual-read ROM with one extra all-zero
    # word that an idle lane reads.
    lane_segs = [[x for x in segs if x.lane == lane] for lane in (0, 1)]
    dual = bool(lane_segs[0]) and bool(lane_segs[1])
    walker_regs = lut_bits = lut_insts = 0
    rom_addr_w = _uwidth(depth - 1 + dual)
    for group in (lane_segs if dual else [list(segs)]):
        w_regs, w_bits, w_insts = _event_list_walker_cost(
            lists, group, rom_addr_w, cost, cnt_seen, lookahead=deep
        )
        walker_regs += w_regs
        lut_bits += w_bits
        lut_insts += w_insts
    # done, valid_c (not with two lanes), settled, acc{r}, acc_dout.
    registers = (2 if dual else 3) + row_count * lane_w + acc_width + walker_regs
    memory_bits = row_count * weight_w * (depth + dual)
    if pipeline:
        registers += 1 + (2 * rom_addr_w if dual else rom_addr_w + 1)
        cost.add("mux", 1)  # done <= enable ? xdone: 0
    if deep:
        registers += 2  # en_r, settled2
        cost.add("mux", 1)  # settled2
    cost.add("mux", 1)  # next_done
    cost.add("mux", 1)  # settled
    if dual:
        cost.add("mux", 2 * rom_addr_w)  # an idle lane reads the zero word
        cost.add("adder", 2 * row_count * lane_w)
        cost.add("mux", row_count * lane_w)
    else:
        cost.add("mux", 1)  # valid_c
        cost.add("adder", row_count * lane_w)
        cost.add("mux", row_count * lane_w)
    _indexed_select_cost(row_count, lane_w, row_w, cost)  # registered readback
    return registers, memory_bits, 1, 3, lut_bits, lut_insts


def _event_list_engine_cost(
    lists: EventListPlan,
    memory: EventWeightMemory,
    segs: Sequence[EventListSegment],
    row_count: int,
    cost: _Cost,
    cnt_seen: set[tuple[str, int, int]],
    acc_clear: bool = False,
) -> tuple[int, int, int, int, int, int]:
    """Mirrors `emit.py::_build_event_scatter_list_engine`: `_event_engine_cost`
    without the search (`visited`, eligibility tests, encoder, `disp_col`, `value_c`,
    per-column value select, add-if-set mux), plus the list walker. Same return shape
    as `_event_wide_list_engine_cost`."""
    sw = memory.source_width
    col_idx_w = _uwidth(max(sw - 1, 0))
    row_w = _uwidth(max(row_count - 1, 0))
    weight_w = _event_entry_weight_width(memory)
    entry_word_w = row_w + weight_w
    ptr_w = _uwidth(memory.nnz)
    entry_depth = max(memory.nnz, 1)
    col_nnz = memory.col_nnz
    count_w = _uwidth(max(col_nnz, default=0))
    col_word_w = ptr_w + count_w
    acc_width = _event_acc_width(memory, row_count, 1)

    walker_regs, lut_bits, lut_insts = _event_list_walker_cost(
        lists, segs, col_idx_w, cost, cnt_seen
    )
    # entry_ptr, entry_end, done, valid_r, valid_c, dst_row_c, weight_c, touched,
    # fwd_valid, fwd_data, settled.
    registers = (
        2 * ptr_w + 1 + 1 + 1 + row_w + weight_w + (0 if acc_clear else row_count)
        + 1 + acc_width + 1 + walker_regs
    )
    memory_bits = entry_word_w * entry_depth + acc_width * row_count

    cost.add("comparator", ptr_w)  # lt(entry_ptr, entry_end), shared
    _indexed_select_cost(max(sw, 1), col_word_w, col_idx_w, cost)  # col_word
    cost.add("adder", ptr_w)  # entry_ptr + 1
    cost.add("mux", 2 * ptr_w)  # next_entry_ptr
    cost.add("adder", ptr_w)  # base + count
    cost.add("mux", ptr_w)  # next_entry_end
    cost.add("mux", 1)  # next_done
    cost.add("mux", row_w)  # acc raddr
    cost.add("comparator", row_w)  # fwd_hit
    cost.add("mux", acc_width)  # raw_value
    if not acc_clear:
        _indexed_select_cost(row_count, 1, row_w, cost)  # touched_c
    cost.add("adder", acc_width)  # raw_value + term
    if acc_clear:
        _acc_zeroing_cost(row_w, acc_width, cost)
    else:
        cost.add("mux", acc_width)  # new_val
        if row_count > 1:
            cost.add("comparator", row_w * row_count)  # touched_decode
        cost.add("mux", 2 * row_count)  # next_touched
    cost.add("mux", 2 * ptr_w)  # entry_ptr, entry_end gating
    cost.add("mux", 1)  # settled
    cost.add("mux", 2)  # valid_r, valid_c
    cost.add("mux", 1)  # fwd_valid
    return registers, memory_bits, 2, 3, lut_bits, lut_insts


def _search_append_register_cost(n: int, bank_w: int, cost: _Cost) -> int:
    """Mirrors `emit.py::_register_search_append` (`event_pipeline=deep`) for one
    shared search over `n` columns: `we_r`, `waddr_r`, `din_r`, `count_r`, `fin_r`
    (register bits returned) and the step-start clears of the last two."""
    index_w = event_list_index_width(n)
    cnt_w = event_list_count_width(n)
    cost.add("mux", cnt_w + 1)
    return 1 + (index_w + bank_w) + index_w + cnt_w + 1


def _event_list_state_cost(lists: EventListPlan, cost: _Cost) -> int:
    """Mirrors `emit.py::_build_event_list_state` (`net_top`): every list source's bank
    ring and counts, and each input boundary's shared search. Returns register bits."""
    registers = 0

    def advance(banks: int, bank_w: int) -> None:  # the write bank's wrap-around
        cost.add("adder", bank_w)
        if banks != 1 << bank_w:
            cost.add("comparator", bank_w)
            cost.add("mux", bank_w)

    for src in lists.sources.values():
        bank_w = src.bank_w
        banks = src.banks
        if src.boundary and src.lanes > 1:
            # One search per parity lane (`_build_event_list_boundary_lanes`).
            for lane in range(src.lanes):
                n_l = (src.n - lane + src.lanes - 1) // src.lanes
                cnt_w = event_list_count_width(n_l)
                registers += 1 + n_l + cnt_w  # done, visited, count
                _event_priority_find_cost(n_l, cost)
                cost.add("mux", n_l)  # visited
                cost.add("mux", cnt_w)  # count
                cost.add("adder", cnt_w)
                if lists.deep:
                    registers += _search_append_register_cost(n_l, bank_w, cost)
                registers += src.max_slot * cnt_w  # the lane's committed counts
            registers += src.max_slot * bank_w  # the shared bank ring
            if banks > 1:
                registers += bank_w
                advance(banks, bank_w)
            continue
        if src.boundary:
            n = src.n
            cnt_w = event_list_count_width(n)
            registers += 1 + n + cnt_w  # done, visited, count
            _event_priority_find_cost(n, cost)
            cost.add("mux", n)  # visited
            cost.add("mux", cnt_w)  # count
            cost.add("adder", cnt_w)
            if lists.deep:
                registers += _search_append_register_cost(n, bank_w, cost)
            if banks > 1:
                registers += bank_w
                advance(banks, bank_w)
            registers += src.max_slot * (bank_w + cnt_w)
            continue
        registers += bank_w + (src.max_slot + 1) * bank_w
        advance(banks, bank_w)
        for _core_id, _start, n_p, _lane in src.lane_producers:
            cnt_w = event_list_count_width(n_p)
            registers += cnt_w + (src.max_slot + 1) * cnt_w
            cost.add("mux", cnt_w)
            cost.add("adder", cnt_w)
    return registers


def _core_wired_ports_cost(
    core: CorePlan,
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    referenced: Mapping[str, int],
    counts: Mapping[str, int],
    row_width: int,
    history_realization: Mapping[str, str],
    port_total_width: Mapping[str, int],
    cost: _Cost,
    primed: set[tuple[str, int]],
    bank_reads: list[tuple[str, int, tuple[int, int] | None]] | None,
    streaming: bool = False,
    event_frac_bits: Mapping[str, int] | None = None,
) -> dict[str, tuple[int, int]]:
    """Mirrors `wired_total` in `emit.py::_build_core_module`, plus the `_add_grow` that
    adds the registered `port_total` (the weight-memory sum, already settled) into the
    same port.

    Returns `(width, depth)` per port: `width` feeds `_body_cost`'s `gathered`, and
    `depth` is the port's commit-cycle combinational depth for `_ast_depth`'s
    `input_extra`. Computed together so they cannot drift apart.
    """
    result: dict[str, tuple[int, int]] = {}
    event_frac_bits = event_frac_bits or {}
    all_ports = sorted(set(core.wired_fan_in) | set(core.weight_memory))
    for port in all_ports:
        rows = core.wired_fan_in.get(port, ())
        group_count = len(rows[0].groups) if rows else 0
        if group_count == 0:
            wired_w, wired_depth = 1, 0
        else:
            term_widths: list[int] = []
            for g in range(group_count):
                source = rows[0].groups[g].terms[0].source
                index_values = [fan_in.groups[g].terms[0].index for fan_in in rows]
                idx_width = _uwidth(max(index_values))
                src_n = counts[source]
                total_source_n = (referenced[source] + 1) * src_n
                src_width = hist_widths[source]
                select_width = _uwidth(total_source_n - 1)
                _indexed_select_cost(
                    core.n, idx_width, row_width, cost,
                    primed=primed,
                    key=(
                        "gather_row_next"
                        if streaming
                        and history_realization.get(source, "shift-register") == "memory"
                        else "gather_row"
                    ),
                )
                # A memory-realized source builds no mux tree here (`_read_source`'s
                # "memory" branch is two plain ports); its cost is priced by
                # `_resolve_bank_source_cost` in `estimate_resources`, mirroring
                # `emit.py::_build_top_module`.
                if history_realization.get(source, "shift-register") != "memory":
                    _indexed_select_cost(total_source_n, src_width, select_width, cost)
                elif bank_reads is not None:
                    # The index is `runtime_index_wide`, `select_width` bits, matching
                    # `_read_source`'s port sizing. Wired reads have compile-time
                    # indices, so no column hull.
                    bank_reads.append((source, select_width, None))
                if src_width == 1 and event_frac_bits.get(source, 0):
                    # `emit.py`'s event-tap branch: the reconstructed `1 << frac_bits`
                    # plus a guard bit.
                    w = event_frac_bits[source] + 2
                    cost.add("mux", w)  # mux(bit, 1 << frac_bits, 0)
                else:
                    w = src_width if hist_signed[source] else src_width + 1
                term_widths.append(w)
            wired_w = _linear_sum_cost(term_widths, cost)
            wired_depth = max(group_count - 1, 0)
        if port in port_total_width:
            wired_w = max(wired_w, port_total_width[port]) + 1
            cost.add("adder", wired_w)
            wired_depth += 1
        result[port] = (wired_w, wired_depth)
    return result


def _core_cost(
    core: CorePlan,
    referenced: Mapping[str, int],
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    event_frac_bits: Mapping[str, int],
    counts: Mapping[str, int],
    config_frac_bits: int,
    cost: _Cost,
    history_realization: Mapping[str, str] = _NO_HISTORY_REALIZATION,
    bank_reads: list[tuple[str, int, tuple[int, int] | None]] | None = None,
    lists: EventListPlan | None = None,
) -> tuple[int, int, int, int]:
    """Mirrors `emit.py::_build_core_module` for one time-multiplexed core.

    Returns `(register_bits, memory_bits, memory_instances, critical_path_levels)`.
    Register bits are flip-flops only; a RAM's registered read port belongs to the
    memory. Memory counts are one `nircast_ram_sp`/`nircast_ram_sdp` per weight,
    parameter and state memory the core instantiates. `critical_path_levels` is the
    core's worst single-cycle combinational depth (see the module docstring).
    """
    # Every `_indexed_select` indexed by this core's `gather_row` shares one overflow
    # guard in the RTL, whatever bus it selects from. `primed` records the
    # `(key, count)` guards already priced; it is per core because each core has its
    # own `gather_row` register.
    primed: set[tuple[str, int]] = set()

    schedule = [
        (port, memory)
        for port in sorted(core.weight_memory)
        for memory in core.weight_memory[port]
        if not (isinstance(memory, CSRWeightMemory) and memory.nnz == 0)
        # A block contributes no schedule step only when it has no entries, which for
        # CSR is `nnz == 0` and never happens for a dense `WeightMemory`; this matches
        # `emit.py::_gather_schedule`. An `EventWeightMemory` step is the one-cycle
        # readback of its engine's settled accumulator (`widths=(1,)*core.n`); the
        # engine itself is priced once per block below.
    ]

    # `emit.py::_build_core_module`'s `streaming` (one row per cycle).
    streaming = core_is_event_streaming(core)
    # Conv output-channel lanes: `_conv_lane_core_cost` prices the slot sequencer,
    # address generator, feeder and lane datapath; the generic step pricing is skipped.
    lane = conv_lane_shape(core)
    # Merged wide groups, by memory object (`schedule` carries no index).
    merge_leaders: dict[int, list[EventWeightMemory]] = {}
    merge_followers: set[int] = set()
    for group_port, port_groups in event_wide_merge_groups(core).items():
        for group in port_groups:
            members = [core.weight_memory[group_port][i] for i in group]
            assert all(isinstance(m, EventWeightMemory) for m in members)
            merge_leaders[id(members[0])] = members  # type: ignore[assignment]
            merge_followers.update(id(m) for m in members[1:])

    def step_widths(memory: object) -> tuple[int, ...]:
        """`_gather_schedule`'s per-row issue-cycle widths for one step."""
        if isinstance(memory, CSRWeightMemory):
            return memory.row_nnz
        if isinstance(memory, EventWeightMemory):
            return (1,) * core.n
        if isinstance(memory, ConvWeightMemory):
            return (memory.kernel_size,) * core.n
        assert isinstance(memory, WeightMemory)
        return (memory.source_width,) * core.n
    # Per-row gather cycles, the independent counterpart of
    # `emit.py::_gather_schedule`'s `row_gather_cycles` (checked by
    # `tests/test_verilog_resources.py`). A conv step issues `kernel_size` taps per row,
    # not `source_width`. The settle cycle is added once per row when the last step is
    # pipelined (see `structure._memory_row_cycles`).
    tail_pipelined = bool(schedule) and memory_is_pipelined(schedule[-1][1])
    row_gather_cycles = (
        [
            sum(
                step_widths(memory)[r]
                + (
                    PIPELINED_GATHER_LATENCY if memory_is_pipelined(memory)
                    else UNPIPELINED_GATHER_LATENCY
                )
                for _port, memory in schedule
            )
            + (1 if tail_pipelined else 0)
            for r in range(core.n)
        ] if schedule else [0] * core.n
    )
    row_gather_window = [max(g, 1) + 1 for g in row_gather_cycles]
    gather_window = max(row_gather_window)
    row_width = _uwidth(core.n - 1)
    cycle_width = _uwidth(gather_window - 1)
    if lane is not None:
        cycle_width = _uwidth(lane.window - 1)
    frac_bits = 0 if is_native_integer(core.ast) else config_frac_bits

    # Every unsigned `"mux"`-form `_row_lookup` is an `_indexed_select` over constants
    # indexed by `gather_row`, a pure function of its values, so two lookups with the
    # same values (different tags) hash-cons to one node set. This is common: an
    # unpipelined one-cycle step (every event readback) has
    # `finalize_at == start_plus_lat`, and the step after an event step starts on that
    # step's `window_end`. `"const"` is free and every `"rom"` is its own instance
    # (`mem_name` carries the tag), so only `"mux"` lookups are deduplicated, by
    # `(values, signed)`.
    priced_lookups: set[tuple[tuple[int, ...], bool]] = set()

    def lookup(values: Sequence[int], *, signed: bool = False) -> tuple[int, int, int]:
        """`_row_lookup_cost`, deduplicated; returns `(registers, mem_bits, insts)`."""
        lookup_key = (tuple(values), signed)
        if _row_lookup_kind(values) == "mux":
            if lookup_key in priced_lookups:
                return 0, 0, 0
            priced_lookups.add(lookup_key)
        _, rb, m_bits, m_inst = _row_lookup_cost(
            list(values), row_width, cost, primed=primed, signed=signed,
            row_advance_priced=True, prefetch=streaming,
        )
        return rb, m_bits, m_inst
    # Same as `emit.py::_build_core_module`: size `out_{i}`/`core_output` from
    # `hist_widths[core.population]`, not from `output_widths`.
    own_width = hist_widths[core.population]
    pipeline_depth = core_pipeline_depth(core)

    register_bits = 0
    memory_bits = 0
    memory_instances = 0

    # -- the per-core reset sequence: init_done, init_addr ---------------------------
    register_bits += 1 + row_width
    cost.add("comparator", row_width)  # init_addr_at_max
    cost.add("adder", row_width)  # next_init_addr's inner add
    cost.add("mux", row_width)  # next_init_addr's outer mux

    # -- the gather sequencer: gather_done, gather_row, gather_cycle -----------------
    if lane is not None:
        pass  # `_conv_lane_core_cost`, below
    elif streaming:
        # gather_done, gather_row and gather_primed; no gather_cycle or its
        # per-cycle arithmetic.
        register_bits += 1 + row_width + 1
        cost.add("comparator", row_width)  # at_last_gather_row
        cost.add("adder", row_width)  # gather_row + 1
        cost.add("mux", row_width)  # next_gather_row's inner mux
        cost.add("mux", row_width)  # next_gather_row's outer mux
        cost.add("mux", 1)  # next_gather_done
    else:
        register_bits += 1 + row_width + cycle_width
    # `last_gather_cycle`'s per-row values (`w - 1` for each row window) equal the last
    # step's `window_end` when that step is unpipelined, so the two hash-cons to one
    # node set; when it is pipelined they differ by the settle cycle. `emit.py` always
    # builds the `last_gather_cycle` tree. Both cases go through `priced_lookups`: this
    # tree is priced unless an identical one is already counted, and registered so a
    # matching "mux" `window_end` lookup below is free. Above 64 rows `window_end` is a
    # ROM and never shares. With an empty schedule the window is uniform, so the tree
    # is a free `const`.
    last_values = tuple(w - 1 for w in row_gather_window)
    if not streaming and lane is None:
        if len(set(last_values)) > 1 and (last_values, False) not in priced_lookups:
            priced_lookups.add((last_values, False))
            _indexed_select_cost(core.n, cycle_width, row_width, cost, primed=primed)
        cost.add("comparator", cycle_width)  # at_last_gather_cycle
        cost.add("comparator", row_width)  # at_last_gather_row
        cost.add("adder", cycle_width)  # gather_cycle + 1
        cost.add("mux", cycle_width)  # next_gather_cycle's inner mux
        cost.add("mux", cycle_width)  # next_gather_cycle's outer mux
        cost.add("adder", row_width)  # gather_row + 1
        cost.add("mux", row_width)  # next_gather_row's inner mux
        cost.add("mux", row_width)  # next_gather_row's outer mux
        cost.add("comparator", cycle_width)  # at_gather_start
        # `next_gather_done = mux(enable, or(gather_done, finished_gather_pass), 0)`:
        # the 1-bit mux is priced; the and/or glue is not a tracked op kind.
        cost.add("mux", 1)

    # -- the pipeline sequencer: row-tag/valid shift register -----------------
    # One `row_tag_s*` (row_width bits) and one `valid_s*` (1 bit) register per
    # pipeline stage, plus `pipe_done`. This sequencer is independent of the gather
    # sequencer. The row-tag shifts are register-to-register and free; each `valid_s*`
    # update is a `mux(pipe_active, ..., 0)`.
    register_bits += 1 + pipeline_depth * (row_width + 1)
    cost.add("mux", pipeline_depth)  # each valid_s* stage's mux, 1 bit
    cost.add("comparator", row_width)  # finished_pipeline_pass's eq
    cost.add("mux", 1)  # next_pipe_done's mux

    # -- weight memory: address generation (mul + sub + add, or for CSR-scan a
    # per-row cumulative-offset lookup + sub + add) + one nircast_ram_sp per block ----
    # `starts_list[i]` mirrors `emit.py::_gather_schedule`'s per-row `starts` for
    # `schedule[i]`, threaded in the same sorted-port, filtered order.
    starts_list: list[tuple[int, ...]] = []
    t = [0] * core.n
    for _port, memory in schedule:
        widths = step_widths(memory)
        starts_list.append(tuple(t))
        # Same drain as `_gather_schedule` (no `+1`).
        drain = (
            PIPELINED_GATHER_LATENCY if memory_is_pipelined(memory)
            else UNPIPELINED_GATHER_LATENCY
        )
        t = [t[r] + widths[r] + drain for r in range(core.n)]

    event_depths: list[int] = []
    wide_touched_priced = False
    # The engines that walk event lists, by `(core id, port, index)`.
    index_of = {
        id(m): (port, i)
        for port, port_memories in core.weight_memory.items()
        for i, m in enumerate(port_memories)
    }
    cnt_seen: set[tuple[str, int, int]] = set()
    for (_port, memory), starts in zip(
        [] if lane is not None else schedule, starts_list, strict=lane is None
    ):
        list_segs = (
            lists.walkers.get((core.id, *index_of[id(memory)]))
            if lists is not None and isinstance(memory, EventWeightMemory) else None
        )
        if list_segs is not None:
            assert lists is not None and isinstance(memory, EventWeightMemory)
            wide = memory.dispatch == "wide"
            if id(memory) in merge_leaders:
                members = merge_leaders[id(memory)]
                rb, m_bits, m_inst, engine_depth, l_bits, l_inst = (
                    _event_wide_list_engine_cost(
                        lists, members, list_segs, core.n, True, cost, cnt_seen, lists.pipeline, lists.deep,
                    )
                )
                acc_w = _event_group_lane_width(members, core.n)
            elif wide:
                rb, m_bits, m_inst, engine_depth, l_bits, l_inst = (
                    _event_wide_list_engine_cost(
                        lists, [memory], list_segs, core.n, False, cost, cnt_seen, lists.pipeline, lists.deep,
                    )
                )
                acc_w = _event_acc_width(memory, core.n, 1)
            else:
                rb, m_bits, m_inst, engine_depth, l_bits, l_inst = (
                    _event_list_engine_cost(
                        lists, memory, list_segs, core.n, cost, cnt_seen,
                        acc_clear=streaming,
                    )
                )
                acc_w = _event_acc_width(memory, core.n, 1)
            event_depths.append(engine_depth)
            register_bits += rb
            memory_bits += m_bits
            memory_instances += m_inst
            cost.lutram_bits += l_bits
            cost.lutram_instances += l_inst
            if wide or not streaming:
                if not (wide and wide_touched_priced):
                    _indexed_select_cost(core.n, 1, row_width, cost)  # touched_here
                wide_touched_priced = wide_touched_priced or wide
                cost.add("mux", acc_w)
            continue
        if isinstance(memory, EventWeightMemory):
            # The block's scatter engine (`_build_event_scatter_engine`), then the
            # readback this step issues: `touched[gather_row] ? acc_dout : 0`. No
            # `starts` lookup is built for an event step.
            elem_w = hist_widths[memory.source]
            wide = memory.dispatch == "wide"
            if id(memory) in merge_followers:
                continue  # The group leader's engine carries the whole sum
            if id(memory) in merge_leaders:
                assert elem_w == 1
                rb, m_bits, m_inst, engine_depth = _event_wide_merged_engine_cost(
                    merge_leaders[id(memory)], core.n, cost
                )
                acc_w = _event_group_lane_width(
                    merge_leaders[id(memory)], core.n
                )
            else:
                engine_cost = _event_wide_engine_cost if wide else _event_engine_cost
                rb, m_bits, m_inst, engine_depth = (
                    engine_cost(memory, core.n, elem_w, cost)
                    if wide else
                    engine_cost(
                        memory, core.n, elem_w, cost, acc_clear=streaming
                    )
                )
                acc_w = _event_acc_width(memory, core.n, elem_w)
            event_depths.append(engine_depth)
            register_bits += rb
            memory_bits += m_bits
            memory_instances += m_inst
            # A wide engine's `acc_touched` is the constant all-ones `core.n`-bit
            # word, so `touched_here` (a mux tree over its bits; the `Builder` does
            # not fold constants) is the same node set for every wide block in the
            # core and is priced once. A list engine's `touched` is its own register.
            if wide or not streaming:  # a streaming list engine has no `touched`
                if not (wide and wide_touched_priced):
                    _indexed_select_cost(core.n, 1, row_width, cost)  # touched_here
                wide_touched_priced = wide_touched_priced or wide
                cost.add("mux", acc_w)
            continue
        rb, rom_bits, rom_insts = lookup(starts)
        register_bits += rb
        memory_bits += rom_bits
        memory_instances += rom_insts
        if isinstance(memory, CSRWeightMemory):
            weight_w = _csr_weight_width(memory)
            idx_w = _csr_index_width(memory)
            depth = memory.nnz
            addr_width = _uwidth(depth - 1)
            memory_bits += (weight_w + idx_w) * depth
            memory_instances += 1
            row_base = [sum(memory.row_nnz[:r]) for r in range(core.n)]
            rb, rom_bits, rom_insts = lookup(row_base)
            register_bits += rb
            memory_bits += rom_bits
            memory_instances += rom_insts
            cost.add("adder", addr_width)  # col_issue = cycle_ext - start_ext
            cost.add("adder", addr_width)  # addr = base_ext + col_issue
        elif isinstance(memory, ConvWeightMemory):
            # Mirrors `emit.py::_build_conv_bare_address` plus the kernel-ROM
            # instantiation after it; there is no address ROM.
            source_w, kernel_w, odometer_bits = _conv_bare_address_cost(
                memory, row_width, cycle_width, cost, primed=primed,
            )
            register_bits += _conv_bare_address_registers(
                memory, source_w, odometer_bits, pipelined=memory_is_pipelined(memory)
            )
            if memory.kernel:
                weight_w = _conv_kernel_width(memory)
                depth = len(memory.kernel)
                rom_addr_w = _uwidth(max(depth - 1, 0))
                cost.add("mux", rom_addr_w)  # safe_addr's mux (valid)
                memory_bits += weight_w * depth
                memory_instances += 1
                cost.add("mux", weight_w)  # weight_value's mux (valid)
            else:
                # A bare pool block has no kernel ROM: an implicit gain of 1 on every
                # in-bounds tap, a mux on a constant. 2 bits, not 1, because a 1-bit
                # `1` sign-extends to `-1` in the signed multiply.
                weight_w = 2
                cost.add("mux", 2)  # weight_value = mux(valid, 1, 0)
            _ = source_w, kernel_w  # sized for the caller's downstream use only
        else:
            depth = core.n * memory.source_width
            addr_width = _uwidth(depth - 1)
            w = _weight_memory_width(memory)
            memory_bits += w * depth
            memory_instances += 1
            cost.multiplier_bit_products += addr_width * addr_width  # row*sw
            cost.add("adder", addr_width)  # col_issue = cycle_ext - start_ext
            cost.add("adder", addr_width)  # addr = product + col_issue

    # -- parameter memory: one nircast_ram_sp instance per varying-parameter name ------
    param_widths = _param_widths(core, frac_bits)
    for name in core.param_memory:
        memory_bits += param_widths[name] * core.n
        memory_instances += 1
        # The address is `gather_row` directly, so no arithmetic.

    # -- state memory: one nircast_ram_sdp instance per state name ---------------------
    # Two muxes: the read address `gather_addr = mux(initializing, init_addr,
    # gather_row)` and the write address `waddr_value = mux(initializing, init_addr,
    # committed_row)` differ because a row's read and write land on different cycles.
    if core.state_widths:
        cost.add("mux", row_width)  # gather_addr
        cost.add("mux", row_width)  # waddr_value
    # `emit.py`'s `Builder` hash-conses the init select: two states with the same
    # width and the same per-row init constants (e.g. all-zero init tuples for
    # both `v` and `a`) share one mux tree, so price each once.
    init_selects: set[tuple[int, tuple[int, ...]]] = set()
    for name in sorted(core.state_widths):
        width = wl(core.state_widths[name])
        memory_bits += width * core.n
        memory_instances += 1
        init_value = core.init[name]
        init_key = (
            (width, tuple(int(v) % (1 << width) for v in init_value))
            if isinstance(init_value, tuple) else None
        )
        if init_key is not None and init_key not in init_selects:
            init_selects.add(init_key)
            _indexed_select_cost(
                core.n, width, row_width, cost, primed=primed, key="init_addr",
            )

    # -- the gather engine: one weight-memory read per cycle -------------------------
    block_acc_width = 1
    for _port, memory in schedule:
        elem_w = hist_widths[memory.source]
        if isinstance(memory, EventWeightMemory):
            # The engine's accumulator already holds the finished sum; `block_acc`
            # only needs to be wide enough to add it once.
            if id(memory) in merge_followers:
                continue
            block_acc_width = max(
                block_acc_width,
                _event_group_lane_width(merge_leaders[id(memory)], core.n)
                if id(memory) in merge_leaders
                else _event_acc_width(memory, core.n, elem_w),
            )
            continue
        if isinstance(memory, CSRWeightMemory):
            weight_w = _csr_weight_width(memory)
            guard = max(1, max(memory.row_nnz, default=1).bit_length())
        elif isinstance(memory, ConvWeightMemory):
            weight_w = _conv_bare_weight_width(memory)
            # Every row sums exactly `kernel_size` terms.
            guard = max(1, memory.kernel_size.bit_length())
        else:
            weight_w = _weight_memory_width(memory)
            guard = max(1, memory.source_width.bit_length())
        term_w = gather_term_width(
            weight_w, elem_w, event_frac_bits.get(memory.source, 0)
        )
        block_acc_width = max(block_acc_width, term_w + guard)
    for _port, memory in schedule:
        block_acc_width = bias_fit_width(
            block_acc_width, memory.bias, memory.frac_bits
        )
    has_schedule = bool(schedule) and not streaming and lane is None
    if has_schedule:
        register_bits += block_acc_width

    # `emit.py` declares one `port_total` per port with any memory, counting every
    # block including an empty CSR block that gets no schedule step, so this walks
    # `core.weight_memory`, not `schedule`.
    port_total_width: dict[str, int] = {}
    for port, port_memories in core.weight_memory.items():
        if not port_memories:
            continue
        port_total_width[port] = (
            block_acc_width + max(1, len(port_memories).bit_length()) + 4
        )
        if not streaming and lane is None:
            register_bits += port_total_width[port]

    if lane is not None:
        ((_lane_port, (lane_memory,)),) = [
            (port, ms) for port, ms in core.weight_memory.items() if ms
        ]
        assert isinstance(lane_memory, ConvWeightMemory)
        rb, m_bits, m_inst = _conv_lane_core_cost(
            core, lane, lane_memory, row_width=row_width,
            slot_width=_uwidth(lane.slots - 1), cycle_width=cycle_width,
            acc_width=block_acc_width, hist_widths=hist_widths,
            hist_signed=hist_signed, event_frac_bits=event_frac_bits,
            referenced=referenced, counts=counts, history_realization=history_realization,
            bank_reads=bank_reads, cost=cost,         )
        register_bits += rb
        memory_bits += m_bits
        memory_instances += m_inst
    any_bias = any(memory.bias is not None for _port, memory in schedule)
    streamed_ports: set[str] = set()
    for (port, memory), starts in zip(
        [] if lane is not None else schedule, starts_list, strict=lane is None
    ):
        if streaming:
            # `emit.py`'s streaming finalize: shift (free), bias add, and a
            # combinational sum of the port's blocks. A merged-group follower has no
            # value, only its bias, which then is not added to anything.
            follower = id(memory) in merge_followers
            if follower and memory.bias is None:
                continue
            if memory.bias is not None:
                rb, rom_bits, rom_insts = lookup(
                    [int(v) for v in memory.bias], signed=True
                )
                register_bits += rb
                memory_bits += rom_bits
                memory_instances += rom_insts
                if not follower:
                    cost.add("adder", block_acc_width)  # shifted + bias_value
            if port in streamed_ports:
                cost.add("adder", port_total_width[port])  # port sum
            streamed_ports.add(port)
            continue
        elem_w = hist_widths[memory.source]
        pipelined = memory_is_pipelined(memory)
        latency = (
            PIPELINED_GATHER_LATENCY if pipelined else UNPIPELINED_GATHER_LATENCY
        )
        is_event = isinstance(memory, EventWeightMemory)
        if is_event:
            # No source read and no product: the step adds the touched-muxed
            # accumulator readback (`memory_dout`, priced above) once.
            is_indexed = False
            w = _event_acc_width(memory, core.n, elem_w)
            widths = step_widths(memory)
        elif isinstance(memory, CSRWeightMemory):
            is_indexed = True
            w = _csr_weight_width(memory)
            widths = memory.row_nnz
            if history_realization.get(memory.source, "shift-register") == "memory":
                # The weight is delayed one cycle to meet the bank read (the index
                # leaves the ROM a stage before the weight).
                register_bits += w
        elif isinstance(memory, ConvWeightMemory):
            # Like CSR-scan, a conv tap's source index is per-row data
            # (`entries[row]`), not derived from the cycle.
            is_indexed = True
            w = _conv_bare_weight_width(memory)
            widths = (memory.kernel_size,) * core.n
        else:
            is_indexed = False
            w = _weight_memory_width(memory)
            widths = (memory.source_width,) * core.n

        # Per-row lookups (`start_plus_lat`, `window_end`, `finalize_at`): a mux tree
        # only when the values vary by row, else a free `const`. `latency` is 3 for a
        # pipelined step and 1 otherwise. A pipelined step finalizes at `window_end`
        # and builds no separate lookup; an unpipelined one has its own
        # `window_end - 1` lookup. All go through `lookup` (deduplicated): an
        # unpipelined one-cycle step's `finalize_at` equals its `start_plus_lat`, so
        # `finalizing` and `at_step_start` are the same `eq` node too, unless the
        # lookup is a ROM with two `_held` registers.
        start_plus_lat_values = [s + latency for s in starts]
        window_end_values = [starts[r] + widths[r] + latency for r in range(core.n)]
        lookup_sets = [start_plus_lat_values, window_end_values]
        finalize_shares_start = False
        if not pipelined:
            finalize_values = [starts[r] + widths[r] for r in range(core.n)]
            lookup_sets.append(finalize_values)
            finalize_shares_start = (
                finalize_values == start_plus_lat_values
                and _row_lookup_kind(finalize_values) != "rom"
            )
        for values in lookup_sets:
            rb, rom_bits, rom_insts = lookup(values)
            register_bits += rb
            memory_bits += rom_bits
            memory_instances += rom_insts
        if pipelined and isinstance(memory, CSRWeightMemory) and 0 in widths:
            # An empty row must not re-add the previous step's block_acc (`ne` of
            # window_end and start_plus_lat, then a mux over the accumulator).
            cost.add("comparator", cycle_width)
            cost.add("mux", block_acc_width)

        cost.add("comparator", cycle_width)  # accumulating's "ge"
        cost.add("comparator", cycle_width)  # accumulating's "lt"
        if pipelined:
            # `col_base_c` re-bases `col_wide` one cycle before `start_plus_lat_c`
            # to pair with the multiply ahead of the product register.
            cost.add("adder", cycle_width)  # col_base_c = start_plus_lat_c - 1
        cost.add("adder", cycle_width)  # col_wide = gather_cycle - col_base_c
        # A memory-realized source builds no mux tree on the reader's side; its cost
        # is in `_resolve_bank_source_cost` at the top level.
        if is_event:
            pass  # no source-bus read
        elif history_realization.get(memory.source, "shift-register") != "memory":
            if is_indexed:
                # The column index is read from the memory (CSR, conv/pool, fused
                # pool taps), not derived from `col_wide`, so the select spans every
                # referenced-depth copy of the source (`total_source_n`).
                total_source_n = (
                    (referenced[memory.source] + 1) * counts[memory.source]
                )
                select_width = _uwidth(max(total_source_n - 1, 0))
                _indexed_select_cost(total_source_n, elem_w, select_width, cost)
            else:
                col_width = _uwidth(memory.source_width - 1)
                _indexed_select_cost(memory.source_width, elem_w, col_width, cost)
        elif bank_reads is not None:
            if is_indexed:
                total_source_n = (
                    (referenced[memory.source] + 1) * counts[memory.source]
                )
                # Touched-column hull, the same `entries` scan as
                # `emit.py::_build_core_module`. `ConvWeightMemory` has no `entries`,
                # so its hull is `None` (full range).
                col_hull = None
                if isinstance(memory, CSRWeightMemory):
                    cols = [
                        idx % counts[memory.source]
                        for row in memory.entries for idx, _weight in row
                    ]
                    if cols:
                        col_hull = (min(cols), max(cols))
                bank_reads.append(
                    (memory.source, _uwidth(max(total_source_n - 1, 0)), col_hull)
                )
            else:
                # `memory_col = col_wide + 1`: the bank address must lead `col_wide`
                # by one cycle, like the weight ROM's `base + gather_cycle` address.
                # The shift-register branch reuses `col_wide`, and the indexed branch
                # reuses `source_addr` via `entry_index_early`, so neither pays this.
                cost.add("adder", cycle_width)
                bank_reads.append(
                    (memory.source, _uwidth(memory.source_width - 1), None)
                )
        source_frac_bits = event_frac_bits.get(memory.source, 0)
        product_w = gather_term_width(w, elem_w, source_frac_bits)
        if is_event:
            pass  # the readback is added as-is, no weight term
        elif elem_w == 1:
            # Add-if-set: `emit.py::_weighted_gather_term`'s mux against a free
            # `weight << frac_bits`, no multiply.
            cost.add("mux", product_w)
        else:
            cost.multiplier_bit_products += w * elem_w  # weight * source
        if pipelined:
            # The registered DSP product (`_delay1(..., product, product_w)`),
            # whether the term is a multiply or an add-if-set mux.
            register_bits += product_w
        # `block_acc` is shared serially by every step in the core's schedule, so
        # each step's first accumulating cycle starts from 0 (`at_step_start`'s
        # comparator, `acc_base`'s mux) rather than continuing the previous step's
        # sum. Both gates are unconditional in the RTL.
        cost.add("comparator", cycle_width)  # at_step_start
        cost.add("mux", block_acc_width)  # acc_base's mux
        cost.add("adder", block_acc_width)  # this_step_next = acc_base + product
        cost.add("mux", block_acc_width)  # next_block_acc's mux
        # `AvgPool2d`'s round-to-nearest-ties-away division: accumulate, divide,
        # frac_bits shift, then bias, the same order as `interp.py::_gather_conv` and
        # `emit.py`. Costed by `_body_cost` on the cached
        # `pool_div.py::avg_pool_div_ast`.
        if isinstance(memory, ConvWeightMemory) and memory.average:
            div_ast = avg_pool_div_ast(memory.kernel_area)
            _body_cost(div_ast, {}, {"sum": block_acc_width}, 0, cost)
        # `finalizing = eq(gather_cycle, finalize_at)` is built identically at two call
        # sites (the finalize value and the port-total accumulate), so it hash-conses
        # to one gate per step, and to none when it equals `at_step_start`
        # (`finalize_shares_start`).
        if not finalize_shares_start:
            cost.add("comparator", cycle_width)  # finalizing
        if memory.bias is not None:
            # Looked up at the bias's natural signed width (ROM above 64 rows); the
            # free `_extend` to `block_acc_width` follows.
            bias_values = [int(v) for v in memory.bias]
            rb, rom_bits, rom_insts = lookup(bias_values, signed=True)
            register_bits += rb
            memory_bits += rom_bits
            memory_instances += rom_insts
            cost.add("adder", block_acc_width)  # finalized = shifted + bias_value
        cost.add("adder", port_total_width[port])  # summed
        cost.add("mux", port_total_width[port])  # next_port_total's mux

    if has_schedule:
        # Once per core: `next_block_acc`'s reset wrap
        # (`mux(at_gather_start, 0, next_block_acc)`) and, per port with a
        # weight-memory contribution, `port_total`'s reset wrap.
        cost.add("mux", block_acc_width)
        for port in port_total_width:
            cost.add("mux", port_total_width[port])

    # -- the wired (identity) contribution, per port, then into the primitive body --
    ports = _core_wired_ports_cost(
        core, hist_widths, hist_signed, referenced, counts, row_width,
        history_realization, port_total_width, cost, primed, bank_reads,
        streaming=streaming, event_frac_bits=event_frac_bits,
    )
    gathered = {port: width for port, (width, _depth) in ports.items()}
    port_depth = {port: depth for port, (_width, depth) in ports.items()}

    computed = _body_cost(
        core.ast, core.state_widths, gathered, frac_bits, cost, params=param_widths,
    )
    _state_clip_cost(core.ast, core.state_clip, computed, cost)
    register_bits += _pipeline_register_cost(core.ast, computed)

    # -- the state-memory write-data mux: din = mux(initializing, init, final) ------
    # One per state name at the state's declared width. `_build_core_module` builds
    # it for every state, since `initializing` (the reset walk) differs from
    # `commit_now`.
    for name in core.state_widths:
        cost.add("mux", wl(core.state_widths[name]))

    # -- per-neuron output/probe capture: `core.n` registers each, each selected by a
    # `row_match = eq(committed_row, const(i))` comparator (`emit.py`'s per-`i` loop).
    # The `i = core.n - 1` match is the same node as `finished_pipeline_pass`'s
    # `eq(committed_row, const(core.n - 1))`, so only `core.n - 1` comparators are new.
    #
    # A memory-realized population drops `out_i`/`core_output` (replaced by the
    # scalar `commit_row`/`commit_value`/`commit_we` wires), but the per-row
    # `row_match`/`enable` loop still runs for probes, so only the `out_i` register
    # bits go away. A banked spiking population with no probe builds no per-row
    # decode at all (`emit.py`'s `row_rows`).
    no_row_decode = (
        history_realization.get(core.population, "shift-register") == "memory"
        and core.is_event and not core.probed
    )
    if not no_row_decode:
        cost.add("comparator", row_width * max(core.n - 1, 0))
    if history_realization.get(core.population, "shift-register") != "memory":
        register_bits += core.n * own_width
    # An output-port probe reads `emit.py`'s `out_id`/`out_w`, the full un-narrowed
    # value, not `own_width`; the two differ for an event population.
    full_output_width = wl(next(iter(core.output_widths.values())))
    if own_width == 1:
        # `_build_core_module`'s `captured_out` (the `ne(out_id, 0)` test) feeding
        # `out_{i}`.
        cost.add("comparator", full_output_width)
    probed_other = core.probed - set(core.state_widths)
    for name in probed_other:
        if name == "fired":
            if core.ast.fired is None:
                continue
            register_bits += core.n * 1
        else:
            register_bits += core.n * full_output_width

    # -- the output-only pre-pass (`needs_output_first_split` in
    # `emit.py::_build_core_module`): its sequencer (`output_done`, `output_row`,
    # `output_cycle`), the shared read-row mux, the `output_dependencies` subset of the
    # body evaluated off the raw state reads (`_build_ast_subset`, distinct nodes from
    # the pipelined body, which reads stage registers), and the per-row capture select.
    if core_needs_output_first_split(core):
        register_bits += 1 + row_width + 1
        cost.add("comparator", 1)  # at_last_output_cycle
        # at_last_output_row, plus one `eq(output_row, i)` per row; the `i = n - 1`
        # one is the same hash-consed node as at_last_output_row.
        cost.add("comparator", row_width * (1 if no_row_decode else core.n))
        cost.add("adder", 1)  # output_cycle + 1
        cost.add("mux", 2)  # next_output_cycle's inner and outer mux
        cost.add("adder", row_width)  # output_row + 1
        cost.add("mux", 2 * row_width)  # next_output_row's inner and outer mux
        cost.add("mux", 1)  # next_output_done
        cost.add("mux", row_width)  # active_row = mux(output_done, row, output_row)
        _body_cost(
            core.ast, core.state_widths, {}, frac_bits, cost, params=param_widths,
            only=set(output_dependencies(core.ast)),
        )
        if own_width == 1:
            cost.add("comparator", full_output_width)  # pre_captured_out's `ne`
        # The per-row `value = mux(pre_enable, pre_captured_out, captured_out)` is
        # built for every row, memory-realized or not (dead in the memory case),
        # except by a banked spiking population with no probe (`no_row_decode`).
        if not no_row_decode:
            cost.add("mux", core.n * own_width)
        if history_realization.get(core.population, "shift-register") == "memory":
            cost.add("mux", row_width)  # commit_row
            cost.add("mux", own_width)  # commit_value

    # -- critical_path_levels (see the module docstring) -------------------------------
    # The pipeline spreads the primitive body over registered stages of one AST node
    # each, so the body adds nothing beyond depth 1. The single-cycle chains left are
    # the gather engine's accumulate/finalize (`finalize_depth`) and the first stage's
    # capture cycle: the wired fan-in select chain feeding `gathered[port]`
    # (`port_depth`, from `_ast_depth`'s `input_extra`).
    commit_depth = max(port_depth.values(), default=0)
    # An averaging `ConvWeightMemory`'s division composes combinationally into the
    # finalize cycle (no extra cycle, see `structure._memory_row_cycles`), so its
    # depth counts here. `max` over `schedule`, since blocks never finalize together.
    avg_pool_extra_depth = max(
        (
            _ast_depth(avg_pool_div_ast(memory.kernel_area))
            for _port, memory in schedule
            if isinstance(memory, ConvWeightMemory) and memory.average
        ),
        default=0,
    )
    finalize_depth = (
        2 + (1 if any_bias else 0) + 1 + avg_pool_extra_depth
    ) if has_schedule or lane is not None else 0
    # An event block's search cycle (encoder tree, then `next_entry_end`) is a
    # separate single-cycle chain.
    critical_path_levels = max(finalize_depth, commit_depth, *event_depths, 1)

    return register_bits, memory_bits, memory_instances, critical_path_levels


def _boundary_cost(
    boundary: BoundaryPlan,
    referenced: Mapping[str, int],
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    event_frac_bits: Mapping[str, int],
    counts: Mapping[str, int],
    row_wired_widths: Sequence[int],
    cost: _Cost,
    history_realization: Mapping[str, str] = _NO_HISTORY_REALIZATION,
    bank_reads: list[tuple[str, int, tuple[int, int] | None]] | None = None,
) -> tuple[int, int, int, int]:
    """Mirrors `emit.py::_build_boundary_gather_engine`, the gather engine of a
    matrix-fed cores-mode output boundary.

    A subset of `_core_cost`'s weight-memory section (no init or pipeline sequencer,
    no state or parameter memory, no primitive body), handling dense-scan, CSR-scan
    and conv blocks. Returns `(register_bits, memory_bits, memory_instances,
    critical_path_levels_contribution)`; the gather part is zero for a boundary with no
    `weight_memory` (purely combinational, wired only).

    When the boundary realization (`history_realization[boundary.name]`, see
    `structure.boundary_realization_by_name`) is `"memory"`, `register_bits` also
    includes the registered, addressed output read port: one `out_data` register and
    one `_indexed_select_cost` tree at the final per-row width. That width is the max of
    `row_wired_widths`, grown by `_add_grow`'s guard bit against `port_total_width` when
    there is a matrix contribution, as in `emit.py`'s `out_w`.
    """
    n = boundary.n
    is_memory = history_realization.get(boundary.name) == "memory"
    wired_out_w = max(row_wired_widths, default=1)
    row_width = _uwidth(n - 1)
    memories = boundary.weight_memory or ()
    schedule = [
        memory for memory in memories
        if not (isinstance(memory, CSRWeightMemory) and memory.nnz == 0)
        if not isinstance(memory, EventWeightMemory)
        # `EventWeightMemory` is skipped: `emit.py` refuses an event-driven block
        # feeding a boundary (`_refuse_unbuilt_event_driven_rtl`).
    ]
    if not memories:
        if not is_memory:
            return 0, 0, 0, 0
        _indexed_select_cost(n, wired_out_w, row_width, cost)
        return wired_out_w, 0, 0, 0
    # As in `_core_cost`, but this boundary's `gather_row` is its own register, so
    # `primed` is scoped to this call.
    primed: set[tuple[str, int]] = set()
    # Once-per-row settle cycle, as in `_core_cost`.
    tail_pipelined = bool(schedule) and memory_is_pipelined(schedule[-1])
    row_gather_cycles = (
        [
            sum(
                (
                    memory.row_nnz[r] if isinstance(memory, CSRWeightMemory)
                    else memory.kernel_size if isinstance(memory, ConvWeightMemory)
                    else memory.source_width
                )
                + (
                    PIPELINED_GATHER_LATENCY if memory_is_pipelined(memory)
                    else UNPIPELINED_GATHER_LATENCY
                )
                for memory in schedule
            )
            + (1 if tail_pipelined else 0)
            for r in range(n)
        ] if schedule else [0] * n
    )
    row_gather_window = [max(g, 1) + 1 for g in row_gather_cycles]
    gather_window = max(row_gather_window)
    row_width = _uwidth(n - 1)
    cycle_width = _uwidth(gather_window - 1)

    register_bits = 0
    memory_bits = 0
    memory_instances = 0

    # -- the gather sequencer: gather_done, gather_row, gather_cycle (no init or
    # pipeline sequencer) ------------------------------------------------------------
    register_bits += 1 + row_width + cycle_width
    # As in `_core_cost`: with an unpipelined tail, `last_gather_cycle` equals the
    # last step's `window_end` and is costed there; with a pipelined tail they differ
    # and it is priced here.
    if tail_pipelined and len(set(row_gather_cycles)) > 1:
        _indexed_select_cost(n, cycle_width, row_width, cost, primed=primed)
    cost.add("comparator", cycle_width)  # at_last_gather_cycle
    cost.add("comparator", row_width)  # at_last_gather_row
    cost.add("adder", cycle_width)
    cost.add("mux", cycle_width)
    cost.add("mux", cycle_width)
    cost.add("adder", row_width)
    cost.add("mux", row_width)
    cost.add("mux", row_width)
    cost.add("comparator", cycle_width)  # at_gather_start
    cost.add("mux", 1)  # next_gather_done

    starts_list: list[tuple[int, ...]] = []
    t = [0] * n
    for memory in schedule:
        widths = (
            memory.row_nnz if isinstance(memory, CSRWeightMemory)
            else (memory.kernel_size,) * n
            if isinstance(memory, ConvWeightMemory)
            else (memory.source_width,) * n
        )
        starts_list.append(tuple(t))
        # Same drain as `_gather_schedule` (no `+1`).
        drain = (
            PIPELINED_GATHER_LATENCY if memory_is_pipelined(memory)
            else UNPIPELINED_GATHER_LATENCY
        )
        t = [t[r] + widths[r] + drain for r in range(n)]

    for memory, starts in zip(schedule, starts_list, strict=True):
        _, rb, rom_bits, rom_insts = _row_lookup_cost(
            list(starts), row_width, cost, primed=primed
        )
        register_bits += rb
        memory_bits += rom_bits
        memory_instances += rom_insts
        if isinstance(memory, CSRWeightMemory):
            weight_w = _csr_weight_width(memory)
            idx_w = _csr_index_width(memory)
            depth = memory.nnz
            addr_width = _uwidth(depth - 1)
            memory_bits += (weight_w + idx_w) * depth
            memory_instances += 1
            row_base = [sum(memory.row_nnz[:r]) for r in range(n)]
            _, rb, rom_bits, rom_insts = _row_lookup_cost(
                row_base, row_width, cost, primed=primed
            )
            register_bits += rb
            memory_bits += rom_bits
            memory_instances += rom_insts
            cost.add("adder", addr_width)
            cost.add("adder", addr_width)
        elif isinstance(memory, ConvWeightMemory):
            # Mirrors `_core_cost`'s bare `ConvWeightMemory` branch.
            source_w, kernel_w, odometer_bits = _conv_bare_address_cost(
                memory, row_width, cycle_width, cost, primed=primed,
            )
            register_bits += _conv_bare_address_registers(
                memory, source_w, odometer_bits, pipelined=memory_is_pipelined(memory)
            )
            if memory.kernel:
                weight_w = _conv_kernel_width(memory)
                depth = len(memory.kernel)
                rom_addr_w = _uwidth(max(depth - 1, 0))
                cost.add("mux", rom_addr_w)  # safe_addr's mux (valid)
                memory_bits += weight_w * depth
                memory_instances += 1
                cost.add("mux", weight_w)  # weight_value's mux (valid)
            else:
                # A bare pool block: implicit gain 1, a 2-bit constant mux (see
                # `_core_cost`).
                weight_w = 2
                cost.add("mux", 2)  # weight_value = mux(valid, 1, 0)
            _ = source_w, kernel_w  # sized for the caller's downstream use only
        else:
            depth = n * memory.source_width
            addr_width = _uwidth(depth - 1)
            w = _weight_memory_width(memory)
            memory_bits += w * depth
            memory_instances += 1
            cost.multiplier_bit_products += addr_width * addr_width
            cost.add("adder", addr_width)
            cost.add("adder", addr_width)

    block_acc_width = 1
    for memory in schedule:
        elem_w = hist_widths[memory.source]
        if isinstance(memory, CSRWeightMemory):
            weight_w = _csr_weight_width(memory)
            guard = max(1, max(memory.row_nnz, default=1).bit_length())
        elif isinstance(memory, ConvWeightMemory):
            weight_w = _conv_bare_weight_width(memory)
            guard = max(1, memory.kernel_size.bit_length())
        else:
            weight_w = _weight_memory_width(memory)
            guard = max(1, memory.source_width.bit_length())
        term_w = gather_term_width(
            weight_w, elem_w, event_frac_bits.get(memory.source, 0)
        )
        block_acc_width = max(block_acc_width, term_w + guard)
    for memory in schedule:
        block_acc_width = bias_fit_width(
            block_acc_width, memory.bias, memory.frac_bits
        )
    if schedule:
        register_bits += block_acc_width

    port_total_width = (
        block_acc_width + max(1, len(schedule).bit_length()) + 4 if schedule else 1
    )
    if schedule:
        register_bits += port_total_width

    any_bias = any(memory.bias is not None for memory in schedule)
    for memory, starts in zip(schedule, starts_list, strict=True):
        elem_w = hist_widths[memory.source]
        pipelined = memory_is_pipelined(memory)
        latency = (
            PIPELINED_GATHER_LATENCY if pipelined else UNPIPELINED_GATHER_LATENCY
        )
        if isinstance(memory, CSRWeightMemory):
            is_indexed = True
            w = _csr_weight_width(memory)
            widths = memory.row_nnz
            if history_realization.get(memory.source, "shift-register") == "memory":
                register_bits += w  # see `_core_cost`: the weight meets the bank read
        elif isinstance(memory, ConvWeightMemory):
            is_indexed = True
            w = _conv_bare_weight_width(memory)
            widths = (memory.kernel_size,) * n
        else:
            is_indexed = False
            w = _weight_memory_width(memory)
            widths = (memory.source_width,) * n

        # Same latency and finalize lookups as `_core_cost`.
        start_plus_lat_values = [s + latency for s in starts]
        window_end_values = [starts[r] + widths[r] + latency for r in range(n)]
        lookup_sets = [start_plus_lat_values, window_end_values]
        if not pipelined:
            lookup_sets.append([starts[r] + widths[r] for r in range(n)])
        for values in lookup_sets:
            _, rb, rom_bits, rom_insts = _row_lookup_cost(
                values, row_width, cost, primed=primed
            )
            register_bits += rb
            memory_bits += rom_bits
            memory_instances += rom_insts
        if pipelined and isinstance(memory, CSRWeightMemory) and 0 in widths:
            # An empty row must not re-add the previous step's block_acc (`ne` of
            # window_end and start_plus_lat, then a mux over the accumulator).
            cost.add("comparator", cycle_width)
            cost.add("mux", block_acc_width)

        cost.add("comparator", cycle_width)
        cost.add("comparator", cycle_width)
        if pipelined:
            # Same `col_base_c` subtract as `_core_cost`.
            cost.add("adder", cycle_width)  # col_base_c = start_plus_lat_c - 1
        cost.add("adder", cycle_width)  # col_wide = gather_cycle - col_base_c
        # A memory-realized source builds no mux tree here; its cost is at the top
        # level.
        if history_realization.get(memory.source, "shift-register") != "memory":
            if is_indexed:
                total_source_n = (
                    (referenced[memory.source] + 1) * counts[memory.source]
                )
                select_width = _uwidth(max(total_source_n - 1, 0))
                _indexed_select_cost(total_source_n, elem_w, select_width, cost)
            else:
                col_width = _uwidth(memory.source_width - 1)
                _indexed_select_cost(memory.source_width, elem_w, col_width, cost)
        elif bank_reads is not None:
            if is_indexed:
                total_source_n = (
                    (referenced[memory.source] + 1) * counts[memory.source]
                )
                # Touched-column hull, as in `_core_cost` (CSR only).
                col_hull = None
                if isinstance(memory, CSRWeightMemory):
                    cols = [
                        idx % counts[memory.source]
                        for row in memory.entries for idx, _weight in row
                    ]
                    if cols:
                        col_hull = (min(cols), max(cols))
                bank_reads.append(
                    (memory.source, _uwidth(max(total_source_n - 1, 0)), col_hull)
                )
            else:
                # The `col_wide + 1` bank-address lead, as in `_core_cost`.
                cost.add("adder", cycle_width)
                bank_reads.append(
                    (memory.source, _uwidth(memory.source_width - 1), None)
                )
        source_frac_bits = event_frac_bits.get(memory.source, 0)
        product_w = gather_term_width(w, elem_w, source_frac_bits)
        if elem_w == 1:
            # Add-if-set (`_weighted_gather_term`'s mux), as in `_core_cost`.
            cost.add("mux", product_w)
        else:
            cost.multiplier_bit_products += w * elem_w
        if pipelined:
            # The registered DSP product, as in `_core_cost`.
            register_bits += product_w
        # Each step starts its accumulation from 0, as in `_core_cost`.
        cost.add("comparator", cycle_width)  # at_step_start
        cost.add("mux", block_acc_width)  # acc_base's mux
        cost.add("adder", block_acc_width)  # this_step_next = acc_base + product
        cost.add("mux", block_acc_width)
        if isinstance(memory, ConvWeightMemory) and memory.average:
            # The average's divide, as in `_core_cost`.
            div_ast = avg_pool_div_ast(memory.kernel_area)
            _body_cost(div_ast, {}, {"sum": block_acc_width}, 0, cost)
        cost.add("comparator", cycle_width)  # finalizing
        if memory.bias is not None:
            # Bias looked up at its natural width, as in `_core_cost`.
            bias_values = [int(v) for v in memory.bias]
            _, rb, rom_bits, rom_insts = _row_lookup_cost(
                bias_values, row_width, cost,
                primed=primed, key="gather_row", signed=True,
            )
            register_bits += rb
            memory_bits += rom_bits
            memory_instances += rom_insts
            cost.add("adder", block_acc_width)
        cost.add("adder", port_total_width)
        cost.add("mux", port_total_width)

    if schedule:
        cost.add("mux", block_acc_width)
        cost.add("mux", port_total_width)

    # -- per-row capture: one `{prefix}_r{i}` register per row, each selected by a
    # `row_match = eq(gather_row, const(i))` comparator, plus one `_add_grow` per row
    # folding in that row's wired contribution (`row_wired_widths`, from
    # `estimate_resources`'s `_fan_in_cost` of `boundary.fan_in`), as in `emit.py`'s
    # `elements`. The `i = n - 1` match is the same node as `at_last_gather_row`.
    register_bits += n * port_total_width
    cost.add("comparator", row_width * max(n - 1, 0))  # every row_match but the last
    cost.add("mux", port_total_width * n)  # each capture register's mux
    for wired_w in row_wired_widths:
        cost.add("adder", max(wired_w, port_total_width) + 1)

    # Same `avg_pool_extra_depth` as `_core_cost`.
    avg_pool_extra_depth = max(
        (
            _ast_depth(avg_pool_div_ast(memory.kernel_area))
            for memory in schedule
            if isinstance(memory, ConvWeightMemory) and memory.average
        ),
        default=0,
    )
    finalize_depth = (
        2 + (1 if any_bias else 0) + 1 + avg_pool_extra_depth
    ) if schedule else 0
    if is_memory:
        # `emit.py`'s `elements` grow every row against `port_total_width` by one
        # guard bit whenever `boundary.weight_memory` is non-empty, regardless of
        # `schedule`.
        out_w = max(wired_out_w, port_total_width) + 1
        register_bits += out_w
        _indexed_select_cost(n, out_w, row_width, cost)
    return register_bits, memory_bits, memory_instances, finalize_depth


def _pool_core_cost(
    pool: PoolPlan,
    referenced: Mapping[str, int],
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    event_frac_bits: Mapping[str, int],
    counts: Mapping[str, int],
    cost: _Cost,
    history_realization: Mapping[str, str] = _NO_HISTORY_REALIZATION,
    bank_reads: list[tuple[str, int, tuple[int, int] | None]] | None = None,
) -> tuple[int, int, int, int]:
    """Mirrors `emit.py::_build_pool_core_module`.

    A subset of `_core_cost` and `_boundary_cost`: no init sequencer and no
    `port_total` register. A promoted pool's gather is always one bare
    `ConvWeightMemory`, so the combinational `finalized` value goes straight into each
    row's `out_{i}`. Returns `(register_bits, memory_bits, memory_instances,
    critical_path_levels_contribution)`; memory is always 0, since a bare pool block
    has no kernel ROM.
    """
    assert pool.weight_memory is not None and len(pool.weight_memory) == 1
    memory = pool.weight_memory[0]
    assert isinstance(memory, ConvWeightMemory) and not memory.kernel

    kernel_size = memory.kernel_size
    row_gather_window = kernel_size + 1
    row_width = _uwidth(max(pool.n - 1, 0))
    cycle_width = _uwidth(row_gather_window - 1)
    elem_w = hist_widths[memory.source]
    src_n = counts[memory.source]
    depth_max = referenced[memory.source]

    register_bits = 1 + row_width + cycle_width  # gather_done, gather_row, gather_cycle
    primed: set[tuple[str, int]] = set()

    # -- the gather sequencer, as in `_boundary_cost`. With one memory every row's
    # `starts`/`window_end`/`finalize_at` is the same, so they are free constants
    # (`emit.py` uses `b.const(...)`) ------------------------------------------------
    cost.add("comparator", cycle_width)  # at_last_gather_cycle
    cost.add("comparator", row_width)  # at_last_gather_row
    cost.add("adder", cycle_width)  # gather_cycle + 1
    cost.add("mux", cycle_width)  # next_gather_cycle's inner mux
    cost.add("mux", cycle_width)  # next_gather_cycle's outer mux
    cost.add("adder", row_width)  # gather_row + 1
    cost.add("mux", row_width)  # next_gather_row's inner mux
    cost.add("mux", row_width)  # next_gather_row's outer mux
    cost.add("comparator", cycle_width)  # at_gather_start
    cost.add("mux", 1)  # next_gather_done

    # -- the arithmetic address generator --------------------------------------
    source_w, _kernel_w, odometer_bits = _conv_bare_address_cost(
        memory, row_width, cycle_width, cost, primed=primed,
    )
    register_bits += _conv_bare_address_registers(memory, source_w, odometer_bits)
    # Implicit gain 1: a 2-bit constant mux (a 1-bit `1` would sign-extend to `-1`).
    weight_w = 2
    cost.add("mux", 2)  # weight_value = mux(valid_d, 2'sd1, 2'sd0)

    # -- the accumulate step: one memory, one step, no `port_total`. `accumulating`
    # is `and(ge, lt)` (2 comparators). Unlike `_core_cost`/`_boundary_cost`, there is
    # no unused `col_wide` subtract, since `_build_pool_core_module` does not build
    # one --------------------------------------------------------------------------
    total_source_n = (depth_max + 1) * src_n
    select_width = _uwidth(max(total_source_n - 1, 0))
    # A memory-realized source is priced at the top level, as in `_core_cost`.
    if history_realization.get(memory.source, "shift-register") != "memory":
        _indexed_select_cost(total_source_n, elem_w, select_width, cost)
    elif bank_reads is not None:
        bank_reads.append((memory.source, select_width, None))
    frac_bits = event_frac_bits.get(memory.source, 0)
    if elem_w == 1:
        cost.add("mux", gather_term_width(weight_w, elem_w, frac_bits))
    else:
        cost.multiplier_bit_products += weight_w * elem_w
    guard = max(1, kernel_size.bit_length())
    product_w = gather_term_width(weight_w, elem_w, frac_bits)
    block_acc_width = product_w + guard
    register_bits += block_acc_width

    cost.add("comparator", cycle_width)  # accumulating's ge
    cost.add("comparator", cycle_width)  # accumulating's lt
    cost.add("comparator", cycle_width)  # at_step_start
    cost.add("mux", block_acc_width)  # acc_base's mux
    cost.add("adder", block_acc_width)  # this_step_next = acc_base + product_wide
    cost.add("mux", block_acc_width)  # next_block_acc's accumulating mux
    cost.add("mux", block_acc_width)  # next_block_acc's at_gather_start mux

    if memory.average:
        div_ast = avg_pool_div_ast(memory.kernel_area)
        _body_cost(div_ast, {}, {"sum": block_acc_width}, 0, cost)
    # A bare pool block has `frac_bits == 0` and no bias, so no shift or bias add.

    # -- output capture: `pool.n` registers of `own_width` bits. The `i == pool.n - 1`
    # row_match is `at_last_gather_row`'s node, so `pool.n - 1` comparators are new.
    # As in `_core_cost`, the enable-gated write costs no separate mux.
    own_width = hist_widths[pool.population]
    # A memory-realized pool builds none of this (it uses the
    # `commit_row`/`commit_value`/`commit_we` wires).
    if history_realization.get(pool.population, "shift-register") != "memory":
        cost.add("comparator", row_width * max(pool.n - 1, 0))
        register_bits += pool.n * own_width

    avg_pool_extra_depth = (
        _ast_depth(avg_pool_div_ast(memory.kernel_area)) if memory.average else 0
    )
    finalize_depth = 2 + avg_pool_extra_depth
    return register_bits, 0, 0, finalize_depth


def _resolve_bank_source_cost(
    source_n: int,
    index_width: int,
    elem_w: int,
    ring_depth: int,
    producers: Sequence[tuple[str, int, int]],
    cost: _Cost,
    write_side_primed: set[tuple[str, str, int, int]] | None = None,
    waddr_mul_primed: set[tuple[str, int]] | None = None,
    source: str = "",
    slot_add_primed: set[tuple[str, int, int]] | None = None,
    col_hull: tuple[int, int] | None = None,
    delay_offset: int = 0,
    pow2_stride: bool = False,
    index_is_column: bool = False,
) -> tuple[int, int, int]:
    """Mirrors `emit.py::_resolve_bank_source`: one reader's banked-read resolution
    (one call per (reader, source, call-site tag), as `_build_top_module`'s
    `_wire_bank_reads` iterates).

    Returns `(memory_bits, memory_instances, register_bits)`; the registers are one
    flip-flop per kept producer (`owns_q`, the select delayed to match the replica RAM's
    registered `dout`). Logic is priced through `cost`.

    Three node sets are shared through hash-consing, deduplicated by the `*_primed`
    sets (`None` prices every call independently, correct only for a single reader and
    producer):

    - `write_side_primed`: a producer's `waddr` (`waddr_mul` plus `commit_row`)
      depends only on the shared `slot` register and the producer's `commit_row`, so
      it is built once per (source, producer, effective window), not per reader.
    - `waddr_mul_primed`: `waddr_mul` (`slot * n`) depends only on `n`, so producers
      of one source with the same effective `n` (e.g. an even `--cores` split) share
      it, keyed `(source, eff_n)`.
    - `slot_add_primed`: `slot_wide + offset` depends only on `slot` and
      `ring_depth - 1`, so every reader of the source shares it.

    ``col_hull``: this reader's `(lo, hi)` column bound, intersected with each
    producer's `[start, start + n)` as in `emit.py`; a producer with no overlap is
    dropped. The effective window then varies per reader, so the shared keys use
    `eff_start`/`eff_n`. With `None`, `eff_start`/`eff_n` equal `start`/`n`.

    ``pow2_stride`` (a banked spiking population): the write and read addresses are
    concatenations (`{slot, row}`, `{phys_slot, local}`), wire only, with no `slot * n`
    multiplies or address adds, and each slot holds ``2**local_w`` words.
    """
    total = 1 << index_width
    # An overlap reader with a nonzero slot offset stores `d + offset + 1` and
    # subtracts it from `slot + ring_depth` (`emit.py::_resolve_bank_source`).
    bias = delay_offset + 1 if delay_offset else 0
    col_w = _uwidth(max(source_n - 1, 0))
    if pow2_stride and index_is_column:
        # The constant `bias` and the index itself (wire only).
        delay_w = _uwidth(max(bias, 0))
    else:
        delay_w = _uwidth(max((total - 1) // source_n + bias, 0))
        # delay_id, col_id
        _indexed_select_cost(total, delay_w, index_width, cost)
        _indexed_select_cost(total, col_w, index_width, cost)

    # phys_slot = (slot + (ring_depth - 1) - delay_id) mod ring_depth
    if delay_offset:
        wide_w = max(1, (2 * ring_depth).bit_length(), delay_w)
        slot_key = (source, wide_w, ring_depth)
    else:
        wide_w = max(1, (2 * ring_depth - 1).bit_length())
        slot_key = (source, wide_w, ring_depth - 1)
    if slot_add_primed is None or slot_key not in slot_add_primed:
        cost.add("adder", wide_w)  # slot_wide + offset
        if slot_add_primed is not None:
            slot_add_primed.add(slot_key)
    # With a constant delay (`index_is_column`) the whole `phys_slot` chain depends
    # on `slot` and constants only, so every reader of the source with the same
    # offset hash-conses it to one node (`slot_add_primed`, a second key shape).
    phys_key = ("phys", source, wide_w, bias)
    if not (
        pow2_stride and index_is_column and slot_add_primed is not None
        and phys_key in slot_add_primed  # type: ignore[comparison-overlap]
    ):
        cost.add("adder", wide_w)  # ... - delay_wide
        cost.add("comparator", wide_w)  # needs_sub
        cost.add("adder", wide_w)  # raw - ring_depth
        cost.add("mux", wide_w)  # phys_wide
        if pow2_stride and index_is_column and slot_add_primed is not None:
            slot_add_primed.add(phys_key)  # type: ignore[arg-type]
    ring_w = _uwidth(ring_depth - 1)

    col_wide_w = _uwidth(source_n)

    memory_bits = 0
    memory_instances = 0
    kept_producers = 0
    # `raddr_mul` (`phys_slot * n`) depends only on this reader's `phys_slot` and a
    # producer's `n`, so producers with the same `n` share it within one call. The
    # following `raddr` add includes the producer-specific `local_addr` and is never
    # shared.
    raddr_mul_primed: set[int] = set()
    for producer_id, start, n in producers:
        # This reader's touched range within the producer, as in
        # `emit.py::_resolve_bank_source`. A producer with no overlap is never
        # addressed, so it costs nothing.
        if col_hull is not None:
            eff_start = max(start, col_hull[0])
            eff_end = min(start + n, col_hull[1] + 1)
            if eff_start >= eff_end:
                continue
        else:
            eff_start, eff_end = start, start + n
        eff_n = eff_end - eff_start
        row_offset = eff_start - start
        bank_addr_w = _uwidth(ring_depth * eff_n - 1)
        eff_local_w = _uwidth(max(eff_n - 1, 0))

        cost.add("adder", col_wide_w)  # local_raw = col_ext - start_c
        # Extends and bit-selects are wires; only the shift-and-add tree and the
        # final adds cost anything (`emit.py`'s `_const_mul` + `op("add", ...)`).
        # `slot` is `ring_w` bits wide, and the `+ 1` is `_const_mul`'s zero-extension
        # guard so an all-ones unsigned counter is not read as negative. Keyed on
        # `eff_n`, since readers with different hulls multiply by different constants.
        if pow2_stride:
            pass  # `{slot, row}`: no multiply
        elif waddr_mul_primed is None or (source, eff_n) not in waddr_mul_primed:
            _const_mul_cost(ring_w + 1, eff_n, cost)  # waddr_mul (from `slot`)
            if waddr_mul_primed is not None:
                waddr_mul_primed.add((source, eff_n))
        # `commit_row` walks the producer's full `[0, n)` range every timestep, so a
        # commit outside this reader's `[row_offset, row_offset + eff_n)` window is
        # masked (`effective_we` in `emit.py::_resolve_bank_source`): one subtract
        # when the low end moved plus one comparator per checked bound. The ANDs
        # combining them are not priced, as with every boolean combination of
        # comparator outputs here. Shared only across readers with the same
        # `(eff_start, eff_n)`.
        write_key = (source, producer_id, eff_start, eff_n)
        if write_side_primed is None or write_key not in write_side_primed:
            local_w = _uwidth(max(n - 1, 0))
            need_lo_check = row_offset > 0
            need_hi_check = row_offset + eff_n < n
            if need_lo_check:
                cost.add("adder", local_w)  # write_row_raw = commit_row - offset_c
                cost.add("comparator", local_w)  # in_range's "ge"
            if need_hi_check:
                cost.add("comparator", local_w)  # in_range's "lt"
            if not pow2_stride:
                cost.add("adder", bank_addr_w)  # waddr
            if write_side_primed is not None:
                write_side_primed.add(write_key)
        if not pow2_stride:
            if eff_n not in raddr_mul_primed:
                _const_mul_cost(ring_w + 1, eff_n, cost)  # raddr_mul (`phys_slot`)
                raddr_mul_primed.add(eff_n)
            cost.add("adder", bank_addr_w)  # raddr

        memory_bits += elem_w * ring_depth * (
            1 << eff_local_w if pow2_stride else eff_n
        )
        memory_instances += 1
        kept_producers += 1

        cost.add("comparator", col_wide_w)  # owns' "ge"
        cost.add("comparator", col_wide_w)  # owns' "lt"

    # The final P-way fold: one mux per kept producer, including the first against
    # the `const(elem_w, 0)` default (`emit.py` starts `result` there). A producer
    # excluded by the hull gets no leg.
    cost.add("mux", elem_w * kept_producers)
    return memory_bits, memory_instances, kept_producers


def _overlap_seq_cost(
    targets: Sequence[int], boundary_cycles: int, has_event: bool, cost: _Cost
) -> int:
    """Mirrors `emit.py::_build_overlap_seq_module`; returns its register bits.

    A compute + drain (+ boundary) one-hot instead of one position per level, the
    `fill` register, and with an event block the per-level done test (one `ge` per
    distinct target below the longest, one `eq` at the longest, and the
    compute-position mux)."""
    length = max(len(targets), 1)
    real = list(targets) or [1]
    max_target = max(real)
    positions = [max_target, 1] + ([boundary_cycles] if boundary_cycles > 0 else [])
    total = len(positions)
    count_width = min_width(max(max(positions) - 1, 0))
    registers = total + count_width + 1 + (length - 1)
    cost.add("comparator", total)  # idle
    cost.add("mux", count_width * (total - 1))  # target_minus_one's chain
    cost.add("comparator", count_width)  # counter_reached
    if has_event:
        cost.add("comparator", count_width)  # at_max
        shorter = {t for t in real if t != max_target}
        cost.add("comparator", count_width * len(shorter))  # ge per shorter target
        cost.add("mux", 1)  # reached_target = compute ? all_done: counter_reached
    cost.add("mux", total)  # start_val
    cost.add("mux", total)  # stay_or_advance
    cost.add("mux", total)  # next_level
    cost.add("adder", count_width)  # counter + 1
    cost.add("mux", count_width)  # next_counter_active
    cost.add("mux", count_width)  # next_counter
    return registers


def estimate_resources(plan: VerilogPlan) -> ResourceEstimate:
    """Estimate a `VerilogPlan`'s resources (see the module docstring for what is
    cross-checked against the RTL).

    `cycles_per_timestep` is `sum(level_cycles(plan))` (the max with overlap): the
    levels only, not the output-boundary drain or the one-cycle step handshake (the
    full static figure adds `boundary_drain_cycles(plan) + 1`). With an event-driven
    block it is a worst-case ceiling: each event core's level budgets
    `event_scatter_worst_case_cycles`, and `net_seq` exits early on `event_done`
    (`activity_cost.py` gives the profile-based expectation)."""
    cost = _Cost()
    referenced = referenced_sources(plan)
    hist_widths, hist_signed = hist_widths_and_signs(plan, referenced)
    event_frac_bits = event_source_frac_bits(plan, referenced)
    counts = source_n(plan)
    # Spike-history realization per source merged with the boundary realization per
    # name (empty for spatial). Population/pool ids and boundary names never collide
    # (as `emit.py::any_wire` also assumes), so every
    # `history_realization.get(source, "shift-register") == "memory"` test below
    # treats boundary and population sources alike.
    history_realization = {
        **history_realization_by_source(plan), **boundary_realization_by_name(plan),
    }
    # Every `(source, index_width, col_hull)` a reader's `_read_source` would drive a
    # `bank_*_addr` port with. Accumulated like `cost`, because pricing the replicas
    # and resolution logic needs the finished list of (reader, source, tag) pairs, as
    # in `_build_top_module`'s `_wire_bank_reads`.
    bank_reads: list[tuple[str, int, tuple[int, int] | None]] = []
    # Which reader each `bank_reads` entry belongs to (its overlap slot
    # offset), and every history's physical depth; both empty for a serial plan.
    bank_reader: list[str] = []
    ov_reads = overlap_reads(plan)
    serial_offsets = serial_bank_offsets(plan)
    phys = overlap_physical_depths(plan)

    def hist_depth(source: str, depth: int) -> int:
        return phys.get(source, 0) if plan.overlap else depth

    def mark(reader: str) -> None:
        bank_reader.extend([reader] * (len(bank_reads) - len(bank_reader)))

    def tap(source: str, _depth: int, _local: int) -> tuple[int, bool, int]:
        # As in `emit.py::top_read_tap`: a compile-time `(depth, local)` tap (an
        # output boundary's wired contribution) of a memory-realized source still
        # goes through `_resolve_bank_source`, one replica per tap. Never fires for
        # spatial, whose realization map is empty.
        if history_realization.get(source, "shift-register") == "memory":
            total_source_n = (referenced[source] + 1) * counts[source]
            bank_reads.append((source, _uwidth(max(total_source_n - 1, 0)), None))
        return hist_widths[source], hist_signed[source], event_frac_bits.get(source, 0)

    register_bits = 0
    memory_bits = 0
    memory_instances = 0
    max_body_depth = 0
    max_fan_in = 1
    # `None` unless `event_lists` is on (as in `emit.py::render_modules`).
    lists = event_list_plan(plan) if plan.event_lists else None
    if lists is not None:
        register_bits += _event_list_state_cost(lists, cost)
    max_expr_depth = 0
    core_critical_paths: list[int] = []

    if plan.cores:
        for core in plan.cores:
            r, m_bits, m_inst, crit = _core_cost(
                core, referenced, hist_widths, hist_signed, event_frac_bits, counts,
                plan.config.frac_bits, cost, history_realization, bank_reads,
                lists=lists,
            )
            mark(core.population)
            register_bits += r
            memory_bits += m_bits
            memory_instances += m_inst
            core_critical_paths.append(crit)
    else:
        by_population = plan.by_population()
        for pid, neurons in by_population.items():
            probed_names: set[str] = set()
            for neuron in neurons:
                probed_names |= neuron.probed
            state_names = set(neurons[0].state_widths)
            probed_other = probed_names - state_names

            for neuron in neurons:
                for name in neuron.init:
                    register_bits += wl(neuron.state_widths[name])
                for name in probed_other:
                    if name == "fired":
                        register_bits += 1
                    else:
                        last_output = list(neuron.output_widths.values())[-1]
                        register_bits += wl(last_output)

                frac_bits = (
                    0 if is_native_integer(neuron.ast) else plan.config.frac_bits
                )
                gathered: dict[str, int] = {}
                for port, fan_in in neuron.fan_in.items():
                    gathered[port] = _fan_in_cost(fan_in, tap, counts, cost)
                    max_fan_in = max(max_fan_in, _fan_in_count(fan_in))
                    max_expr_depth = max(
                        max_expr_depth,
                        max(
                            (_term_depth(t) for g in fan_in.groups for t in g.terms),
                            default=0,
                        ),
                    )

                computed = _body_cost(
                    neuron.ast, neuron.state_widths, gathered, frac_bits, cost
                )
                _state_clip_cost(neuron.ast, neuron.state_clip, computed, cost)
                max_body_depth = max(max_body_depth, _ast_depth(neuron.ast))

            # `_build_population_module` narrows an event population's `hist0` write
            # with a `ne(oid, 0)` test, one comparator per neuron (unshared), when the
            # history bank is built and the full output is wider than one bit.
            if pid in referenced and neurons[0].is_event:
                full_w = wl(next(iter(neurons[0].output_widths.values())))
                if full_w != 1:
                    cost.add("comparator", full_w * len(neurons))

    # A spatial pool's gather (one `FanInGroup` per pooled position) is costed by
    # `_fan_in_cost`. A cores pool chunk (`weight_memory` set) goes through
    # `_pool_core_cost`, folded in like the core loop above.
    pool_critical_paths: list[int] = []
    for pool in plan.pools:
        if pool.fan_in is not None:
            for fan_in in pool.fan_in:
                _fan_in_cost(fan_in, tap, counts, cost)
                max_fan_in = max(max_fan_in, _fan_in_count(fan_in))
                max_expr_depth = max(
                    max_expr_depth,
                    max(
                        (_term_depth(t) for g in fan_in.groups for t in g.terms),
                        default=0,
                    ),
                )
        else:
            r, m_bits, m_inst, crit = _pool_core_cost(
                pool, referenced, hist_widths, hist_signed, event_frac_bits,
                counts, cost, history_realization, bank_reads,
            )
            mark(pool.id)
            register_bits += r
            memory_bits += m_bits
            memory_instances += m_inst
            pool_critical_paths.append(crit)

    # Every referenced population's history bank (`emit.py::_build_top_module`), in
    # both archs. `population_ids` separates population sources from boundary
    # sources, which are priced below. Cores mode adds a 1-bit `{pid}_enable_prev`
    # register per population: its history commits on the falling edge of the
    # multi-cycle `enable` (`commit = prev_enable & ~enable`). A spatial level is one
    # cycle and needs no edge detector.
    population_ids = {n.population for n in plan.neurons} | {
        c.population for c in plan.cores
    }
    core_population_ids = {c.population for c in plan.cores}
    # An output-first population (`core_needs_output_first_split`) has one
    # `{pid}_output_ready_prev` register (`_build_top_module`), built whether or not
    # the population is referenced.
    register_bits += len(
        {c.population for c in plan.cores if core_needs_output_first_split(c)}
    )
    # A banked spiking population (`spiking_history`): `emit.py::_MemorySource`'s
    # `read_slot`, `pow2_stride` and `index_is_column`.
    banked_spiking = {
        pid for pid, cores in plan.cores_by_population().items()
        if cores[0].is_event and history_realization.get(pid) == "memory"
    }
    # A memory-realized population a promoted pool reads also gets `read_slot`.
    read_slot_sources = banked_spiking | pool_read_sources(plan)
    for pid, depth in referenced.items():
        depth = hist_depth(pid, depth)
        if pid in population_ids:
            # `{pid}_enable_prev` is built for every referenced cores-mode population,
            # since `commit = prev_enable & ~enable` also advances the ring-buffer
            # `slot`. A memory-realized population replaces the `hist0..histD` bus
            # with a `ring_depth = depth + 2` slot pointer shared by all readers; the
            # banks themselves are priced per reader via `bank_reads`.
            if pid in core_population_ids:
                register_bits += 1
            if history_realization.get(pid, "shift-register") == "memory":
                ring_depth = depth + 2
                slot_w = _uwidth(ring_depth - 1)
                register_bits += slot_w
                # `next_slot`'s advance logic (`_build_top_module`): one `eq`, one
                # `add` and one `mux`, each `slot_w` bits.
                cost.add("comparator", slot_w)
                cost.add("adder", slot_w)
                cost.add("mux", slot_w)
                if pid in read_slot_sources:
                    cost.add("mux", slot_w)  # read_slot = mux(commit, next, slot)
            else:
                register_bits += hist_widths[pid] * counts[pid] * (depth + 1)

    # A pool's output-history bank, the same shape as a population's, keyed by the
    # pool's bus id (`pool.population`, not in `population_ids`). One bank per
    # promoted pool, not per chunk (`counts[pool_id]` sums the chunks). A cores-mode
    # pool also has a 1-bit `{id}_ready_prev` (`_build_top_module`'s `prev_ready`);
    # a spatial pool's single-cycle `enable` needs none.
    for pool_id, chunks in plan.pools_by_pool().items():
        depth = referenced.get(pool_id, 0)
        spec = chunks[0]
        # `{pool_id}_ready_prev` is built for every cores-mode pool, referenced or
        # not, before the memory/shift-register split.
        if spec.weight_memory is not None:
            register_bits += 1
        if history_realization.get(pool_id, "shift-register") == "memory":
            ring_depth = depth + 2
            slot_w = _uwidth(ring_depth - 1)
            register_bits += slot_w
            # `next_slot`'s advance logic, as for a population.
            cost.add("comparator", slot_w)
            cost.add("adder", slot_w)
            cost.add("mux", slot_w)
        else:
            register_bits += (
                hist_widths.get(pool_id, spec.width) * counts[pool_id] * (depth + 1)
            )

    # A memory-realized input boundary's ring-buffer `slot`: one producer (the host
    # write port), `ring_depth = referenced_depth + 2`, built only when the boundary
    # is read. An unreferenced memory-realized boundary still has its
    # `in_we`/`in_addr`/`in_data` pins but no ring or banks.
    for boundary in plan.boundaries:
        if boundary.kind != "input" or boundary.name not in referenced:
            continue
        if history_realization.get(boundary.name) != "memory":
            continue
        ring_depth = hist_depth(boundary.name, referenced[boundary.name]) + 2
        slot_w = _uwidth(ring_depth - 1)
        register_bits += slot_w
        cost.add("comparator", slot_w)
        cost.add("adder", slot_w)
        cost.add("mux", slot_w)

    # Cores mode builds one shared 1-bit `level0_prev` register when any
    # non-memory input boundary is read with delay: its `bhist1..depth` chain commits on
    # level 0's falling edge, like `{pid}_enable_prev`. Spatial mode commits from
    # `level0` directly. A memory-realized boundary's slot advance does not use it:
    # `emit.py::_ensure_boundary_write_commit` gates on `step_ready AND step_valid`.
    if plan.cores and any(
        boundary.kind == "input"
        and boundary.name in referenced
        and hist_depth(boundary.name, referenced[boundary.name]) >= 1
        and history_realization.get(boundary.name) != "memory"
        for boundary in plan.boundaries
    ):
        register_bits += 1

    boundary_critical_paths: list[int] = []
    for boundary in plan.boundaries:
        if boundary.kind == "output" and boundary.fan_in is not None:
            row_wired_widths = []
            for element in boundary.fan_in:
                row_wired_widths.append(_fan_in_cost(element, tap, counts, cost))
                max_fan_in = max(max_fan_in, _fan_in_count(element))
                max_expr_depth = max(
                    max_expr_depth,
                    max(
                        (_term_depth(t) for g in element.groups for t in g.terms),
                        default=0,
                    ),
                )
            # `_boundary_cost` returns zeros for a wired-only boundary with no
            # `weight_memory`, apart from a memory-realized output port.
            r, m_bits, m_inst, crit = _boundary_cost(
                boundary, referenced, hist_widths, hist_signed, event_frac_bits,
                counts, row_wired_widths, cost, history_realization, bank_reads,
            )
            mark(boundary.name)
            register_bits += r
            memory_bits += m_bits
            memory_instances += m_inst
            if crit:
                boundary_critical_paths.append(crit)
        elif boundary.kind == "input":
            if plan.input_word and history_realization.get(boundary.name) != "memory":
                # `emit.py::_build_input_word_port`: shadow words + the live
                # register, one `eq(waddr, k)` per word when there is more than one.
                width = boundary.n * hist_widths[boundary.name]
                words = max(-(-width // plan.input_word), 1)
                register_bits += 2 * width
                if words > 1:
                    cost.add("comparator", _uwidth(words - 1) * words)
            # A memory-realized boundary's history is the ring buffer priced above
            # (`_resolve_bank_source` decomposes delayed reads), so it has no
            # `bhist1..depth` chain.
            if history_realization.get(boundary.name) != "memory":
                depth = referenced.get(boundary.name, -1)
                if depth >= 0:
                    depth = hist_depth(boundary.name, depth)
                if depth >= 1:
                    # A serial reader after level 0 needs one more register
                    # (`structure.py::parallel_boundary_late_depths`).
                    depth = parallel_boundary_chain_depth(plan, boundary.name, depth)
                    register_bits += boundary.n * hist_widths[boundary.name] * depth

    # `net_seq` (`emit.py::_build_seq_module`), always built, even at `L=1`: the
    # one-hot `level` register, `level_counter`, `out_valid_r`, an `idle` comparator,
    # the `target_minus_one` priority-mux chain, `reached_target`, and the
    # `next_level`/`next_counter` muxes. Cores mode holds a level for
    # `level_cycles(plan)` cycles and appends a drain position; spatial levels are one
    # cycle each.
    targets = level_cycles(plan)
    has_event = any(
        isinstance(memory, EventWeightMemory)
        for core in plan.cores
        for memories in core.weight_memory.values()
        for memory in memories
    )
    if plan.overlap:
        register_bits += _overlap_seq_cost(
            targets, boundary_drain_cycles(plan), has_event, cost
        )
    drain = bool(plan.cores)
    boundary_cycles = boundary_drain_cycles(plan)
    has_boundary_phase = boundary_cycles > 0
    length = max(len(targets), 1)
    real_targets = list(targets) or [1]
    total_length = length + (1 if drain else 0) + (1 if has_boundary_phase else 0)
    seq_targets = list(real_targets)
    if drain:
        seq_targets.append(1)
    if has_boundary_phase:
        seq_targets.append(boundary_cycles)
    count_width = min_width(max(max(seq_targets) - 1, 0))

    if not plan.overlap:
        register_bits += total_length + count_width + 1
        cost.add("comparator", total_length)  # idle
        cost.add("mux", count_width * (total_length - 1))  # target_minus_one's chain
        cost.add("comparator", count_width)  # reached_target
        cost.add("mux", total_length)  # start_val
        cost.add("mux", total_length)  # stay_or_advance
        cost.add("mux", total_length)  # next_level
        cost.add("adder", count_width)  # counter + 1
        cost.add("mux", count_width)  # next_counter_active
        cost.add("mux", count_width)  # next_counter
        # With an event-driven block, `net_seq` gets an `event_done` input
        # (`_build_seq_module`'s `has_event_driven`): `event_ok`'s linear chain, one
        # 1-bit mux per level, ORed into `reached_target`. `net_top`'s per-level AND
        # and the cores' `event_done` ports are untracked glue.
        if has_event:
            cost.add("mux", length)

    # Resolve every `bank_reads` entry, one call per (reader, source, tag), as in
    # `_build_top_module`'s `_wire_bank_reads`. `producers_of` lists each source's
    # producers (population cores or pool chunks) sorted by `start`, as
    # `_MemorySource.producers` is built.
    if bank_reads:
        producers_of: dict[str, list[tuple[str, int, int]]] = {}
        for pid, cores in plan.cores_by_population().items():
            producers_of[pid] = sorted(
                ((c.id, c.start, c.n) for c in cores), key=lambda t: t[1],
            )
        for pool_id, chunks in plan.pools_by_pool().items():
            producers_of[pool_id] = sorted(
                ((c.id, c.start, c.n) for c in chunks), key=lambda t: t[1],
            )
        # A memory-realized input boundary has one producer, the host write port,
        # spanning the whole boundary (`emit.py`'s synthetic `host_{...}` entry).
        for boundary in plan.boundaries:
            if (
                boundary.kind == "input"
                and boundary.name in referenced
                and history_realization.get(boundary.name) == "memory"
            ):
                producers_of[boundary.name] = [
                    (f"host_{boundary.name}", 0, counts[boundary.name])
                ]
        write_side_primed: set[tuple[str, str, int, int]] = set()
        waddr_mul_primed: set[tuple[str, int]] = set()
        slot_add_primed: set[tuple[str, int, int]] = set()
        mark("")
        for (source, index_width, col_hull), reader in zip(
            bank_reads, bank_reader, strict=True
        ):
            depth = hist_depth(source, referenced[source])
            m_bits, m_inst, m_regs = _resolve_bank_source_cost(
                counts[source], index_width, hist_widths[source], depth + 2,
                producers_of[source], cost, write_side_primed, waddr_mul_primed,
                source, slot_add_primed, col_hull,
                delay_offset=(
                    ov_reads[(reader, source)][0] if plan.overlap
                    else serial_offsets.get((reader, source), 0)
                ),
                pow2_stride=source in banked_spiking,
                index_is_column=source in banked_spiking and referenced[source] == 0,
            )
            memory_bits += m_bits
            memory_instances += m_inst
            register_bits += m_regs

    if plan.cores:
        critical_path_levels = max(
            core_critical_paths + boundary_critical_paths + pool_critical_paths,
            default=1,
        )
    else:
        # `max_expr_depth`: a fused block's pooled term has internal depth (the
        # pool's adder tree, plus the divide for `AvgPool2d`) in the same cycle as
        # the fan-in. The three maxima are tracked globally, so they need not
        # co-occur in one neuron; this is an approximation.
        critical_path_levels = max_body_depth + max_expr_depth + (
            math.ceil(math.log2(max_fan_in)) if max_fan_in > 1 else 0
        )

    return ResourceEstimate(
        cycles_per_timestep=max(targets, default=0) if plan.overlap else sum(targets),
        critical_path_levels=critical_path_levels,
        register_bits=register_bits,
        memory_bits=memory_bits,
        memory_instances=memory_instances,
        logic_bits=dict(cost.logic_bits),
        multiplier_bit_products=cost.multiplier_bit_products,
        toggle_estimate=None,
        lutram_bits=cost.lutram_bits,
        lutram_instances=cost.lutram_instances,
    )
