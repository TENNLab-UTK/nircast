"""Render a `VerilogPlan` into a build directory of Verilog modules.

The emitter is a pure function of the plan: it reads only the plan's resolved fields
(`NeuronPlan.state_widths`/`output_widths`, `state_clip`, `fan_in`, `init`) and never
consults a `PopulationGraph`.

Spatial-mode hierarchy, one module per population:

- `net_top` is pure wiring: boundary ports, probe ports, one `net_core_<population>`
  per population and one `net_seq`. It also owns input-boundary history and the
  output-boundary fan-in gather, since a boundary has no module of its own.
- `net_core_<population>` inlines every neuron's logic and state registers, the
  population's output history, and the gather for ports that read another source's
  history.
- `net_seq` is the one-hot level sequencer and the `step_valid`/`step_ready`/
  `out_valid` handshake. It works unchanged at `L=1`; the one extra settle cycle after
  the `L` enable cycles exists because a register's new value is only stable the cycle
  after its clock edge.

Every population that anything reads gets a depth-0 "current output" register, even
without a `HistoryPlan` entry: levels are separate sequencer cycles, so a
same-timestep read still reads a value committed on an earlier cycle. A population
nobody reads gets no register. An input boundary's depth-0 tap is the raw pin, since
the host holds it stable for the whole timestep; only depth >= 1 needs registers.

History storage width is `HistoryPlan.width`, a population-wide max, so narrower
neurons' history is padded. A source read only at depth 0 has its width derived from
`NeuronPlan.output_widths` with the same max formula `lower.py` uses, so the two
agree. Each consumer's `in_<source>` port carries every depth any consumer reads, as
one flat `(max_depth + 1) * n * width` bus indexed by `depth * n + local`; this costs
wires, not storage.

Only the plan's declared endpoints (`state_widths`, `output_widths`, the boundary
`clip`) have tight range-derived widths. Intermediate values use bit growth (`add`/
`sub`/`neg` add one guard bit, `mul` takes `wa + wb`, `min`/`max`/`select` take the
common width) and are narrowed back with a low-bit `bit_select`, which is exact once
the value is known to fit.

Signedness rules:

- `lt`/`le`/`gt`/`ge` map to the signed `slt`/`sle`/`sgt`/`sge`; the same-named
  `rtl.py` ops are unsigned. `eq`/`ne` need no signed form.
- `mul` sign-extends both operands to `wa + wb` bits so an unsigned `*` yields the
  true signed product's low bits. When the population is generic-fixed and both
  operands are real-typed (the same condition as `interp.py::_fixed_step`), the
  product is shifted right by `frac_bits` and narrowed.
- A `DType.BOOL` is zero-extended when widened for arithmetic, since sign-extending
  a 1-bit true gives -1. An event fan-in term is a `mux(bit, weight, 0)`, not a `*`.

`shl`/`shr` appear only from `analysis/peephole.py` reducing an int `mul` by a power
of two, always with a constant amount. `rtl.py` has no runtime-amount arithmetic
right shift, so a non-constant shift amount raises a named internal error.

A graded-port term is a plain `*` by the quantized weight literal and synthesis does
the constant-multiplier reduction; a weight of exactly `±1` becomes a wire or a
negation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nirx.primitives.expr import PrimitiveDef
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
    NeuronPlan,
    PoolPlan,
    VerilogPlan,
    WeightMemory,
)
from nircast.targets.verilog.pool_div import avg_pool_div_ast
from nircast.targets.verilog.rtl import (
    Builder,
    Module,
    ModuleBuilder,
    Parameter,
    RegUpdate,
)
from nircast.targets.verilog.rtl_printer import print_module
from nircast.targets.verilog.structure import (
    PIPELINED_GATHER_LATENCY,
    UNPIPELINED_GATHER_LATENCY,
    ConvLaneShape,
    EventListPlan,
    EventListSegment,
    EventListSource,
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
    levels_with_pools,
    memory_is_pipelined,
    min_width,
    overlap_physical_depths,
    overlap_reads,
    parallel_boundary_late_depths,
    pool_read_sources,
    referenced_sources,
    serial_bank_offsets,
    source_n,
    walker_uses_lookahead,
    wl,
)

__all__ = ["emit_artifact", "render_modules"]

#: How a consumer reads one (source, depth, local-index) tap. Returns
#: ``(value_id, width, signed, event_frac_bits)``. ``signed`` is the source's
#: `WordLength.signed` (always `True` for a boundary) so `_build_fan_in` extends the
#: raw tap correctly. ``event_frac_bits`` is 0 unless the source is narrowed to one
#: bit; then it is the `frac_bits` the source was quantized at
#: (`structure.event_source_frac_bits`), the shift that restores a stored bit to its
#: true value.
ReadTap = Callable[[str, int, int], "tuple[int, int, bool, int]"]

#: `_build_ast`'s default ``params``. Spatial mode passes nothing because
#: `NeuronPlan.ast` is already fully folded.
_EMPTY_PARAMS: Mapping[str, tuple[int, int]] = {}

#: Default for `history_realization_by_source(plan)` when no plan is at hand. A
#: missing key reads as ``"shift-register"`` at every read site.
_NO_HISTORY_REALIZATION: Mapping[str, str] = {}

#: Defaults for `_build_boundary_gather_engine`'s banked reads. They are only
#: non-empty when `_build_top_module` passes a ``history_realization``, since
#: `_resolve_bank_source` needs all three together.
_EMPTY_MEMORY_SOURCES: Mapping[str, _MemorySource] = {}
_EMPTY_POP_WIRE: Mapping[tuple[str, str], int] = {}
#: Per-(reader, port) column hull from `_build_core_module`. A missing key means
#: the full producer range (`_resolve_bank_source`'s ``col_hull=None``).
_EMPTY_BANK_COL_HULL: Mapping[tuple[str, str], tuple[int, int]] = {}

# -- small integer/identifier helpers ------------------------------------------------


def _ident(name: str) -> str:
    """A valid Verilog identifier from a population/boundary id."""
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    if not out or out[0].isdigit():
        out = "n_" + out
    return out


def _twos(value: int, width: int) -> int:
    """``value``'s raw unsigned bit pattern at ``width`` bits (two's complement when
    negative), the form `Builder.const` takes."""
    return value & ((1 << width) - 1)


def _select(b: Builder, ref: int, hi: int, lo: int, total_width: int) -> int:
    """`bit_select`, but a no-op when the range spans the whole declared width.

    Icarus rejects `x[0:0]` on a plain 1-bit scalar net, which is what a full-width
    self-select of a width-1 signal renders as; Yosys accepts it.
    """
    if lo == 0 and hi == total_width - 1:
        return ref
    return b.bit_select(ref, hi, lo)


def _extend(b: Builder, value_id: int, width: int, target: int, *, signed: bool) -> int:
    """Resize a value to ``target`` bits: sign/zero-extend when wider, keep the low
    bits when narrower (exact once the value is known to fit). No-op when equal.
    """
    if target == width:
        return value_id
    if target < width:
        return b.bit_select(value_id, target - 1, 0)
    return (
        b.sign_extend(value_id, target) if signed else b.zero_extend(value_id, target)
    )


def _signed(dtype: DType) -> bool:
    """Whether an operand is extended as a signed number.

    A ``BOOL`` is an unsigned 0/1: sign-extending a one-bit ``1`` gives -1, which
    would flip e.g. ``v_threshold * fired`` resets. The plan model and the Python
    target also treat a bool as 0/1 in arithmetic."""
    return dtype is not DType.BOOL


def _state_operand(
    b: Builder, ref: tuple[int, int], word: WordLength, dtype: DType
) -> tuple[int, int]:
    """A stored state as an arithmetic operand.

    Every op extends a non-``BOOL`` operand as signed, but `word_length` gives no sign
    bit to a state proven non-negative (``WordLength.signed=False``), so its top bit
    is magnitude. One zero guard bit keeps it non-negative; otherwise e.g. an 8-bit
    unsigned ``v`` above 0.5 would read as negative. Signed and ``BOOL`` states are
    returned unchanged."""
    if word.signed or dtype is DType.BOOL:
        return ref
    rid, rw = ref
    return b.zero_extend(rid, rw + 1), rw + 1


def _dense_row_product(
    b: Builder, row_ext: int, addr_width: int, source_width: int
) -> int:
    """``row * source_width`` at ``addr_width`` bits, the first term of a dense-scan
    address.

    ``addr_width`` is sized for addresses ``0..depth-1``, which can be one bit too
    narrow for the constant ``source_width`` itself (``core.n == 1`` with a
    power-of-two ``source_width``). The multiply runs at the wider of the two widths
    and the product is narrowed back; it always fits because ``row <= core.n - 1``
    gives ``row * source_width <= depth - source_width < depth``.
    """
    mul_width = max(addr_width, _uwidth(source_width))
    row_wide = _extend(b, row_ext, addr_width, mul_width, signed=False)
    sw_const = b.const(mul_width, source_width)
    product = b.op("mul", row_wide, sw_const)
    return _extend(b, product, mul_width, addr_width, signed=False)


def _add_grow(b: Builder, a: tuple[int, int], c: tuple[int, int]) -> tuple[int, int]:
    """``a + c``, both treated as signed, sized to never overflow (one guard bit)."""
    (aid, aw), (cid, cw) = a, c
    w = max(aw, cw) + 1
    aext = _extend(b, aid, aw, w, signed=True)
    cext = _extend(b, cid, cw, w, signed=True)
    return b.op("add", aext, cext), w


def _delay1(mb: ModuleBuilder, name: str, value: int, width: int) -> int:
    """Register ``value`` for one clock cycle, unconditionally (no enable, no hold).

    This matches a synchronous ROM's one-cycle read latency. A conv bare build needs
    it because `_build_conv_bare_address` computes ``source_addr`` and ``valid``
    combinationally from free-running counters, while the tap's weight arrives one
    cycle later from the kernel ROM. Without the delay the accumulate loop would pair
    tap N's weight with tap N+1's source value and validity."""
    reg = mb.reg(name, width, reset_value=0)
    mb.always_ff("clk", [RegUpdate(name, value)])
    return reg


def _delay2(mb: ModuleBuilder, name: str, value: int, width: int) -> int:
    """Two `_delay1` stages. A weight ROM with ``PIPELINE=1`` has two-cycle read
    latency, so a counter-derived value paired with its output needs two cycles of
    delay."""
    stage1 = _delay1(mb, f"{name}_a", value, width)
    return _delay1(mb, f"{name}_b", stage1, width)


def _balanced_sum(b: Builder, items: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """A balanced binary adder tree: ``ceil(log2 fan-in)`` adder levels, matching the
    critical-path model the cost report uses. A linear chain would be ``fan-in`` levels.
    """
    items = list(items)
    if not items:
        return b.const(1, 0), 1
    while len(items) > 1:
        nxt: list[tuple[int, int]] = []
        i = 0
        while i + 1 < len(items):
            nxt.append(_add_grow(b, items[i], items[i + 1]))
            i += 2
        if i < len(items):
            nxt.append(items[i])
        items = nxt
    return items[0]


def _const_mul(b: Builder, value: tuple[int, int], const: int) -> tuple[int, int]:
    """``value * const`` for a non-negative compile-time ``const``, as shift-and-add.

    Built without a `mul` node because the cost model counts every `mul` as a
    multiplier, and the address generator must have zero multiplier bit products.
    ``value`` is signed; each set bit of ``const`` adds one sign-extended, shifted copy
    of ``value``, summed with `_balanced_sum`, so the result is exact for any sign.
    """
    if const == 0:
        return b.const(1, 0), 1
    vid, vw = value
    max_shift = const.bit_length() - 1
    result_w = vw + max_shift
    terms: list[tuple[int, int]] = []
    remaining = const
    shift = 0
    while remaining:
        if remaining & 1:
            ext = _extend(b, vid, vw, result_w, signed=True)
            shifted = ext if shift == 0 else b.shift_const("shl_const", ext, shift)
            terms.append((shifted, result_w))
        remaining >>= 1
        shift += 1
    return _balanced_sum(b, terms)


def _weighted_gather_term(
    b: Builder,
    weight_ref: int,
    weight_w: int,
    source_value: int,
    elem_w: int,
    frac_bits: int,
    *,
    source_signed: bool,
) -> tuple[int, int]:
    """One cores-mode ``weight * source`` gather term, as ``(product, product_w)``.

    Shared by the dense-scan, CSR-scan and conv bare accumulate loops, the boundary
    gather engine and the event-scatter engine. When ``elem_w == 1`` (an event source's
    narrowed history bit) the multiply becomes a mux against ``weight << frac_bits``,
    restoring the source's scale (see `_build_fan_in`); otherwise it is a `mul`.
    `structure.gather_term_width` computes the same ``product_w`` for `resources.py`.

    ``frac_bits`` must be ``event_source_frac_bits.get(memory.source, 0)``, never
    ``memory.frac_bits``: the latter is 0 for a bare pool-only block even when its
    source is narrowed, which would skip the reconstruction.
    """
    product_w = gather_term_width(weight_w, elem_w, frac_bits)
    weight_ext = _extend(b, weight_ref, weight_w, product_w, signed=True)
    if elem_w == 1:
        scaled = (
            b.shift_const("shl_const", weight_ext, frac_bits)
            if frac_bits else weight_ext
        )
        zero_id = b.const(product_w, 0)
        return b.op("mux", source_value, scaled, zero_id), product_w
    source_ext = _extend(b, source_value, elem_w, product_w, signed=source_signed)
    return b.op("mul", weight_ext, source_ext), product_w


def _concat_lsb0(b: Builder, values: Sequence[int]) -> int:
    """Concatenate values so index 0 lands in the low bits, the packing convention for
    every bus in this module. Verilog's `{a, b}` puts `a` high, so index 0 goes last.
    """
    if len(values) == 1:
        return values[0]
    return b.concat(*reversed(values))


def _clamp_value(
    b: Builder, value: tuple[int, int], lo: tuple[int, int], hi: tuple[int, int]
) -> tuple[int, int]:
    """``min(max(value, lo), hi)``, signed, growing then narrowing."""
    (vid, vw), (loid, low), (hiid, hiw) = value, lo, hi
    w1 = max(vw, low)
    v1 = _extend(b, vid, vw, w1, signed=True)
    lo1 = _extend(b, loid, low, w1, signed=True)
    t = b.op("mux", b.op("sgt", v1, lo1), v1, lo1)
    w2 = max(w1, hiw)
    t2 = _extend(b, t, w1, w2, signed=True)
    hi2 = _extend(b, hiid, hiw, w2, signed=True)
    r = b.op("mux", b.op("slt", t2, hi2), t2, hi2)
    return r, w2


def _literal_pair(b: Builder, value: int) -> tuple[int, int]:
    w = min_width(value)
    return b.const(w, _twos(value, w)), w


def _indexed_select(
    b: Builder, bus: int, index: int, elem_width: int, count: int
) -> int:
    """Runtime-indexed selection from ``bus`` (``count`` elements of ``elem_width``
    bits, index 0 in the low bits). `bit_select` only takes constant ranges.

    Built as a mux tree on ``index``'s low ``k = ceil(log2(count))`` bits, with no
    comparators; this cut LUTs about 29% on `shd` and shortened the critical path
    against a comparator tree. Slots ``[count, 2**k)`` read ``elem(count - 1)``. If
    ``index`` is wider than ``k`` bits (e.g. a shared row counter), an OR-reduction of
    the high bits forces ``elem(count - 1)`` as well, so every index value saturates.
    """
    if count < 1:  # pragma: no cover - defensive; every real caller has count >= 1
        raise NircastError("internal", "_indexed_select needs count >= 1")

    def elem(i: int) -> int:
        if count == 1:
            return bus
        return _select(
            b, bus, (i + 1) * elem_width - 1, i * elem_width, elem_width * count
        )

    if count == 1:
        return elem(0)

    k = _uwidth(count - 1)
    index_width = b.width(index)

    def padded_elem(i: int) -> int:
        return elem(i) if i < count else elem(count - 1)

    def build(lo: int, span: int, bit: int) -> int:
        if span == 1:
            return padded_elem(lo)
        half = span // 2
        sel = _select(b, index, bit, bit, index_width)
        left = build(lo, half, bit - 1)
        right = build(lo + half, half, bit - 1)
        return b.op("mux", sel, right, left)

    tree = build(0, 1 << k, k - 1)

    if index_width > k:
        high = _select(b, index, index_width - 1, k, index_width)
        overflow = b.op("ne", high, b.const(index_width - k, 0))
        tree = b.op("mux", overflow, elem(count - 1), tree)

    return tree


def _read_source(
    mb: ModuleBuilder,
    source: str,
    tag: str,
    index: int,
    count: int,
    bus: int | None,
    history_realization: Mapping[str, str],
    hist_widths: Mapping[str, int],
    col_hull: tuple[int, int] | None = None,
    bank_col_hull: dict[str, tuple[int, int]] | None = None,
) -> int:
    """Read element ``index`` of ``source`` inside a reader core, using the source's
    spike-history realization (`structure.history_realization_by_source`).

    ``"shift-register"`` (the default): ``_indexed_select(b, bus, index, elem_w,
    count)``.

    ``"memory"``: ``bus`` and ``count`` are unused. The core exposes an output port
    ``bank_<source>_<tag>_addr`` at ``index``'s width and reads an input port
    ``bank_<source>_<tag>_data``; `_build_top_module` wires these to the producer's
    banks and per-reader replicas (the D + 2 timestep ring buffer). The core module
    knows nothing about banks.

    ``tag`` only needs to be unique within one core. Each call site gets its own
    replica set even for the same source; that wastes memory but is correct because
    gather is serial.

    ``col_hull``, when given (a CSR-scan caller's touched column range), is stored in
    ``bank_col_hull[addr_name]`` for `_build_top_module` to pass to
    `_resolve_bank_source`.
    """
    b = mb.exprs
    if history_realization.get(source, "shift-register") != "memory":
        assert bus is not None, f"source {source!r}: shift-register bus missing"
        elem_w = hist_widths[source]
        return _indexed_select(b, bus, index, elem_w, count)
    elem_w = hist_widths[source]
    index_width = b.width(index)
    addr_name = f"bank_{_ident(source)}_{tag}_addr"
    mb.port(addr_name, index_width, "output")
    mb.assign(addr_name, index)
    if col_hull is not None and bank_col_hull is not None:
        bank_col_hull[addr_name] = col_hull
    return mb.port(f"bank_{_ident(source)}_{tag}_data", elem_w, "input")


def _row_constant(b: Builder, values: Sequence[int], row: int, row_width: int) -> int:
    """A per-row compile-time lookup: a `const` when every row shares one value, else
    an `_indexed_select` mux tree over ``row``. Dense-scan quantities are
    row-invariant, so a dense-only core gets plain constants.
    """
    width = _uwidth(max(values))
    if len(set(values)) == 1:
        return b.const(width, values[0])
    bus = _concat_lsb0(b, [b.const(width, v) for v in values])
    return _indexed_select(b, bus, row, width, len(values))


def _row_lookup_kind(values: Sequence[int]) -> str:
    """Classify a per-row compile-time array: ``"const"`` (all rows equal),
    ``"mux"`` (up to 64 rows) or ``"rom"`` (more).

    Shared by `_row_lookup` and `_render_core_hex_files`, which must agree on which
    arrays get a ROM and an ``INIT_FILE``. A ROM avoids a mux tree that grows with
    the row count.
    """
    if len(set(values)) == 1:
        return "const"
    if len(values) <= 64:
        return "mux"
    return "rom"


def _row_rom_hex_filename(owner_id: str, tag: str) -> str:
    """Hex filename for a `_row_lookup` ROM, one per (owner, tag)."""
    return f"net_row_{_ident(owner_id)}_{_ident(tag)}.hex"


def _row_lookup(
    mb: ModuleBuilder, owner_id: str, tag: str, values: Sequence[int], gather_row: int,
    gather_commit: int, row_width: int, *, signed: bool = False,
    prefetch_row: int | None = None,
) -> tuple[int, int]:
    """A per-row compile-time lookup that does not grow a mux tree with the row count.

    `_row_lookup_kind` picks ``"const"``, ``"mux"`` or ``"rom"``. The ROM case stores
    ``values`` in a `nircast_ram_sp` whose ``INIT_FILE`` `_render_core_hex_files`
    writes. It is addressed by a combinational ``gather_row + 1`` (wrapping), not by
    ``next_gather_row``/``gather_commit``, because `last_gather_cycle` gates
    ``gather_commit`` and stays on a mux tree; using it here would form a
    combinational loop.

    The ROM output is captured into a ``_held`` register on ``gather_commit`` so the
    value changes once per row and holds for the whole row. Its reset value is row 0's
    value, so no warm-up priming is needed. This is safe because every row's gather
    window is at least 2 cycles (``max(g, 1) + 1``), which is the margin a
    registered-read ROM needs between the address change and the next row boundary.

    ``prefetch_row`` (the streaming event readback, one row per cycle) is the row the
    next cycle commits: the ROM is addressed by it directly and its registered output
    is the committing row's value, so there is no ``_held`` register.
    """
    b = mb.exprs
    count = len(values)
    if signed:
        width = max((min_width(v) for v in values), default=1)

        def const_of(v: int) -> int:
            return b.const(width, _twos(v, width))
    else:
        width = _uwidth(max(values))

        def const_of(v: int) -> int:
            return b.const(width, v)

    kind = _row_lookup_kind(values)
    if kind == "const":
        return const_of(values[0]), width
    if kind == "mux":
        bus = _concat_lsb0(b, [const_of(v) for v in values])
        return _indexed_select(b, bus, gather_row, width, count), width

    # "rom": read one row ahead and hold the value across the row.
    addr_width = _uwidth(count - 1)
    if prefetch_row is not None:
        next_row_a = _extend(b, prefetch_row, row_width, addr_width, signed=False)
    else:
        at_last_row = b.op("eq", gather_row, b.const(row_width, count - 1))
        next_row = b.op(
            "mux", at_last_row, b.const(row_width, 0),
            b.op("add", gather_row, b.const(row_width, 1)),
        )
        next_row_a = _extend(b, next_row, row_width, addr_width, signed=False)
    mem_name = f"{_ident(owner_id)}_row_{_ident(tag)}"
    zero1 = b.const(1, 0)
    mb.wire(f"{mem_name}_we", 1)
    mb.assign(f"{mem_name}_we", zero1)
    mb.wire(f"{mem_name}_din", width)
    mb.assign(f"{mem_name}_din", b.const(width, 0))
    mb.wire(f"{mem_name}_addr", addr_width)
    mb.assign(f"{mem_name}_addr", next_row_a)
    dout_id = mb.wire(f"{mem_name}_dout", width)
    mb.instance(
        "nircast_ram_sp", f"u_{mem_name}",
        [
            Parameter("WIDTH", width), Parameter("DEPTH", count),
            Parameter("ADDR_WIDTH", addr_width),
            Parameter("INIT_FILE", _row_rom_hex_filename(owner_id, tag)),
        ],
        [
            ("clk", "clk"), ("we", f"{mem_name}_we"), ("addr", f"{mem_name}_addr"),
            ("din", f"{mem_name}_din"), ("dout", f"{mem_name}_dout"),
        ],
    )
    if prefetch_row is not None:
        return dout_id, width
    reset_word = _twos(values[0], width) if signed else values[0]
    held = mb.reg(f"{mem_name}_held", width, reset_value=reset_word)
    next_held = b.op("mux", gather_commit, dout_id, held)
    mb.always_ff("clk", [RegUpdate(f"{mem_name}_held", next_held)])
    return held, width


# -- one neuron's fan-in gather -------------------------------------------------------


def _resolve_term_value(
    b: Builder, term: FanInTerm, source_n: Mapping[str, int], read_tap: ReadTap,
) -> tuple[int, int, bool, int]:
    """One term's value before its weight is applied: a history read, or a fused
    block's computed sub-expression (`plan.FanInTerm.expr`, e.g. a pool fused into a
    conv or matrix stage).

    An ``expr`` is rendered with `_build_ast` at ``frac_bits=0``; the fixed-point
    scaling belongs to the next stage, applied by `_build_fan_in`'s caller per group.
    Its leaves resolve recursively. A computed value is two's complement, so it is
    returned as signed.
    """
    if term.expr is not None:
        gathered: dict[str, tuple[int, int]] = {}
        for input_decl, tap in zip(term.expr.inputs, term.expr_taps, strict=True):
            tap_id, tap_w, _, tap_event_frac_bits = _resolve_term_value(
                b, tap, source_n, read_tap
            )
            # A narrowed (1-bit) event leaf must be restored to its source's scale,
            # as in `_build_fan_in`'s weight-1 branch (leaves always have weight 1).
            # The width is `event_frac_bits + 2`, one more than `_build_fan_in`
            # uses: there is no signedness channel here and `_build_ast` treats
            # every input as signed, so the extra guard bit keeps the true value
            # `1 << event_frac_bits` from reading as negative. At
            # `event_frac_bits == 0` (binary int boundary, native-integer spikes)
            # this still turns the bit into a non-negative 0/1.
            if tap_w == 1:
                recon_w = tap_event_frac_bits + 2
                tap_id = b.op(
                    "mux", tap_id, b.const(recon_w, 1 << tap_event_frac_bits),
                    b.const(recon_w, 0),
                )
                tap_w = recon_w
            gathered[input_decl.name] = (tap_id, tap_w)
        computed = _build_ast(
            b, term.expr, state_refs={}, gathered=gathered, frac_bits=0
        )
        ref, w, _dtype = computed[term.expr.output_values["out"]]
        return ref, w, True, 0
    n = source_n[term.source]
    depth, local = divmod(term.index, n)
    return read_tap(term.source, depth, local)


def _build_fan_in(
    b: Builder, fan_in: FanIn, source_n: Mapping[str, int], read_tap: ReadTap
) -> tuple[int, int]:
    """``acc_j = sum_i W_ij * x_i`` per `FanInGroup`, built as gates.

    Each group is truncated to its own scale before the groups are summed; the
    per-block order is required for bit-exactness (see `plan.FanInGroup`).

    A 1-bit tap is a narrowed event source. Its stored bit means ``0`` or
    ``1 << event_frac_bits``, where ``event_frac_bits`` (the 4th `read_tap` element)
    is a property of the source population, not of this group's ``frac_bits``. An
    identity connection always has ``group.frac_bits == 0``, so using the group scale
    would leave the bit unscaled. Two cases:

    - weight ``±1``: rebuild the true value ``mux(bit, 1 << event_frac_bits, 0)``,
      then use the ordinary wire/negation branches.
    - any other weight: add-if-set, ``mux(bit, weight << event_frac_bits, 0)``, which
      equals ``weight * value`` without a multiplier.

    Both reduce to the plain unscaled form when ``event_frac_bits == 0``.

    A raw tap is sign-extended only when its source is signed. A source sized with
    ``WordLength.signed=False`` (e.g. a ``0.0``/``1.0`` spike) has a magnitude top
    bit, so it is zero-extended. Every value this function computes is two's
    complement. The weight-1 passthrough of an unsigned tap adds one zero guard bit,
    so every returned value can be read as signed (an output boundary's `_extend`
    assumes signed).
    """
    group_results: list[tuple[int, int]] = []
    for group in fan_in.groups:
        term_results: list[tuple[int, int]] = []
        for term in group.terms:
            tap_id, tap_w, tap_signed, event_frac_bits = _resolve_term_value(
                b, term, source_n, read_tap
            )
            weight = int(term.weight)
            if tap_w == 1 and weight not in (1, -1):
                # Add-if-set: `weight * (bit ? 1 << event_frac_bits : 0)` without
                # a multiplier.
                weight_id, w_lit = _literal_pair(b, weight)
                w_out = w_lit + event_frac_bits
                weight_ext = _extend(b, weight_id, w_lit, w_out, signed=True)
                scaled = (
                    b.shift_const("shl_const", weight_ext, event_frac_bits)
                    if event_frac_bits else weight_ext
                )
                zero_id = b.const(w_out, 0)
                term_results.append((b.op("mux", tap_id, scaled, zero_id), w_out))
                continue
            if tap_w == 1 and event_frac_bits:
                # Weight is `±1`: restore the source's true value, then use the
                # identity/negate branches below. Skipped at `event_frac_bits == 0`,
                # where the bit already is the value.
                recon_w = event_frac_bits + 1
                tap_id = b.op(
                    "mux", tap_id, b.const(recon_w, 1 << event_frac_bits),
                    b.const(recon_w, 0),
                )
                tap_w, tap_signed = recon_w, False
            if weight == 1:
                # A weight of 1 (identity or delay-only connection) is a wire.
                if tap_signed:
                    term_results.append((tap_id, tap_w))
                else:
                    w_out = tap_w + 1
                    ext = _extend(b, tap_id, tap_w, w_out, signed=False)
                    term_results.append((ext, w_out))
            elif weight == -1:
                w_out = tap_w + 1
                ext = _extend(b, tap_id, tap_w, w_out, signed=tap_signed)
                term_results.append((b.op("neg", ext), w_out))
            else:
                weight_id, w_lit = _literal_pair(b, weight)
                w_out = tap_w + w_lit
                a_ext = _extend(b, tap_id, tap_w, w_out, signed=tap_signed)
                w_ext = _extend(b, weight_id, w_lit, w_out, signed=True)
                term_results.append((b.op("mul", a_ext, w_ext), w_out))
        group_sum = _balanced_sum(b, term_results)
        if group.frac_bits:
            gid, gw = group_sum
            group_sum = (b.shift_const("ashr_const", gid, group.frac_bits), gw)
        if group.bias is not None:
            group_sum = _add_grow(b, group_sum, _literal_pair(b, int(group.bias)))
        group_results.append(group_sum)
    return _balanced_sum(b, group_results)


# -- one neuron's primitive AST -------------------------------------------------------

_COMPARE_RTL = {
    "lt": "slt",
    "le": "sle",
    "gt": "sgt",
    "ge": "sge",
    "eq": "eq",
    "ne": "ne",
}


def _const_real_mul(
    b: Builder,
    ast: PrimitiveDef,
    node: object,
    args: Sequence[tuple[int, int, DType]],
    frac_bits: int,
) -> tuple[int, int] | None:
    """A fixed-point multiply by a compile-time real constant, built as
    shift-and-subtract instead of a ``mul``. The rule (`structure.const_real_mul`) is
    shared with `resources.py` and the tests.

    `analysis/peephole.py` only strength-reduces integer literals, so a real
    ``x * 0.9375`` (raw ``240 = 2**8 - 2**4``) would otherwise keep a multiplier.

    The result equals the multiply path bit for bit, including rounding: that path
    computes ``(a * c_raw) >>> f`` with a floor shift, and this builds
    ``(a << A) - (a << B)`` at full width and then applies the same single ``>>> f``.
    Shifting each term separately would floor twice. Only a positive constant that is
    a power of two or a contiguous run of one bits qualifies.
    """
    found = const_real_mul(ast, node, frac_bits)
    if found is None:
        return None
    other, high, low, c_raw = found
    aid, aw, _ = args[other]
    cw = min_width(c_raw)
    w_full = max(aw + high + 1, frac_bits + 1)
    ext = _extend(b, aid, aw, w_full, signed=True)
    top = ext if high == 0 else b.shift_const("shl_const", ext, high)
    if low is None:
        full = top
    else:
        bottom = ext if low == 0 else b.shift_const("shl_const", ext, low)
        full = b.op("sub", top, bottom)
    shifted = b.shift_const("ashr_const", full, frac_bits)
    w_final = max(aw + cw - frac_bits, 1)
    return _extend(b, shifted, w_full, w_final, signed=True), w_final


def _build_node(
    b: Builder,
    ast: PrimitiveDef,
    node: object,
    args: Sequence[tuple[int, int, DType]],
    *,
    frac_bits: int,
) -> tuple[int, int]:
    """The gate-level realization of one non-leaf op from its resolved
    ``(ref, width, dtype)`` arguments.

    Shared by `_build_ast` (single-shot) and `_build_pipelined_ast` (per stage); an
    op's realization does not depend on which cycle its operands arrived on.
    """
    dtype = node.type
    match node.op:
        case "neg":
            ((aid, aw, adt),) = args
            w = aw + 1
            return b.op("neg", _extend(b, aid, aw, w, signed=_signed(adt))), w
        case "abs":
            ((aid, aw, adt),) = args
            w = aw + 1
            aext = _extend(b, aid, aw, w, signed=_signed(adt))
            neg = b.op("neg", aext)
            is_neg = b.op("slt", aext, b.const(w, 0))
            return b.op("mux", is_neg, neg, aext), w
        case "add" | "sub":
            (aid, aw, adt), (cid, cw, cdt) = args
            w = max(aw, cw) + 1
            aext = _extend(b, aid, aw, w, signed=_signed(adt))
            cext = _extend(b, cid, cw, w, signed=_signed(cdt))
            return b.op(node.op, aext, cext), w
        case "min" | "max":
            (aid, aw, adt), (cid, cw, cdt) = args
            w = max(aw, cw)
            aext = _extend(b, aid, aw, w, signed=_signed(adt))
            cext = _extend(b, cid, cw, w, signed=_signed(cdt))
            cmp_op = "slt" if node.op == "min" else "sgt"
            return b.op("mux", b.op(cmp_op, aext, cext), aext, cext), w
        case "clamp":
            (aid, aw, _), (loid, low, _), (hiid, hiw, _) = args
            rid, rw = _clamp_value(b, (aid, aw), (loid, low), (hiid, hiw))
            return rid, rw
        case "select":
            (condid, _, _), (aid, aw, _), (cid, cw, _) = args
            w = max(aw, cw)
            signed = dtype is not DType.BOOL
            aext = _extend(b, aid, aw, w, signed=signed)
            cext = _extend(b, cid, cw, w, signed=signed)
            return b.op("mux", condid, aext, cext), w
        case "lt" | "le" | "gt" | "ge" | "eq" | "ne":
            (aid, aw, adtype), (cid, cw, _) = args
            signed = adtype is not DType.BOOL
            w = max(aw, cw)
            aext = _extend(b, aid, aw, w, signed=signed)
            cext = _extend(b, cid, cw, w, signed=signed)
            return b.op(_COMPARE_RTL[node.op], aext, cext), 1
        case "and" | "or" | "xor":
            # `TypeRule.BOOL_ONLY`: both operands are already 1 bit, so no
            # extension.
            (aid, _, _), (cid, _, _) = args
            return b.op(node.op, aid, cid), 1
        case "not":
            ((aid, _, _),) = args
            return b.op("not", aid), 1
        case "mul":
            (aid, aw, adtype), (cid, cw, cdtype) = args
            w_raw = aw + cw
            both_real = adtype is DType.REAL and cdtype is DType.REAL
            if (
                dtype is DType.REAL and frac_bits and both_real
            ):
                reduced = _const_real_mul(b, ast, node, args, frac_bits)
                if reduced is not None:
                    return reduced
            aext = _extend(b, aid, aw, w_raw, signed=_signed(adtype))
            cext = _extend(b, cid, cw, w_raw, signed=_signed(cdtype))
            raw = b.op("mul", aext, cext)
            if dtype is DType.REAL and frac_bits and both_real:
                shifted = b.shift_const("ashr_const", raw, frac_bits)
                w_final = max(w_raw - frac_bits, 1)
                final = _extend(b, shifted, w_raw, w_final, signed=True)
                return final, w_final
            return raw, w_raw
        case "shl" | "shr":
            (aid, aw, _), _ = args
            amount_node = ast.values[node.args[1]]
            if amount_node.op != "const":
                raise NircastError(
                    "internal",
                    f"{node.op!r} with a non-constant shift amount has no RTL "
                    f"realization yet (a runtime-amount arithmetic right shift); every "
                    f"corpus network's own "
                    f"shift amount folds to a literal via peephole strength "
                    f"reduction, so this path is not exercised today",
                )
            amount = int(amount_node.value)  # type: ignore[arg-type]
            if node.op == "shl":
                w = aw + amount
                aext = _extend(b, aid, aw, w, signed=True)
                return b.shift_const("shl_const", aext, amount), w
            return b.shift_const("ashr_const", aid, amount), aw
        case _:  # pragma: no cover - VERILOG_CAPABILITIES already refused this
            raise NircastError("internal", f"op {node.op!r} has no RTL realization")


def _build_ast(
    b: Builder,
    ast: PrimitiveDef,
    *,
    state_refs: Mapping[str, tuple[int, int]],
    gathered: Mapping[str, tuple[int, int]],
    frac_bits: int,
    params: Mapping[str, tuple[int, int]] = _EMPTY_PARAMS,
) -> list[tuple[int, int, DType]]:
    """Build one RTL expression per value in ``ast.values``, in order.

    This is `interp.py::_fixed_step` evaluated into gates. The only type-dependent
    cases match that function: `const` quantization and `mul`'s post-shift. Non-leaf
    ops go to `_build_node`; this function handles the four leaf kinds.

    ``params`` is empty in spatial mode, where `NeuronPlan.ast` is fully folded. In
    cores mode a `CorePlan.ast` keeps a `param` leaf for each value that varies per
    neuron (`ParamMemory`); it is wired in as an already-quantized signal read from
    the parameter memory, like `state_in`.
    """
    computed: list[tuple[int, int, DType]] = []

    for node in ast.values:
        dtype = node.type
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
                computed.append((b.const(w, _twos(raw, w)), w, dtype))
            case "state_in":
                assert node.name is not None
                rid, rw = state_refs[node.name]
                computed.append((rid, rw, dtype))
            case "input":
                assert node.name is not None
                rid, rw = gathered[node.name]
                computed.append((rid, rw, dtype))
            case "param":
                assert node.name is not None
                if node.name not in params:  # pragma: no cover - unreachable, spatial
                    raise NircastError(
                        "internal",
                        f"a 'param' leaf ({node.name!r}) reached the RTL emitter with "
                        f"no runtime binding for it — spatial mode's per-neuron "
                        f"folding should leave no 'param' at all, and core mode's own "
                        f"CorePlan.param_memory should have an entry for every name "
                        f"that survives Population.specialized's own uniform-vs-"
                        f"varying analysis",
                    )
                rid, rw = params[node.name]
                computed.append((rid, rw, dtype))
            case "rng":  # pragma: no cover - the capability descriptor refuses every
                # stochastic primitive, in both modes.
                raise NircastError(
                    "internal",
                    "an 'rng' leaf reached the RTL emitter; the capability descriptor "
                    "refuses every stochastic primitive",
                )
            case _:
                args = [computed[a] for a in node.args]
                ref, w = _build_node(b, ast, node, args, frac_bits=frac_bits)
                computed.append((ref, w, dtype))
    return computed


def _build_ast_subset(
    b: Builder,
    ast: PrimitiveDef,
    value_ids: Sequence[int],
    *,
    state_refs: Mapping[str, tuple[int, int]],
    params: Mapping[str, tuple[int, int]],
    frac_bits: int,
) -> dict[int, tuple[int, int, DType]]:
    """`_build_ast` restricted to ``value_ids``, for the output-only pre-pass in
    `_build_core_module`.

    ``value_ids`` is `analysis.recurrence.output_dependencies(ast)`, which is closed
    under its backward walk, so walking it in the given order stays topologically
    consistent (the same argument `interp.py::_eval_step` relies on).

    There is no ``gathered`` argument: a feedthrough-free primitive's output
    dependencies touch no `input` leaf (`core_needs_output_first_split`'s
    precondition), matching `interp.py::_fixed_step_output_only`'s ``inputs={}``."""
    computed: dict[int, tuple[int, int, DType]] = {}
    for value_id in value_ids:
        node = ast.values[value_id]
        dtype = node.type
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
                computed[value_id] = (b.const(w, _twos(raw, w)), w, dtype)
            case "state_in":
                assert node.name is not None
                rid, rw = state_refs[node.name]
                computed[value_id] = (rid, rw, dtype)
            case "param":
                assert node.name is not None
                rid, rw = params[node.name]
                computed[value_id] = (rid, rw, dtype)
            case "input":  # pragma: no cover - precondition: feedthrough-free
                raise NircastError(
                    "internal",
                    f"an 'input' leaf ({node.name!r}) reached the output-only "
                    f"pre-pass evaluator; core_needs_output_first_split should have "
                    f"refused the split for this primitive",
                )
            case "rng":  # pragma: no cover - the capability descriptor refuses every
                # stochastic primitive.
                raise NircastError(
                    "internal",
                    "an 'rng' leaf reached the output-only pre-pass evaluator; the "
                    "capability descriptor refuses every stochastic primitive",
                )
            case _:
                args = [computed[a] for a in node.args]
                ref, w = _build_node(b, ast, node, args, frac_bits=frac_bits)
                computed[value_id] = (ref, w, dtype)
    return computed


# -- population sources ---------------------------------------------------------------


def _hist_port(depth: int) -> str:
    return f"hist{depth}"


# -- net_core_<core>: the time-multiplexed core datapath ------------------------------
#
# Each level takes a compile-time-known number of cycles (`structure.level_cycles`),
# memory reads are registered, and the primitive body is pipelined
# `structure.core_pipeline_depth(core)` stages deep (one AST node per stage),
# overlapped with the gather engine. See `_build_core_module`.
#
# A core module does not own history. Several cores can serve slices of one
# population, so `_build_top_module` assembles the population-wide history and every
# read a core makes, including a read of its own population, arrives through an
# ordinary `in_<source>` port.
#
# Reset is per core: after `rst` deasserts each core walks its state memory
# (addresses `0..core.n-1`) and raises `ready`. `_build_top_module` ANDs every core's
# `ready` into `net_seq`'s `cores_ready` (tied to 1 in spatial mode), which gates
# `step_ready` until every state memory is initialized.


def _uwidth(max_value: int) -> int:
    """Bits for an unsigned value in ``0..max_value`` (no sign bit)."""
    return max(1, max(max_value, 0).bit_length())


def _weight_hex_filename(core: CorePlan, port: str, index: int) -> str:
    return f"net_w_{_ident(core.id)}_{_ident(port)}_{index}.hex"


def _param_hex_filename(core: CorePlan, name: str) -> str:
    return f"net_p_{_ident(core.id)}_{_ident(name)}.hex"


def _event_entries_hex_filename(core: CorePlan, port: str, index: int) -> str:
    """Hex filename for an `EventWeightMemory` block's flat entries ROM. The column
    index lookup is a compile-time `_indexed_select` and needs no file."""
    return f"net_ev_{_ident(core.id)}_{_ident(port)}_{index}.hex"


def _boundary_weight_hex_filename(boundary: BoundaryPlan, index: int) -> str:
    """Hex filename for a boundary weight memory. A boundary has one implicit port,
    so there is no port component."""
    return f"net_bw_{_ident(boundary.name)}_{index}.hex"


def _hex_lines(values: Sequence[int], width: int) -> str:
    """Memory init file text: one two's-complement value per line, zero-padded to
    ``ceil(width/4)`` hex digits (the format `hwsim/verilator_check.py` also writes)."""
    digits = max((width + 3) // 4, 1)
    lines = [format(_twos(int(v), width), f"0{digits}x") for v in values]
    return "\n".join(lines) + "\n"


def _weight_memory_width(memory: WeightMemory) -> int:
    return max(
        (min_width(int(v)) for row in memory.weights for v in row), default=1
    )


def _csr_weight_width(memory: CSRWeightMemory) -> int:
    """The widest weight literal a CSR-scan block stores."""
    return max(
        (min_width(int(w)) for row in memory.entries for _idx, w in row), default=1
    )


def _csr_index_width(memory: CSRWeightMemory) -> int:
    """Index field width of the CSR memory word: any column ``0..source_width-1`` of
    the delay-expanded index space."""
    return _uwidth(max(memory.source_width - 1, 0))


def _csr_packed_value(index: int, weight: int, weight_w: int, idx_w: int) -> int:
    """One CSR memory word: index in the high bits, weight in the low bits. One memory
    per block instead of two in lockstep; `_build_core_module` splits it after the
    read."""
    return (_twos(index, idx_w) << weight_w) | _twos(weight, weight_w)


def _conv_kernel_width(memory: ConvWeightMemory) -> int:
    """The widest literal in ``memory.kernel``. A pool-only block has an empty kernel
    and no kernel ROM; the default of 1 only serves ROM-sizing call sites guarded by
    ``if memory.kernel:``. `_conv_bare_weight_width` gives the accumulate loop's
    weight width."""
    return max((min_width(int(v)) for v in memory.kernel), default=1)


def _conv_bare_weight_width(memory: ConvWeightMemory) -> int:
    """The bare accumulate loop's weight width for a `ConvWeightMemory`.

    A pool-only block uses a constant gain of 1 stored in 2 bits, not 1: a 1-bit ``1``
    sign-extends to -1 in the signed multiply. `resources.py::_conv_bare_weight_width`
    must match, since it sizes ``block_acc``/``bnd_*_acc`` from this.
    """
    return _conv_kernel_width(memory) if memory.kernel else 2


def _unravel_local(index: int, shape: Sequence[int]) -> tuple[int, ...]:
    """Same as `lower.py::_unravel`; duplicated to keep `emit.py` independent of
    `lower.py`."""
    pos: list[int] = []
    for dim in reversed(shape):
        pos.append(index % dim)
        index //= dim
    return tuple(reversed(pos))


def _conv_odometer_geometry(
    memory: ConvWeightMemory,
) -> tuple[tuple[int, ...], tuple[int, ...], int, int]:
    """Compile-time geometry for a conv block's live per-row odometer.

    Returns ``(virtual_shape, reset_pos, block_lo, block_hi)``. ``virtual_shape`` is
    ``(groups, per_group_out, *out_shape[1:])``, a reshape of ``out_shape`` that makes
    ``ic_base``/``oc_rel`` fall out of two nested counters with no runtime divide.
    ``reset_pos`` is core-local row 0 unraveled in that shape; ``row_start`` may be
    negative and Python's floor div/mod still give the right periodic position.
    ``[block_lo, block_hi)`` is the core-local row range this memory covers (the same
    formula as `lower.py::_weight_memories`); rows outside it are masked out of
    ``valid`` by `_build_conv_bare_address`.
    """
    out_shape = memory.out_shape
    out_n = int(np.prod(out_shape))
    per_group_out = out_shape[0] // memory.groups
    virtual_shape = (memory.groups, per_group_out, *out_shape[1:])
    reset_pos = _unravel_local(memory.row_start, virtual_shape)
    block_lo = max(0, -memory.row_start)
    block_hi = min(memory.row_count, out_n - memory.row_start)
    return virtual_shape, reset_pos, block_lo, block_hi


def _build_conv_bare_address(
    mb: ModuleBuilder, memory: ConvWeightMemory, name_prefix: str,
    gather_row: int, row_width: int, gather_cycle: int, cycle_width: int,
    start_lookup: int, start_w: int, kernel_size: int, gather_active: int,
    gather_commit: int,
) -> tuple[
    tuple[int, int], tuple[int, int], int,
    tuple[int, int], list[tuple[int, int]], int,
]:
    """Address generator for one bare (unfused) `ConvWeightMemory` step.

    Built each cycle from small wrapping counters, a per-row odometer and constants,
    with no stored address table. Returns ``((source_addr, w), (kernel_addr, w),
    valid, (ic, w), pos_values, window_first_cycle)``. Each step gets its own small
    counter set.

    Timing: the kernel counters run during the address window ``[start_lookup,
    start_lookup + kernel_size)``, one cycle ahead of the accumulate loop's window,
    to cover `nircast_ram_sp`'s registered read; tap 0's address is presented at
    ``start_lookup`` and its ``dout`` is consumed at ``start_lookup + 1``. The
    counters reset one cycle before the window (``pre_window``) so the reset never
    collides with the first cycle's advance. They form a nested ripple-carry counter,
    so no divide or modulo is needed.

    ``gather_active`` gates the window. While a core warms up, ``gather_cycle`` sits
    at 0, which is indistinguishable from the first cycle of a window with
    ``start_lookup == 0`` (every core's first step), and ``pre_window`` can never
    fire for that step. Without the gate the counters would free-run during warm-up
    and start the window at an arbitrary tap. ``gather_active`` stays true through
    the core's last row, so it changes nothing for later steps.
    """
    b = mb.exprs

    def unsigned_for_signed_math(vid: int, vw: int) -> tuple[int, int]:
        """``(vid, vw)`` zero-extended by one bit. The counters are unsigned but
        `_const_mul`/`_add_grow` treat operands as signed; without the guard bit a
        counter with its MSB set would read as negative."""
        return b.zero_extend(vid, vw + 1), vw + 1

    ndim = len(memory.kernel_shape)
    virtual_shape, reset_pos, block_lo, block_hi = _conv_odometer_geometry(memory)
    in_spatial = memory.in_shape[1:]
    kernel_shape = memory.kernel_shape
    dilation = memory.dilation
    per_group_in = memory.per_group_in
    per_group_out = virtual_shape[1]

    start_ext = _extend(b, start_lookup, start_w, cycle_width, signed=False)
    window_end = b.op("add", start_ext, b.const(cycle_width, kernel_size))
    in_window = b.op(
        "and", gather_active,
        b.op(
            "and", b.op("ge", gather_cycle, start_ext),
            b.op("lt", gather_cycle, window_end),
        ),
    )
    window_first_cycle = b.op("eq", gather_cycle, start_ext)
    # The counters must read tap 0 at `gather_cycle == start_lookup` because the
    # memory read is registered and the accumulate loop starts at `start_lookup + 1`.
    # Resetting on `gather_cycle == start_lookup` would take priority over that
    # cycle's advance and read tap 0 twice, so the reset fires one cycle earlier.
    # It is written as `gather_cycle + 1 == start_lookup` (one bit wider) so a step
    # with `start_lookup == 0` does not underflow.
    gather_cycle_wide = _extend(b, gather_cycle, cycle_width, cycle_width + 1, signed=False)
    start_ext_wide = _extend(b, start_ext, cycle_width, cycle_width + 1, signed=False)
    gather_cycle_plus_1 = b.op(
        "add", gather_cycle_wide, b.const(cycle_width + 1, 1)
    )
    pre_window = b.op("eq", gather_cycle_plus_1, start_ext_wide)

    # -- one wrapping counter per spatial dim, plus one for ic_local ----------------
    dim_counters: list[int] = []
    dim_widths: list[int] = []
    for d in range(ndim):
        w = _uwidth(max(kernel_shape[d] - 1, 0))
        reg = mb.reg(f"{name_prefix}_k{d}", w, reset_value=0)
        dim_counters.append(reg)
        dim_widths.append(w)
    ic_w = _uwidth(max(per_group_in - 1, 0))
    ic_reg = mb.reg(f"{name_prefix}_ic", ic_w, reset_value=0)

    # Ripple carry in `lower.py::_conv_kernel_taps` order: `ic_local` outermost,
    # then the spatial dims, last one fastest.
    wraps: list[int] = []
    carry = in_window
    for d in range(ndim - 1, -1, -1):
        at_max = b.op("eq", dim_counters[d], b.const(dim_widths[d], kernel_shape[d] - 1))
        wrap_this = b.op("and", carry, at_max)
        wraps.append(wrap_this)
        advance = b.op("and", carry, b.op("not", at_max))
        next_val = b.op(
            "mux", pre_window, b.const(dim_widths[d], 0),
            b.op(
                "mux", advance,
                b.op("add", dim_counters[d], b.const(dim_widths[d], 1)),
                b.op("mux", wrap_this, b.const(dim_widths[d], 0), dim_counters[d]),
            ),
        )
        mb.always_ff("clk", [RegUpdate(f"{name_prefix}_k{d}", next_val)])
        carry = wrap_this
    ic_at_max = b.op("eq", ic_reg, b.const(ic_w, per_group_in - 1))
    ic_advance = b.op("and", carry, b.op("not", ic_at_max))
    ic_wrap = b.op("and", carry, ic_at_max)
    ic_next = b.op(
        "mux", pre_window, b.const(ic_w, 0),
        b.op(
            "mux", ic_advance, b.op("add", ic_reg, b.const(ic_w, 1)),
            b.op("mux", ic_wrap, b.const(ic_w, 0), ic_reg),
        ),
    )
    mb.always_ff("clk", [RegUpdate(f"{name_prefix}_ic", ic_next)])

    # -- A per-row odometer over `virtual_shape` (groups, per_group_out, *spatial),
    # advancing once per committed row with the same ripple-carry scheme at row
    # cadence. It starts at `reset_pos` and needs no per-window reset. A core covers
    # only `memory.row_count` rows of the full `out_n` period, so on the core's last
    # row `wrap_pass` forces every digit back to `reset_pos`; otherwise the second
    # timestep would continue into the next core's rows. `gather_row` wraps the
    # same way. ------------------------------------------------------------------
    odometer_widths = [_uwidth(max(dim - 1, 0)) for dim in virtual_shape]
    odometer_regs = [
        mb.reg(f"{name_prefix}_row{d}", w, reset_value=r0)
        for d, (w, r0) in enumerate(zip(odometer_widths, reset_pos, strict=True))
    ]
    at_last_core_row = b.op(
        "eq", gather_row, b.const(row_width, memory.row_count - 1)
    )
    wrap_pass = b.op("and", gather_commit, at_last_core_row)
    row_carry = gather_commit
    for d in range(len(virtual_shape) - 1, -1, -1):
        dw = odometer_widths[d]
        at_max = b.op("eq", odometer_regs[d], b.const(dw, virtual_shape[d] - 1))
        wrap_this = b.op("and", row_carry, at_max)
        advance = b.op("and", row_carry, b.op("not", at_max))
        normal_next = b.op(
            "mux", advance, b.op("add", odometer_regs[d], b.const(dw, 1)),
            b.op("mux", wrap_this, b.const(dw, 0), odometer_regs[d]),
        )
        next_val = b.op("mux", wrap_pass, b.const(dw, reset_pos[d]), normal_next)
        mb.always_ff("clk", [RegUpdate(f"{name_prefix}_row{d}", next_val)])
        row_carry = wrap_this
    group_reg, oc_in_group_reg, *spatial_regs = odometer_regs
    group_w, oc_in_group_w, *spatial_widths = odometer_widths

    def sub_const(value: tuple[int, int], k: int) -> tuple[int, int]:
        if k == 0:
            return value
        kw = min_width(-k)
        return _add_grow(b, value, (b.const(kw, _twos(-k, kw)), kw))

    base_lookups = [
        sub_const(
            _const_mul(
                b, unsigned_for_signed_math(spatial_regs[d], spatial_widths[d]),
                memory.stride[d],
            ),
            memory.padding[d][0],
        )
        for d in range(ndim)
    ]
    ic_base_lookup = _const_mul(
        b, unsigned_for_signed_math(group_reg, group_w), per_group_in,
    )
    oc_wide = _add_grow(
        b, _const_mul(b, unsigned_for_signed_math(group_reg, group_w), per_group_out),
        unsigned_for_signed_math(oc_in_group_reg, oc_in_group_w),
    )
    oc_rel_lookup = sub_const(oc_wide, memory.kernel_oc_start)

    # Rows outside `[block_lo, block_hi)` are masked out of `valid`. `block_hi` can
    # equal `memory.row_count`, which needs one bit more than `gather_row`, so the
    # comparison is widened by a guard bit.
    row_cmp_w = row_width + 1
    gather_row_cmp = _extend(b, gather_row, row_width, row_cmp_w, signed=False)
    row_valid = b.op(
        "and",
        b.op("ge", gather_row_cmp, b.const(row_cmp_w, block_lo)),
        b.op("lt", gather_row_cmp, b.const(row_cmp_w, block_hi)),
    )

    # -- source address: ic * prod(in_spatial) + sum_d pos_d * prod(in_spatial[d+1:]),
    # `lower.py::_ravel` over `(ic, *pos)`, with constant strides through
    # `_const_mul`. `valid` checks each spatial dimension separately before
    # flattening.
    valid_terms: list[int] = [row_valid]
    pos_values: list[tuple[int, int]] = []
    for d in range(ndim):
        counter_scaled, csw = _const_mul(
            b, unsigned_for_signed_math(dim_counters[d], dim_widths[d]), dilation[d],
        )
        pos, pw = _add_grow(b, base_lookups[d], (counter_scaled, csw))
        pos_values.append((pos, pw))
        dim = in_spatial[d]
        # `dim` must be a positive signed value at the comparison width, so widen
        # `pos` first if needed.
        cmp_w = max(pw, min_width(dim) + 1)
        pos_ext = _extend(b, pos, pw, cmp_w, signed=True)
        lo_ok = b.op("sge", pos_ext, b.const(cmp_w, 0))
        hi_ok = b.op("slt", pos_ext, b.const(cmp_w, dim))
        valid_terms.append(b.op("and", lo_ok, hi_ok))
    valid = valid_terms[0]
    for t in valid_terms[1:]:
        valid = b.op("and", valid, t)

    ic_val, ic_vw = _add_grow(
        b, ic_base_lookup, unsigned_for_signed_math(ic_reg, ic_w),
    )
    ic_stride = int(np.prod(in_spatial))
    source_terms: list[tuple[int, int]] = [_const_mul(b, (ic_val, ic_vw), ic_stride)]
    for d in range(ndim):
        stride = int(np.prod(in_spatial[d + 1 :]))
        source_terms.append(_const_mul(b, pos_values[d], stride))
    source_addr, source_w = _balanced_sum(b, source_terms)

    # -- kernel address: the same arithmetic over `kernel_shape`, with
    # `oc_rel`/`ic_local` in place of `ic` (the kernel's row axis is this block's
    # output-channel range, relative to `kernel_oc_start`). No bounds check: every
    # counter here is always in range. ----------------------------------------------
    kernel_per_oc = per_group_in * int(np.prod(kernel_shape))
    oc_term, oc_tw = _const_mul(b, oc_rel_lookup, kernel_per_oc)
    kernel_size_per_ic = int(np.prod(kernel_shape))
    ic_term, ic_tw = _const_mul(
        b, unsigned_for_signed_math(ic_reg, ic_w), kernel_size_per_ic,
    )
    k_terms: list[tuple[int, int]] = [(oc_term, oc_tw), (ic_term, ic_tw)]
    for d in range(ndim):
        stride = int(np.prod(kernel_shape[d + 1 :]))
        k_terms.append(
            _const_mul(b, unsigned_for_signed_math(dim_counters[d], dim_widths[d]), stride)
        )
    kernel_addr, kernel_w = _balanced_sum(b, k_terms)

    # `ic_val`/`pos_values` (the unflattened outer position) and
    # `window_first_cycle` (`gather_cycle == start_lookup`) are returned for callers
    # that need them without recomputing.
    return (
        (source_addr, source_w), (kernel_addr, kernel_w), valid,
        (ic_val, ic_vw), pos_values, window_first_cycle,
    )


@dataclass(frozen=True, slots=True)
class _ConvLaneAddress:
    """What `_build_conv_lane_address` hands back to `_build_core_module`."""

    source: tuple[int, int]  # (source index, width) of the CURRENT tap
    kernel: tuple[int, int]  # (packed-kernel word address, width)
    valid: int  # the tap is inside the source (not a padding tap)
    #: `eq(g, G - 1)`: the slot belongs to the last lane group (`None` when G == 1).
    last_group: int | None
    #: The slot commit that carries out of the spatial digits (`None` when G == 1).
    group_wrap: int | None
    #: `(g register, width)` of the lane-group digit (`None` when G == 1).
    group: tuple[int, int] | None


def _build_conv_lane_address(
    mb: ModuleBuilder, memory: ConvWeightMemory, shape: ConvLaneShape,
    name_prefix: str, gather_cycle: int, cycle_width: int, gather_active: int,
    slot_commit: int,
) -> _ConvLaneAddress:
    """Address generator for a laned conv core (one word computes P output channels).

    A separate copy of the parts of `_build_conv_bare_address` it needs, so the
    generic generator is untouched. Differences: the tap window always starts at
    gather cycle 0 and the tap counters wrap on their own after tap ``K - 1``, so
    there is no ``pre_window`` reset; the row odometer becomes a slot odometer over
    ``(g, *spatial)`` (``g`` only with more than one lane group) advancing on
    ``slot_commit``, whose period is one pass (``G * S`` slots) so no ``wrap_pass`` is
    needed; there is no ``row_valid`` (a laned conv covers its whole population);
    ``groups == 1``, so the source channel is the tap's ``ic``; and the kernel word
    address is ``g * K + tap`` in the packed, oc-interleaved ROM."""
    b = mb.exprs

    def unsigned(vid: int, vw: int) -> tuple[int, int]:
        return b.zero_extend(vid, vw + 1), vw + 1

    ndim = len(memory.kernel_shape)
    in_spatial = memory.in_shape[1:]
    kernel_shape = memory.kernel_shape
    per_group_in = memory.per_group_in
    assert memory.groups == 1

    in_window = b.op(
        "and", gather_active,
        b.op("lt", gather_cycle, b.const(cycle_width, shape.kernel)),
    )

    # -- tap counters: `_build_conv_bare_address`'s, minus the `pre_window` reset ------
    dim_counters: list[int] = []
    dim_widths: list[int] = []
    for d in range(ndim):
        w = _uwidth(max(kernel_shape[d] - 1, 0))
        dim_counters.append(mb.reg(f"{name_prefix}_k{d}", w, reset_value=0))
        dim_widths.append(w)
    ic_w = _uwidth(max(per_group_in - 1, 0))
    ic_reg = mb.reg(f"{name_prefix}_ic", ic_w, reset_value=0)
    carry = in_window
    for d in range(ndim - 1, -1, -1):
        at_max = b.op("eq", dim_counters[d], b.const(dim_widths[d], kernel_shape[d] - 1))
        wrap_this = b.op("and", carry, at_max)
        advance = b.op("and", carry, b.op("not", at_max))
        next_val = b.op(
            "mux", advance,
            b.op("add", dim_counters[d], b.const(dim_widths[d], 1)),
            b.op("mux", wrap_this, b.const(dim_widths[d], 0), dim_counters[d]),
        )
        mb.always_ff("clk", [RegUpdate(f"{name_prefix}_k{d}", next_val)])
        carry = wrap_this
    ic_at_max = b.op("eq", ic_reg, b.const(ic_w, per_group_in - 1))
    ic_advance = b.op("and", carry, b.op("not", ic_at_max))
    ic_wrap = b.op("and", carry, ic_at_max)
    ic_next = b.op(
        "mux", ic_advance, b.op("add", ic_reg, b.const(ic_w, 1)),
        b.op("mux", ic_wrap, b.const(ic_w, 0), ic_reg),
    )
    mb.always_ff("clk", [RegUpdate(f"{name_prefix}_ic", ic_next)])

    # -- the slot odometer over (g, *spatial), spatial last-fastest -----------------
    out_spatial = tuple(int(d) for d in memory.out_shape[1:])
    digits = ((shape.groups,) if shape.groups > 1 else ()) + out_spatial
    slot_widths = [_uwidth(max(dim - 1, 0)) for dim in digits]
    slot_regs = [
        mb.reg(f"{name_prefix}_slot{d}", w, reset_value=0)
        for d, w in enumerate(slot_widths)
    ]
    slot_carry = slot_commit
    group_wrap: int | None = None
    last_group: int | None = None
    first_spatial = len(digits) - len(out_spatial)
    for d in range(len(digits) - 1, -1, -1):
        dw = slot_widths[d]
        if d == first_spatial - 1:
            group_wrap = slot_carry  # the carry out of the spatial digits
        at_max = b.op("eq", slot_regs[d], b.const(dw, digits[d] - 1))
        if d < first_spatial:
            last_group = at_max
        wrap_this = b.op("and", slot_carry, at_max)
        advance = b.op("and", slot_carry, b.op("not", at_max))
        next_val = b.op(
            "mux", advance, b.op("add", slot_regs[d], b.const(dw, 1)),
            b.op("mux", wrap_this, b.const(dw, 0), slot_regs[d]),
        )
        mb.always_ff("clk", [RegUpdate(f"{name_prefix}_slot{d}", next_val)])
        slot_carry = wrap_this
    spatial_regs = slot_regs[first_spatial:]
    spatial_widths = slot_widths[first_spatial:]

    def sub_const(value: tuple[int, int], k: int) -> tuple[int, int]:
        if k == 0:
            return value
        kw = min_width(-k)
        return _add_grow(b, value, (b.const(kw, _twos(-k, kw)), kw))

    # -- source index and validity, as in `_build_conv_bare_address` ----------------
    valid: int | None = None
    pos_values: list[tuple[int, int]] = []
    for d in range(ndim):
        base = sub_const(
            _const_mul(
                b, unsigned(spatial_regs[d], spatial_widths[d]), memory.stride[d]
            ),
            memory.padding[d][0],
        )
        counter_scaled = _const_mul(
            b, unsigned(dim_counters[d], dim_widths[d]), memory.dilation[d],
        )
        pos, pw = _add_grow(b, base, counter_scaled)
        pos_values.append((pos, pw))
        dim = in_spatial[d]
        cmp_w = max(pw, min_width(dim) + 1)
        pos_ext = _extend(b, pos, pw, cmp_w, signed=True)
        lo_ok = b.op("sge", pos_ext, b.const(cmp_w, 0))
        hi_ok = b.op("slt", pos_ext, b.const(cmp_w, dim))
        term = b.op("and", lo_ok, hi_ok)
        valid = term if valid is None else b.op("and", valid, term)
    assert valid is not None
    source_terms: list[tuple[int, int]] = [
        _const_mul(b, unsigned(ic_reg, ic_w), int(np.prod(in_spatial)))
    ]
    for d in range(ndim):
        source_terms.append(
            _const_mul(b, pos_values[d], int(np.prod(in_spatial[d + 1 :])))
        )
    source = _balanced_sum(b, source_terms)

    # -- packed kernel word address: g * K + ic * area + sum(k_d * stride_d) --------
    group: tuple[int, int] | None = (
        (slot_regs[0], slot_widths[0]) if shape.groups > 1 else None
    )
    k_terms: list[tuple[int, int]] = []
    if group is not None:
        k_terms.append(_const_mul(b, unsigned(*group), shape.kernel))
    k_terms.append(
        _const_mul(b, unsigned(ic_reg, ic_w), int(np.prod(kernel_shape)))
    )
    for d in range(ndim):
        k_terms.append(
            _const_mul(
                b, unsigned(dim_counters[d], dim_widths[d]),
                int(np.prod(kernel_shape[d + 1 :])),
            )
        )
    kernel = _balanced_sum(b, k_terms)
    return _ConvLaneAddress(
        source=source, kernel=kernel, valid=valid, last_group=last_group,
        group_wrap=group_wrap, group=group,
    )


def _conv_lane_kernel_words(
    memory: ConvWeightMemory, shape: ConvLaneShape, weight_w: int
) -> list[int]:
    """The packed, oc-interleaved kernel ROM of a laned core. Word ``g * K + tap``
    holds lane ``l``'s weight ``kernel[(g * P + l) * K + tap]`` in bits
    ``[l * weight_w +: weight_w]``, zero for padded lanes of a short last group."""
    k, p = shape.kernel, shape.lanes
    assert len(memory.kernel) == shape.channels * k
    words: list[int] = []
    for g in range(shape.groups):
        for tap in range(k):
            word = 0
            for lane in range(p):
                oc = g * p + lane
                if oc < shape.channels:
                    word |= _twos(int(memory.kernel[oc * k + tap]), weight_w) << (
                        lane * weight_w
                    )
            words.append(word)
    return words


def _conv_lane_channel_bias(
    memory: ConvWeightMemory, shape: ConvLaneShape
) -> list[int]:
    """A laned core's bias as one value per CHANNEL (the per-row `memory.bias` is
    constant over each channel's `S` positions)."""
    assert memory.bias is not None
    s = shape.spatial
    values = [int(v) for v in memory.bias]
    for c in range(shape.channels):
        assert len(set(values[c * s : (c + 1) * s])) == 1, "conv bias is per channel"
    return [values[c * s] for c in range(shape.channels)]


# -- EventWeightMemory scatter engine -------------------------------------------------
#
# A combinational priority encoder finds the next fired, unvisited source column. A
# compile-time `(base, count)` lookup (`_indexed_select` over a constant array, no ROM
# or extra cycle) gives that column's slice of a flat entries ROM of `nnz`
# `(dst_row, weight)` words, the transpose of `CSRWeightMemory`'s `(index, weight)`
# ROM. A 3-stage pipeline (entries-ROM read, destination-accumulator read with a
# 1-slot forward check, accumulate-and-write) then drains one pair per cycle.


def _event_col_base(memory: EventWeightMemory) -> tuple[int, ...]:
    """Cumulative entry offset per delay-expanded source column:
    ``col_base[c] = sum(col_nnz[:c])``."""
    col_nnz = memory.col_nnz
    return tuple(sum(col_nnz[:c]) for c in range(len(col_nnz)))


def _event_entry_row_width(row_count: int) -> int:
    return _uwidth(max(row_count - 1, 0))


def _event_entry_weight_width(memory: EventWeightMemory) -> int:
    return max(
        (min_width(int(w)) for col in memory.entries for _row, w in col), default=1
    )


def _event_entry_packed_value(
    dst_row: int, weight: int, row_w: int, weight_w: int,
) -> int:
    """One entries-ROM word: ``dst_row`` in the high bits, ``weight`` in the low bits,
    the same field order as `_csr_packed_value`."""
    return (_twos(dst_row, row_w) << weight_w) | _twos(weight, weight_w)


def _event_priority_find(b: Builder, bits: int, width: int) -> tuple[int, int]:
    """Find the lowest set bit of a ``width``-bit vector; returns ``(found, index)``.

    Bit *i* means "column *i* fired and is not yet visited". A balanced tree split at
    the largest power of two below the size: ``found = found_lo | found_hi`` and
    ``index = found_lo ? {0, idx_lo} : {1, idx_hi}``. Depth is ``log2(width)`` and mux
    cost about ``2 * width`` bits; a linear chain was the bulk of LUT growth on large
    recurrent event cores and hurt Fmax. ``index`` is meaningless when ``found`` is
    false; callers gate on ``found``."""
    idx_w = _uwidth(max(width - 1, 0))

    def rec(lo: int, n: int) -> tuple[int, int | None, int]:
        """(found, index or None when n == 1, index width)."""
        if n == 1:
            return _select(b, bits, lo, lo, width), None, 0
        w = (n - 1).bit_length()
        n_lo = 1 << (w - 1)
        f_lo, i_lo, w_lo = rec(lo, n_lo)
        f_hi, i_hi, w_hi = rec(lo + n_lo, n - n_lo)
        found = b.op("or", f_lo, f_hi)
        lo_part = None if w - 1 == 0 else _extend(b, i_lo, w_lo, w - 1, signed=False)
        if w - 1 == 0:
            hi_part = None
        elif i_hi is None:  # a one-column upper half has no index bits
            hi_part = b.const(w - 1, 0)
        else:
            hi_part = _extend(b, i_hi, w_hi, w - 1, signed=False)
        top = b.op("not", f_lo)
        if w - 1 == 0:
            return found, top, 1
        low = b.op("mux", f_lo, lo_part, hi_part)
        return found, _concat_lsb0(b, [low, top]), w

    found, index, w = rec(0, max(width, 1))
    if index is None:
        return found, b.const(idx_w, 0)
    return found, _extend(b, index, w, idx_w, signed=False)


def _lowest_set_onehot(b: Builder, bits: int, width: int) -> int:
    """One-hot of the lowest set bit of a ``width``-bit vector (zero when none), for
    ``event_pipeline=deep``.

    Uses `_event_priority_find`'s balanced split: a node keeps its upper half only
    where its lower half is empty. Equals ``1 << index`` when ``found``, but avoids
    the encode-then-decode round trip in a search's ``visited |= onehot`` loop."""

    def rec(lo: int, n: int) -> tuple[int, int]:
        if n == 1:
            bit = _select(b, bits, lo, lo, width)
            return bit, bit
        n_lo = 1 << ((n - 1).bit_length() - 1)
        any_lo, one_lo = rec(lo, n_lo)
        any_hi, one_hi = rec(lo + n_lo, n - n_lo)
        keep = b.op("not", any_lo)
        n_hi = n - n_lo
        gated = b.op(
            "and", one_hi, keep if n_hi == 1 else _concat_lsb0(b, [keep] * n_hi)
        )
        return b.op("or", any_lo, any_hi), _concat_lsb0(b, [one_lo, gated])

    return rec(0, max(width, 1))[1]


@dataclass(frozen=True, slots=True)
class _AccClear:
    """How a list engine keeps its accumulator RAM all-zero without a per-row
    ``touched`` register.

    ``initializing``/``init_addr``: the core's reset sweep writes 0 to every row.
    ``clear_en``/``clear_row``: the streaming readback's commit and the row it
    commits. That row is read the cycle before its commit, so the zero write never
    races its read, and the next step starts from zeros."""

    initializing: int
    init_addr: int
    clear_en: int
    clear_row: int


@dataclass(frozen=True, slots=True)
class _EventScatterEngine:
    """A built `EventWeightMemory` scatter engine, wired by `_build_core_module` into
    the gather/accumulate path (the second phase) and the core's ``event_done`` port."""

    done: int
    #: The destination accumulator's ``(raddr, dout)`` wires. After the scatter phase,
    #: `_build_core_module` drives ``raddr`` with ``gather_row`` and reads ``dout``
    #: (muxed with the ``touched`` bit) as the step's finalized value.
    acc_raddr: int
    acc_dout: int
    acc_width: int
    #: The ``core.n``-wide ``touched`` register, read at gather time with
    #: ``_indexed_select(acc_touched, gather_row, 1, core.n)``.
    acc_touched: int | None


def _drive_acc_zeroing(
    mb: ModuleBuilder,
    prefix: str,
    clear: _AccClear | None,
    row_w: int,
    acc_width: int,
    new_val: int,
    valid_c: int,
) -> None:
    """The accumulator RAM's write port without ``touched``: a scatter write
    (``dst_row_c``, ``new_val``), or a zero write at the reset-sweep row
    (``init_addr``) or the committing readback row (``clear_row``), which keeps the
    RAM all-zero between steps."""
    assert clear is not None
    b = mb.exprs
    zeroing = b.op("or", clear.initializing, clear.clear_en)
    dst = b.ref(f"{prefix}_dst_row_c")
    waddr = b.op(
        "mux", clear.initializing, _extend(b, clear.init_addr, b.width(clear.init_addr), row_w, signed=False),
        b.op(
            "mux", clear.clear_en,
            _extend(b, clear.clear_row, b.width(clear.clear_row), row_w, signed=False),
            dst,
        ),
    )
    mb.assign(f"{prefix}_acc_waddr", waddr)
    mb.assign(
        f"{prefix}_acc_din",
        b.op("mux", zeroing, b.const(acc_width, 0), new_val),
    )
    mb.assign(f"{prefix}_acc_we", b.op("or", valid_c, zeroing))


def _build_event_scatter_engine(
    mb: ModuleBuilder,
    core: CorePlan,
    memory: EventWeightMemory,
    port: str,
    memory_index: int,
    input_refs: Mapping[str, int],
    elem_w: int,
    elem_signed: bool,
    gather_row: int,
    row_width: int,
    start_gate: int | None = None,
    acc_clear: _AccClear | None = None,
) -> _EventScatterEngine:
    """The scatter-accumulate phase for one `EventWeightMemory` block.

    Search: `_event_priority_find` scans the block's source columns on the ordinary
    history bus ``input_refs[memory.source]``, one column at a time. A column's
    dispatch fully drains before the next search. The column's ``(base, count)``
    comes from a combinational `_indexed_select` in the same cycle, so
    ``entry_ptr``/``entry_end`` load directly on the search cycle.

    Forwarding: `nircast_ram_sdp` reads are registered and a same-cycle read of the
    address being written returns the old value. In this pipeline the accumulator
    read for entry *k+1* is always issued the cycle entry *k*'s write lands, and
    writes from earlier entries have landed at least a cycle before, so that is the
    only hazard. One forwarding slot (a registered ``(valid, data)`` copy of the
    current write) replaces the stale ``dout`` on the next cycle.

    No full accumulator clear: either a ``core.n``-wide ``touched`` register (cleared
    per timestep, set on a row's first write; the gather readback muxes an untouched
    row to 0 instead of relying on memory reset contents) or, with ``acc_clear``,
    zero writes that keep the RAM clean (`_AccClear`).

    ``gather_row``/``row_width`` let the accumulator's single read port be shared
    with the gather phase's row-by-row readback; the two phases never overlap.

    Each term is `_weighted_gather_term`: a mux against ``weight << frac_bits`` when
    ``elem_w == 1`` (the narrowed event history), a multiply otherwise, matching
    `interp.py::_gather_event`'s ``acc += weight * value``.
    """
    b = mb.exprs
    prefix = f"ev_{_ident(port)}_{memory_index}"
    source_width = memory.source_width
    row_count = core.n

    col_idx_w = _uwidth(max(source_width - 1, 0))
    row_w = _event_entry_row_width(row_count)
    weight_w = _event_entry_weight_width(memory)
    entry_word_w = row_w + weight_w
    ptr_w = _uwidth(memory.nnz)  # holds 0..nnz inclusive (an end pointer may equal nnz)
    entry_depth = max(memory.nnz, 1)
    entry_rom_addr_w = _uwidth(max(entry_depth - 1, 0))

    col_base_vals = _event_col_base(memory)
    col_count_vals = memory.col_nnz
    count_w = _uwidth(max(col_count_vals, default=0))
    col_word_w = ptr_w + count_w

    def read_only_entries() -> int:
        # The hex content is written by `_render_core_hex_files`; the instance only
        # names the file.
        init_file = _event_entries_hex_filename(core, port, memory_index)
        addr = _extend(
            b, mb.exprs.ref(f"{prefix}_entry_ptr"), ptr_w, entry_rom_addr_w,
            signed=False,
        )
        name = f"{prefix}_entries"
        mb.wire(f"{name}_we", 1)
        mb.assign(f"{name}_we", b.const(1, 0))
        mb.wire(f"{name}_din", entry_word_w)
        mb.assign(f"{name}_din", b.const(entry_word_w, 0))
        mb.wire(f"{name}_addr", entry_rom_addr_w)
        mb.assign(f"{name}_addr", addr)
        dout_id = mb.wire(f"{name}_dout", entry_word_w)
        mb.instance(
            "nircast_ram_sp", f"u_{name}",
            [
                Parameter("WIDTH", entry_word_w), Parameter("DEPTH", entry_depth),
                Parameter("ADDR_WIDTH", entry_rom_addr_w),
                Parameter("INIT_FILE", init_file),
            ],
            [
                ("clk", "clk"), ("we", f"{name}_we"), ("addr", f"{name}_addr"),
                ("din", f"{name}_din"), ("dout", f"{name}_dout"),
            ],
        )
        return dout_id

    # -- registers, declared first so every expression below can reference them ----
    visited = mb.reg(f"{prefix}_visited", source_width, reset_value=0)
    entry_ptr = mb.reg(f"{prefix}_entry_ptr", ptr_w, reset_value=0)
    entry_end = mb.reg(f"{prefix}_entry_end", ptr_w, reset_value=0)
    done = mb.reg(f"{prefix}_done", 1, reset_value=0)
    valid_r = mb.reg(f"{prefix}_valid_r", 1, reset_value=0)
    valid_c = mb.reg(f"{prefix}_valid_c", 1, reset_value=0)
    dst_row_c = mb.reg(f"{prefix}_dst_row_c", row_w, reset_value=0)
    weight_c = mb.reg(f"{prefix}_weight_c", weight_w, reset_value=0)
    disp_col = mb.reg(f"{prefix}_disp_col", col_idx_w, reset_value=0)
    value_c = mb.reg(f"{prefix}_value_c", elem_w, reset_value=0)
    touched = (
        mb.reg(f"{prefix}_touched", row_count, reset_value=0) if acc_clear is None
        else None
    )
    fwd_valid = mb.reg(f"{prefix}_fwd_valid", 1, reset_value=0)

    row_fanin_counts = [0] * row_count
    for col in memory.entries:
        for dst_row, _w in col:
            row_fanin_counts[dst_row] += 1
    guard = max(1, max(row_fanin_counts, default=1).bit_length())
    product_w = gather_term_width(weight_w, elem_w, memory.frac_bits)
    acc_width = product_w + guard
    fwd_data = mb.reg(f"{prefix}_fwd_data", acc_width, reset_value=0)

    scatter_active = b.op(
        "and", b.op("and", b.ref("enable"), b.ref("init_done")), b.op("not", done)
    )
    if start_gate is not None:
        # A fire-first core's block reading its own population: the search waits for
        # the output-only pre-pass to commit `hist0` (`output_ready_in`), or it would
        # read the history while it shifts.
        scatter_active = b.op("and", scatter_active, start_gate)

    # The source population's `hist0` commits one cycle into this core's `enable`
    # window. Dense/CSR gathers first read at `gather_cycle == 1`, but this search
    # evaluates immediately. A not-yet-committed register reads 0, so the only risk
    # is a false "nothing fired" on the first cycle latching `done`. `settled`, one
    # cycle behind `scatter_active`, gates that conclusion.
    settled = mb.reg(f"{prefix}_settled", 1, reset_value=0)

    # -- search: serial across columns, no overlap with dispatch -------------------
    dispatching = b.op(
        "or", b.op("lt", entry_ptr, entry_end), b.op("or", valid_r, valid_c)
    )
    searching = b.op("not", dispatching)

    # This block's `source_width` delay-expanded columns of the history bus, sliced
    # the same way as the dense-scan gather.
    total_source_bits = b.width(input_refs[memory.source])
    col_lo_bit = memory.col_offset * elem_w
    source_bus = _select(
        b, input_refs[memory.source], col_lo_bit + source_width * elem_w - 1,
        col_lo_bit, total_source_bits,
    ) if (col_lo_bit or source_width * elem_w != total_source_bits) else (
        input_refs[memory.source]
    )
    # A column with no fan-out can never be found: masking it at compile time keeps
    # it out of the search, the `visited` register and the column table (and spares
    # the 3 cycles a useless find would cost).
    eligible_bits = [
        b.op(
            "ne",
            _select(
                b, source_bus, (c + 1) * elem_w - 1, c * elem_w,
                source_width * elem_w,
            ),
            b.const(elem_w, 0),
        ) if col_count_vals[c] else b.const(1, 0)
        for c in range(source_width)
    ]
    nonzero_bus = _concat_lsb0(b, eligible_bits)
    eligible = b.op("and", nonzero_bus, b.op("not", visited))
    found, col_idx = _event_priority_find(b, eligible, source_width)
    found_now = b.op("and", b.op("and", searching, found), settled)

    col_bus = _concat_lsb0(
        b,
        [
            b.const(col_word_w, (base << count_w) | count)
            for base, count in zip(col_base_vals, col_count_vals, strict=True)
        ],
    ) if source_width else b.const(col_word_w, 0)
    col_word = _indexed_select(b, col_bus, col_idx, col_word_w, max(source_width, 1))
    col_count_field = _select(b, col_word, count_w - 1, 0, col_word_w)
    col_base_field = _select(b, col_word, col_word_w - 1, count_w, col_word_w)
    base_ext = _extend(b, col_base_field, ptr_w, ptr_w, signed=False)
    count_ext = _extend(b, col_count_field, count_w, ptr_w, signed=False)

    next_entry_ptr = b.op(
        "mux", found_now, base_ext,
        b.op(
            "mux", b.op("lt", entry_ptr, entry_end),
            b.op("add", entry_ptr, b.const(ptr_w, 1)), entry_ptr,
        ),
    )
    next_entry_end = b.op(
        "mux", found_now, b.op("add", base_ext, count_ext), entry_end,
    )
    onehot = b.op(
        "shl", _extend(b, b.const(1, 1), 1, source_width, signed=False),
        _extend(b, col_idx, col_idx_w, source_width, signed=False),
    ) if source_width > 1 else b.const(source_width, 1)
    next_visited = b.op("mux", found_now, b.op("or", visited, onehot), visited)
    next_done = b.op(
        "mux", b.ref("enable"),
        b.op(
            "or", done,
            b.op("and", b.op("and", searching, b.op("not", found)), settled),
        ),
        b.const(1, 0),
    )
    # The column being dispatched, loaded at `found_now` and held through its fan-out
    # list so `source_value` can be read combinationally.
    next_disp_col = b.op("mux", found_now, col_idx, disp_col)

    # -- dispatch: entries ROM -> accumulator read (+forward) -> accumulate/write --
    entry_dout = read_only_entries()
    entry_weight_field = _select(b, entry_dout, weight_w - 1, 0, entry_word_w)
    entry_row_field = _select(b, entry_dout, entry_word_w - 1, weight_w, entry_word_w)

    valid_e = b.op("lt", entry_ptr, entry_end)

    acc_raddr_id = mb.wire(f"{prefix}_acc_raddr", row_w)
    acc_waddr_id = mb.wire(f"{prefix}_acc_waddr", row_w)
    acc_we_id = mb.wire(f"{prefix}_acc_we", 1)
    acc_din_id = mb.wire(f"{prefix}_acc_din", acc_width)
    acc_dout_id = mb.wire(f"{prefix}_acc_dout", acc_width)
    mb.instance(
        "nircast_ram_sdp", f"u_{prefix}_acc",
        [
            Parameter("WIDTH", acc_width), Parameter("DEPTH", row_count),
            Parameter("ADDR_WIDTH", row_w),
        ],
        [
            ("clk", "clk"), ("we", f"{prefix}_acc_we"),
            ("waddr", f"{prefix}_acc_waddr"), ("din", f"{prefix}_acc_din"),
            ("raddr", f"{prefix}_acc_raddr"), ("dout", f"{prefix}_acc_dout"),
        ],
    )
    scatter_read_addr = entry_row_field
    combined_raddr = b.op("mux", scatter_active, scatter_read_addr, gather_row)
    mb.assign(f"{prefix}_acc_raddr", combined_raddr)
    if acc_clear is None:
        mb.assign(f"{prefix}_acc_waddr", dst_row_c)

    # `interp.py::_gather_event`: `acc += weight * value`, with `value` the
    # dispatched column's word.
    source_value = _indexed_select(b, source_bus, disp_col, elem_w, source_width)

    fwd_hit = b.op("and", valid_c, b.op("eq", entry_row_field, dst_row_c))
    raw_value = b.op("mux", fwd_valid, fwd_data, acc_dout_id)
    touched_c = (
        _indexed_select(b, touched, dst_row_c, 1, row_count)
        if touched is not None else None
    )
    product, _product_w = _weighted_gather_term(
        b, weight_c, weight_w, value_c, elem_w, memory.frac_bits,
        source_signed=elem_signed,
    )
    term_ext = _extend(b, product, product_w, acc_width, signed=True)
    if touched_c is None:
        new_val = b.op("add", raw_value, term_ext)
        _drive_acc_zeroing(mb, prefix, acc_clear, row_w, acc_width, new_val, valid_c)
    else:
        new_val = b.op(
            "mux", touched_c, b.op("add", raw_value, term_ext), term_ext,
        )
        mb.assign(f"{prefix}_acc_din", new_val)
        mb.assign(f"{prefix}_acc_we", valid_c)

    touched_decode = _concat_lsb0(
        b,
        [
            b.op("and", valid_c, b.op("eq", dst_row_c, b.const(row_w, j)))
            for j in range(row_count)
        ],
    ) if touched is not None and row_count > 1 else (
        b.op("and", valid_c, b.const(1, 1)) if touched is not None else None
    )
    # `touched` is gated on `enable`, not `scatter_active`: `scatter_active` drops
    # when `done` latches, before the gather readback reads `acc_touched`, so it
    # must hold until the timestep ends. The other registers here are internal to
    # the scatter phase and may reset early.
    next_touched = (
        b.op(
            "mux", b.ref("enable"),
            b.op("mux", scatter_active, b.op("or", touched, touched_decode), touched),
            b.const(row_count, 0),
        ) if touched is not None else None
    )

    zero_source_width = b.const(source_width, 0)
    zero_ptr = b.const(ptr_w, 0)
    zero1 = b.const(1, 0)
    mb.always_ff(
        "clk",
        [
            RegUpdate(
                f"{prefix}_visited",
                b.op("mux", scatter_active, next_visited, zero_source_width),
            ),
            RegUpdate(
                f"{prefix}_entry_ptr",
                b.op("mux", scatter_active, next_entry_ptr, zero_ptr),
            ),
            RegUpdate(
                f"{prefix}_entry_end",
                b.op("mux", scatter_active, next_entry_end, zero_ptr),
            ),
            RegUpdate(f"{prefix}_done", next_done),
            RegUpdate(
                f"{prefix}_settled",
                b.op("mux", b.ref("enable"), scatter_active, zero1),
            ),
            RegUpdate(
                f"{prefix}_valid_r", b.op("mux", scatter_active, valid_e, zero1)
            ),
            RegUpdate(
                f"{prefix}_valid_c", b.op("mux", scatter_active, valid_r, zero1)
            ),
            RegUpdate(f"{prefix}_dst_row_c", entry_row_field),
            RegUpdate(f"{prefix}_weight_c", entry_weight_field),
            RegUpdate(
                f"{prefix}_disp_col",
                b.op(
                    "mux", scatter_active, next_disp_col, b.const(col_idx_w, 0)
                ),
            ),
            RegUpdate(f"{prefix}_value_c", source_value),
            *(
                [RegUpdate(f"{prefix}_touched", next_touched)]
                if next_touched is not None else []
            ),
            RegUpdate(
                f"{prefix}_fwd_valid", b.op("mux", scatter_active, fwd_hit, zero1)
            ),
            RegUpdate(f"{prefix}_fwd_data", new_val),
        ],
    )
    # driven by `mb.assign` above
    _ = acc_waddr_id, acc_we_id, acc_din_id
    return _EventScatterEngine(
        done=done, acc_raddr=acc_raddr_id, acc_dout=acc_dout_id, acc_width=acc_width,
        acc_touched=touched,
    )


def _event_wide_word(
    memory: EventWeightMemory, col: int, row_count: int, weight_w: int | None = None
) -> int:
    """One wide ROM word: column ``col``'s weight for every core-local row, row 0 in the
    low bits (`_event_entry_weight_width` bits each, two's complement, 0 where the
    column has no entry for a row)."""
    if weight_w is None:
        weight_w = _event_entry_weight_width(memory)
    word = 0
    for dst_row, w in memory.entries[col]:
        word |= _twos(int(w), weight_w) << (dst_row * weight_w)
    return word


def _build_event_wide_engine(
    mb: ModuleBuilder,
    core: CorePlan,
    memory: EventWeightMemory,
    port: str,
    memory_index: int,
    input_refs: Mapping[str, int],
    elem_w: int,
    elem_signed: bool,
    gather_row: int,
    row_width: int,
    start_gate: int | None = None,
) -> _EventScatterEngine:
    """The scatter phase of one ``dispatch == "wide"`` `EventWeightMemory`.

    The search is the list engine's (one fired, unvisited column per cycle), but a
    found column's ROM word holds the weight for every row of the core, and each row
    has its own accumulator register. A fully connected block costs about (active
    columns) cycles instead of (active columns x rows). The accumulators are cleared
    while the core is disabled and held through readback, so an untouched row reads 0
    with no ``touched`` bookkeeping or forwarding. ``acc_dout`` is a registered row
    select with the list engine's one-cycle read latency, so `_build_core_module`'s
    readback is the same for both.
    """
    b = mb.exprs
    prefix = f"ev_{_ident(port)}_{memory_index}"
    source_width = memory.source_width
    row_count = core.n
    col_idx_w = _uwidth(max(source_width - 1, 0))
    weight_w = _event_entry_weight_width(memory)
    word_w = row_count * weight_w
    rom_addr_w = col_idx_w
    col_count_vals = memory.col_nnz

    visited = mb.reg(f"{prefix}_visited", source_width, reset_value=0)
    done = mb.reg(f"{prefix}_done", 1, reset_value=0)
    valid_c = mb.reg(f"{prefix}_valid_c", 1, reset_value=0)
    value_c = mb.reg(f"{prefix}_value_c", elem_w, reset_value=0)
    settled = mb.reg(f"{prefix}_settled", 1, reset_value=0)

    row_fanin_counts = [0] * row_count
    for col in memory.entries:
        for dst_row, _w in col:
            row_fanin_counts[dst_row] += 1
    guard = max(1, max(row_fanin_counts, default=1).bit_length())
    product_w = gather_term_width(weight_w, elem_w, memory.frac_bits)
    acc_width = product_w + guard
    # A one-bit source needs no per-lane product: a fired column adds the bare weight
    # (clock-enabled by `valid_c & value_c`), so a lane is `weight_w + guard` bits and
    # one adder; the `<< frac_bits` the list engine bakes into every term is applied
    # once, on the readback select. A multi-bit source keeps the generic product.
    bare = elem_w == 1
    lane_w = weight_w + guard if bare else acc_width
    accs = [mb.reg(f"{prefix}_acc{r}", lane_w, reset_value=0) for r in range(row_count)]

    scatter_active = b.op(
        "and", b.op("and", b.ref("enable"), b.ref("init_done")), b.op("not", done)
    )
    if start_gate is not None:
        # A fire-first core's block reading its own population: the search waits for
        # the output-only pre-pass to commit `hist0` (`output_ready_in`), or it would
        # read the history while it shifts.
        scatter_active = b.op("and", scatter_active, start_gate)

    # -- search (the list engine's, minus the dispatch phase it must wait for) ------
    total_source_bits = b.width(input_refs[memory.source])
    col_lo_bit = memory.col_offset * elem_w
    source_bus = _select(
        b, input_refs[memory.source], col_lo_bit + source_width * elem_w - 1,
        col_lo_bit, total_source_bits,
    ) if (col_lo_bit or source_width * elem_w != total_source_bits) else (
        input_refs[memory.source]
    )
    eligible_bits = [
        b.op(
            "ne",
            _select(
                b, source_bus, (c + 1) * elem_w - 1, c * elem_w,
                source_width * elem_w,
            ),
            b.const(elem_w, 0),
        ) if col_count_vals[c] else b.const(1, 0)
        for c in range(source_width)
    ]
    eligible = b.op("and", _concat_lsb0(b, eligible_bits), b.op("not", visited))
    found, col_idx = _event_priority_find(b, eligible, source_width)
    found_now = b.op("and", found, settled)
    onehot = b.op(
        "shl", _extend(b, b.const(1, 1), 1, source_width, signed=False),
        _extend(b, col_idx, col_idx_w, source_width, signed=False),
    ) if source_width > 1 else b.const(source_width, 1)
    next_visited = b.op("mux", found_now, b.op("or", visited, onehot), visited)
    next_done = b.op(
        "mux", b.ref("enable"),
        b.op(
            "or", done,
            b.op("and", b.op("and", b.op("not", found), settled), b.op("not", valid_c)),
        ),
        b.const(1, 0),
    )

    # -- the wide ROM and the lanes ---------------------------------------------------
    init_file = _event_entries_hex_filename(core, port, memory_index)
    name = f"{prefix}_wide"
    mb.wire(f"{name}_we", 1)
    mb.assign(f"{name}_we", b.const(1, 0))
    mb.wire(f"{name}_din", word_w)
    mb.assign(f"{name}_din", b.const(word_w, 0))
    mb.wire(f"{name}_addr", rom_addr_w)
    mb.assign(f"{name}_addr", col_idx)
    dout_id = mb.wire(f"{name}_dout", word_w)
    mb.instance(
        "nircast_ram_sp", f"u_{name}",
        [
            Parameter("WIDTH", word_w), Parameter("DEPTH", max(source_width, 1)),
            Parameter("ADDR_WIDTH", rom_addr_w), Parameter("INIT_FILE", init_file),
        ],
        [
            ("clk", "clk"), ("we", f"{name}_we"), ("addr", f"{name}_addr"),
            ("din", f"{name}_din"), ("dout", f"{name}_dout"),
        ],
    )
    source_value = _indexed_select(b, source_bus, col_idx, elem_w, source_width)

    updates = [
        RegUpdate(
            f"{prefix}_visited",
            b.op("mux", scatter_active, next_visited, b.const(source_width, 0)),
        ),
        RegUpdate(f"{prefix}_done", next_done),
        RegUpdate(
            f"{prefix}_valid_c",
            b.op("mux", scatter_active, found_now, b.const(1, 0)),
        ),
        RegUpdate(f"{prefix}_value_c", source_value),
        RegUpdate(
            f"{prefix}_settled",
            b.op("mux", b.ref("enable"), scatter_active, b.const(1, 0)),
        ),
    ]
    add_en = b.op("and", valid_c, value_c) if bare else valid_c
    lane_enable = b.op("or", b.op("not", b.ref("enable")), add_en)
    zero_lane = b.const(lane_w, 0)
    for r in range(row_count):
        weight_r = _select(b, dout_id, (r + 1) * weight_w - 1, r * weight_w, word_w)
        if bare:
            term = _extend(b, weight_r, weight_w, lane_w, signed=True)
        else:
            product, _ = _weighted_gather_term(
                b, weight_r, weight_w, value_c, elem_w, memory.frac_bits,
                source_signed=elem_signed,
            )
            term = _extend(b, product, product_w, lane_w, signed=True)
        # Cleared while the core is disabled, otherwise held unless a fired column
        # adds: written as an explicit clock enable so synthesis uses the flip-flop's
        # CE and reset pins instead of a mux per accumulator bit.
        updates.append(
            RegUpdate(
                f"{prefix}_acc{r}",
                b.op("mux", b.ref("enable"), b.op("add", accs[r], term), zero_lane),
                enable=lane_enable,
            )
        )
    acc_bus = _concat_lsb0(b, accs)
    acc_dout = mb.reg(f"{prefix}_acc_dout", acc_width, reset_value=0)
    picked = _indexed_select(b, acc_bus, gather_row, lane_w, row_count)
    if bare:
        picked = b.shift_const(
            "shl_const", _extend(b, picked, lane_w, acc_width, signed=True),
            memory.frac_bits,
        )
    updates.append(RegUpdate(f"{prefix}_acc_dout", picked))
    mb.always_ff("clk", updates)
    return _EventScatterEngine(
        done=done, acc_raddr=gather_row, acc_dout=acc_dout, acc_width=acc_width,
        acc_touched=b.const(row_count, (1 << row_count) - 1),
    )


def _event_merged_weight_width(memories: Sequence[EventWeightMemory]) -> int:
    """The merged ROM's per-row weight field: the widest of the group's blocks."""
    return max(_event_entry_weight_width(m) for m in memories)


def _build_event_wide_merged_engine(
    mb: ModuleBuilder,
    core: CorePlan,
    memories: Sequence[EventWeightMemory],
    port: str,
    leader_index: int,
    input_refs: Mapping[str, int],
    gather_row: int,
    row_width: int,
    start_gate: int | None = None,
) -> _EventScatterEngine:
    """One engine for a group of ``dispatch == "wide"`` blocks on one port
    (`structure.event_wide_merge_groups`).

    One concatenated ROM (block ``g``'s columns start at the sum of the earlier
    blocks' source widths), one bank of per-row lanes and one registered readback.
    The blocks' searches run in sequence (``phase``). Every source is a one-bit event
    bus, so a found column adds its bare weights. The lanes hold the plain sum of
    fired weights and no ``frac_bits`` shift is applied: for a single block the
    readback's left shift and the finalize's right shift cancel exactly, so the
    streaming finalize skips both for the leader. A follower block contributes only
    its bias (`_build_core_module`'s streaming finalize)."""
    b = mb.exprs
    prefix = f"ev_{_ident(port)}_{leader_index}"
    row_count = core.n
    groups = len(memories)
    weight_w = _event_merged_weight_width(memories)
    widths = [m.source_width for m in memories]
    offsets = [sum(widths[:g]) for g in range(groups)]
    depth = max(sum(widths), 1)
    rom_addr_w = _uwidth(depth - 1)
    word_w = row_count * weight_w
    phase_w = _uwidth(groups - 1)

    visited = [
        mb.reg(f"{prefix}_visited{g}", widths[g], reset_value=0)
        for g in range(groups)
    ]
    done = mb.reg(f"{prefix}_done", 1, reset_value=0)
    valid_c = mb.reg(f"{prefix}_valid_c", 1, reset_value=0)
    settled = mb.reg(f"{prefix}_settled", 1, reset_value=0)
    phase = mb.reg(f"{prefix}_phase", phase_w, reset_value=0)

    fanin = [0] * row_count
    for memory in memories:
        for col in memory.entries:
            for dst_row, _w in col:
                fanin[dst_row] += 1
    guard = max(1, max(fanin, default=1).bit_length())
    lane_w = weight_w + guard
    acc_width = lane_w
    accs = [mb.reg(f"{prefix}_acc{r}", lane_w, reset_value=0) for r in range(row_count)]

    scatter_active = b.op(
        "and", b.op("and", b.ref("enable"), b.ref("init_done")), b.op("not", done)
    )
    if start_gate is not None:
        # A fire-first core's block reading its own population: the search waits for
        # the output-only pre-pass to commit `hist0` (`output_ready_in`), or it would
        # read the history while it shifts.
        scatter_active = b.op("and", scatter_active, start_gate)

    # -- one search per block; the current phase's result is selected ----------------
    found_g: list[int] = []
    idx_g: list[tuple[int, int]] = []
    for g, memory in enumerate(memories):
        sw = memory.source_width
        col_idx_w = _uwidth(max(sw - 1, 0))
        total_bits = b.width(input_refs[memory.source])
        lo = memory.col_offset
        source_bus = _select(
            b, input_refs[memory.source], lo + sw - 1, lo, total_bits,
        ) if (lo or sw != total_bits) else input_refs[memory.source]
        eligible_bits = [
            b.op("ne", _select(b, source_bus, c, c, sw), b.const(1, 0))
            if memory.col_nnz[c] else b.const(1, 0)
            for c in range(sw)
        ]
        eligible = b.op("and", _concat_lsb0(b, eligible_bits), b.op("not", visited[g]))
        found, col_idx = _event_priority_find(b, eligible, sw)
        found_g.append(found)
        idx_g.append((col_idx, col_idx_w))

    def pick(values: Sequence[int]) -> int:
        chosen = values[0]
        for g in range(1, groups):
            chosen = b.op("mux", b.op("eq", phase, b.const(phase_w, g)), values[g], chosen)
        return chosen

    found = pick(found_g)
    found_now = b.op("and", found, settled)
    last_phase = b.op("eq", phase, b.const(phase_w, groups - 1))
    exhausted = b.op("and", b.op("not", found), settled)
    next_phase = b.op(
        "mux", b.op("and", exhausted, b.op("not", last_phase)),
        b.op("add", phase, b.const(phase_w, 1)), phase,
    )
    next_done = b.op(
        "mux", b.ref("enable"),
        b.op(
            "or", done,
            b.op("and", b.op("and", exhausted, last_phase), b.op("not", valid_c)),
        ),
        b.const(1, 0),
    )

    # -- the ROM address: block g's column + the block's offset ------------------------
    addrs = []
    for g in range(groups):
        col_idx, col_idx_w = idx_g[g]
        ext = _extend(b, col_idx, col_idx_w, rom_addr_w, signed=False)
        addrs.append(ext if offsets[g] == 0 else b.op("add", ext, b.const(rom_addr_w, offsets[g])))
    addr = pick(addrs)

    name = f"{prefix}_wide"
    mb.wire(f"{name}_we", 1)
    mb.assign(f"{name}_we", b.const(1, 0))
    mb.wire(f"{name}_din", word_w)
    mb.assign(f"{name}_din", b.const(word_w, 0))
    mb.wire(f"{name}_addr", rom_addr_w)
    mb.assign(f"{name}_addr", addr)
    dout_id = mb.wire(f"{name}_dout", word_w)
    mb.instance(
        "nircast_ram_sp", f"u_{name}",
        [
            Parameter("WIDTH", word_w), Parameter("DEPTH", depth),
            Parameter("ADDR_WIDTH", rom_addr_w),
            Parameter("INIT_FILE", _event_entries_hex_filename(core, port, leader_index)),
        ],
        [
            ("clk", "clk"), ("we", f"{name}_we"), ("addr", f"{name}_addr"),
            ("din", f"{name}_din"), ("dout", f"{name}_dout"),
        ],
    )

    updates = [
        RegUpdate(f"{prefix}_done", next_done),
        RegUpdate(
            f"{prefix}_valid_c", b.op("mux", scatter_active, found_now, b.const(1, 0)),
        ),
        RegUpdate(
            f"{prefix}_settled", b.op("mux", b.ref("enable"), scatter_active, b.const(1, 0)),
        ),
        RegUpdate(
            f"{prefix}_phase", b.op("mux", scatter_active, next_phase, b.const(phase_w, 0)),
        ),
    ]
    for g, memory in enumerate(memories):
        sw = memory.source_width
        col_idx, col_idx_w = idx_g[g]
        onehot = b.op(
            "shl", _extend(b, b.const(1, 1), 1, sw, signed=False),
            _extend(b, col_idx, col_idx_w, sw, signed=False),
        ) if sw > 1 else b.const(sw, 1)
        mine = b.op("and", found_now, b.op("eq", phase, b.const(phase_w, g)))
        next_visited = b.op("mux", mine, b.op("or", visited[g], onehot), visited[g])
        updates.append(
            RegUpdate(
                f"{prefix}_visited{g}",
                b.op("mux", scatter_active, next_visited, b.const(sw, 0)),
            )
        )
    lane_enable = b.op("or", b.op("not", b.ref("enable")), valid_c)
    zero_lane = b.const(lane_w, 0)
    for r in range(row_count):
        weight_r = _select(b, dout_id, (r + 1) * weight_w - 1, r * weight_w, word_w)
        term = _extend(b, weight_r, weight_w, lane_w, signed=True)
        updates.append(
            RegUpdate(
                f"{prefix}_acc{r}",
                b.op("mux", b.ref("enable"), b.op("add", accs[r], term), zero_lane),
                enable=lane_enable,
            )
        )
    acc_bus = _concat_lsb0(b, accs)
    acc_dout = mb.reg(f"{prefix}_acc_dout", acc_width, reset_value=0)
    picked = _indexed_select(b, acc_bus, gather_row, lane_w, row_count)
    updates.append(RegUpdate(f"{prefix}_acc_dout", picked))
    mb.always_ff("clk", updates)
    return _EventScatterEngine(
        done=done, acc_raddr=gather_row, acc_dout=acc_dout, acc_width=acc_width,
        acc_touched=b.const(row_count, (1 << row_count) - 1),
    )


# -- producer-written event lists (see `structure.event_list_plan`) -------------------


@dataclass(frozen=True, slots=True)
class _ListSegmentPorts:
    """One `EventListSegment` as a consumer core sees it: its count, bank and optional
    fin input ports, and the producer's append ports that write its replica."""

    cnt: int
    cnt_w: int
    fin: int | None
    bank: int
    bank_w: int
    we: str
    waddr: str
    din: str
    index_w: int
    depth: int
    offset: int
    stride: int = 1


@dataclass(frozen=True, slots=True)
class _ListWalker:
    """`_build_event_list_walker`'s outputs. ``found``: an entry is available this
    cycle (``col`` is its engine column); ``exhausted``: none is and none will come.
    ``finish`` builds the walker's register updates once the engine knows when it
    pops."""

    found: int
    exhausted: int
    col: int
    finish: Callable[[int, int], None]


def _build_event_list_walker(
    mb: ModuleBuilder, prefix: str, segs: Sequence[_ListSegmentPorts], col_w: int,
    *, lookahead: bool = False,
) -> _ListWalker:
    """Walk the lists ``segs`` in order, one entry per pop, in place of an engine's
    ``visited`` register and priority encoder.

    Each segment has its own replica (`nircast_ram_lut`, asynchronous read, addressed
    ``{bank, index}``), so the entry under the walker is valid in the cycle it is
    addressed. Registers: ``lidx`` (index in the current segment) and, for more than
    one segment, ``lseg``. At the end of a segment the walker moves in the same cycle
    to the next segment that has (or may still get) an entry, so an empty segment
    costs no cycle; a live segment (the input's shared search, still running) holds
    the walker until its ``fin``.

    ``lookahead`` (``event_pipeline=deep``, `walker_uses_lookahead`): the next
    pending segment (``lnseg``, ``lnhas``), the current segment's count (``lccnt``)
    and "on segment 0" (``lon0``) are registers, refreshed every cycle and loaded with
    the segment after ``lnseg`` when the walker moves on. ``found`` then becomes a
    compare and a mux instead of a priority encoder, count select and compare. The
    walk is cycle-for-cycle identical provided the counts of segments 1.. do not
    change on the edge into a settled cycle; they are committed lists, and only
    segment 0 may be live, which is read directly."""
    b = mb.exprs
    count = len(segs)
    if lookahead and walker_uses_lookahead(segs):
        return _build_event_list_walker_lookahead(mb, prefix, segs, col_w)
    idx_w = max(s.cnt_w for s in segs)
    idx = mb.reg(f"{prefix}_lidx", idx_w, reset_value=0)
    seg_w = _uwidth(count - 1)
    seg = mb.reg(f"{prefix}_lseg", seg_w, reset_value=0) if count > 1 else None
    douts: list[int] = []
    for i, s in enumerate(segs):
        name = f"{prefix}_l{i}"
        addr_w = s.bank_w + s.index_w
        mb.wire(f"{name}_raddr", addr_w)
        douts.append(mb.wire(f"{name}_dout", s.index_w))
        mb.instance(
            "nircast_ram_lut", f"u_{name}",
            [
                Parameter("WIDTH", s.index_w), Parameter("DEPTH", s.depth),
                Parameter("ADDR_WIDTH", addr_w),
            ],
            [
                ("clk", "clk"), ("we", s.we), ("waddr", s.waddr), ("din", s.din),
                ("raddr", f"{name}_raddr"), ("dout", f"{name}_dout"),
            ],
        )
    cnts = [_extend(b, s.cnt, s.cnt_w, idx_w, signed=False) for s in segs]
    cols = []
    for s, dout in zip(segs, douts, strict=True):
        c = _extend(b, dout, s.index_w, col_w, signed=False)
        if s.stride == 2:
            c = b.shift_const("shl_const", c, 1)
        if s.offset:
            c = b.op("add", c, b.const(col_w, s.offset))
        cols.append(c)
    zero_idx = b.const(idx_w, 0)
    if seg is None:
        only = segs[0]
        at_end = b.op("eq", idx, cnts[0])
        move = at_end if only.fin is None else b.op("and", at_end, only.fin)
        found = b.op("lt", idx, cnts[0])
        exhausted = move
        eidx = idx
        eseg = None
        col = cols[0]
    else:
        cnt_bus = _concat_lsb0(b, cnts)
        cur_cnt = _indexed_select(b, cnt_bus, seg, idx_w, count)
        at_end = b.op("eq", idx, cur_cnt)
        if any(s.fin is not None for s in segs):
            fin_bus = _concat_lsb0(
                b, [s.fin if s.fin is not None else b.const(1, 1) for s in segs]
            )
            move = b.op("and", at_end, _indexed_select(b, fin_bus, seg, 1, count))
        else:
            move = at_end
        cand = [b.const(1, 0)]
        for i in range(1, count):
            s = segs[i]
            pend = b.op("ne", s.cnt, b.const(s.cnt_w, 0))
            if s.fin is not None:
                pend = b.op("or", pend, b.op("not", s.fin))
            cand.append(b.op("and", pend, b.op("lt", seg, b.const(seg_w, i))))
        found_next, nxt = _event_priority_find(b, _concat_lsb0(b, cand), count)
        eseg = b.op("mux", move, nxt, seg)
        has = b.op("mux", move, found_next, b.const(1, 1))
        eidx = b.op("mux", move, zero_idx, idx)
        ecnt = _indexed_select(b, cnt_bus, eseg, idx_w, count)
        found = b.op("and", has, b.op("lt", eidx, ecnt))
        exhausted = b.op("and", move, b.op("not", found_next))
        col = _indexed_select(b, _concat_lsb0(b, cols), eseg, col_w, count)
    for i, s in enumerate(segs):
        index = _extend(b, eidx, idx_w, s.index_w, signed=False)
        mb.assign(f"{prefix}_l{i}_raddr", _concat_lsb0(b, [index, s.bank]))

    def finish(pop: int, active: int) -> None:
        next_idx = b.op(
            "mux", active,
            b.op("mux", pop, b.op("add", eidx, b.const(idx_w, 1)), idx), zero_idx,
        )
        updates = [RegUpdate(f"{prefix}_lidx", next_idx)]
        if seg is not None:
            assert eseg is not None
            updates.append(RegUpdate(
                f"{prefix}_lseg",
                b.op("mux", active, b.op("mux", pop, eseg, seg), b.const(seg_w, 0)),
            ))
        mb.always_ff("clk", updates)

    return _ListWalker(found=found, exhausted=exhausted, col=col, finish=finish)


def _build_event_list_walker_lookahead(
    mb: ModuleBuilder, prefix: str, segs: Sequence[_ListSegmentPorts], col_w: int,
) -> _ListWalker:
    """`_build_event_list_walker` with ``lookahead``: more than one segment, only
    segment 0 possibly live."""
    b = mb.exprs
    count = len(segs)
    idx_w = max(s.cnt_w for s in segs)
    idx = mb.reg(f"{prefix}_lidx", idx_w, reset_value=0)
    seg_w = _uwidth(count - 1)
    seg = mb.reg(f"{prefix}_lseg", seg_w, reset_value=0)
    nseg = mb.reg(f"{prefix}_lnseg", seg_w, reset_value=0)
    nhas = mb.reg(f"{prefix}_lnhas", 1, reset_value=0)
    ccnt = mb.reg(f"{prefix}_lccnt", idx_w, reset_value=0)
    on0 = mb.reg(f"{prefix}_lon0", 1, reset_value=1)
    douts: list[int] = []
    for i, s in enumerate(segs):
        name = f"{prefix}_l{i}"
        addr_w = s.bank_w + s.index_w
        mb.wire(f"{name}_raddr", addr_w)
        douts.append(mb.wire(f"{name}_dout", s.index_w))
        mb.instance(
            "nircast_ram_lut", f"u_{name}",
            [
                Parameter("WIDTH", s.index_w), Parameter("DEPTH", s.depth),
                Parameter("ADDR_WIDTH", addr_w),
            ],
            [
                ("clk", "clk"), ("we", s.we), ("waddr", s.waddr), ("din", s.din),
                ("raddr", f"{name}_raddr"), ("dout", f"{name}_dout"),
            ],
        )
    cnts = [_extend(b, s.cnt, s.cnt_w, idx_w, signed=False) for s in segs]
    cols = []
    for s, dout in zip(segs, douts, strict=True):
        c = _extend(b, dout, s.index_w, col_w, signed=False)
        if s.stride == 2:
            c = b.shift_const("shl_const", c, 1)
        if s.offset:
            c = b.op("add", c, b.const(col_w, s.offset))
        cols.append(c)
    zero_idx = b.const(idx_w, 0)
    first = segs[0]
    at_end = b.op("eq", idx, b.op("mux", on0, cnts[0], ccnt))
    move = (
        at_end if first.fin is None
        else b.op("and", at_end, b.op("or", b.op("not", on0), first.fin))
    )
    found = b.op("mux", move, nhas, b.op("not", at_end))
    exhausted = b.op("and", move, b.op("not", nhas))
    eidx = b.op("mux", move, zero_idx, idx)
    col_bus = _concat_lsb0(b, cols)
    col = b.op(
        "mux", move,
        _indexed_select(b, col_bus, nseg, col_w, count),
        _indexed_select(b, col_bus, seg, col_w, count),
    )
    for i, s in enumerate(segs):
        current = on0 if i == 0 else b.op("eq", seg, b.const(seg_w, i))
        index = _extend(
            b, b.op("mux", current, idx, zero_idx), idx_w, s.index_w, signed=False
        )
        mb.assign(f"{prefix}_l{i}_raddr", _concat_lsb0(b, [index, s.bank]))
    # The segment after `k` with an entry: pend_i = cnt_i != 0 (segments 1.. are never
    # live), searched for `k` = the current segment and `k` = `lnseg`.
    pend = [b.op("ne", segs[i].cnt, b.const(segs[i].cnt_w, 0)) for i in range(1, count)]

    def after(k: int) -> tuple[int, int]:
        cand = [b.const(1, 0)] + [
            b.op("and", pend[i - 1], b.op("lt", k, b.const(seg_w, i)))
            for i in range(1, count)
        ]
        return _event_priority_find(b, _concat_lsb0(b, cand), count)

    has_s, nxt_s = after(seg)
    has_n, nxt_n = after(nseg)
    cnt_bus = _concat_lsb0(b, cnts)

    def finish(pop: int, active: int) -> None:
        adv = b.op("and", active, b.op("and", pop, move))
        next_idx = b.op(
            "mux", active,
            b.op("mux", pop, b.op("add", eidx, b.const(idx_w, 1)), idx), zero_idx,
        )
        mb.always_ff("clk", [
            RegUpdate(f"{prefix}_lidx", next_idx),
            RegUpdate(
                f"{prefix}_lseg",
                b.op("mux", active, b.op("mux", adv, nseg, seg), b.const(seg_w, 0)),
            ),
            RegUpdate(f"{prefix}_lnseg", b.op("mux", adv, nxt_n, nxt_s)),
            RegUpdate(f"{prefix}_lnhas", b.op("mux", adv, has_n, has_s)),
            RegUpdate(
                f"{prefix}_lccnt",
                b.op(
                    "mux", adv,
                    _indexed_select(b, cnt_bus, nseg, idx_w, count),
                    _indexed_select(b, cnt_bus, seg, idx_w, count),
                ),
            ),
            RegUpdate(
                f"{prefix}_lon0",
                b.op("mux", active, b.op("mux", adv, b.const(1, 0), on0), b.const(1, 1)),
            ),
        ])

    return _ListWalker(found=found, exhausted=exhausted, col=col, finish=finish)


def _build_event_wide_list_engine(
    mb: ModuleBuilder,
    core: CorePlan,
    memories: Sequence[EventWeightMemory],
    port: str,
    leader_index: int,
    segs: Sequence[_ListSegmentPorts],
    gather_row: int,
    *,
    merged: bool,
    start_gate: int | None = None,
    lane_of: Sequence[int] | None = None,
    pipeline: bool = False,
    deep: bool = False,
) -> _EventScatterEngine:
    """A ``dispatch == "wide"`` engine (one block, or a merged group when ``merged``)
    whose columns come from `_build_event_list_walker` instead of a search.

    The ROM (block ``g``'s columns at the sum of the earlier blocks' source widths),
    lanes and registered readback are the wide engines'. A lone block keeps the lone
    engine's readback (``<< frac_bits``, undone by the finalize); a merged group keeps
    the plain lane sum. It saves one idle cycle per block over the search (the walker
    knows where its lists end) and none is spent between merged blocks.

    With ``lane_of`` (each segment's parity lane) there are two walkers over one
    dual-read ROM (`nircast_ram_rom2`): each cycle every row's accumulator adds the
    next fired column of each lane. Done when both lanes are exhausted.

    ``pipeline`` (``event_pipeline=on``): the ROM address is a register (``addr_r``
    per lane) loaded from the walker, splitting the path LUTRAM read -> offset add ->
    segment mux -> ROM address. The lane add lands one cycle later: one-lane
    ``valid_c`` gets a ``valid_p`` stage, a lane's ``addr_r`` resets to and idles at
    the zero word, and the exported ``done`` is the walker-side ``xdone`` delayed one
    cycle so the readback still starts after the last add. Costs one cycle per engine
    phase.

    ``deep`` (``event_pipeline=deep``, with ``pipeline``): the walkers use the
    lookahead and start one cycle later (``settled2``: the lookahead registers load in
    the second active cycle, after a serial source commits on the edge into it). The
    accumulators clear on ``en_r``, a local one-cycle-late copy of ``enable`` (the
    first enabled cycle still clears them, and no add lands before the fourth),
    instead of the sequencer's level bit, which fanned out to every accumulator bit
    of every core. One more cycle per engine phase."""
    b = mb.exprs
    prefix = f"ev_{_ident(port)}_{leader_index}"
    row_count = core.n
    weight_w = (
        _event_merged_weight_width(memories) if merged
        else _event_entry_weight_width(memories[0])
    )
    dual = lane_of is not None
    lane_count = 2 if dual else 1
    columns = max(sum(m.source_width for m in memories), 1)
    # The ROM has one extra all-zero word (`columns`): a lane with nothing to fetch
    # reads it, so the adders need no per-row valid gating.
    depth = columns + (1 if dual else 0)
    rom_addr_w = _uwidth(depth - 1)
    word_w = row_count * weight_w

    done = mb.reg(f"{prefix}_done", 1, reset_value=0)
    valid_c = [] if dual else [mb.reg(f"{prefix}_valid_c", 1, reset_value=0)]
    settled = mb.reg(f"{prefix}_settled", 1, reset_value=0)
    # `xdone`: the walker-side done; without the pipeline it IS `done`.
    xdone = mb.reg(f"{prefix}_xdone", 1, reset_value=0) if pipeline else done
    valid_p = (
        mb.reg(f"{prefix}_valid_p", 1, reset_value=0) if pipeline and not dual else None
    )
    fanin = [0] * row_count
    for memory in memories:
        for col in memory.entries:
            for dst_row, _w in col:
                fanin[dst_row] += 1
    guard = max(1, max(fanin, default=1).bit_length())
    lane_w = weight_w + guard
    acc_width = (
        lane_w if merged
        else gather_term_width(weight_w, 1, memories[0].frac_bits) + guard
    )
    accs = [mb.reg(f"{prefix}_acc{r}", lane_w, reset_value=0) for r in range(row_count)]

    scatter_active = b.op(
        "and", b.op("and", b.ref("enable"), b.ref("init_done")), b.op("not", xdone)
    )
    if start_gate is not None:
        scatter_active = b.op("and", scatter_active, start_gate)

    if dual:
        assert lane_of is not None
        walkers = [
            _build_event_list_walker(
                mb, f"{prefix}_L{lane}",
                [s for s, ln in zip(segs, lane_of, strict=True) if ln == lane], rom_addr_w,
                lookahead=deep,
            )
            for lane in range(2)
        ]
    else:
        walkers = [
            _build_event_list_walker(mb, prefix, segs, rom_addr_w, lookahead=deep)
        ]
    # `deep`: the walkers start one cycle later (`settled2`), so a list committed on
    # the edge into the engine's second cycle (a serial reader's source commits in the
    # reader's first cycle) is already in the lookahead registers.
    settled2 = mb.reg(f"{prefix}_settled2", 1, reset_value=0) if deep else None
    go = settled if settled2 is None else settled2
    found_now = [b.op("and", w.found, go) for w in walkers]
    exhausted = walkers[0].exhausted
    if dual:
        exhausted = b.op("and", exhausted, walkers[1].exhausted)
    next_done = b.op(
        "mux", b.ref("enable"),
        b.op("or", xdone, b.op("and", exhausted, go)),
        b.const(1, 0),
    )
    pipe_updates: list[RegUpdate] = []

    name = f"{prefix}_wide"
    if not dual:
        mb.wire(f"{name}_we", 1)
        mb.assign(f"{name}_we", b.const(1, 0))
        mb.wire(f"{name}_din", word_w)
        mb.assign(f"{name}_din", b.const(word_w, 0))
    mb.wire(f"{name}_addr", rom_addr_w)
    if dual:
        zero_word = b.const(rom_addr_w, columns)
        lane_addrs = [
            b.op(
                "mux", b.op("and", scatter_active, found_now[lane]),
                walkers[lane].col, zero_word,
            )
            for lane in range(2)
        ]
        if pipeline:
            regs = [
                mb.reg(f"{prefix}_addr_r{lane}", rom_addr_w, reset_value=columns)
                for lane in range(2)
            ]
            pipe_updates += [
                RegUpdate(f"{prefix}_addr_r{lane}", lane_addrs[lane]) for lane in range(2)
            ]
            lane_addrs = regs
        mb.assign(f"{name}_addr", lane_addrs[0])
    elif pipeline:
        addr_r = mb.reg(f"{prefix}_addr_r", rom_addr_w, reset_value=0)
        pipe_updates.append(RegUpdate(f"{prefix}_addr_r", walkers[0].col))
        mb.assign(f"{name}_addr", addr_r)
    else:
        mb.assign(f"{name}_addr", walkers[0].col)
    dout_id = mb.wire(f"{name}_dout", word_w)
    init_file = _event_entries_hex_filename(core, port, leader_index)
    if dual:
        mb.wire(f"{name}_addr2", rom_addr_w)
        mb.assign(f"{name}_addr2", lane_addrs[1])
        dout2_id = mb.wire(f"{name}_dout2", word_w)
        mb.instance(
            "nircast_ram_rom2", f"u_{name}",
            [
                Parameter("WIDTH", word_w), Parameter("DEPTH", depth),
                Parameter("ADDR_WIDTH", rom_addr_w),
                Parameter("INIT_FILE", init_file),
            ],
            [
                ("clk", "clk"), ("addr", f"{name}_addr"), ("dout", f"{name}_dout"),
                ("addr2", f"{name}_addr2"), ("dout2", f"{name}_dout2"),
            ],
        )
    else:
        mb.instance(
            "nircast_ram_sp", f"u_{name}",
            [
                Parameter("WIDTH", word_w), Parameter("DEPTH", depth),
                Parameter("ADDR_WIDTH", rom_addr_w),
                Parameter("INIT_FILE", init_file),
            ],
            [
                ("clk", "clk"), ("we", f"{name}_we"), ("addr", f"{name}_addr"),
                ("din", f"{name}_din"), ("dout", f"{name}_dout"),
            ],
        )

    if pipeline:
        updates = [
            RegUpdate(f"{prefix}_xdone", next_done),
            RegUpdate(
                f"{prefix}_done", b.op("mux", b.ref("enable"), xdone, b.const(1, 0))
            ),
            *pipe_updates,
        ]
        if valid_p is not None:
            updates.append(RegUpdate(
                f"{prefix}_valid_p",
                b.op("mux", scatter_active, found_now[0], b.const(1, 0)),
            ))
            updates.append(RegUpdate(f"{prefix}_valid_c", valid_p))
    else:
        updates = [RegUpdate(f"{prefix}_done", next_done)]
        if not dual:
            updates.append(RegUpdate(
                f"{prefix}_valid_c",
                b.op("mux", scatter_active, found_now[0], b.const(1, 0)),
            ))
    updates.append(RegUpdate(
        f"{prefix}_settled",
        b.op("mux", b.ref("enable"), scatter_active, b.const(1, 0)),
    ))
    for lane in range(lane_count):
        walkers[lane].finish(found_now[lane], scatter_active)
    acc_on = b.ref("enable")
    if deep:
        acc_on = mb.reg(f"{prefix}_en_r", 1, reset_value=0)
        updates.append(RegUpdate(f"{prefix}_en_r", b.ref("enable")))
        updates.append(RegUpdate(
            f"{prefix}_settled2",
            b.op(
                "mux", b.ref("enable"), b.op("and", scatter_active, settled),
                b.const(1, 0),
            ),
        ))
    lane_enable = None if dual else b.op("or", b.op("not", acc_on), valid_c[0])
    zero_lane = b.const(lane_w, 0)
    for r in range(row_count):
        weight_r = _select(b, dout_id, (r + 1) * weight_w - 1, r * weight_w, word_w)
        term = _extend(b, weight_r, weight_w, lane_w, signed=True)
        if dual:
            weight2_r = _select(
                b, dout2_id, (r + 1) * weight_w - 1, r * weight_w, word_w
            )
            term2 = _extend(b, weight2_r, weight_w, lane_w, signed=True)
            total = b.op("add", b.op("add", accs[r], term), term2)
        else:
            total = b.op("add", accs[r], term)
        updates.append(
            RegUpdate(
                f"{prefix}_acc{r}",
                b.op("mux", acc_on, total, zero_lane),
                enable=lane_enable,
            )
        )
    acc_bus = _concat_lsb0(b, accs)
    acc_dout = mb.reg(f"{prefix}_acc_dout", acc_width, reset_value=0)
    picked = _indexed_select(b, acc_bus, gather_row, lane_w, row_count)
    if not merged:
        picked = b.shift_const(
            "shl_const", _extend(b, picked, lane_w, acc_width, signed=True),
            memories[0].frac_bits,
        )
    updates.append(RegUpdate(f"{prefix}_acc_dout", picked))
    mb.always_ff("clk", updates)
    return _EventScatterEngine(
        done=done, acc_raddr=gather_row, acc_dout=acc_dout, acc_width=acc_width,
        acc_touched=b.const(row_count, (1 << row_count) - 1),
    )


def _build_event_scatter_list_engine(
    mb: ModuleBuilder,
    core: CorePlan,
    memory: EventWeightMemory,
    port: str,
    memory_index: int,
    segs: Sequence[_ListSegmentPorts],
    gather_row: int,
    start_gate: int | None = None,
    acc_clear: _AccClear | None = None,
) -> _EventScatterEngine:
    """`_build_event_scatter_engine` with its search replaced by
    `_build_event_list_walker`, which offers the next fired column whenever dispatch
    is idle.

    A walked column is always fired, so there is no per-column value select and no
    ``value_c``/``disp_col`` registers; every term is ``weight << frac_bits``. Dispatch,
    the accumulator RAM, forwarding and ``touched`` are the same as the scatter
    engine's."""
    b = mb.exprs
    prefix = f"ev_{_ident(port)}_{memory_index}"
    source_width = memory.source_width
    row_count = core.n

    col_idx_w = _uwidth(max(source_width - 1, 0))
    row_w = _event_entry_row_width(row_count)
    weight_w = _event_entry_weight_width(memory)
    entry_word_w = row_w + weight_w
    ptr_w = _uwidth(memory.nnz)
    entry_depth = max(memory.nnz, 1)
    entry_rom_addr_w = _uwidth(max(entry_depth - 1, 0))

    col_base_vals = _event_col_base(memory)
    col_count_vals = memory.col_nnz
    count_w = _uwidth(max(col_count_vals, default=0))
    col_word_w = ptr_w + count_w

    entry_ptr = mb.reg(f"{prefix}_entry_ptr", ptr_w, reset_value=0)
    entry_end = mb.reg(f"{prefix}_entry_end", ptr_w, reset_value=0)
    done = mb.reg(f"{prefix}_done", 1, reset_value=0)
    valid_r = mb.reg(f"{prefix}_valid_r", 1, reset_value=0)
    valid_c = mb.reg(f"{prefix}_valid_c", 1, reset_value=0)
    dst_row_c = mb.reg(f"{prefix}_dst_row_c", row_w, reset_value=0)
    weight_c = mb.reg(f"{prefix}_weight_c", weight_w, reset_value=0)
    touched = (
        mb.reg(f"{prefix}_touched", row_count, reset_value=0) if acc_clear is None
        else None
    )
    fwd_valid = mb.reg(f"{prefix}_fwd_valid", 1, reset_value=0)

    row_fanin_counts = [0] * row_count
    for col in memory.entries:
        for dst_row, _w in col:
            row_fanin_counts[dst_row] += 1
    guard = max(1, max(row_fanin_counts, default=1).bit_length())
    product_w = gather_term_width(weight_w, 1, memory.frac_bits)
    acc_width = product_w + guard
    fwd_data = mb.reg(f"{prefix}_fwd_data", acc_width, reset_value=0)

    scatter_active = b.op(
        "and", b.op("and", b.ref("enable"), b.ref("init_done")), b.op("not", done)
    )
    if start_gate is not None:
        scatter_active = b.op("and", scatter_active, start_gate)
    settled = mb.reg(f"{prefix}_settled", 1, reset_value=0)

    dispatching = b.op(
        "or", b.op("lt", entry_ptr, entry_end), b.op("or", valid_r, valid_c)
    )
    searching = b.op("not", dispatching)
    walker = _build_event_list_walker(mb, prefix, segs, col_idx_w)
    found_now = b.op("and", b.op("and", searching, walker.found), settled)

    col_bus = _concat_lsb0(
        b,
        [
            b.const(col_word_w, (base << count_w) | count)
            for base, count in zip(col_base_vals, col_count_vals, strict=True)
        ],
    ) if source_width else b.const(col_word_w, 0)
    col_word = _indexed_select(b, col_bus, walker.col, col_word_w, max(source_width, 1))
    col_count_field = _select(b, col_word, count_w - 1, 0, col_word_w)
    col_base_field = _select(b, col_word, col_word_w - 1, count_w, col_word_w)
    base_ext = _extend(b, col_base_field, ptr_w, ptr_w, signed=False)
    count_ext = _extend(b, col_count_field, count_w, ptr_w, signed=False)

    next_entry_ptr = b.op(
        "mux", found_now, base_ext,
        b.op(
            "mux", b.op("lt", entry_ptr, entry_end),
            b.op("add", entry_ptr, b.const(ptr_w, 1)), entry_ptr,
        ),
    )
    next_entry_end = b.op(
        "mux", found_now, b.op("add", base_ext, count_ext), entry_end,
    )
    next_done = b.op(
        "mux", b.ref("enable"),
        b.op(
            "or", done,
            b.op("and", b.op("and", searching, walker.exhausted), settled),
        ),
        b.const(1, 0),
    )

    init_file = _event_entries_hex_filename(core, port, memory_index)
    name = f"{prefix}_entries"
    mb.wire(f"{name}_we", 1)
    mb.assign(f"{name}_we", b.const(1, 0))
    mb.wire(f"{name}_din", entry_word_w)
    mb.assign(f"{name}_din", b.const(entry_word_w, 0))
    mb.wire(f"{name}_addr", entry_rom_addr_w)
    mb.assign(
        f"{name}_addr", _extend(b, entry_ptr, ptr_w, entry_rom_addr_w, signed=False)
    )
    entry_dout = mb.wire(f"{name}_dout", entry_word_w)
    mb.instance(
        "nircast_ram_sp", f"u_{name}",
        [
            Parameter("WIDTH", entry_word_w), Parameter("DEPTH", entry_depth),
            Parameter("ADDR_WIDTH", entry_rom_addr_w),
            Parameter("INIT_FILE", init_file),
        ],
        [
            ("clk", "clk"), ("we", f"{name}_we"), ("addr", f"{name}_addr"),
            ("din", f"{name}_din"), ("dout", f"{name}_dout"),
        ],
    )
    entry_weight_field = _select(b, entry_dout, weight_w - 1, 0, entry_word_w)
    entry_row_field = _select(b, entry_dout, entry_word_w - 1, weight_w, entry_word_w)
    valid_e = b.op("lt", entry_ptr, entry_end)

    mb.wire(f"{prefix}_acc_raddr", row_w)
    mb.wire(f"{prefix}_acc_waddr", row_w)
    mb.wire(f"{prefix}_acc_we", 1)
    mb.wire(f"{prefix}_acc_din", acc_width)
    acc_dout_id = mb.wire(f"{prefix}_acc_dout", acc_width)
    mb.instance(
        "nircast_ram_sdp", f"u_{prefix}_acc",
        [
            Parameter("WIDTH", acc_width), Parameter("DEPTH", row_count),
            Parameter("ADDR_WIDTH", row_w),
        ],
        [
            ("clk", "clk"), ("we", f"{prefix}_acc_we"),
            ("waddr", f"{prefix}_acc_waddr"), ("din", f"{prefix}_acc_din"),
            ("raddr", f"{prefix}_acc_raddr"), ("dout", f"{prefix}_acc_dout"),
        ],
    )
    mb.assign(
        f"{prefix}_acc_raddr",
        b.op("mux", scatter_active, entry_row_field, gather_row),
    )
    if acc_clear is None:
        mb.assign(f"{prefix}_acc_waddr", dst_row_c)

    fwd_hit = b.op("and", valid_c, b.op("eq", entry_row_field, dst_row_c))
    raw_value = b.op("mux", fwd_valid, fwd_data, acc_dout_id)
    touched_c = (
        _indexed_select(b, touched, dst_row_c, 1, row_count)
        if touched is not None else None
    )
    weight_ext = _extend(b, weight_c, weight_w, product_w, signed=True)
    product = (
        b.shift_const("shl_const", weight_ext, memory.frac_bits)
        if memory.frac_bits else weight_ext
    )
    term_ext = _extend(b, product, product_w, acc_width, signed=True)
    if touched_c is None:
        new_val = b.op("add", raw_value, term_ext)
        _drive_acc_zeroing(mb, prefix, acc_clear, row_w, acc_width, new_val, valid_c)
        next_touched = None
    else:
        new_val = b.op("mux", touched_c, b.op("add", raw_value, term_ext), term_ext)
        mb.assign(f"{prefix}_acc_din", new_val)
        mb.assign(f"{prefix}_acc_we", valid_c)

        touched_decode = _concat_lsb0(
            b,
            [
                b.op("and", valid_c, b.op("eq", dst_row_c, b.const(row_w, j)))
                for j in range(row_count)
            ],
        ) if row_count > 1 else b.op("and", valid_c, b.const(1, 1))
        next_touched = b.op(
            "mux", b.ref("enable"),
            b.op("mux", scatter_active, b.op("or", touched, touched_decode), touched),
            b.const(row_count, 0),
        )

    zero_ptr = b.const(ptr_w, 0)
    zero1 = b.const(1, 0)
    mb.always_ff(
        "clk",
        [
            RegUpdate(
                f"{prefix}_entry_ptr",
                b.op("mux", scatter_active, next_entry_ptr, zero_ptr),
            ),
            RegUpdate(
                f"{prefix}_entry_end",
                b.op("mux", scatter_active, next_entry_end, zero_ptr),
            ),
            RegUpdate(f"{prefix}_done", next_done),
            RegUpdate(
                f"{prefix}_settled",
                b.op("mux", b.ref("enable"), scatter_active, zero1),
            ),
            RegUpdate(
                f"{prefix}_valid_r", b.op("mux", scatter_active, valid_e, zero1)
            ),
            RegUpdate(
                f"{prefix}_valid_c", b.op("mux", scatter_active, valid_r, zero1)
            ),
            RegUpdate(f"{prefix}_dst_row_c", entry_row_field),
            RegUpdate(f"{prefix}_weight_c", entry_weight_field),
            *(
                [RegUpdate(f"{prefix}_touched", next_touched)]
                if next_touched is not None else []
            ),
            RegUpdate(
                f"{prefix}_fwd_valid", b.op("mux", scatter_active, fwd_hit, zero1)
            ),
            RegUpdate(f"{prefix}_fwd_data", new_val),
        ],
    )
    walker.finish(found_now, scatter_active)
    return _EventScatterEngine(
        done=done, acc_raddr=b.ref(f"{prefix}_acc_raddr"), acc_dout=acc_dout_id,
        acc_width=acc_width, acc_touched=touched,
    )


def _param_dtype(core: CorePlan, name: str) -> DType:
    return next(n.type for n in core.ast.values if n.op == "param" and n.name == name)


def _quantize_for_core(value: float, dtype: DType, frac_bits: int) -> int:
    """A parameter's memory word, quantized with the same rule as `_build_ast`'s
    `const` case. The emitter wires a `param` in as a signal with no quantization at
    use time, so the stored word must already be quantized."""
    if dtype is DType.REAL and frac_bits:
        return round(float(value) * (1 << frac_bits))
    return int(value)


@dataclass(frozen=True, slots=True)
class _GatherStep:
    """One block's span of gather cycles within each core-local row.

    Blocks run serially with no overlap. ``starts[row]`` is the block's first
    address-issue cycle in that row's gather phase; the window covers
    ``[starts[row], starts[row] + widths[row]]`` inclusive (issue cycles plus one
    drain cycle for the registered read).

    Both are ``core.n``-long arrays because a CSR-scan block's nonzero count varies by
    row, which makes every later block's start vary too. In a dense-only core every
    entry is equal, so `_row_lookup` produces plain constants.
    """

    port: str
    memory_index: int
    starts: tuple[int, ...]
    widths: tuple[int, ...]


def _gather_schedule(core: CorePlan) -> list[_GatherStep]:
    """Every contributing block's per-row cycle span, back to back, ports in sorted
    order so the schedule is deterministic.

    ``t[row]`` is tracked per row, so a row whose earlier CSR-scan steps ran short
    starts later steps sooner. A CSR-scan block with no entries in its row range
    contributes no step: a zero-depth memory has no RTL realization."""
    steps: list[_GatherStep] = []
    t = [0] * core.n
    for port in sorted(core.weight_memory):
        for i, memory in enumerate(core.weight_memory[port]):
            if isinstance(memory, CSRWeightMemory):
                if memory.nnz == 0:
                    continue
                widths = memory.row_nnz
            elif isinstance(memory, EventWeightMemory):
                # The scatter phase has already settled every row's accumulator
                # before the gather sequencer starts (`gather_active` waits for it),
                # so the gather step is one read of the finished sum per row.
                widths = (1,) * core.n
            elif isinstance(memory, ConvWeightMemory):
                # `kernel_size` cycles for every row, matching the
                # `kernel_size + 1` row cost in `structure._memory_row_cycles`.
                widths = (memory.kernel_size,) * core.n
            else:
                widths = (memory.source_width,) * core.n
            steps.append(_GatherStep(port, i, tuple(t), widths))
            # A pipelined step's drain is `PIPELINED_GATHER_LATENCY`, with no extra
            # +1: the next step may start issuing as soon as this step's accumulate
            # window closes, since each step's finalize updates `port_total` on its
            # own cycle and the next step touches `block_acc` only `latency` cycles
            # later. The once-per-row settle cycle is added after the whole schedule.
            drain = (
                PIPELINED_GATHER_LATENCY if memory_is_pipelined(memory)
                else UNPIPELINED_GATHER_LATENCY
            )
            t = [t[r] + widths[r] + drain for r in range(core.n)]
    return steps


def _wired_group_count(core: CorePlan, port: str) -> int:
    """The number of wired fan-in groups on ``port``, which must be the same for every
    row of the core: the wired-connection bus is a compile-time constant shape, so
    rows that disagree on which sources feed a port cannot be represented."""
    counts = {len(fan_in.groups) for fan_in in core.wired_fan_in.get(port, ())}
    if len(counts) > 1:
        raise NircastError(
            "internal",
            f"core {core.id!r} port {port!r}: rows disagree on wired-group count "
            f"{sorted(counts)} — no corpus fixture reaches this; the compile-time-"
            f"constant-bus realization of a wired connection assumes one uniform "
            f"shape across every neuron a core serves",
        )
    return next(iter(counts), 0)


def _wired_group_source(core: CorePlan, port: str, group_index: int) -> str:
    sources = {
        fan_in.groups[group_index].terms[0].source
        for fan_in in core.wired_fan_in.get(port, ())
        if fan_in.groups[group_index].terms
    }
    if len(sources) != 1:  # pragma: no cover - defensive; matches the count check
        raise NircastError(
            "internal",
            f"core {core.id!r} port {port!r} group {group_index}: rows disagree on "
            f"which source feeds it ({sorted(sources)})",
        )
    return next(iter(sources))


def _build_pipelined_ast(
    mb: ModuleBuilder,
    ast: PrimitiveDef,
    *,
    state_refs: Mapping[str, tuple[int, int]],
    gathered: Mapping[str, tuple[int, int]],
    params: Mapping[str, tuple[int, int]],
    frac_bits: int,
    gather_commit: int,
    pipe_active: int,
) -> dict[int, tuple[int, int, DType]]:
    """``core.ast``'s primitive body pipelined over `structure.core_pipeline_depth`
    stages, one AST node per stage. The wired fan-in path stays a single unpipelined
    cycle before the first stage.

    Every non-const leaf (``state_in``/``input``/``param``) is captured into a stage-1
    register on ``gather_commit``, the cycle the row's gather settles. A ``const`` leaf
    is wired directly to every stage that needs it. Each other node is computed from
    the previous stage's registers with `_build_node` and registered at its own
    depth; a value used more than one stage later travels through a delay chain
    (``_at``).

    Every register after stage 1 shares one enable, ``pipe_active``, so the pipeline
    advances every running cycle whether or not a stage holds a valid row. Validity
    is tracked by the row-tag/valid shift register in `_build_core_module`. Because
    each stage recomputes from the previous stage's register every cycle, an
    unchanging input just resettles to the same result, so no per-value bookkeeping
    is needed.

    Returns one entry per value id used by ``state_next``, ``output_values`` or
    ``fired``, resolved at the final stage; it is valid on the cycle
    `_build_core_module`'s ``commit_now`` fires."""
    b = mb.exprs
    depth = [0] * len(ast.values)
    for value_id, node in enumerate(ast.values):
        depth[value_id] = 1 + max((depth[a] for a in node.args), default=0)
    p = max(depth, default=1)

    const_ref: dict[int, tuple[int, int, DType]] = {}
    native: dict[int, tuple[int, int, DType]] = {}
    delayed: dict[tuple[int, int], tuple[int, int, DType]] = {}

    for value_id, node in enumerate(ast.values):
        if node.args:
            continue
        dtype = node.type
        if node.op == "const":
            assert node.value is not None
            if dtype is DType.REAL and frac_bits:
                raw = round(float(node.value) * (1 << frac_bits))
            elif dtype is DType.BOOL:
                raw = int(bool(node.value))
            else:
                raw = int(node.value)
            w = 1 if dtype is DType.BOOL else min_width(raw)
            const_ref[value_id] = (b.const(w, _twos(raw, w)), w, dtype)
            continue
        if node.op == "state_in":
            assert node.name is not None
            rid, rw = state_refs[node.name]
        elif node.op == "input":
            assert node.name is not None
            rid, rw = gathered[node.name]
        elif node.op == "param":
            assert node.name is not None
            if node.name not in params:  # pragma: no cover - as in `_build_ast`
                raise NircastError(
                    "internal",
                    f"a 'param' leaf ({node.name!r}) reached the pipelined RTL "
                    f"emitter with no runtime binding for it",
                )
            rid, rw = params[node.name]
        else:  # pragma: no cover - "rng" refused by the capability descriptor
            raise NircastError(
                "internal",
                "an 'rng' leaf reached the pipelined RTL emitter; the capability "
                "descriptor refuses every stochastic primitive",
            )
        reg_name = f"p_v{value_id}"
        reg = mb.reg(reg_name, rw, reset_value=0)
        mb.always_ff("clk", [RegUpdate(reg_name, rid, enable=gather_commit)])
        native[value_id] = (reg, rw, dtype)

    def _at(value_id: int, at_depth: int) -> tuple[int, int, DType]:
        if value_id in const_ref:
            return const_ref[value_id]
        if at_depth == depth[value_id]:
            return native[value_id]
        key = (value_id, at_depth)
        if key in delayed:
            return delayed[key]
        pref, pw, pdtype = _at(value_id, at_depth - 1)
        reg_name = f"p_v{value_id}_d{at_depth}"
        reg = mb.reg(reg_name, pw, reset_value=0)
        mb.always_ff("clk", [RegUpdate(reg_name, pref, enable=pipe_active)])
        delayed[key] = (reg, pw, pdtype)
        return delayed[key]

    for d in range(2, p + 1):
        for value_id, node in enumerate(ast.values):
            if depth[value_id] != d or not node.args:
                continue
            dtype = node.type
            args = [_at(a, d - 1) for a in node.args]
            ref, w = _build_node(b, ast, node, args, frac_bits=frac_bits)
            reg_name = f"p_v{value_id}"
            reg = mb.reg(reg_name, w, reset_value=0)
            mb.always_ff("clk", [RegUpdate(reg_name, ref, enable=pipe_active)])
            native[value_id] = (reg, w, dtype)

    roots: set[int] = set(ast.state_next.values()) | set(ast.output_values.values())
    if ast.fired is not None:
        roots.add(ast.fired)
    return {value_id: _at(value_id, p) for value_id in roots}


def _build_core_module(
    core: CorePlan,
    referenced: Mapping[str, int],
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    event_frac_bits: Mapping[str, int],
    counts: Mapping[str, int],
    config_frac_bits: int,
    needs_pool_done: bool = False,
    needs_output_first_split: bool = False,
    history_realization: Mapping[str, str] = _NO_HISTORY_REALIZATION,
    export_done: bool = False,
    event_lists: EventListPlan | None = None,
) -> tuple[Module, dict[str, tuple[int, int]]]:
    """One `CorePlan`'s time-multiplexed datapath.

    It contains the gather engine (the `_gather_schedule` span table, one weight
    memory read per cycle), the pipelined primitive body (`_build_pipelined_ast`),
    state memory (`nircast_ram_sdp`, independent read and write ports), weight and
    parameter ROMs (`nircast_ram_sp`), a per-core reset sequence and the output/probe
    capture registers.

    Two sequencers, because gathering a row and committing a row are different events
    in the overlapped schedule (`structure.core_cycles`). ``gather_row``/
    ``gather_cycle``/``gather_done`` walk each row's gather, strictly serially. A
    row-tag/valid shift register (``row_tag_s*``/``valid_s*``, one stage per pipeline
    stage) runs alongside the value pipeline, loaded with ``gather_row`` on
    ``gather_commit``. When its last stage carries a valid tag (``commit_now``), that
    row's state write and output capture happen that cycle. ``pipe_done`` guards
    against wraparound across the whole pipeline including its drain.

    ``config_frac_bits`` is ``plan.config.frac_bits``.

    ``needs_output_first_split`` (`structure.core_needs_output_first_split`) adds a
    third sequencer, ``output_row``/``output_cycle``/``output_done``, that runs before
    the gather. An undelayed self-loop through a feedthrough-free primitive needs this
    timestep's output in the gather, and that output depends only on the previous
    state, so it can be computed row by row from ``state_dout`` (2 cycles per row).
    It shares the gather's state-memory read port, since the two never run at once.
    ``output_ready`` (this core's pre-pass done) is exported so `_build_top_module`
    can AND it across the population's cores, and ``output_ready_in`` is that AND
    registered one cycle and fed back. These ports exist only when the flag is set.
    The output value itself is captured in the output-capture loop; the sequencer
    only times the commit.

    Returns ``(module, bank_col_hull)``. ``bank_col_hull`` maps each
    ``bank_<source>_<tag>_addr`` port of a CSR-scan memory-realized read to its
    column hull (`_read_source`); `render_modules` merges these for
    `_build_top_module`."""
    mb = ModuleBuilder(f"net_core_{_ident(core.id)}")
    b = mb.exprs
    mb.port("clk", 1, "input")
    mb.port("rst", 1, "input")
    mb.port("enable", 1, "input")

    schedule = _gather_schedule(core)
    # An all-event core with no wired fan-in streams one row per cycle
    # (`structure.core_is_event_streaming`) and skips the per-row window below.
    streaming = core_is_event_streaming(core)
    # Conv output-channel lanes: a laned core walks slots (one lane group at one
    # spatial position, `W` cycles each) and feeds the P finished lane sums through
    # the neuron body one row per cycle. Everything it adds is under `if laned`.
    lane = conv_lane_shape(core)
    lane_bias: list[int] | None = None
    lane_bias_kind: str | None = None
    if lane is not None:
        assert not streaming and not needs_output_first_split
        assert not any(
            f.groups for fan_ins in core.wired_fan_in.values() for f in fan_ins
        ), "a laned core has no wired fan-in"
        ((lane_port, lane_memories),) = [
            (port, memories) for port, memories in core.weight_memory.items() if memories
        ]
        (lane_memory,) = lane_memories
        assert isinstance(lane_memory, ConvWeightMemory) and lane_memory.kernel
        assert not lane_memory.average
        if lane_memory.bias is not None:
            lane_bias = _conv_lane_channel_bias(lane_memory, lane)
            lane_bias_kind = _row_lookup_kind(lane_bias)
    # Per-row gather and neuron cycle counts, derived independently of
    # `structure.core_row_gather_cycles`/`core_row_neuron_cycles` and cross-checked by
    # the hwsim harness. They are uniform in a dense-only core. The settle cycle is
    # added once per row after the whole schedule, only if the last step is pipelined.
    tail_pipelined = bool(schedule) and memory_is_pipelined(
        core.weight_memory[schedule[-1].port][schedule[-1].memory_index]
    )
    row_gather_cycles = (
        [
            sum(
                step.widths[r] + (
                    PIPELINED_GATHER_LATENCY
                    if memory_is_pipelined(
                        core.weight_memory[step.port][step.memory_index]
                    )
                    else UNPIPELINED_GATHER_LATENCY
                )
                for step in schedule
            )
            + (1 if tail_pipelined else 0)
            for r in range(core.n)
        ]
        if schedule else [0] * core.n
    )
    row_gather_window = [max(g, 1) + 1 for g in row_gather_cycles]
    gather_window = max(row_gather_window)
    row_width = _uwidth(core.n - 1)
    cycle_width = _uwidth(gather_window - 1)
    if lane is not None:
        # The slot window; `gather_row` counts slots (`slot_width` bits) while every
        # row-indexed memory keeps `row_width`.
        cycle_width = _uwidth(lane.window - 1)
    slot_width = _uwidth(lane.slots - 1) if lane is not None else row_width
    frac_bits = 0 if is_native_integer(core.ast) else config_frac_bits
    # The output capture width is `hist_widths[core.population]` (already
    # event-narrowed), not a fresh derivation from `output_widths`: `core_output`
    # feeds the top-level register that width sizes, so the two must agree.
    own_width = hist_widths[core.population]
    pipeline_depth = core_pipeline_depth(core)

    # -- external history inputs -------------------------------------------------
    needed_sources: set[str] = set()
    for fan_ins in core.wired_fan_in.values():
        for fan_in in fan_ins:
            for group in fan_in.groups:
                for term in group.terms:
                    needed_sources.add(term.source)
    for memories in core.weight_memory.values():
        for memory in memories:
            needed_sources.add(memory.source)
    # A "memory"-realized source gets no `in_<source>` port: its reads use
    # `_read_source`'s `bank_*` ports, and `_build_top_module` builds no `full_bus`
    # wiring for it, so an unwired port here would break that lookup.
    input_refs: dict[str, int] = {}
    for source in sorted(needed_sources):
        if history_realization.get(source, "shift-register") == "memory":
            continue
        depth_max = referenced[source]
        w = hist_widths[source]
        n = counts[source]
        input_refs[source] = mb.port(
            f"in_{_ident(source)}", (depth_max + 1) * n * w, "input"
        )

    # -- reset sequence: walk this core's state memory once ---------------------------
    init_done = mb.reg("init_done", 1, reset_value=0)
    init_addr = mb.reg("init_addr", row_width, reset_value=0)
    init_addr_at_max = b.op("eq", init_addr, b.const(row_width, core.n - 1))
    next_init_done = b.op("or", init_done, init_addr_at_max)
    next_init_addr = b.op(
        "mux", init_done, init_addr,
        b.op("add", init_addr, b.const(row_width, 1)),
    )
    mb.always_ff(
        "clk",
        [
            RegUpdate("init_done", next_init_done),
            RegUpdate("init_addr", next_init_addr),
        ],
    )
    mb.port("ready", 1, "output")
    mb.assign("ready", init_done)
    initializing = b.op("not", init_done)

    # -- the output-only pre-pass sequencer -----------------------------------------
    # Runs ahead of the gather sequencer: `gather_active` waits for
    # `output_ready_in`, which means the pre-pass result has reached the
    # population's `hist0`. The value itself is captured in the output-capture loop
    # further down.
    output_row = b.const(1, 0)
    output_commit = b.const(1, 0)
    output_ready_in: int | None = None
    if needs_output_first_split:
        output_done = mb.reg("output_done", 1, reset_value=0)
        output_row = mb.reg("output_row", row_width, reset_value=0)
        output_cycle = mb.reg("output_cycle", 1, reset_value=0)
        output_active = b.op(
            "and", b.op("and", b.ref("enable"), init_done), b.op("not", output_done)
        )
        at_last_output_cycle = b.op("eq", output_cycle, b.const(1, 1))
        at_last_output_row = b.op("eq", output_row, b.const(row_width, core.n - 1))
        next_output_cycle = b.op(
            "mux", output_active,
            b.op(
                "mux", at_last_output_cycle, b.const(1, 0),
                b.op("add", output_cycle, b.const(1, 1)),
            ),
            output_cycle,
        )
        # Pulses once per row, when `state_dout` (the previous-timestep state) has
        # settled and the pre-pass output for it is ready to latch.
        output_commit = b.op("and", output_active, at_last_output_cycle)
        finished_output_pass = b.op("and", output_commit, at_last_output_row)
        next_output_row = b.op(
            "mux", output_commit,
            b.op(
                "mux", at_last_output_row, b.const(row_width, 0),
                b.op("add", output_row, b.const(row_width, 1)),
            ),
            output_row,
        )
        next_output_done = b.op(
            "mux", b.ref("enable"), b.op("or", output_done, finished_output_pass),
            b.const(1, 0),
        )
        mb.always_ff(
            "clk",
            [
                RegUpdate("output_cycle", next_output_cycle),
                RegUpdate("output_row", next_output_row),
                RegUpdate("output_done", next_output_done),
            ],
        )
        # Exported so `_build_top_module` can AND the pre-pass done of every core of
        # this population (they may finish on different cycles). `output_ready_in` is
        # that AND registered one cycle, since a reader of a just-committed register
        # needs the extra cycle (as with `pool_done` in `level_cycles`).
        mb.port("output_ready", 1, "output")
        mb.assign("output_ready", output_done)
        mb.port("output_ready_in", 1, "input")
        output_ready_in = b.ref("output_ready_in")

    # -- the gather sequencer -------------------------------------------------------
    # -- the gather sequencer -------------------------------------------------------
    # `gather_done`: cores of unequal `n` share one `enable`, sized for the widest
    # core in the level (`structure.level_cycles`), so a smaller core finishes early
    # and would otherwise wrap to row 0 and gather again. The pipeline's drain is
    # guarded separately (`pipe_done`/`pipe_active`), since a row commits
    # `pipeline_depth` cycles after its gather settles.
    gather_done = mb.reg("gather_done", 1, reset_value=0)
    gather_row = mb.reg("gather_row", slot_width, reset_value=0)
    # Streaming readback has no `gather_cycle` (one row per cycle). Row-indexed
    # memory reads are addressed with the row the next cycle commits
    # (`next_gather_row`), so each registered read has settled by its commit.
    # `gather_primed` is the one priming cycle between the scatter phase and the
    # first commit.
    gather_cycle = (
        None if streaming else mb.reg("gather_cycle", cycle_width, reset_value=0)
    )
    gather_primed: int | None = None
    prefetch_row: int | None = None
    if streaming:
        gather_primed = mb.reg("gather_primed", 1, reset_value=0)
        prefetch_row = mb.wire("gather_row_next", row_width)

    # -- Every EventWeightMemory block's scatter phase completes before the row
    # gather starts: each engine's `done` is ANDed into `gather_active`. A core
    # with no event block builds no engines and an unchanged `gather_active`.
    event_engines: dict[tuple[str, int], _EventScatterEngine] = {}
    # Groups of wide blocks on one port share one engine (the leader's); every
    # other member is a follower with no engine of its own.
    merge_groups = event_wide_merge_groups(core)
    event_followers: set[tuple[str, int]] = set()
    event_leaders: set[tuple[str, int]] = set()
    for ev_port, port_groups in merge_groups.items():
        for group in port_groups:
            event_leaders.add((ev_port, group[0]))
            event_followers.update((ev_port, i) for i in group[1:])
    # The input ports a list-walking engine reads (shared by every engine of
    # this core that walks the same list), created on first use.
    list_ports: dict[str, int] = {}
    # A streaming core keeps its list engines' accumulator RAMs all-zero between
    # steps instead of tracking a per-row `touched` bit (`_AccClear`); `acc_clear_en`
    # is assigned the commit strobe once the sequencer exists.
    acc_clear: _AccClear | None = None
    if streaming and any(
        isinstance(m, EventWeightMemory) and m.dispatch == "list"
        for ms in core.weight_memory.values() for m in ms
    ):
        acc_clear = _AccClear(
            initializing=initializing, init_addr=init_addr,
            clear_en=mb.wire("acc_clear_en", 1), clear_row=gather_row,
        )

    def list_port(name: str, width: int) -> int:
        if name not in list_ports:
            list_ports[name] = mb.port(name, width, "input")
        return list_ports[name]

    def list_segment_ports(seg: EventListSegment) -> _ListSegmentPorts:
        assert event_lists is not None
        src = event_lists.sources[seg.source]
        si = _ident(seg.source)
        index_w = event_list_index_width(seg.cap)
        cnt_w = event_list_count_width(seg.cap)
        writer = f"evw_{si}_p{seg.producer}"
        list_port(f"{writer}_we", 1)
        list_port(f"{writer}_addr", src.bank_w + index_w)
        list_port(f"{writer}_din", index_w)
        return _ListSegmentPorts(
            cnt=list_port(f"evr_{si}_s{seg.slot}_p{seg.producer}_cnt", cnt_w),
            cnt_w=cnt_w,
            fin=(
                list_port(
                    f"evr_{si}_s{seg.slot}_fin"
                    + (f"{seg.lane}" if src.lanes > 1 else ""), 1,
                )
                if seg.live else None
            ),
            bank=list_port(f"evr_{si}_s{seg.slot}_bank", src.bank_w),
            bank_w=src.bank_w,
            we=f"{writer}_we", waddr=f"{writer}_addr", din=f"{writer}_din",
            index_w=index_w, depth=event_list_replica_depth(src, seg.cap),
            offset=seg.offset, stride=seg.stride,
        )

    for ev_port in sorted(core.weight_memory):
        for ev_i, ev_memory in enumerate(core.weight_memory[ev_port]):
            if (ev_port, ev_i) in event_followers:
                continue
            merged = next(
                (g for g in merge_groups.get(ev_port, ()) if g[0] == ev_i), None
            )
            list_segs = (
                event_lists.walkers.get((core.id, ev_port, ev_i))
                if event_lists is not None else None
            )
            if list_segs is not None:
                seg_ports = [list_segment_ports(seg) for seg in list_segs]
                row_ref = prefetch_row if prefetch_row is not None else gather_row
                members = (
                    [core.weight_memory[ev_port][i] for i in merged]
                    if merged is not None else [ev_memory]
                )
                assert all(isinstance(m, EventWeightMemory) for m in members)
                gate = (
                    output_ready_in
                    if any(m.source == core.population for m in members) else None
                )
                if merged is not None or ev_memory.dispatch == "wide":  # type: ignore[union-attr]
                    wide_lanes = (
                        [seg.lane for seg in list_segs]
                        if _is_two_lane_engine(event_lists, core.id, ev_port, ev_i)
                        else None
                    )
                    event_engines[(ev_port, ev_i)] = _build_event_wide_list_engine(
                        mb, core, members, ev_port, ev_i, seg_ports,  # type: ignore[arg-type]
                        row_ref, merged=merged is not None, start_gate=gate,
                        lane_of=wide_lanes, pipeline=event_lists.pipeline,
                        deep=event_lists.deep,
                    )
                else:
                    event_engines[(ev_port, ev_i)] = _build_event_scatter_list_engine(
                        mb, core, ev_memory, ev_port, ev_i, seg_ports,  # type: ignore[arg-type]
                        row_ref, start_gate=gate, acc_clear=acc_clear,
                    )
                continue
            if merged is not None:
                members = [core.weight_memory[ev_port][i] for i in merged]
                assert all(isinstance(m, EventWeightMemory) for m in members)
                assert all(hist_widths[m.source] == 1 for m in members)  # type: ignore[union-attr]
                event_engines[(ev_port, ev_i)] = _build_event_wide_merged_engine(
                    mb, core, members,  # type: ignore[arg-type]
                    ev_port, ev_i, input_refs,
                    prefetch_row if prefetch_row is not None else gather_row,
                    row_width,
                    start_gate=(
                        output_ready_in
                        if any(m.source == core.population for m in members)
                        else None
                    ),
                )
                continue
            if isinstance(ev_memory, EventWeightMemory):
                build_engine = (
                    _build_event_wide_engine
                    if ev_memory.dispatch == "wide"
                    else _build_event_scatter_engine
                )
                event_engines[(ev_port, ev_i)] = build_engine(
                    mb, core, ev_memory, ev_port, ev_i, input_refs,
                    hist_widths[ev_memory.source], hist_signed[ev_memory.source],
                    prefetch_row if prefetch_row is not None else gather_row,
                    row_width,
                    start_gate=(
                        output_ready_in
                        if ev_memory.source == core.population else None
                    ),
                    **({"acc_clear": acc_clear} if ev_memory.dispatch != "wide" else {}),
                )
    event_all_done = b.const(1, 1)
    for engine in event_engines.values():
        event_all_done = b.op("and", event_all_done, engine.done)

    gather_active = b.op(
        "and", b.op("and", b.ref("enable"), init_done), b.op("not", gather_done)
    )
    if event_engines:
        gather_active = b.op("and", gather_active, event_all_done)
    # A core sharing a level with a promoted pool waits for the pool's gather to
    # settle (`structure.level_cycles`). `pool_done` is `_build_top_module`'s
    # `prev_ready`, one cycle behind the pool's completion; while it is low this
    # core's sequencer holds at reset.
    if needs_pool_done:
        mb.port("pool_done", 1, "input")
        gather_active = b.op("and", gather_active, b.ref("pool_done"))
    # The self-loop counterpart: a core with an output-only pre-pass waits until the
    # pre-pass result has reached the population's `hist0` (`output_ready_in`).
    if needs_output_first_split:
        assert output_ready_in is not None
        gather_active = b.op("and", gather_active, output_ready_in)
    # The last-gather-cycle test is a per-row lookup only when `row_gather_window`
    # varies by row; otherwise it is a plain constant compare.
    if streaming:
        assert gather_primed is not None and prefetch_row is not None
        at_last_gather_row = b.op("eq", gather_row, b.const(row_width, core.n - 1))
        # The primed term comes last so the non-streaming expression is unchanged.
        # `gather_primed` follows the unprimed condition by one cycle, so the first
        # commit sees every registered read (addressed with row 0 while idle) settled.
        mb.always_ff("clk", [RegUpdate("gather_primed", gather_active)])
        gather_active = b.op("and", gather_active, gather_primed)
        # One commit per cycle for as long as the sequencer is active.
        gather_commit = gather_active
        if acc_clear is not None:
            mb.assign("acc_clear_en", gather_commit)
        next_gather_cycle = None
        at_last_gather_cycle = None
    elif lane is not None:
        # -- conv output-channel lanes: slot sequencer, address generator, feeder ----
        # `gather_row` is the slot index j (0..G*S-1) and `gather_cycle` walks the
        # slot window 0..W-1; `slot_commit` (the window's last cycle) plays the role
        # of the generic `gather_commit`. The neuron body's stage-1 strobe is the
        # feeder (`gather_commit = feed_valid`, below).
        assert gather_cycle is not None
        at_last_gather_cycle = b.op(
            "eq", gather_cycle, b.const(cycle_width, lane.window - 1)
        )
        at_last_gather_row = b.op(
            "eq", gather_row, b.const(slot_width, lane.slots - 1)
        )
        next_gather_cycle = b.op(
            "mux", gather_active,
            b.op("mux", at_last_gather_cycle, b.const(cycle_width, 0),
                 b.op("add", gather_cycle, b.const(cycle_width, 1))),
            gather_cycle,
        )
        slot_commit = b.op("and", gather_active, at_last_gather_cycle)
        finished_gather_pass = b.op("and", slot_commit, at_last_gather_row)
        next_gather_row = b.op(
            "mux", slot_commit,
            b.op("mux", at_last_gather_row, b.const(slot_width, 0),
                 b.op("add", gather_row, b.const(slot_width, 1))),
            gather_row,
        )
        next_gather_done = b.op(
            "mux", b.ref("enable"), b.op("or", gather_done, finished_gather_pass),
            b.const(1, 0),
        )
        mb.always_ff(
            "clk",
            [
                RegUpdate("gather_cycle", next_gather_cycle),
                RegUpdate("gather_row", next_gather_row),
                RegUpdate("gather_done", next_gather_done),
            ],
        )
        at_gather_start = None
        lane_addr = _build_conv_lane_address(
            mb, lane_memory, lane, f"cw_{_ident(lane_port)}_0", gather_cycle,
            cycle_width, gather_active, slot_commit,
        )
        # The feeder: `feed_left` lanes of the just-committed slot remain to feed;
        # `feed_row`/`feed_oc` are the row and channel fed this cycle. `hold_l` (built
        # with the lane accumulators, below) shifts down one lane per feed.
        feed_left_w = _uwidth(lane.lanes)
        feed_left = mb.reg("feed_left", feed_left_w, reset_value=0)
        feed_row = mb.reg("feed_row", row_width, reset_value=0)
        feed_valid = b.op("ne", feed_left, b.const(feed_left_w, 0))
        if lane.last != lane.lanes:
            assert lane_addr.last_group is not None
            lane_len = b.op(
                "mux", lane_addr.last_group, b.const(feed_left_w, lane.last),
                b.const(feed_left_w, lane.lanes),
            )
        else:
            lane_len = b.const(feed_left_w, lane.lanes)
        next_feed_left = b.op(
            "mux", slot_commit, lane_len,
            b.op(
                "mux", feed_valid,
                b.op("sub", feed_left, b.const(feed_left_w, 1)), feed_left,
            ),
        )
        # Row of lane 0 of the current slot, `g * P * S + s`: the slot index when
        # there is one lane group, else a register.
        lane_updates = [RegUpdate("feed_left", next_feed_left)]
        if lane.groups == 1:
            slot_base = _extend(b, gather_row, slot_width, row_width, signed=False)
        else:
            assert lane_addr.group_wrap is not None
            slot_base = mb.reg("slot_base", row_width, reset_value=0)
            next_slot_base = b.op(
                "mux", slot_commit,
                b.op(
                    "mux", at_last_gather_row, b.const(row_width, 0),
                    b.op(
                        "mux", lane_addr.group_wrap,
                        b.op(
                            "add", slot_base,
                            b.const(row_width, (lane.lanes - 1) * lane.spatial + 1),
                        ),
                        b.op("add", slot_base, b.const(row_width, 1)),
                    ),
                ),
                slot_base,
            )
            lane_updates.append(RegUpdate("slot_base", next_slot_base))
        next_feed_row = b.op(
            "mux", slot_commit, slot_base,
            b.op(
                "mux", feed_valid,
                b.op("add", feed_row, b.const(row_width, lane.spatial)), feed_row,
            ),
        )
        feed_row_next = mb.wire("feed_row_next", row_width)
        mb.assign("feed_row_next", next_feed_row)
        lane_updates.append(RegUpdate("feed_row", next_feed_row))
        if lane_bias_kind not in (None, "const"):
            oc_w = _uwidth(lane.channels - 1)
            feed_oc = mb.reg("feed_oc", oc_w, reset_value=0)
            # The first channel of the current slot's lane group, `g * P`.
            if lane.groups == 1:
                oc_base = b.const(oc_w, 0)
            else:
                assert lane_addr.group_wrap is not None
                oc_base = mb.reg("slot_oc", oc_w, reset_value=0)
                lane_updates.append(
                    RegUpdate(
                        "slot_oc",
                        b.op(
                            "mux", slot_commit,
                            b.op(
                                "mux", at_last_gather_row, b.const(oc_w, 0),
                                b.op(
                                    "mux", lane_addr.group_wrap,
                                    b.op("add", oc_base, b.const(oc_w, lane.lanes)),
                                    oc_base,
                                ),
                            ),
                            oc_base,
                        ),
                    )
                )
            feed_oc_next = b.op(
                "mux", slot_commit, oc_base,
                b.op(
                    "mux", feed_valid, b.op("add", feed_oc, b.const(oc_w, 1)), feed_oc,
                ),
            )
            lane_updates.append(RegUpdate("feed_oc", feed_oc_next))
        mb.always_ff("clk", lane_updates)
        gather_commit = feed_valid
        row_tag_in = feed_row
    else:
        assert gather_cycle is not None
        last_gather_cycle = _row_constant(
            b, [w - 1 for w in row_gather_window], gather_row, row_width
        )
        at_last_gather_cycle = b.op("eq", gather_cycle, last_gather_cycle)
        at_last_gather_row = b.op("eq", gather_row, b.const(row_width, core.n - 1))
        next_gather_cycle = b.op(
            "mux", gather_active,
            b.op("mux", at_last_gather_cycle, b.const(cycle_width, 0),
                 b.op("add", gather_cycle, b.const(cycle_width, 1))),
            gather_cycle,
        )
        # `gather_commit` pulses once per row, when the row's leaves
        # (`gathered[port]`, `state_dout`, `param_dout`) are settled for the first
        # pipeline stage.
        gather_commit = b.op("and", gather_active, at_last_gather_cycle)
    if lane is None:
        row_tag_in = gather_row
        finished_gather_pass = b.op("and", gather_commit, at_last_gather_row)
        next_gather_row = b.op(
            "mux", gather_commit,
            b.op("mux", at_last_gather_row, b.const(row_width, 0),
                 b.op("add", gather_row, b.const(row_width, 1))),
            gather_row,
        )
        next_gather_done = b.op(
            "mux", b.ref("enable"), b.op("or", gather_done, finished_gather_pass),
            b.const(1, 0),
        )
        if streaming:
            assert prefetch_row is not None
            mb.assign("gather_row_next", next_gather_row)
            mb.always_ff(
                "clk",
                [
                    RegUpdate("gather_row", next_gather_row),
                    RegUpdate("gather_done", next_gather_done),
                ],
            )
            at_gather_start = None
        else:
            assert gather_cycle is not None and next_gather_cycle is not None
            mb.always_ff(
                "clk",
                [
                    RegUpdate("gather_cycle", next_gather_cycle),
                    RegUpdate("gather_row", next_gather_row),
                    RegUpdate("gather_done", next_gather_done),
                ],
            )
            at_gather_start = b.op("eq", gather_cycle, b.const(cycle_width, 0))

    # -- the pipeline sequencer: row-tag/valid shift register ------------------------
    # One stage per pipeline stage. `row_tag_s1` and the leaf-capture registers in
    # `_build_pipelined_ast` both load on `gather_commit`; later stages advance on
    # `pipe_active` like the value pipeline, so they stay in lockstep. `pipe_done`
    # stays low for `pipeline_depth` cycles after `gather_done`, until the last
    # row commits.
    pipe_done = mb.reg("pipe_done", 1, reset_value=0)
    pipe_active = b.op(
        "and", b.op("and", b.ref("enable"), init_done), b.op("not", pipe_done)
    )
    row_tag_regs = [
        mb.reg(f"row_tag_s{d}", row_width, reset_value=0)
        for d in range(1, pipeline_depth + 1)
    ]
    valid_regs = [
        mb.reg(f"valid_s{d}", 1, reset_value=0)
        for d in range(1, pipeline_depth + 1)
    ]
    row_tag_updates = [RegUpdate("row_tag_s1", row_tag_in)] + [
        RegUpdate(f"row_tag_s{d}", row_tag_regs[d - 2])
        for d in range(2, pipeline_depth + 1)
    ]
    valid_updates = [
        RegUpdate(
            "valid_s1", b.op("mux", pipe_active, gather_commit, b.const(1, 0))
        )
    ] + [
        RegUpdate(
            f"valid_s{d}",
            b.op("mux", pipe_active, valid_regs[d - 2], b.const(1, 0)),
        )
        for d in range(2, pipeline_depth + 1)
    ]
    commit_now = b.op("and", pipe_active, valid_regs[-1])
    committed_row = row_tag_regs[-1]
    finished_pipeline_pass = b.op(
        "and", commit_now, b.op("eq", committed_row, b.const(row_width, core.n - 1))
    )
    next_pipe_done = b.op(
        "mux", b.ref("enable"), b.op("or", pipe_done, finished_pipeline_pass),
        b.const(1, 0),
    )
    mb.always_ff(
        "clk",
        [*row_tag_updates, *valid_updates, RegUpdate("pipe_done", next_pipe_done)],
    )
    if event_engines or export_done:
        # `event_done` is `pipe_done`, not the scatter phase's completion. The row
        # gather already waits for the scatter phase, so a scatter-only signal would
        # always arrive before the level's static ceiling (`structure.core_cycles`)
        # and be useless. `pipe_done` fires at the data-dependent real completion
        # (scatter duration plus the fixed gather and pipeline time), which lets
        # `net_seq` advance on "all cores done OR ceiling reached". A core without an
        # event block gets no port.
        mb.port("event_done", 1, "output")
        mb.assign("event_done", pipe_done)
        # `export_done` (a core without an event block sharing a level with one):
        # `net_top` ANDs every core at the level, so the level only completes early
        # once all of them have settled; otherwise a slower core would be cut off
        # mid-gather.

    # The row currently reading this core's per-neuron memories: `gather_row`, or
    # `output_row` while the output-only pre-pass runs. Shared by the parameter and
    # state memory read addresses, so a `param` used by the pre-pass is read for the
    # row being walked.
    active_row = prefetch_row if prefetch_row is not None else gather_row
    if lane is not None:
        # Conv lanes: the row the feeder feeds next cycle (state/param prefetch).
        active_row = feed_row_next
    if needs_output_first_split:
        active_row = b.op("mux", output_done, active_row, output_row)

    # -- read-only memories (weight, parameter): one `nircast_ram_sp` instance each ----
    zero1 = b.const(1, 0)

    def read_only_memory(
        name: str, width: int, depth: int, addr_value: int, init_file: str,
        *, pipeline: bool = False,
    ) -> int:
        addr_width = _uwidth(depth - 1)
        mb.wire(f"{name}_we", 1)
        mb.assign(f"{name}_we", zero1)
        mb.wire(f"{name}_din", width)
        mb.assign(f"{name}_din", b.const(width, 0))
        mb.wire(f"{name}_addr", addr_width)
        mb.assign(f"{name}_addr", addr_value)
        dout_id = mb.wire(f"{name}_dout", width)
        mb.instance(
            "nircast_ram_sp", f"u_{name}",
            [
                Parameter("WIDTH", width), Parameter("DEPTH", depth),
                Parameter("ADDR_WIDTH", addr_width), Parameter("INIT_FILE", init_file),
                Parameter("PIPELINE", 1 if pipeline else 0),
            ],
            [
                ("clk", "clk"), ("we", f"{name}_we"), ("addr", f"{name}_addr"),
                ("din", f"{name}_din"), ("dout", f"{name}_dout"),
            ],
        )
        return dout_id

    # A step's `starts` is a per-row lookup, a plain const in a dense-only core. A
    # CSR-scan step also needs `row_base`, its own cumulative entry offset into its
    # memory, which differs from `starts` (that counts every block's cycles in the
    # row's gather window).
    memory_dout: dict[tuple[str, int], tuple[int, int]] = {}
    entry_index_dout: dict[tuple[str, int], tuple[int, int]] = {}
    # A CSR-scan step's touched column range, from its `entries`. Used as
    # `_read_source`'s `col_hull` and, through `bank_col_hull`, by `_build_top_module`
    # to shrink that step's bank replicas. Not computed for conv blocks.
    entry_col_hull: dict[tuple[str, int], tuple[int, int]] = {}
    # Column hulls per `bank_<source>_<tag>_addr` port, returned to `render_modules`
    # because bank replicas are resolved at the top level.
    bank_col_hull: dict[str, tuple[int, int]] = {}
    # A conv tap's source index (`source_addr`) is combinational in `gather_cycle`,
    # one cycle ahead of the delayed `entry_index_dout` copy. A memory-realized
    # source uses this early copy as its bank address so the registered bank read
    # settles together with the delayed weight, with no change to the cycle budget
    # (the dense-scan branch does the same).
    entry_index_early: dict[tuple[str, int], tuple[int, int]] = {}
    # A laned core builds its one conv step's memory side further down (`lane_*`).
    for step in ([] if lane is not None else schedule):
        memory = core.weight_memory[step.port][step.memory_index]
        if isinstance(memory, EventWeightMemory):
            # The gather step reads back the accumulator the scatter engine already
            # settled; the engine drives its `raddr` with `gather_row` after its
            # phase. The `touched` mux is applied here because the engine does not
            # know `gather_row`: an untouched row reads 0.
            if (step.port, step.memory_index) in event_followers:
                continue  # the group leader's engine carries the whole sum
            engine = event_engines[(step.port, step.memory_index)]
            if engine.acc_touched is None:
                # The accumulator RAM is all-zero between steps (`_AccClear`), so
                # an untouched row already reads 0.
                value = engine.acc_dout
            else:
                touched_here = _indexed_select(
                    b, engine.acc_touched, gather_row, 1, core.n
                )
                value = b.op(
                    "mux", touched_here, engine.acc_dout,
                    b.const(engine.acc_width, 0),
                )
            memory_dout[(step.port, step.memory_index)] = (value, engine.acc_width)
            continue
        # Event memories were handled above.
        assert not isinstance(memory, EventWeightMemory)
        name = f"w_{_ident(step.port)}_{step.memory_index}"
        step_tag = f"{step.port}_{step.memory_index}"
        start_lookup, start_w = _row_lookup(
            mb, core.id, f"starts_{step_tag}", list(step.starts),
            gather_row, gather_commit, row_width,
        )
        if isinstance(memory, CSRWeightMemory):
            weight_w = _csr_weight_width(memory)
            idx_w = _csr_index_width(memory)
            word_w = weight_w + idx_w
            depth = memory.nnz
            addr_width = _uwidth(depth - 1)
            row_base = [sum(memory.row_nnz[:r]) for r in range(core.n)]
            base_lookup, base_w = _row_lookup(
                mb, core.id, f"rowbase_{step_tag}", row_base,
                gather_row, gather_commit, row_width,
            )
            base_ext = _extend(b, base_lookup, base_w, addr_width, signed=False)
            cycle_ext = _extend(b, gather_cycle, cycle_width, addr_width, signed=False)
            start_ext = _extend(b, start_lookup, start_w, addr_width, signed=False)
            col_issue = b.op("sub", cycle_ext, start_ext)
            addr = b.op("add", base_ext, col_issue)
            # A memory-realized source is read through a registered bank, one cycle
            # after the index is presented. The index comes out of this ROM, so it
            # must leave one cycle earlier than the weight: a single-stage read for
            # both, then one register on the weight, which aligns the bank data and
            # the weight as in the pipelined shift-register case. (Dense and conv
            # blocks get the same lead arithmetically, `memory_col` /
            # `entry_index_early`.)
            memory_source = (
                history_realization.get(memory.source, "shift-register") == "memory"
            )
            dout_id = read_only_memory(
                name, word_w, depth, addr,
                _weight_hex_filename(core, step.port, step.memory_index),
                pipeline=not memory_source,
            )
            weight_field = _select(b, dout_id, weight_w - 1, 0, word_w)
            index_field = _select(b, dout_id, word_w - 1, weight_w, word_w)
            if memory_source:
                weight_field = _delay1(mb, f"{name}_wgt_d", weight_field, weight_w)
            memory_dout[(step.port, step.memory_index)] = (weight_field, weight_w)
            entry_index_dout[(step.port, step.memory_index)] = (index_field, idx_w)
            cols = [
                idx % counts[memory.source]
                for row in memory.entries for idx, _weight in row
            ]
            if cols:
                entry_col_hull[(step.port, step.memory_index)] = (
                    min(cols), max(cols),
                )
        elif isinstance(memory, ConvWeightMemory):
            # No address ROM: `_build_conv_bare_address` computes the source index
            # and kernel-ROM address from small counters, so address storage is
            # O(1) in `n_out`. `valid` zeroes a padding tap's weight, and the source
            # side uses the same `_indexed_select` as every other memory type.
            (
                (source_addr, idx_w), (kernel_addr, kernel_addr_w), valid,
                _ic_val, _pos_values, _window_first_cycle,
            ) = _build_conv_bare_address(
                mb, memory, f"cw_{_ident(step.port)}_{step.memory_index}",
                gather_row, row_width, gather_cycle, cycle_width,
                start_lookup, start_w, memory.kernel_size, gather_active,
                gather_commit,
            )
            # `source_addr`/`valid` describe this cycle's tap, but are consumed
            # alongside `kernel_rom_dout`, which arrives later from the registered
            # ROM (`_delay1`). A kernel ROM with `PIPELINE=1` takes two cycles, so
            # the delay is `_delay2`; a bare pool block has no ROM and keeps one cycle
            # (`memory_is_pipelined`).
            cw_prefix = f"cw_{_ident(step.port)}_{step.memory_index}"
            conv_pipelined = memory_is_pipelined(memory)
            conv_delay = _delay2 if conv_pipelined else _delay1
            valid_d = conv_delay(mb, f"{cw_prefix}_valid_d", valid, 1)
            source_addr_d = conv_delay(mb, f"{cw_prefix}_src_d", source_addr, idx_w)
            # A memory-realized source's bank address must lead the data by one
            # cycle (its registered bank read). When pipelined, the data arrives a
            # cycle later (`_delay2`), so the early address is `source_addr` delayed
            # one cycle. The shift-register case reads `source_addr_d` directly.
            entry_index_early[(step.port, step.memory_index)] = (
                _delay1(mb, f"{cw_prefix}_src_early_d", source_addr, idx_w)
                if conv_pipelined else source_addr,
                idx_w,
            )
            if memory.kernel:
                weight_w = _conv_kernel_width(memory)
                depth = len(memory.kernel)
                rom_addr_w = _uwidth(depth - 1)
                kernel_addr_ext = _extend(
                    b, kernel_addr, kernel_addr_w, rom_addr_w, signed=False,
                )
                # `kernel_addr` is always in range (every counter is a real loop
                # value), so this mux is a no-op; it guarantees no memory is ever read
                # out of depth.
                safe_addr = b.op(
                    "mux", valid, kernel_addr_ext, b.const(rom_addr_w, 0),
                )
                kernel_rom_dout = read_only_memory(
                    f"{name}_k", weight_w, depth, safe_addr,
                    f"{_weight_hex_filename(core, step.port, step.memory_index)}"
                    f".kernel",
                    pipeline=True,
                )
                weight_value = b.op(
                    "mux", valid_d, kernel_rom_dout, b.const(weight_w, 0),
                )
            else:
                # A bare pool-only block has an implicit gain of 1 on every in-bounds
                # tap: no kernel ROM, a mux on a constant. The constant is 2 bits
                # (`01`): the accumulate loop sign-extends the weight, and a 1-bit
                # `1` would become -1 and negate every tap.
                weight_w = 2
                weight_value = b.op("mux", valid_d, b.const(2, 1), b.const(2, 0))
            memory_dout[(step.port, step.memory_index)] = (weight_value, weight_w)
            entry_index_dout[(step.port, step.memory_index)] = (source_addr_d, idx_w)
        else:
            w = _weight_memory_width(memory)
            depth = core.n * memory.source_width
            addr_width = _uwidth(depth - 1)
            row_ext = _extend(b, gather_row, row_width, addr_width, signed=False)
            product = _dense_row_product(b, row_ext, addr_width, memory.source_width)
            cycle_ext = _extend(b, gather_cycle, cycle_width, addr_width, signed=False)
            start_ext = _extend(b, start_lookup, start_w, addr_width, signed=False)
            col_issue = b.op("sub", cycle_ext, start_ext)
            addr = b.op("add", product, col_issue)
            dout_id = read_only_memory(
                name, w, depth, addr,
                _weight_hex_filename(core, step.port, step.memory_index),
                pipeline=True,
            )
            memory_dout[(step.port, step.memory_index)] = (dout_id, w)

    if lane is not None:
        # -- conv lanes, memory side: one source read and one packed kernel word per
        # tap (`_build_conv_lane_address`). Timing is the generic pipelined conv
        # step's (start 0, latency 3): the kernel ROM has PIPELINE=1, so `valid` and
        # the source index are delayed two cycles, and a memory-realized source's
        # bank address one cycle (it reads through a registered bank). Only the
        # delays the source kind uses are built.
        lane_prefix = f"cw_{_ident(lane_port)}_0"
        lane_source = lane_memory.source
        lane_src_addr, lane_idx_w = lane_addr.source
        lane_valid_d = _delay2(mb, f"{lane_prefix}_valid_d", lane_addr.valid, 1)
        if history_realization.get(lane_source, "shift-register") == "memory":
            lane_idx = _delay1(
                mb, f"{lane_prefix}_src_early_d", lane_src_addr, lane_idx_w
            )
        else:
            lane_idx = _delay2(mb, f"{lane_prefix}_src_d", lane_src_addr, lane_idx_w)
        lane_total_n = (referenced[lane_source] + 1) * counts[lane_source]
        lane_select_w = _uwidth(max(lane_total_n - 1, 0))
        lane_source_value = _read_source(
            mb, lane_source, f"{lane_port}_0",
            _extend(b, lane_idx, lane_idx_w, lane_select_w, signed=False),
            lane_total_n, input_refs.get(lane_source), history_realization, hist_widths,
        )
        lane_weight_w = _conv_kernel_width(lane_memory)
        lane_depth = lane.groups * lane.kernel
        lane_rom_addr_w = _uwidth(lane_depth - 1)
        lane_kaddr, lane_kaddr_w = lane_addr.kernel
        lane_kernel_dout = read_only_memory(
            f"w_{_ident(lane_port)}_0_k", lane.lanes * lane_weight_w, lane_depth,
            _extend(b, lane_kaddr, lane_kaddr_w, lane_rom_addr_w, signed=False),
            f"{_weight_hex_filename(core, lane_port, 0)}.kernel",
            pipeline=True,
        )

    param_dout: dict[str, tuple[int, int]] = {}
    for name, param_memory in sorted(core.param_memory.items()):
        dtype = _param_dtype(core, name)
        quantized = [
            _quantize_for_core(v, dtype, frac_bits) for v in param_memory.values
        ]
        w = max((min_width(v) for v in quantized), default=1)
        dout_id = read_only_memory(
            f"p_{_ident(name)}", w, core.n, active_row, _param_hex_filename(core, name)
        )
        param_dout[name] = (dout_id, w)

    # -- state memory: one `nircast_ram_sdp` per state variable -----------------------
    # Separate read and write addresses: with the overlapped pipeline the row being
    # read (`gather_row`) and the row being written (`committed_row`, an earlier
    # row draining) are almost always different.
    gather_addr = b.op("mux", initializing, init_addr, active_row)
    state_dout: dict[str, tuple[int, int]] = {}
    state_we_name: dict[str, str] = {}
    state_din_name: dict[str, str] = {}
    state_waddr_name: dict[str, str] = {}
    state_init_din: dict[str, int] = {}
    for name in sorted(core.state_widths):
        width = wl(core.state_widths[name])
        mb.wire(f"s_{_ident(name)}_raddr", row_width)
        mb.assign(f"s_{_ident(name)}_raddr", gather_addr)
        waddr_id = mb.wire(f"s_{_ident(name)}_waddr", row_width)
        we_id = mb.wire(f"s_{_ident(name)}_we", 1)
        din_id = mb.wire(f"s_{_ident(name)}_din", width)
        dout_id = mb.wire(f"s_{_ident(name)}_dout", width)
        mb.instance(
            "nircast_ram_sdp", f"u_s_{_ident(name)}",
            [
                Parameter("WIDTH", width), Parameter("DEPTH", core.n),
                Parameter("ADDR_WIDTH", row_width),
            ],
            [
                ("clk", "clk"), ("we", f"s_{_ident(name)}_we"),
                ("waddr", f"s_{_ident(name)}_waddr"),
                ("din", f"s_{_ident(name)}_din"),
                ("raddr", f"s_{_ident(name)}_raddr"),
                ("dout", f"s_{_ident(name)}_dout"),
            ],
        )
        state_dout[name] = (dout_id, width)
        state_we_name[name] = f"s_{_ident(name)}_we"
        state_din_name[name] = f"s_{_ident(name)}_din"
        state_waddr_name[name] = f"s_{_ident(name)}_waddr"
        # Reset-time init value: one constant when uniform, else an indexed select
        # over one constant per row (a compile-time mux, not an init ROM).
        # `core.init` is already quantized.
        init_value = core.init[name]
        if isinstance(init_value, tuple):
            init_bus = _concat_lsb0(
                b, [b.const(width, _twos(int(v), width)) for v in init_value]
            )
            state_init_din[name] = _indexed_select(
                b, init_bus, init_addr, width, core.n
            )
        else:
            state_init_din[name] = b.const(width, _twos(int(init_value), width))
        _ = we_id, din_id, waddr_id  # assigned once `committed_row`/the pipeline exist

    # -- the gather engine: one weight-memory read per cycle, per `_gather_schedule` --
    #
    # One `block_acc` is shared by every block in the core (only one is active at a
    # time) and one `port_total` per port accumulates that port's blocks. Both reset
    # to 0 at `at_gather_start`, so every step is a plain `+=`. Gather is serial and
    # each row's `gathered[port]` is captured into the first pipeline stage as soon
    # as it settles, so the registers are free for the next row with no hazard.
    block_acc_width = 1
    for step in schedule:
        memory = core.weight_memory[step.port][step.memory_index]
        if isinstance(memory, EventWeightMemory):
            # The accumulator already holds the finished sum; `block_acc` only adds
            # it once.
            if (step.port, step.memory_index) in event_followers:
                continue
            engine = event_engines[(step.port, step.memory_index)]
            block_acc_width = max(block_acc_width, engine.acc_width)
            continue
        assert not isinstance(memory, EventWeightMemory)
        elem_w = hist_widths[memory.source]
        if isinstance(memory, CSRWeightMemory):
            weight_w = _csr_weight_width(memory)
            # Guard bits from the widest row's term count.
            guard = max(1, max(memory.row_nnz, default=1).bit_length())
        elif isinstance(memory, ConvWeightMemory):
            weight_w = _conv_bare_weight_width(memory)
            # Every row sums `kernel_size` terms.
            guard = max(1, memory.kernel_size.bit_length())
        else:
            weight_w = _weight_memory_width(memory)
            guard = max(1, memory.source_width.bit_length())
        term_w = gather_term_width(
            weight_w, elem_w, event_frac_bits.get(memory.source, 0)
        )
        block_acc_width = max(block_acc_width, term_w + guard)
    for step in schedule:
        # The finalize's bias add happens in this width too (`bias_fit_width`).
        memory = core.weight_memory[step.port][step.memory_index]
        block_acc_width = bias_fit_width(
            block_acc_width, memory.bias, memory.frac_bits
        )
    block_acc = (
        mb.reg("block_acc", block_acc_width, reset_value=0)
        if schedule and not streaming and lane is None else None
    )

    port_total_width: dict[str, int] = {}
    port_total_regs: dict[str, int] = {}
    for port, memories in core.weight_memory.items():
        if not memories:
            continue
        port_total_width[port] = (
            block_acc_width + max(1, len(memories).bit_length()) + 4
        )
        if not streaming and lane is None:
            port_total_regs[port] = mb.reg(
                f"port_total_{_ident(port)}", port_total_width[port], reset_value=0
            )

    if streaming:
        # Streaming readback: no `block_acc`, `port_total` or per-step window. Each
        # event block's settled accumulator row (`memory_dout`, read one row ahead
        # so it is valid on the row's commit cycle) goes through the same frac shift
        # and bias as the generic finalize, and a port's blocks are summed
        # combinationally into `gathered[port]`. The arithmetic matches the generic
        # path: `0 + value` into `block_acc`, shift and bias at `block_acc_width`,
        # then `+=` into `port_total` at `port_total_width`.
        assert prefetch_row is not None
        port_sums: dict[str, int] = {}
        for step in schedule:
            key = (step.port, step.memory_index)
            memory = core.weight_memory[step.port][step.memory_index]
            assert isinstance(memory, EventWeightMemory)
            follower = key in event_followers
            shifted: int | None = None
            if not follower:
                dout_id, w = memory_dout[key]
                value_ext = _extend(b, dout_id, w, block_acc_width, signed=True)
                # A merged group's engine holds the unshifted lane sum already.
                shifted = (
                    b.shift_const("ashr_const", value_ext, memory.frac_bits)
                    if memory.frac_bits and key not in event_leaders else value_ext
                )
            elif memory.bias is None:
                continue  # a follower without a bias contributes nothing
            if memory.bias is not None:
                bias_raw, bias_w = _row_lookup(
                    mb, core.id, f"bias_{step.port}_{step.memory_index}",
                    [int(v) for v in memory.bias],
                    gather_row, gather_commit, row_width, signed=True,
                    prefetch_row=prefetch_row,
                )
                bias_value = _extend(b, bias_raw, bias_w, block_acc_width, signed=True)
                shifted = (
                    bias_value if shifted is None
                    else b.op("add", shifted, bias_value)
                )
            assert shifted is not None
            finalized_ext = _extend(
                b, shifted, block_acc_width, port_total_width[step.port], signed=True
            )
            port_sums[step.port] = (
                b.op("add", port_sums[step.port], finalized_ext)
                if step.port in port_sums else finalized_ext
            )
        port_total_regs.update(port_sums)
    elif lane is not None:
        # -- conv lanes, accumulate side -------------------------------------------
        # The source value is shared by every lane and gated once for a padding tap
        # (`s_eff = valid_d ? s : 0`; the generic path zeroes the weight instead,
        # giving the same zero term). Per lane: the generic `_weighted_gather_term`,
        # a registered product, and an accumulator at `block_acc_width`, cleared on
        # tap 0 and enabled for the K taps by two registered strobes (gather cycles
        # 3..K+2, the generic `start + latency` window). On `slot_commit` the P sums
        # load the hold chain, which shifts down one lane per feed; `hold_0` is
        # finalized (shift, channel bias) on the feed path and is the port's whole
        # contribution.
        lane_elem_w = hist_widths[lane_source]
        if lane_elem_w == 1:
            s_eff = b.op("and", lane_valid_d, lane_source_value)
        else:
            s_eff = b.op(
                "mux", lane_valid_d, lane_source_value, b.const(lane_elem_w, 0)
            )
        assert next_gather_cycle is not None
        lane_lat = b.const(cycle_width, PIPELINED_GATHER_LATENCY)
        acc_clr_r = mb.reg("acc_clr_r", 1, reset_value=0)
        acc_en_r = mb.reg("acc_en_r", 1, reset_value=0)
        mb.always_ff(
            "clk",
            [
                RegUpdate("acc_clr_r", b.op("eq", next_gather_cycle, lane_lat)),
                RegUpdate(
                    "acc_en_r",
                    b.op(
                        "and", b.op("ge", next_gather_cycle, lane_lat),
                        b.op(
                            "lt", next_gather_cycle,
                            b.const(
                                cycle_width, lane.kernel + PIPELINED_GATHER_LATENCY
                            ),
                        ),
                    ),
                ),
            ],
        )
        lane_word_w = lane.lanes * lane_weight_w
        lane_accs: list[int] = []
        acc_updates: list[RegUpdate] = []
        for li in range(lane.lanes):
            w_l = _select(
                b, lane_kernel_dout, (li + 1) * lane_weight_w - 1, li * lane_weight_w,
                lane_word_w,
            )
            term, term_w = _weighted_gather_term(
                b, w_l, lane_weight_w, s_eff, lane_elem_w,
                event_frac_bits.get(lane_source, 0),
                source_signed=hist_signed[lane_source],
            )
            prod = _delay1(mb, f"lane{li}_product_reg", term, term_w)
            acc = mb.reg(f"lane{li}_acc", block_acc_width, reset_value=0)
            acc_base = b.op(
                "mux", acc_clr_r, b.const(block_acc_width, 0), acc
            )
            summed = b.op(
                "add", acc_base,
                _extend(b, prod, term_w, block_acc_width, signed=True),
            )
            acc_updates.append(
                RegUpdate(f"lane{li}_acc", b.op("mux", acc_en_r, summed, acc))
            )
            lane_accs.append(acc)
        mb.always_ff("clk", acc_updates)
        holds = [
            mb.reg(f"lane{li}_hold", block_acc_width, reset_value=0)
            for li in range(lane.lanes)
        ]
        hold_updates: list[RegUpdate] = []
        for li in range(lane.lanes):
            kept = (
                b.op("mux", feed_valid, holds[li + 1], holds[li])
                if li + 1 < lane.lanes else holds[li]
            )
            hold_updates.append(
                RegUpdate(
                    f"lane{li}_hold", b.op("mux", slot_commit, lane_accs[li], kept)
                )
            )
        mb.always_ff("clk", hold_updates)
        lane_shifted = (
            b.shift_const("ashr_const", holds[0], lane_memory.frac_bits)
            if lane_memory.frac_bits else holds[0]
        )
        if lane_bias is not None:
            if lane_bias_kind == "const":
                bias_raw, bias_w = _row_lookup(
                    mb, core.id, f"bias_{lane_port}_0", lane_bias, feed_row,
                    feed_valid, row_width, signed=True,
                )
            else:
                bias_raw, bias_w = _row_lookup(
                    mb, core.id, f"bias_{lane_port}_0", lane_bias, feed_oc,
                    feed_valid, oc_w, signed=True, prefetch_row=feed_oc_next,
                )
            lane_shifted = b.op(
                "add", lane_shifted,
                _extend(b, bias_raw, bias_w, block_acc_width, signed=True),
            )
        port_total_regs[lane_port] = _extend(
            b, lane_shifted, block_acc_width, port_total_width[lane_port], signed=True
        )
    elif schedule:
        assert block_acc is not None
        next_block_acc = block_acc
        finalize_value: dict[tuple[str, int], int] = {}
        finalizing_by_key: dict[tuple[str, int], int] = {}
        for step in schedule:
            key = (step.port, step.memory_index)
            memory = core.weight_memory[step.port][step.memory_index]
            is_event = isinstance(memory, EventWeightMemory)
            dout_id, w = memory_dout[key]
            elem_w = hist_widths[memory.source]
            src_n = counts[memory.source]
            total_source_n = (referenced[memory.source] + 1) * src_n

            # Per-row lookups (`_row_lookup`): constants when the schedule is
            # row-invariant, a ROM above 64 rows.
            #
            # A pipelined step's address-to-accumulate latency is
            # `PIPELINED_GATHER_LATENCY` (3: the memory output register plus the
            # registered product); event and bare-conv steps use
            # `UNPIPELINED_GATHER_LATENCY` (1). The finalize (frac shift, bias,
            # `port_total` add) happens one cycle after the last accumulate: for a
            # pipelined step that is `window_end`, so no extra lookup is built; an
            # unpipelined step finalizes at `window_end - 1`, the same cycle as its
            # last accumulate.
            step_tag = f"{step.port}_{step.memory_index}"
            pipelined = memory_is_pipelined(memory)
            latency = (
                PIPELINED_GATHER_LATENCY if pipelined else UNPIPELINED_GATHER_LATENCY
            )
            start_plus_lat_values = [s + latency for s in step.starts]
            window_end_values = [
                step.starts[r] + step.widths[r] + latency for r in range(core.n)
            ]
            start_plus_lat, start_plus_lat_w = _row_lookup(
                mb, core.id, f"startplus{latency}_{step_tag}", start_plus_lat_values,
                gather_row, gather_commit, row_width,
            )
            window_end, window_end_w = _row_lookup(
                mb, core.id, f"windowend_{step_tag}", window_end_values,
                gather_row, gather_commit, row_width,
            )
            if pipelined:
                finalize_at, finalize_at_w = window_end, window_end_w
            else:
                finalize_at_values = [
                    step.starts[r] + step.widths[r] for r in range(core.n)
                ]
                finalize_at, finalize_at_w = _row_lookup(
                    mb, core.id, f"finalizeat_{step_tag}", finalize_at_values,
                    gather_row, gather_commit, row_width,
                )
            start_plus_lat_c = _extend(
                b, start_plus_lat, start_plus_lat_w, cycle_width, signed=False
            )
            window_end_c = _extend(
                b, window_end, window_end_w, cycle_width, signed=False
            )
            finalize_at_c = _extend(
                b, finalize_at, finalize_at_w, cycle_width, signed=False
            )

            accumulating = b.op(
                "and",
                b.op("ge", gather_cycle, start_plus_lat_c),
                b.op("lt", gather_cycle, window_end_c),
            )
            # `col_wide` feeds the combinational multiply before the product
            # register. For a pipelined step that pairing settles one cycle before
            # the accumulate window opens, so its base is one cycle earlier than
            # `start_plus_lat_c`.
            col_base_c = (
                b.op("sub", start_plus_lat_c, b.const(cycle_width, 1)) if pipelined
                else start_plus_lat_c
            )
            col_wide = b.op("sub", gather_cycle, col_base_c)

            # An event step reads no source bus: `dout_id` is already the finished
            # accumulator value.
            if not is_event and isinstance(memory, (CSRWeightMemory, ConvWeightMemory)):
                # The column is data here (`entry_index_dout`), not the cycle offset:
                # CSR-scan visits only nonzero columns in `(column, delay)` order, and
                # a bare conv/pool computes its source index each cycle.
                is_memory = (
                    history_realization.get(memory.source, "shift-register") == "memory"
                )
                if is_memory and key in entry_index_early:
                    # Lead by one cycle (see `entry_index_early`). A CSR block has
                    # no early copy; its ROM timing provides the lead.
                    idx_id, idx_w = entry_index_early[key]
                else:
                    idx_id, idx_w = entry_index_dout[key]
                select_width = _uwidth(max(total_source_n - 1, 0))
                index_ext = _extend(b, idx_id, idx_w, select_width, signed=False)
                tag = f"{step.port}_{step.memory_index}"
                source_value = _read_source(
                    mb, memory.source, tag, index_ext, total_source_n,
                    input_refs.get(memory.source), history_realization, hist_widths,
                    col_hull=entry_col_hull.get(key), bank_col_hull=bank_col_hull,
                )
            elif not is_event:
                col_width = _uwidth(memory.source_width - 1)
                is_memory = (
                    history_realization.get(memory.source, "shift-register") == "memory"
                )
                if is_memory:
                    # A memory-realized source has one cycle of registered read
                    # latency, so its bank address must lead `col_for_accumulate`
                    # (which is aligned for a zero-latency shift-register source)
                    # by one cycle, as the weight ROM address does. Reusing
                    # `col_for_accumulate` would read every entry one column late
                    # and drop the window's last entry. `col_wide + 1` is that index
                    # one cycle early; it wraps to a valid 0 on the cycle just
                    # before the window opens, so no clamp is needed.
                    memory_col = _extend(
                        b, b.op("add", col_wide, b.const(cycle_width, 1)),
                        cycle_width, col_width, signed=False,
                    )
                else:
                    col_for_accumulate = _extend(
                        b, col_wide, cycle_width, col_width, signed=False
                    )
                tag = f"{step.port}_{step.memory_index}"
                source_bus = None if is_memory else _select(
                    b, input_refs[memory.source], memory.source_width * elem_w - 1, 0,
                    total_source_n * elem_w,
                )
                source_value = _read_source(
                    mb, memory.source,
                    tag, memory_col if is_memory else col_for_accumulate,
                    memory.source_width, source_bus, history_realization, hist_widths,
                )

            # `block_acc` is shared serially by every step and only reset once per
            # row, so each step's first accumulating cycle starts from 0; otherwise
            # a port fed by several blocks would carry one block's raw sum into the
            # next block's finalize. No other step touches `block_acc` while this
            # one is accumulating.
            at_step_start = b.op("eq", gather_cycle, start_plus_lat_c)
            acc_base = b.op(
                "mux", at_step_start, b.const(block_acc_width, 0), block_acc
            )

            if is_event:
                # `dout_id` is the finished pre-shift/bias sum: one plain add, in
                # the step's single accumulating cycle.
                value_ext = _extend(b, dout_id, w, block_acc_width, signed=True)
                this_step_next = b.op("add", acc_base, value_ext)
                next_block_acc = b.op(
                    "mux", accumulating, this_step_next, next_block_acc
                )
            else:
                product, product_w = _weighted_gather_term(
                    b, dout_id, w, source_value, elem_w,
                    event_frac_bits.get(memory.source, 0),
                    source_signed=hist_signed[memory.source],
                )
                if pipelined:
                    # Registered product, separating the multiply's delay from the
                    # add into `block_acc`; the accumulate window already accounts
                    # for it.
                    product = _delay1(
                        mb, f"{step_tag}_product_reg", product, product_w
                    )
                product_wide = _extend(
                    b, product, product_w, block_acc_width, signed=True
                )
                this_step_next = b.op("add", acc_base, product_wide)
                next_block_acc = b.op(
                    "mux", accumulating, this_step_next, next_block_acc
                )

            finalizing = b.op("eq", gather_cycle, finalize_at_c)
            finalizing_by_key[key] = finalizing
            # Finalize order: accumulate, then divide (if `average`), then the
            # frac_bits shift, then bias, as in `interp.py::_gather_conv`. The divide
            # renders `pool_div.avg_pool_div_ast` through `_build_ast`, the same
            # rule the plan model uses.
            #
            # A pipelined step finalizes from the `block_acc` register, which holds
            # its last value because `accumulating` is already false at
            # `finalize_at == window_end`; this takes the shift/bias/port_total chain
            # off the last accumulate's cycle. An unpipelined step finalizes in the
            # same cycle as its last accumulate and reads `this_step_next`.
            finalize_source = block_acc if pipelined else this_step_next
            if pipelined and isinstance(memory, CSRWeightMemory) and 0 in step.widths:
                # A CSR row with no entries has an empty accumulate window, so
                # `block_acc` still holds the previous step's sum when this step
                # finalizes and would be added to `port_total` twice. (An empty row
                # is `window_end == start_plus_lat`; dense blocks never have one.)
                finalize_source = b.op(
                    "mux", b.op("ne", window_end_c, start_plus_lat_c), block_acc,
                    b.const(block_acc_width, 0),
                )
            if isinstance(memory, ConvWeightMemory) and memory.average:
                div_ast = avg_pool_div_ast(memory.kernel_area)
                computed = _build_ast(
                    b, div_ast, state_refs={},
                    gathered={"sum": (finalize_source, block_acc_width)}, frac_bits=0,
                )
                div_ref, div_w, _dtype = computed[div_ast.output_values["out"]]
                accumulated = _extend(b, div_ref, div_w, block_acc_width, signed=True)
            else:
                accumulated = finalize_source
            shifted = (
                b.shift_const("ashr_const", accumulated, memory.frac_bits)
                if memory.frac_bits else accumulated
            )
            if memory.bias is not None:
                # Per-row bias via `_row_lookup`.
                bias_raw, bias_w = _row_lookup(
                    mb, core.id, f"bias_{step_tag}", [int(v) for v in memory.bias],
                    gather_row, gather_commit, row_width, signed=True,
                )
                bias_value = _extend(b, bias_raw, bias_w, block_acc_width, signed=True)
                finalized = b.op("add", shifted, bias_value)
            else:
                finalized = shifted
            finalize_value[key] = finalized

        next_port_total = dict(port_total_regs)
        for step in schedule:
            key = (step.port, step.memory_index)
            finalizing = finalizing_by_key[key]
            width = port_total_width[step.port]
            finalized_ext = _extend(
                b, finalize_value[key], block_acc_width, width, signed=True
            )
            summed = b.op("add", next_port_total[step.port], finalized_ext)
            next_port_total[step.port] = b.op(
                "mux", finalizing, summed, next_port_total[step.port]
            )

        next_block_acc = b.op(
            "mux", at_gather_start, b.const(block_acc_width, 0), next_block_acc
        )
        updates = [RegUpdate("block_acc", next_block_acc)]
        for port in port_total_regs:
            reset_val = b.const(port_total_width[port], 0)
            final = b.op("mux", at_gather_start, reset_val, next_port_total[port])
            updates.append(RegUpdate(f"port_total_{_ident(port)}", final))
        mb.always_ff("clk", updates)

    # -- the wired (identity) contribution: no memory, a runtime-indexed lookup over
    # a compile-time per-row index table ----------------------------------------------
    def wired_total(port: str) -> tuple[int, int]:
        group_count = _wired_group_count(core, port)
        if group_count == 0:
            return b.const(1, 0), 1
        acc: tuple[int, int] | None = None
        for g in range(group_count):
            source = _wired_group_source(core, port, g)
            for fan_in in core.wired_fan_in[port]:
                term = fan_in.groups[g].terms[0]
                if term.weight != 1:  # pragma: no cover - never built by lowering
                    raise NircastError(
                        "internal",
                        f"core {core.id!r} port {port!r} group {g}: wired term "
                        f"weight {term.weight!r} != 1",
                    )
            index_values = [
                fan_in.groups[g].terms[0].index for fan_in in core.wired_fan_in[port]
            ]
            idx_width = _uwidth(max(index_values))
            idx_bus = _concat_lsb0(b, [b.const(idx_width, v) for v in index_values])
            # A memory-realized source is read through a registered bank, so in a
            # streaming core (the row changes every cycle) its index is driven one
            # row ahead, like the state RAM; a shift-register source is
            # combinational and takes the committing row.
            wired_row = (
                prefetch_row
                if streaming and history_realization.get(source, "shift-register") == "memory"
                else gather_row
            )
            assert wired_row is not None
            runtime_index = _indexed_select(b, idx_bus, wired_row, idx_width, core.n)
            src_n = counts[source]
            total_source_n = (referenced[source] + 1) * src_n
            src_width = hist_widths[source]
            # `runtime_index` is only `idx_width` bits (this core's index values),
            # possibly too narrow for the source bus, so widen it before the
            # second-stage select.
            select_width = _uwidth(total_source_n - 1)
            runtime_index_wide = _extend(
                b, runtime_index, idx_width, select_width, signed=False
            )
            value = _read_source(
                mb, source, f"{port}_wired_{g}", runtime_index_wide, total_source_n,
                input_refs.get(source), history_realization, hist_widths,
            )
            source_frac_bits = event_frac_bits.get(source, 0)
            if src_width == 1 and source_frac_bits:
                # The weight is 1, so the term is the source's true value
                # (`0` or `1 << source_frac_bits`) rebuilt from the stored bit
                # (`structure.event_source_frac_bits`). The width is
                # `frac_bits + 2`: without the guard bit `_add_grow`'s sign extension
                # would read a spike as negative (as in `_resolve_term_value`).
                vw = source_frac_bits + 2
                vid = b.op(
                    "mux", value, b.const(vw, 1 << source_frac_bits), b.const(vw, 0),
                )
            elif not hist_signed[source]:
                vw = src_width + 1
                vid = _extend(b, value, src_width, vw, signed=False)
            else:
                vw = src_width
                vid = value
            acc = (vid, vw) if acc is None else _add_grow(b, acc, (vid, vw))
        assert acc is not None
        return acc

    all_ports = sorted(set(core.wired_fan_in) | set(core.weight_memory))
    gathered: dict[str, tuple[int, int]] = {}
    for port in all_ports:
        total = wired_total(port)
        if port in port_total_regs:
            total = _add_grow(b, total, (port_total_regs[port], port_total_width[port]))
        gathered[port] = total

    # -- the primitive body: a `pipeline_depth`-stage pipeline ------------------------
    state_dtype = {decl.name: decl.dtype for decl in core.ast.state}
    state_refs = {
        name: _state_operand(
            b, state_dout[name], core.state_widths[name], state_dtype[name]
        )
        for name in state_dout
    }
    resolved = _build_pipelined_ast(
        mb, core.ast, state_refs=state_refs, gathered=gathered, params=param_dout,
        frac_bits=frac_bits, gather_commit=gather_commit, pipe_active=pipe_active,
    )

    # A probed state captures the post-clamp value `din` writes, not
    # `state_dout[name]`, which reflects the row `gather_addr` is reading rather
    # than the committing row. `waddr` is `committed_row` (the row-tag pipeline's
    # last stage), independent of the read address.
    waddr_value = b.op("mux", initializing, init_addr, committed_row)
    state_final: dict[str, tuple[int, int]] = {}
    for name, vid in core.ast.state_next.items():
        vid_ref, vw, vdtype = resolved[vid]
        if name in core.state_clip:
            lo, hi = core.state_clip[name]
            vid_ref, vw = _clamp_value(
                b, (vid_ref, vw), _literal_pair(b, int(lo)), _literal_pair(b, int(hi)),
            )
            resolved[vid] = (vid_ref, vw, vdtype)
        target_w = wl(core.state_widths[name])
        final = _extend(b, vid_ref, vw, target_w, signed=True)
        state_final[name] = (final, target_w)
        din = b.op("mux", initializing, state_init_din[name], final)
        we = b.op("or", initializing, commit_now)
        mb.assign(state_din_name[name], din)
        mb.assign(state_we_name[name], we)
        mb.assign(state_waddr_name[name], waddr_value)

    out_id, out_w = b.const(1, 0), 1
    out_signed = True
    for name, vid in core.ast.output_values.items():
        vid_ref, vw, _ = resolved[vid]
        target_w = wl(core.output_widths[name])
        out_id = _extend(b, vid_ref, vw, target_w, signed=True)
        out_w = target_w
        out_signed = core.output_widths[name].signed

    # -- the output-only pre-pass value: combinational from `state_dout` for the row
    # `output_row` addresses, captured into `out_i` below. Built only when
    # `needs_output_first_split`.
    def _to_own_width(value: int, width: int) -> int:
        # A core's output word can be narrower than the population's history word
        # (`hist_widths` is the max over the population's cores). Extend with the
        # core's own signedness: a non-negative range has no sign bit, so
        # sign-extending e.g. a 12-bit unsigned 8.0 would read back as -8.0.
        # `structure.population_hist_width` sizes the history so the zero-extended
        # word fits. No node is built when the widths agree.
        return value if width == own_width else _extend(
            b, value, width, own_width, signed=out_signed
        )

    pre_captured_out: int | None = None
    if needs_output_first_split:
        pre_needed = sorted(output_dependencies(core.ast))
        pre_resolved = _build_ast_subset(
            b, core.ast, pre_needed, state_refs=state_refs, params=param_dout,
            frac_bits=frac_bits,
        )
        pre_out_id, pre_out_w = b.const(1, 0), 1
        for name, vid in core.ast.output_values.items():
            vid_ref, vw, _ = pre_resolved[vid]
            target_w = wl(core.output_widths[name])
            pre_out_id = _extend(b, vid_ref, vw, target_w, signed=True)
            pre_out_w = target_w
        pre_captured_out = (
            b.op("ne", pre_out_id, b.const(pre_out_w, 0))
            if core.is_event
            else _to_own_width(pre_out_id, pre_out_w)
        )

    # -- output capture: one register per neuron, so `_build_top_module` can read the
    # whole population's history bus out in parallel in one cycle -------------------
    out_regs: list[int] = []
    # `out_id` is the full computed value, which probes need unchanged. An event
    # population's `out_{i}` stores only "was it nonzero" (`own_width == 1` iff
    # `core.is_event`). Every fire equals `1 << frac_bits`
    # (`lower.py::_population_is_event`), so nonzero means fired; a low-bit slice
    # would be wrong when `frac_bits > 0`.
    captured_out = (
        b.op("ne", out_id, b.const(out_w, 0)) if core.is_event
        else _to_own_width(out_id, out_w)
    )
    # A "memory"-realized population writes through the scalar
    # `commit_row`/`commit_value`/`commit_we` ports built below instead of
    # `out_i`/`core_output`, whose only consumer is the unbanked top-level `hist0`
    # write. Probe registers are unaffected by banking: the per-row loop below
    # still builds them; only the `out_i` half is skipped.
    memory_realization = (
        history_realization.get(core.population, "shift-register") == "memory"
    )
    probed_other_names = core.probed - set(core.state_widths)
    probe_regs: dict[str, list[int]] = {name: [] for name in probed_other_names}
    out_regs = []
    # A banked spiking population with no probe needs no per-row decode, so it is
    # not built. A graded memory-realized population still builds it, unused.
    row_rows = range(0) if (
        memory_realization and core.is_event and not core.probed
    ) else range(core.n)
    for i in row_rows:
        row_match = b.op("eq", committed_row, b.const(row_width, i))
        enable = b.op("and", commit_now, row_match)
        value = captured_out
        # The pre-pass commit for this row (`output_commit`/`output_row`) never
        # coincides with `commit_now`: the pre-pass finishes before `gather_active`
        # rises. So one `RegUpdate` per register captures whichever phase commits.
        if needs_output_first_split:
            assert pre_captured_out is not None
            pre_row_match = b.op("eq", output_row, b.const(row_width, i))
            pre_enable = b.op("and", output_commit, pre_row_match)
            enable = b.op("or", enable, pre_enable)
            value = b.op("mux", pre_enable, pre_captured_out, captured_out)
        if not memory_realization:
            reg = mb.reg(f"out_{i}", own_width, reset_value=0)
            mb.always_ff("clk", [RegUpdate(f"out_{i}", value, enable=enable)])
            out_regs.append(reg)
        for name in probed_other_names:
            if name == "fired":
                if core.ast.fired is None:
                    continue
                value, width = resolved[core.ast.fired][0], 1
            elif name in core.ast.output_values:
                value, width = out_id, out_w
            else:  # pragma: no cover - defensive; the probe grammar refuses this
                continue
            preg = mb.reg(f"probe_{_ident(name)}_{i}", width, reset_value=0)
            mb.always_ff(
                "clk",
                [RegUpdate(f"probe_{_ident(name)}_{i}", value, enable=enable)],
            )
            probe_regs[name].append(preg)

    if memory_realization:
        # The same row/value/strobe the `out_i` loop above uses, as values.
        # `_build_top_module` combines `commit_row` with the population's ring
        # buffer slot to form the bank write address (the D + 2 timestep slots);
        # this module knows nothing about slots or banks.
        commit_we = commit_now
        commit_row = committed_row
        commit_value = captured_out
        if needs_output_first_split:
            assert pre_captured_out is not None
            commit_we = b.op("or", commit_we, output_commit)
            commit_row = b.op("mux", output_commit, output_row, commit_row)
            commit_value = b.op("mux", output_commit, pre_captured_out, commit_value)
        mb.port("commit_row", row_width, "output")
        mb.assign("commit_row", commit_row)
        mb.port("commit_value", own_width, "output")
        mb.assign("commit_value", commit_value)
        mb.port("commit_we", 1, "output")
        mb.assign("commit_we", commit_we)
    else:
        mb.port("core_output", core.n * own_width, "output")
        mb.assign("core_output", _concat_lsb0(b, out_regs))

    if (
        event_lists is not None and core.population in event_lists.sources
        and not memory_realization
    ):
        # This core is a producer: each row that fires is appended to its list as
        # it commits (the pre-pass commit for an output-first core, whose main pass
        # only re-captures the same output).
        if needs_output_first_split:
            assert pre_captured_out is not None
            append_we = b.op("and", output_commit, pre_captured_out)
            append_row = output_row
        else:
            append_we = b.op("and", commit_now, captured_out)
            append_row = committed_row
        mb.port("evl_we", 1, "output")
        mb.assign("evl_we", append_we)
        mb.port("evl_row", row_width, "output")
        mb.assign("evl_row", append_row)

    for name in sorted(core.probed & set(core.state_widths)):
        final_id, rw = state_final[name]
        port_name = f"probe_{_ident(name)}"
        mb.port(port_name, core.n * rw, "output")
        # A probed state's port reflects every row's committed value, so it uses
        # per-row capture registers. Captured at `commit_now`, the same timing as
        # `din`; on any other cycle `final_id` is stale or in flight.
        regs = []
        for i in range(core.n):
            row_match = b.op("eq", committed_row, b.const(row_width, i))
            enable = b.op("and", commit_now, row_match)
            reg = mb.reg(f"probe_{_ident(name)}_{i}", rw, reset_value=0)
            mb.always_ff(
                "clk", [RegUpdate(f"probe_{_ident(name)}_{i}", final_id, enable=enable)]
            )
            regs.append(reg)
        mb.assign(port_name, _concat_lsb0(b, regs))

    for name, regs in probe_regs.items():
        if not regs:
            continue
        widths = {b.width(r) for r in regs}
        assert len(widths) == 1
        port_name = f"probe_{_ident(name)}"
        mb.port(port_name, core.n * next(iter(widths)), "output")
        mb.assign(port_name, _concat_lsb0(b, regs))

    return mb.build(), bank_col_hull


def _needs_frac_bits(neuron: NeuronPlan) -> bool:
    """Whether the neuron needs fixed-point scaling (it is not native-integer).

    Per-neuron folding only replaces `param` leaves with literals and never changes
    types, so this agrees with lowering's population-level `is_native_integer` and
    with `interp.py`'s `frac_bits_by_population`.
    """
    return not is_native_integer(neuron.ast)


# -- net_core_<population> ------------------------------------------------------------


def _build_population_module(
    plan: VerilogPlan,
    pid: str,
    neurons: Sequence[NeuronPlan],
    referenced: Mapping[str, int],
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    event_frac_bits: Mapping[str, int],
) -> Module:
    """One population's datapath: every neuron's logic and state registers inlined,
    the population's output-history shift register (if anything reads it, including
    itself at depth >= 1), and the fan-in gather for ports reading other sources.
    """
    mb = ModuleBuilder(f"net_core_{_ident(pid)}")
    b = mb.exprs
    mb.port("clk", 1, "input")
    mb.port("rst", 1, "input")
    mb.port("enable", 1, "input")

    counts = source_n(plan)
    needed_sources: set[str] = set()
    for neuron in neurons:
        for fan_in in neuron.fan_in.values():
            for group in fan_in.groups:
                for term in group.terms:
                    for source, _index in term.leaf_taps():
                        if source != pid:
                            needed_sources.add(source)

    input_refs: dict[str, int] = {}
    for source in sorted(needed_sources):
        depth_max = referenced[source]
        w = hist_widths[source]
        n = counts[source]
        input_refs[source] = mb.port(
            f"in_{_ident(source)}", (depth_max + 1) * n * w, "input"
        )

    n_neurons = len(neurons)
    own_depth = referenced.get(pid)
    own_width = hist_widths.get(pid, 0)
    own_signed = hist_signed.get(pid, True)
    hist_regs: list[int] = []
    if own_depth is not None:
        for k in range(own_depth + 1):
            hist_regs.append(mb.reg(f"hist{k}_r", own_width * n_neurons, reset_value=0))
            mb.port(_hist_port(k), own_width * n_neurons, "output")

    def read_tap(source: str, depth: int, local: int) -> tuple[int, int, bool, int]:
        if source == pid:
            # A self-read is always depth >= 1 (levelization forbids depth 0) and
            # uses `hist_regs[depth - 1]`: this population has not committed for the
            # current timestep yet, so `hist_regs[0]` is already one timestep back.
            w = own_width
            total = own_width * n_neurons
            hi, lo = (local + 1) * w - 1, local * w
            return (
                _select(b, hist_regs[depth - 1], hi, lo, total), w, own_signed,
                event_frac_bits.get(pid, 0),
            )
        w = hist_widths[source]
        n = counts[source]
        idx = depth * n + local
        total = (referenced[source] + 1) * n * w
        hi, lo = (idx + 1) * w - 1, idx * w
        return (
            _select(b, input_refs[source], hi, lo, total), w, hist_signed[source],
            event_frac_bits.get(source, 0),
        )

    probed_names: set[str] = set()
    for neuron in neurons:
        probed_names |= neuron.probed
    state_names = set(neurons[0].state_widths)
    # A probed state already has a register (`n{i}_{name}`); "fired" and a plain
    # output need a dedicated one (see the loop below).
    probed_other_names = probed_names - state_names

    per_neuron_output: list[tuple[int, int, bool]] = []
    per_neuron_state: dict[str, list[tuple[int, int]]] = {}
    per_neuron_probe: dict[str, list[tuple[int, int]]] = {}

    frac_bits = plan.config.frac_bits if _needs_frac_bits(neurons[0]) else 0

    for index, neuron in enumerate(neurons):
        state_refs: dict[str, tuple[int, int]] = {}
        for name, init in neuron.init.items():
            width = wl(neuron.state_widths[name])
            reg = mb.reg(f"n{index}_{name}", width, reset_value=_twos(int(init), width))
            state_refs[name] = (reg, width)

        gathered = {
            port: _build_fan_in(b, fan_in, counts, read_tap)
            for port, fan_in in neuron.fan_in.items()
        }

        state_dtype = {decl.name: decl.dtype for decl in neuron.ast.state}
        operands = {
            name: _state_operand(b, ref, neuron.state_widths[name], state_dtype[name])
            for name, ref in state_refs.items()
        }
        computed = _build_ast(
            b, neuron.ast, state_refs=operands, gathered=gathered, frac_bits=frac_bits
        )

        updates: list[RegUpdate] = []
        for name, vid in neuron.ast.state_next.items():
            vid_ref, vw, vdtype = computed[vid]
            if name in neuron.state_clip:
                lo, hi = neuron.state_clip[name]
                vid_ref, vw = _clamp_value(
                    b,
                    (vid_ref, vw),
                    _literal_pair(b, int(lo)),
                    _literal_pair(b, int(hi)),
                )
                # Written back into `computed` so an aliased output
                # (`self.output = self.v`) sees the clamped value too, as in
                # `interp.py`.
                computed[vid] = (vid_ref, vw, vdtype)
            target_w = wl(neuron.state_widths[name])
            final = _extend(b, vid_ref, vw, target_w, signed=True)
            updates.append(RegUpdate(f"n{index}_{name}", final, enable=b.ref("enable")))
            # A probe reads the register, not `final`: `final` is combinational
            # in the register, so sampling it after the commit would show one
            # more step.
            per_neuron_state.setdefault(name, []).append(state_refs[name])
        if updates:
            mb.always_ff("clk", updates)

        out_id, out_w = b.const(1, 0), 1
        out_signed = True
        for name, vid in neuron.ast.output_values.items():
            vid_ref, vw, _ = computed[vid]
            target_w = wl(neuron.output_widths[name])
            out_id = _extend(b, vid_ref, vw, target_w, signed=True)
            out_w = target_w
            out_signed = neuron.output_widths[name].signed
        per_neuron_output.append((out_id, out_w, out_signed))

        # "fired" and a plain output get a dedicated register only when probed.
        probe_updates: list[RegUpdate] = []
        for name in probed_other_names:
            if name == "fired":
                if neuron.ast.fired is None:
                    continue
                value, width = computed[neuron.ast.fired][0], 1
            elif name in neuron.ast.output_values:
                value, width = out_id, out_w
            else:  # pragma: no cover - defensive; the probe grammar refuses this
                continue
            reg_name = f"n{index}_probe_{_ident(name)}"
            reg = mb.reg(reg_name, width, reset_value=0)
            probe_updates.append(RegUpdate(reg_name, value, enable=b.ref("enable")))
            per_neuron_probe.setdefault(name, []).append((reg, width))
        if probe_updates:
            mb.always_ff("clk", probe_updates)

    if own_depth is not None:
        # An event population's history is 1 bit, narrower than the computed
        # output. Every fire equals `1 << frac_bits`
        # (`lower.py::_population_is_event`), so the narrowing is a nonzero test;
        # a low-bit `_extend` would read 0 on every fire when `frac_bits > 0`.
        # `_build_core_module`'s `captured_out` does the same in cores mode.
        bus0 = _concat_lsb0(
            b,
            [
                (
                    b.op("ne", oid, b.const(ow, 0))
                    if own_width == 1 and ow != 1
                    # Extend by the neuron's signedness: an unsigned word's top
                    # bit is magnitude (as in cores-mode `_to_own_width`).
                    else _extend(b, oid, ow, own_width, signed=osigned)
                )
                for oid, ow, osigned in per_neuron_output
            ],
        )
        hist_updates = [RegUpdate("hist0_r", bus0, enable=b.ref("enable"))]
        for k in range(1, own_depth + 1):
            hist_updates.append(
                RegUpdate(f"hist{k}_r", hist_regs[k - 1], enable=b.ref("enable"))
            )
        mb.always_ff("clk", hist_updates)
        for k in range(own_depth + 1):
            mb.assign(_hist_port(k), hist_regs[k])

    for name in sorted(probed_names):
        if name in per_neuron_state:
            values = [v for v, _ in per_neuron_state[name]]
        else:
            values = [v for v, _ in per_neuron_probe[name]]
        # Per-neuron widths can differ, so the port is the sum of the widths, not
        # `width * n`.
        total_width = sum(b.width(v) for v in values)
        port_name = f"probe_{_ident(name)}"
        mb.port(port_name, total_width, "output")
        mb.assign(port_name, _concat_lsb0(b, values))

    return mb.build()


# -- net_pool_<id> -----------------------------------------------------------------


def _build_pool_module(
    plan: VerilogPlan,
    pool: PoolPlan,
    referenced: Mapping[str, int],
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    event_frac_bits: Mapping[str, int],
) -> Module:
    """One pool's spatial-mode datapath: `_build_population_module` without a neuron
    body.

    It has the same `in_<source>` reads and `hist{k}` register bank, but no state,
    no AST, no self-read (`lower.py` points a pool's fan-in only at its upstream
    source) and no event narrowing. Each position's value is `_build_fan_in`'s
    result.

    ``live0`` exposes ``bus0``, the combinational value before ``hist0_r``. A
    consumer at the same level as the pool would otherwise read ``hist0`` one cycle
    late, because ``hist0_r`` commits on the same edge as the consumer's read.
    Levelization rules this out between populations but not for a pool, so
    `_build_top_module` wires a same-level consumer's ``in_<pool_id>`` to ``live0``
    and a cross-level consumer to ``hist0``.
    """
    mb = ModuleBuilder(f"net_pool_{_ident(pool.id)}")
    b = mb.exprs
    mb.port("clk", 1, "input")
    mb.port("rst", 1, "input")
    mb.port("enable", 1, "input")

    # Only spatial pools come here (`fan_in` set); cores-mode chunks use
    # `_build_pool_core_module`.
    assert pool.fan_in is not None
    counts = source_n(plan)
    needed_sources: set[str] = set()
    for fan_in in pool.fan_in:
        for group in fan_in.groups:
            for term in group.terms:
                for source, _index in term.leaf_taps():
                    needed_sources.add(source)

    input_refs: dict[str, int] = {}
    for source in sorted(needed_sources):
        depth_max = referenced[source]
        w = hist_widths[source]
        n = counts[source]
        input_refs[source] = mb.port(
            f"in_{_ident(source)}", (depth_max + 1) * n * w, "input"
        )

    own_depth = referenced.get(pool.id)
    own_width = hist_widths.get(pool.id, pool.width)
    hist_regs: list[int] = []
    if own_depth is not None:
        for k in range(own_depth + 1):
            hist_regs.append(mb.reg(f"hist{k}_r", own_width * pool.n, reset_value=0))
            mb.port(_hist_port(k), own_width * pool.n, "output")

    def read_tap(source: str, depth: int, local: int) -> tuple[int, int, bool, int]:
        w = hist_widths[source]
        n = counts[source]
        idx = depth * n + local
        total = (referenced[source] + 1) * n * w
        hi, lo = (idx + 1) * w - 1, idx * w
        return (
            _select(b, input_refs[source], hi, lo, total), w, hist_signed[source],
            event_frac_bits.get(source, 0),
        )

    per_position = [
        _build_fan_in(b, fan_in, counts, read_tap) for fan_in in pool.fan_in
    ]

    if own_depth is not None:
        bus0 = _concat_lsb0(
            b,
            [_extend(b, vid, vw, own_width, signed=True) for vid, vw in per_position],
        )
        hist_updates = [RegUpdate("hist0_r", bus0, enable=b.ref("enable"))]
        for k in range(1, own_depth + 1):
            hist_updates.append(
                RegUpdate(f"hist{k}_r", hist_regs[k - 1], enable=b.ref("enable"))
            )
        mb.always_ff("clk", hist_updates)
        for k in range(own_depth + 1):
            mb.assign(_hist_port(k), hist_regs[k])
        mb.port("live0", own_width * pool.n, "output")
        mb.assign("live0", bus0)

    return mb.build()


def _build_pool_core_module(
    pool: PoolPlan,
    referenced: Mapping[str, int],
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    event_frac_bits: Mapping[str, int],
    counts: Mapping[str, int],
    history_realization: Mapping[str, str] = _NO_HISTORY_REALIZATION,
) -> Module:
    """Cores mode: one `PoolPlan` chunk's gather-only datapath.

    A pool has no body, state or parameters, so this is a small module of its own
    rather than `_build_core_module` with an empty state. It uses
    `_build_conv_bare_address` to issue one bare `ConvWeightMemory` read per cycle
    into one accumulator, applies the average divide (`avg_pool_div_ast` through
    `_build_ast`) for `AvgPool2d`, and captures one output register per row.

    The pool's `weight_memory` is always one bare `ConvWeightMemory` with an empty
    kernel (gain 1, `lower.py::_cores_pool_plans`), so only that branch of
    `_build_core_module` is reproduced, inline.

    There is no `port_total` or pipeline stage: with one memory and no body, the
    finalized value is settled combinationally when the row's last registered read
    arrives, and is captured into ``out_{i}`` in that cycle. Row cost is
    ``kernel_size`` taps plus one drain cycle, matching `structure.pool_cycles`.
    """
    mb = ModuleBuilder(f"net_pool_core_{_ident(pool.id)}")
    b = mb.exprs
    mb.port("clk", 1, "input")
    mb.port("rst", 1, "input")
    mb.port("enable", 1, "input")
    mb.port("ready", 1, "output")
    mb.assign("ready", b.const(1, 1))

    assert pool.weight_memory is not None and len(pool.weight_memory) == 1
    memory = pool.weight_memory[0]
    assert isinstance(memory, ConvWeightMemory) and not memory.kernel

    own_width = hist_widths[pool.population]
    row_width = _uwidth(max(pool.n - 1, 0))
    kernel_size = memory.kernel_size
    # Cycles `[0, kernel_size)` issue the row's addresses; cycle `kernel_size` is
    # the drain cycle where the last tap and the finalized sum settle. This matches
    # `structure._memory_row_cycles` for a bare `ConvWeightMemory`.
    row_gather_window = kernel_size + 1
    cycle_width = _uwidth(row_gather_window - 1)

    source = memory.source
    elem_w = hist_widths[source]
    src_n = counts[source]
    depth_max = referenced[source]
    # A "memory"-realized source gets no `in_<source>` port (as in
    # `_build_core_module`).
    input_ref = (
        None
        if history_realization.get(source, "shift-register") == "memory"
        else mb.port(f"in_{_ident(source)}", (depth_max + 1) * src_n * elem_w, "input")
    )

    # -- the gather sequencer: `_build_core_module`'s gather phase without the
    # pipeline phase -------------------------------------------------------------------
    gather_done = mb.reg("gather_done", 1, reset_value=0)
    gather_row = mb.reg("gather_row", row_width, reset_value=0)
    gather_cycle = mb.reg("gather_cycle", cycle_width, reset_value=0)

    gather_active = b.op("and", b.ref("enable"), b.op("not", gather_done))
    at_last_gather_cycle = b.op(
        "eq", gather_cycle, b.const(cycle_width, row_gather_window - 1)
    )
    at_last_gather_row = b.op("eq", gather_row, b.const(row_width, pool.n - 1))
    next_gather_cycle = b.op(
        "mux", gather_active,
        b.op(
            "mux", at_last_gather_cycle, b.const(cycle_width, 0),
            b.op("add", gather_cycle, b.const(cycle_width, 1)),
        ),
        gather_cycle,
    )
    # `gather_commit` is also the output-capture strobe: with one memory the
    # accumulate settles on the same last cycle the row sequencer advances on.
    gather_commit = b.op("and", gather_active, at_last_gather_cycle)
    finished_gather_pass = b.op("and", gather_commit, at_last_gather_row)
    next_gather_row = b.op(
        "mux", gather_commit,
        b.op(
            "mux", at_last_gather_row, b.const(row_width, 0),
            b.op("add", gather_row, b.const(row_width, 1)),
        ),
        gather_row,
    )
    next_gather_done = b.op(
        "mux", b.ref("enable"), b.op("or", gather_done, finished_gather_pass),
        b.const(1, 0),
    )
    mb.always_ff(
        "clk",
        [
            RegUpdate("gather_cycle", next_gather_cycle),
            RegUpdate("gather_row", next_gather_row),
            RegUpdate("gather_done", next_gather_done),
        ],
    )
    at_gather_start = b.op("eq", gather_cycle, b.const(cycle_width, 0))

    # -- the address generator; `start_lookup` is 0 (one memory per row window) ------
    start_lookup = b.const(1, 0)
    (
        (source_addr, idx_w), (_kernel_addr, _kernel_addr_w), valid,
        _ic_val, _pos_values, _window_first_cycle,
    ) = _build_conv_bare_address(
        mb, memory, "pw", gather_row, row_width, gather_cycle, cycle_width,
        start_lookup, 1, kernel_size, gather_active, gather_commit,
    )
    # `_build_core_module`'s bare pool-only branch, inline: no kernel ROM, a gain of
    # 1 stored in 2 bits so it sign-extends to +1, and `source_addr`/`valid`
    # delayed one cycle to pair with the weight (`_delay1`).
    valid_d = _delay1(mb, "pw_valid_d", valid, 1)
    source_addr_d = _delay1(mb, "pw_src_d", source_addr, idx_w)
    weight_w = 2
    weight_value = b.op("mux", valid_d, b.const(2, 1), b.const(2, 0))

    total_source_n = (depth_max + 1) * src_n
    select_width = _uwidth(max(total_source_n - 1, 0))
    # A memory-realized source reads with the undelayed `source_addr` (one cycle
    # lead for the registered bank read); a shift-register source uses
    # `source_addr_d`, aligned with the weight mux.
    is_memory = history_realization.get(source, "shift-register") == "memory"
    lead_index = source_addr if is_memory else source_addr_d
    index_ext = _extend(b, lead_index, idx_w, select_width, signed=False)
    source_value = _read_source(
        mb, source, "pw", index_ext, total_source_n, input_ref, history_realization,
        hist_widths,
    )

    product, product_w = _weighted_gather_term(
        b, weight_value, weight_w, source_value, elem_w,
        event_frac_bits.get(source, 0), source_signed=hist_signed[source],
    )
    guard = max(1, kernel_size.bit_length())
    block_acc_width = product_w + guard
    block_acc = mb.reg("block_acc", block_acc_width, reset_value=0)

    start_plus_1_c = b.const(cycle_width, 1)
    window_end_c = b.const(cycle_width, kernel_size + 1)
    accumulating = b.op(
        "and", b.op("ge", gather_cycle, start_plus_1_c),
        b.op("lt", gather_cycle, window_end_c),
    )
    at_step_start = b.op("eq", gather_cycle, start_plus_1_c)
    acc_base = b.op("mux", at_step_start, b.const(block_acc_width, 0), block_acc)
    product_wide = _extend(b, product, product_w, block_acc_width, signed=True)
    this_step_next = b.op("add", acc_base, product_wide)
    next_block_acc = b.op("mux", accumulating, this_step_next, block_acc)
    next_block_acc = b.op(
        "mux", at_gather_start, b.const(block_acc_width, 0), next_block_acc
    )
    mb.always_ff("clk", [RegUpdate("block_acc", next_block_acc)])

    # -- finalize: the average divide (if any), combinational in the drain cycle. A
    # bare pool block has `frac_bits == 0` and no bias
    # (`lower.py::_conv_weight_memories`), so there is no shift or bias add ----------
    if memory.average:
        div_ast = avg_pool_div_ast(memory.kernel_area)
        computed = _build_ast(
            b, div_ast, state_refs={},
            gathered={"sum": (this_step_next, block_acc_width)}, frac_bits=0,
        )
        div_ref, div_w, _dtype = computed[div_ast.output_values["out"]]
        finalized = _extend(b, div_ref, div_w, block_acc_width, signed=True)
    else:
        finalized = this_step_next
    final_ext = _extend(b, finalized, block_acc_width, own_width, signed=True)

    # -- output capture: one register per row into `core_output`, as in
    # `_build_core_module`. A "memory"-realized pool (keyed by `pool.population`,
    # the id readers reference, not the per-chunk `pool.id`) gets the scalar
    # `commit_row`/`commit_value`/`commit_we` ports instead. A pool has no
    # output-only pre-pass.
    memory_realization = (
        history_realization.get(pool.population, "shift-register") == "memory"
    )
    out_regs = []
    if not memory_realization:
        for i in range(pool.n):
            row_match = b.op("eq", gather_row, b.const(row_width, i))
            enable = b.op("and", gather_commit, row_match)
            reg = mb.reg(f"out_{i}", own_width, reset_value=0)
            mb.always_ff("clk", [RegUpdate(f"out_{i}", final_ext, enable=enable)])
            out_regs.append(reg)

    if memory_realization:
        mb.port("commit_row", row_width, "output")
        mb.assign("commit_row", gather_row)
        mb.port("commit_value", own_width, "output")
        mb.assign("commit_value", final_ext)
        mb.port("commit_we", 1, "output")
        mb.assign("commit_we", gather_commit)
    else:
        mb.port("core_output", pool.n * own_width, "output")
        mb.assign("core_output", _concat_lsb0(b, out_regs))

    # A same-level consumer must wait for this chunk's gather to finish
    # (`structure.level_cycles`), so `gather_done` is exported. Every promoted pool
    # has a same-level consumer (`lower.py` refuses a pool feeding a boundary
    # directly).
    mb.port("done", 1, "output")
    mb.assign("done", gather_done)

    return mb.build()


# -- a matrix-fed output boundary's gather engine -------------------------------------


def _build_boundary_gather_engine(
    mb: ModuleBuilder,
    boundary: BoundaryPlan,
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    event_frac_bits: Mapping[str, int],
    counts: Mapping[str, int],
    referenced: Mapping[str, int],
    full_bus: Mapping[str, int],
    boundary_enable: int,
    history_realization: Mapping[str, str] = _NO_HISTORY_REALIZATION,
    memory_sources: Mapping[str, _MemorySource] = _EMPTY_MEMORY_SOURCES,
    pop_wire: Mapping[tuple[str, str], int] = _EMPTY_POP_WIRE,
    bank_delay_offset: Mapping[str, int] | None = None,
) -> list[tuple[int, int]] | None:
    """The gather engine for a cores-mode output boundary's `weight_memory`.

    Built inline in `net_top`, next to the boundary's wired contribution, not as a
    module instance: a boundary has no state memory, no body and no pipeline, so a
    row's ``gather_commit`` cycle is its commit cycle and no row-tag register is
    needed. Otherwise it is a subset of `_build_core_module`'s gather engine (the
    same dense-scan, CSR-scan and conv address and accumulate shapes, per-row lookups
    that reduce to constants for a dense-only boundary), reading ``full_bus``
    directly instead of ``in_<source>`` ports.

    Returns one ``(reg_id, width)`` per boundary row, latched when the row's gather
    settles and stable for the rest of the timestep, or ``None`` for a boundary with
    no `weight_memory` (purely combinational and wired-only).
    """
    memories = boundary.weight_memory or ()
    if not memories:
        return None
    b = mb.exprs
    n = boundary.n
    prefix = f"bnd_{_ident(boundary.name)}"

    # -- schedule: as `_gather_schedule`, over one flat block list (a boundary has
    # no ports) ---------------------------------------------------------------------
    steps: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
    t = [0] * n
    for i, memory in enumerate(memories):
        if isinstance(memory, CSRWeightMemory):
            if memory.nnz == 0:
                continue
            widths = memory.row_nnz
        elif isinstance(memory, ConvWeightMemory):
            widths = (memory.kernel_size,) * n
        else:
            widths = (memory.source_width,) * n
        steps.append((i, tuple(t), widths))
        # The same drain as `_gather_schedule` (no +1).
        drain = (
            PIPELINED_GATHER_LATENCY if memory_is_pipelined(memory)
            else UNPIPELINED_GATHER_LATENCY
        )
        t = [t[r] + widths[r] + drain for r in range(n)]

    # The once-per-row settle cycle depends on the last step only
    # (`structure.core_row_gather_cycles`).
    tail_pipelined = bool(steps) and memory_is_pipelined(memories[steps[-1][0]])
    row_gather_cycles = (
        [
            sum(
                widths[r] + (
                    PIPELINED_GATHER_LATENCY
                    if memory_is_pipelined(memories[idx])
                    else UNPIPELINED_GATHER_LATENCY
                )
                for idx, _s, widths in steps
            )
            + (1 if tail_pipelined else 0)
            for r in range(n)
        ]
        if steps else [0] * n
    )
    row_gather_window = [max(g, 1) + 1 for g in row_gather_cycles]
    gather_window = max(row_gather_window)
    row_width = _uwidth(n - 1)
    cycle_width = _uwidth(gather_window - 1)

    # -- the gather sequencer: `_build_core_module`'s, without the init sequencer (no
    # state memory to reset) --------------------------------------------------------
    gather_done = mb.reg(f"{prefix}_done", 1, reset_value=0)
    gather_active = b.op("and", boundary_enable, b.op("not", gather_done))
    gather_row = mb.reg(f"{prefix}_row", row_width, reset_value=0)
    gather_cycle = mb.reg(f"{prefix}_cycle", cycle_width, reset_value=0)
    last_gather_cycle = _row_constant(
        b, [w - 1 for w in row_gather_window], gather_row, row_width
    )
    at_last_gather_cycle = b.op("eq", gather_cycle, last_gather_cycle)
    at_last_gather_row = b.op("eq", gather_row, b.const(row_width, n - 1))
    next_gather_cycle = b.op(
        "mux", gather_active,
        b.op("mux", at_last_gather_cycle, b.const(cycle_width, 0),
             b.op("add", gather_cycle, b.const(cycle_width, 1))),
        gather_cycle,
    )
    gather_commit = b.op("and", gather_active, at_last_gather_cycle)
    finished_pass = b.op("and", gather_commit, at_last_gather_row)
    next_gather_row = b.op(
        "mux", gather_commit,
        b.op("mux", at_last_gather_row, b.const(row_width, 0),
             b.op("add", gather_row, b.const(row_width, 1))),
        gather_row,
    )
    next_gather_done = b.op(
        "mux", boundary_enable, b.op("or", gather_done, finished_pass),
        b.const(1, 0),
    )
    mb.always_ff(
        "clk",
        [
            RegUpdate(f"{prefix}_cycle", next_gather_cycle),
            RegUpdate(f"{prefix}_row", next_gather_row),
            RegUpdate(f"{prefix}_done", next_gather_done),
        ],
    )
    at_gather_start = b.op("eq", gather_cycle, b.const(cycle_width, 0))

    # -- weight memory: one nircast_ram_sp instance per contributing block ------------
    zero1 = b.const(1, 0)

    def read_only_memory(
        mem_name: str, width: int, depth: int, addr_value: int, init_file: str,
        *, pipeline: bool = False,
    ) -> int:
        addr_width = _uwidth(depth - 1)
        mb.wire(f"{mem_name}_we", 1)
        mb.assign(f"{mem_name}_we", zero1)
        mb.wire(f"{mem_name}_din", width)
        mb.assign(f"{mem_name}_din", b.const(width, 0))
        mb.wire(f"{mem_name}_addr", addr_width)
        mb.assign(f"{mem_name}_addr", addr_value)
        dout_id = mb.wire(f"{mem_name}_dout", width)
        mb.instance(
            "nircast_ram_sp", f"u_{mem_name}",
            [
                Parameter("WIDTH", width), Parameter("DEPTH", depth),
                Parameter("ADDR_WIDTH", addr_width), Parameter("INIT_FILE", init_file),
                Parameter("PIPELINE", 1 if pipeline else 0),
            ],
            [
                ("clk", "clk"), ("we", f"{mem_name}_we"), ("addr", f"{mem_name}_addr"),
                ("din", f"{mem_name}_din"), ("dout", f"{mem_name}_dout"),
            ],
        )
        return dout_id

    memory_dout: dict[int, tuple[int, int]] = {}
    entry_index_dout: dict[int, tuple[int, int]] = {}
    # As in `_build_core_module`: a conv tap's `source_addr` is available one cycle
    # before `entry_index_dout`'s delayed copy (not for CSR-scan blocks).
    entry_index_early: dict[int, tuple[int, int]] = {}
    # CSR-scan touched-column hull from `memory.entries`, as in `_build_core_module`.
    entry_col_hull: dict[int, tuple[int, int]] = {}
    starts_by_idx: dict[int, tuple[int, ...]] = {}
    widths_by_idx: dict[int, tuple[int, ...]] = {}
    for index, starts, widths in steps:
        memory = memories[index]
        assert not isinstance(memory, EventWeightMemory)
        starts_by_idx[index] = starts
        widths_by_idx[index] = widths
        mem_name = f"{prefix}_w_{index}"
        idx_tag = f"idx{index}"
        start_lookup, start_w = _row_lookup(
            mb, boundary.name, f"starts_{idx_tag}", list(starts),
            gather_row, gather_commit, row_width,
        )
        if isinstance(memory, CSRWeightMemory):
            weight_w = _csr_weight_width(memory)
            idx_w = _csr_index_width(memory)
            word_w = weight_w + idx_w
            depth = memory.nnz
            addr_width = _uwidth(depth - 1)
            row_base = [sum(memory.row_nnz[:r]) for r in range(n)]
            base_lookup, base_w = _row_lookup(
                mb, boundary.name, f"rowbase_{idx_tag}", row_base,
                gather_row, gather_commit, row_width,
            )
            base_ext = _extend(b, base_lookup, base_w, addr_width, signed=False)
            cycle_ext = _extend(b, gather_cycle, cycle_width, addr_width, signed=False)
            start_ext = _extend(b, start_lookup, start_w, addr_width, signed=False)
            col_issue = b.op("sub", cycle_ext, start_ext)
            addr = b.op("add", base_ext, col_issue)
            # See `_build_core_module`'s identical CSR branch: a memory-realized
            # source needs the index one cycle earlier than the weight.
            memory_source = (
                history_realization.get(memory.source, "shift-register") == "memory"
            )
            dout_id = read_only_memory(
                mem_name, word_w, depth, addr,
                _boundary_weight_hex_filename(boundary, index),
                pipeline=not memory_source,
            )
            weight_field = _select(b, dout_id, weight_w - 1, 0, word_w)
            index_field = _select(b, dout_id, word_w - 1, weight_w, word_w)
            if memory_source:
                weight_field = _delay1(mb, f"{mem_name}_wgt_d", weight_field, weight_w)
            memory_dout[index] = (weight_field, weight_w)
            entry_index_dout[index] = (index_field, idx_w)
            cols = [
                col % counts[memory.source]
                for row in memory.entries for col, _weight in row
            ]
            if cols:
                entry_col_hull[index] = (min(cols), max(cols))
        elif isinstance(memory, ConvWeightMemory):
            # As in `_build_core_module`'s bare conv branch: no address ROM, the
            # source index and kernel-ROM address come from
            # `_build_conv_bare_address`.
            (
                (source_addr, idx_w), (kernel_addr, kernel_addr_w), valid,
                _ic_val, _pos_values, _window_first_cycle,
            ) = _build_conv_bare_address(
                mb, memory, f"{prefix}_cw_{index}",
                gather_row, row_width, gather_cycle, cycle_width,
                start_lookup, start_w, memory.kernel_size, gather_active,
                gather_commit,
            )
            # As in `_build_core_module`: `source_addr`/`valid` get the kernel ROM's
            # latency (`_delay1`, or `_delay2` for a `PIPELINE=1` ROM).
            cw_prefix = f"{prefix}_cw_{index}"
            conv_pipelined = memory_is_pipelined(memory)
            conv_delay = _delay2 if conv_pipelined else _delay1
            valid_d = conv_delay(mb, f"{cw_prefix}_valid_d", valid, 1)
            source_addr_d = conv_delay(mb, f"{cw_prefix}_src_d", source_addr, idx_w)
            # The memory-realized bank address lead, as in `_build_core_module`.
            entry_index_early[index] = (
                _delay1(mb, f"{cw_prefix}_src_early_d", source_addr, idx_w)
                if conv_pipelined else source_addr,
                idx_w,
            )
            if memory.kernel:
                weight_w = _conv_kernel_width(memory)
                depth = len(memory.kernel)
                rom_addr_w = _uwidth(depth - 1)
                kernel_addr_ext = _extend(
                    b, kernel_addr, kernel_addr_w, rom_addr_w, signed=False,
                )
                safe_addr = b.op(
                    "mux", valid, kernel_addr_ext, b.const(rom_addr_w, 0),
                )
                kernel_rom_dout = read_only_memory(
                    f"{mem_name}_k", weight_w, depth, safe_addr,
                    f"{_boundary_weight_hex_filename(boundary, index)}.kernel",
                    pipeline=True,
                )
                weight_value = b.op(
                    "mux", valid_d, kernel_rom_dout, b.const(weight_w, 0),
                )
            else:
                # A bare pool-only block: gain 1 stored in 2 bits so it
                # sign-extends to +1, as in `_build_core_module`.
                weight_w = 2
                weight_value = b.op("mux", valid_d, b.const(2, 1), b.const(2, 0))
            memory_dout[index] = (weight_value, weight_w)
            entry_index_dout[index] = (source_addr_d, idx_w)
        else:
            w = _weight_memory_width(memory)
            depth = n * memory.source_width
            addr_width = _uwidth(depth - 1)
            row_ext = _extend(b, gather_row, row_width, addr_width, signed=False)
            product = _dense_row_product(b, row_ext, addr_width, memory.source_width)
            cycle_ext = _extend(b, gather_cycle, cycle_width, addr_width, signed=False)
            start_ext = _extend(b, start_lookup, start_w, addr_width, signed=False)
            col_issue = b.op("sub", cycle_ext, start_ext)
            addr = b.op("add", product, col_issue)
            dout_id = read_only_memory(
                mem_name, w, depth, addr,
                _boundary_weight_hex_filename(boundary, index),
                pipeline=True,
            )
            memory_dout[index] = (dout_id, w)

    # -- the accumulate engine: `block_acc` and one `port_total` (a boundary has one
    # implicit port) ----------------------------------------------------------------
    block_acc_width = 1
    for index, _starts, _widths in steps:
        memory = memories[index]
        assert not isinstance(memory, EventWeightMemory)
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
    for index, _starts, _widths in steps:
        # Bias headroom, as in `_build_core_module` (`bias_fit_width`).
        memory = memories[index]
        block_acc_width = bias_fit_width(
            block_acc_width, memory.bias, memory.frac_bits
        )
    block_acc = (
        mb.reg(f"{prefix}_acc", block_acc_width, reset_value=0) if steps else None
    )
    port_total_width = (
        block_acc_width + max(1, len(steps).bit_length()) + 4 if steps else 1
    )
    port_total_reg = (
        mb.reg(f"{prefix}_total", port_total_width, reset_value=0) if steps else None
    )

    if steps:
        assert block_acc is not None and port_total_reg is not None
        next_block_acc = block_acc
        finalize_value: dict[int, int] = {}
        finalizing_by_idx: dict[int, int] = {}
        for index, starts, widths in steps:
            memory = memories[index]
            dout_id, w = memory_dout[index]
            elem_w = hist_widths[memory.source]
            src_n = counts[memory.source]
            total_source_n = (referenced[memory.source] + 1) * src_n

            idx_tag = f"idx{index}"
            # Latency and finalize timing as in `_build_core_module`.
            pipelined = memory_is_pipelined(memory)
            latency = (
                PIPELINED_GATHER_LATENCY if pipelined else UNPIPELINED_GATHER_LATENCY
            )
            start_plus_lat_values = [s + latency for s in starts]
            window_end_values = [starts[r] + widths[r] + latency for r in range(n)]
            start_plus_lat, start_plus_lat_w = _row_lookup(
                mb, boundary.name, f"startplus{latency}_{idx_tag}",
                start_plus_lat_values, gather_row, gather_commit, row_width,
            )
            window_end, window_end_w = _row_lookup(
                mb, boundary.name, f"windowend_{idx_tag}", window_end_values,
                gather_row, gather_commit, row_width,
            )
            if pipelined:
                finalize_at, finalize_at_w = window_end, window_end_w
            else:
                finalize_at_values = [starts[r] + widths[r] for r in range(n)]
                finalize_at, finalize_at_w = _row_lookup(
                    mb, boundary.name, f"finalizeat_{idx_tag}", finalize_at_values,
                    gather_row, gather_commit, row_width,
                )
            start_plus_lat_c = _extend(
                b, start_plus_lat, start_plus_lat_w, cycle_width, signed=False
            )
            window_end_c = _extend(
                b, window_end, window_end_w, cycle_width, signed=False
            )
            finalize_at_c = _extend(
                b, finalize_at, finalize_at_w, cycle_width, signed=False
            )

            accumulating = b.op(
                "and",
                b.op("ge", gather_cycle, start_plus_lat_c),
                b.op("lt", gather_cycle, window_end_c),
            )
            # `col_wide` base as in `_build_core_module`.
            col_base_c = (
                b.op("sub", start_plus_lat_c, b.const(cycle_width, 1)) if pipelined
                else start_plus_lat_c
            )
            col_wide = b.op("sub", gather_cycle, col_base_c)

            is_memory = (
                history_realization.get(memory.source, "shift-register") == "memory"
            )
            if isinstance(memory, (CSRWeightMemory, ConvWeightMemory)):
                # Bank address lead by one cycle (see `entry_index_early`).
                if is_memory and index in entry_index_early:
                    idx_id, idx_w = entry_index_early[index]
                else:
                    idx_id, idx_w = entry_index_dout[index]
                select_width = _uwidth(max(total_source_n - 1, 0))
                index_ext = _extend(b, idx_id, idx_w, select_width, signed=False)
                if is_memory:
                    info = memory_sources[memory.source]
                    source_value = _resolve_bank_source(
                        mb, memory.source, index_ext, select_width, info.producers,
                        pop_wire, info.slot, info.slot_width, info.ring_depth,
                        counts[memory.source], elem_w, f"{prefix}_{index}",
                        col_hull=entry_col_hull.get(index)
                        if isinstance(memory, CSRWeightMemory) else None,
                        delay_offset=(bank_delay_offset or {}).get(memory.source, 0),
                        pow2_stride=info.pow2_stride,
                        index_is_column=info.index_is_column,
                        read_slot=info.read_slot,
                    )
                else:
                    source_value = _indexed_select(
                        b, full_bus[memory.source], index_ext, elem_w, total_source_n
                    )
            else:
                col_width = _uwidth(memory.source_width - 1)
                if is_memory:
                    # Bank address one cycle early, as in `_build_core_module`'s
                    # dense branch.
                    memory_col = _extend(
                        b, b.op("add", col_wide, b.const(cycle_width, 1)),
                        cycle_width, col_width, signed=False,
                    )
                    info = memory_sources[memory.source]
                    source_value = _resolve_bank_source(
                        mb, memory.source, memory_col, col_width,
                        info.producers, pop_wire, info.slot, info.slot_width,
                        info.ring_depth, counts[memory.source], elem_w,
                        f"{prefix}_{index}",
                        delay_offset=(bank_delay_offset or {}).get(memory.source, 0),
                        pow2_stride=info.pow2_stride,
                        index_is_column=info.index_is_column,
                        read_slot=info.read_slot,
                    )
                else:
                    col_for_accumulate = _extend(
                        b, col_wide, cycle_width, col_width, signed=False
                    )
                    source_bus = _select(
                        b, full_bus[memory.source], memory.source_width * elem_w - 1,
                        0, total_source_n * elem_w,
                    )
                    source_value = _indexed_select(
                        b, source_bus, col_for_accumulate, elem_w,
                        memory.source_width,
                    )

            product, product_w = _weighted_gather_term(
                b, dout_id, w, source_value, elem_w,
                event_frac_bits.get(memory.source, 0),
                source_signed=hist_signed[memory.source],
            )
            if pipelined:
                # Registered product, as in `_build_core_module`.
                product = _delay1(
                    mb, f"{prefix}_{index}_product_reg", product, product_w
                )
            product_wide = _extend(b, product, product_w, block_acc_width, signed=True)
            # Each step's first accumulating cycle starts from 0, as in
            # `_build_core_module` (`block_acc` is shared across steps).
            at_step_start = b.op("eq", gather_cycle, start_plus_lat_c)
            acc_base = b.op(
                "mux", at_step_start, b.const(block_acc_width, 0), block_acc
            )
            this_step_next = b.op("add", acc_base, product_wide)
            next_block_acc = b.op("mux", accumulating, this_step_next, next_block_acc)

            finalizing = b.op("eq", gather_cycle, finalize_at_c)
            finalizing_by_idx[index] = finalizing
            # Finalize order and source as in `_build_core_module`.
            finalize_source = block_acc if pipelined else this_step_next
            if pipelined and isinstance(memory, CSRWeightMemory) and 0 in widths:
                # An empty CSR row must not re-add the previous step's `block_acc`
                # (see `_build_core_module`).
                finalize_source = b.op(
                    "mux", b.op("ne", window_end_c, start_plus_lat_c), block_acc,
                    b.const(block_acc_width, 0),
                )
            if isinstance(memory, ConvWeightMemory) and memory.average:
                div_ast = avg_pool_div_ast(memory.kernel_area)
                computed = _build_ast(
                    b, div_ast, state_refs={},
                    gathered={"sum": (finalize_source, block_acc_width)}, frac_bits=0,
                )
                div_ref, div_w, _dtype = computed[div_ast.output_values["out"]]
                accumulated = _extend(b, div_ref, div_w, block_acc_width, signed=True)
            else:
                accumulated = finalize_source
            shifted = (
                b.shift_const("ashr_const", accumulated, memory.frac_bits)
                if memory.frac_bits else accumulated
            )
            if memory.bias is not None:
                # Per-row bias, as in `_build_core_module`.
                bias_raw, bias_w = _row_lookup(
                    mb, boundary.name, f"bias_{idx_tag}",
                    [int(v) for v in memory.bias],
                    gather_row, gather_commit, row_width, signed=True,
                )
                bias_value = _extend(b, bias_raw, bias_w, block_acc_width, signed=True)
                finalized = b.op("add", shifted, bias_value)
            else:
                finalized = shifted
            finalize_value[index] = finalized

        next_port_total = port_total_reg
        for index, _starts, _widths in steps:
            finalizing = finalizing_by_idx[index]
            finalized_ext = _extend(
                b, finalize_value[index], block_acc_width, port_total_width, signed=True
            )
            summed = b.op("add", next_port_total, finalized_ext)
            next_port_total = b.op("mux", finalizing, summed, next_port_total)

        next_block_acc = b.op(
            "mux", at_gather_start, b.const(block_acc_width, 0), next_block_acc
        )
        next_port_total = b.op(
            "mux", at_gather_start, b.const(port_total_width, 0), next_port_total
        )
        mb.always_ff("clk", [RegUpdate(f"{prefix}_acc", next_block_acc)])
    else:
        next_port_total = b.const(1, 0)

    # -- per-row capture: `{prefix}_r{i}` latched on the row's `gather_commit`, like
    # `_build_core_module`'s output capture without a pipeline drain. It reads
    # `port_total_reg`, not `next_port_total`: the register already holds the
    # finalized value the cycle `gather_commit` fires.
    updates = [RegUpdate(f"{prefix}_total", next_port_total)] if steps else []
    captures: list[tuple[int, int]] = []
    for i in range(n):
        row_match = b.op("eq", gather_row, b.const(row_width, i))
        capture_now = b.op("and", gather_commit, row_match)
        reg = mb.reg(f"{prefix}_r{i}", port_total_width, reset_value=0)
        if steps:
            assert port_total_reg is not None
            current = port_total_reg
        else:
            current = b.const(port_total_width, 0)
        updates.append(
            RegUpdate(f"{prefix}_r{i}", b.op("mux", capture_now, current, reg))
        )
        captures.append((reg, port_total_width))
    mb.always_ff("clk", updates)
    return captures


# -- net_seq: the one-hot walking-bit level sequencer ---------------------------------


def _build_seq_module(
    level_targets: Sequence[int], *, drain: bool = False, boundary_cycles: int = 0,
    has_event_driven: bool = False,
) -> Module:
    """The one-hot level sequencer, holding each level for a compile-time cycle count.

    An `L`-bit one-hot register shifts one position per level from ``step_valid``; a
    per-level countdown lets it shift once ``level_targets[k]`` cycles have elapsed.
    The schedule has no data-dependent stalls, so the targets are constants. In
    spatial mode every target is 1 (`structure.level_cycles`), which gives one cycle
    per level.

    ``out_valid`` is a registered copy of "the top level finished its last cycle"
    (``top_bit & reached_target``), because a level's registers are only stable the
    cycle after their clock edge. ``step_ready`` is ``idle``, which rises in the same
    cycle as ``out_valid``, so back-to-back timesteps need no dead cycle.

    ``drain`` (every cores-mode plan) adds one internal phantom position after the
    real levels, held one cycle and not exposed on ``level_enable``. It delays
    ``out_valid``/``step_ready`` by one cycle: the population-wide ``hist0`` register
    in `_build_top_module` samples a core's last output register one cycle after the
    population's ``enable`` falls, and without the drain ``out_valid`` would fire
    before ``hist0`` holds this timestep's value. Spatial mode latches its history
    from the same combinational source in the same cycle, so it needs no drain.

    ``boundary_cycles`` (`structure.boundary_drain_cycles`) adds a second phantom
    position, after ``drain``, held for that many cycles so every matrix-fed output
    boundary's gather engine (`_build_boundary_gather_engine`, all running at once)
    can finish. It is exposed as the ``boundary_enable`` output. Zero adds nothing.

    ``has_event_driven`` adds an ``event_done`` input, one bit per real level (the AND
    of that level's event cores' ``event_done``, 0 for a level without one), ORed into
    the current level's ``reached_target``. A level advances when its counter reaches
    the static worst case (`structure.core_cycles`) or when every event core in it has
    finished early. An AND would never fire before the ceiling, since the gather
    already waits for the scatter phase. Phantom positions read 0.
    """
    length = max(len(level_targets), 1)
    real_targets = list(level_targets) or [1]
    has_boundary = boundary_cycles > 0
    extra_positions = (1 if drain else 0) + (1 if has_boundary else 0)
    total_length = length + extra_positions
    targets = list(real_targets)
    if drain:
        targets.append(1)
    if has_boundary:
        targets.append(boundary_cycles)
    count_width = min_width(max(max(targets) - 1, 0))

    mb = ModuleBuilder("net_seq")
    b = mb.exprs
    mb.port("clk", 1, "input")
    mb.port("rst", 1, "input")
    step_valid = mb.port("step_valid", 1, "input")
    #: Every core's `ready`, ANDed by `_build_top_module` (tied to 1 in spatial mode).
    #: `step_ready` stays low until every core's state memory is initialized.
    cores_ready = mb.port("cores_ready", 1, "input")
    mb.port("step_ready", 1, "output")
    mb.port("out_valid", 1, "output")
    mb.port("level_enable", length, "output")
    if has_boundary:
        mb.port("boundary_enable", 1, "output")
    event_done_port = (
        mb.port("event_done", length, "input") if has_event_driven else None
    )

    level = mb.reg("level", total_length, reset_value=0)
    counter = mb.reg("level_counter", count_width, reset_value=0)
    zero = b.const(total_length, 0)
    one = b.const(total_length, 1)
    idle = b.op("eq", level, zero)
    shifted = b.shift_const("shl_const", level, 1)

    # `target_for(level)`: a linear priority mux over the one-hot bits. There are
    # only a handful of positions, so a balanced tree is not worth it.
    target_minus_one = b.const(count_width, max(targets[0] - 1, 0))
    for k in range(1, total_length):
        bit_k = _select(b, level, k, k, total_length)
        target_minus_one = b.op(
            "mux", bit_k, b.const(count_width, max(targets[k] - 1, 0)), target_minus_one
        )
    counter_reached = b.op("eq", counter, target_minus_one)
    if event_done_port is not None:
        # The same linear chain, defaulting to 0 (never early-complete) for every
        # phantom position, since none contains a core.
        event_ok = b.const(1, 0)
        for k in range(length):
            bit_k = _select(b, level, k, k, total_length)
            event_ok = b.op(
                "mux", bit_k, _select(b, event_done_port, k, k, length), event_ok
            )
        reached_target = b.op("or", counter_reached, event_ok)
    else:
        reached_target = counter_reached

    start_val = b.op("mux", step_valid, one, zero)
    stay_or_advance = b.op("mux", reached_target, shifted, level)
    next_level = b.op("mux", idle, start_val, stay_or_advance)
    next_counter_active = b.op(
        "mux", reached_target, b.const(count_width, 0),
        b.op("add", counter, b.const(count_width, 1)),
    )
    next_counter = b.op("mux", idle, b.const(count_width, 0), next_counter_active)
    mb.always_ff(
        "clk",
        [RegUpdate("level", next_level), RegUpdate("level_counter", next_counter)],
    )

    out_valid_reg = mb.reg("out_valid_r", 1, reset_value=0)
    top_bit = _select(b, level, total_length - 1, total_length - 1, total_length)
    top_bit_done = b.op("and", top_bit, reached_target)
    mb.always_ff("clk", [RegUpdate("out_valid_r", top_bit_done)])

    mb.assign("step_ready", b.op("and", idle, cores_ready))
    mb.assign("out_valid", out_valid_reg)
    mb.assign("level_enable", _select(b, level, length - 1, 0, total_length))
    if has_boundary:
        boundary_bit = length + (1 if drain else 0)
        mb.assign(
            "boundary_enable",
            _select(b, level, boundary_bit, boundary_bit, total_length),
        )
    return mb.build()


def _build_overlap_seq_module(
    level_targets: Sequence[int], *, boundary_cycles: int = 0,
    has_event_driven: bool = False,
) -> Module:
    """`net_seq` for an overlap plan (`VerilogPlan.overlap`), with the same ports as
    `_build_seq_module`.

    One compute position enables every level at once (level ``k`` works on timestep
    ``t - k``), followed by the one-cycle ``hist0`` drain and the optional
    output-boundary phase. The compute position ends when every valid level is done:
    its static ceiling (``level_counter >= level_targets[k] - 1``) or, with an event
    block, its ``event_done``; a level with the longest target needs only
    ``level_counter == max - 1``. Every level's ``enable`` falls in the same cycle,
    so every population commits once, at the end of the phase.

    ``fill`` (``depth - 1`` bits, cleared by ``rst``) keeps level ``k`` disabled for
    the first ``k`` steps after reset; otherwise it would run on timestep ``-k`` and
    decay its state on a zero input the plan model never sees. Level ``k > 0`` is
    enabled once ``fill[k - 1]`` is set, and ``fill`` shifts in a 1 at the end of each
    compute phase, so a new sample starts after ``rst`` as in a serial build."""
    length = max(len(level_targets), 1)
    real_targets = list(level_targets) or [1]
    max_target = max(real_targets)
    has_boundary = boundary_cycles > 0
    targets = [max_target, 1] + ([boundary_cycles] if has_boundary else [])
    total_length = len(targets)
    count_width = min_width(max(max(targets) - 1, 0))

    mb = ModuleBuilder("net_seq")
    b = mb.exprs
    mb.port("clk", 1, "input")
    mb.port("rst", 1, "input")
    step_valid = mb.port("step_valid", 1, "input")
    cores_ready = mb.port("cores_ready", 1, "input")
    mb.port("step_ready", 1, "output")
    mb.port("out_valid", 1, "output")
    mb.port("level_enable", length, "output")
    if has_boundary:
        mb.port("boundary_enable", 1, "output")
    event_done_port = (
        mb.port("event_done", length, "input") if has_event_driven else None
    )

    level = mb.reg("level", total_length, reset_value=0)
    counter = mb.reg("level_counter", count_width, reset_value=0)
    fill = mb.reg("fill", length - 1, reset_value=0) if length > 1 else None
    zero = b.const(total_length, 0)
    one = b.const(total_length, 1)
    idle = b.op("eq", level, zero)
    shifted = b.shift_const("shl_const", level, 1)
    compute_bit = _select(b, level, 0, 0, total_length)

    target_minus_one = b.const(count_width, max(targets[0] - 1, 0))
    for k in range(1, total_length):
        bit_k = _select(b, level, k, k, total_length)
        target_minus_one = b.op(
            "mux", bit_k, b.const(count_width, max(targets[k] - 1, 0)), target_minus_one
        )
    counter_reached = b.op("eq", counter, target_minus_one)

    def valid(k: int) -> int:
        assert fill is not None
        return _select(b, fill, k - 1, k - 1, length - 1)

    if event_done_port is not None:
        at_max = b.op("eq", counter, b.const(count_width, max(max_target - 1, 0)))
        all_done = b.const(1, 1)
        for k, target in enumerate(real_targets):
            static_k = (
                at_max if target == max_target
                else b.op("ge", counter, b.const(count_width, max(target - 1, 0)))
            )
            ok_k = b.op("or", _select(b, event_done_port, k, k, length), static_k)
            if k > 0:
                ok_k = b.op("or", ok_k, b.op("not", valid(k)))
            all_done = b.op("and", all_done, ok_k)
        reached_target = b.op("mux", compute_bit, all_done, counter_reached)
    else:
        reached_target = counter_reached

    start_val = b.op("mux", step_valid, one, zero)
    stay_or_advance = b.op("mux", reached_target, shifted, level)
    next_level = b.op("mux", idle, start_val, stay_or_advance)
    next_counter_active = b.op(
        "mux", reached_target, b.const(count_width, 0),
        b.op("add", counter, b.const(count_width, 1)),
    )
    next_counter = b.op("mux", idle, b.const(count_width, 0), next_counter_active)
    updates = [RegUpdate("level", next_level), RegUpdate("level_counter", next_counter)]
    if fill is not None:
        compute_end = b.op("and", compute_bit, reached_target)
        filled = b.op(
            "or", b.shift_const("shl_const", fill, 1), b.const(length - 1, 1)
        )
        updates.append(RegUpdate("fill", filled, enable=compute_end))
    mb.always_ff("clk", updates)

    out_valid_reg = mb.reg("out_valid_r", 1, reset_value=0)
    top_bit = _select(b, level, total_length - 1, total_length - 1, total_length)
    top_bit_done = b.op("and", top_bit, reached_target)
    mb.always_ff("clk", [RegUpdate("out_valid_r", top_bit_done)])

    mb.assign("step_ready", b.op("and", idle, cores_ready))
    mb.assign("out_valid", out_valid_reg)
    enables = [compute_bit] + [
        b.op("and", compute_bit, valid(k)) for k in range(1, length)
    ]
    mb.assign("level_enable", _concat_lsb0(b, enables))
    if has_boundary:
        mb.assign("boundary_enable", _select(b, level, 2, 2, total_length))
    return mb.build()


# -- banked spike history (producer-banked, reader-replicated), resolved at the top
# level ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _MemorySource:
    """One "memory"-realized source's shared ring-buffer state, built once per source
    in `_build_top_module` in place of its ``hist0..histD`` registers and used by
    every reader's ``bank_*`` ports through `_resolve_bank_source`."""

    slot: int
    slot_width: int
    ring_depth: int
    #: `(producer id, start, n)`, sorted by `start`.
    producers: tuple[tuple[str, int, int], ...]
    #: A banked spiking population: power-of-two slot stride
    #: (`_resolve_bank_source`'s ``pow2_stride``).
    pow2_stride: bool = False
    #: All of the source's readers read it undelayed (depth 0), so every index is a
    #: column (`_resolve_bank_source`'s ``index_is_column``).
    index_is_column: bool = False
    #: Read-side slot for a banked spiking population, or a memory population a
    #: promoted pool reads (`structure.pool_read_sources`): `slot` as it will be after
    #: this cycle's commit (`mux(commit, next_slot, slot)`), so a read in the commit
    #: cycle (a promoted pool's first tap, in the first cycle of the next level)
    #: already sees the step just committed. `None`: reads use `slot`.
    read_slot: int | None = None


def _resolve_bank_source(
    mb: ModuleBuilder,
    source: str,
    index: int,
    index_width: int,
    producers: Sequence[tuple[str, int, int]],
    pop_wire: Mapping[tuple[str, str], int],
    slot: int,
    slot_width: int,
    ring_depth: int,
    source_n: int,
    elem_w: int,
    instance_tag: str,
    col_hull: tuple[int, int] | None = None,
    delay_offset: int = 0,
    pow2_stride: bool = False,
    index_is_column: bool = False,
    read_slot: int | None = None,
) -> int:
    """Resolve one banked source read at the top level.

    Called once per (reader, source, tag), so each reader gets its own private
    replica per producer; all calls for a source share its ``slot`` register (one
    ring-buffer timeline per source).

    ``col_hull`` is an inclusive ``(lo, hi)`` bound on the columns this reader's
    ``index`` can present, computed by the caller from its data (a CSR reader's
    `entries`). A producer with no overlap is dropped and one with partial overlap
    gets a replica sized to the intersection. The producer still writes its full row
    range every timestep, so commits outside the replica's window are masked
    (``effective_we``), not rebased; a rebased write would wrap onto another slot.
    ``None`` gives full-range replicas.

    ``index_width`` is the caller's own bound; the delay/column decomposition tables
    have ``2**index_width`` entries, so a narrower caller gets smaller tables.

    ``producers`` is the source's ``(id, start, n)`` list sorted by ``start``; each
    producer's ``commit_row``/``commit_value``/``commit_we`` comes through
    ``pop_wire``, already wired by `_build_top_module`.

    Ring slots (D + 2 per source): a read at delay ``d`` uses
    ``phys_slot = (slot - 1 - d) mod ring_depth``, where ``slot`` is the next slot to
    write. It is computed as ``(slot + ring_depth - 1 - d) mod ring_depth``, which
    stays non-negative because ``d <= D = ring_depth - 2``, so only unsigned compares
    are needed.

    Overlap: ``delay_offset`` shifts the read to ``slot - 1 - (d + delay_offset)``.
    Zero gives the serial arithmetic. Otherwise the table stores ``d + offset + 1``
    (never negative: the offset is at least -1, a same-level read) against the
    constant ``ring_depth``, so an output-first population's undelayed self-read
    (``d + offset = -1``) lands on the slot being written this phase, which its
    pre-pass has already filled.

    ``pow2_stride`` (banked spiking populations,
    `structure.history_realization_by_source`): each replica slot is ``2**local_w``
    words instead of ``eff_n``, so the write
    address is ``{slot, row}`` and the read address ``{phys_slot, local}``, plain
    concatenations with no ``slot * n`` multiply or add on the read address path,
    which otherwise became the critical path. It costs up to 2x the replica's bits,
    and nothing for 1-bit words up to a RAM primitive's depth.

    ``index_is_column`` (with ``pow2_stride``): every reader reads undelayed, so every
    real index is a column with delay 0, and the decomposition tables become the
    constant ``bias`` and the index itself (avoiding a multi-MB constant table for a
    large source). An index past the source (a lead read past a row's last column, a
    padded conv tap) feeds a value its reader never uses, so it needs no entry.

    ``read_slot`` (`_MemorySource.read_slot`): the slot the read address uses; the
    write address always uses ``slot``.
    """
    b = mb.exprs
    total = 1 << index_width
    bias = delay_offset + 1 if delay_offset else 0
    col_w = _uwidth(max(source_n - 1, 0))
    if pow2_stride and index_is_column:
        delay_w = _uwidth(max(bias, 0))
        delay_id = b.const(delay_w, max(bias, 0))
        col_id = (
            _select(b, index, col_w - 1, 0, index_width) if index_width > col_w
            else _extend(b, index, index_width, col_w, signed=False)
        )
    else:
        delay_of = [max(i // source_n + bias, 0) for i in range(total)]
        col_of = [i % source_n for i in range(total)]
        delay_w = _uwidth(max(delay_of, default=0))
        delay_bus = _concat_lsb0(b, [b.const(delay_w, v) for v in delay_of])
        col_bus = _concat_lsb0(b, [b.const(col_w, v) for v in col_of])
        delay_id = _indexed_select(b, delay_bus, index, delay_w, total)
        col_id = _indexed_select(b, col_bus, index, col_w, total)

    if delay_offset:
        wide_w = max(1, (2 * ring_depth).bit_length(), delay_w)
        offset_value = ring_depth
    else:
        wide_w = max(1, (2 * ring_depth - 1).bit_length())
        offset_value = ring_depth - 1
    slot_wide = _extend(
        b, slot if read_slot is None else read_slot, slot_width, wide_w, signed=False
    )
    delay_wide = _extend(b, delay_id, delay_w, wide_w, signed=False)
    offset = b.const(wide_w, offset_value)
    raw = b.op("sub", b.op("add", slot_wide, offset), delay_wide)
    needs_sub = b.op("ge", raw, b.const(wide_w, ring_depth))
    phys_wide = b.op(
        "mux", needs_sub, b.op("sub", raw, b.const(wide_w, ring_depth)), raw,
    )
    ring_w = _uwidth(ring_depth - 1)
    phys_slot = _select(b, phys_wide, ring_w - 1, 0, wide_w)

    # Wide enough for `start + n` of the last producer, which can equal `source_n`.
    col_wide_w = _uwidth(source_n)
    col_ext = _extend(b, col_id, col_w, col_wide_w, signed=False)

    douts: list[tuple[int, int]] = []
    for producer_id, start, n in producers:
        # This reader's touched range within this producer: the full
        # `[start, start + n)` without a hull, else the intersection. A producer
        # with no overlap is skipped.
        if col_hull is not None:
            eff_start = max(start, col_hull[0])
            eff_end = min(start + n, col_hull[1] + 1)
            if eff_start >= eff_end:
                continue
        else:
            eff_start, eff_end = start, start + n
        eff_n = eff_end - eff_start
        row_offset = eff_start - start

        commit_row = pop_wire[(producer_id, "commit_row")]
        commit_value = pop_wire[(producer_id, "commit_value")]
        commit_we = pop_wire[(producer_id, "commit_we")]
        local_w = _uwidth(max(n - 1, 0))
        eff_local_w = _uwidth(max(eff_n - 1, 0))
        bank_addr_w = _uwidth(ring_depth * eff_n - 1)

        start_c = b.const(col_wide_w, eff_start)
        local_raw = b.op("sub", col_ext, start_c)
        local_addr = _select(b, local_raw, eff_local_w - 1, 0, col_wide_w)

        # `slot * n` and `phys_slot * n` are shift-and-add (`_const_mul`, mirrored by
        # `resources.py::_const_mul_cost`) so the address path has no multiplier.
        # `_const_mul` treats its operand as signed and the slot counters have no
        # spare sign bit, so each is zero-extended by one bit first. The replica
        # spans `eff_n` rows, not `n`.
        if pow2_stride:
            bank_addr_w = ring_w + eff_local_w
        else:
            slot_safe = _extend(b, slot, slot_width, slot_width + 1, signed=False)
            waddr_mul, waddr_mul_w = _const_mul(b, (slot_safe, slot_width + 1), eff_n)

        # `commit_row` walks the producer's full `[0, n)` range every timestep, so a
        # commit outside this replica's `[row_offset, row_offset + eff_n)` window is
        # masked (`effective_we`); rebasing alone would wrap onto another slot. No
        # check is built when the replica is not shrunk.
        need_lo_check = row_offset > 0
        need_hi_check = row_offset + eff_n < n
        if need_lo_check or need_hi_check:
            offset_c = b.const(local_w, row_offset)
            write_row_raw = (
                b.op("sub", commit_row, offset_c) if need_lo_check else commit_row
            )
            write_row = _select(b, write_row_raw, eff_local_w - 1, 0, local_w)
            # Only the needed checks are built: `b.op` creates its node eagerly, so
            # an unused comparator would remain as dead RTL that `resources.py`
            # does not cost.
            checks = []
            if need_lo_check:
                checks.append(b.op("ge", commit_row, offset_c))
            if need_hi_check:
                checks.append(
                    b.op("lt", commit_row, b.const(local_w, row_offset + eff_n))
                )
            in_range = checks[0] if len(checks) == 1 else b.op("and", *checks)
            effective_we = b.op("and", commit_we, in_range)
        else:
            write_row = commit_row
            effective_we = commit_we

        if pow2_stride:
            # `slot` and `phys_slot` are both `ring_w` bits.
            waddr = b.concat(slot, write_row)
            raddr = b.concat(phys_slot, local_addr)
        else:
            waddr = b.op(
                "add", _extend(b, waddr_mul, waddr_mul_w, bank_addr_w, signed=True),
                _extend(b, write_row, eff_local_w, bank_addr_w, signed=False),
            )
            phys_slot_safe = _extend(b, phys_slot, ring_w, ring_w + 1, signed=False)
            raddr_mul, raddr_mul_w = _const_mul(
                b, (phys_slot_safe, ring_w + 1), eff_n
            )
            raddr = b.op(
                "add", _extend(b, raddr_mul, raddr_mul_w, bank_addr_w, signed=True),
                _extend(b, local_addr, eff_local_w, bank_addr_w, signed=False),
            )

        prefix = f"bank_{_ident(source)}_{instance_tag}_{_ident(producer_id)}"
        mb.wire(f"{prefix}_we", 1)
        mb.assign(f"{prefix}_we", effective_we)
        mb.wire(f"{prefix}_waddr", bank_addr_w)
        mb.assign(f"{prefix}_waddr", waddr)
        mb.wire(f"{prefix}_din", elem_w)
        mb.assign(f"{prefix}_din", commit_value)
        mb.wire(f"{prefix}_raddr", bank_addr_w)
        mb.assign(f"{prefix}_raddr", raddr)
        dout_id = mb.wire(f"{prefix}_dout", elem_w)
        mb.instance(
            "nircast_ram_sdp", f"u_{prefix}",
            [
                Parameter("WIDTH", elem_w),
                Parameter(
                    "DEPTH",
                    ring_depth << eff_local_w if pow2_stride else ring_depth * eff_n,
                ),
                Parameter("ADDR_WIDTH", bank_addr_w),
            ],
            [
                ("clk", "clk"), ("we", f"{prefix}_we"),
                ("waddr", f"{prefix}_waddr"), ("din", f"{prefix}_din"),
                ("raddr", f"{prefix}_raddr"), ("dout", f"{prefix}_dout"),
            ],
        )
        owns = b.op(
            "and", b.op("ge", col_ext, start_c),
            b.op("lt", col_ext, b.const(col_wide_w, eff_end)),
        )
        # `nircast_ram_sdp`'s `dout` is registered: it carries the word addressed by
        # the previous cycle's `raddr`. The producer select must be delayed the same
        # way, or reads that cross a producer boundary on consecutive cycles (two or
        # more producers and a reader spanning them) would forward the wrong replica.
        owns_q = f"{prefix}_owns_q"
        mb.reg(owns_q, 1, reset_value=0)
        mb.always_ff("clk", [RegUpdate(owns_q, owns)])
        douts.append((b.ref(owns_q), dout_id))

    result = b.const(elem_w, 0)
    for owns, dout_id in reversed(douts):
        result = b.op("mux", owns, dout_id, result)
    return result


# -- net_top: pure wiring --------------------------------------------------------------


def _register_search_append(
    mb: ModuleBuilder, name: str, start: int, we: int, waddr: int, waddr_w: int,
    din: int, din_w: int, count: int, cnt_w: int, done: int,
) -> tuple[int, int, int, int, int]:
    """``event_pipeline=deep``: one register stage between an input boundary's shared
    search and the list append it drives in every consumer's replica. The count and
    ``fin`` readers see are delayed with it (and cleared with the search at step
    start), so an entry is never visible before it is written. Returns the registered
    ``(we, waddr, din, count, fin)``."""
    b = mb.exprs
    we_r = mb.reg(f"{name}_we_r", 1, reset_value=0)
    waddr_r = mb.reg(f"{name}_waddr_r", waddr_w, reset_value=0)
    din_r = mb.reg(f"{name}_din_r", din_w, reset_value=0)
    count_r = mb.reg(f"{name}_count_r", cnt_w, reset_value=0)
    fin_r = mb.reg(f"{name}_fin_r", 1, reset_value=1)
    mb.always_ff("clk", [
        RegUpdate(f"{name}_we_r", we),
        RegUpdate(f"{name}_waddr_r", waddr),
        RegUpdate(f"{name}_din_r", din),
        RegUpdate(f"{name}_count_r", b.op("mux", start, b.const(cnt_w, 0), count)),
        RegUpdate(f"{name}_fin_r", b.op("mux", start, b.const(1, 0), done)),
    ])
    return we_r, waddr_r, din_r, count_r, fin_r


def _build_event_list_boundary_lanes(
    mb: ModuleBuilder,
    src: EventListSource,
    si: str,
    pin: int,
    start: int,
    signals: dict[str, int],
    advance: Callable[[int, int, int], int],
    deep: bool = False,
) -> None:
    """The input-boundary half of `_build_event_list_state` with two parity lanes.

    One shared search per lane (columns ``lane, lane + 2, ...``, each with its own
    ``visited``, encoder, count and ``done``) appends to its own list, so the
    boundary yields two fired columns per cycle. A list stores ``column // 2``.
    ``deep``: each lane's append goes through `_register_search_append`."""
    b = mb.exprs
    bank_w = src.bank_w
    banks = src.banks
    n = src.n
    assert src.mask is not None
    mask_value = sum(1 << i for i, live in enumerate(src.mask) if live)
    fired = (
        pin if mask_value == (1 << n) - 1 else b.op("and", pin, b.const(n, mask_value))
    )
    updates: list[RegUpdate] = []
    wb: int
    if banks > 1:
        wb = mb.reg(f"evl_{si}_wb", bank_w, reset_value=0)
        updates.append(
            RegUpdate(f"evl_{si}_wb", advance(wb, banks, bank_w), enable=start)
        )
    else:
        wb = b.const(bank_w, 0)
    counts: list[int] = []
    for lane in range(2):
        n_l = (n - lane + 1) // 2
        index_w = event_list_index_width(n_l)
        cnt_w = event_list_count_width(n_l)
        done = mb.reg(f"evs_{si}_done{lane}", 1, reset_value=1)
        visited = mb.reg(f"evs_{si}_visited{lane}", n_l, reset_value=0)
        count = mb.reg(f"evs_{si}_count{lane}", cnt_w, reset_value=0)
        counts.append(count)
        active = b.op("not", done)
        lane_bits = _concat_lsb0(
            b, [_select(b, fired, c, c, n) for c in range(lane, n, 2)]
        )
        eligible = b.op("and", lane_bits, b.op("not", visited))
        found, col = _event_priority_find(b, eligible, n_l)
        we = b.op("and", active, found)
        if deep:
            onehot = _lowest_set_onehot(b, eligible, n_l)
        else:
            onehot = b.op(
                "shl", _extend(b, b.const(1, 1), 1, n_l, signed=False),
                _extend(b, col, index_w, n_l, signed=False),
            ) if n_l > 1 else b.const(n_l, 1)
        updates += [
            RegUpdate(
                f"evs_{si}_done{lane}", b.op("not", start),
                enable=b.op("or", start, b.op("and", active, b.op("not", found))),
            ),
            RegUpdate(
                f"evs_{si}_visited{lane}",
                b.op("mux", start, b.const(n_l, 0), b.op("or", visited, onehot)),
                enable=b.op("or", start, we),
            ),
            RegUpdate(
                f"evs_{si}_count{lane}",
                b.op(
                    "mux", start, b.const(cnt_w, 0),
                    b.op("add", count, b.const(cnt_w, 1)),
                ),
                enable=b.op("or", start, we),
            ),
        ]
        waddr = _concat_lsb0(
            b, [_extend(b, count, cnt_w, index_w, signed=False), wb]
        )
        fin = done
        if deep:
            we, waddr, col, count, fin = _register_search_append(
                mb, f"evs_{si}_{lane}", start, we, waddr, index_w + bank_w, col,
                index_w, count, cnt_w, done,
            )
        signals[f"evw_{si}_p{lane}_we"] = we
        signals[f"evw_{si}_p{lane}_addr"] = waddr
        signals[f"evw_{si}_p{lane}_din"] = col
        signals[f"evr_{si}_s0_p{lane}_cnt"] = count
        signals[f"evr_{si}_s0_fin{lane}"] = fin
    signals[f"evr_{si}_s0_bank"] = wb
    prev_bank = wb
    prev_counts = counts
    for j in range(1, src.max_slot + 1):
        bank_j = mb.reg(f"evl_{si}_b{j}", bank_w, reset_value=(banks - j) % banks)
        updates.append(RegUpdate(f"evl_{si}_b{j}", prev_bank, enable=start))
        signals[f"evr_{si}_s{j}_bank"] = bank_j
        prev_bank = bank_j
        next_counts = []
        for lane in range(2):
            cnt_w = event_list_count_width((n - lane + 1) // 2)
            count_j = mb.reg(f"evl_{si}_n{j}_p{lane}", cnt_w, reset_value=0)
            updates.append(
                RegUpdate(f"evl_{si}_n{j}_p{lane}", prev_counts[lane], enable=start)
            )
            signals[f"evr_{si}_s{j}_p{lane}_cnt"] = count_j
            next_counts.append(count_j)
        prev_counts = next_counts
    mb.always_ff("clk", updates)


def _build_event_list_state(
    mb: ModuleBuilder,
    plan: VerilogPlan,
    event_lists: EventListPlan,
    cores_by_population: Mapping[str, Sequence[CorePlan]],
    core_modules: Mapping[str, Module],
    core_wire: Mapping[tuple[str, str], int],
    pop_commit: Mapping[str, int],
    in_ports: Mapping[str, int],
    step_start: Callable[[], int],
) -> None:
    """`net_top`'s side of the event lists (see `structure.event_list_plan`).

    Per list source: the bank ring (``evl_<s>_wb`` write bank, ``evl_<s>_b<j>`` the
    bank holding slot ``j``) and the counts (``evl_<s>_c<p>`` being written by
    producer ``p``, ``evl_<s>_n<j>_p<p>`` committed), all shifting on the history
    commit (population) or at the start of each step (input boundary). An input
    boundary also gets the shared search (``evs_<s>_*``) that appends its fired
    columns. Then every consumer core's list input ports are wired (``evw_*``: a
    producer's append port; ``evr_*``: a slot's bank, count and ``fin``)."""
    b = mb.exprs
    signals: dict[str, int] = {}

    def advance(reg: int, banks: int, bank_w: int) -> int:
        nxt = b.op("add", reg, b.const(bank_w, 1))
        if banks == 1 << bank_w:
            return nxt
        return b.op(
            "mux", b.op("eq", reg, b.const(bank_w, banks - 1)), b.const(bank_w, 0), nxt
        )

    for name, src in sorted(event_lists.sources.items()):
        si = _ident(name)
        bank_w = src.bank_w
        banks = src.banks
        updates: list[RegUpdate] = []
        if src.boundary and src.lanes > 1:
            _build_event_list_boundary_lanes(
                mb, src, si, in_ports[name], step_start(), signals, advance,
                deep=event_lists.deep,
            )
            continue
        if src.boundary:
            start = step_start()
            n = src.n
            index_w = event_list_index_width(n)
            cnt_w = event_list_count_width(n)
            done = mb.reg(f"evs_{si}_done", 1, reset_value=1)
            visited = mb.reg(f"evs_{si}_visited", n, reset_value=0)
            count = mb.reg(f"evs_{si}_count", cnt_w, reset_value=0)
            active = b.op("not", done)
            assert src.mask is not None
            mask_value = sum(1 << i for i, live in enumerate(src.mask) if live)
            pin = in_ports[name]
            fired = (
                pin if mask_value == (1 << n) - 1
                else b.op("and", pin, b.const(n, mask_value))
            )
            eligible = b.op("and", fired, b.op("not", visited))
            found, col = _event_priority_find(b, eligible, n)
            we = b.op("and", active, found)
            if event_lists.deep:
                onehot = _lowest_set_onehot(b, eligible, n)
            else:
                onehot = b.op(
                    "shl", _extend(b, b.const(1, 1), 1, n, signed=False),
                    _extend(b, col, index_w, n, signed=False),
                ) if n > 1 else b.const(n, 1)
            updates += [
                RegUpdate(
                    f"evs_{si}_done", b.op("not", start),
                    enable=b.op("or", start, b.op("and", active, b.op("not", found))),
                ),
                RegUpdate(
                    f"evs_{si}_visited",
                    b.op("mux", start, b.const(n, 0), b.op("or", visited, onehot)),
                    enable=b.op("or", start, we),
                ),
                RegUpdate(
                    f"evs_{si}_count",
                    b.op(
                        "mux", start, b.const(cnt_w, 0),
                        b.op("add", count, b.const(cnt_w, 1)),
                    ),
                    enable=b.op("or", start, we),
                ),
            ]
            if banks > 1:
                wb = mb.reg(f"evl_{si}_wb", bank_w, reset_value=0)
                updates.append(
                    RegUpdate(f"evl_{si}_wb", advance(wb, banks, bank_w), enable=start)
                )
            else:
                wb = b.const(bank_w, 0)
            waddr = _concat_lsb0(
                b, [_extend(b, count, cnt_w, index_w, signed=False), wb]
            )
            seen_count, fin = count, done
            if event_lists.deep:
                # `event_pipeline=deep`: the append (and the count/fin readers see)
                # land one cycle later; the committed slots still shift `count`.
                we, waddr, col, seen_count, fin = _register_search_append(
                    mb, f"evs_{si}", start, we, waddr, index_w + bank_w, col, index_w,
                    count, cnt_w, done,
                )
            signals[f"evw_{si}_p0_we"] = we
            signals[f"evw_{si}_p0_addr"] = waddr
            signals[f"evw_{si}_p0_din"] = col
            signals[f"evr_{si}_s0_bank"] = wb
            signals[f"evr_{si}_s0_p0_cnt"] = seen_count
            signals[f"evr_{si}_s0_fin"] = fin
            prev_bank, prev_count = wb, count
            for j in range(1, src.max_slot + 1):
                bank_j = mb.reg(
                    f"evl_{si}_b{j}", bank_w, reset_value=(banks - j) % banks
                )
                count_j = mb.reg(f"evl_{si}_n{j}_p0", cnt_w, reset_value=0)
                updates += [
                    RegUpdate(f"evl_{si}_b{j}", prev_bank, enable=start),
                    RegUpdate(f"evl_{si}_n{j}_p0", prev_count, enable=start),
                ]
                signals[f"evr_{si}_s{j}_bank"] = bank_j
                signals[f"evr_{si}_s{j}_p0_cnt"] = count_j
                prev_bank, prev_count = bank_j, count_j
            mb.always_ff("clk", updates)
            continue
        commit = pop_commit[name]
        wb = mb.reg(f"evl_{si}_wb", bank_w, reset_value=0)
        updates.append(
            RegUpdate(f"evl_{si}_wb", advance(wb, banks, bank_w), enable=commit)
        )
        prev_bank = wb
        for j in range(src.max_slot + 1):
            bank_j = mb.reg(
                f"evl_{si}_b{j}", bank_w, reset_value=(banks - 1 - j) % banks
            )
            updates.append(RegUpdate(f"evl_{si}_b{j}", prev_bank, enable=commit))
            signals[f"evr_{si}_s{j}_bank"] = bank_j
            prev_bank = bank_j
        for p, (core_id, _start, n_p, lane) in enumerate(src.lane_producers):
            index_w = event_list_index_width(n_p)
            cnt_w = event_list_count_width(n_p)
            we = core_wire[(core_id, "evl_we")]
            din = core_wire[(core_id, "evl_row")]
            if src.lanes > 1:
                # This list holds the producer's rows of one parity, as `row // 2`.
                row_bits = next(
                    ev_n for cid, _st, ev_n in src.producers if cid == core_id
                )
                row_w = event_list_index_width(row_bits)
                low = _select(b, din, 0, 0, row_w)
                we = b.op("and", we, low if lane else b.op("not", low))
                din = (
                    b.const(index_w, 0) if row_w <= 1
                    else _select(b, din, index_w, 1, row_w)
                )
            count = mb.reg(f"evl_{si}_c{p}", cnt_w, reset_value=0)
            updates.append(RegUpdate(
                f"evl_{si}_c{p}",
                b.op(
                    "mux", commit, b.const(cnt_w, 0),
                    b.op("add", count, b.const(cnt_w, 1)),
                ),
                enable=b.op("or", commit, we),
            ))
            signals[f"evw_{si}_p{p}_we"] = we
            signals[f"evw_{si}_p{p}_addr"] = _concat_lsb0(
                b, [_extend(b, count, cnt_w, index_w, signed=False), wb]
            )
            signals[f"evw_{si}_p{p}_din"] = din
            prev_count = count
            for j in range(src.max_slot + 1):
                count_j = mb.reg(f"evl_{si}_n{j}_p{p}", cnt_w, reset_value=0)
                updates.append(
                    RegUpdate(f"evl_{si}_n{j}_p{p}", prev_count, enable=commit)
                )
                signals[f"evr_{si}_s{j}_p{p}_cnt"] = count_j
                prev_count = count_j
        mb.always_ff("clk", updates)

    for cores in cores_by_population.values():
        for core in cores:
            for port in core_modules[core.id].ports:
                if port.name.startswith(("evw_", "evr_")):
                    mb.assign(f"{_ident(core.id)}_{port.name}", signals[port.name])
    _ = plan


def input_word_count(width: int, word: int) -> int:
    """Words of a `width`-bit flat input loaded through a `word`-bit write port."""
    return max(-(-width // word), 1)


def _build_input_word_port(mb: ModuleBuilder, name: str, width: int, word: int) -> int:
    """``input_word=W``: one "parallel" input boundary's host interface as a W-bit
    word write port instead of the flat ``in_<name>`` pin.

    Ports are ``in_wr_<name>`` (1 bit), ``in_waddr_<name>`` (word index) and
    ``in_wdata_<name>`` (W bits). Word ``k`` carries bits ``[k*W, k*W + W)`` of the
    flat vector (the ``in_<name>`` packing); the last word only its low
    ``width - k*W`` bits. A write lands in a shadow register (``in_sh<k>_<name>``) on
    the edge it is presented; the live register (``in_live_<name>``, read in place of
    the pin) loads the whole shadow on step accept (``step_valid & step_ready``). The
    host can load step t+1 while step t computes; a write on the accept edge belongs
    to the next step, and an unwritten word keeps its value. Returns the live
    register."""
    b = mb.exprs
    words = input_word_count(width, word)
    addr_w = _uwidth(words - 1)
    wr = mb.port(f"in_wr_{name}", 1, "input")
    waddr = mb.port(f"in_waddr_{name}", addr_w, "input")
    wdata = mb.port(f"in_wdata_{name}", word, "input")
    shadows: list[int] = []
    updates: list[RegUpdate] = []
    for k in range(words):
        wk = min(word, width - k * word)
        shadows.append(mb.reg(f"in_sh{k}_{name}", wk, reset_value=0))
        hit = (
            b.op("and", wr, b.op("eq", waddr, b.const(addr_w, k))) if words > 1 else wr
        )
        data = wdata if wk == word else _select(b, wdata, wk - 1, 0, word)
        updates.append(RegUpdate(f"in_sh{k}_{name}", data, enable=hit))
    live = mb.reg(f"in_live_{name}", width, reset_value=0)
    accept = b.op("and", b.ref("step_ready"), b.ref("step_valid"))
    updates.append(
        RegUpdate(f"in_live_{name}", _concat_lsb0(b, shadows), enable=accept)
    )
    mb.always_ff("clk", updates)
    return live


def _build_top_module(
    plan: VerilogPlan,
    referenced: Mapping[str, int],
    hist_widths: Mapping[str, int],
    hist_signed: Mapping[str, bool],
    event_frac_bits: Mapping[str, int],
    pop_modules: Mapping[str, Module],
    core_modules: Mapping[str, Module],
    pool_modules: Mapping[str, Module],
    history_realization: Mapping[str, str] = _NO_HISTORY_REALIZATION,
    bank_col_hull: Mapping[tuple[str, str], tuple[int, int]] = _EMPTY_BANK_COL_HULL,
    event_lists: EventListPlan | None = None,
) -> Module:
    mb = ModuleBuilder("net_top")
    b = mb.exprs
    mb.port("clk", 1, "input")
    mb.port("rst", 1, "input")
    mb.port("step_valid", 1, "input")
    mb.port("step_ready", 1, "output")
    mb.port("out_valid", 1, "output")
    # Every history read is remapped by its slot offset and sized to its physical
    # depth (`structure.overlap_reads`). Empty for a serial plan.
    overlap = plan.overlap
    ov_reads = overlap_reads(plan) if overlap else {}
    # A serial memory-realized read issued before its source commits this step.
    serial_offsets = serial_bank_offsets(plan)
    phys = overlap_physical_depths(plan) if overlap else {}

    by_population = plan.by_population()
    for neurons in by_population.values():
        neurons.sort(key=lambda n: n.index)
    cores_by_population = plan.cores_by_population()
    for cores in cores_by_population.values():
        cores.sort(key=lambda c: c.start)
    counts = source_n(plan)

    length = max(plan.depth, 1)
    mb.wire("level_enable", length)
    # Declared now and assigned once every core is built: `net_seq` needs the name
    # for its instance, and the cores need `level_enable` from `net_seq`.
    mb.wire("cores_ready", 1)
    boundary_cycles = boundary_drain_cycles(plan)
    seq_conns = [
        ("clk", "clk"),
        ("rst", "rst"),
        ("step_valid", "step_valid"),
        ("cores_ready", "cores_ready"),
        ("step_ready", "step_ready"),
        ("out_valid", "out_valid"),
        ("level_enable", "level_enable"),
    ]
    boundary_enable: int | None = None
    if boundary_cycles > 0:
        mb.wire("boundary_enable", 1)
        seq_conns.append(("boundary_enable", "boundary_enable"))
        boundary_enable = b.ref("boundary_enable")
    # Forward-declared for `net_seq`, like `level_enable`; the per-level AND is
    # assigned once every core is instantiated.
    has_event_driven = any(
        any(p.name == "event_done" for p in module.ports)
        for module in core_modules.values()
    )
    if has_event_driven:
        mb.wire("event_done_bus", length)
        seq_conns.append(("event_done", "event_done_bus"))
    mb.instance("net_seq", "u_seq", [], seq_conns)
    level_enable = b.ref("level_enable")
    level0 = _select(b, level_enable, 0, 0, length)

    input_boundaries = [bd for bd in plan.boundaries if bd.kind == "input"]
    output_boundaries = [bd for bd in plan.boundaries if bd.kind == "output"]

    # A "memory"-realized input boundary gets a write port pair (below) instead of
    # the flat `in_<boundary>` pin and the `bhist` chain. A "parallel" boundary
    # (always in spatial mode) keeps the pin.
    memory_input_boundaries = {
        boundary.name for boundary in input_boundaries
        if history_realization.get(boundary.name) == "memory"
    }

    if plan.input_word:
        # Double-buffered word input (`input_word=W`): `in_ports` names the live
        # register instead of a pin.
        in_ports: dict[str, int] = {
            boundary.name: _build_input_word_port(
                mb, _ident(boundary.name),
                boundary.n * hist_widths[boundary.name], plan.input_word,
            )
            for boundary in input_boundaries
            if boundary.name not in memory_input_boundaries
        }
    else:
        in_ports = {
            boundary.name: mb.port(
                f"in_{_ident(boundary.name)}",
                boundary.n * hist_widths[boundary.name],
                "input",
            )
            for boundary in input_boundaries
            if boundary.name not in memory_input_boundaries
        }

    # Boundary delay registers for depth >= 1 (depth 0 is the raw pin). A
    # "memory"-realized boundary skips this: its ring buffer serves delayed reads
    # through `_resolve_bank_source`.
    #
    # Gating: spatial mode uses `level0`, since level 0 lasts one cycle. In cores
    # mode level 0 can span many cycles, and gating on `level0` would re-latch the
    # current input every cycle, so a level-0 core would read this timestep's value
    # as a delayed one. Cores mode uses `commit0`, which fires once, one cycle after
    # level 0 falls. Spatial mode cannot use `commit0`: with no drain cycle, a
    # network whose only level is level 0 raises `out_valid` on the edge `level0`
    # falls, before `commit0` lands.
    commit0: int | None = None
    level0_prev_ref: int | None = None

    def _ensure_level0_prev() -> int:
        # Built lazily and shared by `_ensure_commit0` (falling edge) and
        # `_ensure_boundary_write_commit` (step start).
        nonlocal level0_prev_ref
        if level0_prev_ref is None:
            level0_prev_ref = mb.reg("level0_prev", 1, reset_value=0)
            mb.always_ff("clk", [RegUpdate("level0_prev", level0)])
        return level0_prev_ref

    def _ensure_commit0() -> int:
        # Built lazily, only when some "parallel" boundary is delayed.
        nonlocal commit0
        if commit0 is None:
            commit0 = b.op("and", _ensure_level0_prev(), b.op("not", level0))
        return commit0

    def _ensure_boundary_write_commit() -> int:
        # A "memory"-realized boundary's slot must advance before level 0 starts,
        # not on level 0's falling edge like `commit0`. The host writes the step's
        # data before raising `step_valid`, so it is already in the bank when
        # compute begins, while `_resolve_bank_source` treats `slot` as the next slot
        # to write and `slot - 1` as the latest committed one.
        #
        # The trigger is `step_ready & step_valid`, the same condition on which
        # `net_seq` moves from idle to level 0, so the new slot is visible in
        # level 0's first cycle. A core with an output-first pre-pass reads the
        # boundary in that first cycle, which a level-0 rising-edge trigger misses by
        # one cycle. `step_ready` is `idle & cores_ready`, and a host only raises
        # `step_valid` after `step_ready`, so this equals `idle & step_valid`;
        # `level_enable` cannot stand in for `idle` because it is also all-zero
        # during the phantom drain and boundary phases.
        return b.op("and", b.ref("step_ready"), b.ref("step_valid"))

    boundary_delay: dict[str, list[int]] = {}
    # Serial only: delayed "parallel" boundary reads made after level 0
    # (`structure.parallel_boundary_late_depths`).
    late_reads = {
        name: d for name, d in parallel_boundary_late_depths(plan).items()
        if name not in memory_input_boundaries
    }
    for boundary in input_boundaries:
        if boundary.name in memory_input_boundaries:
            continue
        depth = referenced.get(boundary.name, -1)
        if overlap and depth >= 0:
            depth = phys.get(boundary.name, 0)
        if depth < 1:
            continue
        if boundary.name in late_reads:
            # A reader after level 0 finds delay `k` in `bhist{k+1}` (the chain shifts
            # at the end of level 0): one more register when its deepest read needs it.
            depth = max(depth, late_reads[boundary.name] + 1)
        gate = _ensure_commit0() if plan.cores else level0
        n, w = boundary.n, hist_widths[boundary.name]
        regs = [
            mb.reg(f"bhist{k}_{_ident(boundary.name)}", n * w, reset_value=0)
            for k in range(1, depth + 1)
        ]
        updates = [
            RegUpdate(
                f"bhist1_{_ident(boundary.name)}",
                in_ports[boundary.name],
                enable=gate,
            )
        ]
        updates += [
            RegUpdate(f"bhist{k}_{_ident(boundary.name)}", regs[k - 2], enable=gate)
            for k in range(2, depth + 1)
        ]
        mb.always_ff("clk", updates)
        boundary_delay[boundary.name] = regs

    # Population instances: clk/rst/enable, and one local wire per remaining port
    # (hist taps, cross-population inputs, probes).
    pop_wire: dict[tuple[str, str], int] = {}
    # Declared here because the boundary write-port loop below fills it before any
    # core or pool instance exists.
    memory_sources: dict[str, _MemorySource] = {}
    # Memory populations a promoted pool reads: the pool's first read lands in the
    # source's commit cycle, so they get `_MemorySource.read_slot`.
    pool_sources = pool_read_sources(plan)

    # A "memory"-realized input boundary's write port: one producer (the host),
    # fanned out to every reader replica through `_resolve_bank_source`.
    # `pop_wire[(f"host_{...}", ...)]` stands in for a producer instance's
    # `commit_row`/`commit_value`/`commit_we` ports. `ring_depth = depth + 2`, as for
    # a population, so delayed boundary reads are served by the bank.
    for boundary in input_boundaries:
        if boundary.name not in memory_input_boundaries:
            continue
        n, w = boundary.n, hist_widths[boundary.name]
        local_w = _uwidth(max(n - 1, 0))
        producer_id = f"host_{_ident(boundary.name)}"
        we = mb.port(f"in_we_{_ident(boundary.name)}", 1, "input")
        addr = mb.port(f"in_addr_{_ident(boundary.name)}", local_w, "input")
        data = mb.port(f"in_data_{_ident(boundary.name)}", w, "input")
        if boundary.name not in referenced:
            # The host interface exists regardless, but an unreferenced boundary
            # gets no ring buffer, slot or commit edge.
            continue
        pop_wire[(producer_id, "commit_row")] = addr
        pop_wire[(producer_id, "commit_value")] = data
        pop_wire[(producer_id, "commit_we")] = we
        depth = referenced[boundary.name]
        if overlap:
            depth = phys.get(boundary.name, 0)
        ring_depth = depth + 2
        slot_width = _uwidth(ring_depth - 1)
        gate = _ensure_boundary_write_commit()
        slot = mb.reg(f"{_ident(boundary.name)}_slot", slot_width, reset_value=0)
        next_slot = b.op(
            "mux", b.op("eq", slot, b.const(slot_width, ring_depth - 1)),
            b.const(slot_width, 0), b.op("add", slot, b.const(slot_width, 1)),
        )
        mb.always_ff(
            "clk",
            [RegUpdate(f"{_ident(boundary.name)}_slot", next_slot, enable=gate)],
        )
        memory_sources[boundary.name] = _MemorySource(
            slot, slot_width, ring_depth, ((producer_id, 0, n),),
        )

    for pid, neurons in sorted(by_population.items()):
        module = pop_modules[pid]
        enable_wire = f"{_ident(pid)}_enable"
        mb.wire(enable_wire, 1)
        mb.assign(
            enable_wire,
            _select(b, level_enable, neurons[0].level, neurons[0].level, length),
        )
        conns = [("clk", "clk"), ("rst", "rst"), ("enable", enable_wire)]
        for port in module.ports:
            if port.name in ("clk", "rst", "enable"):
                continue
            wire_name = f"{_ident(pid)}_{port.name}"
            pop_wire[(pid, port.name)] = mb.wire(wire_name, port.width)
            conns.append((port.name, wire_name))
        mb.instance(module.name, f"u_{_ident(pid)}", [], conns)

    # Pool instances, wired like populations into the same `pop_wire` (the bus loop
    # below reads it by id). A pool shares its consumer's level.
    for pool in sorted(plan.pools, key=lambda p: p.id):
        module = pool_modules[pool.id]
        enable_wire = f"{_ident(pool.id)}_enable"
        mb.wire(enable_wire, 1)
        mb.assign(
            enable_wire, _select(b, level_enable, pool.level, pool.level, length)
        )
        conns = [("clk", "clk"), ("rst", "rst"), ("enable", enable_wire)]
        for port in module.ports:
            if port.name in ("clk", "rst", "enable"):
                continue
            wire_name = f"{_ident(pool.id)}_{port.name}"
            pop_wire[(pool.id, port.name)] = mb.wire(wire_name, port.width)
            conns.append((port.name, wire_name))
        mb.instance(module.name, f"u_{_ident(pool.id)}", [], conns)

    # Cores-mode pool history. It commits on the rising edge of `pool_ready` (the
    # AND of the pool's chunks' `done`), not on the falling edge of the shared
    # level's `enable`: a same-level consumer starts its gather as soon as the pool
    # finishes, long before the level ends (`structure.level_cycles`). `prev_ready`,
    # the edge detector's delayed copy, is that consumer's `pool_done` gate; it is
    # already one cycle later, which matches the commit's write latency. Spatial
    # pools (`weight_memory is None`) are skipped: their instance exposes `hist{k}`
    # directly.
    pool_hist_regs: dict[str, list[int]] = {}
    # `memory_sources` was declared above and already holds boundary entries.
    pool_done_by_level: dict[int, int] = {}
    for pool_id, chunks in plan.pools_by_pool().items():
        if chunks[0].weight_memory is None:
            continue
        ready = b.const(1, 1)
        for chunk in chunks:
            ready = b.op("and", ready, pop_wire[(chunk.id, "done")])
        prev_ready = mb.reg(f"{_ident(pool_id)}_ready_prev", 1, reset_value=0)
        mb.always_ff("clk", [RegUpdate(f"{_ident(pool_id)}_ready_prev", ready)])
        level = chunks[0].level
        existing = pool_done_by_level.get(level)
        pool_done_by_level[level] = (
            prev_ready if existing is None else b.op("and", existing, prev_ready)
        )
        if pool_id not in referenced:
            continue
        depth = referenced[pool_id]
        w = hist_widths[pool_id]
        n = counts[pool_id]
        commit = b.op("and", b.op("not", prev_ready), ready)
        # A "memory"-realized pool has no `core_output` and no `hist` registers:
        # its chunks' `commit_*` ports feed a ring buffer whose `slot` advances on
        # `commit`, read through `_resolve_bank_source`.
        if history_realization.get(pool_id, "shift-register") == "memory":
            ring_depth = depth + 2
            slot_width = _uwidth(ring_depth - 1)
            slot = mb.reg(f"{_ident(pool_id)}_slot", slot_width, reset_value=0)
            next_slot = b.op(
                "mux", b.op("eq", slot, b.const(slot_width, ring_depth - 1)),
                b.const(slot_width, 0), b.op("add", slot, b.const(slot_width, 1)),
            )
            mb.always_ff(
                "clk",
                [RegUpdate(f"{_ident(pool_id)}_slot", next_slot, enable=commit)],
            )
            producers = tuple(
                (chunk.id, chunk.start, chunk.n)
                for chunk in sorted(chunks, key=lambda c: c.start)
            )
            memory_sources[pool_id] = _MemorySource(
                slot, slot_width, ring_depth, producers,
            )
            continue
        bus0 = _concat_lsb0(
            b, [pop_wire[(chunk.id, "core_output")] for chunk in chunks]
        )
        regs = [mb.reg(f"hist0_{_ident(pool_id)}", w * n, reset_value=0)]
        updates = [RegUpdate(f"hist0_{_ident(pool_id)}", bus0, enable=commit)]
        for k in range(1, depth + 1):
            regs.append(mb.reg(f"hist{k}_{_ident(pool_id)}", w * n, reset_value=0))
            updates.append(
                RegUpdate(f"hist{k}_{_ident(pool_id)}", regs[k - 1], enable=commit)
            )
        mb.always_ff("clk", updates)
        pool_hist_regs[pool_id] = regs

    # Core instances: several cores can serve one population and share its `enable`
    # (the level is sized for the slowest, `structure.level_cycles`). `net_top`
    # builds the population-wide history from the cores' `core_output` ports in
    # `core.start` order, committed once per timestep on the falling edge of
    # `enable`, when every core's `out_i` registers hold their final values.
    core_wire: dict[tuple[str, str], int] = {}
    core_ready: list[int] = []
    core_hist_regs: dict[str, list[int]] = {}
    #: Output-first populations (with an output-only pre-pass). Their history
    #: commits once per step at the end of the phase like every other population;
    #: their undelayed self-read takes the live `core_output` bus instead (or, when
    #: memory-realized, the slot the pre-pass is writing,
    #: `structure.serial_bank_offsets`).
    early_commit_populations: set[str] = set()
    #: An output-first population's `core_output` bus, read live by its undelayed
    #: self-read; it holds this step's output from the end of the pre-pass, while
    #: `hist0` only takes it at the end of the phase.
    ov_live0: dict[str, int] = {}
    event_done_by_level: dict[int, list[int]] = {}
    #: Each referenced population's history-commit strobe (its lists rotate on it).
    pop_commit: dict[str, int] = {}
    for pid, cores in sorted(cores_by_population.items()):
        enable_wire = f"{_ident(pid)}_enable"
        mb.wire(enable_wire, 1)
        mb.assign(
            enable_wire,
            _select(b, level_enable, cores[0].level, cores[0].level, length),
        )
        for core in cores:
            module = core_modules[core.id]
            conns = [("clk", "clk"), ("rst", "rst"), ("enable", enable_wire)]
            for port in module.ports:
                if port.name in ("clk", "rst", "enable"):
                    continue
                wire_name = f"{_ident(core.id)}_{port.name}"
                core_wire[(core.id, port.name)] = mb.wire(wire_name, port.width)
                conns.append((port.name, wire_name))
            mb.instance(module.name, f"u_{_ident(core.id)}", [], conns)
            core_ready.append(core_wire[(core.id, "ready")])
            if (core.id, "event_done") in core_wire:
                event_done_by_level.setdefault(core.level, []).append(
                    core_wire[(core.id, "event_done")]
                )
            if (core.id, "pool_done") in core_wire:
                # The generic loop above only declares the wire for an input
                # port; `pool_done_by_level` was built above.
                mb.assign(
                    f"{_ident(core.id)}_pool_done", pool_done_by_level[core.level]
                )

        # The population's output-only pre-pass handshake. Every core of the
        # population must agree on needing it (they share one AST). `ready` ANDs
        # the cores' `output_ready`; `prev_ready`, registered one cycle, is fed back
        # as `output_ready_in`, which gates each core's `gather_active` (and a
        # self-reading event engine's `start_gate`).
        output_ready_cores = [
            core for core in cores if (core.id, "output_ready") in core_wire
        ]
        if output_ready_cores and len(output_ready_cores) != len(cores):
            raise NircastError(  # pragma: no cover - defensive: every core of one
                # population shares one AST, so they agree on the split
                "internal",
                f"population {pid!r} has cores that disagree on whether they need "
                f"the output-only pre-pass split — every core sharing one "
                f"population's `ast`/wiring should agree",
            )
        if output_ready_cores:
            early_commit_populations.add(pid)
            ready = b.const(1, 1)
            for core in output_ready_cores:
                ready = b.op("and", ready, core_wire[(core.id, "output_ready")])
            prev_ready = mb.reg(f"{_ident(pid)}_output_ready_prev", 1, reset_value=0)
            mb.always_ff("clk", [RegUpdate(f"{_ident(pid)}_output_ready_prev", ready)])
            # The history commits only at the end of the phase, so no reader sees it
            # shift mid-phase; the undelayed self-read uses the live `core_output`
            # bus (or the slot being written) instead.
            for core in output_ready_cores:
                mb.assign(f"{_ident(core.id)}_output_ready_in", prev_ready)

        if pid in referenced:
            depth = referenced[pid]
            if overlap:
                depth = phys.get(pid, 0)
            w = hist_widths[pid]
            n = counts[pid]
            enable_id = b.ref(enable_wire)
            prev_enable = mb.reg(f"{_ident(pid)}_enable_prev", 1, reset_value=0)
            mb.always_ff("clk", [RegUpdate(f"{_ident(pid)}_enable_prev", enable_id)])
            commit = b.op("and", prev_enable, b.op("not", enable_id))
            pop_commit[pid] = commit
            # A "memory"-realized population has no `core_output` or `hist`
            # registers: its cores' `commit_*` ports feed a ring buffer whose `slot`
            # advances on `commit`, read through `_resolve_bank_source`.
            if history_realization.get(pid, "shift-register") == "memory":
                ring_depth = depth + 2
                slot_width = _uwidth(ring_depth - 1)
                slot = mb.reg(f"{_ident(pid)}_slot", slot_width, reset_value=0)
                next_slot = b.op(
                    "mux", b.op("eq", slot, b.const(slot_width, ring_depth - 1)),
                    b.const(slot_width, 0),
                    b.op("add", slot, b.const(slot_width, 1)),
                )
                mb.always_ff(
                    "clk", [RegUpdate(f"{_ident(pid)}_slot", next_slot, enable=commit)],
                )
                producers = tuple(
                    (core.id, core.start, core.n)
                    for core in sorted(cores, key=lambda c: c.start)
                )
                memory_sources[pid] = _MemorySource(
                    slot, slot_width, ring_depth, producers,
                    pow2_stride=cores[0].is_event,
                    index_is_column=cores[0].is_event and referenced[pid] == 0,
                    read_slot=(
                        b.op("mux", commit, next_slot, slot)
                        if cores[0].is_event or pid in pool_sources else None
                    ),
                )
            else:
                bus0 = _concat_lsb0(
                    b, [core_wire[(core.id, "core_output")] for core in cores]
                )
                regs = [mb.reg(f"hist0_{_ident(pid)}", w * n, reset_value=0)]
                updates = [RegUpdate(f"hist0_{_ident(pid)}", bus0, enable=commit)]
                for k in range(1, depth + 1):
                    regs.append(
                        mb.reg(f"hist{k}_{_ident(pid)}", w * n, reset_value=0)
                    )
                    updates.append(
                        RegUpdate(f"hist{k}_{_ident(pid)}", regs[k - 1], enable=commit)
                    )
                mb.always_ff("clk", updates)
                core_hist_regs[pid] = regs
                if overlap or pid in early_commit_populations:
                    ov_live0[pid] = bus0

    if has_event_driven:
        # One bit per real level: the AND of every core's `event_done` there (all
        # cores of a level must be done; a level holding an event block makes every
        # core export the port, `export_done`), 0 for a level with none.
        bits = []
        for level in range(length):
            cores_here = event_done_by_level.get(level, [])
            expr = b.const(1, 1)
            for c in cores_here:
                expr = b.op("and", expr, c)
            bits.append(expr if cores_here else b.const(1, 0))
        mb.assign("event_done_bus", _concat_lsb0(b, bits))

    cores_ready_expr = b.const(1, 1)
    for r in core_ready:
        cores_ready_expr = b.op("and", cores_ready_expr, r)
    mb.assign("cores_ready", cores_ready_expr)

    # One (depth+1)*n*width bus per referenced source, for consumers at a later
    # level than the source: the source has already committed this timestep, so
    # `hist[depth]` is correct.
    full_bus: dict[str, int] = {}
    # A shifted bus for consumers at the source's level or earlier: they compute
    # before the source commits this timestep, so they need `hist[depth - 1]`.
    # Position 0 is never read (levelization forbids such a depth-0 dependency) and
    # holds a placeholder.
    shifted_bus: dict[str, int] = {}
    pop_level = {pid: neurons[0].level for pid, neurons in by_population.items()}
    pop_level.update(
        {pid: cores[0].level for pid, cores in cores_by_population.items()}
    )
    # `pop_level` holds pools under both `pool.population` (the bus key) and each
    # `pool.id` (the instance), since the wiring loops below use both.
    pop_level.update({pool.id: pool.level for pool in plan.pools})
    pop_level.update({pool.population: pool.level for pool in plan.pools})
    for pid in by_population:
        if pid not in referenced:
            continue
        depth = referenced[pid]
        pieces = [pop_wire[(pid, _hist_port(k))] for k in range(depth + 1)]
        full_bus[pid] = _concat_lsb0(b, pieces)
        shifted_pieces = [pop_wire[(pid, _hist_port(0))], *pieces[:depth]]
        shifted_bus[pid] = _concat_lsb0(b, shifted_pieces)
    # Spatial pools are wired like populations (same `hist{k}` ports); cores-mode
    # pools use `pool_hist_regs` below. A consumer at the pool's own level would
    # read the registered `hist{k}` one cycle late, so `live_bus` repeats the pool's
    # combinational `live0` at every depth position for such a consumer (see
    # `_build_pool_module`).
    live_bus: dict[str, int] = {}
    for pool_id, chunks in plan.pools_by_pool().items():
        if chunks[0].weight_memory is not None or pool_id not in referenced:
            continue
        depth = referenced[pool_id]
        pieces = [pop_wire[(pool_id, _hist_port(k))] for k in range(depth + 1)]
        full_bus[pool_id] = _concat_lsb0(b, pieces)
        shifted_pieces = [pop_wire[(pool_id, _hist_port(0))], *pieces[:depth]]
        shifted_bus[pool_id] = _concat_lsb0(b, shifted_pieces)
        live_bus[pool_id] = _concat_lsb0(
            b, [pop_wire[(pool_id, "live0")]] * (depth + 1)
        )
    for pid, regs in core_hist_regs.items():
        depth = referenced[pid]
        full_bus[pid] = _concat_lsb0(b, regs)
        shifted_bus[pid] = _concat_lsb0(b, [regs[0], *regs[:depth]])
    # Cores-mode pools, like `core_hist_regs` above.
    for pool_id, regs in pool_hist_regs.items():
        depth = referenced[pool_id]
        full_bus[pool_id] = _concat_lsb0(b, regs)
        shifted_bus[pool_id] = _concat_lsb0(b, [regs[0], *regs[:depth]])
    late_bus: dict[str, int] = {}
    for boundary in input_boundaries:
        if boundary.name not in referenced or boundary.name in memory_input_boundaries:
            # A "memory"-realized boundary has no `in_<boundary>` port anywhere,
            # so it needs no bus.
            continue
        depth = referenced[boundary.name]
        pieces = [in_ports[boundary.name]] + [
            boundary_delay[boundary.name][k - 1] for k in range(1, depth + 1)
        ]
        full_bus[boundary.name] = _concat_lsb0(b, pieces)
        if boundary.name in late_reads:
            # A delay-`k` read after level 0 is `bhist{k+1}`, clamped to the deepest
            # register (a slot past the reader's deepest live read only meets zeros).
            chain = boundary_delay[boundary.name]
            late_bus[boundary.name] = _concat_lsb0(
                b,
                [in_ports[boundary.name]]
                + [chain[min(k + 1, len(chain)) - 1] for k in range(1, depth + 1)],
            )

    # Overlap: every physical history slot of a shift-register population or a
    # "parallel" input boundary, and a per-reader bus over them. Slot `k` of a
    # reader's `in_<source>` port is physical slot `k + offset`
    # (`structure.overlap_reads`), clamped to the deepest one built. Slot -1 exists
    # only for a same-level read; its depth-0 slot is read only by an output-first
    # population's undelayed self-read, which takes the live `core_output` bus.
    # Pools keep the serial wiring (`structure.check_overlap` allows only their
    # undelayed same-level reader).
    ov_pieces: dict[str, list[int]] = {}
    out_offset: dict[str, int] = {}
    if overlap:
        ov_pieces.update(core_hist_regs)
        for boundary in input_boundaries:
            if boundary.name in referenced and boundary.name not in memory_input_boundaries:
                ov_pieces[boundary.name] = [
                    in_ports[boundary.name], *boundary_delay.get(boundary.name, [])
                ]
        output_names = {bd.name for bd in output_boundaries}
        for (reader, source), (offset, _lo, _hi) in ov_reads.items():
            if reader in output_names:
                out_offset[source] = offset

    def _ov_bus(source: str, offset: int, live: int | None = None) -> int:
        src = ov_pieces[source]
        top = len(src) - 1
        pieces = []
        for k in range(referenced[source] + 1):
            j = k + offset
            if j < 0:
                pieces.append(live if live is not None else src[0])
            else:
                pieces.append(src[min(j, top)])
        return _concat_lsb0(b, pieces)

    for pid in by_population:
        module = pop_modules[pid]
        for port in module.ports:
            if not port.name.startswith("in_"):
                continue
            source = next(s for s in full_bus if _ident(s) == port.name[len("in_") :])
            if source in live_bus and pop_level.get(source) == pop_level[pid]:
                bus = live_bus[source]
            else:
                use_shifted = (
                    source in pop_level and pop_level[source] >= pop_level[pid]
                )
                bus = shifted_bus[source] if use_shifted else full_bus[source]
            if source in late_bus and pop_level[pid] >= 1:
                bus = late_bus[source]
            mb.assign(f"{_ident(pid)}_{port.name}", bus)

    # A pool module's `in_<source>` ports are wired like a population's.
    for pool in plan.pools:
        module = pool_modules[pool.id]
        for port in module.ports:
            if not port.name.startswith("in_"):
                continue
            source = next(s for s in full_bus if _ident(s) == port.name[len("in_") :])
            use_shifted = (
                source in pop_level and pop_level[source] >= pop_level[pool.id]
            )
            bus = shifted_bus[source] if use_shifted else full_bus[source]
            if source in late_bus and pool.level >= 1:
                bus = late_bus[source]
            if overlap and source in ov_pieces:
                bus = _ov_bus(source, ov_reads[(pool.id, source)][0])
            mb.assign(f"{_ident(pool.id)}_{port.name}", bus)

    for pid, cores in cores_by_population.items():
        for core in cores:
            module = core_modules[core.id]
            for port in module.ports:
                if not port.name.startswith("in_"):
                    continue
                source = next(
                    s for s in full_bus if _ident(s) == port.name[len("in_") :]
                )
                # `shifted_bus` assumes the source has not committed this timestep
                # (every history commits at the end of its phase). An output-first
                # population's self-read takes the live `core_output` bus at depth 0
                # (its pre-pass has computed this step's output) and the shifted
                # registers for depth >= 1.
                use_shifted = (
                    source in pop_level
                    and pop_level[source] >= pop_level[pid]
                )
                bus = shifted_bus[source] if use_shifted else full_bus[source]
                if (
                    not overlap and source == pid and pid in early_commit_populations
                    and source in core_hist_regs
                ):
                    regs = core_hist_regs[source]
                    bus = _concat_lsb0(
                        b, [ov_live0[source], *regs[: referenced[source]]]
                    )
                if source in late_bus and core.level >= 1:
                    bus = late_bus[source]
                if overlap and source in ov_pieces:
                    bus = _ov_bus(
                        source, ov_reads[(pid, source)][0],
                        ov_live0.get(source) if source == pid else None,
                    )
                mb.assign(f"{_ident(core.id)}_{port.name}", bus)

    if event_lists is not None and event_lists.sources:
        _build_event_list_state(
            mb, plan, event_lists, cores_by_population, core_modules, core_wire,
            pop_commit, in_ports, _ensure_boundary_write_commit,
        )

    # A "memory"-realized source's reader ports (`_read_source`'s
    # `bank_<source>_<tag>_addr`/`_data`) are matched here. The source is found by
    # which known `memory_sources` ident prefixes the port name, longest first in
    # case one ident is a prefix of another. As with the `in_` loops, `_ident`
    # collisions are not checked.
    def _bank_source_for(middle: str) -> tuple[str, str]:
        candidates = sorted(
            (s for s in memory_sources if middle.startswith(f"{_ident(s)}_")),
            key=len, reverse=True,
        )
        if not candidates:  # pragma: no cover - defensive: built from the same
            # `history_realization` every `_read_source` call consulted
            raise NircastError(
                "internal",
                f"bank port {middle!r} does not name any known memory-"
                f"realization source",
            )
        source = candidates[0]
        return source, middle[len(_ident(source)) + 1 :]

    # Producers and readers of a banked source can be cores (`core_wire`) or
    # spatial populations and pools (`pop_wire`); both use `(id, port_name)` keys and
    # their ids never collide, so one merged lookup serves every banked read.
    any_wire: dict[tuple[str, str], int] = {**pop_wire, **core_wire}

    def _wire_bank_reads(
        reader_id: str, module: Module, reader_key: str | None = None,
    ) -> None:
        for port in module.ports:
            if not (port.name.startswith("bank_") and port.name.endswith("_addr")):
                continue
            middle = port.name[len("bank_") : -len("_addr")]
            source, tag = _bank_source_for(middle)
            info = memory_sources[source]
            addr = any_wire[(reader_id, port.name)]
            value = _resolve_bank_source(
                mb, source, addr, port.width, info.producers, any_wire,
                info.slot, info.slot_width, info.ring_depth, counts[source],
                hist_widths[source], f"{_ident(reader_id)}_{tag}",
                col_hull=bank_col_hull.get((reader_id, port.name)),
                delay_offset=(
                    ov_reads[(reader_key, source)][0]
                    if overlap and reader_key is not None
                    else serial_offsets.get((reader_key, source), 0)
                ),
                pow2_stride=info.pow2_stride,
                index_is_column=info.index_is_column,
                read_slot=info.read_slot,
            )
            data_port = port.name[: -len("_addr")] + "_data"
            mb.assign(f"{_ident(reader_id)}_{data_port}", value)

    for _pid, cores in cores_by_population.items():
        for core in cores:
            _wire_bank_reads(core.id, core_modules[core.id], core.population)
    for pool in plan.pools:
        _wire_bank_reads(pool.id, pool_modules[pool.id], pool.id)

    def top_read_tap(source: str, depth: int, local: int) -> tuple[int, int, bool, int]:
        n = counts[source]
        w = hist_widths[source]
        idx = depth * n + local
        if history_realization.get(source, "shift-register") == "memory":
            # An output boundary's wired contribution uses a constant
            # `(depth, local)` tap, which `_resolve_bank_source` accepts like any
            # index expression.
            info = memory_sources[source]
            total_source_n = (referenced[source] + 1) * n
            index_width = _uwidth(max(total_source_n - 1, 0))
            index_c = b.const(index_width, idx)
            value = _resolve_bank_source(
                mb, source, index_c, index_width, info.producers, any_wire,
                info.slot, info.slot_width, info.ring_depth, n, w,
                f"bnd_wired_{_ident(source)}_{idx}",
                delay_offset=out_offset.get(source, 0),
                pow2_stride=info.pow2_stride,
                index_is_column=info.index_is_column,
                read_slot=info.read_slot,
            )
            return value, w, hist_signed[source], event_frac_bits.get(source, 0)
        total = (referenced[source] + 1) * n * w
        hi, lo = (idx + 1) * w - 1, idx * w
        return (
            _select(b, out_bus[source], hi, lo, total), w, hist_signed[source],
            event_frac_bits.get(source, 0),
        )

    # An output boundary reads after the phase-end commit and reports the last
    # level's step, so each source is read at its own `out_offset`.
    out_bus: dict[str, int] = dict(full_bus)
    out_bus.update(late_bus)  # an output boundary reads after every level
    if overlap:
        for source, offset in out_offset.items():
            if source in ov_pieces:
                out_bus[source] = _ov_bus(source, offset)

    for boundary in output_boundaries:
        assert boundary.fan_in is not None
        elements = [
            _build_fan_in(b, fi, counts, top_read_tap) for fi in boundary.fan_in
        ]
        # Add the boundary's matrix contribution (`_build_boundary_gather_engine`,
        # `None` without a `weight_memory`) to its wired contribution, one
        # `_add_grow` per row, as `_build_core_module` does for a port.
        captures = _build_boundary_gather_engine(
            mb, boundary, hist_widths, hist_signed, event_frac_bits, counts,
            referenced, out_bus,
            boundary_enable if boundary_enable is not None else b.const(1, 0),
            history_realization, memory_sources, any_wire,
            bank_delay_offset=out_offset if overlap else None,
        )
        if captures is not None:
            elements = [
                _add_grow(b, wired, matrix)
                for wired, matrix in zip(elements, captures, strict=True)
            ]
        out_w = max((ew for _, ew in elements), default=1)
        extended = [_extend(b, eid, ew, out_w, signed=True) for eid, ew in elements]
        if history_realization.get(boundary.name) == "memory":
            # No new storage: the source values are registers committed once per
            # timestep and stable until the next finalize, which leaves the host
            # time to scan addresses before the next `step_valid` (a host contract,
            # with no hardware interlock). An index-bit mux tree over `extended`,
            # registered once.
            addr_width = _uwidth(max(boundary.n - 1, 0))
            out_addr = mb.port(f"out_addr_{_ident(boundary.name)}", addr_width, "input")
            selected = _indexed_select(
                b, _concat_lsb0(b, extended), out_addr, out_w, boundary.n,
            )
            # Host read contract: `out_data_<b>` is a registered read (the
            # `out_addr_<b>` sampled at edge k appears after edge k). Edge e0 sets the
            # one-cycle `out_valid` pulse and edge e1 is the one edge that samples it
            # high. The host presents the first address after e1 (sampled at e2) and
            # scans one element per edge; data stays valid until the next step's
            # finalize, and the scan takes n + 1 cycles of host time outside
            # `timestep_cycle_ceiling`. Why e2: when the output population's history
            # is "memory", `extended` is a RAM bank's registered `dout` in series with
            # this register, so an address sampled at e1 returns the previous step's
            # value. A "shift-register" history would allow e1, but a host need not
            # rely on it. Tested by
            # `hwsim/test_memory_output_read_latency_verilator.py`.
            out_data_name = f"out_data_{_ident(boundary.name)}_r"
            out_data_reg = mb.reg(out_data_name, out_w, reset_value=0)
            mb.always_ff("clk", [RegUpdate(out_data_name, selected)])
            mb.port(f"out_data_{_ident(boundary.name)}", out_w, "output")
            mb.assign(f"out_data_{_ident(boundary.name)}", out_data_reg)
        else:
            port_name = f"out_{_ident(boundary.name)}"
            mb.port(port_name, boundary.n * out_w, "output")
            mb.assign(port_name, _concat_lsb0(b, extended))

    for pid in sorted(by_population):
        module = pop_modules[pid]
        for port in module.ports:
            if not port.name.startswith("probe_"):
                continue
            top_name = f"probe_{_ident(pid)}_{port.name[len('probe_') :]}"
            mb.port(top_name, port.width, "output")
            mb.assign(top_name, pop_wire[(pid, port.name)])

    # A cores-mode population's probe port concatenates its cores' slices in
    # `core.start` order. Every core of a population has the same `probed` set.
    for pid, cores in sorted(cores_by_population.items()):
        probe_names = {
            port.name[len("probe_") :]
            for port in core_modules[cores[0].id].ports
            if port.name.startswith("probe_")
        }
        for name in sorted(probe_names):
            port_name = f"probe_{name}"
            pieces = [core_wire[(core.id, port_name)] for core in cores]
            total_width = sum(b.width(p) for p in pieces)
            top_name = f"probe_{_ident(pid)}_{name}"
            mb.port(top_name, total_width, "output")
            mb.assign(top_name, _concat_lsb0(b, pieces))

    return mb.build()


# -- testbench (plain text: `initial`/`$readmemh`/`$fdisplay` are outside `rtl.py`,
# which covers synthesizable design only) ---------------------------------------------


def _render_testbench(plan: VerilogPlan, top: Module) -> str:
    """The `net_tb.v` testbench, plain Verilog-2005.

    `$readmemh` loads one hex vector file per input boundary (element 0 in the low
    bits), and `$fdisplay` logs every output boundary and every probe port per
    timestep for the harness to diff against `interp.py`. Probe ports are found on
    ``top.ports`` (``probe_*``), since the emitter has no access to the graph names
    in ``plan.config.probes``. ``T`` is a module parameter overridable from the
    simulator command line.

    The first ``step_valid`` waits for ``step_ready``: a cores-mode build's reset
    sequencer needs ``core.n`` cycles. Each timestep's wait on ``out_valid`` counts
    cycles into ``cycles.log``, which `hwsim/verilator_check.py::run_rtl` checks
    against `structure.level_cycles` when ``measure_cycles=True``.

    A "memory"-realized boundary is detected from ``top.ports`` (``in_we_<name>`` for
    an input write port, ``out_addr_<name>`` for an addressed output read) and is
    driven or read element by element: for input, ``n`` writes before
    ``step_valid``; for output, drive ``out_addr``, wait one registered-read cycle and
    fold ``out_data`` into the flat word. The hex and log formats are the same as for
    a flat bus.
    """
    ports = list(top.ports)
    skip = {"clk", "rst", "step_valid", "step_ready", "out_valid"}
    # An overlap build runs `T + lag` steps (the last `lag` on zero input to flush
    # the pipeline), logs outputs from step `lag` on (each belongs to timestep
    # `t - lag`) and a level-`S` population's probes from step `S` on, so every log
    # holds exactly `T` lines in timestep order.
    lag = plan.output_lag
    probe_level: dict[str, int] = {}
    if lag:
        idents = sorted(
            ((_ident(pid), cs[0].level) for pid, cs in plan.cores_by_population().items()),
            key=lambda item: len(item[0]), reverse=True,
        )
        for p in ports:
            if p.name.startswith("probe_"):
                probe_level[p.name] = next(
                    lvl for ident, lvl in idents if p.name.startswith(f"probe_{ident}_")
                )
    lines = [
        "`timescale 1ns/1ps",
        "module net_tb;",
        "    parameter T = 1;",
        "    reg clk;",
        "    reg rst;",
        "    reg step_valid;",
        "    wire step_ready;",
        "    wire out_valid;",
    ]
    for p in ports:
        if p.name in skip:
            continue
        kind = "reg " if p.direction == "input" else "wire"
        rng = "" if p.width == 1 else f"[{p.width - 1}:0] "
        lines.append(f"    {kind} {rng}{p.name};")
    lines.append("")
    lines.append("    net_top dut (")
    for i, p in enumerate(ports):
        comma = "," if i < len(ports) - 1 else ""
        lines.append(f"        .{p.name}({p.name}){comma}")
    lines.append("    );")
    lines.append("")
    lines.append("    initial clk = 0;")
    lines.append("    always #5 clk = ~clk;")
    lines.append("")
    lines.append("    integer t;")
    lines.append("    integer cyc;")

    input_names = [_ident(bd.name) for bd in plan.boundaries if bd.kind == "input"]
    output_names = [_ident(bd.name) for bd in plan.boundaries if bd.kind == "output"]
    probe_names = [p.name for p in ports if p.name.startswith("probe_")]
    port_width = {p.name: p.width for p in ports}
    boundary_n = {_ident(bd.name): bd.n for bd in plan.boundaries}
    # Detected from the built module's port list.
    memory_input_names = {
        name for name in input_names if f"in_we_{name}" in port_width
    }
    memory_output_names = {
        name for name in output_names if f"out_addr_{name}" in port_width
    }
    # `input_word=W`: a word-port input (`in_wr_<name>`) is loaded one W-bit word
    # per cycle while the previous step computes (preloaded once before step 0).
    # `xfer.log` records, per step, the cycles the load ran past `out_valid` (0 when
    # hidden).
    word_input_names = [name for name in input_names if f"in_wr_{name}" in port_width]
    word_w = {name: port_width[f"in_wdata_{name}"] for name in word_input_names}
    reg_width = {r.name: r.width for r in top.regs}
    word_count = {
        name: input_word_count(reg_width[f"in_live_{name}"], word_w[name])
        for name in word_input_names
    }

    for name in input_names:
        if name in memory_input_names:
            w = boundary_n[name] * port_width[f"in_data_{name}"]
        elif name in word_input_names:
            w = word_count[name] * word_w[name]
        else:
            w = port_width.get(f"in_{name}", 1)
        lines.append(f"    reg [{max(w - 1, 0)}:0] mem_{name} [0:T-1];")
    for name in word_input_names:
        lines.append(f"    integer wi_{name};")
    if word_input_names:
        lines.append("    integer xfer;")
        lines.append("    integer log_xfer;")
    if memory_input_names or memory_output_names:
        lines.append("    integer bi;")
    for name in memory_output_names:
        n = boundary_n[name]
        out_w = port_width[f"out_data_{name}"]
        lines.append(f"    reg [{max(n * out_w - 1, 0)}:0] res_{name};")
    for name in output_names:
        lines.append(f"    integer log_{name};")
    for name in probe_names:
        lines.append(f"    integer log_{name};")
    lines.append("    integer log_cycles;")
    lines.append("")
    lines.append("    initial begin")
    for name in output_names:
        lines.append(f'        log_{name} = $fopen("out_{name}.log", "w");')
    for name in probe_names:
        lines.append(f'        log_{name} = $fopen("{name}.log", "w");')
    lines.append('        log_cycles = $fopen("cycles.log", "w");')
    if word_input_names:
        lines.append('        log_xfer = $fopen("xfer.log", "w");')
        for name in word_input_names:
            lines.append(f"        in_wr_{name} = 0;")
    lines.append("        rst = 1;")
    lines.append("        step_valid = 0;")
    for name in input_names:
        lines.append(f'        $readmemh("in_{name}.hex", mem_{name});')
    lines.append("        repeat (2) @(posedge clk);")
    lines.append("        rst = 0;")
    # Wait for `step_ready` before the first `step_valid`: a cores-mode build's
    # per-core reset sequencer needs `core.n` cycles that the schedule does not
    # budget. (A no-op in spatial mode, where `cores_ready` is tied to 1.)
    lines.append("        wait (step_ready);")
    steps = f"T + {lag}" if lag else "T"

    def word_write(name: str, step: str, indent: str) -> None:
        w = word_w[name]
        data = f"mem_{name}[{step}][(wi_{name}+1)*{w}-1 -: {w}]"
        lines.append(f"{indent}if ({step} < {steps} && wi_{name} < {word_count[name]}) begin")
        lines.append(f"{indent}    in_waddr_{name} = wi_{name};")
        lines.append(
            f"{indent}    in_wdata_{name} = ({step} < T) ? {data} : 0;" if lag
            else f"{indent}    in_wdata_{name} = {data};"
        )
        lines.append(f"{indent}    in_wr_{name} = 1;")
        lines.append(f"{indent}    wi_{name} = wi_{name} + 1;")
        lines.append(f"{indent}end else in_wr_{name} = 0;")

    def words_left(step: str) -> str:
        return " || ".join(
            f"({step} < {steps} && wi_{name} < {word_count[name]})"
            for name in word_input_names
        )

    if word_input_names:
        # Preload step 0 (`#1`: see the write-port race note in the memory loop).
        for name in word_input_names:
            lines.append(f"        wi_{name} = 0;")
        lines.append(f"        while ({words_left('0')}) begin")
        for name in word_input_names:
            word_write(name, "0", "            ")
        lines.append("            @(posedge clk);")
        lines.append("            #1;")
        lines.append("        end")
        for name in word_input_names:
            lines.append(f"        in_wr_{name} = 0;")
    lines.append(f"        for (t = 0; t < T + {lag}; t = t + 1) begin" if lag
                 else "        for (t = 0; t < T; t = t + 1) begin")
    for name in input_names:
        if name in memory_input_names:
            elem_w = port_width[f"in_data_{name}"]
            n = boundary_n[name]
            lines.append(f"            in_we_{name} = 0;")
            lines.append(f"            for (bi = 0; bi < {n}; bi = bi + 1) begin")
            lines.append(f"                in_addr_{name} = bi;")
            if lag:
                lines.append(
                    f"                in_data_{name} = (t < T) ? "
                    f"mem_{name}[t][(bi+1)*{elem_w}-1 -: {elem_w}] : 0;"
                )
            else:
                lines.append(
                    f"                in_data_{name} = "
                    f"mem_{name}[t][(bi+1)*{elem_w}-1 -: {elem_w}];"
                )
            lines.append(f"                in_we_{name} = 1;")
            lines.append("                @(posedge clk);")
            # Settle `#1` before changing any driven signal: otherwise the next
            # blocking assignment races `nircast_ram_sdp`'s
            # `always @(posedge clk) mem[waddr] <= din;` on the same edge (order
            # unspecified by the LRM), and Icarus lands the write one row late.
            lines.append("                #1;")
            lines.append(f"                in_we_{name} = 0;")
            lines.append("            end")
        elif name in word_input_names:
            continue  # loaded during the previous step (or the preload)
        elif lag:
            lines.append(f"            in_{name} = (t < T) ? mem_{name}[t] : 0;")
        else:
            lines.append(f"            in_{name} = mem_{name}[t];")
    lines.append("            @(posedge clk);")
    lines.append("            step_valid = 1;")
    lines.append("            @(posedge clk);")
    lines.append("            step_valid = 0;")
    if word_input_names:
        # The accept edge has passed (the live input holds step t): load step
        # t + 1's words, one per cycle per boundary, while step t computes, and
        # finish after `out_valid` if the load takes longer than the step.
        lines.append("            #1;")
        for name in word_input_names:
            lines.append(f"            wi_{name} = 0;")
        lines.append("            cyc = 0;")
        lines.append("            while (!out_valid) begin")
        for name in word_input_names:
            word_write(name, "t + 1", "                ")
        lines.append("                @(posedge clk);")
        lines.append("                #1;")
        lines.append("                cyc = cyc + 1;")
        lines.append("            end")
        # The flat loop samples `out_valid` in the edge's own time slot (its
        # pre-edge value), so it exits one edge later than this `#1`-sampled loop.
        # Spend that cycle here too (counted, and usable for a write) so
        # `cycles.log` means the same in both builds and outputs are read at the
        # same edge: the edge after the one that samples `out_valid` high. One
        # cycle earlier returns the previous step's value for a RAM-bank-sourced
        # output (the memory-output read contract).
        for name in word_input_names:
            word_write(name, "t + 1", "            ")
        lines.append("            @(posedge clk);")
        lines.append("            #1;")
        lines.append("            cyc = cyc + 1;")
        lines.append("            xfer = 0;")
        lines.append(f"            while ({words_left('t + 1')}) begin")
        for name in word_input_names:
            word_write(name, "t + 1", "                ")
        lines.append("                @(posedge clk);")
        lines.append("                #1;")
        lines.append("                xfer = xfer + 1;")
        lines.append("            end")
        for name in word_input_names:
            lines.append(f"            in_wr_{name} = 0;")
        lines.append('            $fdisplay(log_xfer, "%0d", xfer);')
    # Count clock edges instead of `wait (out_valid);` so
    # `hwsim/verilator_check.py::run_rtl` (`measure_cycles=True`) can check the
    # cycles per timestep against `structure.level_cycles`.
    if not word_input_names:
        lines.append("            cyc = 0;")
        lines.append("            while (!out_valid) begin")
        lines.append("                @(posedge clk);")
        lines.append("                cyc = cyc + 1;")
        lines.append("            end")
    lines.append('            $fdisplay(log_cycles, "%0d", cyc);')
    if lag:
        lines.append(f"            if (t >= {lag}) begin")
    for name in output_names:
        if name in memory_output_names:
            out_w = port_width[f"out_data_{name}"]
            n = boundary_n[name]
            lines.append(f"            for (bi = 0; bi < {n}; bi = bi + 1) begin")
            lines.append(f"                out_addr_{name} = bi;")
            lines.append("                @(posedge clk);")
            # Settle `#1`, as in the write loop: the next `out_addr` change would
            # otherwise race `out_data_r <= ...` on the same edge.
            lines.append("                #1;")
            lines.append(
                f"                res_{name}[(bi+1)*{out_w}-1 -: {out_w}] = "
                f"out_data_{name};"
            )
            lines.append("            end")
            lines.append(f'            $fdisplay(log_{name}, "%h", res_{name});')
        else:
            lines.append(f'            $fdisplay(log_{name}, "%h", out_{name});')
    if lag:
        lines.append("            end")
    for name in probe_names:
        if lag:
            level = probe_level[name]
            lines.append(
                f"            if (t >= {level} && t < T + {level}) "
                f'$fdisplay(log_{name}, "%h", {name});'
            )
        else:
            lines.append(f'            $fdisplay(log_{name}, "%h", {name});')
    lines.append("        end")
    for name in output_names:
        lines.append(f"        $fclose(log_{name});")
    for name in probe_names:
        lines.append(f"        $fclose(log_{name});")
    lines.append("        $fclose(log_cycles);")
    if word_input_names:
        lines.append("        $fclose(log_xfer);")
    lines.append("        $finish;")
    lines.append("    end")
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


# -- top-level entry -------------------------------------------------------------------


def _refuse_unbuilt_event_driven_rtl(plan: VerilogPlan) -> None:
    """Refuse an `EventWeightMemory` block on an output boundary.

    Event-driven traversal is built for core in-ports only;
    `_build_boundary_gather_engine` has no realization for it. Refusing here, before
    any module is built, gives a named error instead of a crash.
    """
    for boundary in plan.boundaries:
        if boundary.weight_memory and any(
            isinstance(m, EventWeightMemory) for m in boundary.weight_memory
        ):
            raise NircastError(
                "unsupported-stage-for-arch",
                f"boundary {boundary.name!r} has a block pinned to event-driven "
                f"traversal — the RTL emitter does not support it on a boundary "
                f"yet; pin 'dense-scan' or 'csr-scan' "
                f"for this block instead",
            )



def render_modules(plan: VerilogPlan) -> dict[str, Module]:
    """Every `Module` the plan needs, keyed by file stem; tests inspect the typed AST
    directly through this.
    """
    _refuse_unbuilt_event_driven_rtl(plan)
    by_population = plan.by_population()
    for neurons in by_population.values():
        neurons.sort(key=lambda n: n.index)
    cores_by_population = plan.cores_by_population()
    for cores in cores_by_population.values():
        cores.sort(key=lambda c: c.start)

    referenced = referenced_sources(plan)
    hist_widths, hist_signed = hist_widths_and_signs(plan, referenced)
    event_frac_bits = event_source_frac_bits(plan, referenced)
    counts = source_n(plan)
    # The spike-history realization per source (empty in spatial mode), merged with
    # the per-boundary realization. Population/pool ids never equal boundary names,
    # so `_read_source` and `top_read_tap` treat a "memory" boundary like a "memory"
    # population.
    history_realization = {
        **history_realization_by_source(plan), **boundary_realization_by_name(plan),
    }

    modules: dict[str, Module] = {}
    pop_modules: dict[str, Module] = {}
    for pid, neurons in sorted(by_population.items()):
        module = _build_population_module(
            plan, pid, neurons, referenced, hist_widths, hist_signed, event_frac_bits
        )
        pop_modules[pid] = module
        modules[f"net_core_{_ident(pid)}"] = module

    # Levels holding a promoted pool: a core there waits for the pool to finish
    # before its gather starts (`needs_pool_done`, `structure.level_cycles`).
    pool_levels = levels_with_pools(plan)
    # Every level holding an event-driven block: all of that level's cores export
    # `event_done`, so `net_top`'s per-level AND covers the whole level.
    event_levels = {
        core.level
        for core in plan.cores
        if any(
            isinstance(m, EventWeightMemory)
            for memories in core.weight_memory.values()
            for m in memories
        )
    }

    core_modules: dict[str, Module] = {}
    # Every core's `bank_col_hull`, merged by `core.id` for `_build_top_module`.
    bank_col_hull: dict[tuple[str, str], tuple[int, int]] = {}
    # `None` unless `event_lists` is on.
    lists = event_list_plan(plan) if plan.event_lists else None
    for cores in cores_by_population.values():
        for core in cores:
            module, core_bank_col_hull = _build_core_module(
                core, referenced, hist_widths, hist_signed, event_frac_bits, counts,
                plan.config.frac_bits, needs_pool_done=core.level in pool_levels,
                needs_output_first_split=core_needs_output_first_split(core),
                history_realization=history_realization,
                export_done=core.level in event_levels,
                event_lists=lists,
            )
            for port_name, hull in core_bank_col_hull.items():
                bank_col_hull[(core.id, port_name)] = hull
            core_modules[core.id] = module
            modules[f"net_core_{_ident(core.id)}"] = module

    # `plan.pools` is either all spatial instances (`fan_in` set,
    # `_build_pool_module`) or all cores-mode chunks (`weight_memory` set,
    # `_build_pool_core_module`); a plan never mixes them.
    pool_modules: dict[str, Module] = {}
    for pool in sorted(plan.pools, key=lambda p: p.id):
        if pool.fan_in is not None:
            module = _build_pool_module(
                plan, pool, referenced, hist_widths, hist_signed, event_frac_bits
            )
            stem = f"net_pool_{_ident(pool.id)}"
        else:
            module = _build_pool_core_module(
                pool, referenced, hist_widths, hist_signed, event_frac_bits, counts,
                history_realization,
            )
            stem = f"net_pool_core_{_ident(pool.id)}"
        pool_modules[pool.id] = module
        modules[stem] = module

    has_event_driven = any(
        p.name == "event_done" for module in core_modules.values() for p in module.ports
    )
    if plan.overlap:
        modules["net_seq"] = _build_overlap_seq_module(
            level_cycles(plan), boundary_cycles=boundary_drain_cycles(plan),
            has_event_driven=has_event_driven,
        )
    else:
        modules["net_seq"] = _build_seq_module(
            level_cycles(plan), drain=bool(plan.cores),
            boundary_cycles=boundary_drain_cycles(plan),
            has_event_driven=has_event_driven,
        )
    modules["net_top"] = _build_top_module(
        plan, referenced, hist_widths, hist_signed, event_frac_bits, pop_modules,
        core_modules, pool_modules, history_realization, bank_col_hull=bank_col_hull,
        event_lists=lists,
    )
    return modules


def _is_two_lane_engine(
    lists: EventListPlan | None, core_id: str, port: str, index: int
) -> bool:
    """Whether the wide engine led by block ``index`` walks two parity lanes (and so
    reads its ROM through two ports, with one extra all-zero word at the end)."""
    if lists is None:
        return False
    segs = lists.walkers.get((core_id, port, index))
    return bool(segs) and {seg.lane for seg in segs} == {0, 1}


def _render_core_hex_files(plan: VerilogPlan) -> dict[str, str]:
    """Every memory's `$readmemh` content, keyed by the ``INIT_FILE`` name the RTL
    uses.

    Written as part of the design, since hardware needs it at power-up.
    `WeightMemory.weights` is already quantized; `ParamMemory` values are not, so
    they are quantized here with `_build_ast`'s `const` rule.
    """
    files: dict[str, str] = {}
    lists = event_list_plan(plan) if plan.event_lists else None
    for core in plan.cores:
        lane = conv_lane_shape(core)
        if lane is not None:
            # Conv lanes: the packed oc-interleaved kernel, and the bias as one value
            # per channel (a ROM only above 64 channels, the same `_row_lookup_kind`
            # rule `_build_core_module` applies to that list).
            ((port, (memory,)),) = [
                (p, ms) for p, ms in core.weight_memory.items() if ms
            ]
            assert isinstance(memory, ConvWeightMemory)
            weight_w = _conv_kernel_width(memory)
            files[f"{_weight_hex_filename(core, port, 0)}.kernel"] = _hex_lines(
                _conv_lane_kernel_words(memory, lane, weight_w),
                lane.lanes * weight_w,
            )
            if memory.bias is not None:
                bias = _conv_lane_channel_bias(memory, lane)
                if _row_lookup_kind(bias) == "rom":
                    files[_row_rom_hex_filename(core.id, f"bias_{port}_0")] = (
                        _hex_lines(
                            bias, max(min_width(v) for v in bias)
                        )
                    )
        for port, memories in ([] if lane is not None else core.weight_memory.items()):
            for index, memory in enumerate(memories):
                if isinstance(memory, EventWeightMemory):
                    # The flat entries ROM of `(dst_row, weight)` words
                    # (`_event_entry_packed_value`), in the column-major order
                    # `_event_col_base` assumes. The column lookup needs no file.
                    row_w = _event_entry_row_width(core.n)
                    weight_w = _event_entry_weight_width(memory)
                    merged_group = next(
                        (
                            g for g in event_wide_merge_groups(core).get(port, ())
                            if index in g
                        ),
                        None,
                    )
                    if merged_group is not None:
                        if index != merged_group[0]:
                            continue  # a follower has no ROM of its own
                        members = [memories[i] for i in merged_group]
                        merged_w = _event_merged_weight_width(members)  # type: ignore[arg-type]
                        words = [
                            _event_wide_word(m, c, core.n, merged_w)  # type: ignore[arg-type]
                            for m in members for c in range(m.source_width)  # type: ignore[union-attr]
                        ]
                        if _is_two_lane_engine(lists, core.id, port, index):
                            words = (words or [0]) + [0]  # the zero word
                        files[_event_entries_hex_filename(core, port, index)] = (
                            _hex_lines(words or [0], core.n * merged_w)
                        )
                        continue
                    if memory.dispatch == "wide":
                        words = [
                            _event_wide_word(memory, c, core.n)
                            for c in range(memory.source_width)
                        ] or [0]
                        if _is_two_lane_engine(lists, core.id, port, index):
                            words = words + [0]  # the zero word
                        files[_event_entries_hex_filename(core, port, index)] = (
                            _hex_lines(words, core.n * weight_w)
                        )
                        continue
                    values = [
                        _event_entry_packed_value(dst_row, int(w), row_w, weight_w)
                        for col in memory.entries for dst_row, w in col
                    ] or [0]
                    files[_event_entries_hex_filename(core, port, index)] = (
                        _hex_lines(values, row_w + weight_w)
                    )
                    continue
                elif isinstance(memory, CSRWeightMemory):
                    if memory.nnz == 0:
                        # No step and no memory are built for an empty CSR-scan
                        # block, so no `INIT_FILE` is referenced.
                        continue
                    # `entries[row]` holds delay-expanded columns.
                    weight_w = _csr_weight_width(memory)
                    idx_w = _csr_index_width(memory)
                    values = [
                        _csr_packed_value(idx, int(w), weight_w, idx_w)
                        for row in memory.entries for idx, w in row
                    ]
                    files[_weight_hex_filename(core, port, index)] = _hex_lines(
                        values, weight_w + idx_w
                    )
                elif isinstance(memory, ConvWeightMemory):
                    # The only memory is the kernel ROM (`{name}_k`, `INIT_FILE`
                    # `<weight hex>.kernel`), a flat dump of `memory.kernel`; tap
                    # addresses are computed by `_build_conv_bare_address`. A bare
                    # pool-only block has no kernel ROM and so no file.
                    if not memory.kernel:
                        continue
                    weight_w = _conv_kernel_width(memory)
                    values = [int(v) for v in memory.kernel]
                    files[f"{_weight_hex_filename(core, port, index)}.kernel"] = (
                        _hex_lines(values, weight_w)
                    )
                else:
                    width = _weight_memory_width(memory)
                    values = [int(v) for row in memory.weights for v in row]
                    files[_weight_hex_filename(core, port, index)] = _hex_lines(
                        values, width
                    )

        # `_row_lookup` ROM contents, recomputed from `_gather_schedule` exactly as
        # `_build_core_module` does; `_row_lookup_kind` decides which need a file,
        # matching the RTL side.
        for step in ([] if lane is not None else _gather_schedule(core)):
            # Event steps are included: `_build_core_module` builds the same row
            # lookups for them, so a non-uniform bias above 64 rows is a ROM that
            # needs its `INIT_FILE`.
            memory = core.weight_memory[step.port][step.memory_index]
            step_tag = f"{step.port}_{step.memory_index}"
            # A pipelined step finalizes at `window_end`, so it has no
            # `finalizeat_{step_tag}` ROM.
            pipelined = memory_is_pipelined(memory)
            latency = (
                PIPELINED_GATHER_LATENCY if pipelined else UNPIPELINED_GATHER_LATENCY
            )
            row_values: list[tuple[str, Sequence[int], bool]] = [
                (f"starts_{step_tag}", list(step.starts), False),
                (
                    f"startplus{latency}_{step_tag}",
                    [s + latency for s in step.starts], False,
                ),
                (
                    f"windowend_{step_tag}",
                    [step.starts[r] + step.widths[r] + latency for r in range(core.n)],
                    False,
                ),
            ]
            if not pipelined:
                row_values.append((
                    f"finalizeat_{step_tag}",
                    [step.starts[r] + step.widths[r] for r in range(core.n)],
                    False,
                ))
            if isinstance(memory, CSRWeightMemory):
                row_values.append((
                    f"rowbase_{step_tag}",
                    [sum(memory.row_nnz[:r]) for r in range(core.n)], False,
                ))
            if memory.bias is not None:
                row_values.append(
                    (f"bias_{step_tag}", [int(v) for v in memory.bias], True)
                )
            for tag, rom_values, signed in row_values:
                if _row_lookup_kind(rom_values) != "rom":
                    continue
                width = (
                    max((min_width(v) for v in rom_values), default=1)
                    if signed else _uwidth(max(rom_values))
                )
                files[_row_rom_hex_filename(core.id, tag)] = _hex_lines(
                    rom_values, width
                )

        frac_bits = 0 if is_native_integer(core.ast) else plan.config.frac_bits
        for name, param_memory in core.param_memory.items():
            dtype = _param_dtype(core, name)
            quantized = [
                _quantize_for_core(v, dtype, frac_bits) for v in param_memory.values
            ]
            width = max((min_width(v) for v in quantized), default=1)
            files[_param_hex_filename(core, name)] = _hex_lines(quantized, width)

    # A cores-mode output boundary's weight memories (`_build_boundary_gather_engine`
    # `INIT_FILE` names).
    for boundary in plan.boundaries:
        for index, memory in enumerate(boundary.weight_memory or ()):
            assert not isinstance(memory, EventWeightMemory)
            if isinstance(memory, CSRWeightMemory):
                if memory.nnz == 0:
                    continue
                weight_w = _csr_weight_width(memory)
                idx_w = _csr_index_width(memory)
                values = [
                    _csr_packed_value(idx, int(w), weight_w, idx_w)
                    for row in memory.entries for idx, w in row
                ]
                files[_boundary_weight_hex_filename(boundary, index)] = _hex_lines(
                    values, weight_w + idx_w
                )
            elif isinstance(memory, ConvWeightMemory):
                # As in the per-core loop: a flat dump of `memory.kernel`; a bare
                # pool-only block has no kernel ROM and no file.
                if not memory.kernel:
                    continue
                weight_w = _conv_kernel_width(memory)
                values = [int(v) for v in memory.kernel]
                files[
                    f"{_boundary_weight_hex_filename(boundary, index)}.kernel"
                ] = _hex_lines(values, weight_w)
            else:
                width = _weight_memory_width(memory)
                values = [int(v) for row in memory.weights for v in row]
                files[_boundary_weight_hex_filename(boundary, index)] = _hex_lines(
                    values, width
                )

        # `_build_boundary_gather_engine`'s row-lookup ROMs, from the same schedule
        # loop that function inlines, so both sides agree on `starts`/`widths`.
        memories = boundary.weight_memory or ()
        if memories:
            t = [0] * boundary.n
            for i, memory in enumerate(memories):
                assert not isinstance(memory, EventWeightMemory)
                if isinstance(memory, CSRWeightMemory):
                    if memory.nnz == 0:
                        continue
                    widths = memory.row_nnz
                elif isinstance(memory, ConvWeightMemory):
                    widths = (memory.kernel_size,) * boundary.n
                else:
                    widths = (memory.source_width,) * boundary.n
                starts = tuple(t)
                idx_tag = f"idx{i}"
                # A pipelined block finalizes at `window_end` (as on the core side).
                pipelined = memory_is_pipelined(memory)
                latency = (
                    PIPELINED_GATHER_LATENCY if pipelined
                    else UNPIPELINED_GATHER_LATENCY
                )
                boundary_row_values: list[tuple[str, Sequence[int], bool]] = [
                    (f"starts_{idx_tag}", list(starts), False),
                    (
                        f"startplus{latency}_{idx_tag}",
                        [s + latency for s in starts], False,
                    ),
                    (
                        f"windowend_{idx_tag}",
                        [starts[r] + widths[r] + latency for r in range(boundary.n)],
                        False,
                    ),
                ]
                if not pipelined:
                    boundary_row_values.append((
                        f"finalizeat_{idx_tag}",
                        [starts[r] + widths[r] for r in range(boundary.n)],
                        False,
                    ))
                if isinstance(memory, CSRWeightMemory):
                    boundary_row_values.append((
                        f"rowbase_{idx_tag}",
                        [sum(memory.row_nnz[:r]) for r in range(boundary.n)], False,
                    ))
                if memory.bias is not None:
                    boundary_row_values.append(
                        (f"bias_{idx_tag}", [int(v) for v in memory.bias], True)
                    )
                for tag, rom_values, signed in boundary_row_values:
                    if _row_lookup_kind(rom_values) != "rom":
                        continue
                    width = (
                        max((min_width(v) for v in rom_values), default=1)
                        if signed else _uwidth(max(rom_values))
                    )
                    files[_row_rom_hex_filename(boundary.name, tag)] = _hex_lines(
                        rom_values, width
                    )
                drain = (
                    PIPELINED_GATHER_LATENCY if pipelined
                    else UNPIPELINED_GATHER_LATENCY
                )
                t = [t[r] + widths[r] + drain for r in range(boundary.n)]
    return files


def emit_artifact(plan: VerilogPlan, out_dir: Path) -> Path:
    """Write the build directory and return the path to `net_top.v`.

    Cores-mode builds also get the memory wrapper files from
    `src/nircast/targets/verilog/rtl/` and every memory's `$readmemh` content
    (`_render_core_hex_files`); spatial mode instantiates no RAM.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    modules = render_modules(plan)

    for stem, module in modules.items():
        (out_dir / f"{stem}.v").write_text(print_module(module), encoding="utf-8")

    (out_dir / "net_tb.v").write_text(
        _render_testbench(plan, modules["net_top"]), encoding="utf-8"
    )

    if plan.cores:
        rtl_lib = Path(__file__).parent / "rtl"
        names = ["nircast_ram_sp.v", "nircast_ram_sdp.v"]
        # LUTRAM and dual-read ROM wrappers only when instantiated, so other builds'
        # file sets (and RTL hashes) are unchanged.
        if any(
            inst.module == "nircast_ram_lut"
            for module in modules.values() for inst in module.instances
        ):
            names.append("nircast_ram_lut.v")
        if any(
            inst.module == "nircast_ram_rom2"
            for module in modules.values() for inst in module.instances
        ):
            names.append("nircast_ram_rom2.v")
        for name in names:
            (out_dir / name).write_text(
                (rtl_lib / name).read_text(encoding="utf-8"), encoding="utf-8"
            )
        for filename, content in _render_core_hex_files(plan).items():
            (out_dir / filename).write_text(content, encoding="utf-8")

    (out_dir / "net.plan.json").write_text(plan.to_json(), encoding="utf-8")
    return out_dir / "net_top.v"
