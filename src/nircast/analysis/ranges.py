"""Range inference and word-length selection.

Two nested Kleene fixed points with widening and no narrowing; bounds may be looser
than optimal but soundness rests on one operator.

Inner (`solve_population`): given input-port and parameter bounds, iterate one
primitive's step DAG using each op's interval transfer function until its state
bounds stabilize.

Outer (`infer_ranges`): iterate port bounds across the graph, calling the inner solve
as a monotone transfer function. A feedforward graph converges in one pass over the
levels; only delayed recurrent edges need extra sweeps. For a ``[0, 1]`` spike source,
`matrix_bound`'s interval matvec reduces to ``[sum min(Wij, 0), sum max(Wij, 0)]``.

`check_ranges` decides what a domain requires of the bounds. The `range=` consistency
check and the divide-by-zero warning always run; missing boundary ranges or dtypes
are errors only when the domain needs a finite word length. An unbounded state is
never an error: `escape_bound` falls back to a declared `range=` and then to
`assumed_bound`, reported by ``warning[assumed-bound]``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from nirx.diagnostics import NirxError
from nirx.primitives.expr import PrimitiveDef, StateDecl
from nirx.primitives.interval import Interval, add, join, multiply, widen
from nirx.primitives.ops import signature
from nirx.primitives.types import DType

from nircast.analysis.native_int import is_native_integer
from nircast.diagnostics import NircastError, Severity, collect, emit, raise_if_errors
from nircast.ir.populations import (
    AvgPool2dStage,
    Block,
    Boundary,
    Conv1dStage,
    Conv2dStage,
    DelayStage,
    MatrixStage,
    Population,
    PopulationGraph,
    SumPool2dStage,
)

__all__ = [
    "PopulationBounds",
    "RangeReport",
    "WordLength",
    "assumed_bound",
    "check_delay_placement",
    "check_ranges",
    "escape_bound",
    "infer_ranges",
    "matrix_bound",
    "node_override_bound",
    "solve_population",
    "spatial_matrix",
    "word_length",
]

_PLAIN_ITERATIONS = 3
_EXTRAPOLATE_ROUNDS = 60
_MAX_WIDEN_ITERATIONS = 64
_PLAIN_SWEEP_MARGIN = 3
_MAX_WIDEN_SWEEPS = 16


# -- inner fixed point: one primitive's state, given operand bounds ------------------


def _eval_intervals(
    ast: PrimitiveDef,
    *,
    params: Mapping[str, Interval],
    inputs: Mapping[str, Interval],
    state: Mapping[str, Interval],
) -> tuple[Interval, ...]:
    """One forward pass over `ast.values`, returning a bound per value."""
    table: list[Interval] = []
    for node in ast.values:
        if node.op == "const":
            table.append(Interval.point(node.value))
        elif node.op == "param":
            assert node.name is not None
            table.append(params[node.name])
        elif node.op == "state_in":
            assert node.name is not None
            table.append(state[node.name])
        elif node.op == "input":
            assert node.name is not None
            table.append(inputs[node.name])
        elif node.op == "rng":
            table.append(Interval.of(0.0, 1.0))
        else:
            transfer = signature(node.op).interval
            if transfer is None:  # pragma: no cover - every non-leaf op has one
                raise AssertionError(f"{node.op!r} has no interval semantics")
            table.append(transfer(*(table[arg] for arg in node.args)))
    return tuple(table)


# -- affine tracking of `state_in`, for states read more than once in their update ---


@dataclass(frozen=True, slots=True)
class _AffineForm:
    """``center + sum(coefficients[name] * state_in[name])``.

    Only ``state_in`` leaves are tracked symbolically; other leaves fold into
    ``center`` or a coefficient as intervals.

    A leak written as ``v = v + dt/tau * (input - v)`` reads ``v`` twice. Plain interval
    arithmetic treats the reads as independent, giving growth ``1 + dt/tau`` instead of
    ``1 - dt/tau`` and reporting the leak as unbounded. Tracking a coefficient per state
    through ``add``/``sub``/``neg`` and scalar ``mul`` merges the reads into one term.
    Any other op, or a ``mul`` of two state-dependent forms, collapses to an interval
    via `to_interval` using the current iterate.
    """

    center: Interval
    coefficients: dict[str, Interval]

    @property
    def is_constant(self) -> bool:
        return not self.coefficients

    def to_interval(self, state: Mapping[str, Interval]) -> Interval:
        result = self.center
        for name, coeff in self.coefficients.items():
            result = add(result, multiply(coeff, state[name]))
        return result


_ZERO = Interval.point(0.0)
_ONE = Interval.point(1.0)


def _affine_merge_coefficients(
    a: _AffineForm, b: _AffineForm, combine: Callable[[Interval, Interval], Interval]
) -> dict[str, Interval]:
    keys = set(a.coefficients) | set(b.coefficients)
    return {
        name: combine(a.coefficients.get(name, _ZERO), b.coefficients.get(name, _ZERO))
        for name in keys
    }


def _affine_collapse(
    op: str, operands: tuple[_AffineForm, ...], state: Mapping[str, Interval]
) -> _AffineForm:
    transfer = signature(op).interval
    if transfer is None:  # pragma: no cover - every non-leaf op has one
        raise AssertionError(f"{op!r} has no interval semantics")
    return _AffineForm(transfer(*(o.to_interval(state) for o in operands)), {})


def _eval_affine(
    ast: PrimitiveDef,
    *,
    params: Mapping[str, Interval],
    inputs: Mapping[str, Interval],
    state: Mapping[str, Interval],
) -> tuple[_AffineForm, ...]:
    """Like `_eval_intervals`, but tracks ``state_in`` terms through affine ops."""
    add_ = signature("add").interval
    sub_ = signature("sub").interval
    neg_ = signature("neg").interval
    mul_ = signature("mul").interval
    assert add_ is not None
    assert sub_ is not None
    assert neg_ is not None
    assert mul_ is not None

    table: list[_AffineForm] = []
    for node in ast.values:
        if node.op == "const":
            table.append(_AffineForm(Interval.point(node.value), {}))
        elif node.op == "param":
            assert node.name is not None
            table.append(_AffineForm(params[node.name], {}))
        elif node.op == "state_in":
            assert node.name is not None
            table.append(_AffineForm(Interval.point(0.0), {node.name: _ONE}))
        elif node.op == "input":
            assert node.name is not None
            table.append(_AffineForm(inputs[node.name], {}))
        elif node.op == "rng":
            table.append(_AffineForm(Interval.of(0.0, 1.0), {}))
        elif node.op == "add":
            a, b = (table[arg] for arg in node.args)
            coefficients = _affine_merge_coefficients(a, b, add_)
            table.append(_AffineForm(add_(a.center, b.center), coefficients))
        elif node.op == "sub":
            a, b = (table[arg] for arg in node.args)
            coefficients = _affine_merge_coefficients(a, b, sub_)
            table.append(_AffineForm(sub_(a.center, b.center), coefficients))
        elif node.op == "neg":
            (a,) = (table[arg] for arg in node.args)
            negated = {name: neg_(c) for name, c in a.coefficients.items()}
            table.append(_AffineForm(neg_(a.center), negated))
        elif node.op == "mul":
            a, b = (table[arg] for arg in node.args)
            if a.is_constant:
                table.append(
                    _AffineForm(
                        mul_(a.center, b.center),
                        {name: mul_(a.center, c) for name, c in b.coefficients.items()},
                    )
                )
            elif b.is_constant:
                table.append(
                    _AffineForm(
                        mul_(a.center, b.center),
                        {name: mul_(c, b.center) for name, c in a.coefficients.items()},
                    )
                )
            else:
                table.append(_affine_collapse(node.op, (a, b), state))
        else:
            operands = tuple(table[arg] for arg in node.args)
            table.append(_affine_collapse(node.op, operands, state))
    return tuple(table)


@dataclass(frozen=True, slots=True)
class PopulationBounds:
    state: dict[str, Interval]
    outputs: dict[str, Interval]
    fired: Interval | None
    #: A bound per value in `ast.values`. The divide-by-zero warning reads divisor
    #: bounds from here.
    values: tuple[Interval, ...] = ()


def _interval_equal(a: Interval, b: Interval) -> bool:
    return bool(np.array_equal(a.lo, b.lo) and np.array_equal(a.hi, b.hi))


def _map_equal(a: Mapping[str, Interval], b: Mapping[str, Interval]) -> bool:
    return all(_interval_equal(a[name], b[name]) for name in a)


def _state_next(
    ast: PrimitiveDef,
    params: Mapping[str, Interval],
    inputs: Mapping[str, Interval],
    state: Mapping[str, Interval],
) -> dict[str, Interval]:
    """`state_next` bounds, evaluated through the affine tracker."""
    table = _eval_affine(ast, params=params, inputs=inputs, state=state)
    return {
        name: table[value_id].to_interval(state)
        for name, value_id in ast.state_next.items()
    }


def _extrapolate_endpoint(
    value: np.ndarray, delta_before: np.ndarray, delta_now: np.ndarray
) -> np.ndarray:
    """Jump straight to a geometric tail's limit instead of summing it term by term.

    Estimates the ratio ``r`` from the last two increments and, where ``r`` is in
    ``[0, 1)``, adds the remaining tail ``delta_now / (1 - r)``, nudged 1.0001x outward
    so the caller's post-fixed-point check is not defeated by rounding. Elementwise;
    elements with no such ratio are left unchanged.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(delta_before != 0, delta_now / delta_before, 1.0)
        applies = (delta_before != 0) & (ratio >= 0) & (ratio < 1)
        tail = delta_now / (1.0 - ratio) * 1.0001
    return np.where(applies, value + tail, value)


def _extrapolate(
    previous: Interval, current: Interval, following: Interval
) -> Interval:
    # An infinite endpoint gives inf - inf = nan, which `_extrapolate_endpoint` leaves
    # unchanged; silence numpy's warning.
    with np.errstate(invalid="ignore"):
        delta_before_lo = current.lo - previous.lo
        delta_now_lo = following.lo - current.lo
        delta_before_hi = current.hi - previous.hi
        delta_now_hi = following.hi - current.hi
    lo = _extrapolate_endpoint(current.lo, delta_before_lo, delta_now_lo)
    hi = _extrapolate_endpoint(current.hi, delta_before_hi, delta_now_hi)
    return Interval(lo, hi)


def _is_post_fixed_point(
    next_state: Mapping[str, Interval], candidate: Mapping[str, Interval]
) -> bool:
    return all(next_state[name].subset_of(candidate[name]) for name in candidate)


def solve_population(
    ast: PrimitiveDef,
    *,
    params: Mapping[str, Interval],
    inputs: Mapping[str, Interval],
    init: Mapping[str, Interval],
) -> PopulationBounds:
    """The inner Kleene+widening fixed point: one primitive's state, to convergence.

    `init` (the state's value at ``t = 0``) seeds the ascending chain.

    Three phases, cheapest first. Plain join handles non-recursive or fast-converging
    primitives. A slow leak (``tau = 200`` needs about 6,000 join rounds) goes to
    geometric extrapolation, which jumps to the estimated limit and keeps it only if
    it is a post-fixed point, so a bad estimate costs a round but never soundness. A
    non-converging state (a non-leaky integrator) falls through to widening, which
    terminates by pushing bounds to infinity.
    """
    state: dict[str, Interval] = dict(init)
    previous: dict[str, Interval] | None = None

    for _ in range(_PLAIN_ITERATIONS):
        next_state = _state_next(ast, params, inputs, state)
        updated = {name: join(state[name], next_state[name]) for name in state}
        if _map_equal(updated, state):
            return _finish(ast, params, inputs, updated)
        previous, state = state, updated

    for _ in range(_EXTRAPOLATE_ROUNDS):
        next_state = _state_next(ast, params, inputs, state)
        assert previous is not None
        candidate = {
            name: _extrapolate(previous[name], state[name], next_state[name])
            for name in state
        }
        if not _map_equal(candidate, state):
            candidate_next = _state_next(ast, params, inputs, candidate)
            if _is_post_fixed_point(candidate_next, candidate):
                previous, state = state, candidate
                continue
        joined = {name: join(state[name], next_state[name]) for name in state}
        if _map_equal(joined, state):
            return _finish(ast, params, inputs, joined)
        previous, state = state, joined

    for _ in range(_MAX_WIDEN_ITERATIONS):
        next_state = _state_next(ast, params, inputs, state)
        widened = {name: widen(state[name], next_state[name]) for name in state}
        if _map_equal(widened, state):
            return _finish(ast, params, inputs, widened)
        state = widened

    raise AssertionError(  # pragma: no cover - widening guarantees termination
        f"range inference: state fixed point for {ast.name!r} did not converge even "
        f"after widening"
    )


def _finish(
    ast: PrimitiveDef,
    params: Mapping[str, Interval],
    inputs: Mapping[str, Interval],
    state: Mapping[str, Interval],
) -> PopulationBounds:
    table = _eval_intervals(ast, params=params, inputs=inputs, state=state)
    outputs = {name: table[value_id] for name, value_id in ast.output_values.items()}
    fired = table[ast.fired] if ast.fired is not None else None
    return PopulationBounds(
        state=dict(state), outputs=outputs, fired=fired, values=table
    )


# -- outer fixed point: every population and boundary port --------------------------


def boundary_source_bound(boundary: Boundary) -> Interval:
    """An input boundary's outgoing bound, for targets (`RangeReport` has none)."""
    return _boundary_source_bound(boundary)


def _boundary_source_bound(boundary: Boundary) -> Interval:
    """An input boundary's outgoing bound: the declared `range=`, or "unknown" if none.

    `check_ranges` decides whether a missing range is an error.
    """
    if boundary.range is None:
        return Interval.unbounded((boundary.n,))
    lo, hi = boundary.range
    return Interval.of(np.full(boundary.n, lo), np.full(boundary.n, hi))


def _broadcast(value: Interval, n: int) -> Interval:
    return Interval(
        np.broadcast_to(value.lo, (n,)).copy(),
        np.broadcast_to(value.hi, (n,)).copy(),
    )


def _index_blocks(graph: PopulationGraph) -> dict[tuple[str, str], list[Block]]:
    index: dict[tuple[str, str], list[Block]] = {}
    for block in graph.blocks:
        index.setdefault((block.dst, block.dst_port), []).append(block)
    return index


def matrix_bound(stage: MatrixStage, source: Interval) -> Interval:
    """Interval CSR matvec.

    For a ``[0, 1]`` source this reduces to ``[sum min(Wij, 0), sum max(Wij, 0)]``.
    """
    lo = np.zeros(stage.n_out)
    hi = np.zeros(stage.n_out)
    indptr, indices, data = stage.indptr, stage.indices, stage.data
    for row in range(stage.n_out):
        start, stop = int(indptr[row]), int(indptr[row + 1])
        if start == stop:
            continue
        weights = data[start:stop]
        columns = indices[start:stop]
        zeroed = weights == 0  # avoid 0 * inf = nan; a zero weight contributes nothing
        with np.errstate(invalid="ignore"):
            left = np.where(zeroed, 0.0, weights * source.lo[columns])
            right = np.where(zeroed, 0.0, weights * source.hi[columns])
        lo[row] = float(np.sum(np.minimum(left, right)))
        hi[row] = float(np.sum(np.maximum(left, right)))
    if stage.bias is not None:
        lo = lo + stage.bias
        hi = hi + stage.bias
    return Interval(lo, hi)


_SpatialStage = Conv1dStage | Conv2dStage | SumPool2dStage | AvgPool2dStage


def spatial_matrix(stage: _SpatialStage, *, raw_sum: bool = False) -> MatrixStage:
    """A spatial stage as the equivalent sparse linear map, for bounding.

    Lets `matrix_bound` bound convolutions and pooling without a transfer function per
    stage kind. Used only at compile time.

    ``raw_sum=True`` sets every `AvgPool2dStage` weight to 1, giving the bound of the
    accumulated sum before the division by kernel area, which is what the fixed-point
    accumulator must hold. Other stage kinds are unaffected.
    """
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    n_in = int(np.prod(stage.in_shape))
    n_out = int(np.prod(stage.out_shape))
    bias: np.ndarray | None = None

    if isinstance(stage, (Conv1dStage, Conv2dStage)):
        channels_in = stage.in_shape[0]
        channels_out = stage.out_shape[0]
        per_group_in = channels_in // stage.groups
        per_group_out = channels_out // stage.groups
        if stage.bias is not None:
            bias = np.repeat(stage.bias, int(np.prod(stage.out_shape[1:])))
        if isinstance(stage, Conv1dStage):
            (length_in,) = stage.in_shape[1:]
            (length_out,) = stage.out_shape[1:]
            taps = stage.weight.shape[2]
            (stride,) = stage.stride
            ((pad_lo, _pad_hi),) = stage.padding
            (dilation,) = stage.dilation
            for channel in range(channels_out):
                first = (channel // per_group_out) * per_group_in
                for position in range(length_out):
                    row = channel * length_out + position
                    for offset in range(per_group_in):
                        base = (first + offset) * length_in
                        for tap in range(taps):
                            source = position * stride - pad_lo + tap * dilation
                            if 0 <= source < length_in:
                                rows.append(row)
                                cols.append(base + source)
                                data.append(
                                    float(stage.weight[channel, offset, tap])
                                )
        else:
            height_in, width_in = stage.in_shape[1:]
            height_out, width_out = stage.out_shape[1:]
            kernel_h, kernel_w = stage.weight.shape[2], stage.weight.shape[3]
            stride_h, stride_w = stage.stride
            (pad_h, _pad_h_hi), (pad_w, _pad_w_hi) = stage.padding
            dilation_h, dilation_w = stage.dilation
            plane_in, plane_out = height_in * width_in, height_out * width_out
            for channel in range(channels_out):
                first = (channel // per_group_out) * per_group_in
                for out_row in range(height_out):
                    for out_col in range(width_out):
                        row = channel * plane_out + out_row * width_out + out_col
                        for offset in range(per_group_in):
                            base = (first + offset) * plane_in
                            for tap_row in range(kernel_h):
                                src_row = (
                                    out_row * stride_h - pad_h + tap_row * dilation_h
                                )
                                if not 0 <= src_row < height_in:
                                    continue
                                for tap_col in range(kernel_w):
                                    src_col = (
                                        out_col * stride_w
                                        - pad_w
                                        + tap_col * dilation_w
                                    )
                                    if not 0 <= src_col < width_in:
                                        continue
                                    rows.append(row)
                                    cols.append(base + src_row * width_in + src_col)
                                    data.append(
                                        float(
                                            stage.weight[
                                                channel, offset, tap_row, tap_col
                                            ]
                                        )
                                    )
    else:
        channels, height_in, width_in = stage.in_shape
        _, height_out, width_out = stage.out_shape
        kernel_h, kernel_w = stage.kernel_size
        stride_h, stride_w = stage.stride
        (pad_h, _pad_h_hi), (pad_w, _pad_w_hi) = stage.padding
        plane_in, plane_out = height_in * width_in, height_out * width_out
        weight_value = (
            1.0 / (kernel_h * kernel_w)
            if isinstance(stage, AvgPool2dStage) and not raw_sum
            else 1.0
        )
        for channel in range(channels):
            base = channel * plane_in
            for out_row in range(height_out):
                for out_col in range(width_out):
                    row = channel * plane_out + out_row * width_out + out_col
                    for tap_row in range(kernel_h):
                        src_row = out_row * stride_h - pad_h + tap_row
                        if not 0 <= src_row < height_in:
                            continue
                        for tap_col in range(kernel_w):
                            src_col = out_col * stride_w - pad_w + tap_col
                            if not 0 <= src_col < width_in:
                                continue
                            rows.append(row)
                            cols.append(base + src_row * width_in + src_col)
                            data.append(weight_value)

    order = np.lexsort((cols, rows)) if rows else np.zeros(0, dtype=np.int64)
    rows_arr = np.asarray(rows, dtype=np.int64)[order]
    cols_arr = np.asarray(cols, dtype=np.int64)[order]
    data_arr = np.asarray(data, dtype=np.float64)[order]
    counts = (
        np.bincount(rows_arr, minlength=n_out) if n_out else np.zeros(0, dtype=np.int64)
    )
    indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return MatrixStage(
        n_out=n_out,
        n_in=n_in,
        indptr=indptr,
        indices=cols_arr,
        data=data_arr,
        bias=bias,
    )


_SPATIAL_STAGES = (Conv1dStage, Conv2dStage, SumPool2dStage, AvgPool2dStage)


def _apply_block(block: Block, source: Interval) -> Interval:
    """A block's contribution as an `(n_out,)`-shaped bound, before placement.

    Mirrors `ir/eval.py::_eval_block`. A `DelayStage` changes when a value is read,
    not its range, so it is skipped."""
    values = Interval(
        source.lo[block.src_offset : block.src_offset + block.n_in],
        source.hi[block.src_offset : block.src_offset + block.n_in],
    )
    for stage in block.stages:
        if isinstance(stage, MatrixStage):
            values = matrix_bound(stage, values)
        elif isinstance(stage, DelayStage):
            continue
        elif isinstance(stage, _SPATIAL_STAGES):
            values = matrix_bound(spatial_matrix(stage), values)
        else:
            raise NotImplementedError(  # pragma: no cover - exhaustive over Stage
                f"{type(stage).__name__} range propagation is not implemented"
            )
    return values


def _placed(values: Interval, block: Block, n: int) -> Interval:
    lo = np.zeros(n)
    hi = np.zeros(n)
    lo[block.dst_offset : block.dst_offset + block.n_out] = values.lo
    hi[block.dst_offset : block.dst_offset + block.n_out] = values.hi
    return Interval(lo, hi)


def _source_bound(
    block: Block,
    outputs: Mapping[str, Mapping[str, Interval]],
    boundary_in: Mapping[str, Interval],
    population_ids: frozenset[str],
) -> Interval:
    if block.src in population_ids:
        return outputs[block.src][block.src_port]
    return boundary_in[block.src]


def _gather_bound(
    dst: str,
    port: str,
    n: int,
    blocks_into: Mapping[tuple[str, str], Sequence[Block]],
    outputs: Mapping[str, Mapping[str, Interval]],
    boundary_in: Mapping[str, Interval],
    population_ids: frozenset[str],
) -> Interval:
    """The sum of every block into `(dst, port)`, as in `ir/eval.py`."""
    total = Interval.point(np.zeros(n))
    for block in blocks_into.get((dst, port), ()):
        source = _source_bound(block, outputs, boundary_in, population_ids)
        contribution = _apply_block(block, source)
        total = add(total, _placed(contribution, block, n))
    return total


@dataclass(frozen=True, slots=True)
class RangeReport:
    """Per-neuron bounds. Targets reduce them as needed (per population or per
    neuron)."""

    state: dict[str, dict[str, Interval]]
    outputs: dict[str, dict[str, Interval]]
    boundary_out: dict[str, Interval]
    #: Population id -> a bound per value of its executed AST, from the converged
    #: sweep. Used by the divide-by-zero check.
    values: dict[str, tuple[Interval, ...]] = field(default_factory=dict)


def infer_ranges(
    graph: PopulationGraph,
    *,
    asts: Mapping[str, PrimitiveDef] | None = None,
) -> RangeReport:
    """The outer fixed point over every population and boundary port.

    `asts` gives the AST each population will execute (for example after peephole);
    it defaults to ``Population.specialized``.
    """
    executed = asts or {p.id: p.specialized for p in graph.populations}
    population_ids = frozenset(p.id for p in graph.populations)
    blocks_into = _index_blocks(graph)
    boundary_in = {b.name: _boundary_source_bound(b) for b in graph.inputs()}

    outputs: dict[str, dict[str, Interval]] = {
        population.id: {
            name: Interval.empty((population.n,)) for name in population.out_ports
        }
        for population in graph.populations
    }
    state: dict[str, dict[str, Interval]] = {}

    plain_sweeps = graph.depth + _PLAIN_SWEEP_MARGIN
    total_sweeps = plain_sweeps + _MAX_WIDEN_SWEEPS
    converged = False
    values: dict[str, tuple[Interval, ...]] = {}
    for sweep in range(total_sweeps):
        combine = join if sweep < plain_sweeps else widen
        new_outputs: dict[str, dict[str, Interval]] = {}
        new_state: dict[str, dict[str, Interval]] = {}
        for population in graph.populations:
            ast = executed[population.id]
            input_bounds = {
                port: _gather_bound(
                    population.id, port, population.n, blocks_into, outputs,
                    boundary_in, population_ids,
                )
                for port in population.in_ports
            }
            param_bounds = {
                name: Interval.point(value) for name, value in population.params.items()
            }
            init_bounds = {
                name: Interval.point(population.init[name]) for name in ast.state_next
            }
            solved = solve_population(
                ast, params=param_bounds, inputs=input_bounds, init=init_bounds
            )
            new_state[population.id] = solved.state
            new_outputs[population.id] = {
                name: _broadcast(solved.outputs[name], population.n)
                for name in solved.outputs
            }
            values[population.id] = solved.values
        joined_outputs = {
            pid: {
                name: combine(outputs[pid][name], new_outputs[pid][name])
                for name in outputs[pid]
            }
            for pid in outputs
        }
        stable = all(
            _interval_equal(joined_outputs[pid][name], outputs[pid][name])
            for pid in outputs
            for name in outputs[pid]
        )
        outputs = joined_outputs
        state = new_state
        if stable:
            converged = True
            break
    if not converged:  # pragma: no cover - widening guarantees termination
        raise AssertionError(
            "range inference: graph fixed point did not converge even after widening"
        )

    boundary_out = {
        boundary.name: _gather_bound(
            boundary.name, boundary.port, boundary.n, blocks_into, outputs,
            boundary_in, population_ids,
        )
        for boundary in graph.outputs()
    }
    return RangeReport(
        state=state, outputs=outputs, boundary_out=boundary_out, values=values
    )


# -- word-length selection --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WordLength:
    w: int
    i: int
    f: int
    signed: bool


def _unsigned_bits(value: int) -> int:
    """Unsigned bits for non-negative ``value``; 0 needs 0 bits."""
    return value.bit_length()


def _negative_bits(value: int) -> int:
    """Magnitude bits (excluding sign) to reach down to ``value <= 0``.

    Not `_unsigned_bits(-value)`: ``-2**k`` fits in ``k`` magnitude bits plus sign.
    """
    if value == 0:
        return 0
    magnitude = -value
    bits = magnitude.bit_length()
    return bits - 1 if magnitude == (1 << (bits - 1)) else bits


def word_length(
    bound: Interval,
    *,
    frac_bits: int,
    max_width: int,
) -> WordLength:
    """The split: uniform fractional bits, per-value integer bits from `bound`.

    Sized from the quantized integers ``round(lo * 2**frac_bits)`` and
    ``round(hi * 2**frac_bits)`` with exact bit-length arithmetic. ``ceil(log2(x))``
    undercounts by one bit when an extreme is a power of two: 1.0 at ``frac_bits=8``
    quantizes to 256, which needs 9 bits.

    Exceeding ``max_width`` is an error, never a silent truncation.
    """
    lo = float(np.min(bound.lo))
    hi = float(np.max(bound.hi))
    if not (math.isfinite(lo) and math.isfinite(hi)):  # pragma: no cover - callers gate
        raise NircastError("internal", "word_length called on an unbounded interval")
    signed = lo < 0
    raw_hi = round(hi * (1 << frac_bits))
    raw_lo = round(lo * (1 << frac_bits))
    magnitude_bits = max(
        _unsigned_bits(max(raw_hi, 0)),
        _negative_bits(min(raw_lo, 0)) if signed else 0,
    )
    integer_bits = max(0, magnitude_bits - frac_bits)
    width = integer_bits + frac_bits + (1 if signed else 0)
    if width > max_width:
        raise NircastError(
            "max-width-exceeded",
            f"needs {integer_bits} integer bit(s) plus {frac_bits} fractional bit(s)"
            f"{' plus a sign bit' if signed else ''} = {width} total, exceeding "
            f"--max-width {max_width}",
        )
    return WordLength(w=width, i=integer_bits, f=frac_bits, signed=signed)


# -- range diagnostics -------------------------------------------------------------


def _finite(bound: Interval) -> bool:
    return bool(np.all(np.isfinite(bound.lo)) and np.all(np.isfinite(bound.hi)))


def assumed_bound(*, max_width: int, frac_bits: int) -> Interval:
    """The default bound for a state with no proof or declared range.

    The full signed range at ``max_width`` bits and ``frac_bits`` fractional bits:
    with ``i_max = max_width - frac_bits - 1``, the bound is
    ``[-2**i_max, 2**i_max - 2**-frac_bits]``. The upper end is one quantization step
    below ``2**i_max``, since ``2**i_max`` itself would need one more integer bit in
    `word_length`."""
    i_max = max_width - frac_bits - 1
    magnitude = float(2**i_max)
    step = float(2**-frac_bits)
    return Interval.of(-magnitude, magnitude - step)


def node_override_bound(population: Population, name: str) -> Interval:
    """`Population.range_override[name]` as a shape-``(n,)`` `Interval`.

    Missing entries default to ``(-inf, inf)`` per neuron, meaning no override. Always
    shape ``(n,)`` because callers slice it like the inferred bound."""
    lo, hi = population.range_override.get(
        name, (np.full(population.n, -np.inf), np.full(population.n, np.inf))
    )
    return Interval(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))


def escape_bound(
    decl: StateDecl, inferred: Interval, *, max_width: int, frac_bits: int,
    node_override: Interval | None = None,
) -> tuple[Interval, bool]:
    """The bound to size a register from, and whether it is assumed.

    An assumed bound is unproven, so the state needs a runtime saturating clip
    (`state_clip`). Precedence: a finite inferred bound (proven, never clipped), then
    the finite elements of ``node_override`` (a node-level `range=`), then a declared
    `range=`, then `assumed_bound`.

    ``node_override`` must be sliced to the shape of ``inferred``. An infinite element
    means that neuron has no override; overrides combine with the fallback
    elementwise."""
    if _finite(inferred):
        return inferred, False
    fallback = (
        Interval.of(decl.range[0], decl.range[1])
        if decl.range is not None
        else assumed_bound(max_width=max_width, frac_bits=frac_bits)
    )
    if node_override is not None:
        overridden = np.isfinite(node_override.lo) & np.isfinite(node_override.hi)
        if np.any(overridden):
            lo = np.where(overridden, node_override.lo, fallback.lo)
            hi = np.where(overridden, node_override.hi, fallback.hi)
            return Interval(lo, hi), True
    return fallback, True


#: Ops whose second operand is a divisor.
_DIVIDING_OPS = frozenset({"div", "floordiv", "mod"})


def _contains_zero(bound: Interval) -> bool:
    return bool(np.any((bound.lo <= 0) & (bound.hi >= 0)))


def _check_divide_by_zero(
    graph: PopulationGraph,
    report: RangeReport,
    executed: Mapping[str, PrimitiveDef],
) -> None:
    """The warning: a divisor whose inferred range contains zero.

    Runs in every domain, since division by zero fails at run time regardless of
    word length.
    """
    for population in graph.populations:
        ast = executed[population.id]
        values = report.values[population.id]
        for value_id, node in enumerate(ast.values):
            if node.op not in _DIVIDING_OPS:
                continue
            divisor = values[node.args[1]]
            if _contains_zero(divisor):
                span = ast.spans.get(value_id)
                emit(
                    "divide-by-zero-range",
                    f"population {population.id!r}: {node.op}'s divisor has inferred "
                    f"range [{float(np.min(divisor.lo))}, "
                    f"{float(np.max(divisor.hi))}], which contains zero",
                    span,
                    severity=Severity.WARNING,
                )


def _integer_bits(bound: Interval) -> int:
    """Integer bits for `bound`'s magnitude, excluding fractional and sign bits."""
    magnitude = float(max(np.max(np.abs(bound.lo)), np.max(np.abs(bound.hi))))
    return 0 if magnitude == 0 else max(0, math.ceil(math.log2(magnitude)))


def _check_multiply_widths(
    population_id: str,
    ast: PrimitiveDef,
    report: RangeReport,
    *,
    frac_bits: int,
    max_width: int,
) -> None:
    """`max-width-exceeded` for a multiply's product before truncation.

    The product of ``a * b`` needs ``i_a + i_b`` integer bits, ``2 * frac_bits``
    fractional bits, and a sign bit if either factor can be negative. Exceeding
    ``max_width`` is reported instead of letting the container wrap.
    """
    values = report.values[population_id]
    for node in ast.values:
        if node.op != "mul":
            continue
        a, b = (values[arg] for arg in node.args)
        if not (_finite(a) and _finite(b)):
            # Unboundedness is reported where it originates; a clipped state is
            # not modeled here.
            continue
        integer_bits = _integer_bits(a) + _integer_bits(b)
        signed = bool(np.any(a.lo < 0) or np.any(b.lo < 0))
        width = integer_bits + 2 * frac_bits + (1 if signed else 0)
        if width > max_width:
            emit(
                "max-width-exceeded",
                f"population {population_id!r}: a multiply's product needs "
                f"{integer_bits} integer bit(s) plus {2 * frac_bits} fractional "
                f"bit(s){' plus a sign bit' if signed else ''} = {width} total "
                f"before truncation, exceeding --max-width {max_width}",
                severity=Severity.ERROR,
            )


#: Accumulator description per stage kind, for `max-width-exceeded` messages.
_ACCUMULATOR_NAME = {
    "MatrixStage": "a connection matrix's accumulated row",
    "Conv1dStage": "a convolution's accumulated output element",
    "Conv2dStage": "a convolution's accumulated output element",
    "SumPool2dStage": "a pooling window's accumulated sum",
    "AvgPool2dStage": "a pooling window's accumulated (pre-division) sum",
}


def _is_generic_fixed_destination(
    graph: PopulationGraph,
    executed: Mapping[str, PrimitiveDef],
    population_ids: frozenset[str],
    name: str,
) -> bool:
    """Whether vertex ``name`` (population or boundary) uses generic ``fixed<w,f>``.

    Must agree with `_port_realization`/`_output_source_realization` in
    `targets/python/lower.py`; duplicated because `analysis/` cannot import targets.

    A population is generic unless native-integer; a boundary with a ``dtype`` is
    generic if real. An output boundary without a ``dtype`` takes the answer of the
    block feeding it. The recursion is one step deep, because a block source is
    always a population or an input boundary.
    """
    if name in population_ids:
        return not is_native_integer(executed[name])
    boundary = graph.by_boundary.get(name)
    if boundary is None:
        return False
    if boundary.dtype is not None:
        return boundary.dtype is DType.REAL
    for block in graph.blocks:
        if block.dst == name:
            return _is_generic_fixed_destination(
                graph, executed, population_ids, block.src
            )
    return False


def _check_matrix_widths(
    graph: PopulationGraph,
    report: RangeReport,
    *,
    executed: Mapping[str, PrimitiveDef],
    frac_bits: int,
    max_width: int,
) -> None:
    """`max-width-exceeded` for each block stage's accumulator before truncation.

    Only applies when ``frac_bits > 0``. Uses `matrix_bound`'s per-row bound on the
    final accumulated value rather than a per-term worst case: two's-complement
    wraparound addition is exact as long as the final sum fits, so cancelling terms
    are not over-rejected.

    Matrix and convolution stages accumulate at the input scale plus the weight scale
    (up to ``2f``). Pooling has no multiply and accumulates at the input scale; for
    `AvgPool2dStage` the pre-division sum (``raw_sum=True``) is checked, since the
    division happens after accumulation.

    One walk propagates the real-valued bound stage by stage as `_apply_block` does,
    so each stage is checked against the previous stage's output bound, matching how
    the targets lower each stage with its own quantized weights and shift.
    """
    if not frac_bits:
        return
    population_ids = frozenset(p.id for p in graph.populations)
    boundary_in = {b.name: _boundary_source_bound(b) for b in graph.inputs()}
    for block in graph.blocks:
        dst_generic = _is_generic_fixed_destination(
            graph, executed, population_ids, block.dst
        )
        # A native-integer destination has integer weights; its accumulator is wider
        # than its result only when the input is at scale `f` (`ir/scale.py`).
        weight_scale = int(dst_generic)
        if not dst_generic and not _is_generic_fixed_destination(
            graph, executed, population_ids, block.src
        ):
            continue
        source = _source_bound(block, report.outputs, boundary_in, population_ids)
        values = Interval(
            source.lo[block.src_offset : block.src_offset + block.n_in],
            source.hi[block.src_offset : block.src_offset + block.n_in],
        )
        # An integer source contributes no fractional bits, so its first weighted
        # stage accumulates at `f`, not `2f` (`ir/scale.py`).
        input_scale = int(
            _is_generic_fixed_destination(graph, executed, population_ids, block.src)
        )
        for stage in block.stages:
            if isinstance(stage, DelayStage):
                continue
            if isinstance(stage, MatrixStage):
                accumulated = matrix_bound(stage, values)
                _check_accumulator_width(
                    block, stage, accumulated, scale=input_scale + weight_scale,
                    frac_bits=frac_bits, max_width=max_width,
                )
                values = accumulated
                input_scale = weight_scale
            elif isinstance(stage, (Conv1dStage, Conv2dStage)):
                accumulated = matrix_bound(spatial_matrix(stage), values)
                _check_accumulator_width(
                    block, stage, accumulated, scale=input_scale + weight_scale,
                    frac_bits=frac_bits, max_width=max_width,
                )
                values = accumulated
                input_scale = weight_scale
            elif isinstance(stage, (SumPool2dStage, AvgPool2dStage)):
                raw = matrix_bound(spatial_matrix(stage, raw_sum=True), values)
                _check_accumulator_width(
                    block, stage, raw, scale=input_scale, frac_bits=frac_bits,
                    max_width=max_width,
                )
                # The next stage sees the averaged output, not the raw sum.
                values = matrix_bound(spatial_matrix(stage), values)
            else:  # pragma: no cover - exhaustive over Stage
                raise NotImplementedError(
                    f"{type(stage).__name__} width checking is not implemented"
                )


#: Ops that are scale-correct only when all operands share one fixed-point scale.
#: ``mul`` is absent: scaling a real by an integer or bool is exact at scale `f`.
_SAME_SCALE_OPS = frozenset(
    {"add", "sub", "min", "max", "clamp", "lt", "le", "gt", "ge", "eq", "ne", "select"}
)


def _check_mixed_scale(
    graph: PopulationGraph, executed: Mapping[str, PrimitiveDef]
) -> None:
    """Refuse a runtime int/bool value mixed with a real in an op that needs one scale.

    Under generic `fixed<w,f>` a real is stored times `2**f` and an integer-typed value
    is not, so ``real + int`` adds the integer unscaled (``self.a + 1`` adds
    ``1/2**f``). Mixed literals are widened when the primitive is built
    (`Builder._widen_literals`); a runtime int/bool has no safe implicit conversion, so
    it is an error. Native-integer populations have no reals and are skipped.
    """
    for population in graph.populations:
        ast = executed[population.id]
        if is_native_integer(ast):
            continue
        for node in ast.values:
            if node.op not in _SAME_SCALE_OPS:
                continue
            operands = node.args[1:] if node.op == "select" else node.args
            kinds = [ast.values[i].type for i in operands]
            if DType.REAL in kinds and any(k is not DType.REAL for k in kinds):
                emit(
                    "mixed-scale-operand",
                    f"population {population.id!r}: {node.op} mixes a real with a "
                    f"runtime int/bool value; under domain 'fixed' the integer is not "
                    f"rescaled by 2**frac_bits, so the result is wrong. Write the "
                    f"integer as a real (e.g. `1.0 if fired else 0.0`) or compare "
                    f"against a real",
                    severity=Severity.ERROR,
                )


def _check_accumulator_width(
    block: Block,
    stage: MatrixStage | Conv1dStage | Conv2dStage | SumPool2dStage | AvgPool2dStage,
    values: Interval,
    *,
    scale: int,
    frac_bits: int,
    max_width: int,
) -> None:
    """`max-width-exceeded` for one stage's accumulator.

    ``scale`` is the number of ``frac_bits`` factors in the accumulator: up to 2 for a
    multiply-accumulate, 1 for a pooling sum."""
    if not _finite(values):
        # Unboundedness is reported where it originates.
        return
    integer_bits = _integer_bits(values)
    signed = bool(np.any(values.lo < 0))
    fractional = scale * frac_bits
    width = integer_bits + fractional + (1 if signed else 0)
    if width > max_width:
        name = _ACCUMULATOR_NAME[type(stage).__name__]
        emit(
            "max-width-exceeded",
            f"population {block.dst!r}: {name} (block {block.src}:{block.src_port} "
            f"-> {block.dst}:{block.dst_port}) needs {integer_bits} integer bit(s) "
            f"plus {fractional} fractional bit(s)"
            f"{' plus a sign bit' if signed else ''} = {width} total before "
            f"truncation, exceeding --max-width {max_width}",
            severity=Severity.ERROR,
        )


def check_delay_placement(graph: PopulationGraph) -> None:
    """Reject a self-loop through a biased matrix followed by a non-uniform delay.

    Such a block has no sound placement. Unretimed, it reads the population's
    current-timestep output before it is computed. Retiming the delay before the
    matrix is impossible when the delay is non-uniform, since delay is indexed by
    output on one side of a matrix and by input on the other (see
    `passes/normalize/fuse.py::_retime`).

    `_retime` leaves this shape alone because it is user input, not a compiler
    invariant violation; this check reports it. It runs in every domain.
    """
    with collect() as diagnostics:
        for block in graph.blocks:
            if block.src != block.dst:
                continue
            stages = block.stages
            for position in range(len(stages) - 1):
                matrix, delay = stages[position], stages[position + 1]
                if not isinstance(matrix, MatrixStage) or not isinstance(
                    delay, DelayStage
                ):
                    continue
                if matrix.bias is None:
                    continue
                values = delay.delay
                if not values.size or bool(np.all(values == values[0])):
                    continue
                emit(
                    "unsound-delay-placement",
                    f"population {block.src!r} feeds itself through a biased "
                    f"matrix with a non-uniform delay (block "
                    f"{block.src}:{block.src_port} -> {block.dst}:{block.dst_port}) "
                    f"— no placement is sound: 'post' reads the population's own "
                    f"current-timestep output before that timestep computes it, and "
                    f"a non-uniform delay cannot retime past a matrix (delay is "
                    f"indexed by output on one side, by input on the other)",
                    severity=Severity.ERROR,
                )
    raise_if_errors(diagnostics)


def check_ranges(
    graph: PopulationGraph,
    report: RangeReport,
    *,
    asts: Mapping[str, PrimitiveDef] | None = None,
    domain: str,
    frac_bits: int,
    max_width: int,
) -> None:
    """The range-inference diagnostics, reported all at once.

    The `range=` consistency check and the divide-by-zero warning run in every
    domain. Missing boundary ranges or dtypes and width overflows are checked only
    when ``domain != "float64"``, since `float64` needs no word length.

    An unbounded state falls back to `assumed_bound` with ``warning[assumed-bound]``.
    An input boundary without ``dtype``/``range`` is an error, because a boundary is
    the interface to whatever drives the network and should not be guessed.
    """
    executed = asts or {p.id: p.specialized for p in graph.populations}
    needs_width = domain != "float64"

    with collect() as diagnostics:
        for population in graph.populations:
            ast = executed[population.id]
            for decl in ast.state:
                inferred = report.state[population.id][decl.name]
                if decl.range is not None:
                    declared = Interval.of(decl.range[0], decl.range[1])
                    if inferred.disjoint_from(declared):
                        emit(
                            "range-violated",
                            f"population {population.id!r}: state {decl.name!r} "
                            f"declares range={decl.range!r}, but interval analysis "
                            f"proves it can reach [{float(np.min(inferred.lo))}, "
                            f"{float(np.max(inferred.hi))}]",
                            severity=Severity.ERROR,
                        )
                # Node-level overrides get the same check. Unoverridden slots are
                # infinite and never disjoint, so no masking is needed.
                node_override = node_override_bound(population, decl.name)
                if inferred.disjoint_from(node_override):
                    overridden = np.isfinite(node_override.lo) & np.isfinite(
                        node_override.hi
                    )
                    emit(
                        "range-violated",
                        f"population {population.id!r}: state {decl.name!r} "
                        f"declares a node-level range "
                        f"[{float(np.min(node_override.lo[overridden]))}, "
                        f"{float(np.max(node_override.hi[overridden]))}] on at "
                        f"least one member, but interval analysis proves it can "
                        f"reach [{float(np.min(inferred.lo))}, "
                        f"{float(np.max(inferred.hi))}]",
                        severity=Severity.ERROR,
                    )

        _check_divide_by_zero(graph, report, executed)

        if needs_width:
            for boundary in graph.inputs():
                # Report `dtype` and `range` separately; each is its own fix.
                missing = [
                    name
                    for name, value in (
                        ("dtype", boundary.dtype), ("range", boundary.range),
                    )
                    if value is None
                ]
                if missing:
                    emit(
                        "unbounded-boundary",
                        f"input {boundary.name!r} declares no "
                        f"{'/'.join(missing)}=, and domain {domain!r} needs a word "
                        f"length; declare (shape, dtype, range) on this boundary",
                        severity=Severity.ERROR,
                    )

            for population in graph.populations:
                ast = executed[population.id]
                # A native-integer population has no fractional bits regardless of
                # `--frac-bits`.
                pop_frac_bits = 0 if is_native_integer(ast) else frac_bits
                for decl in ast.state:
                    inferred = report.state[population.id][decl.name]
                    node_override = node_override_bound(population, decl.name)
                    escape, assumed = escape_bound(
                        decl, inferred,
                        max_width=max_width, frac_bits=pop_frac_bits,
                        node_override=node_override,
                    )
                    # Every neuron overridden: nothing was assumed, so no warning.
                    covered_by_override = bool(
                        np.all(np.isfinite(node_override.lo))
                        and np.all(np.isfinite(node_override.hi))
                    )
                    if assumed and decl.range is None and not covered_by_override:
                        # Nothing declared for at least some neurons, so the default
                        # bound was used.
                        emit(
                            "assumed-bound",
                            f"state {decl.name!r} of {population.id!r} has no "
                            f"provable bound (no leak) and no declared range=; "
                            f"assuming [{float(np.min(escape.lo))}, "
                            f"{float(np.max(escape.hi))}] from --max-width "
                            f"{max_width}/--frac-bits {pop_frac_bits}; declare "
                            f"range= for a tighter, checked bound",
                            severity=Severity.WARNING,
                        )
                    try:
                        word_length(
                            escape, frac_bits=pop_frac_bits, max_width=max_width
                        )
                    except NirxError as error:
                        emit(error.code, error.message, severity=Severity.ERROR)

                _check_multiply_widths(
                    population.id, ast, report, frac_bits=pop_frac_bits,
                    max_width=max_width,
                )

            _check_matrix_widths(
                graph, report, executed=executed, frac_bits=frac_bits,
                max_width=max_width,
            )
            _check_mixed_scale(graph, executed)

    raise_if_errors(diagnostics)
