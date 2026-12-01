"""The reference evaluator: executable semantics for a `PopulationGraph`.

Every target is checked against this. It is intentionally naive (a per-neuron walk
through `primitives.interp.step`, scalar CSR gathers, conv/pool as index loops) and
shares no code with the numpy kernels, so differential testing catches kernel bugs.

Each timestep rotates every history buffer, writes the input boundaries, then runs
populations in level order. A block reads its source at depth `d`; slot 1 holds `t-1`
whether or not the source has run this sweep, and a depth-0 read requires the source
to have run, which `_History.read` checks.

Delay is read at the head of a pipeline: a leading `DelayStage` (axonal) or a leading
`MatrixStage` with `delays` (synaptic). A `DelayStage` anywhere else buffers the
block's currents in a buffer owned here.

Values are Python floats; `interp.step` coerces to each declared dtype. Everything is
`float64`; numeric domains are a target concern.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from nirx.primitives.interp import step as step_primitive
from nirx.primitives.ops import Literal, coerce_literal
from numpy.typing import ArrayLike

from nircast.diagnostics import NircastError
from nircast.ir.populations import (
    AvgPool2dStage,
    Block,
    Conv1dStage,
    Conv2dStage,
    DelayStage,
    MatrixStage,
    Population,
    PopulationGraph,
    Stage,
    SumPool2dStage,
)
from nircast.ir.verify import VerifyError

__all__ = ["Evaluator"]

#: One timestep's drive: a mapping keyed by input boundary name, or a bare array when
#: the graph has exactly one input.
Frame = Mapping[str, ArrayLike] | ArrayLike

#: A whole run's drive: the same, with time on the first axis.
Drive = Mapping[str, ArrayLike] | ArrayLike


# -- history ---------------------------------------------------------------------------


class _History:
    """A rotating buffer of past frames for one `(vertex, port)`.

    Depth `d` is the frame produced `d` timesteps ago. The buffer is one slot deeper
    than the deepest read, so rotation never discards a frame still needed.

    Frames before the run are zeros, matching delay registers that reset to 0.
    """

    __slots__ = ("frames", "head", "label", "n", "written")

    def __init__(self, label: str, n: int, depth: int) -> None:
        self.label = label
        self.n = n
        self.frames = [[0.0] * n for _ in range(depth + 1)]
        self.head = 0
        self.written = False

    def rotate(self) -> None:
        """Advance a timestep. The slot being reused is cleared and marked unwritten."""
        self.head = (self.head + 1) % len(self.frames)
        frame = self.frames[self.head]
        for index in range(self.n):
            frame[index] = 0.0
        self.written = False

    def write(self, values: Sequence[float]) -> None:
        self.frames[self.head][:] = values
        self.written = True

    def read(self, depth: int) -> list[float]:
        """The whole frame at `depth`.

        A depth-0 read before this vertex has written means the consumer ran before its
        producer, a scheduling bug that would otherwise silently lag one timestep. It
        raises `VerifyError`.
        """
        if depth == 0 and not self.written:
            raise VerifyError(
                f"{self.label} was read at depth 0 before it was written this "
                f"timestep; levelization is supposed to make that impossible"
            )
        return self.frames[(self.head - depth) % len(self.frames)]

    def at(self, depth: int, index: int) -> float:
        return self.read(depth)[index]


# -- the evaluator ---------------------------------------------------------------------


class Evaluator:
    """Runs a `PopulationGraph`, one timestep at a time, at batch 1.

    The methods mirror the runtime API so one differential test can drive a target and
    the reference. There is no batch axis, probe set or build mode.

    ``seed`` is fixed at construction (drawn from entropy if not given) and `reset`
    rebuilds the generator from it. A seeded run is repeatable, but random draws are
    not promised to match any target.
    """

    def __init__(self, graph: PopulationGraph, *, seed: int | None = None) -> None:
        self.graph = graph
        self._seed = (
            int(np.random.default_rng().integers(0, 2**63))
            if seed is None
            else int(seed)
        )

        self._populations = graph.populations
        self._inputs = graph.inputs()
        self._outputs = graph.outputs()
        self._input_names = frozenset(boundary.name for boundary in self._inputs)

        self._blocks_into: dict[str, list[int]] = {}
        for index, block in enumerate(graph.blocks):
            self._blocks_into.setdefault(block.dst, []).append(index)

        self._params = {
            population.id: _per_neuron_params(population)
            for population in self._populations
        }

        self._history: dict[tuple[str, str], _History] = {}
        for boundary in self._inputs:
            self._make_history(boundary.name, boundary.port, boundary.n)
        for population in self._populations:
            for port in population.out_ports:
                self._make_history(population.id, port, population.n)

        self._state: dict[str, dict[str, list[Literal]]] = {}
        self._post: dict[tuple[int, int], _History] = {}
        self.reset()

    # -- setup ---------------------------------------------------------------------

    def _make_history(self, vertex: str, port: str, n: int) -> None:
        depth = self.graph.history_depth(vertex)
        self._history[vertex, port] = _History(f"{vertex}:{port}", n, depth)

    # -- lifecycle -----------------------------------------------------------------

    @property
    def seed(self) -> int:
        """The seed this run is reproducible from, drawn if the caller gave none."""
        return self._seed

    @property
    def t(self) -> int:
        """Timesteps executed since the last `reset`."""
        return self._t

    def reset(self, seed: int | None = None) -> None:
        """Return to `t = 0`: cleared registers, cleared history, reseeded generator.

        Passing ``seed`` reseeds; omitting it restarts the current seed's stream.
        """
        if seed is not None:
            self._seed = int(seed)
        self._t = 0
        self._rng = np.random.default_rng(self._seed)
        self._state = {
            population.id: _initial_state(population)
            for population in self._populations
        }
        for history in self._history.values():
            history.frames = [[0.0] * history.n for _ in history.frames]
            history.head = 0
            history.written = False
        self._post.clear()

    @property
    def state(self) -> dict[str, dict[str, tuple[Literal, ...]]]:
        """Committed registers, as `{population id: {state name: n values}}`.

        Keyed by population id rather than user node names; intended for tests.
        """
        return {
            population_id: {name: tuple(values) for name, values in registers.items()}
            for population_id, registers in self._state.items()
        }

    # -- running -------------------------------------------------------------------

    def step(self, inputs: Frame | None = None) -> dict[str, list[float]]:
        """One timestep. Returns each output boundary's values.

        Never resets; state persists across calls.
        """
        supplied = self._normalize_inputs(inputs)

        for history in self._history.values():
            history.rotate()
        for buffer in self._post.values():
            buffer.rotate()

        for boundary in self._inputs:
            self._history[boundary.name, boundary.port].write(supplied[boundary.name])

        for population in self._populations:
            self._run_population(population)

        outputs = {
            boundary.name: self._gather(boundary.name, boundary.port, boundary.n)
            for boundary in self._outputs
        }
        self._t += 1
        return outputs

    def run(
        self,
        inputs: Drive | None = None,
        *,
        reset: bool,
        # Named `T` to match the runtime API.
        T: int | None = None,
        seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        """`T` timesteps, returning `(T, n)` arrays keyed by output boundary name.

        ``reset`` is required and keyword-only, as in the runtime API, because state
        persisting across inferences is a supported use and must be chosen explicitly.

        ``T`` defaults to the inputs' first axis and is needed only for a graph with no
        driven input.

        ``seed`` reseeds and requires ``reset``.
        """
        length = T
        if seed is not None and not reset:
            raise NircastError(
                "unsupported-option",
                "seed= without reset=True would reseed mid-run",
            )
        frames = self._normalize_run_inputs(inputs, length)
        total = len(frames)
        if reset:
            self.reset(seed=seed)

        recorded: dict[str, list[list[float]]] = {
            boundary.name: [] for boundary in self._outputs
        }
        for frame in frames:
            produced = self.step(frame)
            for name, values in produced.items():
                recorded[name].append(values)
        return {
            name: np.array(rows, dtype=float).reshape(total, -1)
            for name, rows in recorded.items()
        }

    # -- input handling ------------------------------------------------------------

    def _normalize_inputs(self, inputs: Frame | None) -> dict[str, list[float]]:
        """One timestep's drive, keyed and length-checked against the boundaries.

        A bare sequence is accepted when the graph has exactly one input. Shapes are
        matched by element count, so a `(2, 8, 8)` boundary accepts a flat array.
        """
        if inputs is None:
            inputs = {}
        if not isinstance(inputs, Mapping):
            if len(self._inputs) != 1:
                raise NircastError(
                    "unknown-boundary",
                    f"a bare array is only accepted when the graph has exactly one "
                    f"input; this one has {len(self._inputs)}",
                )
            inputs = {self._inputs[0].name: inputs}

        unknown = sorted(set(inputs) - self._input_names)
        if unknown:
            known = ", ".join(sorted(self._input_names)) or "none"
            raise NircastError(
                "unknown-boundary",
                f"{unknown[0]!r} is not an input of this graph; it has {known}",
            )

        frame: dict[str, list[float]] = {}
        for boundary in self._inputs:
            if boundary.name not in inputs:
                raise NircastError(
                    "unknown-boundary",
                    f"no values supplied for input {boundary.name!r}",
                )
            supplied = np.asarray(inputs[boundary.name]).ravel()
            values = [float(value) for value in supplied]
            if len(values) != boundary.n:
                raise NircastError(
                    "shape-mismatch",
                    f"input {boundary.name!r} takes {boundary.n} values "
                    f"({boundary.shape}); {len(values)} supplied",
                )
            frame[boundary.name] = values
        return frame

    def _normalize_run_inputs(
        self, inputs: Drive | None, steps: int | None
    ) -> list[dict[str, list[float]]]:
        if inputs is None:
            inputs = {}
        if not isinstance(inputs, Mapping):
            if len(self._inputs) != 1:
                raise NircastError(
                    "unknown-boundary",
                    f"a bare array is only accepted when the graph has exactly one "
                    f"input; this one has {len(self._inputs)}",
                )
            inputs = {self._inputs[0].name: np.asarray(inputs)}

        lengths = {
            name: int(np.asarray(array).shape[0]) for name, array in inputs.items()
        }
        if len(set(lengths.values())) > 1:
            spelled = ", ".join(f"{name}={n}" for name, n in sorted(lengths.items()))
            raise NircastError(
                "shape-mismatch", f"inputs disagree about how many timesteps: {spelled}"
            )

        total = next(iter(lengths.values()), None)
        if total is None:
            if steps is None:
                raise NircastError(
                    "missing-steps",
                    "this graph has no driven input, so run() needs T=",
                )
            total = steps
        elif steps is not None and steps != total:
            raise NircastError(
                "shape-mismatch",
                f"T={steps} disagrees with the {total} timesteps supplied",
            )

        return [
            self._normalize_inputs(
                {name: np.asarray(array)[index] for name, array in inputs.items()}
            )
            for index in range(total)
        ]

    # -- one population ------------------------------------------------------------

    def _run_population(self, population: Population) -> None:
        ast = population.specialized
        n = population.n
        gathered = {
            port: self._gather(population.id, port, n)
            for port in population.in_ports
        }
        registers = self._state[population.id]
        params = self._params[population.id]
        taps = ast.rng_taps

        produced = {port: [0.0] * n for port in population.out_ports}
        for index in range(n):
            result = step_primitive(
                ast,
                params=params[index],
                state={name: values[index] for name, values in registers.items()},
                inputs={port: gathered[port][index] for port in gathered},
                rng=[float(self._rng.random()) for _ in range(taps)],
            )
            for name, value in result.state.items():
                registers[name][index] = value
            for port, value in result.outputs.items():
                produced[port][index] = float(value)

        for port, values in produced.items():
            self._history[population.id, port].write(values)

    def _gather(self, vertex: str, port: str, n: int) -> list[float]:
        """Every block targeting `(vertex, port)`, summed.

        NIR fan-in is summed elementwise.
        """
        total = [0.0] * n
        for index in self._blocks_into.get(vertex, ()):
            block = self.graph.blocks[index]
            if block.dst_port != port:
                continue
            values = self._eval_block(index, block)
            offset = block.dst_offset
            for position, value in enumerate(values):
                total[offset + position] += value
        return total

    # -- one block -----------------------------------------------------------------

    def _eval_block(self, index: int, block: Block) -> list[float]:
        """A block's contribution, as `n_out` values before placement.

        The history read is fused into the pipeline head, since history-reading delays
        only appear first.
        """
        stages = block.stages
        head = stages[0] if stages else None
        if isinstance(head, DelayStage):
            values = self._read_axonal(block, head)
            rest: Iterable[tuple[int, Stage]] = enumerate(stages[1:], start=1)
        elif isinstance(head, MatrixStage) and head.delays is not None:
            values = self._matvec_synaptic(block, head)
            rest = enumerate(stages[1:], start=1)
        else:
            values = list(self._source_frame(block))
            rest = enumerate(stages)

        for position, stage in rest:
            values = self._apply(index, position, stage, values)
        return values

    def _source_frame(self, block: Block) -> list[float]:
        frame = self._history[block.src, block.src_port].read(0)
        return frame[block.src_offset : block.src_offset + block.n_in]

    def _read_axonal(self, block: Block, stage: DelayStage) -> list[float]:
        """Axonal delay: one depth per presynaptic neuron."""
        history = self._history[block.src, block.src_port]
        offset = block.src_offset
        return [
            history.at(int(depth), offset + index)
            for index, depth in enumerate(stage.delay)
        ]

    def _matvec_synaptic(self, block: Block, stage: MatrixStage) -> list[float]:
        """Per-connection delay: the depth participates in the index space.

        ``sum_j W[i, j] * s_j(t - d[i, j])``, summed in stored CSR order (sorted by
        ``(column, delay)``), so summation order is fixed by the IR.
        """
        history = self._history[block.src, block.src_port]
        offset = block.src_offset
        indptr, indices, data, delays = (
            stage.indptr,
            stage.indices,
            stage.data,
            stage.delays,
        )
        assert delays is not None
        out = [0.0] * stage.n_out
        for row in range(stage.n_out):
            total = 0.0 if stage.bias is None else float(stage.bias[row])
            for entry in range(int(indptr[row]), int(indptr[row + 1])):
                total += float(data[entry]) * history.at(
                    int(delays[entry]), offset + int(indices[entry])
                )
            out[row] = total
        return out

    def _apply(
        self, index: int, position: int, stage: Stage, values: list[float]
    ) -> list[float]:
        match stage:
            case MatrixStage():
                return _matvec(stage, values)
            case DelayStage():
                return self._delay_currents(index, position, stage, values)
            case Conv1dStage():
                return _conv1d(stage, values)
            case Conv2dStage():
                return _conv2d(stage, values)
            case SumPool2dStage():
                return _pool2d(stage, values, average=False)
            case AvgPool2dStage():
                return _pool2d(stage, values, average=True)
        raise VerifyError(  # pragma: no cover - the union is closed
            f"{type(stage).__name__} is not a stage the evaluator knows about"
        )

    def _delay_currents(
        self, index: int, position: int, stage: DelayStage, values: list[float]
    ) -> list[float]:
        """A `post` delay, buffering this block's currents.

        Occurs where retiming could not move the delay before a matrix (a bias or a
        non-uniform delay). The buffer belongs to the block.
        """
        key = (index, position)
        buffer = self._post.get(key)
        if buffer is None:
            buffer = _History(
                f"block {index} stage {position}", len(values), stage.max_delay
            )
            self._post[key] = buffer
        buffer.write(values)
        return [
            buffer.at(int(depth), element)
            for element, depth in enumerate(stage.delay)
        ]


# -- stage kernels ---------------------------------------------------------------------


def _matvec(stage: MatrixStage, values: Sequence[float]) -> list[float]:
    """CSR by destination row, accumulated as a Python float.

    A plain loop, independent of the numpy kernels it checks. Empty rows need no
    padding here.
    """
    indptr, indices, data = stage.indptr, stage.indices, stage.data
    out = [0.0] * stage.n_out
    for row in range(stage.n_out):
        total = 0.0 if stage.bias is None else float(stage.bias[row])
        for entry in range(int(indptr[row]), int(indptr[row + 1])):
            total += float(data[entry]) * values[int(indices[entry])]
        out[row] = total
    return out


def _conv1d(stage: Conv1dStage, values: Sequence[float]) -> list[float]:
    """Cross-correlation, C-order, per-channel bias.

    Only the low padding is used; the high padding is already reflected in
    ``out_shape``.
    """
    channels_in, length_in = stage.in_shape
    channels_out, length_out = stage.out_shape
    taps = stage.weight.shape[2]
    (stride,) = stage.stride or (1,)
    ((pad_lo, _pad_hi),) = stage.padding or ((0, 0),)
    (dilation,) = stage.dilation or (1,)
    per_group_in = channels_in // stage.groups
    per_group_out = channels_out // stage.groups
    weight = stage.weight

    out = [0.0] * (channels_out * length_out)
    for channel in range(channels_out):
        first = (channel // per_group_out) * per_group_in
        bias = 0.0 if stage.bias is None else float(stage.bias[channel])
        for position in range(length_out):
            total = bias
            for offset in range(per_group_in):
                base = (first + offset) * length_in
                for tap in range(taps):
                    source = position * stride - pad_lo + tap * dilation
                    if 0 <= source < length_in:
                        total += float(weight[channel, offset, tap]) * values[
                            base + source
                        ]
            out[channel * length_out + position] = total
    return out


def _conv2d(stage: Conv2dStage, values: Sequence[float]) -> list[float]:
    """Cross-correlation, NCHW, C-order linearization, per-channel bias.

    No kernel flip: PyTorch's `Conv2d` is a cross-correlation and NIR follows it. A
    wrong flip shows up only as poor accuracy.
    """
    channels_in, height_in, width_in = stage.in_shape
    channels_out, height_out, width_out = stage.out_shape
    kernel_h, kernel_w = stage.weight.shape[2], stage.weight.shape[3]
    stride_h, stride_w = stage.stride or (1, 1)
    (pad_h, _pad_h_hi), (pad_w, _pad_w_hi) = stage.padding or ((0, 0), (0, 0))
    dilation_h, dilation_w = stage.dilation or (1, 1)
    per_group_in = channels_in // stage.groups
    per_group_out = channels_out // stage.groups
    weight = stage.weight
    plane_in = height_in * width_in
    plane_out = height_out * width_out

    out = [0.0] * (channels_out * plane_out)
    for channel in range(channels_out):
        first = (channel // per_group_out) * per_group_in
        bias = 0.0 if stage.bias is None else float(stage.bias[channel])
        for row in range(height_out):
            for column in range(width_out):
                total = bias
                for offset in range(per_group_in):
                    base = (first + offset) * plane_in
                    for tap_row in range(kernel_h):
                        source_row = row * stride_h - pad_h + tap_row * dilation_h
                        if not 0 <= source_row < height_in:
                            continue
                        for tap_column in range(kernel_w):
                            source_column = (
                                column * stride_w - pad_w + tap_column * dilation_w
                            )
                            if not 0 <= source_column < width_in:
                                continue
                            total += float(
                                weight[channel, offset, tap_row, tap_column]
                            ) * values[base + source_row * width_in + source_column]
                out[channel * plane_out + row * width_out + column] = total
    return out


def _pool2d(
    stage: SumPool2dStage | AvgPool2dStage, values: Sequence[float], *, average: bool
) -> list[float]:
    """Sum or mean over a window, zero-padded.

    The average divides by the full kernel area, padding included (PyTorch's
    `count_include_pad=True` default).
    """
    channels, height_in, width_in = stage.in_shape
    _, height_out, width_out = stage.out_shape
    kernel_h, kernel_w = stage.kernel_size or (1, 1)
    stride_h, stride_w = stage.stride or (kernel_h, kernel_w)
    (pad_h, _pad_h_hi), (pad_w, _pad_w_hi) = stage.padding or ((0, 0), (0, 0))
    plane_in = height_in * width_in
    plane_out = height_out * width_out
    divisor = float(kernel_h * kernel_w)

    out = [0.0] * (channels * plane_out)
    for channel in range(channels):
        base = channel * plane_in
        for row in range(height_out):
            for column in range(width_out):
                total = 0.0
                for tap_row in range(kernel_h):
                    source_row = row * stride_h - pad_h + tap_row
                    if not 0 <= source_row < height_in:
                        continue
                    for tap_column in range(kernel_w):
                        source_column = column * stride_w - pad_w + tap_column
                        if not 0 <= source_column < width_in:
                            continue
                        total += values[base + source_row * width_in + source_column]
                out[channel * plane_out + row * width_out + column] = (
                    total / divisor if average else total
                )
    return out


# -- population setup ------------------------------------------------------------------


def _per_neuron_params(population: Population) -> list[dict[str, Literal]]:
    """One parameter dict per neuron, sharing one object where every value is scalar.

    Per-neuron parameters were not folded, so they are bound here per neuron.
    """
    ast = population.specialized
    dtypes = {decl.name: decl.dtype for decl in ast.params}
    scalars: dict[str, Literal] = {}
    arrays: dict[str, np.ndarray] = {}
    for name, value in population.params.items():
        if isinstance(value, np.ndarray) and value.ndim > 0:
            arrays[name] = value.ravel()
        else:
            scalars[name] = coerce_literal(_scalar(value), dtypes[name])

    if not arrays:
        return [scalars] * population.n
    return [
        {
            **scalars,
            **{
                name: coerce_literal(_scalar(values[index]), dtypes[name])
                for name, values in arrays.items()
            },
        }
        for index in range(population.n)
    ]


def _initial_state(population: Population) -> dict[str, list[Literal]]:
    """`t = 0` registers, from the population's stacked `init` rather than the AST's.

    Coalescing stacks per-node `init=` overrides, which the AST's defaults would
    miss.
    """
    registers: dict[str, list[Literal]] = {}
    for decl in population.specialized.state:
        if decl.name not in population.init:
            raise VerifyError(
                f"population {population.id!r} has no initial value for state "
                f"{decl.name!r}; coalescing is supposed to supply every one"
            )
        value = population.init[decl.name]
        if isinstance(value, np.ndarray) and value.ndim > 0:
            flat = value.ravel()
            registers[decl.name] = [
                coerce_literal(_scalar(flat[index]), decl.dtype)
                for index in range(population.n)
            ]
        else:
            registers[decl.name] = [
                coerce_literal(_scalar(value), decl.dtype)
            ] * population.n
    return registers


def _scalar(value: object) -> Literal:
    """A numpy scalar, a 0-d array, or a Python number as a Python number."""
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool | int | float):
        return value
    raise VerifyError(f"{value!r} is not a scalar parameter value")
