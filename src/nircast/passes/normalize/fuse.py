"""Connection fusion and delay retiming, the last normalization step.

A network exported one node per synapse (`pre -> Linear -> Delay -> post`, repeated)
and the same network exported in delay buckets (`pop -> Linear(W_d) -> Delay(d) ->
pop` per delay) both mean one weight matrix with per-connection delays. Fusion makes
them converge on identical blocks.

Every maximal walk from a producer port through structural nodes to a consumer port
becomes a proto-block carrying the stages it passed. A structural node feeding two
populations is duplicated into both, since a block runs as part of its destination's
gather.

Rules:

- Matrices never multiply. Composing sparse matrices densifies them and changes float
  summation order, so a `Matrix -> Matrix` chain stays two stages.
- A delay after a matrix moves before it only when exact: ``W s(t-d) = (W s)(t-d)``
  needs a uniform `d` and no bias. With a bias and zero-initialized delay registers the
  two placements differ by `b` for the first `d` timesteps. A self-loop retimes past
  a bias anyway (when the delay is uniform), because leaving the delay after the
  matrix would read the population's output before it is computed. A self-loop with a
  biased matrix and a non-uniform delay has no sound placement and is reported by
  `analysis.ranges.check_delay_placement`. Otherwise an unmoved delay buffers
  currents.
- Flatten disappears: under C-order linearization it is the identity on the flat
  index. Its element count is checked.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from nircast.ir.nodes import (
    Affine,
    AvgPool2d,
    Conv1d,
    Conv2d,
    Delay,
    Edge,
    Flatten,
    Input,
    Linear,
    Node,
    NodeGraph,
    Output,
    PrimitiveNode,
    SumPool2d,
    declared_ports,
)
from nircast.ir.populations import (
    AvgPool2dStage,
    Block,
    Conv1dStage,
    Conv2dStage,
    DelayStage,
    MatrixStage,
    Stage,
    SumPool2dStage,
)
from nircast.ir.verify import VerifyError
from nircast.passes.normalize.coalesce import Placement

__all__ = ["fuse"]


@dataclass(frozen=True, slots=True)
class _Path:
    """One maximal walk from a producer port to a consumer port, in node names."""

    src: str
    src_port: str
    dst: str
    dst_port: str
    stages: tuple[Stage, ...]


def fuse(
    graph: NodeGraph, placement: Placement, sizes: dict[str, int]
) -> tuple[Block, ...]:
    """Turn every structural path into a block, merging the ones that can merge."""
    paths = [_retime(path, placement) for path in _enumerate(graph)]

    groups: dict[tuple[str, str, str, str], list[_Path]] = defaultdict(list)
    blocks: list[Block] = []
    for path in paths:
        if _is_mergeable(path.stages):
            source = placement[path.src][0]
            target = placement[path.dst][0]
            groups[(source, path.src_port, target, path.dst_port)].append(path)
        else:
            blocks.append(_pipeline_block(path, placement))

    for key in sorted(groups):
        blocks.append(_merge(key, groups[key], placement, sizes))
    return tuple(blocks)


# -- path enumeration ------------------------------------------------------------------


def _enumerate(graph: NodeGraph) -> list[_Path]:
    by_name = graph.by_name
    outgoing: dict[tuple[str, str], list[Edge]] = defaultdict(list)
    incoming: dict[str, list[Edge]] = defaultdict(list)
    for edge in graph.edges:  # already sorted, so both lists are canonical
        outgoing[(edge.src, edge.src_port)].append(edge)
        incoming[edge.dst].append(edge)

    # A bias is added once per node, not per incoming edge, since NIR sums the inputs
    # before the node computes. It rides on the lowest-sorting incoming edge. Fan-out
    # is different: each destination receives W s + b.
    bias_owner = {
        node.name: incoming[node.name][0]
        for node in graph.nodes
        if _carries_bias(node) and incoming[node.name]
    }

    found: list[_Path] = []
    for node in graph.nodes:
        if not isinstance(node, PrimitiveNode | Input):
            continue
        for port in sorted(declared_ports(node)[1]):
            stack: list[tuple[Edge, tuple[Stage, ...], tuple[str, ...]]] = [
                (edge, (), ()) for edge in reversed(outgoing[(node.name, port)])
            ]
            while stack:
                edge, stages, seen = stack.pop()
                target = by_name[edge.dst]
                if isinstance(target, PrimitiveNode | Output):
                    found.append(
                        _Path(node.name, port, edge.dst, edge.dst_port, stages)
                    )
                    continue
                if edge.dst in seen:
                    raise VerifyError(
                        f"structural nodes {' → '.join((*seen, edge.dst))} form a "
                        f"cycle containing no primitive; nothing can break it, and "
                        f"passes.recurrence cannot see it because it is not "
                        f"combinational"
                    )
                stage = _stage_for(target, edge, bias_owner)
                onward = () if stage is None else (stage,)
                for step in reversed(outgoing[(edge.dst, "output")]):
                    stack.append((step, (*stages, *onward), (*seen, edge.dst)))

    found.sort(key=lambda path: (path.src, path.src_port, path.dst, path.dst_port))
    return found


def _carries_bias(node: Node) -> bool:
    return isinstance(node, Affine | Conv1d | Conv2d)


def _stage_for(
    node: Node, entered_via: Edge, bias_owner: dict[str, Edge]
) -> Stage | None:
    """One structural node as a stage. `None` means it contributes no arithmetic."""
    owns_bias = bias_owner.get(node.name) == entered_via
    match node:
        case Delay():
            return DelayStage(delay=np.asarray(node.delay).ravel().astype(np.int64))
        case Flatten():
            if _count(node.in_shape) != _count(node.out_shape):
                raise VerifyError(
                    f"{node.name!r} flattens {node.in_shape} to {node.out_shape}, "
                    f"which is not a reshape"
                )
            return None
        case Linear():
            return _matrix_from_dense(node.weight, None)
        case Affine():
            return _matrix_from_dense(node.weight, node.bias if owns_bias else None)
        case Conv1d():
            return Conv1dStage(
                in_shape=node.in_shape,
                out_shape=node.out_shape,
                weight=node.weight,
                bias=node.bias if owns_bias else None,
                stride=node.stride,
                padding=node.padding,
                dilation=node.dilation,
                groups=node.groups,
            )
        case Conv2d():
            return Conv2dStage(
                in_shape=node.in_shape,
                out_shape=node.out_shape,
                weight=node.weight,
                bias=node.bias if owns_bias else None,
                stride=node.stride,
                padding=node.padding,
                dilation=node.dilation,
                groups=node.groups,
            )
        case SumPool2d():
            return SumPool2dStage(
                in_shape=node.in_shape,
                out_shape=node.out_shape,
                kernel_size=node.kernel_size,
                stride=node.stride,
                padding=node.padding,
            )
        case AvgPool2d():
            return AvgPool2dStage(
                in_shape=node.in_shape,
                out_shape=node.out_shape,
                kernel_size=node.kernel_size,
                stride=node.stride,
                padding=node.padding,
            )
    raise VerifyError(f"{node.name!r} is not a structural node fusion knows about")


def _count(shape: tuple[int, ...]) -> int:
    return int(np.prod(shape)) if shape else 1


# -- retiming --------------------------------------------------------------------------


def _retime(path: _Path, placement: Placement) -> _Path:
    """Move delays before matrices where exact, or where a self-loop requires it."""
    self_loop = placement[path.src][0] == placement[path.dst][0]
    stages = _collapse_delays(path.stages)
    moved = True
    while moved:
        moved = False
        for position in range(len(stages) - 1):
            matrix, delay = stages[position], stages[position + 1]
            if not isinstance(matrix, MatrixStage) or not isinstance(delay, DelayStage):
                continue
            if not _is_uniform(delay.delay):
                # A non-uniform delay cannot move before a matrix: it is indexed by
                # output after the matrix and by input before it. For a biased
                # self-loop that leaves no sound placement; this is user input, not a
                # compiler bug, so it is left here and reported by
                # `analysis.ranges.check_delay_placement`.
                continue
            if matrix.bias is not None and not self_loop:
                continue
            ahead = DelayStage(
                delay=np.full(matrix.n_in, int(delay.delay[0]), dtype=np.int64)
            )
            stages = (
                *stages[:position],
                ahead,
                matrix,
                *stages[position + 2 :],
            )
            moved = True
            break
        stages = _collapse_delays(stages)
    return replace(path, stages=stages)


def _collapse_delays(stages: tuple[Stage, ...]) -> tuple[Stage, ...]:
    """Sum adjacent delays and drop zero delays."""
    collapsed: list[Stage] = []
    for stage in stages:
        if isinstance(stage, DelayStage) and collapsed:
            previous = collapsed[-1]
            if isinstance(previous, DelayStage):
                collapsed[-1] = DelayStage(delay=previous.delay + stage.delay)
                continue
        collapsed.append(stage)
    return tuple(
        stage
        for stage in collapsed
        if not (isinstance(stage, DelayStage) and not bool(np.any(stage.delay)))
    )


def _is_uniform(delay: np.ndarray) -> bool:
    return bool(delay.size) and bool(np.all(delay == delay[0]))


def _is_mergeable(stages: tuple[Stage, ...]) -> bool:
    """Whether a path is expressible as one weight matrix with per-connection delays."""
    kinds = tuple(type(stage) for stage in stages)
    return kinds in (
        (),
        (DelayStage,),
        (MatrixStage,),
        (DelayStage, MatrixStage),
    )


# -- matrices --------------------------------------------------------------------------


def _matrix_from_dense(weight: np.ndarray, bias: np.ndarray | None) -> MatrixStage:
    """A dense weight as CSR with the zeros dropped.

    Dropping zeros is required for canonical form: a delay-bucket export writes mostly
    zero dense arrays, while a per-synapse export writes only the nonzeros.
    """
    rows, columns = np.nonzero(weight)  # C order: sorted by (row, column)
    counts = np.bincount(rows, minlength=weight.shape[0])
    return MatrixStage(
        n_out=int(weight.shape[0]),
        n_in=int(weight.shape[1]),
        indptr=np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        indices=columns.astype(np.int64),
        data=weight[rows, columns],
        delays=None,
        bias=None if bias is None or not np.any(bias) else np.asarray(bias),
    )


def _expand(matrix: MatrixStage) -> tuple[np.ndarray, np.ndarray]:
    rows = np.repeat(np.arange(matrix.n_out), np.diff(matrix.indptr))
    return rows, matrix.indices


# -- merging ---------------------------------------------------------------------------


def _pipeline_block(path: _Path, placement: Placement) -> Block:
    """A path that is not a single matrix: conv, pool, or an unmoved delay."""
    source, src_offset, src_size = placement[path.src]
    target, dst_offset, dst_size = placement[path.dst]
    return Block(
        src=source,
        src_port=path.src_port,
        dst=target,
        dst_port=path.dst_port,
        stages=path.stages,
        n_in=src_size,
        n_out=dst_size,
        src_offset=src_offset,
        dst_offset=dst_offset,
    )


def _merge(
    key: tuple[str, str, str, str],
    paths: list[_Path],
    placement: Placement,
    sizes: dict[str, int],
) -> Block:
    """Every mergeable path between one pair of ports, as a single weight matrix."""
    source, src_port, target, dst_port = key
    n_in, n_out = sizes[source], sizes[target]

    if len(paths) == 1 and _spans_everything(paths[0], placement, n_in, n_out):
        # A direct edge, or a whole population delayed as a unit: no identity matrix
        # is needed and nothing has to be placed.
        return Block(
            src=source,
            src_port=src_port,
            dst=target,
            dst_port=dst_port,
            stages=paths[0].stages,
            n_in=n_in,
            n_out=n_out,
        )

    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    values: list[np.ndarray] = []
    delays: list[np.ndarray] = []
    bias = np.zeros(n_out, dtype=np.float64)

    for path in paths:
        _, src_offset, src_size = placement[path.src]
        _, dst_offset, dst_size = placement[path.dst]
        row, column, value, delay, offset_bias = _as_entries(path, src_size, dst_size)
        rows.append(row + dst_offset)
        columns.append(column + src_offset)
        values.append(value)
        delays.append(delay)
        if offset_bias is not None:
            bias[dst_offset : dst_offset + dst_size] += offset_bias

    matrix = _assemble(
        np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64),
        np.concatenate(columns) if columns else np.zeros(0, dtype=np.int64),
        np.concatenate(values) if values else np.zeros(0),
        np.concatenate(delays) if delays else np.zeros(0, dtype=np.int64),
        n_in,
        n_out,
        None if not np.any(bias) else bias,
    )
    return Block(
        src=source,
        src_port=src_port,
        dst=target,
        dst_port=dst_port,
        stages=_classify(matrix),
        n_in=n_in,
        n_out=n_out,
    )


def _spans_everything(
    path: _Path, placement: Placement, n_in: int, n_out: int
) -> bool:
    if any(isinstance(stage, MatrixStage) for stage in path.stages):
        return False
    _, src_offset, src_size = placement[path.src]
    _, dst_offset, dst_size = placement[path.dst]
    return (
        src_offset == 0
        and dst_offset == 0
        and src_size == n_in
        and dst_size == n_out
        and n_in == n_out
    )


def _as_entries(
    path: _Path, src_size: int, dst_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """One mergeable path as ``(rows, columns, values, delays, bias)``, unplaced."""
    lead = path.stages[0] if path.stages else None
    matrix = next(
        (stage for stage in path.stages if isinstance(stage, MatrixStage)), None
    )
    ahead = lead.delay if isinstance(lead, DelayStage) else None

    if matrix is None:
        if src_size != dst_size:
            raise VerifyError(
                f"{path.src} → {path.dst} passes {src_size} values into {dst_size} "
                f"with nothing between them"
            )
        index = np.arange(src_size)
        delay = (
            np.zeros(src_size, dtype=np.int64)
            if ahead is None
            else ahead.astype(np.int64)
        )
        return index, index, np.ones(src_size), delay, None

    rows, columns = _expand(matrix)
    if matrix.n_in != src_size or matrix.n_out != dst_size:
        raise VerifyError(
            f"{path.src} → {path.dst} carries a {matrix.n_out}x{matrix.n_in} matrix "
            f"between spans of {dst_size} and {src_size}"
        )
    if ahead is None:
        delay = (
            np.zeros(matrix.nnz, dtype=np.int64)
            if matrix.delays is None
            else matrix.delays
        )
    else:
        delay = ahead.astype(np.int64)[columns]
    return rows, columns, matrix.data, delay, matrix.bias


def _assemble(
    rows: np.ndarray,
    columns: np.ndarray,
    values: np.ndarray,
    delays: np.ndarray,
    n_in: int,
    n_out: int,
    bias: np.ndarray | None,
) -> MatrixStage:
    """Sort into canonical CSR, summing connections that agree on row, column, delay."""
    if values.size:
        order = np.lexsort((delays, columns, rows))
        rows, columns, values, delays = (
            rows[order],
            columns[order],
            values[order],
            delays[order],
        )
        distinct = np.ones(values.size, dtype=bool)
        distinct[1:] = (
            (rows[1:] != rows[:-1])
            | (columns[1:] != columns[:-1])
            | (delays[1:] != delays[:-1])
        )
        starts = np.flatnonzero(distinct)
        values = np.add.reduceat(values, starts)
        rows, columns, delays = rows[starts], columns[starts], delays[starts]

    counts = np.bincount(rows.astype(np.int64), minlength=n_out)
    return MatrixStage(
        n_out=n_out,
        n_in=n_in,
        indptr=np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        indices=columns.astype(np.int64),
        data=values,
        delays=None if not np.any(delays) else delays.astype(np.int64),
        bias=bias,
    )


def _classify(matrix: MatrixStage) -> tuple[Stage, ...]:
    """Canonicalize per-connection delays to axonal form where possible.

    If every synapse out of each presynaptic neuron shares one delay, the result is a
    leading `DelayStage` plus an undelayed matrix (one history per source). This makes
    different exports of the same network produce identical blocks.
    """
    if matrix.delays is None:
        return (matrix,)

    lowest = np.full(matrix.n_in, np.iinfo(np.int64).max, dtype=np.int64)
    highest = np.full(matrix.n_in, -1, dtype=np.int64)
    np.minimum.at(lowest, matrix.indices, matrix.delays)
    np.maximum.at(highest, matrix.indices, matrix.delays)
    connected = highest >= 0
    if not bool(np.all(lowest[connected] == highest[connected])):
        return (matrix,)

    per_source = np.where(connected, highest, 0).astype(np.int64)
    undelayed = MatrixStage(
        n_out=matrix.n_out,
        n_in=matrix.n_in,
        indptr=matrix.indptr,
        indices=matrix.indices,
        data=matrix.data,
        delays=None,
        bias=matrix.bias,
    )
    return (DelayStage(delay=per_source), undelayed)
