"""The executable Verilog plan model, for both `arch="spatial"` and `arch="cores"`.

Runs an in-memory `VerilogPlan` one NIR timestep at a time, with no toolchain. The
oracle is the Python target's `domain='fixed'` artifact: this reproduces its
scaled-integer arithmetic exactly, and `hwsim/verilator_check.py` checks the emitted RTL
against this model bit-exactly. `run()` matches the `nircast.activity.Runner` protocol.

The neuron kernel is `_eval_step`, not `primitives.interp.step`, which works in
`float64` and would not truncate products at scale `f`.

Structural rules:

- Every source (population or boundary) gets a rotating history buffer, even at depth
  0, since a same-timestep read still needs one. Buffers are keyed by source name;
  every primitive has one meaningful output port.
- `FanInTerm.index` is decoded with `divmod(index, n_src)` into `(delay, neuron)`.
- Each `FanIn` group is truncated before groups are summed (see `plan.FanInGroup`).
- Each timestep rotates every buffer, writes input boundaries, then runs populations
  in level order. The model is exact per timestep, not per hardware cycle.

A `CorePlan` shares one `ast` with `param` leaves for varying parameters. At setup each
core-local neuron's AST is folded with its parameter values (`fold` + `peephole`), so
the kernel only ever sees fully folded ASTs like `NeuronPlan.ast`. Wired fan-in reuses
`_gather`; weight memories have their own gathers (`_gather_dense`, `_gather_csr`,
`_gather_conv`, `_gather_event`), summed per block like `FanInGroup`s. All cores of a
population write one shared output array per timestep. State is keyed
`f"{population}[{global_index}]"`, as `NeuronPlan.id`, so spatial and cores runs of
one network can be compared neuron by neuron.

An undelayed self-loop through a primitive with no input-to-output feedthrough needs
this timestep's output before its own gather. For such a population
(`_self_loop_needs_split`) `_fixed_step_output_only` computes and commits the output
first, then the full step runs; the RTL does the same.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from nirx.primitives.expr import Literal, PrimitiveDef
from nirx.primitives.interp import StepResult
from nirx.primitives.ops import apply
from nirx.primitives.types import DType

from nircast.analysis.fold import fold
from nircast.analysis.native_int import is_native_integer
from nircast.analysis.peephole import peephole
from nircast.analysis.recurrence import output_dependencies, primitive_feedthrough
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

__all__ = ["run"]


# -- the per-neuron kernel -------------------------------------------------------------


def _real_op(op: str, args: Sequence[Literal]) -> Literal:
    """A scale-preserving op on already-scaled integers.

    Evaluates the Python target's `SCALAR_EMITTERS` spellings. `mul` is the unshifted
    product, used when one operand is not real-typed.
    """
    match op:
        case "add":
            return args[0] + args[1]
        case "sub":
            return args[0] - args[1]
        case "mul":
            return args[0] * args[1]
        case "neg":
            return -args[0]
        case "min":
            return min(args[0], args[1])
        case "max":
            return max(args[0], args[1])
        case "abs":
            return abs(args[0])
        case "clamp":
            return min(max(args[0], args[1]), args[2])
        case "select":
            return args[1] if args[0] else args[2]
    raise NircastError(  # pragma: no cover - the domain check refuses anything else
        "internal",
        f"{op!r} produces a real-typed result outside the fixed<w,f> op "
        f"set (_FIXED_SAFE_OPS); the domain check should have refused this network",
    )


def _eval_step(
    ast: PrimitiveDef,
    *,
    value_ids: Iterable[int],
    state: Mapping[str, Literal],
    inputs: Mapping[str, Literal],
    clip_by_value: Mapping[int, tuple[Literal, Literal]],
    frac_bits: int,
) -> dict[int, Literal]:
    """Evaluate `value_ids` (in topological order) for one neuron and one timestep.

    Arithmetic matches the Python target's scalar strategy. A real-typed `const` is
    scaled by `2**frac_bits` and rounded. A `mul` of two real operands is scale `2f`
    and is truncated back with `>> frac_bits`; a mixed real/non-real `mul` keeps its
    scale. Other real ops preserve scale, and non-real ops use `primitives.ops.apply`.
    State and inputs arrive already scaled.

    ``clip_by_value`` maps a `state_next` value id to its saturating bound, so an
    output aliasing that value, or a later op reading it, sees the clamped value, as
    in `emit.py`.
    """
    computed: dict[int, Literal] = {}
    for value_id in value_ids:
        node = ast.values[value_id]
        value: Literal
        match node.op:
            case "const":
                assert node.value is not None
                value = (
                    round(node.value * (1 << frac_bits))
                    if node.type is DType.REAL and frac_bits
                    else node.value
                )
            case "state_in":
                value = state[node.name or ""]
            case "input":
                value = inputs[node.name or ""]
            case "param" | "rng":  # pragma: no cover - unreachable in the corpus
                raise NircastError(
                    "internal",
                    f"a {node.op!r} leaf reached the per-neuron interpreter — per-neuron "
                    f"folding should leave no 'param', and spatial mode's capability "
                    f"descriptor refuses every stochastic primitive, so 'rng' should "
                    f"be equally unreachable",
                )
            case "mul" if (
                node.type is DType.REAL and frac_bits
                and all(ast.values[a].type is DType.REAL for a in node.args)
            ):
                a, b = (computed[arg] for arg in node.args)
                # Scaled values are always ints; the cast is for mypy.
                value = (int(a) * int(b)) >> frac_bits
            case _ if node.type is DType.REAL:
                value = _real_op(node.op, [computed[a] for a in node.args])
            case _:
                value = apply(node.op, [computed[a] for a in node.args], node.type)
        if value_id in clip_by_value:
            lo, hi = clip_by_value[value_id]
            value = min(max(value, lo), hi)
        computed[value_id] = value
    return computed


def _fixed_step(
    ast: PrimitiveDef,
    *,
    state: Mapping[str, Literal],
    inputs: Mapping[str, Literal],
    state_clip: Mapping[str, tuple[Literal, Literal]],
    frac_bits: int,
) -> StepResult:
    """One neuron, one timestep: `_eval_step` over every value."""
    clip_by_value: dict[int, tuple[Literal, Literal]] = {
        ast.state_next[name]: bound for name, bound in state_clip.items()
    }
    computed = _eval_step(
        ast, value_ids=range(len(ast.values)), state=state, inputs=inputs,
        clip_by_value=clip_by_value, frac_bits=frac_bits,
    )
    return StepResult(
        state={name: computed[vid] for name, vid in ast.state_next.items()},
        outputs={name: computed[vid] for name, vid in ast.output_values.items()},
        fired=None if ast.fired is None else bool(computed[ast.fired]),
    )


def _fixed_step_output_only(
    ast: PrimitiveDef,
    *,
    state: Mapping[str, Literal],
    state_clip: Mapping[str, tuple[Literal, Literal]],
    frac_bits: int,
) -> dict[str, Literal]:
    """This timestep's outputs, computed before the population's gather.

    The caller only uses this for a primitive with no input-to-output feedthrough, so
    the outputs read no `input` leaf. The output is written to the buffer first, so
    an undelayed self-loop sees it; then `_fixed_step` does the state update, as the
    Python target's `output_phase` does.
    """
    clip_by_value: dict[int, tuple[Literal, Literal]] = {
        ast.state_next[name]: bound for name, bound in state_clip.items()
    }
    needed = sorted(output_dependencies(ast))
    computed = _eval_step(
        ast, value_ids=needed, state=state, inputs={}, clip_by_value=clip_by_value,
        frac_bits=frac_bits,
    )
    return {name: computed[vid] for name, vid in ast.output_values.items()}


# -- history and fan-in ------------------------------------------------------------


class _Buffer:
    """One source's rotating history: a ring of `depth + 1` frames of scaled ints."""

    __slots__ = ("frames", "head", "n", "written")

    def __init__(self, n: int, depth: int) -> None:
        self.n = n
        self.frames: list[list[Literal]] = [[0] * n for _ in range(depth + 1)]
        self.head = 0
        self.written = False

    def rotate(self) -> None:
        self.head = (self.head + 1) % len(self.frames)
        frame = self.frames[self.head]
        for i in range(self.n):
            frame[i] = 0
        self.written = False

    def write(self, values: Sequence[Literal]) -> None:
        self.frames[self.head][:] = values
        self.written = True

    def at(self, depth: int, index: int) -> Literal:
        """Read a delayed value; a depth-0 read before this timestep's write is a
        scheduling bug that level order should rule out."""
        if depth == 0 and not self.written:
            raise NircastError(
                "internal",
                "a fan-in term read depth 0 of a source before this timestep wrote "
                "it; level order is supposed to make that impossible",
            )
        return self.frames[(self.head - depth) % len(self.frames)][index]


def _term_value(
    term: FanInTerm, buffers: Mapping[str, _Buffer], source_n: Mapping[str, int]
) -> Literal:
    """A term's value before its weight: a history read, or a fused `expr`.

    An `expr` is evaluated with `frac_bits=0` (pooling does no fixed-point scaling;
    the group shift in `_gather` does), its inputs resolved recursively from
    `expr_taps`.
    """
    if term.expr is not None:
        inputs = {
            input_decl.name: _term_value(tap, buffers, source_n)
            for input_decl, tap in zip(
                term.expr.inputs, term.expr_taps, strict=True
            )
        }
        result = _fixed_step(
            term.expr, state={}, inputs=inputs, state_clip={}, frac_bits=0
        )
        return result.outputs["out"]
    depth, local = divmod(term.index, source_n[term.source])
    return buffers[term.source].at(depth, local)


def _gather(
    fan_in: FanIn, buffers: Mapping[str, _Buffer], source_n: Mapping[str, int]
) -> Literal:
    """One port's value: each group's weighted sum, shifted to scale, plus its bias,
    summed across groups (see `plan.FanInGroup`)."""
    total: Literal = 0
    for group in fan_in.groups:
        acc: Literal = 0
        for term in group.terms:
            acc += term.weight * _term_value(term, buffers, source_n)
        if group.frac_bits:
            # A floor shift, like the RTL's arithmetic shift; the cast is for mypy.
            acc = int(acc) >> group.frac_bits
        if group.bias is not None:
            acc += group.bias
        total += acc
    return total


def _self_loop_needs_split(
    pid: str,
    ast: PrimitiveDef,
    n: int,
    fan_ins: Iterable[FanIn],
    weight_memories: Iterable[
        WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory
    ] = (),
) -> bool:
    """Whether `pid` reads itself undelayed into a primitive with no feedthrough.

    Such a population needs `_fixed_step_output_only` before its gather, as in the
    Python target's `_sweep`. The check is structural: a zero self-weight still
    triggers the split, which is harmless.
    """
    if primitive_feedthrough(ast):
        return False
    for fan_in in fan_ins:
        for group in fan_in.groups:
            for term in group.terms:
                if term.source == pid and term.index < n:
                    return True
    return any(memory.source == pid for memory in weight_memories)


def _unravel(index: int, shape: Sequence[int]) -> tuple[int, ...]:
    """Row-major unravel; kept independent of `lower.py` and `emit.py` on purpose."""
    pos: list[int] = []
    for dim in reversed(shape):
        pos.append(index % dim)
        index //= dim
    return tuple(reversed(pos))


def _ravel(pos: Sequence[int], shape: Sequence[int]) -> int:
    """The inverse of `_unravel`."""
    idx = 0
    for p, dim in zip(pos, shape):
        idx = idx * dim + p
    return idx


def _gather_dense(
    memory: WeightMemory,
    buffers: Mapping[str, _Buffer],
    source_n: Mapping[str, int],
    local_row: int,
) -> Literal:
    """One `WeightMemory` row's contribution: weighted sum, shift, bias.

    A zero-weight column is skipped without reading it. A retimed self-loop has
    zero-weight depth-0 columns, and `_Buffer.at` would refuse that read before the
    population writes; the RTL reads stale data there and multiplies by 0, so
    skipping is bit-exact.
    """
    row = memory.weights[local_row]
    src_n = source_n[memory.source]
    acc: Literal = 0
    for col in range(memory.source_width):
        weight = row[col]
        if weight == 0:
            continue
        depth, local = divmod(col, src_n)
        value = buffers[memory.source].at(depth, local)
        acc += weight * value
    if memory.frac_bits:
        acc = int(acc) >> memory.frac_bits
    if memory.bias is not None:
        acc += memory.bias[local_row]
    return acc


def _gather_csr(
    memory: CSRWeightMemory,
    buffers: Mapping[str, _Buffer],
    source_n: Mapping[str, int],
    local_row: int,
) -> Literal:
    """One `CSRWeightMemory` row's contribution, over its nonzero entries only.

    Equal to `_gather_dense` despite the different entry order: integer addition is
    exact and the shift happens once, at the end.
    """
    src_n = source_n[memory.source]
    acc: Literal = 0
    for index, weight in memory.entries[local_row]:
        depth, local = divmod(index, src_n)
        value = buffers[memory.source].at(depth, local)
        acc += weight * value
    if memory.frac_bits:
        acc = int(acc) >> memory.frac_bits
    if memory.bias is not None:
        acc += memory.bias[local_row]
    return acc


def _avg_pool_div(acc: Literal, kernel_area: int) -> Literal:
    """Evaluate the shared `pool_div.avg_pool_div_ast` division."""
    result = _fixed_step(
        avg_pool_div_ast(kernel_area), state={}, inputs={"sum": acc},
        state_clip={}, frac_bits=0,
    )
    return result.outputs["out"]


def _gather_conv(
    memory: ConvWeightMemory,
    buffers: Mapping[str, _Buffer],
    source_n: Mapping[str, int],
    local_row: int,
) -> Literal:
    """One `ConvWeightMemory` row's contribution, enumerating taps from the geometry.

    The tap arithmetic is written independently of `emit.py`'s address generator, so
    RTL simulation checks one against the other.

    A row outside the block (`Block.dst_offset != 0`) contributes 0, as in the RTL. A
    padding tap is skipped (the RTL masks it). Zero weights are not skipped, matching
    the RTL; conv/pool blocks are feedforward, so no depth-0 read can precede its
    write. A pool block (empty `kernel`) has unit weights.

    Order: accumulate, divide (if `average`), shift by `frac_bits`, add bias.
    """
    out_n = int(np.prod(memory.out_shape))
    idx = memory.row_start + local_row
    if not (0 <= idx < out_n):
        return 0
    pos = _unravel(idx, memory.out_shape)
    oc, spatial_pos = pos[0], pos[1:]
    ndim = len(memory.kernel_shape)
    kernel_shape = memory.kernel_shape
    in_spatial = memory.in_shape[1:]
    per_group_in = memory.per_group_in
    per_group_out = memory.out_shape[0] // memory.groups
    group = oc // per_group_out
    ic_base = group * per_group_in
    oc_rel = oc - memory.kernel_oc_start
    kernel_area = int(np.prod(kernel_shape)) if kernel_shape else 1
    src_n = source_n[memory.source]

    acc: Literal = 0
    for k in (np.ndindex(*kernel_shape) if ndim else ((),)):
        in_pos = tuple(
            spatial_pos[d] * memory.stride[d] - memory.padding[d][0]
            + int(k[d]) * memory.dilation[d]
            for d in range(ndim)
        )
        if any(not (0 <= in_pos[d] < in_spatial[d]) for d in range(ndim)):
            continue
        k_flat = _ravel(k, kernel_shape)
        for ic_local in range(per_group_in):
            if memory.kernel:
                kernel_index = (oc_rel * per_group_in + ic_local) * kernel_area + k_flat
                weight = memory.kernel[kernel_index]
            else:
                weight = 1
            ic = ic_base + ic_local
            raw = (
                memory.delay_offset * int(np.prod(memory.in_shape))
                + _ravel((ic, *in_pos), memory.in_shape)
            )
            depth, local = divmod(raw, src_n)
            value = buffers[memory.source].at(depth, local)
            acc += weight * value
    if memory.average:
        acc = _avg_pool_div(acc, memory.kernel_area)
    if memory.frac_bits:
        acc = int(acc) >> memory.frac_bits
    if memory.bias is not None:
        acc += memory.bias[local_row]
    return acc


def _gather_event(
    memory: EventWeightMemory,
    buffers: Mapping[str, _Buffer],
    source_n: Mapping[str, int],
    local_row: int,
) -> Literal:
    """One `EventWeightMemory` row's contribution, by rescanning every column.

    The per-row rescan costs O(row_count x source_width) in this model only; the
    result equals a true scatter because integer addition is exact and the shift
    happens once. Membership is checked before the buffer read, for the same reason
    `_gather_dense` skips zero weights.
    """
    src_n = source_n[memory.source]
    acc: Literal = 0
    for col in range(memory.source_width):
        weight: Literal | None = None
        for dst_row, w in memory.entries[col]:
            if dst_row == local_row:
                weight = w
                break
        if weight is None:
            continue
        depth, local = divmod(col + memory.col_offset, src_n)
        value = buffers[memory.source].at(depth, local)
        acc += weight * value
    if memory.frac_bits:
        acc = int(acc) >> memory.frac_bits
    if memory.bias is not None:
        acc += memory.bias[local_row]
    return acc


def _gather_core_port(
    wired: FanIn,
    memories: Sequence[
        WeightMemory | CSRWeightMemory | ConvWeightMemory | EventWeightMemory
    ],
    buffers: Mapping[str, _Buffer],
    source_n: Mapping[str, int],
    local_row: int,
) -> Literal:
    """One core in-port's total: the wired part plus each weight memory's own
    contribution, each truncated to its scale before summing."""
    total = _gather(wired, buffers, source_n)
    for memory in memories:
        if isinstance(memory, CSRWeightMemory):
            total += _gather_csr(memory, buffers, source_n, local_row)
        elif isinstance(memory, ConvWeightMemory):
            total += _gather_conv(memory, buffers, source_n, local_row)
        elif isinstance(memory, EventWeightMemory):
            total += _gather_event(memory, buffers, source_n, local_row)
        else:
            total += _gather_dense(memory, buffers, source_n, local_row)
    return total


def _global_neuron_id(core: CorePlan, local_row: int) -> str:
    """The neuron id, spelled like `NeuronPlan.id` so spatial and cores runs compare."""
    return f"{core.population}[{core.start + local_row}]"


def _fold_core_neurons(
    cores: Sequence[CorePlan],
) -> dict[tuple[str, int], PrimitiveDef]:
    """One fully folded AST per (core id, core-local row), computed once."""
    folded: dict[tuple[str, int], PrimitiveDef] = {}
    for core in cores:
        for local_row in range(core.n):
            env: dict[str, Literal] = {
                name: memory.values[local_row]
                for name, memory in core.param_memory.items()
            }
            folded[(core.id, local_row)] = peephole(fold(core.ast, params=env))
    return folded


def _record_probes(
    recorded: dict[str, list[list[Literal]]],
    probe: Sequence[str],
    pid: str,
    state_names: set[str],
    state: Mapping[str, Mapping[str, Literal]],
    ids_in_order: Sequence[str],
    produced: Sequence[Literal],
    fired: Sequence[bool | None],
) -> None:
    """Append this step's probed values for population `pid`, for either `arch`."""
    for spec in probe:
        p, _, name = spec.rpartition(".")
        if p != pid:
            continue
        if name == "fired":
            recorded[spec].append([bool(f) for f in fired])
        elif name in state_names:
            recorded[spec].append([state[nid][name] for nid in ids_in_order])
        else:
            recorded[spec].append(list(produced))


def _quantize_input(value: float, boundary: BoundaryPlan) -> Literal:
    """Scale, round and clip a `float64` input, as the Python target's
    `_input_write` does."""
    scaled: Literal = (
        round(value * (1 << boundary.frac_bits)) if boundary.frac_bits else round(value)
    )
    if boundary.clip is not None:
        lo, hi = boundary.clip
        scaled = min(max(scaled, lo), hi)
    return scaled


# -- the driver ----------------------------------------------------------------------


def run(
    plan: VerilogPlan,
    inputs: Mapping[str, np.ndarray],
    *,
    T: int,
    probe: Sequence[str] = (),
) -> Mapping[str, np.ndarray]:
    """Run `T` NIR timesteps.

    Returns every output boundary by name, plus each requested probe keyed
    `"{population_id}.{name}"` (population ids, not NIR node names). Every array is
    `(T, n, 1)`; the trailing batch axis of 1 matches the Python artifact's shape.
    Probes are fixed at compile time; asking for one not compiled in is refused.
    """
    by_population: dict[str, list[NeuronPlan]] = plan.by_population()
    for neurons in by_population.values():
        neurons.sort(key=lambda n: n.index)

    cores_by_population: dict[str, list[CorePlan]] = plan.cores_by_population()
    for cores in cores_by_population.values():
        cores.sort(key=lambda c: c.start)

    source_n: dict[str, int] = {pid: len(ns) for pid, ns in by_population.items()}
    source_n.update(
        {pid: sum(c.n for c in cs) for pid, cs in cores_by_population.items()}
    )
    for boundary in plan.boundaries:
        source_n[boundary.name] = boundary.n
    # A pool's `n` is per chunk in cores mode, so its source width is the sum.
    for pool_id, chunks in plan.pools_by_pool().items():
        source_n[pool_id] = sum(p.n for p in chunks)

    depth_by_source = {h.source: h.depth for h in plan.history}
    buffers = {
        name: _Buffer(n, depth_by_source.get(name, 0)) for name, n in source_n.items()
    }

    state: dict[str, dict[str, Literal]] = {
        neuron.id: dict(neuron.init) for neuron in plan.neurons
    }
    for cores in cores_by_population.values():
        for core in cores:
            for local_row in range(core.n):
                state[_global_neuron_id(core, local_row)] = {
                    name: (v[local_row] if isinstance(v, tuple) else v)
                    for name, v in core.init.items()
                }

    folded_core_asts = _fold_core_neurons(
        [core for cores in cores_by_population.values() for core in cores]
    )

    levels = sorted(
        {neuron.level for neuron in plan.neurons} | {core.level for core in plan.cores}
    )
    population_at_level: dict[int, list[str]] = {}
    for pid, neurons in by_population.items():
        population_at_level.setdefault(neurons[0].level, []).append(pid)
    for pid, cores in cores_by_population.items():
        population_at_level.setdefault(cores[0].level, []).append(pid)

    # A pool shares its consumer's level and computes before that level's
    # populations. Chunks are grouped so a cores-mode pool commits as one write.
    pools_by_pool: dict[str, list[PoolPlan]] = plan.pools_by_pool()
    for chunks in pools_by_pool.values():
        chunks.sort(key=lambda p: p.start)
    pools_at_level: dict[int, list[str]] = {}
    for pool_id, chunks in pools_by_pool.items():
        pools_at_level.setdefault(chunks[0].level, []).append(pool_id)

    input_boundaries = [b for b in plan.boundaries if b.kind == "input"]
    output_boundaries = [b for b in plan.boundaries if b.kind == "output"]

    for spec in probe:
        pid, _, name = spec.rpartition(".")
        requested = by_population.get(pid)
        probed = (
            requested[0].probed
            if requested is not None
            else next(
                (cs[0].probed for p, cs in cores_by_population.items() if p == pid),
                None,
            )
        )
        if probed is None or name not in probed:
            raise NircastError(
                "unknown-probe",
                f"{spec!r} was not compiled in (probing is fixed at "
                f"compile time, not runtime-subsettable)",
            )

    recorded: dict[str, list[list[Literal]]] = {b.name: [] for b in output_boundaries}
    for spec in probe:
        recorded[spec] = []

    # The same rule as `lower._frac_bits_for`: a native-integer population uses
    # `frac_bits = 0` for the whole AST, even for real-typed nodes (`IntegerLIF` has
    # one that is always 0.0 or 1.0). Folding never changes node types, so checking
    # one neuron's AST, or the unfolded core AST, gives the population's answer.
    frac_bits_by_population: dict[str, int] = {
        pid: (0 if is_native_integer(neurons[0].ast) else plan.config.frac_bits)
        for pid, neurons in by_population.items()
    }
    frac_bits_by_population.update({
        pid: (0 if is_native_integer(cores[0].ast) else plan.config.frac_bits)
        for pid, cores in cores_by_population.items()
    })

    # Populations that need the output-first split; structural, so computed once.
    needs_split: dict[str, bool] = {}
    for pid, neurons in by_population.items():
        fan_ins = [fan_in for neuron in neurons for fan_in in neuron.fan_in.values()]
        needs_split[pid] = _self_loop_needs_split(
            pid, neurons[0].ast, source_n[pid], fan_ins,
        )
    for pid, cores in cores_by_population.items():
        core_fan_ins = [
            core.wired_fan_in[port][local_row]
            for core in cores
            for port in core.wired_fan_in
            for local_row in range(core.n)
        ]
        core_weight_memories = [
            memory
            for core in cores
            for port in core.weight_memory
            for memory in core.weight_memory[port]
        ]
        needs_split[pid] = _self_loop_needs_split(
            pid, cores[0].ast, source_n[pid], core_fan_ins, core_weight_memories,
        )

    for t in range(T):
        for buffer in buffers.values():
            buffer.rotate()

        for boundary in input_boundaries:
            raw = np.asarray(inputs[boundary.name])[t].reshape(-1)
            buffers[boundary.name].write(
                [_quantize_input(float(x), boundary) for x in raw]
            )

        for level in levels:
            for pool_id in pools_at_level.get(level, ()):
                chunks = pools_by_pool[pool_id]
                if chunks[0].fan_in is not None:
                    # Spatial: exactly one chunk.
                    buffers[pool_id].write(
                        [
                            _gather(fan_in, buffers, source_n)
                            for fan_in in chunks[0].fan_in
                        ]
                    )
                else:
                    # Cores: each chunk fills its slice of one array, then the pool's
                    # buffer commits once.
                    n = source_n[pool_id]
                    pool_produced: list[Literal] = [0] * n
                    for chunk in chunks:
                        assert chunk.weight_memory is not None
                        for local_row in range(chunk.n):
                            pool_produced[chunk.start + local_row] = _gather_core_port(
                                FanIn(()), chunk.weight_memory, buffers, source_n,
                                local_row,
                            )
                    buffers[pool_id].write(pool_produced)
            for pid in population_at_level.get(level, ()):
                if pid in by_population:
                    neurons = by_population[pid]
                    produced: list[Literal] = [0] * len(neurons)
                    fired: list[bool | None] = [None] * len(neurons)
                    if needs_split[pid]:
                        # Commit this timestep's output before the gather, so the
                        # undelayed self-loop reads it.
                        for neuron in neurons:
                            outputs = _fixed_step_output_only(
                                neuron.ast, state=state[neuron.id],
                                state_clip=neuron.state_clip,
                                frac_bits=frac_bits_by_population[pid],
                            )
                            produced[neuron.index] = next(iter(outputs.values()), 0)
                        buffers[pid].write(produced)
                    for neuron in neurons:
                        gathered = {
                            port: _gather(fan_in, buffers, source_n)
                            for port, fan_in in neuron.fan_in.items()
                        }
                        result = _fixed_step(
                            neuron.ast,
                            state=state[neuron.id],
                            inputs=gathered,
                            state_clip=neuron.state_clip,
                            frac_bits=frac_bits_by_population[pid],
                        )
                        state[neuron.id] = result.state
                        if len(result.outputs) > 1:  # pragma: no cover - no fixture
                            raise NircastError(
                                "internal",
                                f"{neuron.id!r} declares more than one output port; "
                                f"VerilogPlan's fan-in has no port to disambiguate "
                                f"which one a downstream reader sees (history belongs "
                                f"to the source population, singular) — no corpus "
                                f"fixture reaches "
                                f"this today",
                            )
                        # With the split, the output is already committed; the full
                        # step recomputes the same value from the same state.
                        if not needs_split[pid]:
                            produced[neuron.index] = next(
                                iter(result.outputs.values()), 0
                            )
                        fired[neuron.index] = result.fired
                    if not needs_split[pid]:
                        buffers[pid].write(produced)
                    ids_in_order = [n.id for n in neurons]
                    state_names = {decl.name for decl in neurons[0].ast.state}
                else:
                    # Cores: each core fills its slice of one array, then the
                    # population's buffer commits once.
                    cores = cores_by_population[pid]
                    n = source_n[pid]
                    produced = [0] * n
                    fired = [None] * n
                    ids_in_order = []
                    if needs_split[pid]:
                        # The output-first split, per core-local row.
                        for core in cores:
                            for local_row in range(core.n):
                                global_index = core.start + local_row
                                nid = _global_neuron_id(core, local_row)
                                outputs = _fixed_step_output_only(
                                    folded_core_asts[(core.id, local_row)],
                                    state=state[nid], state_clip=core.state_clip,
                                    frac_bits=frac_bits_by_population[pid],
                                )
                                produced[global_index] = next(
                                    iter(outputs.values()), 0
                                )
                        buffers[pid].write(produced)
                    for core in cores:
                        for local_row in range(core.n):
                            global_index = core.start + local_row
                            nid = _global_neuron_id(core, local_row)
                            ids_in_order.append(nid)
                            gathered = {
                                port: _gather_core_port(
                                    core.wired_fan_in[port][local_row],
                                    core.weight_memory[port],
                                    buffers, source_n, local_row,
                                )
                                for port in core.wired_fan_in
                            }
                            result = _fixed_step(
                                folded_core_asts[(core.id, local_row)],
                                state=state[nid],
                                inputs=gathered,
                                state_clip=core.state_clip,
                                frac_bits=frac_bits_by_population[pid],
                            )
                            state[nid] = result.state
                            if len(result.outputs) > 1:  # pragma: no cover - no fixture
                                raise NircastError(
                                    "internal",
                                    f"{nid!r} declares more than one output port; "
                                    f"VerilogPlan's fan-in has no port to "
                                    f"disambiguate which one a downstream reader "
                                    f"sees (history belongs to the source population, "
                                    f"singular) — no corpus "
                                    f"fixture reaches this today",
                                )
                            # With the split, the output is already committed.
                            if not needs_split[pid]:
                                produced[global_index] = next(
                                    iter(result.outputs.values()), 0
                                )
                            fired[global_index] = result.fired
                    if not needs_split[pid]:
                        buffers[pid].write(produced)
                    state_names = {decl.name for decl in cores[0].ast.state}

                # Probes read post-step: state is the updated register, an output is
                # what was just written, `fired` is the step's spike flag.
                _record_probes(
                    recorded, probe, pid, state_names, state, ids_in_order,
                    produced, fired,
                )

        for boundary in output_boundaries:
            assert boundary.fan_in is not None
            # With no weight memories this is just `_gather(fan_in, ...)`.
            values = [
                _gather_core_port(
                    fan_in, boundary.weight_memory or (), buffers, source_n, row,
                )
                for row, fan_in in enumerate(boundary.fan_in)
            ]
            recorded[boundary.name].append(values)

    result_arrays: dict[str, np.ndarray] = {}
    for boundary in output_boundaries:
        array = np.array(recorded[boundary.name], dtype=np.int64).reshape(
            T, boundary.n, 1
        )
        if boundary.frac_bits:
            result_arrays[boundary.name] = array.astype(np.float64) / (
                1 << boundary.frac_bits
            )
        else:
            result_arrays[boundary.name] = array
    for spec in probe:
        result_arrays[spec] = np.array(recorded[spec]).reshape(T, -1, 1)
    return result_arrays
