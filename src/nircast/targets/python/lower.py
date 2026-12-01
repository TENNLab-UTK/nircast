"""`PopulationGraph` to `PythonPlan`: buffers, kernels, and the schedule.

The Python target's pass list. Every numpy-specific decision is made here, producing a
plan that can be asserted on without running it. The steps, in order:

1. Specialize: `analysis.peephole` over each population's folded ``specialized`` AST.
2. Eliminate dead state (release builds only): a state nothing reads and ``probes=``
   does not name is dropped before any register is allocated for it.
3. Check capabilities against the AST the emitter walks.
4. Type the buffers: ``real`` is ``float64`` (a scaled ``int64`` under generic
   ``fixed<w,f>``), ``int`` is ``int64``, ``bool`` is ``bool_``.
5. Lower each block into a source read plus a pipeline, choosing a kernel per matrix.
6. Answer liveness: which state registers can be written in place.
7. Enumerate every allocation, which is both what ``__init__`` emits and what the
   memory budget counts.

Narrowing: a value entering an ``int``-declared port must be an integer, and the
reference raises on a non-integral value (`ops.coerce_literal`). The weights feeding
such a port are checked and cast to ``int64`` at compile time, but a real-valued source
(a boundary, or a neuron with a ``real`` output port) cannot be made integral at
compile time. Those blocks compute in ``float64`` and convert once at the destination,
under a debug-mode integrality check. Integer-valued ``float64`` sums are exact below
2^53, so this costs an ``n_out``-element copy per timestep and no accuracy. Every other
block accumulates directly in its port's dtype.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from nirx.primitives.expr import Literal, PrimitiveDef
from nirx.primitives.ops import OPS
from nirx.primitives.types import DType

from nircast.analysis.cost_report import build_report
from nircast.analysis.dce import eliminate_dead_state, resolve_probes
from nircast.analysis.hoist import hoist_graph
from nircast.analysis.native_int import is_native_integer
from nircast.analysis.peephole import peephole
from nircast.analysis.ranges import (
    RangeReport,
    check_delay_placement,
    check_ranges,
    escape_bound,
    infer_ranges,
    node_override_bound,
)
from nircast.diagnostics import NircastError, Severity, collect, emit, raise_if_errors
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
    pad_empty_rows,
    population_fingerprint,
)
from nircast.ir.scale import accumulate_shift, check_unweighted_scale_f_into_int
from nircast.targets.base import CompileConfig, check_capabilities
from nircast.targets.python.capabilities import PYTHON_CAPABILITIES
from nircast.targets.python.costs import Costs, CostsProvenance, load_costs
from nircast.targets.python.emitters import EMITTERS, SCRATCH_FORMS
from nircast.targets.python.plan import (
    AnyBlockPlan,
    ArrayRef,
    BlockPlan,
    BoundaryPlan,
    BufferSpec,
    Candidate,
    ConvKernel,
    DirectRead,
    ExpandedMatvec,
    MatrixKernel,
    MatvecStep,
    PoolKernel,
    PopulationPlan,
    PostDelayStep,
    PythonPlan,
    Read,
    ScalarBlockPlan,
    ScalarMatrix,
    ScalarPostDelay,
    ScalarRow,
    ScalarSource,
    ScalarStage,
    Selection,
    SourcePlan,
    SpatialKernel,
    SpatialStep,
    Step,
    WindowGather,
)
from nircast.targets.python.selection import (
    OBJECTIVES,
    Cost,
    gather_read_cost,
    matvec_cost,
    rank,
    scalar_body_cost,
    scalar_sync_cost,
    ufunc_cost,
)

__all__ = ["lower"]

#: numpy calls per emitter form, as in `emit._Population._call`. The cost model counts
#: calls rather than AST values because `select` is three calls and `sigmoid` four.
_CALLS_PER_FORM = {"ufunc": 1, "clip": 1, "select": 3, "real_to_int": 2, "sigmoid": 4}

_NUMPY_DTYPE = {
    DType.BOOL: "bool",
    DType.INT: "int64",
    DType.REAL: "float64",
}


def _dtype_of(dtype: DType | None) -> str:
    """A declared `DType` as the numpy dtype that realizes it.

    ``None`` is an undeclared boundary and takes the default. This is the
    ``float64``/native-integer mapping only; generic ``fixed<w,f>`` also maps ``real``
    to ``int64``, via ``_realized_dtype``.
    """
    return "float64" if dtype is None else _NUMPY_DTYPE[dtype]


def _realized_dtype(dtype: DType | None, *, generic_fixed: bool) -> str:
    """`_dtype_of`, plus the generic `fixed<w,f>` realization.

    A ``real``-declared value under generic fixed-point is a scaled ``int64``; the
    emitter, not the type system, tracks that it carries fractional bits.
    """
    base = _dtype_of(dtype)
    return "int64" if generic_fixed and base == "float64" else base


def _quantize(value: float, frac_bits: int) -> int:
    """Round-to-nearest compile-time quantization of a folded `real` constant.

    Runtime multiplies truncate to save hardware; this runs once at compile time, so
    it rounds.
    """
    return round(value * (1 << frac_bits))


def _quantize_array(values: np.ndarray, frac_bits: int) -> np.ndarray:
    """`_quantize`, over an array of per-neuron real values (weights, biases, init)."""
    return np.rint(values * (1 << frac_bits)).astype(np.int64)


#: Ops that stay correct as scaled-`int64` arithmetic under generic `fixed<w,f>` when
#: every real operand is at the same `frac_bits` scale: affine ops, `mul` (truncated,
#: see `emit.py`) and comparisons. Any other op on a real-valued runtime quantity (a
#: transcendental, division, a real-to-int cast, a stochastic draw) has no fixed-point
#: realization here and is refused by name.
_FIXED_SAFE_OPS = frozenset({
    "add", "sub", "mul", "neg", "min", "max", "abs", "clamp", "select",
    "lt", "le", "gt", "ge", "eq", "ne",
})

#: Ops hoisting (`analysis/hoist.py`) removes from a ``domain='fixed'`` datapath when
#: they sit over a per-neuron-varying parameter, since `_check_domain` refuses them on a
#: real-valued runtime quantity. Not applied under ``float64``, where the runtime op is
#: legal and hoisting would trade numpy's vectorized evaluation for `ops.apply`'s scalar
#: one.
_FIXED_HOISTED_OPS = frozenset(
    {"div", "exp", "log", "sigmoid", "tanh", "floor", "ceil"}
)


#: Spatial stages. A block carrying one always builds in array mode: no scalar codegen
#: exists for them, so `_decide_consumer` marks scalar infeasible for its consumer.
_SPATIAL_STAGE_TYPES = (Conv1dStage, Conv2dStage, SumPool2dStage, AvgPool2dStage)
_SpatialStage = Conv1dStage | Conv2dStage | SumPool2dStage | AvgPool2dStage


def _has_spatial_stage(blocks: list[tuple[str, Block]]) -> bool:
    return any(
        isinstance(stage, _SPATIAL_STAGE_TYPES)
        for _, block in blocks
        for stage in block.stages
    )


def _narrows(source: str, destination: str) -> bool:
    """Whether writing ``source`` into ``destination`` needs an explicit conversion."""
    return not np.can_cast(np.dtype(source), np.dtype(destination), casting="same_kind")


# -- lowering --------------------------------------------------------------------------


class _Lowering:
    """One compilation's mutable scratch. `lower` is the only entry point."""

    def __init__(self, graph: PopulationGraph, config: CompileConfig) -> None:
        self.graph = graph
        self.config = config
        self.arrays: dict[str, np.ndarray] = {}
        self.buffers: list[BufferSpec] = []
        self.pop_key: dict[str, str] = {}
        self.boundary_key: dict[str, str] = {}
        self.asts: dict[str, PrimitiveDef] = {}
        #: ``(vertex, port)`` to ring depth; 0 means no ring, read the output buffer.
        self.history: dict[tuple[str, str], int] = {}
        #: Destination vertex to its incoming blocks, as ``(plan key, block)``.
        self.incoming: dict[str, list[tuple[str, Block]]] = {}
        #: Consumer vertex to its ``array``/``scalar`` decision.
        self.tier: dict[str, Selection] = {}
        #: Consumer vertex to emitted scalar statements, per batch column.
        self.statements: dict[str, int] = {}
        #: Kernel key to its ``dense``/``sparse`` decision, made only where array won.
        self.kernels: dict[str, Selection] = {}
        self.costs: Costs
        self.provenance: CostsProvenance
        #: Set by `lower()` after `_check_domain`, before `populations()`. `state_clip`
        #: uses it to tell a proven-finite state (no clip needed: the register is sized
        #: to the proof) from one `escape_bound` had to fall back for.
        self.range_report: RangeReport | None = None

    # -- naming --------------------------------------------------------------------

    def key_of(self, vertex: str) -> str:
        key = self.pop_key.get(vertex) or self.boundary_key.get(vertex)
        if key is None:  # pragma: no cover - the verifier rejects a dangling block
            raise NircastError("internal", f"no plan key for vertex {vertex!r}")
        return key

    def store(self, key: str, array: np.ndarray) -> ArrayRef:
        self.arrays[key] = array
        return ArrayRef(key, tuple(int(dim) for dim in array.shape), str(array.dtype))

    def buffer(
        self,
        name: str,
        shape: tuple[int | None, ...],
        dtype: str,
        role: str,
        init: ArrayRef | Literal | None = None,
    ) -> str:
        self.buffers.append(BufferSpec(name, shape, dtype, role, init))
        return name

    # -- phase 1: populations ------------------------------------------------------

    def assign_keys(self) -> None:
        for index, population in enumerate(self.graph.populations):
            self.pop_key[population.id] = f"p{index}"
        for index, boundary in enumerate(self.graph.boundaries):
            self.boundary_key[boundary.name] = f"bd{index}"

    def specialize(self) -> None:
        """Peephole each population's AST; the emitter sees only the result."""
        for population in self.graph.populations:
            self.asts[population.id] = peephole(population.specialized)

    def eliminate_dead_state(self) -> None:
        """Release builds drop state nothing reads, unless it is probed.

        Runs on `self.asts` in place, after `specialize()` and before anything reads
        them, so a dead state's ops disappear with it. Debug builds keep everything.
        """
        if self.config.mode != "release":
            return
        keep = resolve_probes(self.graph, self.config.probes, self.asts)
        eliminated: dict[tuple[str, str], list[str]] = {}
        for population in self.graph.populations:
            reduced, dead = eliminate_dead_state(
                self.asts[population.id], keep.get(population.id, frozenset())
            )
            if not dead:
                continue
            self.asts[population.id] = reduced
            for name in dead:
                key = (population.primitive.name, name)
                eliminated.setdefault(key, []).append(population.id)
        for (primitive_name, name), affected in sorted(eliminated.items()):
            emit(
                "dead-state",
                f"state {name!r} of {primitive_name!r} is never read; it has been "
                f"eliminated\n"
                f"  affects:  {sorted(affected)}\n"
                f"  fix:      pass probes=[...] naming it at compile time to keep it",
                severity=Severity.WARNING,
            )

    def measure_history(self) -> None:
        """Ring depth per ``(vertex, port)``: the max over every block reading it.

        Two blocks reading one population share one buffer. Each still slices only as
        deep as it needs (`_read_depth`), so sharing does not widen any index space.
        """
        for block in self.graph.blocks:
            key = (block.src, block.src_port)
            self.history[key] = max(self.history.get(key, 0), _read_depth(block))

    # -- strategy selection --------------------------------------------------------

    def index_blocks(self) -> None:
        """Group blocks by the vertex that consumes them.

        The population tier is decided per consumer, over its gathers plus its body,
        because a scalar body subsumes its gathers.
        """
        for index, block in enumerate(self.graph.blocks):
            self.incoming.setdefault(block.dst, []).append((f"b{index}", block))

    def decide(self) -> None:
        """Rank kernels, then tiers, for every consumer.

        Array mode costs "best block kernels plus array body", so kernels are chosen
        first. Where scalar then wins, those kernel selections are discarded and the
        blocks are rebuilt in scalar form.
        """
        for population in self.graph.populations:
            ast = self.asts[population.id]
            self._decide_consumer(
                population.id,
                n=population.n,
                array_body=self._array_body_cost(ast, population.n),
                scalar_body=self._scalar_body_statements(ast, population.n),
                sync=self._scalar_sync(ast, population.n),
            )
        for boundary in self.graph.boundaries:
            if boundary.kind != "output":
                continue
            # A boundary has no body: its cost is the gather plus writing the result
            # back into the buffer a caller reads.
            self._decide_consumer(
                boundary.name,
                n=boundary.n,
                array_body=Cost(0.0, 0),
                scalar_body=0,
                sync=(0, 0, 1, boundary.n),
            )

    def _decide_consumer(
        self,
        vertex: str,
        *,
        n: int,
        array_body: Cost,
        scalar_body: int,
        sync: tuple[int, int, int, int],
    ) -> None:
        batch = max(self.config.batch, 1)
        blocks = self.incoming.get(vertex, [])
        key = self.key_of(vertex)

        pinned_kernel = self._pinned_kernel(blocks)
        forced, forced_reason = self._tier_override(key, vertex, pinned_kernel)

        ports = {block.dst_port for _, block in blocks}
        # Array mode zeroes each port before accumulating into it; scalar starts its
        # accumulator at zero for free. Leaving this out would flatter array mode on
        # the narrow populations where the decision is closest.
        array = array_body + Cost(
            ufunc_cost(len(ports), n, batch, self.costs), 0
        )
        kernels: dict[str, Selection] = {}
        for block_key, block in blocks:
            cost, chosen = self._array_block_cost(block_key, block, batch)
            array = array + cost
            kernels.update(chosen)

        statements = scalar_body
        loads, load_elements, stores, store_elements = sync
        sources: dict[tuple[str, int], int] = {}
        for _, block in blocks:
            statements += _scalar_statements(block)
            source = self._scalar_source(block)
            sources[(source.buffer, source.window_depth)] = source.elements
        loads += len(sources)
        load_elements += sum(sources.values())
        # Every port a scalar consumer gathers into must still be materialized: the
        # probe grammar can name it at runtime, so it must be current every timestep.
        stores += len(ports)
        store_elements += n * len(ports)

        spatial = _has_spatial_stage(blocks)
        note = None
        if spatial:
            # No scalar form exists for a spatial stage, so scalar is filtered as a hard
            # constraint rather than costed.
            note = (
                "fed by a spatial stage (Conv1d/Conv2d/SumPool2d/AvgPool2d); scalar "
                "codegen for structural nodes is not built"
            )
        elif statements > self.config.max_statements:
            note = (
                f"{statements} statements exceeds the --max-statements cap of "
                f"{self.config.max_statements}"
            )
        scalar_cost = Cost(
            batch * (
                scalar_sync_cost(
                    loads, load_elements, stores, store_elements, self.costs
                )
                + scalar_body_cost(statements, self.costs)
            ),
            0,
        )

        entries: list[tuple[str, Cost | None, str | None]] = [
            ("array", array, None),
            ("scalar", scalar_cost, note),
        ]
        if forced is not None and note is not None and forced == "scalar":
            if spatial:
                raise NircastError(
                    "infeasible-strategy",
                    f"strategy override pins {vertex!r} to 'scalar', but {note}\n"
                    f"  fix:   pin 'array' instead, or drop the override",
                )
            raise NircastError(
                "infeasible-strategy",
                f"strategy override pins {vertex!r} to 'scalar', but {note}\n"
                f"  note:  the cap is a constraint rather than a cost "
                f"term, so an override cannot defeat it\n"
                f"  fix:   raise --max-statements, or pin 'array'",
            )
        winner, reason, records = rank(
            entries,
            self.config.objective,
            forced=forced,
            forced_reason=forced_reason,
        )
        self.tier[vertex] = _selection(winner, reason, records)
        self.statements[vertex] = statements if winner == "scalar" else 0
        if winner == "array":
            self.kernels.update(kernels)

    def _pinned_kernel(self, blocks: list[tuple[str, Block]]) -> str | None:
        """The first block key carrying an explicit dense/sparse pin, if any."""
        for block_key, block in blocks:
            for stage_key in _kernel_keys(block_key, block):
                if self._override(stage_key, block, ("dense", "sparse")) is not None:
                    return stage_key
        return None

    def _tier_override(
        self, key: str, vertex: str, pinned_kernel: str | None
    ) -> tuple[str | None, str]:
        """Resolve the population tier's override, and the two conflict rules.

        A pin on a block kernel only makes sense in array mode, so it promotes its
        consumer to array and says so. Pinning both a kernel and ``scalar`` on the same
        consumer is contradictory and an error naming both.
        """
        overrides = self.config.strategy_overrides
        explicit = None
        for name in (key, vertex):
            if name in overrides:
                explicit = overrides[name]
                break
        if explicit is None and overrides.get("*") in ("array", "scalar"):
            explicit = overrides["*"]

        if explicit is not None and explicit not in ("array", "scalar"):
            raise NircastError(
                "unknown-strategy",
                f"strategy {explicit!r} is not one of ['array', 'scalar']",
            )
        if pinned_kernel is not None:
            if explicit == "scalar":
                raise NircastError(
                    "conflicting-strategy",
                    f"{vertex!r} is pinned to 'scalar', but {pinned_kernel!r} is "
                    f"pinned to a matrix kernel\n"
                    f"  note:  a scalar consumer subsumes its blocks' kernels, so "
                    f"there is no dense/sparse choice left to make\n"
                    f"  fix:   drop one of the two pins",
                )
            return "array", f"array (forced by strategy override on {pinned_kernel!r})"
        if explicit is not None:
            return explicit, "override"
        return None, "override"

    # -- costing -------------------------------------------------------------------

    def _array_body_cost(self, ast: PrimitiveDef, n: int) -> Cost:
        """What `emit._Population.body` costs: one term per numpy call it makes."""
        batch = max(self.config.batch, 1)
        calls = ast.rng_taps
        for node in ast.values:
            if node.args:
                calls += _CALLS_PER_FORM[EMITTERS[node.op].form]
        commit = _liveness(ast)
        calls += sum(1 for in_place in commit.values() if not in_place)
        calls += len(ast.outputs) + (1 if ast.fired is not None else 0)
        temporaries = len(_temporaries(ast, commit)) + len(_scratches(ast))
        return Cost(
            ufunc_cost(calls, n, batch, self.costs),
            temporaries * n * batch * 8,
        )

    def _scalar_body_statements(self, ast: PrimitiveDef, n: int) -> int:
        return sum(1 for node in ast.values if node.args) * n

    def _scalar_sync(self, ast: PrimitiveDef, n: int) -> tuple[int, int, int, int]:
        """`(loads, load elements, stores, store elements)` for one population body.

        Loads are the state registers some value reads plus each RNG tap's block.
        Stores are every register, every output port and `fired`; all are probeable,
        so none may be left stale.
        """
        reads = sum(
            1 for decl in ast.state if _state_leaf(ast, decl.name) is not None
        )
        loads = reads + ast.rng_taps
        stores = len(ast.state) + len(ast.outputs) + (1 if ast.fired is not None else 0)
        return loads, loads * n, stores, stores * n

    def _array_block_cost(
        self, key: str, block: Block, batch: int
    ) -> tuple[Cost, dict[str, Selection]]:
        """Cost this block in array mode, choosing each matrix's kernel on the way."""
        dst_dtype = self._port_dtype(block.dst, block.dst_port)
        src_dtype = self._source_dtype(block)
        work = src_dtype if _narrows(src_dtype, dst_dtype) else dst_dtype
        width = int(np.dtype(work).itemsize)

        total = Cost(0.0, 0)
        chosen: dict[str, Selection] = {}
        head = block.stages[0] if block.stages else None
        if isinstance(head, DelayStage):
            depths = np.asarray(head.delay, dtype=np.int64).reshape(-1)
            if _uniform_depth(depths) is None:
                elements = (int(depths.max(initial=0)) + 1) * block.n_in
                total = total + Cost(
                    gather_read_cost(elements, batch, self.costs),
                    block.n_in * batch * width,
                )

        for stage_key, stage in _kernel_stages(key, block):
            n_in = stage.n_in
            if stage.delays is not None:
                n_in = (int(stage.delays.max(initial=0)) + 1) * stage.n_in
            selection, cost = self._kernel_selection(
                stage_key, block, n_in, stage.n_out, stage.nnz, batch, width
            )
            chosen[stage_key] = selection
            total = total + cost

        for spatial_stage in block.stages:
            if isinstance(spatial_stage, _SPATIAL_STAGE_TYPES):
                total = total + self._spatial_cost(spatial_stage, batch, width)

        for tail in block.stages[1:] if block.stages else ():
            if isinstance(tail, DelayStage):
                n = int(np.asarray(tail.delay, dtype=np.int64).size)
                total = total + Cost(
                    2 * self.costs.numpy_call, 2 * (tail.max_delay + 1) * n * width
                )
        # The `np.add` placing the block's contribution into the port.
        total = total + Cost(ufunc_cost(1, block.n_out, batch, self.costs), 0)
        return total, chosen

    def _kernel_selection(
        self,
        key: str,
        block: Block,
        n_in: int,
        n_out: int,
        nnz: int,
        batch: int,
        width: int,
    ) -> tuple[Selection, Cost]:
        """The kernel tier: `dense` versus `sparse`, filter then rank."""
        entries: list[tuple[str, Cost | None, str | None]] = []
        for name in ("sparse", "dense"):
            cost = matvec_cost(name, n_in, n_out, nnz, batch, self.costs, width)
            note = None
            if name == "dense" and self.config.deterministic:
                # Multithreaded GEMM summation order varies with thread count, so
                # `float64` results vary in the last ulp. The CSR kernel sums in index
                # order, so determinism removes dense as a hard constraint.
                note = "deterministic=True excludes multithreaded BLAS"
            elif (
                self.config.memory_cap is not None
                and cost.memory > self.config.memory_cap
            ):
                note = (
                    f"{cost.memory} bytes exceeds the --memory-cap of "
                    f"{self.config.memory_cap}"
                )
            entries.append((name, cost, note))

        forced = self._override(key, block, ("dense", "sparse"))
        if forced is not None:
            record = dict((name, note) for name, _cost, note in entries)
            if record.get(forced):
                raise NircastError(
                    "infeasible-strategy",
                    f"strategy override pins {key!r} to {forced!r}, but "
                    f"{record[forced]}\n"
                    f"  note:  constraints filter candidates and "
                    f"objectives rank the survivors; an override reaches only the "
                    f"ranking",
                )
        winner, reason, records = rank(entries, self.config.objective, forced=forced)
        selection = _selection(winner, reason, records)
        chosen = next(c for name, c, _ in entries if name == winner)
        assert chosen is not None
        return selection, chosen

    def populations(self) -> tuple[PopulationPlan, ...]:
        return tuple(self._population(p) for p in self.graph.populations)

    def _population(self, population: Population) -> PopulationPlan:
        key = self.pop_key[population.id]
        ast = self.asts[population.id]
        n = population.n
        selection = self.tier[population.id]
        scalar = selection.strategy == "scalar"

        # Under `domain='fixed'`, a non-native-integer population realizes every
        # `real` value as a scaled `int64` and quantizes every `real` literal and array
        # once at compile time (round to nearest). `frac_bits` is `0` for `float64` and
        # for native-integer.
        generic_fixed = self.config.domain == "fixed" and not is_native_integer(ast)
        frac_bits = self.config.frac_bits if generic_fixed else 0

        def dtype_of(dtype: DType | None) -> str:
            return _realized_dtype(dtype, generic_fixed=generic_fixed)

        params: dict[str, ArrayRef] = {}
        scalar_params: dict[str, tuple[Literal, ...]] = {}
        for name in sorted(population.params):
            value = population.params[name]
            if not isinstance(value, np.ndarray):
                continue  # uniform: folding consumed it, no leaf reads it
            declared = _declared_param_dtype(ast, name)
            dtype = dtype_of(declared)
            real = np.asarray(value)
            values = (
                _quantize_array(real, frac_bits)
                if generic_fixed and declared is DType.REAL
                else np.asarray(real, dtype=dtype)
            ).reshape(n, 1)
            if scalar:
                # Inlined into the source. Only one of `params` and `scalar_params`
                # is populated, so no unread array ships in the `.npz`.
                scalar_params[name] = tuple(
                    _py(entry, dtype) for entry in values.reshape(-1)
                )
                continue
            stored = self.store(f"{key}.param.{name}", values)
            params[name] = stored
            self.buffer(f"_pm_{key}_{name}", (n, 1), dtype, "param", stored)

        init: dict[str, ArrayRef | Literal] = {}
        state_dtype: dict[str, str] = {}
        for decl in ast.state:
            dtype = dtype_of(decl.dtype)
            state_dtype[decl.name] = dtype
            value = population.init.get(decl.name, decl.init)
            quantize = generic_fixed and decl.dtype is DType.REAL
            if isinstance(value, np.ndarray):
                stored_values = (
                    _quantize_array(value, frac_bits)
                    if quantize
                    else np.asarray(value, dtype=dtype)
                ).reshape(n, 1)
                init[decl.name] = self.store(f"{key}.init.{decl.name}", stored_values)
            elif quantize:
                init[decl.name] = _quantize(float(value), frac_bits)
            else:
                init[decl.name] = _scalar(value, decl.dtype)
            self.buffer(
                f"_s_{key}_{decl.name}", (n, None), dtype, "state", init[decl.name]
            )

        in_ports = {decl.name: dtype_of(decl.dtype) for decl in ast.inputs}
        out_ports = {decl.name: dtype_of(decl.dtype) for decl in ast.outputs}
        for port, dtype in in_ports.items():
            self.buffer(f"_g_{key}_{port}", (n, None), dtype, "gather")
        for port, dtype in out_ports.items():
            self.buffer(f"_o_{key}_{port}", (n, None), dtype, "output")
        if ast.fired is not None:
            self.buffer(f"_f_{key}", (n, None), "bool", "output")

        commit = _liveness(ast)
        # Scalar keeps every intermediate in a Python local, so it needs no
        # temporaries, no scratch, and no liveness answer: a local per SSA value reads
        # the timestep-start register without a shadow.
        if not scalar:
            for value_id in _temporaries(ast, commit):
                self.buffer(
                    f"_t_{key}_{value_id}",
                    (n, None),
                    dtype_of(ast.values[value_id].type),
                    "temp",
                )
            # `select` needs a buffer for the negated condition of its second masked
            # copy; `floor`/`ceil` need a float landing pad because `out=` refuses the
            # cast into the int64 result (see `emitters.SCRATCH_FORMS`).
            for value_id, dtype in _scratches(ast):
                self.buffer(f"_c_{key}_{value_id}", (n, None), dtype, "temp")
        # Chunked pre-draw: one `(chunk, n, B)` block per tap, refilled every `chunk`
        # timesteps (codegen in `emit.py`).
        chunk = self.config.rng_chunk
        for tap in range(ast.rng_taps):
            self.buffer(f"_x_{key}_{tap}", (chunk, n, None), "float64", "rng")

        history = {
            port: self.history.get((population.id, port), 0) for port in out_ports
        }
        for port, depth in history.items():
            if depth:
                self._ring(key, port, n, depth, out_ports[port])

        # Saturating registers. `escape_bound` returns `assumed=True` for a declared
        # `range=` (a user assertion, not a proof) and for a state inference cannot
        # bound and nothing declares (the word-length default). Both need a runtime
        # clip. A state inference proves finite needs none: its register, sized to the
        # proof, cannot hold an out-of-range value.
        state_clip: dict[str, tuple[Literal, Literal]] = {}
        if self.config.domain != "float64":
            assert self.range_report is not None  # set by `lower()` before this runs
            pop_ranges = self.range_report.state.get(population.id, {})
            for decl in ast.state:
                inferred = pop_ranges.get(decl.name)
                if inferred is None:
                    continue
                bound, assumed = escape_bound(
                    decl, inferred,
                    max_width=self.config.max_width, frac_bits=frac_bits,
                    node_override=node_override_bound(population, decl.name),
                )
                if not assumed:
                    continue
                lo, hi = float(np.min(bound.lo)), float(np.max(bound.hi))
                if generic_fixed and decl.dtype is DType.REAL:
                    state_clip[decl.name] = (
                        _quantize(lo, frac_bits), _quantize(hi, frac_bits),
                    )
                else:
                    state_clip[decl.name] = (
                        _scalar(lo, decl.dtype), _scalar(hi, decl.dtype),
                    )

        return PopulationPlan(
            key=key,
            id=population.id,
            level=population.level,
            n=n,
            ast=ast,
            params=params,
            init=init,
            in_ports=in_ports,
            out_ports=out_ports,
            history=history,
            commit=commit,
            rng_taps=ast.rng_taps,
            rng_chunk=chunk,
            selection=selection,
            statements=self.statements.get(population.id, 0),
            scalar_params=scalar_params,
            origin=population.origin,
            state_clip=state_clip,
            frac_bits=frac_bits,
        )

    def _ring(self, key: str, port: str, n: int, depth: int, dtype: str) -> None:
        """The doubled ring: two writes and a contiguous window, no modulo.

        Allocated only for a delayed port. A source every reader takes at depth 0 has
        no ring.
        """
        self.buffer(f"_h_{key}_{port}", (2 * (depth + 1), n, None), dtype, "history")

    def _accumulate_shift(self, block: Block, stage: Stage) -> int:
        """The truncating shift after ``stage``'s accumulated dot product (see
        `ir/scale.py`): `frac_bits` only when the stage's input is at scale `f`, i.e.
        its source is generic-fixed REAL or an earlier weighted stage made it so."""
        _, dst_generic_fixed = self._port_realization(block.dst, block.dst_port)
        _, src_generic_fixed = self._port_realization(block.src, block.src_port)
        return accumulate_shift(
            block, stage, frac_bits=self.config.frac_bits,
            src_scale_f=src_generic_fixed, dst_generic_fixed=dst_generic_fixed,
        )

    def _output_source_realization(self, name: str) -> tuple[DType | None, bool]:
        """The generic-fixed realization of an output boundary, read off the population
        port feeding it. `Boundary.dtype` is `None` unless the user set `nirx.dtype` on
        the `Output` node."""
        for block in self.graph.blocks:
            if block.dst == name:
                return self._port_realization(block.src, block.src_port)
        return None, False

    def boundaries(self) -> tuple[BoundaryPlan, ...]:
        plans = []
        for boundary in self.graph.boundaries:
            key = self.boundary_key[boundary.name]
            if boundary.kind == "output" and boundary.dtype is None:
                declared, generic_fixed = self._output_source_realization(
                    boundary.name
                )
            else:
                # An input boundary here under `domain='fixed'` has a declared dtype
                # (`check_ranges` requires it). A `real`-declared one always needs
                # generic fixed-point: native-integer populations require int/bool
                # inputs, so it can only feed a non-native population.
                declared = boundary.dtype
                generic_fixed = (
                    self.config.domain == "fixed" and declared is DType.REAL
                )
            frac_bits = self.config.frac_bits if generic_fixed else 0
            dtype = _realized_dtype(declared, generic_fixed=generic_fixed)
            depth = self.history.get((boundary.name, boundary.port), 0)
            role = "output" if boundary.kind == "input" else "gather"
            prefix = "_o" if boundary.kind == "input" else "_g"
            self.buffer(f"{prefix}_{key}", (boundary.n, None), dtype, role)
            if depth:
                self._ring(key, boundary.port, boundary.n, depth, dtype)
            if generic_fixed and boundary.kind == "input":
                # Scratch for quantizing the user-supplied real value before the
                # unsafe cast to int64 (`emit._input_write`), so the loop never
                # allocates.
                self.buffer(f"_qz_{key}", (boundary.n, None), "float64", "temp")
            clip = None
            # `check_ranges` requires a declared `range=` on every input boundary under
            # a domain that needs a width, so the clip is unconditional.
            if (
                boundary.kind == "input"
                and self.config.domain != "float64"
                and boundary.range is not None
            ):
                assert boundary.dtype is not None
                clip = (
                    (
                        _quantize(float(boundary.range[0]), frac_bits),
                        _quantize(float(boundary.range[1]), frac_bits),
                    )
                    if generic_fixed
                    else (
                        _scalar(boundary.range[0], boundary.dtype),
                        _scalar(boundary.range[1], boundary.dtype),
                    )
                )
            plans.append(
                BoundaryPlan(
                    key=key,
                    name=boundary.name,
                    kind=boundary.kind,
                    n=boundary.n,
                    shape=boundary.shape,
                    dtype=dtype,
                    history=depth,
                    selection=self.tier.get(boundary.name),
                    statements=self.statements.get(boundary.name, 0),
                    clip=clip,
                    frac_bits=frac_bits,
                )
            )
        return tuple(plans)

    # -- blocks --------------------------------------------------------------------

    def blocks(self) -> tuple[AnyBlockPlan, ...]:
        """Each block in the spelling its consumer's tier chose."""
        plans: list[AnyBlockPlan] = []
        narrowing: list[str] = []
        for index, block in enumerate(self.graph.blocks):
            key = f"b{index}"
            _, dst_generic_fixed = self._port_realization(block.dst, block.dst_port)
            _, src_generic_fixed = self._port_realization(block.src, block.src_port)
            check_unweighted_scale_f_into_int(
                block, frac_bits=self.config.frac_bits if self.config.domain == "fixed"
                else 0,
                src_scale_f=src_generic_fixed, dst_generic_fixed=dst_generic_fixed,
                dst_is_population=block.dst in self.asts,
            )
            dst_dtype = self._port_dtype(block.dst, block.dst_port)
            if _narrows(self._source_dtype(block), dst_dtype):
                narrowing.append(
                    f"{block.src}:{block.src_port} -> {block.dst}:{block.dst_port}"
                )
            if self.tier[block.dst].strategy == "scalar":
                plans.append(self._scalar_block(key, block))
            else:
                plans.append(self._block(key, block))
        if narrowing:
            emit(
                "narrowing-int-port",
                f"a real-valued source feeds an int-declared port; nothing proves "
                f"it can only ever carry a whole number\n"
                f"  affects:  {sorted(narrowing)}\n"
                f"  effect:   a fractional value here is caught in a debug build "
                f"(`error[non-integral-source]`) and rounded to the nearest integer "
                f"in a release build (`mode` gates checks, not numerics)\n"
                f"  note:     this is the normal shape for a real-valued spike "
                f"output feeding a downstream integer accumulator; the warning fires "
                f"regardless, since a genuinely fractional source is statically "
                f"indistinguishable from that case",
                severity=Severity.WARNING,
            )
        return tuple(plans)

    def _block(self, key: str, block: Block) -> BlockPlan:
        dst_dtype = self._port_dtype(block.dst, block.dst_port)
        src_dtype = self._source_dtype(block)
        narrowing = _narrows(src_dtype, dst_dtype)
        # A narrowing block computes in the source's dtype and converts once at the
        # destination; every other block works in the destination's dtype throughout.
        work = src_dtype if narrowing else dst_dtype

        read, remaining = self._read(key, block, src_dtype, work)
        first = len(block.stages) - len(remaining)
        steps: list[Step] = [
            self._step(key, first + offset, block, stage, work)
            for offset, stage in enumerate(remaining)
        ]

        # The block's contribution before placement. Each stage writes its own buffer,
        # sized by its output width, since two matrices in series can change width.
        # `None` means the read is a view and nothing materializes (an identity block).
        result = steps[-1].out if steps else read.out
        if result is None and narrowing:
            # Nothing materialized, but the contribution still needs converting, so it
            # needs somewhere to land.
            result = self.buffer(f"_r_{key}", (block.n_out, None), work, "scratch")

        return BlockPlan(
            key=key,
            src=block.src,
            src_port=block.src_port,
            dst=block.dst,
            dst_port=block.dst_port,
            delay_kind=block.delay_kind,
            read=read,
            steps=tuple(steps),
            n_in=block.n_in,
            n_out=block.n_out,
            dst_offset=block.dst_offset,
            result=result,
            dtype=dst_dtype,
        )

    def _read(
        self, key: str, block: Block, src_dtype: str, work: str
    ) -> tuple[Read, tuple[Stage, ...]]:
        """How the block's first values arrive. Delay is read at the head.

        After normalization a delay can only be the first stage, so this consumes at
        most one stage.
        """
        head = block.stages[0] if block.stages else None
        src_key = self.key_of(block.src)
        ring = f"_h_{src_key}_{block.src_port}"

        if isinstance(head, DelayStage):
            return (
                self._window_gather(
                    key, ring, head, block.src_offset, block.n_in, src_dtype
                ),
                block.stages[1:],
            )

        if isinstance(head, MatrixStage) and head.delays is not None:
            return (
                self._expanded(key, ring, head, block, work),
                block.stages[1:],
            )

        source = self._source_buffer(block)
        return (
            DirectRead(
                source=source,
                offset=block.src_offset,
                n=block.n_in,
                dtype=src_dtype,
            ),
            block.stages,
        )

    def _window_gather(
        self,
        key: str,
        ring: str,
        stage: DelayStage,
        offset: int,
        n: int,
        dtype: str,
    ) -> WindowGather:
        """Axonal: one depth per presynaptic element, as a single `take`.

        When every element has the same depth (a scalar delay, a cut recurrent edge),
        this is a plain ``window[d]`` view with no gather.
        """
        depths = np.asarray(stage.delay, dtype=np.int64).reshape(-1)
        window_depth = int(depths.max(initial=0))
        uniform = _uniform_depth(depths)

        index = None
        out = None
        if uniform is None:
            n_src = depths.size
            flat = depths * n_src + np.arange(n_src, dtype=np.int64)
            index = self.store(f"{key}.axonal", flat[offset : offset + n])
            out = self.buffer(f"_rd_{key}", (n, None), dtype, "scratch")

        return WindowGather(
            ring=ring,
            window_depth=window_depth,
            n=n,
            dtype=dtype,
            offset=offset,
            uniform_depth=uniform,
            index=index,
            out=out,
        )

    def _expanded(
        self, key: str, ring: str, stage: MatrixStage, block: Block, work: str
    ) -> ExpandedMatvec:
        """Fold the delay into the matrix's column space.

        Column ``d*n_src + j`` carries the weight from source ``j`` at depth ``d``, so
        the read is a contiguous view and the call count is one however many distinct
        delays exist.
        """
        assert stage.delays is not None
        n_src = stage.n_in
        window_depth = int(stage.delays.max(initial=0))
        columns = stage.indices + stage.delays * n_src

        rows = np.repeat(
            np.arange(stage.n_out, dtype=np.int64), np.diff(stage.indptr)
        )
        expanded = _csr_from_coo(
            rows, columns, stage.data, stage.n_out, (window_depth + 1) * n_src
        )
        kernel = self._matrix_kernel(
            f"{key}.head", block, expanded, stage.bias, work, expanded_from=stage
        )
        out = self.buffer(f"_rd_{key}", (block.n_out, None), work, "scratch")
        return ExpandedMatvec(
            ring=ring,
            window_depth=window_depth,
            n_src=n_src,
            kernel=kernel,
            out=out,
        )

    def _step(
        self, key: str, position: int, block: Block, stage: Stage, work: str
    ) -> Step:
        if isinstance(stage, MatrixStage):
            name = f"{key}.s{position}"
            kernel = self._matrix_kernel(name, block, stage, stage.bias, work)
            out = self.buffer(
                f"_r{position}_{key}", (kernel.n_out, None), work, "scratch"
            )
            return MatvecStep(kernel, out)
        if isinstance(stage, DelayStage):
            return self._post_delay(key, position, stage, work)
        if isinstance(stage, _SPATIAL_STAGE_TYPES):
            name = f"{key}.s{position}"
            spatial_kernel = self._spatial_kernel(name, block, stage, work)
            out = self.buffer(
                f"_r{position}_{key}",
                (int(np.prod(spatial_kernel.out_shape)), None),
                work,
                "scratch",
            )
            return SpatialStep(spatial_kernel, out)
        raise NircastError(  # pragma: no cover - capability check rejects these first
            "unsupported-stage", f"{type(stage).__name__} reached target lowering"
        )

    def _post_delay(
        self, key: str, position: int, stage: DelayStage, work: str
    ) -> PostDelayStep:
        """The `post` residue: a delay on currents, buffered by the block.

        Retiming could not move it (a biased matrix or a non-uniform delay), so the
        delayed value is computed nowhere else and the ring belongs to the block.
        """
        depths = np.asarray(stage.delay, dtype=np.int64).reshape(-1)
        depth = int(depths.max(initial=0))
        n = depths.size
        uniform = _uniform_depth(depths)

        index = None
        if uniform is None:
            index = self.store(
                f"{key}.post{position}",
                depths * n + np.arange(n, dtype=np.int64),
            )

        buffer = self.buffer(
            f"_d_{key}_{position}", (2 * (depth + 1), n, None), work, "post"
        )
        out = None
        if uniform is None:
            out = self.buffer(f"_r{position}_{key}", (n, None), work, "scratch")
        return PostDelayStep(
            buffer=buffer,
            depth=depth,
            n=n,
            dtype=work,
            uniform_depth=uniform,
            index=index,
            out=out,
        )

    # -- the scalar spelling of a block --------------------------------------------

    def _source_width(self, vertex: str) -> int:
        """One frame's width: the source buffer's, not the reading block's slice.

        This keeps the flat index space unambiguous when two blocks read overlapping
        slices of one population, so they can share one loaded list.
        """
        population = self.graph.by_id.get(vertex)
        if population is not None:
            return int(population.n)
        return int(self.graph.by_boundary[vertex].n)

    def _scalar_source(self, block: Block) -> ScalarSource:
        """Where a scalar block reads, and how deep.

        A delay is only ever read at the head of a block.
        """
        src_key = self.key_of(block.src)
        width = self._source_width(block.src)
        ring = f"_h_{src_key}_{block.src_port}"
        head = block.stages[0] if block.stages else None
        if isinstance(head, DelayStage):
            depths = np.asarray(head.delay, dtype=np.int64).reshape(-1)
            return ScalarSource(ring, "window", width, int(depths.max(initial=0)))
        if isinstance(head, MatrixStage) and head.delays is not None:
            return ScalarSource(ring, "window", width, int(head.delays.max(initial=0)))
        return ScalarSource(self._source_buffer(block), "buffer", width, 0)

    def _scalar_block(self, key: str, block: Block) -> ScalarBlockPlan:
        """A block with its weights inlined and its delays folded into the indices.

        As in the array kernel, element ``j`` at depth ``d`` is at ``d * width + j``, so
        every delay kind comes out of this one function.
        """
        dst_dtype = self._port_dtype(block.dst, block.dst_port)
        src_dtype = self._source_dtype(block)
        work = src_dtype if _narrows(src_dtype, dst_dtype) else dst_dtype
        source = self._scalar_source(block)
        width = source.n

        head = block.stages[0] if block.stages else None
        elements = np.arange(block.n_in, dtype=np.int64) + block.src_offset
        if isinstance(head, DelayStage):
            depths = np.asarray(head.delay, dtype=np.int64).reshape(-1)
            column: np.ndarray | None = depths[elements] * width + elements
            remaining, first = block.stages[1:], 1
        elif isinstance(head, MatrixStage) and head.delays is not None:
            column = None
            remaining, first = block.stages, 0
        else:
            column = elements
            remaining, first = block.stages, 0

        stages: list[ScalarStage] = []
        for offset, stage in enumerate(remaining):
            position = first + offset
            if isinstance(stage, MatrixStage):
                stages.append(
                    self._scalar_matrix(block, stage, column, width, work)
                )
                # A later stage reads the previous stage's output list, so its column
                # space is the list's index space.
                column = None
            elif isinstance(stage, DelayStage):
                stages.append(self._scalar_post_delay(key, position, stage, work))
            else:  # pragma: no cover - the capability check rejects these first
                raise NircastError(
                    "unsupported-stage",
                    f"{type(stage).__name__} reached target lowering",
                )

        if not any(isinstance(stage, ScalarMatrix) for stage in stages):
            # An identity block: the contribution is the source itself. Spelled as unit
            # rows so the emitter has one path; a unit weight emits no multiply.
            assert column is not None
            stages.insert(
                0,
                ScalarMatrix(
                    tuple(
                        ScalarRow(((int(column[i]), _one(work)),))
                        for i in range(block.n_out)
                    ),
                    block.n_out,
                ),
            )

        statements = 0
        for built in stages:
            if isinstance(built, ScalarMatrix):
                statements += len(built.rows) + sum(
                    len(row.terms) for row in built.rows
                )
            else:
                statements += built.n
        return ScalarBlockPlan(
            key=key,
            src=block.src,
            src_port=block.src_port,
            dst=block.dst,
            dst_port=block.dst_port,
            delay_kind=block.delay_kind,
            source=source,
            stages=tuple(stages),
            n_in=block.n_in,
            n_out=block.n_out,
            dst_offset=block.dst_offset,
            dtype=dst_dtype,
            statements=statements,
            narrowing=_narrows(src_dtype, dst_dtype),
        )

    def _scalar_matrix(
        self,
        block: Block,
        stage: MatrixStage,
        column: np.ndarray | None,
        width: int,
        work: str,
    ) -> ScalarMatrix:
        """One matrix stage unrolled, with per-neuron specialization.

        A structural zero is already absent from the CSR; an explicit zero is dropped
        here. A unit weight keeps its term but loses its multiply in the emitter, except
        under generic `fixed<w,f>` (`frac_bits > 0`), where every term must be at scale
        `2f` for the shared truncating shift.
        """
        data = self._weights(stage.data, work, block, "weight")
        bias = None
        if stage.bias is not None:
            bias = self._weights(stage.bias, work, block, "bias").reshape(-1)
        frac_bits = self._accumulate_shift(block, stage)

        rows: list[ScalarRow] = []
        for row in range(stage.n_out):
            terms: list[tuple[int, Literal]] = []
            for entry in range(int(stage.indptr[row]), int(stage.indptr[row + 1])):
                weight = data[entry]
                if weight == 0:
                    continue
                index = int(stage.indices[entry])
                if stage.delays is not None:
                    flat = int(stage.delays[entry]) * width + block.src_offset + index
                elif column is not None:
                    flat = int(column[index])
                else:
                    flat = index
                terms.append((flat, _py(weight, work)))
            offset = None
            if bias is not None and bias[row] != 0:
                offset = _py(bias[row], work)
            rows.append(ScalarRow(tuple(terms), offset))
        return ScalarMatrix(tuple(rows), int(stage.nnz), frac_bits)

    def _scalar_post_delay(
        self, key: str, position: int, stage: DelayStage, work: str
    ) -> ScalarPostDelay:
        """The `post` residue, the scalar stage that touches numpy.

        The delayed value is this block's currents, so the ring belongs to the block,
        and rings stay numpy on both tiers. This stage pays an extra store and load.
        """
        depths = np.asarray(stage.delay, dtype=np.int64).reshape(-1)
        depth = int(depths.max(initial=0))
        n = int(depths.size)
        buffer = self.buffer(
            f"_d_{key}_{position}", (2 * (depth + 1), n, None), work, "post"
        )
        return ScalarPostDelay(
            buffer=buffer,
            depth=depth,
            n=n,
            dtype=work,
            depths=tuple(int(value) for value in depths),
        )

    # -- kernel selection ----------------------------------------------------------

    def _matrix_kernel(
        self,
        key: str,
        block: Block,
        stage: MatrixStage,
        bias: np.ndarray | None,
        work: str,
        expanded_from: MatrixStage | None = None,
    ) -> MatrixKernel:
        data = self._weights(stage.data, work, block, "weight")
        selection = self.kernels[key]
        frac_bits = self._accumulate_shift(block, expanded_from or stage)

        bias_ref = None
        if bias is not None:
            values = self._weights(bias, work, block, "bias")
            bias_ref = self.store(f"{key}.bias", values.reshape(stage.n_out, 1))

        if selection.strategy == "dense":
            dense = np.zeros((stage.n_out, stage.n_in), dtype=work)
            rows = np.repeat(
                np.arange(stage.n_out, dtype=np.int64), np.diff(stage.indptr)
            )
            np.add.at(dense, (rows, stage.indices), data)
            return MatrixKernel(
                selection=selection,
                n_in=stage.n_in,
                n_out=stage.n_out,
                nnz=stage.nnz,
                dtype=work,
                bias=bias_ref,
                weight=self.store(f"{key}.weight", dense),
                frac_bits=frac_bits,
            )

        # `np.add.reduceat` on an empty segment returns a neighbouring value rather
        # than 0, so an input-less neuron would get another neuron's current. The IR
        # leaves empty rows alone (padding would inflate nnz and the cost report); this
        # kernel, which needs strictly increasing offsets, pads them.
        padded = stage if not stage.has_empty_rows else pad_empty_rows(stage)
        pad_data = self._weights(padded.data, work, block, "weight")
        stored = int(pad_data.size)
        # One `(nnz, B)` temporary suffices: the gathered columns and the products
        # share it, since the broadcast multiply is elementwise and may write in place.
        scratch = self.buffer(f"_k_{_ident(key)}", (stored, None), work, "temp")
        return MatrixKernel(
            selection=selection,
            n_in=stage.n_in,
            n_out=stage.n_out,
            nnz=stage.nnz,
            dtype=work,
            padded=stage.has_empty_rows,
            bias=bias_ref,
            # `offsets` is `indptr[:-1]`, what `np.add.reduceat` consumes, stored so the
            # hot loop does not rebuild a view and the plan shows what the kernel reads.
            indptr=self.store(f"{key}.indptr", padded.indptr.astype(np.int64)),
            offsets=self.store(f"{key}.offsets", padded.indptr[:-1].astype(np.int64)),
            indices=self.store(f"{key}.indices", padded.indices.astype(np.int64)),
            data=self.store(f"{key}.data", pad_data.reshape(stored, 1)),
            scratch=scratch,
            frac_bits=frac_bits,
        )

    # -- structural nodes: convolution and pooling -------------------------------

    def _spatial_cost(self, stage: _SpatialStage, batch: int, width: int) -> Cost:
        """An approximate GEMM-shaped cost; conv/pool have no measured constants.

        im2col+GEMM's inner loop is a GEMM, so the dense matvec formula over one
        group's ``per_group_in * prod(kernel_size)`` against ``n_out`` stands in. The
        tier decision does not depend on it (scalar is infeasible for spatial stages);
        it only affects the reported cost and the `--memory-cap` check.
        """
        n_out = int(np.prod(stage.out_shape))
        if isinstance(stage, (Conv1dStage, Conv2dStage)):
            per_group_in = stage.in_shape[0] // stage.groups
            taps = int(np.prod(stage.weight.shape[2:]))
            n_in = per_group_in * taps
        else:
            assert isinstance(stage, (SumPool2dStage, AvgPool2dStage))
            n_in = int(np.prod(stage.kernel_size))
        return matvec_cost("dense", n_in, n_out, 0, batch, self.costs, width)

    def _spatial_kernel(
        self, key: str, block: Block, stage: _SpatialStage, work: str
    ) -> SpatialKernel:
        if isinstance(stage, (Conv1dStage, Conv2dStage)):
            return self._conv_kernel(key, block, stage, work)
        assert isinstance(stage, (SumPool2dStage, AvgPool2dStage))
        return self._pool_kernel(key, stage, work)

    def _padded_buffer(
        self, key: str, in_shape: tuple[int, ...], padding: tuple[tuple[int, int], ...],
        dtype: str,
    ) -> str:
        """A spatially zero-padded scratch copy of a spatial stage's source.

        Always materialized, even at zero padding, to keep one code shape. The border
        is zeroed once in `__init__` and never written again; only the interior is
        refreshed every timestep.
        """
        padded_shape: tuple[int | None, ...] = (
            in_shape[0],
            *(
                dim + lo + hi
                for dim, (lo, hi) in zip(in_shape[1:], padding, strict=True)
            ),
            None,
        )
        return self.buffer(f"_pd_{_ident(key)}", padded_shape, dtype, "scratch")

    def _conv_kernel(
        self, key: str, block: Block, stage: Conv1dStage | Conv2dStage, work: str
    ) -> ConvKernel:
        channels_in = stage.in_shape[0]
        channels_out = stage.out_shape[0]
        per_group_in = channels_in // stage.groups
        kernel_size = tuple(int(k) for k in stage.weight.shape[2:])
        taps = int(np.prod(kernel_size))
        plane_out = int(np.prod(stage.out_shape[1:]))

        # `_weights` keys on the destination port's declared dtype, not the stage kind,
        # so a conv weight gets the same quantization (generic fixed) or exactness
        # check (native-integer) as a matrix's.
        weight_flat = np.ascontiguousarray(
            stage.weight.reshape(channels_out, per_group_in * taps)
        )
        weight_ref = self.store(
            f"{key}.weight", self._weights(weight_flat, work, block, "weight")
        )

        bias_ref = None
        if stage.bias is not None:
            # Per-channel bias repeated per output position, the same shape as
            # `MatrixKernel.bias`, so the emitter's bias-add line is shared.
            # Quantization is elementwise, so quantizing before the repeat is
            # equivalent.
            bias_q = self._weights(np.asarray(stage.bias), work, block, "bias")
            bias_full = np.repeat(bias_q, plane_out).reshape(-1, 1)
            bias_ref = self.store(f"{key}.bias", bias_full)

        frac_bits = self._accumulate_shift(block, stage)

        padded = self._padded_buffer(key, stage.in_shape, stage.padding, work)
        im2col = self.buffer(
            f"_ic_{_ident(key)}", (channels_in * taps, plane_out, None), work, "scratch"
        )
        return ConvKernel(
            in_shape=stage.in_shape,
            out_shape=stage.out_shape,
            kernel_size=kernel_size,
            stride=stage.stride,
            padding=stage.padding,
            dilation=stage.dilation,
            groups=stage.groups,
            dtype=work,
            weight=weight_ref,
            bias=bias_ref,
            padded=padded,
            im2col=im2col,
            frac_bits=frac_bits,
        )

    def _pool_kernel(
        self, key: str, stage: SumPool2dStage | AvgPool2dStage, work: str
    ) -> PoolKernel:
        padded = self._padded_buffer(key, stage.in_shape, stage.padding, work)
            # `SumPool2dStage` needs only `padded`: an integer sum is exact in any dtype.
            # A non-`float64` `AvgPool2dStage` needs sign scratch for its rounding
            # integer division (see `emit._Blocks._pool`).
        sign = None
        if isinstance(stage, AvgPool2dStage) and work != "float64":
            sign = self.buffer(
                f"_sg_{_ident(key)}", (int(np.prod(stage.out_shape)), None), work,
                "scratch",
            )
        return PoolKernel(
            in_shape=stage.in_shape,
            out_shape=stage.out_shape,
            kernel_size=stage.kernel_size,
            stride=stage.stride,
            padding=stage.padding,
            average=isinstance(stage, AvgPool2dStage),
            dtype=work,
            padded=padded,
            sign=sign,
        )

    def _override(
        self, key: str, block: Block, candidates: tuple[str, ...]
    ) -> str | None:
        """Every selector decision is individually overridable.

        Four ways to address one: the kernel key (``b3.head``), the block key (``b3``),
        the endpoint spelling a cost report shows, and ``"*"`` for every decision at
        once.

        The wildcard is filtered by candidate set rather than validated against it:
        ``{"*": "dense"}`` applies to matrix kernels and must not error on populations.
        An explicit key naming an unknown strategy is an error.
        """
        overrides = self.config.strategy_overrides
        endpoint = f"{block.src}:{block.src_port}->{block.dst}:{block.dst_port}"
        for name in (key, key.split(".")[0], endpoint):
            if name in overrides:
                value = overrides[name]
                if value not in candidates:
                    raise NircastError(
                        "unknown-strategy",
                        f"strategy {value!r} is not one of {list(candidates)}",
                    )
                return value
        wildcard = overrides.get("*")
        return wildcard if wildcard in candidates else None

    def _weights(
        self, values: np.ndarray, work: str, block: Block, what: str
    ) -> np.ndarray:
        """Cast an array into the block's working dtype, checking integrality.

        Keys on the destination port's declared dtype, since both cases below realize
        as `int64`. A `real`-declared port under generic `fixed<w,f>` quantizes the
        weights by round to nearest, like any folded constant. An `int`-declared port
        requires integer weights, checked and cast; that is what makes a real source's
        `float64` sum exact below 2^53 and the conversion at the port lossless.
        """
        declared, generic_fixed = self._port_realization(block.dst, block.dst_port)
        if generic_fixed:
            return _quantize_array(np.asarray(values), self.config.frac_bits)
        integral = declared is DType.INT
        if not integral or values.dtype.kind == "i":
            return np.ascontiguousarray(values, dtype=work)
        rounded = np.rint(values)
        if not bool(np.all(rounded == values)):
            offender = float(values.reshape(-1)[int(np.argmax(rounded != values))])
            raise NircastError(
                "fractional-weight",
                f"port {block.dst}:{block.dst_port} is declared int, but the {what} "
                f"feeding it has the non-integral entry {offender!r}\n"
                f"  block: {block.src}:{block.src_port} -> "
                f"{block.dst}:{block.dst_port}\n"
                f"  note:  an int port needs a datapath that cannot produce a "
                f"fraction, so int-declared values stay exact",
            )
        return np.ascontiguousarray(rounded, dtype=work)

    # -- dtypes --------------------------------------------------------------------

    def _port_realization(self, vertex: str, port: str) -> tuple[DType | None, bool]:
        """The declared `DType` at ``vertex:port``, and whether it needs generic
        `fixed<w,f>` realization (`domain='fixed'`, `real`-declared, not native-integer).
        Shared by `_port_dtype` and `boundaries` so they agree.

        An output boundary with no declared dtype defers to
        `_output_source_realization`; otherwise a stage feeding an undeclared `Output`
        directly would compute in `float64` while the boundary's gather buffer is
        `int64`. The recursion stops after one step: the feeding block's source is a
        population or an input boundary, never an output boundary.
        """
        ast = self.asts.get(vertex)
        if ast is None:
            boundary = self.graph.by_boundary.get(vertex)
            if (
                boundary is not None
                and boundary.kind == "output"
                and boundary.dtype is None
            ):
                return self._output_source_realization(vertex)
            dtype = self.graph.by_boundary[vertex].dtype
            return dtype, self.config.domain == "fixed" and dtype is DType.REAL
        ports: dict[str, DType] = {decl.name: decl.dtype for decl in ast.inputs}
        ports.update({decl.name: decl.dtype for decl in ast.outputs})
        if port not in ports:
            raise NircastError(  # pragma: no cover - verifier rejects an unknown port
                "internal", f"{vertex!r} has no port {port!r}"
            )
        dtype = ports[port]
        generic_fixed = (
            self.config.domain == "fixed"
            and dtype is DType.REAL
            and not is_native_integer(ast)
        )
        return dtype, generic_fixed

    def _port_dtype(self, vertex: str, port: str) -> str:
        dtype, generic_fixed = self._port_realization(vertex, port)
        return _realized_dtype(dtype, generic_fixed=generic_fixed)

    def _source_dtype(self, block: Block) -> str:
        return self._port_dtype(block.src, block.src_port)

    def _source_buffer(self, block: Block) -> str:
        key = self.key_of(block.src)
        if block.src in self.graph.by_boundary:
            return f"_o_{key}"
        return f"_o_{key}_{block.src_port}"


# -- helpers ---------------------------------------------------------------------------


def _ident(key: str) -> str:
    """An array key as an identifier fragment. Keys are dotted; attributes are not."""
    return key.replace(".", "_")


def _py(value: object, dtype: str) -> Literal:
    """A numpy scalar as the Python literal the emitted source will carry.

    `repr` round-trips a Python float exactly, so an inlined weight is bit-identical to
    the stored one and `net.py` is byte-stable across compiles.
    """
    kind = np.dtype(dtype).kind
    if kind == "b":
        return bool(value)
    if kind == "i":
        return int(value)  # type: ignore[call-overload,no-any-return]
    return float(value)  # type: ignore[arg-type]


def _one(dtype: str) -> Literal:
    return _py(1, dtype)


def _selection(
    winner: str,
    reason: str,
    records: tuple[tuple[str, Cost | None, bool, str, float | None], ...],
) -> Selection:
    """Turn `selection.rank`'s records into the `Plan`'s shape."""
    candidates = tuple(
        Candidate(
            name=name,
            time=None if cost is None else float(cost.time),
            memory=None if cost is None else int(cost.memory),
            score=score,
            feasible=feasible,
            note=note,
        )
        for name, cost, feasible, note, score in records
    )
    return Selection(winner, reason, candidates)


def _kernel_stages(key: str, block: Block) -> list[tuple[str, MatrixStage]]:
    """Every `MatrixStage` in a block with the key its kernel is stored under.

    Matches `_read` and `_step`: a head matrix carrying delays is keyed ``.head``,
    everything else by position, so the cost model prices the kernels lowering builds.
    """
    stages: list[tuple[str, MatrixStage]] = []
    head = block.stages[0] if block.stages else None
    if isinstance(head, DelayStage):
        remaining, first = block.stages[1:], 1
    elif isinstance(head, MatrixStage) and head.delays is not None:
        stages.append((f"{key}.head", head))
        remaining, first = block.stages[1:], 1
    else:
        remaining, first = block.stages, 0
    for offset, stage in enumerate(remaining):
        if isinstance(stage, MatrixStage):
            stages.append((f"{key}.s{first + offset}", stage))
    return stages


def _kernel_keys(key: str, block: Block) -> list[str]:
    return [stage_key for stage_key, _ in _kernel_stages(key, block)]


def _scalar_statements(block: Block) -> int:
    """Emitted operations for one block in scalar form: a term is a multiply-add.

    Counts terms rather than lines: a row with 5,000 nonzeros is one line but 5,000
    operations.
    """
    total = 0
    matrices = 0
    for stage in block.stages:
        if isinstance(stage, MatrixStage):
            total += int(stage.nnz) + int(stage.n_out)
            matrices += 1
        elif isinstance(stage, DelayStage) and stage is not block.stages[0]:
            total += int(np.asarray(stage.delay, dtype=np.int64).size)
    if matrices == 0:
        total += int(block.n_out)
    return total


def _uniform_depth(depths: np.ndarray) -> int | None:
    """The single depth every element shares, or `None` if they differ.

    A uniform depth is a plain ``window[d]`` view with no gather.
    """
    if not depths.size or not bool((depths == depths[0]).all()):
        return None
    return int(depths[0])


def _read_depth(block: Block) -> int:
    """How deep into its source's history this block reads.

    Only the head stage reads history; a `post` delay buffers the block's currents in
    its own buffer.
    """
    head = block.stages[0] if block.stages else None
    if isinstance(head, DelayStage):
        return head.max_delay
    if isinstance(head, MatrixStage) and head.delays is not None:
        return head.max_delay
    return 0


def _csr_from_coo(
    rows: np.ndarray,
    columns: np.ndarray,
    data: np.ndarray,
    n_out: int,
    n_in: int,
) -> MatrixStage:
    """Rebuild a CSR whose columns have been remapped, keeping rows sorted.

    Folding the delay into the column reorders entries. `np.add.reduceat` needs only
    grouping by row, but sorting keeps the gather monotone within a row and the arrays
    deterministic.
    """
    order = np.lexsort((columns, rows))
    rows, columns, data = rows[order], columns[order], data[order]
    counts = np.bincount(rows, minlength=n_out)
    indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return MatrixStage(
        n_out=n_out,
        n_in=n_in,
        indptr=indptr,
        indices=columns.astype(np.int64),
        data=data,
    )


def _declared_param_dtype(ast: PrimitiveDef, name: str) -> DType:
    for decl in ast.params:
        if decl.name == name:
            return decl.dtype
    raise NircastError(  # pragma: no cover - stacking reads the same declarations
        "internal", f"{ast.name!r} has no parameter {name!r}"
    )


def _scalar(value: Literal, dtype: DType) -> Literal:
    if dtype is DType.BOOL:
        return bool(value)
    if dtype is DType.INT:
        return int(value)
    return float(value)


def _state_leaf(ast: PrimitiveDef, name: str) -> int | None:
    for index, node in enumerate(ast.values):
        if node.op == "state_in" and node.name == name:
            return index
    return None


def _liveness(ast: PrimitiveDef) -> dict[str, bool]:
    """Which registers can be written in place rather than shadowed.

    Values are topologically ordered, so the value that becomes ``state_next[s]`` may
    target the register directly iff no later value still reads ``s``'s
    timestep-start contents. Equality is safe: a ufunc whose ``out=`` exactly aliases
    an input is well-defined, so ``np.add(v, i, out=v)`` needs no shadow.

    A result that is a bare leaf has no ufunc to redirect and must be copied, and two
    states sharing one result value can have only one home, so the second is shadowed.
    """
    commit: dict[str, bool] = {}
    claimed: set[int] = set()
    for name in sorted(ast.state_next):
        target = ast.state_next[name]
        leaf = _state_leaf(ast, name)
        last_reader = -1
        if leaf is not None:
            readers = [i for i, node in enumerate(ast.values) if leaf in node.args]
            last_reader = max(readers, default=-1)
        in_place = (
            bool(ast.values[target].args)
            and target not in claimed
            and last_reader <= target
        )
        if in_place:
            claimed.add(target)
        commit[name] = in_place
    return commit


def _temporaries(ast: PrimitiveDef, commit: Mapping[str, bool]) -> tuple[int, ...]:
    """Value ids needing a buffer of their own.

    A leaf is a buffer or an inlined literal, and a value written in place into a
    register uses the register.
    """
    homed = {
        ast.state_next[name] for name, in_place in commit.items() if in_place
    }
    return tuple(
        index
        for index, node in enumerate(ast.values)
        if node.args and index not in homed
    )


def _scratches(ast: PrimitiveDef) -> tuple[tuple[int, str], ...]:
    """Value ids whose emitter form needs a second buffer, and that buffer's dtype."""
    return tuple(
        (index, SCRATCH_FORMS[EMITTERS[node.op].form])
        for index, node in enumerate(ast.values)
        if node.op in EMITTERS and EMITTERS[node.op].form in SCRATCH_FORMS
    )


def _source_plan(graph: PopulationGraph, path: Path | None) -> SourcePlan:
    fingerprint = population_fingerprint(graph).hex()
    if path is None:
        return SourcePlan(fingerprint=fingerprint)
    return SourcePlan(
        fingerprint=fingerprint,
        path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _check_options(config: CompileConfig) -> None:
    """Validate option values that are wrong regardless of the graph.

    ``domain='fixed'`` is not checked here: whether it builds depends on range
    inference, so `_check_domain` decides it.
    """
    with collect() as diagnostics:
        if config.domain not in {"float64", "fixed"}:
            emit(
                "unsupported-option",
                f"domain must be 'float64' or 'fixed'; got {config.domain!r}",
                severity=Severity.ERROR,
            )
        if config.mode not in {"debug", "release"}:
            emit(
                "unsupported-option",
                f"mode must be 'debug' or 'release'; got {config.mode!r}",
                severity=Severity.ERROR,
            )
        if config.batch < 1:
            emit(
                "unsupported-option",
                f"batch must be at least 1; got {config.batch}",
                severity=Severity.ERROR,
            )
        if config.rng_chunk < 1:
            emit(
                "unsupported-option",
                f"rng_chunk must be at least 1; got {config.rng_chunk}",
                severity=Severity.ERROR,
            )
        if config.objective not in OBJECTIVES:
            emit(
                "unsupported-option",
                f"objective must be one of {sorted(OBJECTIVES)}; "
                f"got {config.objective!r}",
                severity=Severity.ERROR,
            )
        if config.max_statements < 1:
            emit(
                "unsupported-option",
                f"max_statements must be at least 1; got {config.max_statements}",
                severity=Severity.ERROR,
            )
        if config.memory_cap is not None and config.memory_cap < 1:
            emit(
                "unsupported-option",
                f"memory_cap must be positive; got {config.memory_cap}",
                severity=Severity.ERROR,
            )
        if config.frac_bits < 0 or config.frac_bits >= 64:
            # `frac_bits` is passed straight to `np.right_shift`/`>>` on `int64`, which
            # is undefined for amounts of 64 or more. `--max-width` usually prevents
            # this indirectly, but `frac_bits` is known at compile time, so check it.
            emit(
                "unsupported-option",
                f"frac_bits must be between 0 and 63 inclusive — it is the shift "
                f"amount generic fixed<w,f>'s truncating multiply and constant "
                f"quantization both use directly, and np.right_shift is "
                f"platform-undefined at 64 and above; got {config.frac_bits}",
                severity=Severity.ERROR,
            )
    raise_if_errors(diagnostics)


def _check_domain(
    graph: PopulationGraph, config: CompileConfig, asts: Mapping[str, PrimitiveDef]
) -> RangeReport:
    """Range inference, then the ``fixed``-domain realization.

    The analysis always runs: the ``range=`` consistency check applies in every
    domain, and a ``float64`` build must compile even with a state inference cannot
    bound.

    Under ``domain='fixed'``, a native-integer population (`analysis.native_int`)
    compiles with no scaling. Any other population is generic `fixed<w,f>`, realized
    for the affine-plus-multiply op subset, whether fed by a boundary, a weight matrix
    or a spatial stage: weights and biases are quantized, `emit.py` truncates
    accumulated dot products back to scale `f`, `SumPool2dStage` needs nothing, and
    `AvgPool2dStage` divides with round-to-nearest. Any other op on a real-valued
    runtime quantity (transcendental, division, real-to-int cast, stochastic draw) is
    refused by name.
    """
    check_delay_placement(graph)
    report = infer_ranges(graph, asts=asts)
    check_ranges(
        graph, report, asts=asts,
        domain=config.domain, frac_bits=config.frac_bits, max_width=config.max_width,
    )
    if config.domain == "float64":
        return report
    non_native = [pid for pid, ast in asts.items() if not is_native_integer(ast)]
    if not non_native:
        return report
    with collect() as diagnostics:
        for pid in non_native:
            for node in asts[pid].values:
                if (
                    node.type is DType.REAL
                    and node.args
                    and node.op not in _FIXED_SAFE_OPS
                ):
                    emit(
                        "unsupported-option",
                        f"population {pid!r} uses '{node.op}' on a real-valued "
                        f"runtime quantity, which generic fixed<w,f> does not yet "
                        f"realize: its affine-plus-multiply realization "
                        f"covers add/sub/mul/neg/min/max/abs/clamp/select/"
                        f"comparisons, not transcendentals, division, a real-to-int "
                        f"cast, or a stochastic draw.",
                        severity=Severity.ERROR,
                    )
    raise_if_errors(diagnostics)
    return report


def lower(
    graph: PopulationGraph,
    config: CompileConfig | None = None,
    *,
    source: Path | None = None,
) -> PythonPlan:
    """`PopulationGraph` to `PythonPlan`.

    Builds every array the artifact needs and runs no kernel.
    """
    from nircast import __version__

    config = config or CompileConfig()
    _check_options(config)

    if config.domain == "fixed":
        graph = hoist_graph(graph, supported=set(OPS) - _FIXED_HOISTED_OPS)

    lowering = _Lowering(graph, config)
    lowering.assign_keys()
    lowering.specialize()
    lowering.eliminate_dead_state()
    check_capabilities(
        graph, PYTHON_CAPABILITIES, target_name="python", asts=lowering.asts
    )
    range_report = _check_domain(graph, config, lowering.asts)
    lowering.range_report = range_report
    lowering.measure_history()
    lowering.costs, lowering.provenance = load_costs(
        config.cost_constants, use_calibration=config.use_calibration
    )
    lowering.index_blocks()
    lowering.decide()

    populations = lowering.populations()
    boundaries = lowering.boundaries()
    blocks = lowering.blocks()
    cost_report = build_report(
        graph, lowering.asts, range_report, config, history=lowering.history
    )

    identity = {
        name: (lowering.pop_key[population_id], start, stop)
        for name, (population_id, start, stop) in graph.identity_map().items()
    }

    return PythonPlan(
        nircast_version=__version__,
        nir_version=graph.nir_version,
        source=_source_plan(graph, source),
        config=config,
        populations=populations,
        boundaries=boundaries,
        blocks=blocks,
        buffers=tuple(lowering.buffers),
        identity=identity,
        arrays=lowering.arrays,
        costs=lowering.provenance,
        cost_report=cost_report,
    )
