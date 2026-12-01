"""The analytic cost model, the constraint filter, and the ranking.

Hard constraints filter candidates; weighted objectives rank the survivors. Folding a
memory cap into the objective sum would let a large speed weight select something that
does not fit. A filtered candidate stays in the record with `feasible=False` and a
note, so `nircast explain` can distinguish "lost" from "never eligible".

Each axis is divided by the best surviving value, so every score is a ratio >= 1 and a
weight is a trade rate: at `balanced`, `(0.5, 0.5)` makes a 2x slowdown worth a 2x
memory saving.

The model is linear in measured marginal costs (`costs.Costs` fields times counts the
plan already knows), so it extrapolates to sizes never measured. Ties break by
candidate order, so output is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

from nircast.targets.python.costs import Costs

__all__ = [
    "OBJECTIVES",
    "Cost",
    "gather_read_cost",
    "matvec_cost",
    "rank",
    "scalar_body_cost",
    "scalar_sync_cost",
    "ufunc_cost",
]

#: Objective presets as `(time weight, memory weight)`. `speed` ignores memory
#: entirely, so a memory tiebreak cannot override a time decision.
OBJECTIVES: dict[str, tuple[float, float]] = {
    "speed": (1.0, 0.0),
    "balanced": (0.5, 0.5),
    "memory": (0.0, 1.0),
}


@dataclass(frozen=True, slots=True)
class Cost:
    """One candidate's two axes. ``time`` is seconds per timestep, ``memory`` bytes.

    ``memory`` is attributable memory: the arrays and scratch this decision creates,
    not the whole artifact. Delay rings are strategy-invariant, and including them
    would dilute every ratio toward 1.
    """

    time: float
    memory: int

    def __add__(self, other: Cost) -> Cost:
        return Cost(self.time + other.time, self.memory + other.memory)


_ZERO = Cost(0.0, 0)


# -- kernel cost terms -----------------------------------------------------------------


def ufunc_cost(calls: int, n: int, batch: int, costs: Costs) -> float:
    """`calls` elementwise numpy calls over `(n, batch)` buffers."""
    return calls * (costs.numpy_call + costs.ufunc_elem * n * batch)


def matvec_cost(
    strategy: str, n_in: int, n_out: int, nnz: int, batch: int, costs: Costs, width: int
) -> Cost:
    """One `MatrixStage` as a kernel. `width` is the stored dtype's itemsize.

    The three kernels have different fixed costs: a ufunc dispatch is ~0.28 us, a BLAS
    `matmul` ~0.77 us, and the take/multiply/reduceat trio ~2.1 us.

    Dense is one `matmul` over `n_out * n_in * batch` multiply-accumulates and stores
    the whole matrix. Sparse is the trio plus per-nonzero gather work, and stores CSR
    plus the `(nnz, batch)` temporary the kernel writes through.
    """
    if strategy == "dense":
        # At the widths this target sees, the BLAS dispatch cost dominates the flops.
        flops = n_out * n_in
        time = (
            costs.gemm_call
            + costs.gemm_flop * flops
            + costs.gemm_flop_batched * flops * (batch - 1)
        )
        return Cost(time, n_out * n_in * width)
    time = costs.gather_call + costs.gather_nnz * nnz * batch
    arrays = nnz * (8 + width) + (n_out + 1) * 8 + n_out * 8
    return Cost(time, arrays + nnz * batch * width)


def gather_read_cost(elements: int, batch: int, costs: Costs) -> float:
    """A `np.take` over `elements` rows: the non-uniform axonal read."""
    return costs.numpy_call + costs.ufunc_elem * elements * batch


def scalar_sync_cost(
    loads: int, load_elements: int, stores: int, store_elements: int, costs: Costs
) -> float:
    """Moving values between numpy buffers and Python floats, once per batch column.

    This is the scalar strategy's fixed cost and usually dominates: a store is ~0.13 us
    before its first element and ~25 ns after, so the number of buffers matters more
    than their width.
    """
    return (
        loads * costs.list_load
        + load_elements * costs.list_load_elem
        + stores * costs.list_store
        + store_elements * costs.list_store_elem
    )


def scalar_body_cost(statements: int, costs: Costs) -> float:
    """`statements` interpreted operations, already multiplied out over neurons."""
    return statements * costs.scalar_op


# -- ranking ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Entry:
    name: str
    cost: Cost | None
    note: str | None


def rank(
    entries: list[tuple[str, Cost | None, str | None]],
    objective: str,
    *,
    forced: str | None = None,
    forced_reason: str = "override",
) -> tuple[str, str, tuple[tuple[str, Cost | None, bool, str, float | None], ...]]:
    """Filter, normalize, weight, choose. Returns `(winner, reason, records)`.

    Each entry is `(name, cost, infeasible_note)`; a note means a hard constraint
    removed it, and `cost` is kept so the report can still show it.

    ``forced`` bypasses ranking only. A forced candidate that a constraint removed is
    rejected by the caller, which owns the diagnostic.
    """
    if objective not in OBJECTIVES:
        raise ValueError(
            f"unknown objective {objective!r}; try one of {sorted(OBJECTIVES)}"
        )
    weights = OBJECTIVES[objective]
    items = [_Entry(name, cost, note) for name, cost, note in entries]
    feasible = [item for item in items if item.note is None and item.cost is not None]
    if not feasible:  # pragma: no cover - array mode is never filtered
        raise ValueError("every candidate was filtered out")

    best_time = min(item.cost.time for item in feasible if item.cost)
    best_memory = min(item.cost.memory for item in feasible if item.cost)
    scores: dict[str, float] = {}
    for item in feasible:
        assert item.cost is not None
        time = item.cost.time / best_time if best_time > 0 else 1.0
        memory = item.cost.memory / best_memory if best_memory > 0 else 1.0
        scores[item.name] = weights[0] * time + weights[1] * memory

    if forced is not None:
        winner, reason = forced, forced_reason
    else:
        # `min` keeps candidate order as the tiebreak, so an exact score tie resolves
        # the same way on every machine.
        winner = min(feasible, key=lambda item: scores[item.name]).name
        runners = sorted(scores.items(), key=lambda kv: kv[1])
        if len(runners) > 1:
            reason = (
                f"cost({objective}): {runners[0][0]}={runners[0][1]:.3g} "
                f"< {runners[1][0]}={runners[1][1]:.3g}"
            )
        else:
            reason = f"cost({objective}): {winner} was the only candidate"

    records = tuple(
        (
            item.name,
            item.cost,
            item.note is None,
            item.note or "",
            scores.get(item.name),
        )
        for item in items
    )
    return winner, reason, records
