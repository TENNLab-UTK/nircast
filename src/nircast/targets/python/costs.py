"""Kernel cost constants: shipped defaults, machine calibration, and the cache.

Three sources, in precedence order: an explicit path (`--cost-constants`), a
calibration cache whose key matches this machine, then the shipped defaults. The
choice is recorded in the `Plan` so a user can see when a build used constants
measured on another machine.

The cache key is a digest of `(system, machine, cpu, python X.Y, numpy X.Y)`. numpy's
version is included because per-call overhead is very sensitive to it. A miss falls
back to the shipped values and says so.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import timeit
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "CACHE_ENV",
    "Costs",
    "CostsProvenance",
    "cache_path",
    "calibrate",
    "load_costs",
    "machine_key",
    "shipped_costs",
]

#: Overrides the calibration cache directory (for tests and CI images).
CACHE_ENV = "NIRCAST_CACHE_DIR"

_SHIPPED = Path(__file__).with_name("costs.json")


@dataclass(frozen=True, slots=True)
class Costs:
    """Kernel constants, in seconds unless the name says otherwise.

    Every field is a marginal cost: `numpy_call` is what a call costs before it touches
    an element, `ufunc_elem` is what each element then adds. The model in
    `selection.py` is linear in these so it extrapolates to unmeasured sizes.
    """

    #: Fixed cost of one `out=`-writing numpy ufunc call, before any element.
    numpy_call: float
    #: Marginal cost per element of a ufunc, per batch column.
    ufunc_elem: float
    #: Fixed cost of the take/multiply/reduceat trio. Not three `numpy_call`s:
    #: `np.take` costs ~0.95 us and `np.add.reduceat` ~0.65 us against a ufunc's
    #: ~0.28 us, so the trio starts at ~2.1 us.
    gather_call: float
    #: Marginal cost per nonzero of that trio.
    gather_nnz: float
    #: Fixed cost of one `np.matmul`. BLAS dispatch is ~0.77 us against ~0.28 us for a
    #: ufunc; pricing a small dense matvec at the ufunc rate makes dense look free.
    gemm_call: float
    #: Marginal cost per multiply-accumulate of a dense `matmul` at batch 1, where BLAS
    #: runs a GEMV and gets no reuse.
    gemm_flop: float
    #: The same, for each column beyond the first. Roughly half `gemm_flop`, because a
    #: GEMM reuses the matrix across columns. Scaling one coefficient by `batch` would
    #: mispredict badly (84% at n=64, B=8).
    gemm_flop_batched: float
    #: Cost of one emitted scalar statement (one interpreted arithmetic op).
    scalar_op: float
    #: Fixed and per-element cost of `array[:, b].tolist()`. With `list_store*`, the
    #: scalar strategy's state-sync cost, which dominates its fixed cost.
    list_load: float
    list_load_elem: float
    #: Fixed and per-element cost of `array[:, b] = (...)`.
    list_store: float
    list_store_elem: float
    #: Bytes per second, for the locality term at large `(D+1)*N`.
    memory_bandwidth: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_object(cls, plain: dict[str, Any]) -> Costs:
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(plain) - known)
        if unknown:
            raise ValueError(f"unknown cost constants: {unknown}")
        missing = sorted(known - set(plain))
        if missing:
            raise ValueError(f"cost constants file is missing {missing}")
        return cls(**{name: float(plain[name]) for name in known})

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class CostsProvenance:
    """Where a build's constants came from. Recorded in `net.plan.json`.

    ``source`` is ``"shipped"``, ``"calibrated"``, or ``"file"``. ``note`` says why a
    calibration was not used (for example, a cache measured under a different numpy).
    """

    source: str
    key: str
    digest: str
    note: str | None = None


def machine_key() -> str:
    """A digest of what makes these constants machine-specific."""
    parts = [
        platform.system(),
        platform.machine(),
        platform.processor() or "unknown-cpu",
        f"py{sys.version_info.major}.{sys.version_info.minor}",
        f"np{np.__version__}",
    ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def cache_path(key: str | None = None) -> Path:
    """Where `nircast calibrate` writes, honoring `XDG_CACHE_HOME` and
    `NIRCAST_CACHE_DIR`."""
    override = os.environ.get(CACHE_ENV)
    if override:
        root = Path(override)
    else:
        cache_home = os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
        root = Path(cache_home) / "nircast"
    return root / f"costs-{key or machine_key()}.json"


def shipped_costs() -> Costs:
    """The reference-machine defaults committed beside this module."""
    return Costs.from_object(json.loads(_SHIPPED.read_text(encoding="utf-8")))


def load_costs(
    path: Path | None = None, *, use_calibration: bool = True
) -> tuple[Costs, CostsProvenance]:
    """Resolve constants by precedence and say where they came from."""
    key = machine_key()
    if path is not None:
        costs = Costs.from_object(json.loads(Path(path).read_text(encoding="utf-8")))
        return costs, CostsProvenance("file", key, costs.digest, str(path))

    if use_calibration:
        cached = cache_path(key)
        if cached.exists():
            costs = Costs.from_object(json.loads(cached.read_text(encoding="utf-8")))
            return costs, CostsProvenance("calibrated", key, costs.digest, str(cached))

    costs = shipped_costs()
    note = None
    if use_calibration:
        # Only noted when a calibration could have applied.
        note = "no calibration for this machine; run `nircast calibrate`"
    return costs, CostsProvenance("shipped", key, costs.digest, note)


# -- measurement -----------------------------------------------------------------------


def _time(stmt: str, setup: str, number: int, repeat: int = 7) -> float:
    """Min-of-k: robust to scheduler noise, unlike the mean."""
    return min(timeit.repeat(stmt, setup=setup, number=number, repeat=repeat)) / number


def _fit(small: float, large: float, n_small: int, n_large: int) -> tuple[float, float]:
    """Split a measured pair into (fixed, per-element), clamped non-negative.

    Never fit from a one-element array: numpy 2.x takes a slower path for a
    single-element operand (~725 ns against a flat ~218 ns from two elements up), which
    would triple the fixed cost. Both anchors are inside the linear regime.
    """
    slope = (large - small) / (n_large - n_small)
    slope = max(slope, 0.0)
    return max(small - slope * n_small, 0.0), slope


def calibrate(*, write: bool = True, quick: bool = False) -> tuple[Costs, Path | None]:
    """Measure this machine's constants; optionally cache them.

    Microbenchmarks only: a ufunc at two widths, a gather at two nnz, a GEMM, a
    straight-line scalar body, a list round trip. Takes seconds, not minutes.
    """
    number = 2000 if quick else 20000

    def ufunc(n: int) -> float:
        setup = f"import numpy as np\na=np.zeros(({n},1));b=np.zeros(({n},1))"
        return _time("np.multiply(a,b,out=a)", setup, number)

    call_fixed, ufunc_elem = _fit(ufunc(8), ufunc(512), 8, 512)

    def gather(nnz: int) -> float:
        setup = (
            "import numpy as np\n"
            f"n={nnz}\n"
            "src=np.zeros((64,1)); idx=np.zeros(n,dtype=np.int64)\n"
            "w=np.ones((n,1)); s=np.zeros((n,1))\n"
            "off=np.arange(0,n,max(n//16,1),dtype=np.int64)\n"
            "out=np.zeros((off.size,1))"
        )
        stmt = (
            "np.take(src,idx,axis=0,out=s)\n"
            "np.multiply(s,w,out=s)\n"
            "np.add.reduceat(s,off,axis=0,out=out)"
        )
        return _time(stmt, setup, number // 4)

    gather_call, gather_nnz = _fit(gather(32), gather(512), 32, 512)

    def gemm(width: int, batch: int = 1) -> float:
        setup = (
            "import numpy as np\n"
            f"w=np.zeros(({width},{width})); x=np.zeros(({width},{batch}))\n"
            f"o=np.zeros(({width},{batch}))"
        )
        return _time("np.matmul(w,x,out=o)", setup, max(number // 10, 200))

    # Two widths inside the linear regime (see `_fit`).
    gemm_call, gemm_flop = _fit(gemm(64), gemm(256), 64 * 64, 256 * 256)
    # One width across two batches isolates the per-column cost from the dispatch and
    # the matrix size.
    wide = 128 * 128
    batched = (gemm(128, 9) - gemm(128, 1)) / (wide * 8)
    gemm_flop_batched = max(min(batched, gemm_flop), 0.0)

    body = "\n".join(f"x{i} = x{i - 1} * 0.9048 + 0.1" for i in range(1, 65))
    scalar_op = _time(body, "x0 = 1.0", number) / 128  # two ops per emitted line

    def load(n: int) -> float:
        setup = f"import numpy as np\na=np.zeros(({n},1))"
        return _time("a[:,0].tolist()", setup, number)

    list_load, list_load_elem = _fit(load(4), load(64), 4, 64)

    def store(n: int) -> float:
        values = ", ".join("0.0" for _ in range(n))
        setup = f"import numpy as np\na=np.zeros(({n},1))"
        return _time(f"a[:,0] = ({values},)", setup, number)

    list_store, list_store_elem = _fit(store(4), store(64), 4, 64)

    setup_bw = "import numpy as np\na=np.zeros(2**20);b=np.zeros(2**20)"
    copy = _time("np.copyto(b,a)", setup_bw, 200)
    memory_bandwidth = (2 * 2**20 * 8) / copy

    costs = Costs(
        numpy_call=call_fixed,
        ufunc_elem=ufunc_elem,
        gather_call=gather_call,
        gather_nnz=gather_nnz,
        gemm_call=gemm_call,
        gemm_flop=gemm_flop,
        gemm_flop_batched=gemm_flop_batched,
        scalar_op=scalar_op,
        list_load=list_load,
        list_load_elem=list_load_elem,
        list_store=list_store,
        list_store_elem=list_store_elem,
        memory_bandwidth=memory_bandwidth,
    )
    if not write:
        return costs, None
    destination = cache_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(costs.to_json(), encoding="utf-8")
    return costs, destination
