"""Randomized RTL == plan check of conv output-channel lanes (`conv_lanes`).

One seed -> one random conv network (`tests/test_conv_lanes.py::conv_lane_net`):
C_in 1-3, C_out 1-9, kernel 1-5, stride 1-2, padding 0-2 or `"same"` (asymmetric for
an even kernel span), dilation 1-2, conv1d or conv2d, the laned conv reading a binary
or graded input, a spiking population or a SumPool history, an optional dense readout;
then a random lane count (2..C_out, or `all`), 0-2 cores beyond one per population,
overlap on or off, T 8-15. The plan model (`interp.py`) and the RTL under Verilator are
compared on the output and every state of every population at every timestep, and the
measured cycles per step must equal the static ceiling. A network whose output never
spikes is re-drawn. An independent coin per seed banks every spiking population
(`spiking_history=memory`; `NIRCAST_FUZZ_SPIKING=shift-register|memory|auto` forces
it; `banked_spiking` counts them).

    PYTHONPATH=. python -m hwsim.fuzz_conv_lanes 100 140   # one JSON line per seed

Cases are independent: run ranges in parallel.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from tests.test_conv_lanes import conv_lane_net, lane_plan

from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.structure import (
    conv_lane_shape,
    core_is_conv_laned,
    history_realization_by_source,
    timestep_cycle_ceiling,
)


def _draw(rng: np.random.Generator) -> dict:
    conv1d = bool(rng.random() < 0.3)
    source = str(rng.choice(["binary", "graded", "spiking", "pooled"]))
    if conv1d and source == "pooled":
        source = "binary"
    while True:
        k = int(rng.integers(1, 6))
        stride = int(rng.integers(1, 3))
        dilation = int(rng.integers(1, 3))
        if stride == 1 and rng.random() < 0.25:
            padding: int | str = "same"
            pad_total = dilation * (k - 1)
        else:
            padding = int(rng.integers(0, 3))
            pad_total = 2 * padding
        dims = 1 if conv1d else 2
        size = tuple(int(rng.integers(3, 10 if dims == 2 else 13)) for _ in range(dims))
        eff = tuple(d // 2 for d in size) if source == "pooled" else size
        out = [(d + pad_total - dilation * (k - 1) - 1) // stride + 1 for d in eff]
        if min(eff) >= 1 and min(out) >= 1:
            break
    return dict(
        in_ch=int(rng.integers(1, 4)),
        size=size,
        out_ch=int(rng.integers(1, 10)),
        kernel=(k,) * dims,
        stride=stride,
        padding=padding,
        dilation=dilation,
        source=source,
        readout=int(rng.integers(2, 7)) if rng.random() < 0.4 else None,
        threshold=float(rng.choice([0.3, 0.5, 0.8])),
        bias=bool(rng.random() < 0.7),
    )


def run_seed(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    # A separate stream, so adding this draw leaves the network, lanes and overlap of
    # each seed unchanged.
    spiking = (
        "memory" if np.random.default_rng([seed, 11]).random() < 0.5
        else "shift-register"
    )
    spiking = os.environ.get("NIRCAST_FUZZ_SPIKING", spiking)
    for attempt in range(6):
        net = _draw(rng)
        out_ch = net["out_ch"]
        lanes = (
            0 if rng.random() < 0.3 or out_ch < 2
            else int(rng.integers(2, out_ch + 1))
        )
        overlap = bool(rng.random() < 0.5)
        steps = int(rng.integers(8, 16))
        graph = conv_lane_net(np.random.default_rng(seed * 7 + attempt), **net)
        try:
            base, _ = lane_plan(
                graph, lanes=lanes, cores=64, spiking_history=spiking
            )
        except Exception as exc:  # a shape the compiler refuses by name: report
            code = getattr(exc, "code", type(exc).__name__)
            return {
                "seed": seed, "status": "refused", "error": str(code), "net": _js(net)
            }
        # every population AND every promoted pool needs at least one core
        n_pops = len({c.population for c in base.cores}) + len(
            {pool.id.split("#")[0] for pool in base.pools}
        )
        cores = n_pops + int(rng.integers(0, 3))
        plan, probes = lane_plan(
            graph, lanes=lanes, cores=cores, overlap=overlap, probe_states=True,
            spiking_history=spiking,
        )
        n_in = next(b.n for b in plan.boundaries if b.kind == "input")
        x = (
            rng.uniform(-2.0, 2.0, (steps, n_in)) if net["source"] == "graded"
            else (rng.random((steps, n_in)) < 0.35).astype(np.int64)
        )
        expected = v_run(plan, {"input": x}, T=steps, probe=probes)
        if not np.any(np.asarray(expected["output"])):
            continue  # silent: re-draw
        laned = [c for c in plan.cores if core_is_conv_laned(c)]
        with tempfile.TemporaryDirectory() as tmp:
            emit_artifact(plan, Path(tmp))
            got, cycles = run_rtl(
                plan, Path(tmp), {"input": x}, T=steps, probe=probes,
                measure_cycles=True,
            )
        bad = [
            key for key in expected
            if not np.array_equal(
                np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
                np.asarray(expected[key]),
            )
        ]
        ceiling = timestep_cycle_ceiling(plan)
        steady = cycles[plan.output_lag :]
        cycles_ok = steady == [ceiling] * len(steady)
        return {
            "seed": seed,
            "status": "ok" if not bad and cycles_ok else "FAIL",
            "mismatch": bad,
            "cycles": sorted(set(steady)),
            "ceiling": ceiling,
            "lanes": lanes,
            "laned_cores": [
                (c.id, s.lanes, s.groups, s.last, s.window)
                for c in laned if (s := conv_lane_shape(c)) is not None
            ],
            "cores": cores,
            "overlap": plan.overlap,
            "spiking_history": spiking,
            "banked_spiking": sum(
                1 for pid, cs in plan.cores_by_population().items()
                if cs[0].is_event
                and history_realization_by_source(plan).get(pid) == "memory"
            ),
            "T": steps,
            "net": _js(net),
        }
    return {"seed": seed, "status": "silent", "net": _js(net)}


def _js(net: dict) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in net.items()}


def main() -> None:
    sys.setrecursionlimit(200_000)
    threading.stack_size(256 * 1024 * 1024)
    lo, hi = int(sys.argv[1]), int(sys.argv[2])

    def work() -> None:
        for seed in range(lo, hi):
            try:
                result = run_seed(seed)
            except Exception as exc:  # report, never hide, a crash
                result = {"seed": seed, "status": "FAIL", "error": repr(exc)[:300]}
            print(json.dumps(result), flush=True)

    t = threading.Thread(target=work)
    t.start()
    t.join()


if __name__ == "__main__":
    main()
