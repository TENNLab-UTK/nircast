# ruff: noqa: E501, E402
"""Per-step cycle model check for producer-written event lists on the Norse ALIF
network.

    python -m hwsim.event_list_step_cycles <T> <cores,...>        e.g.  20 2,4,8

For `event-wide` with and without `event_lists`, serial and overlap, runs the RTL under
Verilator and the plan model with its source writes counted (`interp._Buffer.write`),
then prints, per step, the measured cycles minus the model

    level 0(t):  A_in(t) + A_h(t-1) + 2  (walk every listed column, settle, done)  + 1 +
    n0 + P
    level 1(t):  A_h(t) + 2                                                        + 1 +
    n1 + P
    serial step t = level 0(t) + level 1(t) + 3
    overlap: the phase that outputs step t = max(level 0(t+1), level 1(t)) + 2

With `event_pipeline=on` (the walker's ROM address registered) each level adds one cycle
(`+ 2` becomes `+ 3`), and `event_pipeline=deep` one more (`+ 4`: the walkers start one
cycle later; the input search's registered append is hidden behind that cycle).
`A_in`/`A_h` are the active input / hidden columns, `n0`/`n1` the widest core of the
level, `+ 1` the streaming readback's priming cycle, `P` the pipeline drain, and `+ 3` /
`+ 2` `net_seq`'s handshake and `hist0` drain (one position fewer with overlap). With
lists the residual must be 0 at every step; the search engine's residual is printed for
comparison (its scatter costs one more cycle per block, plus the merged group's phase
switch).

`HIDDEN=alif` makes the hidden layer a Norse ALIF read back through its one-step Delay
(`hwsim/shd_like_network.py`). Its output-only pre-pass adds `2 * n0 + 1` to level 0
(the model's `pre` term); with `PREPASS=undelayed` (`fire_first_prepass=undelayed`) the
pre-pass is skipped (`pre = 0`) and the level matches the LIF one.
"""

import json
import sys
import tempfile
import threading
import warnings

sys.setrecursionlimit(1_000_000)
from pathlib import Path

import numpy as np

from hwsim import shd_like_network as shdlike
from hwsim.verilator_check import VerilatorRunError, run_rtl
from nircast.diagnostics import collect
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.verilog import interp
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.structure import (
    core_needs_output_first_split,
    core_pipeline_depth,
)


def measure(graph, x: np.ndarray, cores: int, lists: bool, overlap: bool, columns: int = 1,
            pipeline: bool = False, deep: bool = False) -> dict:
    cfg = CompileConfig(target="verilog", domain="fixed", frac_bits=8, max_width=48, probes=(),
                        strategy_overrides={"*": "event-wide"}, profile=Path("activity.npz"))
    plan = v_lower(graph, cfg, arch="cores", cores=cores, overlap=overlap, event_lists=lists, event_columns=columns,
                   event_pipeline=pipeline or deep, event_pipeline_deep=deep,
                   fire_first_prepass=shdlike.prepass_option())
    T = len(x)
    log: list[tuple[int, int]] = []
    original = interp._Buffer.write

    def counting(self, values):
        log.append((self.n, [1 if v else 0 for v in values]))
        return original(self, values)

    interp._Buffer.write = counting
    try:
        interp.run(plan, {"input": x}, T=T)
    finally:
        interp._Buffer.write = original
    n_in = x.shape[1]
    hidden_n = sum(c.n for c in plan.cores if c.level == 0)
    in_vec = [v for n, v in log if n == n_in]
    h_vec = [v for n, v in log if n == hidden_n]
    a_in = [sum(v) for v in in_vec]
    a_h = [sum(v) for v in h_vec]
    # Per parity lane, the input columns by column parity and the hidden rows by the
    # parity of their producer-local row (a core's rows start at its `start`).
    starts = sorted((c.start, c.n) for c in plan.cores if c.level == 0)
    def lane_counts(t: int, which: str) -> list[int]:
        if which == "in":
            vec = in_vec[t]
            return [sum(vec[c] for c in range(lane, len(vec), 2)) for lane in (0, 1)]
        vec = h_vec[t]
        return [
            sum(vec[st + r] for st, n_ in starts for r in range(lane, n_, 2))
            for lane in (0, 1)
        ]
    with tempfile.TemporaryDirectory() as tmp:
        rtl = Path(tmp) / "rtl"
        emit_artifact(plan, rtl)
        _, cycles = run_rtl(plan, rtl, {"input": x}, T=T, measure_cycles=True)
    cycles = cycles[plan.output_lag:]
    n0 = max(c.n for c in plan.cores if c.level == 0)
    n1 = max(c.n for c in plan.cores if c.level == 1)
    p0 = max(core_pipeline_depth(c) for c in plan.cores if c.level == 0)
    p1 = max(core_pipeline_depth(c) for c in plan.cores if c.level == 1)
    # A fire-first hidden layer's output-only pre-pass (`HIDDEN=alif`,
    # `PREPASS=always`).
    pre = 2 * n0 + 1 if any(
        core_needs_output_first_split(c) for c in plan.cores if c.level == 0
    ) else 0
    # settle + done (+ the registered ROM address) (+ deep's second settle)
    done = 2 + (1 if pipeline or deep else 0) + (1 if deep else 0)
    def level0(t: int) -> int:  # step t at level 0 (a flush step past T has no input)
        if columns == 2 and lists:
            li = lane_counts(t, "in") if t < T else [0, 0]
            lh = lane_counts(t - 1, "h") if t else [0, 0]
            scatter = max(li[0] + lh[0], li[1] + lh[1])
        else:
            scatter = (a_in[t] if t < T else 0) + (a_h[t - 1] if t else 0)
        return pre + scatter + done + 1 + n0 + p0

    def level1(t: int) -> int:
        if columns == 2 and lists:
            return max(lane_counts(t, "h")) + done + 1 + n1 + p1
        return a_h[t] + done + 1 + n1 + p1

    # With overlap, the phase whose output is step t runs level 1 on step t and level 0
    # on step t + 1 (`cycles` is already past the `output_lag` fill phases).
    residual = [
        cycles[t] - (max(level0(t + 1), level1(t)) + 2 if overlap else level0(t) + level1(t) + 3)
        for t in range(T)
    ]
    return {"cores": cores, "lists": lists, "columns": columns, "pipeline": "deep" if deep else pipeline, "overlap": overlap,
            "cycles_mean": round(sum(cycles) / T, 1), "residual": residual}


def main() -> None:
    T = int(sys.argv[1])
    cores_list = [int(c) for c in sys.argv[2].split(",")]
    g = shdlike.graph(w_scale=5.0, seed=3)
    with collect(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = normalize(import_graph(g))
    x = (np.random.default_rng(11).random((T, 700)) < 0.106).astype(np.int64)
    for cores in cores_list:
        for overlap in (False, True):
            for lists, columns, pipe in ((False, 1, False), (True, 1, False), (True, 2, False),
                                         (True, 1, True), (True, 2, True), (True, 1, "deep"),
                                         (True, 2, "deep")):
                try:
                    r = measure(graph, x, cores, lists, overlap, columns, pipe is True, pipe == "deep")
                except VerilatorRunError as exc:  # report the row, keep going
                    print(json.dumps({"cores": cores, "lists": lists, "columns": columns, "pipeline": pipe,
                                      "overlap": overlap, "error": str(exc).splitlines()[2][:160]}), flush=True)
                    continue
                r["exact"] = all(v == 0 for v in r["residual"])
                print(json.dumps(r), flush=True)


if __name__ == "__main__":
    threading.stack_size(512 * 1024 * 1024)
    t = threading.Thread(target=main)
    t.start()
    t.join()
