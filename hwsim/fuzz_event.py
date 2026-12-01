"""Randomized three-way differential check of the Verilog target's traversal strategies.

One seed -> one random spiking network (1-3 populations of LIF / IF / CubaLIF, random
sparsity, optional bias, optional delayed self-loop, optional skip connection, binary
input; from a separate stream, also Norse ALIF and graded memory-realized populations,
undelayed fire-first self-loops, a delayed skip and a delayed backward edge) -> a random
per-block strategy from {dense-scan, csr-scan, event-driven, event-wide} and a random
core count -> three executions on the same input:

1. the Python target's fixed-point artifact (the software simulation),
2. `interp.py`, the plan model,
3. the emitted RTL under Verilator,

compared on the output boundary and every state of every population at every timestep,
plus a bound on the measured RTL cycles. Independent coins per seed also turn on:

- timestep overlap (`overlap=True`): the RTL emits each output `depth - 1` steps late
  and the testbench re-aligns it; a shape overlap refuses falls back to `overlap=False`;
- event lists (`event_lists=True`; `list_walkers` / `search_engines` in the report);
- with lists, two active columns per cycle (`event_columns=2`; `two_lane_engines`);
- with lists, a registered walker ROM address (`event_pipeline=True`;
  `NIRCAST_FUZZ_PIPELINE=0|1`; `pipelined_engines`), and with that, the deeper
  event-path pipeline (`event_pipeline=deep`; `NIRCAST_FUZZ_DEEP=0|1`; `deep`);
- the double-buffered word input (`input_word=W`, W in 1..70;
  `NIRCAST_FUZZ_INPUT_WORD=W`, `0` = off);
- banked spiking history for populations no event block reads
  (`spiking_history=memory`; `NIRCAST_FUZZ_SPIKING=shift-register|memory|auto`;
  `banked_spiking`);
- skipping the output-only pre-pass of fire-first populations that read themselves only
  through a delay (`fire_first_prepass=undelayed`;
  `NIRCAST_FUZZ_PREPASS=always|undelayed`; `skipped_prepass`).

Seeds whose network never spikes are re-drawn. Run a range from the command line:

    python -m hwsim.fuzz_event 0 40            # seeds 0..39, one JSON line per seed

`hwsim/test_event_fuzz_verilator.py` runs a few seeds in the gate. Cases are
independent: run ranges in parallel.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import warnings
from pathlib import Path

import nir
import numpy as np
from nirx.diagnostics import NirxError

STRATEGIES = ("dense-scan", "csr-scan", "event-driven", "event-wide")
_PROFILE = Path("activity.npz")  # presence-only
_REFUSALS = {
    "event-driven-requires-binary-source",
    "unsupported-stage-for-arch",
    "max-width-exceeded",
}
_OVERLAP_REFUSALS = {"overlap-cross-level-recurrence", "overlap-unsupported-shape"}


def _input(n: int) -> nir.Input:
    node = nir.Input(input_type={"input": np.array([n])})
    node.metadata = {"nirx.dtype": "int", "nirx.range": [0, 1]}
    return node


def _output(n: int) -> nir.Output:
    node = nir.Output(output_type={"output": np.array([n])})
    node.metadata = {"nirx.dtype": "real", "nirx.range": [0.0, 1.0]}
    return node


def _population(rng: np.random.Generator, kind: str, n: int) -> nir.NIRNode:
    ones = np.ones(n)
    thr = rng.choice([0.5, 1.0, 1.5], n) if rng.random() < 0.5 else np.full(n, 1.0)
    if kind == "if":
        return nir.IF(r=ones, v_threshold=thr)
    tau = rng.choice([2.0, 4.0, 8.0], n) if rng.random() < 0.5 else np.full(n, 4.0)
    if kind == "cuba":
        return nir.CubaLIF(
            tau_mem=tau, tau_syn=np.full(n, 3.0), r=ones, v_leak=np.zeros(n),
            v_threshold=thr, w_in=ones,
        )
    return nir.LIF(tau=tau, r=ones, v_leak=np.zeros(n), v_threshold=thr)


def _weights(
    rng: np.random.Generator, shape: tuple[int, int], drive: float, density: float
) -> np.ndarray:
    n_out, n_in = shape
    scale = drive / np.sqrt(max(1.0, n_in * density))
    w = rng.normal(0.0, scale, shape)
    if rng.random() < 0.6:  # the trained cells' 2^-8 grid
        w = np.round(w * 256) / 256
    w = w * (rng.random(shape) < density)
    for r in rng.choice(n_out, size=min(n_out, 1 + n_out // 8), replace=False):
        w[r] = 0.0  # empty rows (CSR / scatter edge cases)
    for c in rng.choice(n_in, size=min(n_in, 1 + n_in // 8), replace=False):
        w[:, c] = 0.0  # dead source columns (the encoder's masked case)
    return w


#: Populations whose output is graded (memory-realized by default): an event strategy
#: drawn for a block they feed is remapped, since it would be refused.
GRADED_KINDS = {"rli": "RangedLI", "fli": "FirstLI"}


def _extra_population(kind: str, n: int) -> nir.NIRNode:
    """Norse ALIF (fire-first: with a self-loop it needs the output-only pre-pass) and
    two graded, memory-realized leaky integrators (`fli` is also output-first)."""
    from nirx.library import NorseALIF
    from tests.test_verilog_overlap import FirstLI, RangedLI

    if kind == "alif":
        return NorseALIF(
            shape=(n,), tau_mem=4.0, tau_syn=2.0, tau_adapt=20.0, v_leak=0.0,
            v_th=1.0, v_reset=0.0, beta=0.5,
        )
    return (RangedLI if kind == "rli" else FirstLI)(shape=(n,))


def random_network(seed: int) -> tuple[nir.NIRGraph, dict]:
    rng = np.random.default_rng(seed)
    # Fire-first and memory-realized populations, undelayed fire-first self-loops, a
    # delayed skip and a backward edge come from a separate stream, so `rng`'s draws are
    # unaffected by them.
    extra = np.random.default_rng([seed, 11])
    n_in = int(rng.integers(6, 72))
    n_pop = int(rng.integers(1, 4))
    sizes = [int(rng.integers(3, 41)) for _ in range(n_pop)]
    kinds = [str(rng.choice(["lif", "lif", "cuba"])) for _ in range(n_pop)]
    nodes: dict[str, nir.NIRNode] = {"input": _input(n_in)}
    edges: list[tuple[str, str]] = []
    prev, prev_n = "input", n_in
    for i, (n, kind) in enumerate(zip(sizes, kinds, strict=True)):
        density = float(rng.choice([1.0, 0.5, 0.15, 0.04]))
        w = _weights(rng, (n, prev_n), drive=float(rng.choice([2.5, 4.0, 6.0])),
                     density=density)
        if rng.random() < 0.3:
            nodes[f"w{i}"] = nir.Affine(weight=w, bias=rng.normal(0, 0.15, n))
        else:
            nodes[f"w{i}"] = nir.Linear(weight=w)
        nodes[f"p{i}"] = _population(rng, kind, n)
        if extra.random() < 0.3:
            kinds[i] = str(extra.choice(["alif", "alif", "rli", "fli"]))
            nodes[f"p{i}"] = _extra_population(kinds[i], n)
        edges += [(prev, f"w{i}"), (f"w{i}", f"p{i}")]
        if rng.random() < 0.55:  # delayed self-loop
            d = int(rng.choice([1, 1, 2, 3]))
            rec_density = float(rng.choice([1.0, 0.3, 0.08]))
            nodes[f"r{i}"] = nir.Linear(
                weight=_weights(rng, (n, n), drive=1.0, density=rec_density)
            )
            if kinds[i] in ("alif", "fli") and extra.random() < 0.4:
                d = 0  # an undelayed self-loop (needs a feedthrough-free primitive)
            if d:
                nodes[f"d{i}"] = nir.Delay(delay=np.full(n, d))
                edges += [(f"p{i}", f"r{i}"), (f"r{i}", f"d{i}"), (f"d{i}", f"p{i}")]
            else:
                edges += [(f"p{i}", f"r{i}"), (f"r{i}", f"p{i}")]
        prev, prev_n = f"p{i}", n
    if n_pop >= 2 and rng.random() < 0.4:  # skip connection into the last population
        nodes["skip"] = nir.Linear(
            weight=_weights(rng, (sizes[-1], sizes[0]), drive=1.0, density=0.3)
        )
        if extra.random() < 0.4:  # a delayed skip
            nodes["skipd"] = nir.Delay(delay=np.full(sizes[0], int(extra.choice([1, 2]))))
            edges += [("p0", "skipd"), ("skipd", "skip"), ("skip", f"p{n_pop - 1}")]
        else:
            edges += [("p0", "skip"), ("skip", f"p{n_pop - 1}")]
    if n_pop >= 2 and extra.random() < 0.2:  # a delayed backward edge, last -> first
        nodes["back"] = nir.Linear(
            weight=_weights(extra, (sizes[0], sizes[-1]), drive=1.0, density=0.3)
        )
        nodes["backd"] = nir.Delay(delay=np.full(sizes[-1], int(extra.choice([1, 2]))))
        edges += [(f"p{n_pop - 1}", "backd"), ("backd", "back"), ("back", "p0")]
    nodes["output"] = _output(prev_n)
    edges.append((prev, "output"))
    info = {"n_in": n_in, "sizes": sizes, "kinds": kinds}
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False), info


def _stimulus(rng: np.random.Generator, T: int, n_in: int) -> np.ndarray:
    density = float(rng.choice([0.02, 0.1, 0.25, 0.5, 1.0]))
    x = (rng.random((T, n_in)) < density).astype(np.int64)
    if rng.random() < 0.5:  # bursts and silences
        x[rng.random(T) < 0.25] = 0
        x[rng.integers(0, T)] = 1
    return x


def run_seed(seed: int) -> dict:
    from hwsim.verilator_check import run_rtl
    from nircast.compiler import compile as nircast_compile
    from nircast.diagnostics import collect
    from nircast.passes.import_ import import_graph
    from nircast.passes.normalize import normalize
    from nircast.targets.base import CompileConfig
    from nircast.targets.verilog.emit import emit_artifact
    from nircast.targets.verilog.interp import run as v_run
    from nircast.targets.verilog.lower import lower as v_lower
    from nircast.targets.verilog.structure import (
        core_is_event_streaming,
        event_list_plan,
        event_wide_merge_groups,
        history_realization_by_source,
        timestep_cycle_ceiling,
    )

    def _lower(*args, **kwargs):
        # The input_word coin is drawn blind: a design whose input is "memory" warns
        # `input-word-unused` (and keeps its port), which is expected here.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"warning\[input-word-unused\]")
            # Likewise the spiking_history coin: a population an event block reads
            # keeps its bus and is named (`spiking-history-needs-bus`).
            warnings.filterwarnings(
                "ignore", message=r"warning\[spiking-history-needs-bus\]"
            )
            return v_lower(*args, **kwargs)

    last: dict = {"seed": seed, "status": "no-spiking-draw"}
    for attempt in range(6):
        rng = np.random.default_rng(seed * 1000 + attempt)
        nir_graph, info = random_network(seed * 1000 + attempt)
        with collect(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            graph = normalize(import_graph(nir_graph))
        T = int(rng.integers(30, 110))
        if os.environ.get("NIRCAST_FUZZ_T"):
            T = int(os.environ["NIRCAST_FUZZ_T"])  # long runs: state drift shows late
        x = _stimulus(rng, T, info["n_in"])
        n_pop = len(info["sizes"])
        cores = n_pop + int(rng.integers(0, 6))
        weights = [0.25, 0.25, 0.25, 0.25]
        overrides: dict[str, str] = {"*": "dense-scan"}
        picks: dict[str, str] = {}
        graded = tuple(GRADED_KINDS[k] for k in info["kinds"] if k in GRADED_KINDS)
        for i, block in enumerate(graph.blocks):
            choice = str(rng.choice(STRATEGIES, p=weights))
            if graded and any(g in str(block.src) for g in graded):
                choice = {"event-driven": "dense-scan", "event-wide": "csr-scan"}.get(
                    choice, choice
                )
            overrides[f"b{i}"] = choice
            picks[f"{block.src}->{block.dst}"] = choice
        cfg = CompileConfig(
            target="verilog", domain="fixed", frac_bits=8, max_width=64, probes=(),
            strategy_overrides=overrides, profile=_PROFILE,
        )
        overlap = bool(np.random.default_rng([seed, attempt, 6]).random() < 0.5)
        # Each option has its own seeded coin, so forcing or adding one leaves the
        # network, strategies and other options of a seed unchanged.
        lists = bool(np.random.default_rng([seed, attempt, 7]).random() < 0.5)
        # Reproducing a seed with one axis forced: NIRCAST_FUZZ_LISTS / _OVERLAP = 0|1.
        if os.environ.get("NIRCAST_FUZZ_LISTS"):
            lists = os.environ["NIRCAST_FUZZ_LISTS"] == "1"
        # Two active columns per cycle, only with lists on; NIRCAST_FUZZ_COLUMNS = 1|2
        # forces it.
        columns = 2 if (
            lists and np.random.default_rng([seed, attempt, 8]).random() < 0.5
        ) else 1
        if os.environ.get("NIRCAST_FUZZ_COLUMNS"):
            columns = int(os.environ["NIRCAST_FUZZ_COLUMNS"]) if lists else 1
        # With lists on: the walker's ROM address registered.
        pipeline = bool(
            lists and np.random.default_rng([seed, attempt, 9]).random() < 0.5
        )
        if os.environ.get("NIRCAST_FUZZ_PIPELINE"):
            pipeline = lists and os.environ["NIRCAST_FUZZ_PIPELINE"] == "1"
        # With the pipeline on: the deeper event-path pipeline.
        deep = bool(
            pipeline and np.random.default_rng([seed, attempt, 12]).random() < 0.5
        )
        if os.environ.get("NIRCAST_FUZZ_DEEP"):
            deep = pipeline and os.environ["NIRCAST_FUZZ_DEEP"] == "1"
        word_rng = np.random.default_rng([seed, attempt, 10])
        input_word = int(word_rng.integers(1, 71)) if word_rng.random() < 0.5 else 0
        if os.environ.get("NIRCAST_FUZZ_INPUT_WORD"):
            input_word = int(os.environ["NIRCAST_FUZZ_INPUT_WORD"])
        if os.environ.get("NIRCAST_FUZZ_OVERLAP"):
            overlap = os.environ["NIRCAST_FUZZ_OVERLAP"] == "1"
        # Bank every spiking population no event block reads.
        spiking = (
            "memory" if np.random.default_rng([seed, attempt, 11]).random() < 0.5
            else "shift-register"
        )
        if os.environ.get("NIRCAST_FUZZ_SPIKING"):
            spiking = os.environ["NIRCAST_FUZZ_SPIKING"]
        # Skip the fire-first pre-pass where only delayed self-reads need it.
        prepass = (
            "undelayed" if np.random.default_rng([seed, attempt, 13]).random() < 0.5
            else "always"
        )
        if os.environ.get("NIRCAST_FUZZ_PREPASS"):
            prepass = os.environ["NIRCAST_FUZZ_PREPASS"]
        case = {"seed": seed, "attempt": attempt, "T": T, "cores": cores,
                "net": info, "strategies": picks, "overlap": overlap,
                "event_lists": lists, "event_columns": columns,
                "event_pipeline": pipeline, "deep": deep, "input_word": input_word,
                "spiking_history": spiking, "fire_first_prepass": prepass}
        try:
            try:
                plan0 = _lower(
                    graph, cfg, arch="cores", cores=cores, overlap=overlap,
                    event_lists=lists, event_columns=columns, event_pipeline=pipeline,
                    event_pipeline_deep=deep, input_word=input_word,
                    spiking_history=spiking, fire_first_prepass=prepass,
                )
            except NirxError as exc:
                if not (overlap and exc.code in _OVERLAP_REFUSALS):
                    raise
                case["overlap_refused"] = exc.code
                overlap = False
                case["overlap"] = False
                plan0 = _lower(
                    graph, cfg, arch="cores", cores=cores, event_lists=lists,
                    event_columns=columns, event_pipeline=pipeline,
                    event_pipeline_deep=deep, input_word=input_word,
                    spiking_history=spiking, fire_first_prepass=prepass,
                )
        except NirxError as exc:
            if exc.code in _REFUSALS:
                last = {**case, "status": f"refused:{exc.code}"}
                continue
            return {**case, "status": "FAIL", "error": f"lower: {exc.code}: {exc}"}
        # Probes are fixed at compile time: name every state of every population by a
        # NIR node that maps to it, and lower again with them declared.
        id_map = {name: pid for name, (pid, *_rest) in graph.identity_map().items()}
        node_of = {}
        for node_name, pid in id_map.items():
            node_of.setdefault(pid, node_name)
        specs, probes = [], []
        for core in {c.population: c for c in plan0.cores}.values():
            for name in core.state_widths:
                specs.append(f"{node_of[core.population]}.{name}")
                probes.append(f"{core.population}.{name}")
        probes = tuple(probes)
        cfg = CompileConfig(
            target="verilog", domain="fixed", frac_bits=8, max_width=64,
            probes=tuple(specs), strategy_overrides=overrides, profile=_PROFILE,
        )
        plan = _lower(
            graph, cfg, arch="cores", cores=cores, overlap=overlap, event_lists=lists,
            event_columns=columns, event_pipeline=pipeline, event_pipeline_deep=deep,
            input_word=input_word, spiking_history=spiking,
            fire_first_prepass=prepass,
        )
        v_out = v_run(plan, {"input": x}, T=T, probe=probes)
        out = np.asarray(v_out["output"])
        if out.sum() == 0:
            last = {**case, "status": "silent"}
            continue
        # 1. the software model (Python target, fixed-point artifact)
        with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            net = nircast_compile(
                graph, target="python", domain="fixed", frac_bits=8, max_width=64,
                probes=(), strategy_overrides={"*": "scalar"}, out_dir=Path(tmp) / "py",
            )
            py_out = net.run(inputs={"input": x}, reset=True, T=T, probe=[])
        # 3. the RTL
        with tempfile.TemporaryDirectory() as tmp:
            rtl = Path(tmp) / "rtl"
            emit_artifact(plan, rtl)
            rtl_out, cycles = run_rtl(
                plan, rtl, {"input": x}, T=T, probe=probes, measure_cycles=True
            )
        ceiling = timestep_cycle_ceiling(plan)
        problems = []
        if not np.array_equal(np.asarray(py_out["output"]).reshape(out.shape), out):
            problems.append("software != plan (output)")
        if not np.array_equal(np.asarray(rtl_out["output"]).reshape(out.shape), out):
            problems.append("RTL != plan (output)")
        for spec in probes:
            if not np.array_equal(np.asarray(rtl_out[spec]), np.asarray(v_out[spec])):
                problems.append(f"RTL != plan (state {spec})")
        if max(cycles) > ceiling:
            problems.append(f"cycles {max(cycles)} > ceiling {ceiling}")
        used = sorted(set(picks.values()))
        streaming_cores = sum(core_is_event_streaming(c) for c in plan.cores)
        merged_groups = sum(
            len(groups) for c in plan.cores
            for groups in event_wide_merge_groups(c).values()
        )
        walkers = event_list_plan(plan).walkers
        event_engines = sum(
            1 for c in plan.cores for port, ms in c.weight_memory.items()
            for i, m in enumerate(ms)
            if type(m).__name__ == "EventWeightMemory"
            and not any(
                i in g[1:] for g in event_wide_merge_groups(c).get(port, ())
            )
        )
        return {
            **case, "status": "FAIL" if problems else "ok", "problems": problems,
            "list_walkers": len(walkers),
            "two_lane_engines": sum(
                1 for segs in walkers.values() if {x.lane for x in segs} == {0, 1}
            ),
            "search_engines": event_engines - len(walkers),
            "word_port": plan.input_word or None,
            "banked_spiking": sum(
                1 for pid, cs in plan.cores_by_population().items()
                if cs[0].is_event
                and history_realization_by_source(plan).get(pid) == "memory"
            ),
            "pipelined_engines": sum(
                1 for (cid, port, i) in walkers
                if pipeline and (
                    next(c for c in plan.cores if c.id == cid).weight_memory[port][i]
                    .dispatch == "wide"
                    or any(
                        g[0] == i for g in event_wide_merge_groups(
                            next(c for c in plan.cores if c.id == cid)
                        ).get(port, ())
                    )
                )
            ),
            "out_spikes": int(out.sum()), "states_probed": len(probes),
            "cycles_mean": round(sum(cycles) / len(cycles), 1), "ceiling": ceiling,
            "strategies_used": used, "streaming_cores": streaming_cores,
            "merged_groups": merged_groups, "depth": plan.depth,
            "skipped_prepass": len({
                c.population for c in plan.cores if not c.output_first_split
            }),
        }
    return last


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
