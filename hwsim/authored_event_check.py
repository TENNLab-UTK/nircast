"""RTL == plan on the authored Vogels-Abbott and neuron-model networks.

Compares output and every state of every population at every timestep, with the
recurrent block pinned `event-driven`, next to the same network under `csr-scan`, on the
recorded input. `event-driven+lists` adds producer-written event lists
(`event_lists=on`), which runs the generic sequencer on mixed csr and event cores.

    python -m hwsim.authored_event_check [T] [cores,...]

The networks are 2,000 neurons with ~80k synapses, so this takes about an hour at large
T and the defaults are small. Prints one JSON line per (network, cores, strategy).
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import warnings
from pathlib import Path

import numpy as np
from nirx.diagnostics import NirxError

ROOT = Path("tests/corpus/authored_networks")
#: name -> (nir, activity log, frac_bits, max_width)
NETWORKS = {
    "vogels_abbott_cuba": (ROOT / "vogels_abbott_cuba/vogels_abbott_cuba.nir", 8, 40),
    "vogels_abbott_coba": (ROOT / "vogels_abbott_coba/vogels_abbott_coba.nirx", 14, 46),
    "lif": (ROOT / "neuron_models/lif/lif.nir", 8, 40),
    "if": (ROOT / "neuron_models/if/if.nir", 8, 40),
    "alif": (ROOT / "neuron_models/alif/alif.nirx", 8, 40),
    "izhikevich": (ROOT / "neuron_models/izhikevich/izhikevich.nirx", 12, 44),
    "refractory_lif": (ROOT / "neuron_models/refractory_lif/refractory_lif.nirx", 8, 40),
    "integer_lif": (ROOT / "neuron_models/integer_lif/integer_lif.nirx", 0, 32),
}


def check(name: str, cores: int, strategy: str, T: int) -> dict:
    import nircast
    from hwsim.verilator_check import run_rtl
    from nircast.targets.verilog.emit import emit_artifact
    from nircast.targets.verilog.interp import run as v_run
    from nircast.targets.verilog.plan import EventWeightMemory
    from nircast.targets.verilog.structure import boundary_drain_cycles, level_cycles

    nir_path, frac, width = NETWORKS[name]
    log = np.load(nir_path.with_suffix(".activity.npz"))
    arr = np.asarray(log["input"])
    x = arr.reshape(arr.shape[0], -1)[:T]
    result = {"net": name, "cores": cores, "strategy": strategy, "T": T}
    # Find the self-loop block key once, from a throwaway compile.
    kwargs = dict(target="verilog", domain="fixed", frac_bits=frac, max_width=width,
                  target_options={"arch": "cores", "cores": str(cores)})
    overrides = {"*": "csr-scan"}
    profile = {}
    if strategy == "event-driven+lists":
        kwargs["target_options"] = {**kwargs["target_options"], "event_lists": "on"}
    if strategy.startswith("event-driven"):
        from nircast.diagnostics import collect
        from nircast.passes.import_ import import_nir_file
        from nircast.passes.normalize import normalize

        with collect():
            blocks = normalize(import_nir_file(nir_path)).blocks
        loops = [f"b{i}" for i, b in enumerate(blocks) if b.src == b.dst]
        assert loops, "the authored network has a recurrent block"
        for key in loops:
            overrides[key] = "event-driven"
        profile = {"profile": Path("activity.npz")}
    try:
        with tempfile.TemporaryDirectory() as out:
            base = nircast.compile(str(nir_path), strategy_overrides=overrides,
                                   out_dir=out, **profile, **kwargs)
    except NirxError as exc:
        return {**result, "status": f"refused:{exc.code}"}
    pops = {c.population: c for c in base.plan.cores}
    # Probe every state of every population (declared at compile time, by NIR node).
    from nircast.compiler import compile as _c  # noqa: F401  (same entry point)
    specs, probes = [], []
    for pid, core in pops.items():
        for state in core.state_widths:
            specs.append(f"pop.{state}")  # every authored network names its node `pop`
            probes.append(f"{pid}.{state}")
    plan = base.plan
    # Re-lower with probes; a pid is also a valid probe key via the plan.
    with tempfile.TemporaryDirectory() as out:
        art = nircast.compile(str(nir_path), strategy_overrides=overrides,
                              probes=tuple(specs), out_dir=out, **profile, **kwargs)
    plan = art.plan
    expected = v_run(plan, {k: x for k in [b.name for b in plan.boundaries
                                           if b.kind == "input"]}, T=T,
                     probe=tuple(probes))
    inputs = {b.name: x for b in plan.boundaries if b.kind == "input"}
    with tempfile.TemporaryDirectory() as tmp:
        rtl = Path(tmp) / "rtl"
        emit_artifact(plan, rtl)
        got, cycles = run_rtl(plan, rtl, inputs, T=T, probe=tuple(probes),
                              measure_cycles=True)
    problems = [
        k for k in expected
        if not np.array_equal(np.asarray(got[k]).reshape(np.asarray(expected[k]).shape),
                              np.asarray(expected[k]))
    ]
    ceiling = sum(level_cycles(plan)) + boundary_drain_cycles(plan) + 1
    spikes = int(sum(np.asarray(expected[k]).sum() for k in expected
                     if k.endswith("output") or "output" in k))
    pinned = any(
        isinstance(m, EventWeightMemory)
        for c in plan.cores for ms in c.weight_memory.values() for m in ms
    )
    if strategy.startswith("event-driven") and not pinned:
        problems = [*problems, "event pin was not applied"]
    if strategy == "event-driven+lists":
        from nircast.targets.verilog.structure import event_list_plan

        if not event_list_plan(plan).walkers:
            problems = [*problems, "no block walks a list"]
    return {**result, "status": "FAIL" if problems or max(cycles) > ceiling else "ok",
            "mismatched": problems, "cycles_mean": round(sum(cycles) / len(cycles)),
            "ceiling": ceiling, "output_spikes": spikes}


def main() -> None:
    sys.setrecursionlimit(1_000_000)
    threading.stack_size(512 * 1024 * 1024)
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    cores = [int(c) for c in (sys.argv[2] if len(sys.argv) > 2 else "1,3").split(",")]
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else list(NETWORKS)

    def work() -> None:
        for name in only:
            for c in cores:
                for strategy in ("csr-scan", "event-driven", "event-driven+lists"):
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            r = check(name, c, strategy, T)
                    except Exception as exc:
                        r = {"net": name, "cores": c, "strategy": strategy,
                             "status": "FAIL", "error": repr(exc)[:300]}
                    print(json.dumps(r), flush=True)

    t = threading.Thread(target=work)
    t.start()
    t.join()


if __name__ == "__main__":
    main()
