# ruff: noqa: E501, E402, E702, E701, I001
"""RTL == plan on every probed state, software == plan, and identical output across
strategies, on the SHD-shaped network at several core counts.

    python -m hwsim.shd_like_equivalence <T> <cores,...> [mode,...]   e.g.  30 2,4,8
    python -m hwsim.shd_like_equivalence 20 2,4,8 wide,wide+overlap

Modes: dense, event, wide, mixed (the four traversals) and wide+overlap (`event-wide`
with timestep overlap, `overlap=True`; its outputs appear `depth - 1` steps late in the
RTL, which the testbench re-aligns, and its static ceiling is the max over levels).
`+lists` turns on producer-written event lists (`event_lists=True`): event+lists,
wide+lists, wide+lists+overlap. `+cols2` adds two active columns per cycle
(`event_columns=2`): wide+lists+cols2, wide+lists+cols2+overlap. `+pipe` registers the
walker's ROM address (`event_pipeline=True`): wide+lists+pipe, wide+lists+cols2+pipe,
wide+lists+cols2+pipe+overlap (not run by default). `+deep` is `event_pipeline=deep`:
wide+lists+cols2+deep, wide+lists+cols2+deep+overlap, wide+lists+deep (not run by
default). `HIDDEN=alif` / `PREPASS=undelayed` select a Norse ALIF hidden layer /
`fire_first_prepass` (`hwsim/shd_like_network.py`).
"""

import os
import json
import sys
import tempfile
import warnings

sys.setrecursionlimit(1_000_000)
from pathlib import Path

import numpy as np

from hwsim import shd_like_network as shdlike
from hwsim.verilator_check import run_rtl
from nircast.compiler import compile as nc
from nircast.diagnostics import collect
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.structure import timestep_cycle_ceiling

T = int(sys.argv[1]); cores_list = [int(c) for c in sys.argv[2].split(",")]
for ws in (5.0,):
    g = shdlike.graph(w_scale=ws, seed=3)
    with collect(), warnings.catch_warnings():
        warnings.simplefilter("ignore"); graph = normalize(import_graph(g))
    nb = len(graph.blocks)
    modes = {"dense": {"*": "dense-scan"}, "event": {"*": "event-driven"}, "wide": {"*": "event-wide"},
             "mixed": {"*": "event-wide", "b1": "event-driven", "b2": "csr-scan"},
             "wide+overlap": {"*": "event-wide"},
             "event+lists": {"*": "event-driven"}, "wide+lists": {"*": "event-wide"},
             "wide+lists+overlap": {"*": "event-wide"},
             "wide+lists+cols2": {"*": "event-wide"},
             "wide+lists+cols2+overlap": {"*": "event-wide"}}
    extra_modes = {"wide+lists+pipe": {"*": "event-wide"}, "wide+lists+cols2+pipe": {"*": "event-wide"},
                   "wide+lists+pipe+overlap": {"*": "event-wide"},
                   "wide+lists+cols2+pipe+overlap": {"*": "event-wide"},
                   "wide+lists+deep": {"*": "event-wide"}, "wide+lists+cols2+deep": {"*": "event-wide"},
                   "wide+lists+cols2+deep+overlap": {"*": "event-wide"}}
    if len(sys.argv) > 3:
        modes = {m: {**modes, **extra_modes}[m] for m in sys.argv[3].split(",")}
    x = (np.random.default_rng(11).random((T, int(os.environ.get('NIN', '700')))) < 0.106).astype(np.int64)
    id_map = {n:p for n,(p,*_r) in graph.identity_map().items()}
    for cores in cores_list:
        ref = None
        for name, ov in modes.items():
            cfg0 = CompileConfig(target="verilog", domain="fixed", frac_bits=8, max_width=48, probes=(), strategy_overrides=ov, profile=Path("activity.npz"))
            ov_flag = name.endswith("+overlap")
            lists = "+lists" in name
            cols = 2 if "+cols2" in name else 1
            deep = "+deep" in name
            pipe = "+pipe" in name or deep
            p0 = v_lower(graph, cfg0, arch="cores", cores=cores, overlap=ov_flag, event_lists=lists, event_columns=cols, event_pipeline=pipe, event_pipeline_deep=deep, fire_first_prepass=shdlike.prepass_option())
            node_of = {}
            for n,p in id_map.items(): node_of.setdefault(p,n)
            specs=[];probes=[]
            for c in {c.population:c for c in p0.cores}.values():
                for s in c.state_widths: specs.append(f"{node_of[c.population]}.{s}"); probes.append(f"{c.population}.{s}")
            cfg = CompileConfig(target="verilog", domain="fixed", frac_bits=8, max_width=48, probes=tuple(specs), strategy_overrides=ov, profile=Path("activity.npz"))
            plan = v_lower(graph, cfg, arch="cores", cores=cores, overlap=ov_flag, event_lists=lists, event_columns=cols, event_pipeline=pipe, event_pipeline_deep=deep, fire_first_prepass=shdlike.prepass_option())
            exp = v_run(plan, {"input": x}, T=T, probe=tuple(probes))
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)/"r"; emit_artifact(plan, d)
                got, cyc = run_rtl(plan, d, {"input": x}, T=T, probe=tuple(probes), measure_cycles=True)
            bad = [k for k in exp if not np.array_equal(np.asarray(got[k]).reshape(np.asarray(exp[k]).shape), np.asarray(exp[k]))]
            out = np.asarray(exp["output"])
            with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                net = nc(graph, target="python", domain="fixed", frac_bits=8, max_width=48, probes=(), strategy_overrides={"*":"array"}, out_dir=Path(tmp)/"py")
                py = net.run(inputs={"input": x}, reset=True, T=T, probe=[])
            sw = bool(np.array_equal(np.asarray(py["output"]).reshape(out.shape), out))
            same_across = None
            if ref is None: ref = out
            else: same_across = bool(np.array_equal(ref, out))
            ceil = timestep_cycle_ceiling(plan)
            cyc = cyc[plan.output_lag:]  # the pipeline-fill steps are not timesteps
            print(json.dumps({"cores": cores, "mode": name, "RTL==plan(all states)": not bad, "mismatch": bad, "software==plan": sw, "same_output_as_dense": same_across, "out_spikes": int(out.sum()), "states": len(probes), "cycles_mean": round(sum(cyc)/len(cyc)), "cycles_max": max(cyc), "ceiling": ceil, "max<=ceil": max(cyc) <= ceil, "register_bits": plan.resources.register_bits, "logic_bits": sum(plan.resources.logic_bits.values()), "memory_bits": plan.resources.memory_bits, "lutram_bits": plan.resources.lutram_bits}), flush=True)
