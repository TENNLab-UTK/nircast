# ruff: noqa: E501, E402, E702, E731, B008
"""SHD-shaped synthetic network (700 binary inputs -> 200 recurrent LIF -> 20 LIF, 2^-8
weights) and a cycles/step measurement of dense / event / wide on it.

    NIN=700 NH=200 WS=5 python -m hwsim.shd_like_network <cores> <T> dense,event,wide

The Norse ALIF network topology without the trained weights: use it to measure cycles,
never accuracy. `HIDDEN=alif` makes the recurrent hidden layer a Norse ALIF (fire-first,
read back through an explicit one-step Delay, like the trained cell);
`PREPASS=undelayed` then compiles with `fire_first_prepass=undelayed` (its output-only
pre-pass skipped).
"""
import sys
import tempfile
import threading
import warnings

sys.setrecursionlimit(1_000_000); threading.stack_size(512*1024*1024)
from pathlib import Path

import nir
import numpy as np


def _hidden(n_h):
    from hwsim.test_csr_scan_verilator import _lif
    if __import__('os').environ.get('HIDDEN', 'lif') == 'alif':
        from nirx.library import NorseALIF
        return NorseALIF(shape=(n_h,), tau_mem=4.0, tau_syn=2.0, tau_adapt=20.0, v_leak=0.0, v_th=1.0, v_reset=0.0, beta=0.5)
    return _lif(n_h, 4.0)


def prepass_option() -> str:
    """`fire_first_prepass` for the measurement scripts (`PREPASS`, default `always`)."""
    return __import__('os').environ.get('PREPASS', 'always')


def graph(n_in=int(__import__('os').environ.get('NIN','700')), n_h=int(__import__('os').environ.get('NH','200')), n_o=20, seed=0, w_scale=1.0):
    from hwsim.test_csr_scan_verilator import _input, _lif, _output
    rng = np.random.default_rng(seed)
    q = lambda a: np.round(a * 256) / 256     # weights on a 2^-8 grid like the trained cells
    return nir.NIRGraph(nodes={
        "input": _input(n_in),
        "w_in": nir.Linear(weight=q(rng.normal(0, 0.12 * w_scale, (n_h, n_in)))),
        "h": _hidden(n_h),
        "w_rec": nir.Linear(weight=q(rng.normal(0, 0.05 * w_scale, (n_h, n_h)))),
        "d": nir.Delay(delay=np.ones(n_h)),
        "w_out": nir.Linear(weight=q(rng.normal(0, 0.2 * w_scale, (n_o, n_h)))),
        "o": _lif(n_o, 4.0),
        "output": _output(n_o),
    }, edges=[("input","w_in"),("w_in","h"),("h","w_rec"),("w_rec","d"),("d","h"),("h","w_out"),("w_out","o"),("o","output")], type_check=False)
def main():
    import nircast
    from hwsim.verilator_check import run_rtl
    from nircast.targets.verilog.emit import emit_artifact
    from nircast.targets.verilog.interp import run as v_run
    from nircast.targets.verilog.structure import boundary_drain_cycles, level_cycles
    cores, T = int(sys.argv[1]), int(sys.argv[2])
    modes = sys.argv[3].split(",")
    for mode in modes:
        ov = {"*": "dense-scan"}; kw = {}
        if mode == "event":
            ov = {"*": "event-driven"}; kw["profile"] = Path("activity.npz")
        elif mode == "wide":
            ov = {"*": "event-wide"}; kw["profile"] = Path("activity.npz")
        opts = {"arch": "cores", "cores": str(cores), "fire_first_prepass": prepass_option()}
        with warnings.catch_warnings(), tempfile.TemporaryDirectory() as out:
            warnings.simplefilter("ignore")
            a = nircast.compile(graph(w_scale=float(__import__("os").environ.get("WS","4"))), target="verilog", domain="fixed", frac_bits=8, max_width=48,
                                strategy_overrides=ov, target_options=opts, out_dir=out, **kw)
        plan = a.plan
        x = {"input": (np.random.default_rng(1).random((T, int(__import__('os').environ.get('NIN','700')))) < 0.106).astype(np.int64)}
        exp = v_run(plan, x, T=T, probe=())
        with tempfile.TemporaryDirectory() as tmp:
            dd = Path(tmp)/"rtl"; emit_artifact(plan, dd)
            got, cyc = run_rtl(plan, dd, x, T=T, measure_cycles=True)
        ceil = sum(level_cycles(plan)) + boundary_drain_cycles(plan) + 1
        eq = all(np.array_equal(np.asarray(got[k]), np.asarray(exp[k])) for k in exp)
        print(f"shdlike c{cores} {mode}: RTL==plan {eq} spikes {int(sum(np.asarray(exp[k]).sum() for k in exp))} cycles min {min(cyc)} mean {sum(cyc)/len(cyc):.0f} max {max(cyc)} ceil {ceil}", flush=True)
if __name__ == "__main__":
    t = threading.Thread(target=main); t.start(); t.join()
