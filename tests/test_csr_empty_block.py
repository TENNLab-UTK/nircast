"""A `csr-scan` block with no nonzero weight on a core and a bias.

An empty CSR block contributes no gather step (`emit.py::_gather_schedule`), and that
step is where its bias is added. Such a core gets one zero-weight pad entry on its first
row (`lower.py::_weight_memories`), which gives the block a step whose finalize adds
every row's bias. These check the plan, the plan model against the Python artifact, and
the resource estimate against the emitted RTL; `hwsim/test_empty_core_bias_verilator.py`
is the RTL == plan check.
"""

from __future__ import annotations

import warnings

import nir
import numpy as np

import nircast
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.plan import CSRWeightMemory
from tests.test_verilog_resources import _assert_matches_rtl


def _check_supported(graph: nir.NIRGraph, n_in: int, tmp_path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = nircast.compile(
            graph, target="verilog", domain="fixed", frac_bits=8, max_width=32,
            strategy_overrides={"*": "csr-scan"},
            target_options={"arch": "cores", "cores": "2"},
            out_dir=tmp_path / "build",
        ).plan
        net = nircast.compile(
            graph, target="python", domain="fixed", frac_bits=8, max_width=32,
            out_dir=tmp_path / "py",
        )
    memories = [m for c in plan.cores for m in c.weight_memory["input"]]
    assert all(isinstance(m, CSRWeightMemory) for m in memories)
    assert all(m.nnz >= 1 and m.bias is not None for m in memories), "pad entry"
    x = (np.random.default_rng(0).random((40, n_in)) < 0.4).astype(np.int64)
    software = np.asarray(net.run(inputs={"input": x}, reset=True, T=40)["output"])
    model = np.asarray(v_run(plan, {"input": x}, T=40, probe=())["output"])
    assert model.sum() > 0
    np.testing.assert_array_equal(model, software.reshape(model.shape))
    _assert_matches_rtl(plan, "empty csr core with a bias")


def test_an_all_zero_csr_block_with_a_bias_is_realized(tmp_path) -> None:
    n = 8
    inp = nir.Input(input_type={"input": np.array([n])})
    inp.metadata = {"nirx.dtype": "int", "nirx.range": [0, 1]}
    out = nir.Output(output_type={"output": np.array([n])})
    out.metadata = {"nirx.dtype": "real", "nirx.range": [0.0, 1.0]}
    graph = nir.NIRGraph(
        nodes={
            "input": inp,
            "w": nir.Affine(weight=np.zeros((n, n)), bias=np.full(n, 1.5)),
            "pop": nir.LIF(
                tau=np.full(n, 4.0),
                r=np.ones(n),
                v_leak=np.zeros(n),
                v_threshold=np.ones(n),
                v_reset=np.zeros(n),
            ),
            "output": out,
        },
        edges=[("input", "w"), ("w", "pop"), ("pop", "output")],
        type_check=False,
    )
    _check_supported(graph, int(graph.nodes["input"].input_type["input"][0]), tmp_path)


def test_a_core_with_no_entries_and_a_bias_is_realized(tmp_path) -> None:
    n_in, n = 16, 8
    w = np.zeros((n, n_in))
    w[n // 2 :] = np.eye(n // 2, n_in)  # entries only on the second half of the rows
    inp = nir.Input(input_type={"input": np.array([n_in])})
    inp.metadata = {"nirx.dtype": "int", "nirx.range": [0, 1]}
    out = nir.Output(output_type={"output": np.array([n])})
    out.metadata = {"nirx.dtype": "real", "nirx.range": [0.0, 1.0]}
    graph = nir.NIRGraph(
        nodes={
            "input": inp,
            "w": nir.Affine(weight=w, bias=np.full(n, 0.5)),
            "pop": nir.LIF(
                tau=np.full(n, 4.0),
                r=np.ones(n),
                v_leak=np.zeros(n),
                v_threshold=np.ones(n),
                v_reset=np.zeros(n),
            ),
            "output": out,
        },
        edges=[("input", "w"), ("w", "pop"), ("pop", "output")],
        type_check=False,
    )
    _check_supported(graph, int(graph.nodes["input"].input_type["input"][0]), tmp_path)
