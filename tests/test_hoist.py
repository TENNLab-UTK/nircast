"""Derived-parameter hoisting (`analysis/hoist.py`) and its Verilog wiring.

The Verilog target cannot divide a runtime value, so a per-neuron-varying `tau` is
handled by evaluating `1/tau` and `exp(-1/tau)` per neuron at compile time and reading
them back as parameters.
"""

from __future__ import annotations

import nir
import numpy as np
import pytest

from nircast.analysis.fold import fold
from nircast.analysis.hoist import HOIST_PREFIX, hoist, hoist_graph
from nircast.diagnostics import collect
from nircast.ir.populations import PopulationGraph
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.verilog.capabilities import VERILOG_CAPABILITIES
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower as v_lower
from tests.test_verilog_interp import FRAC_BITS
from tests.test_verilog_interp_cores import _run_all_three, _run_both_cores
from tests.test_verilog_lower import _config, _lif_graph, _real_boundary

OPS = VERILOG_CAPABILITIES.ops


def _tau_graph(tau: np.ndarray) -> PopulationGraph:
    n = len(tau)
    with collect():
        return normalize(
            import_graph(
                nir.NIRGraph(
                    nodes={
                        "input": nir.Input(
                            input_type={"input": np.array([n])},
                            metadata=_real_boundary(n),
                        ),
                        "lif": nir.LIF(
                            tau=tau, r=np.full(n, 24.0), v_leak=np.zeros(n),
                            v_threshold=np.ones(n),
                        ),
                        "output": nir.Output(output_type={"output": np.array([n])}),
                    },
                    edges=[("input", "lif"), ("lif", "output")],
                )
            )
        )


_TAU = np.array([4.0, 8.0, 16.0, 32.0])


def _ops(ast) -> set[str]:
    return {n.op for n in ast.values if n.args}


def test_unsupported_ops_over_a_varying_param_are_hoisted() -> None:
    (pop,) = _tau_graph(_TAU).populations
    assert "div" in _ops(pop.specialized)  # not buildable without hoisting
    result = hoist(pop.specialized, pop.params, pop.n, supported=OPS)
    assert not _ops(result.ast) - OPS
    assert result.params and all(
        name.startswith(HOIST_PREFIX) for name in result.params
    )
    for name, array in result.params.items():
        assert isinstance(array, np.ndarray) and array.shape == (pop.n,)
        assert name in {d.name for d in result.ast.params}


def test_hoisted_values_equal_what_fold_would_produce_per_neuron() -> None:
    """Hoisting neuron i's subtree gives the literal `fold` produces when it binds
    tau_i."""
    (pop,) = _tau_graph(_TAU).populations
    result = hoist(pop.specialized, pop.params, pop.n, supported=OPS)
    for i in range(pop.n):
        env = {k: v[i].item() if isinstance(v, np.ndarray) else v
               for k, v in pop.params.items()}
        folded = fold(pop.specialized, params=env)
        # Binding the hoisted names to their arrays must reproduce the same AST.
        env2 = {k: v[i].item() if isinstance(v, np.ndarray) else v
                for k, v in {**pop.params, **result.params}.items()}
        refolded = fold(result.ast, params=env2)
        assert refolded.values == folded.values
        assert refolded.state_next == folded.state_next
        assert refolded.output_values == folded.output_values


def test_uniform_network_is_untouched() -> None:
    graph = _lif_graph()  # uniform tau
    assert hoist_graph(graph, supported=OPS) == graph


def test_supported_ops_are_not_hoisted() -> None:
    """Only what the target cannot build is hoisted: `ALIF`'s varying threshold stays a
    plain memory read."""
    from tests.test_verilog_lower import _alif_graph

    graph = _alif_graph()
    assert hoist_graph(graph, supported=OPS) == graph


@pytest.mark.parametrize("arch,cores", [("spatial", None), ("cores", 1), ("cores", 2)])
def test_per_neuron_tau_lowers(arch: str, cores: int | None) -> None:
    plan = v_lower(_tau_graph(_TAU), _config(), arch=arch, cores=cores)
    assert plan is not None


def test_per_neuron_tau_hoisted_to_param_memory_in_cores_mode() -> None:
    plan = v_lower(_tau_graph(_TAU), _config(), arch="cores", cores=1)
    names = {name for core in plan.cores for name in core.param_memory}
    assert names and all(n.startswith(HOIST_PREFIX) for n in names)


@pytest.mark.parametrize("cores", [1, 2])
def test_per_neuron_tau_matches_python_fixed_artifact(cores: int) -> None:
    graph = _tau_graph(_TAU)
    py_out, v_out, _ = _run_both_cores(graph, cores=cores, T=24)
    np.testing.assert_array_equal(py_out["output"], v_out["output"])
    assert v_out["output"].any(), "vacuous: the network never spiked"


def test_per_neuron_tau_spatial_and_cores_agree() -> None:
    _run_all_three(_tau_graph(_TAU), cores_list=(1, 2, 4), T=24)


def test_spatial_plan_runs() -> None:
    graph = _tau_graph(_TAU)
    plan = v_lower(graph, _config())
    rng = np.random.default_rng(0)
    out = v_run(plan, {"input": rng.uniform(-1.5, 1.5, size=(24, 4))}, T=24, probe=())
    assert out["output"].shape[:2] == (24, 4)
    assert FRAC_BITS == 8
