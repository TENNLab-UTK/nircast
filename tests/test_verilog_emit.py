"""The RTL emitter, structurally.

No toolchain needed: checks that `emit.py` turns a plan into RTL whose declared
structure (ports, widths, register set) matches the plan. Whether the RTL computes the
right values is checked in `hwsim/` under Verilator.

Two fixtures target structure a single-population test cannot reach: cross-population
wiring (`_two_level_graph`, a two-level feedforward network that runs
`_build_top_module`'s full-bus plumbing between two `net_core_*` modules) and a
population's delayed self-loop (`_self_recurrent_graph`, `own_depth >= 1` inside one
module). Fixtures are hand-built because the corpus builders are `float64`-domain with
no `nirx.dtype`/`nirx.range` metadata.

Yosys and Icarus syntax validation lives in `hwsim/test_spatial_syntax.py`; this file
stays in the default `pytest` gate.
"""

from __future__ import annotations

import nir
import nirx
import numpy as np
import pytest
from nirx.library import ALIF, IntegerLIF

from nircast.diagnostics import collect
from nircast.ir.populations import PopulationGraph
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact, render_modules
from nircast.targets.verilog.lower import lower as v_lower

FRAC_BITS = 8


def _normalized(graph: nir.NIRGraph) -> PopulationGraph:
    with collect():
        return normalize(import_graph(graph))


def _real_boundary(lo: float = -2.0, hi: float = 2.0) -> dict[str, object]:
    return {"nirx.dtype": "real", "nirx.range": np.array([lo, hi])}


def _lif_graph(n: int = 4) -> PopulationGraph:
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "lif": nir.LIF(
                    tau=np.full(n, 10.0),
                    r=np.ones(n),
                    v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "lif"), ("lif", "output")],
        )
    )


def _matrix_lif_graph(n: int = 3) -> PopulationGraph:
    rng = np.random.default_rng(1)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    bias = rng.normal(size=n) * 0.1
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "w": nir.Affine(weight=weight, bias=bias),
                "lif": nir.LIF(
                    tau=np.full(n, 10.0),
                    r=np.ones(n),
                    v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "w"), ("w", "lif"), ("lif", "output")],
        )
    )


def _alif_graph(n: int = 4) -> PopulationGraph:
    rng = np.random.default_rng(2)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nirx.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "w": nirx.Affine(weight=weight, bias=np.zeros(n)),
                "pop": ALIF(
                    tau=20.0,
                    tau_a=200.0,
                    v_th=np.linspace(0.5, 1.5, n),
                    beta=0.1,
                ),
                "output": nirx.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "w"), ("w", "pop"), ("pop", "output")],
        )
    )


def _integer_lif_graph(n: int = 4) -> PopulationGraph:
    return _normalized(
        nirx.NIRGraph(
            nodes={
                "input": nirx.Input(
                    input_type={"input": np.array([n])},
                    metadata={
                        "nirx.dtype": "int", "nirx.range": np.array([-8, 8])
                    },
                ),
                "pop": IntegerLIF(shape=(n,), leak_shift=1, v_th=4, v_reset=0),
                "output": nirx.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "pop"), ("pop", "output")],
        )
    )


def _two_level_graph(n: int = 3) -> PopulationGraph:
    """`Input -> LIF(pop1) -> Affine -> LIF(pop2) -> Output`: two feedthrough levels, no
    delay.

    The only fixture here that exercises `_build_top_module`'s cross-population full-bus
    wiring.
    """
    rng = np.random.default_rng(5)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "pop1": nir.LIF(
                    tau=np.full(n, 10.0),
                    r=np.ones(n),
                    v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "w": nir.Affine(weight=weight, bias=np.zeros(n)),
                "pop2": nir.LIF(
                    tau=np.full(n, 12.0),
                    r=np.ones(n),
                    v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("input", "pop1"), ("pop1", "w"), ("w", "pop2"), ("pop2", "output")],
        )
    )


def _self_recurrent_graph(n: int = 3, delay: int = 2) -> PopulationGraph:
    """A delayed self-loop: `pop`'s output feeds back into itself inside one
    `net_core_*` module (`own_depth >= 1`, no cross-module wiring).
    """
    rng = np.random.default_rng(6)
    w_in = rng.normal(size=(n, n)) / np.sqrt(n)
    w_rec = rng.normal(size=(n, n)) / np.sqrt(n)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "win": nir.Affine(weight=w_in, bias=np.zeros(n)),
                "pop": nir.LIF(
                    tau=np.full(n, 10.0),
                    r=np.ones(n),
                    v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "d": nir.Delay(delay=np.full(n, delay)),
                "wrec": nir.Affine(weight=w_rec, bias=np.zeros(n)),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[
                ("input", "win"),
                ("win", "pop"),
                ("pop", "d"),
                ("d", "wrec"),
                ("wrec", "pop"),
                ("pop", "output"),
            ],
        )
    )


def _cross_population_delayed_feedback_graph(
    n: int = 3, delay: int = 2
) -> PopulationGraph:
    """A delayed connection from the later-level population back to the earlier one.

    `pop2` (level 1) feeds `pop1` (level 0) with a delay. A consumer computing no later
    than the source's commit for the current timestep (source level >= consumer level)
    reads the source's history one stage earlier than a forward cross-population read
    does; a self-loop is one instance of this.
    """
    rng = np.random.default_rng(11)
    w1 = np.full((n, n), 5.0)
    wfb = rng.normal(size=(n, n)) / np.sqrt(n)
    return _normalized(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(
                    input_type={"input": np.array([n])}, metadata=_real_boundary()
                ),
                "pop1": nir.LIF(
                    tau=np.full(n, 10.0),
                    r=np.ones(n),
                    v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "w1": nir.Affine(weight=w1, bias=np.zeros(n)),
                "pop2": nir.LIF(
                    tau=np.full(n, 12.0),
                    r=np.ones(n),
                    v_leak=np.zeros(n),
                    v_threshold=np.ones(n),
                ),
                "d": nir.Delay(delay=np.full(n, delay)),
                "wfb": nir.Affine(weight=wfb, bias=np.zeros(n)),
                "output": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[
                ("input", "pop1"),
                ("pop1", "w1"),
                ("w1", "pop2"),
                ("pop2", "d"),
                ("d", "wfb"),
                ("wfb", "pop1"),
                ("pop2", "output"),
            ],
        )
    )


def _config(**overrides: object) -> CompileConfig:
    base: dict[str, object] = dict(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
    )
    base.update(overrides)
    return CompileConfig(**base)  # type: ignore[arg-type]


FIXTURES = {
    "lif": _lif_graph,
    "matrix_lif": _matrix_lif_graph,
    "alif": _alif_graph,
    "integer_lif": _integer_lif_graph,
    "two_level": _two_level_graph,
    "self_recurrent": _self_recurrent_graph,
    "cross_population_delayed_feedback": _cross_population_delayed_feedback_graph,
}


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_every_fixture_emits_one_module_per_population_plus_seq_and_top(
    name: str,
) -> None:
    graph = FIXTURES[name]()
    plan = v_lower(graph, _config())
    modules = render_modules(plan)
    populations = plan.by_population()
    assert set(modules) == {f"net_core_{_id(p)}" for p in populations} | {
        "net_seq",
        "net_top",
    }
    assert modules["net_top"].ports  # rtl_printer refuses a portless module anyway


def _id(name: str) -> str:
    from nircast.targets.verilog.emit import _ident

    return _ident(name)


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_state_registers_match_the_plans_own_declared_widths(name: str) -> None:
    """Every `n{index}_{state}` register is `max(NeuronPlan.state_widths[state].w, 1)`
    bits.

    The floor of 1 covers a value range inference proved is always 0
    (`WordLength.w == 0`), which has no Verilog signal.
    """
    graph = FIXTURES[name]()
    plan = v_lower(graph, _config())
    modules = render_modules(plan)
    by_pop = plan.by_population()
    for pid, neurons in by_pop.items():
        module = modules[f"net_core_{_id(pid)}"]
        regs = {r.name: r.width for r in module.regs}
        for index, neuron in enumerate(sorted(neurons, key=lambda n: n.index)):
            for state_name, wl in neuron.state_widths.items():
                reg_name = f"n{index}_{state_name}"
                assert reg_name in regs, f"{pid}: missing register {reg_name!r}"
                assert regs[reg_name] == max(wl.w, 1)


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_reset_values_match_the_plans_own_init_literals(name: str) -> None:
    graph = FIXTURES[name]()
    plan = v_lower(graph, _config())
    modules = render_modules(plan)
    by_pop = plan.by_population()
    for pid, neurons in by_pop.items():
        module = modules[f"net_core_{_id(pid)}"]
        regs = {r.name: r for r in module.regs}
        for index, neuron in enumerate(sorted(neurons, key=lambda n: n.index)):
            for state_name, init in neuron.init.items():
                reg = regs[f"n{index}_{state_name}"]
                expected = int(init) & ((1 << reg.width) - 1)
                assert reg.reset_value == expected


def test_a_population_nobody_reads_gets_no_history_register() -> None:
    """A population gets history registers only for the depths something reads.

    `_lif_graph`'s single population is read by the output boundary at depth 0, so it
    gets `hist0`; a population nothing read would get none. In `_two_level_graph`,
    `pop2` is read only by the output boundary and `pop1` only by `pop2`, both at depth
    0, so each gets exactly one history register and no deeper stages.
    """
    plan = v_lower(_two_level_graph(), _config())
    modules = render_modules(plan)
    for pid in plan.by_population():
        module = modules[f"net_core_{_id(pid)}"]
        hist_regs = sorted(r.name for r in module.regs if r.name.startswith("hist"))
        assert hist_regs == ["hist0_r"], f"{pid}: expected exactly one hist register"


def test_a_delayed_self_loop_builds_one_history_register_per_depth() -> None:
    """A `delay=2` self-loop needs `hist0`, `hist1`, and `hist2` (`own_depth == 2`), all
    inside the population module with no input port for the self-read.
    """
    plan = v_lower(_self_recurrent_graph(delay=2), _config())
    modules = render_modules(plan)
    by_pop = plan.by_population()
    (pid,) = by_pop
    module = modules[f"net_core_{_id(pid)}"]
    hist_regs = sorted(r.name for r in module.regs if r.name.startswith("hist"))
    assert hist_regs == ["hist0_r", "hist1_r", "hist2_r"]
    # A self-read never goes through an `in_<source>` port for its own source.
    assert not any(p.name == f"in_{_id(pid)}" for p in module.ports)


def test_cross_population_read_goes_through_an_input_port_not_a_self_read() -> None:
    plan = v_lower(_two_level_graph(), _config())
    modules = render_modules(plan)
    by_pop = plan.by_population()
    pop_by_level = {neurons[0].level: pid for pid, neurons in by_pop.items()}
    pop1, pop2 = pop_by_level[0], pop_by_level[1]
    pop2_module = modules[f"net_core_{_id(pop2)}"]
    assert any(p.name == f"in_{_id(pop1)}" for p in pop2_module.ports)
    pop1_module = modules[f"net_core_{_id(pop1)}"]
    assert any(p.name == "hist0" for p in pop1_module.ports)


def test_a_backward_delayed_connection_still_wires_through_an_input_port() -> None:
    """A backward delayed connection (`pop2 -> pop1`) is wired through an input port.

    Only the port is checked here; the read-tap offset this shape needs is a value-level
    claim checked under Verilator by `hwsim/test_spatial_verilator.py`.
    """
    plan = v_lower(_cross_population_delayed_feedback_graph(), _config())
    modules = render_modules(plan)
    by_pop = plan.by_population()
    pop_by_level = {neurons[0].level: pid for pid, neurons in by_pop.items()}
    pop1, pop2 = pop_by_level[0], pop_by_level[1]
    pop1_module = modules[f"net_core_{_id(pop1)}"]
    assert any(p.name == f"in_{_id(pop2)}" for p in pop1_module.ports)


def test_probe_ports_appear_only_when_requested() -> None:
    graph = _lif_graph()
    identity = graph.identity_map()
    ((node_name, (pid, *_rest)),) = identity.items()
    unprobed = render_modules(v_lower(graph, _config()))
    probed = render_modules(v_lower(graph, _config(probes=(f"{node_name}.v",))))
    core_name = f"net_core_{_id(pid)}"
    assert not any(p.name.startswith("probe_") for p in unprobed[core_name].ports)
    assert any(p.name == "probe_v" for p in probed[core_name].ports)
    assert any(p.name == f"probe_{_id(pid)}_v" for p in probed["net_top"].ports)


def test_a_probed_state_with_per_neuron_varying_width_sizes_the_port_by_sum() -> None:
    """A probe port is sized by the sum of per-neuron widths, not first width times n.

    `_alif_graph`'s per-neuron `v_th` gives `v` widths of 13/14/14/15 bits at
    frac_bits=8: 56 bits in total, where `first_neuron_width * n` would give 52 and drop
    bits.
    """
    graph = _alif_graph()
    plan = v_lower(graph, _config(probes=("pop.v",)))
    widths = [
        wl.w for n in plan.neurons for name, wl in n.state_widths.items() if name == "v"
    ]
    assert len(set(widths)) > 1, "fixture no longer exercises per-neuron-varying width"
    modules = render_modules(plan)
    by_pop = plan.by_population()
    (pid,) = by_pop
    module = modules[f"net_core_{_id(pid)}"]
    port = next(p for p in module.ports if p.name == "probe_v")
    assert port.width == sum(widths)


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_rendering_is_deterministic(name: str) -> None:
    """Two independent builds from the same plan print byte-identical RTL, so
    `nircast explain` and build diffs compare real changes, not noise.
    """
    from nircast.targets.verilog.rtl_printer import print_module

    graph = FIXTURES[name]()
    plan = v_lower(graph, _config())
    first = {k: print_module(v) for k, v in render_modules(plan).items()}
    second = {k: print_module(v) for k, v in render_modules(plan).items()}
    assert first == second


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_emit_artifact_writes_the_expected_build_directory(
    name: str, tmp_path: object
) -> None:
    import pathlib

    graph = FIXTURES[name]()
    plan = v_lower(graph, _config())
    out_dir = pathlib.Path(str(tmp_path)) / name
    top_path = emit_artifact(plan, out_dir)
    assert top_path == out_dir / "net_top.v"
    written = {p.name for p in out_dir.iterdir()}
    populations = plan.by_population()
    expected = {f"net_core_{_id(p)}.v" for p in populations} | {
        "net_seq.v",
        "net_top.v",
        "net_tb.v",
        "net.plan.json",
    }
    assert written == expected
    # Spatial mode writes no memory-wrapper files.
    assert not any("ram" in name.lower() for name in written)


def test_verilog_target_is_registered() -> None:
    """The Verilog target is registered (`targets/verilog/__init__.py::VerilogTarget`).

    See `tests/test_targets_verilog.py` for the target's conformance tests.
    """
    from nircast.targets.base import target_names

    assert "verilog" in target_names()
