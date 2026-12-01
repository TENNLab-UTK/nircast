"""Timestep overlap across levels (`overlap=on`, opt-in, arch='cores').

Structural and cost-model checks, no simulator: the option round-trips into the plan
and `net.plan.json`; the read offsets and physical history depths follow
`structure.py`'s overlap section; the static cycle ceiling is the max over levels;
shapes the schedule cannot run are refused by name; and `resources.py` matches the RTL
with overlap on. RTL == plan checks are in `hwsim/test_overlap_verilator.py`, which
imports the graph builders below.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import nir
import nirx
import numpy as np
import pytest
from nirx.library import NorseALIF

import nircast
from nircast.diagnostics import NircastError, collect
from nircast.ir.populations import PopulationGraph
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import render_modules
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import VerilogPlan
from nircast.targets.verilog.resources import estimate_resources
from nircast.targets.verilog.structure import (
    boundary_drain_cycles,
    level_cycles,
    overlap_physical_depths,
    overlap_reads,
    timestep_cycle_ceiling,
)
from tests.test_verilog_resources import _assert_matches_rtl

PROFILE = Path("activity.npz")  # presence-only


class RangedLI(nirx.NonSpikingPrimitive):
    """A graded leaky integrator with a bounded state: its history is memory-realized
    (the default for a non-event population), so a self-loop exercises the ring
    buffer's same-level read."""

    v = nirx.State(init=0.0)
    i = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.clamp(self.v - self.v * 0.25 + self.i, -8.0, 8.0)
        self.output = self.v


class FirstLI(nirx.NonSpikingPrimitive):
    """Graded and output-first (its output is the old state, so it depends on no input
    port): a memory-realized population that needs the output-only pre-pass."""

    v = nirx.State(init=0.0)
    i = nirx.InputPort()

    def step(self) -> None:
        self.output = self.v
        self.v = nirx.clamp(self.v - self.v * 0.25 + self.i, -8.0, 8.0)


def _q(a: np.ndarray) -> np.ndarray:
    return np.round(a * 256) / 256


def _binary_input(n: int) -> nir.Input:
    node = nir.Input(input_type={"input": np.array([n])})
    node.metadata = {"nirx.dtype": "int", "nirx.range": [0, 1]}
    return node


def _output(n: int) -> nir.Output:
    node = nir.Output(output_type={"output": np.array([n])})
    node.metadata = {"nirx.dtype": "real", "nirx.range": [0.0, 1.0]}
    return node


def _population(kind: str, n: int) -> nir.NIRNode:
    if kind == "lif":
        return nir.LIF(
            tau=np.full(n, 4.0),
            r=np.ones(n),
            v_leak=np.zeros(n),
            v_threshold=np.full(n, 0.6),
        )
    if kind == "alif":  # fire-first: needs the output-only pre-pass
        return NorseALIF(
            shape=(n,),
            tau_mem=4.0,
            tau_syn=2.0,
            tau_adapt=20.0,
            v_leak=0.0,
            v_th=1.0,
            v_reset=0.0,
            beta=0.5,
        )
    if kind == "rli":
        return RangedLI(shape=(n,))
    if kind == "fli":
        return FirstLI(shape=(n,))
    raise AssertionError(kind)


def chain_graph(
    kinds: list[str],
    *,
    seed: int = 7,
    n_in: int = 12,
    recurrence: dict[int, int] | None = None,
    skip: tuple[int, int, int] | None = None,
    input_skip: bool = False,
    back: tuple[int, int, int] | None = None,
    drive: float = 2.5,
) -> nir.NIRGraph:
    """`input -> p0 -> p1 -> ... -> output`, one level per population, plus optional
    self-loops (`recurrence[i] = delay`, `0` = undelayed), a skip connection
    `(src, dst, delay)`, a direct input -> last-population connection, and a backward
    edge `(src, dst, delay)` from a later population to an earlier one."""
    rng = np.random.default_rng(seed)
    nodes: dict[str, nir.NIRNode] = {"input": _binary_input(n_in)}
    edges: list[tuple[str, str]] = []
    prev, prev_n = "input", n_in
    sizes = []
    for i, kind in enumerate(kinds):
        n = int(rng.integers(5, 9))
        sizes.append(n)
        nodes[f"w{i}"] = nir.Linear(weight=_q(rng.normal(0, drive, (n, prev_n))))
        nodes[f"p{i}"] = _population(kind, n)
        edges += [(prev, f"w{i}"), (f"w{i}", f"p{i}")]
        if recurrence and i in recurrence:
            nodes[f"r{i}"] = nir.Linear(weight=_q(rng.normal(0, 0.6, (n, n))))
            if recurrence[i]:
                nodes[f"d{i}"] = nir.Delay(delay=np.full(n, recurrence[i]))
                edges += [(f"p{i}", f"r{i}"), (f"r{i}", f"d{i}"), (f"d{i}", f"p{i}")]
            else:
                edges += [(f"p{i}", f"r{i}"), (f"r{i}", f"p{i}")]
        prev, prev_n = f"p{i}", n
    for tag, link in (("sk", skip), ("bk", back)):
        if link is None:
            continue
        a, b, delay = link
        nodes[tag] = nir.Linear(weight=_q(rng.normal(0, 1.5, (sizes[b], sizes[a]))))
        if delay:
            nodes[f"{tag}d"] = nir.Delay(delay=np.full(sizes[a], delay))
            edges += [(f"p{a}", f"{tag}d"), (f"{tag}d", tag)]
        else:
            edges.append((f"p{a}", tag))
        edges.append((tag, f"p{b}"))
    if input_skip:
        nodes["isk"] = nir.Linear(weight=_q(rng.normal(0, 1.5, (sizes[-1], n_in))))
        edges += [("input", "isk"), ("isk", f"p{len(kinds) - 1}")]
    nodes["output"] = _output(prev_n)
    edges.append((prev, "output"))
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


def normalized(graph: nir.NIRGraph) -> PopulationGraph:
    with collect(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return normalize(import_graph(graph))


def overlap_plan(
    graph: nir.NIRGraph | PopulationGraph,
    strategy: str = "dense-scan",
    cores: int = 3,
    *,
    overlap: bool = True,
    probes: tuple[str, ...] = (),
    max_width: int = 48,
) -> VerilogPlan:
    population_graph = (
        graph if isinstance(graph, PopulationGraph) else normalized(graph)
    )
    config = CompileConfig(
        target="verilog",
        domain="fixed",
        frac_bits=8,
        max_width=max_width,
        probes=probes,
        strategy_overrides={"*": strategy},
        profile=PROFILE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lower(
            population_graph, config, arch="cores", cores=cores, overlap=overlap
        )


# -- the option and the plan record -----------------------------------------------


def test_option_round_trips_through_compile_and_the_plan_json(tmp_path: Path) -> None:
    graph = chain_graph(["lif", "lif"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph,
            target="verilog",
            domain="fixed",
            frac_bits=8,
            max_width=48,
            target_options={"arch": "cores", "cores": "2", "overlap": "on"},
            out_dir=tmp_path,
        )
    plan = artifact.plan
    assert plan.overlap and plan.output_lag == 1
    on_disk = json.loads((tmp_path / "net.plan.json").read_text())
    assert on_disk["overlap"] is True and on_disk["output_lag"] == 1
    assert on_disk["config"]["target_options"]["overlap"] == "on"
    assert on_disk["schema"] == 1


def test_default_is_off_and_builds_the_serial_sequencer() -> None:
    plan = overlap_plan(chain_graph(["lif", "lif"]), overlap=False)
    assert not plan.overlap and plan.output_lag == 0
    seq = render_modules(plan)["net_seq"]
    assert "fill" not in {reg.name for reg in seq.regs}
    on = render_modules(overlap_plan(chain_graph(["lif", "lif"])))["net_seq"]
    assert "fill" in {reg.name for reg in on.regs}


def test_output_lag_is_depth_minus_one() -> None:
    plan = overlap_plan(chain_graph(["lif", "lif", "lif", "lif"]), cores=4)
    assert plan.depth == 4 and plan.output_lag == 3


# -- read offsets, physical depths, the ceiling ------------------------------------


def test_read_offsets_follow_the_level_distance() -> None:
    plan = overlap_plan(
        chain_graph(
            ["lif", "lif", "lif", "lif"],
            skip=(0, 3, 0),
            input_skip=True,
            recurrence={1: 2},
        ),
        cores=4,
    )
    by_level = {c.level: c.population for c in plan.cores}
    reads = overlap_reads(plan)
    p0, p1, _p2, p3 = (by_level[k] for k in range(4))
    assert reads[(p0, "input")][0] == 0  # level 0 reads the newest input
    assert reads[(p3, "input")][0] == 3  # level 3 reads the input 3 steps back
    assert reads[(p1, p0)][0] == 0  # adjacent level: unchanged
    assert reads[(p3, p0)][0] == 2  # skip over two levels: two more slots
    assert reads[(p1, p1)] == (-1, 2, 2)  # a self-read: one slot earlier
    assert reads[("output", p3)][0] == 0  # the output reads the last level as is
    phys = overlap_physical_depths(plan)
    assert phys["input"] == 3 and phys[p0] == 2 and phys[p1] == 1 and phys[p3] == 0


def test_an_adjacent_chain_needs_no_extra_history() -> None:
    """An input -> recurrent L0 -> L1 -> output chain gains no history slot: every
    crossing is to the adjacent level; the self-read moves one slot earlier."""
    plan = overlap_plan(chain_graph(["lif", "lif"], recurrence={0: 1}), "event-wide", 2)
    phys = overlap_physical_depths(plan)
    assert set(phys.values()) == {0}


def test_ceiling_is_the_max_over_levels() -> None:
    graph = chain_graph(["lif", "lif", "lif"])
    serial = overlap_plan(graph, overlap=False)
    on = overlap_plan(graph)
    levels = level_cycles(on)
    assert levels == level_cycles(serial)
    assert (
        timestep_cycle_ceiling(serial)
        == sum(levels) + boundary_drain_cycles(serial) + 1
    )
    assert timestep_cycle_ceiling(on) == max(levels) + boundary_drain_cycles(on) + 1
    assert estimate_resources(on).cycles_per_timestep == max(levels)
    assert estimate_resources(serial).cycles_per_timestep == sum(levels)


# -- refusals ----------------------------------------------------------------------


def test_spatial_is_refused() -> None:
    config = CompileConfig(target="verilog", domain="fixed", frac_bits=8, max_width=48)
    with pytest.raises(NircastError) as info:
        lower(
            normalized(chain_graph(["lif", "lif"])),
            config,
            arch="spatial",
            overlap=True,
        )
    assert info.value.code == "overlap-needs-cores"


def test_a_recurrence_across_levels_is_refused_unless_delayed_enough() -> None:
    """p1 (level 1) feeding back into p0 (level 0): with overlap p0 runs one step
    ahead of p1, so the read needs a delay of at least 2."""
    with pytest.raises(NircastError) as info:
        overlap_plan(chain_graph(["lif", "lif"], back=(1, 0, 1)), cores=2)
    assert info.value.code == "overlap-cross-level-recurrence"
    plan = overlap_plan(chain_graph(["lif", "lif"], back=(1, 0, 2)), cores=2)
    assert plan.depth == 2


def test_an_undelayed_event_self_read_of_a_fire_first_population_is_accepted() -> None:
    """The event scatter waits for the output-first pre-pass (`emit.py`'s `start_gate`);
    `hwsim/test_overlap_verilator.py` has the RTL == plan cases."""
    graph = chain_graph(["lif", "alif", "lif"], recurrence={1: 0})
    for strategy in ("event-wide", "event-driven", "dense-scan"):
        assert overlap_plan(graph, strategy, 3).overlap


# -- the cost model ----------------------------------------------------------------

EXACT_CASES = {
    "two_level": (["lif", "lif"], {}),
    "four_level_skip": (["lif", "lif", "lif", "lif"], {"skip": (0, 3, 0)}),
    "skip_delayed_recurrent": (
        ["lif", "lif", "lif", "lif"],
        {"skip": (0, 2, 2), "recurrence": {1: 2}},
    ),
    "input_skip": (["lif", "lif", "lif"], {"input_skip": True}),
    "memory_self_loop": (["lif", "rli", "lif"], {"recurrence": {1: 2, 2: 1}}),
    "back_edge_delay_2": (["lif", "lif"], {"back": (1, 0, 2)}),
}


@pytest.mark.parametrize(
    "strategy", ["dense-scan", "csr-scan", "event-wide", "event-driven"]
)
@pytest.mark.parametrize("name", sorted(EXACT_CASES))
@pytest.mark.parametrize("extra_cores", [0, 2])
def test_resource_estimate_matches_emitted_rtl_with_overlap(
    name: str,
    strategy: str,
    extra_cores: int,
) -> None:
    kinds, kw = EXACT_CASES[name]
    try:
        plan = overlap_plan(
            chain_graph(kinds, **kw), strategy, len(kinds) + extra_cores
        )
    except NircastError as exc:  # a graded source cannot take an event pin
        assert exc.code == "event-driven-requires-binary-source"
        return
    assert plan.overlap
    _assert_matches_rtl(plan, (name, strategy, extra_cores))
