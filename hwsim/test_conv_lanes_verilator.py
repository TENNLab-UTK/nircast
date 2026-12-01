"""Conv output-channel lanes (`conv_lanes`): RTL == plan model under Verilator.

A laned conv core computes P output channels per spatial position (one source read and
one packed kernel word per tap, P multiply-accumulate lanes) and feeds the P sums one
row per cycle through its unchanged neuron body, so rows commit slot-major, lane-minor.
Every case checks the output and every state of every population at every timestep
against `interp.py`, that the plan has laned cores, that the reference is active, and
that the measured cycles per step equal the static ceiling (`timestep_cycle_ceiling`:
`sum(level_cycles) + boundary_drain_cycles + 1` serial, the `max` with overlap, laned
levels priced by `structure.py::core_cycles`'s `slots * W + P_last + Pd`).

Coverage: every source kind (1-bit input boundary through a registered bank or the flat
bus, a 1-bit spiking population on a shift register, a graded real input, a graded
SumPool history on a memory bank), uneven P (`P_last != P`), `P > K + 4` (`W = P`),
conv1d and conv2d, stride / dilation / asymmetric padding / non-square, a per-channel
bias ROM (72 channels), cores 1-3 (channel chunks), overlap on and off, a laned producer
feeding an `event-wide` consumer through event lists (out-of-order appends), the
conv/pool support fixtures, the `scnn` corpus network and the snntorch_lif fixture at c5
(few steps). Needs Verilator.
"""

from __future__ import annotations

import warnings
import zlib
from pathlib import Path

import numpy as np
import pytest
from tests.test_conv_lanes import SHAPES, conv_lane_net, lane_plan
from tests.test_verilog_lower import _config

from hwsim.test_conv_params_syntax import FIXTURES
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.plan import EventWeightMemory, VerilogPlan
from nircast.targets.verilog.structure import (
    boundary_realization_by_name,
    core_is_conv_laned,
    history_realization_by_source,
    timestep_cycle_ceiling,
)

T = 8
ROOT = Path(__file__).resolve().parent.parent


def _inputs(plan: VerilogPlan, seed: str, graded: bool, steps: int = T):
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    out = {}
    for boundary in plan.boundaries:
        if boundary.kind != "input":
            continue
        out[boundary.name] = (
            rng.uniform(-2.0, 2.0, (steps, boundary.n)) if graded
            else (rng.random((steps, boundary.n)) < 0.35).astype(np.int64)
        )
    return out


def check(
    plan: VerilogPlan, probes, inputs, tmp_path: Path, label: str, steps: int = T,
    *, need_output: bool = True,
) -> list[int]:
    """RTL == plan on every output and probe; cycles == the static ceiling."""
    assert any(core_is_conv_laned(c) for c in plan.cores), f"{label}: no laned core"
    expected = v_run(plan, inputs, T=steps, probe=probes)
    watched = [k for k in expected if k not in probes] if need_output else list(probes)
    assert any(np.any(np.asarray(expected[k])) for k in watched), (
        f"{label}: the reference is silent"
    )
    emit_artifact(plan, tmp_path)
    got, cycles = run_rtl(
        plan, tmp_path, inputs, T=steps, probe=probes, measure_cycles=True
    )
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]), err_msg=f"{label}: {key}",
        )
    steady = cycles[plan.output_lag :]
    ceiling = timestep_cycle_ceiling(plan)
    if any(
        isinstance(m, EventWeightMemory)
        for c in plan.cores for ms in c.weight_memory.values() for m in ms
    ):
        # an event engine exits early (`net_seq`): the ceiling is an upper bound
        assert max(steady) <= ceiling, f"{label}: cycles {cycles} > ceiling {ceiling}"
    else:
        assert steady == [ceiling] * len(steady), (
            f"{label}: cycles {cycles} != ceiling {ceiling}"
        )
    return cycles


@pytest.mark.parametrize("name", sorted(SHAPES))
@pytest.mark.parametrize(("lanes", "cores"), [(2, 1), (3, 2), (0, 1)])
def test_laned_shapes_match_the_plan_model(
    name: str, lanes: int, cores: int, tmp_path: Path
) -> None:
    kw = SHAPES[name]
    graph = conv_lane_net(np.random.default_rng(1), **kw)
    plan, probes = lane_plan(graph, lanes=lanes, cores=cores + 2, probe_states=True)
    inputs = _inputs(plan, f"{name}:{lanes}:{cores}", kw.get("source") == "graded")
    check(plan, probes, inputs, tmp_path, f"{name}/P{lanes}/c{cores}")


@pytest.mark.parametrize("source", ["binary", "graded"])
def test_a_flat_bus_input_source(source: str, tmp_path: Path) -> None:
    """The input boundary pinned `parallel`: the source read is the combinational
    shift-register-style select (`src_d`), not a registered bank (`src_early_d`)."""
    graph = conv_lane_net(np.random.default_rng(2), source=source, out_ch=5)
    plan, probes = lane_plan(
        graph, lanes=2, overrides={"input": "parallel"}, probe_states=True
    )
    assert boundary_realization_by_name(plan)["input"] == "parallel"
    check(plan, probes, _inputs(plan, source, source == "graded"), tmp_path, source)


def test_the_pooled_source_is_memory_realized(tmp_path: Path) -> None:
    graph = conv_lane_net(np.random.default_rng(1), **SHAPES["pooled"])
    plan, probes = lane_plan(graph, lanes=0, cores=3, probe_states=True)
    realization = history_realization_by_source(plan)
    sources = {
        m.source for c in plan.cores if core_is_conv_laned(c)
        for ms in c.weight_memory.values() for m in ms
    }
    pooled = [s for s in sources if "pool" in s]
    assert pooled and all(realization[s] == "memory" for s in pooled)
    check(plan, probes, _inputs(plan, "pooled-mem", False), tmp_path, "pooled")


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("name", ["pooled", "spiking", "binary"])
def test_overlap(name: str, overlap: bool, tmp_path: Path) -> None:
    graph = conv_lane_net(np.random.default_rng(3), readout=6, **SHAPES[name])
    plan, probes = lane_plan(
        graph, lanes=2, cores=5, overlap=overlap, probe_states=True
    )
    assert plan.overlap == overlap
    check(plan, probes, _inputs(plan, f"ov:{name}", False), tmp_path, f"ov/{name}")


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("lanes", [2, 0])
def test_a_laned_producer_feeds_event_lists(
    lanes: int, overlap: bool, tmp_path: Path
) -> None:
    """A laned core appends its fired rows slot-major, lane-minor (not ascending);
    the `event-wide` consumer walking those lists must not care."""
    from nircast.targets.verilog.structure import event_list_plan

    graph = conv_lane_net(np.random.default_rng(4), out_ch=5, readout=6)
    plan, probes = lane_plan(
        graph, lanes=lanes, cores=4, overlap=overlap, event_lists=True,
        overrides={"*": "event-wide"}, probe_states=True,
    )
    lists = event_list_plan(plan)
    laned_pops = {c.population for c in plan.cores if core_is_conv_laned(c)}
    assert laned_pops & set(lists.sources), "the laned population produces no list"
    check(plan, probes, _inputs(plan, f"evl:{lanes}", False), tmp_path, "evl")


_G39 = [n for n in FIXTURES if "depthwise" not in n]


@pytest.mark.parametrize("name", _G39)
@pytest.mark.parametrize("lanes", [2, 0])
def test_conv_params_fixtures(name: str, lanes: int, tmp_path: Path) -> None:
    from nircast.targets.verilog.lower import lower

    fn, _counts = FIXTURES[name]
    graph = fn()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = lower(graph, _config(), arch="cores", cores=1, conv_lanes=lanes)
    rng = np.random.default_rng(zlib.crc32(f"conv-params:{name}:1".encode()))
    inputs = {
        b.name: rng.uniform(-1.5, 1.5, size=(15, b.n)) for b in graph.inputs()
    }
    check(plan, (), inputs, tmp_path, f"g39/{name}", steps=15)


@pytest.mark.parametrize("lanes", [2, 0])
def test_scnn(lanes: int, tmp_path: Path) -> None:
    """The corpus `scnn`: conv -> IF -> SumPool -> conv (graded) -> IF -> pool -> FC."""
    from tests.corpus.networks.nir_paper import scnn

    graph = scnn()
    graph.nodes["input"].metadata = {
        "nirx.dtype": "int", "nirx.range": np.array([0, 1]),
    }
    plan, probes = lane_plan(graph, lanes=lanes, cores=5, probe_states=True)
    assert sum(core_is_conv_laned(c) for c in plan.cores) >= 2
    # its 4-class IF readout rarely fires in a short run: the probed conv and FC
    # membranes carry the activity check (every state is compared regardless)
    check(
        plan, probes, _inputs(plan, f"scnn:{lanes}", False, 12), tmp_path, "scnn",
        steps=12, need_output=False,
    )


def test_snntorch_lif_fixture_at_c5(tmp_path: Path) -> None:
    """The snntorch_lif fixture (DVS-shaped, 2 conv layers) at 5 cores, its minimum,
    with `conv_lanes=all` and 3 steps (~97k cycles per step laned, ~1.5M unlaned). The
    conv membranes are probed since the readout cannot spike within 3 steps."""
    import nircast

    path = ROOT / "tests/corpus/real_networks/snntorch_lif/snntorch_lif.nir"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = nircast.compile(
            str(path), target="verilog", domain="fixed", frac_bits=8, max_width=64,
            probes=("1.v", "4.v", "8.v"),
            target_options={"arch": "cores", "cores": "5", "conv_lanes": "all"},
            out_dir=tmp_path / "build",
        ).plan
    assert sum(core_is_conv_laned(c) for c in plan.cores) == 2
    probes = tuple(sorted({f"{c.population}.v" for c in plan.cores}))
    rng = np.random.default_rng(12)
    inputs = {
        b.name: (rng.random((3, b.n)) < 0.2).astype(np.int64)
        for b in plan.boundaries if b.kind == "input"
    }
    check(plan, probes, inputs, tmp_path, "snntorch_lif", steps=3, need_output=False)
