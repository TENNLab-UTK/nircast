"""Conv output-channel lanes (`conv_lanes`): the plan / allocation / cycle model, the
RTL structure, the packed kernel and channel-bias ROM files, and the `resources.py` cost
of every laned core. `conv_lane_net` / `lane_plan` are shared with
`hwsim/test_conv_lanes_verilator.py` and `hwsim/fuzz_conv_lanes.py`."""

from __future__ import annotations

import warnings
from pathlib import Path

import nir
import numpy as np
import pytest

from nircast.diagnostics import NircastError, collect
from nircast.ir.populations import PopulationGraph
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import (
    _conv_kernel_width,
    _ident,
    _render_core_hex_files,
    render_modules,
)
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import ConvWeightMemory, VerilogPlan
from nircast.targets.verilog.rtl_printer import print_module
from nircast.targets.verilog.structure import (
    conv_lane_shape,
    core_cycles,
    core_is_conv_laned,
    core_pipeline_depth,
)
from tests.test_verilog_lower import _config, _conv_lif_graph, _lif_graph
from tests.test_verilog_overlap import normalized
from tests.test_verilog_resources import _assert_matches_rtl

PROFILE = Path("activity.npz")  # presence-only


def _q(a: np.ndarray) -> np.ndarray:
    return np.round(a * 256) / 256


def conv_lane_net(
    rng: np.random.Generator,
    *,
    in_ch: int = 1,
    size: tuple[int, ...] = (6, 6),
    out_ch: int = 4,
    kernel: tuple[int, ...] = (3, 3),
    stride: int = 1,
    padding: int | str = 1,
    dilation: int = 1,
    source: str = "binary",
    readout: int | None = None,
    threshold: float = 0.5,
    bias: bool = True,
) -> nir.NIRGraph:
    """`input -> [pre] -> conv -> LIF -> [flatten -> Linear -> LIF] -> output`, the
    conv being the laned layer. ``size``/``kernel`` of length 1 build a `Conv1d`.
    ``source`` picks what the laned conv reads: ``"binary"`` / ``"graded"`` (the input
    boundary itself, a `{0, 1}` int or a real in `[-2, 2]`), ``"spiking"`` (a LIF behind
    a first 3-wide conv: a 1-bit shift-register history) or ``"pooled"`` (that LIF
    behind a 2x2 `SumPool2d`: a graded, memory-realized history). Weights on the 2^-8
    grid, scaled by the tap count so it fires."""
    conv1d = len(size) == 1

    def conv(cin: int, cout: int, spatial: tuple[int, ...], k: tuple[int, ...], **kw):
        taps = cin * int(np.prod(k))
        weight = _q(rng.normal(0.25, 1.0, (cout, cin, *k)) * 2.0 / np.sqrt(taps))
        b = _q(rng.normal(0, 0.2, cout)) if bias else np.zeros(cout)
        if conv1d:
            return nir.Conv1d(
                input_shape=spatial[0], weight=weight, bias=b,
                stride=kw.get("stride", 1), padding=kw.get("padding", 0),
                dilation=kw.get("dilation", 1), groups=1,
            )
        return nir.Conv2d(
            input_shape=spatial, weight=weight, bias=b, stride=kw.get("stride", 1),
            padding=kw.get("padding", 0), dilation=kw.get("dilation", 1), groups=1,
        )

    def lif(shape: tuple[int, ...], thr: float) -> nir.LIF:
        return nir.LIF(
            tau=np.full(shape, 4.0), r=np.ones(shape), v_leak=np.zeros(shape),
            v_threshold=np.full(shape, thr),
        )

    nodes: dict[str, nir.NIRNode] = {}
    edges: list[tuple[str, str]] = []
    first_ch = in_ch
    node = nir.Input(input_type={"input": np.array([in_ch, *size])})
    node.metadata = (
        {"nirx.dtype": "real", "nirx.range": np.array([-2.0, 2.0])}
        if source == "graded"
        else {"nirx.dtype": "int", "nirx.range": np.array([0, 1])}
    )
    nodes["input"] = node
    prev = "input"
    spatial = tuple(size)
    if source in ("spiking", "pooled"):
        pre_k = (3,) * len(size)
        nodes["pre"] = conv(first_ch, in_ch, spatial, pre_k, padding=1)
        nodes["pre_lif"] = lif((in_ch, *spatial), 0.4)
        edges += [(prev, "pre"), ("pre", "pre_lif")]
        prev = "pre_lif"
        if source == "pooled":
            assert not conv1d
            nodes["pool"] = nir.SumPool2d(
                kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
                padding=np.array([0, 0]),
            )
            edges.append((prev, "pool"))
            prev = "pool"
            spatial = tuple(d // 2 for d in spatial)
    main = conv(in_ch, out_ch, spatial, kernel, stride=stride, padding=padding,
                dilation=dilation)
    nodes["conv"] = main
    out_shape = tuple(int(v) for v in main.output_type["output"])
    nodes["lif"] = lif(out_shape, threshold)
    edges += [(prev, "conv"), ("conv", "lif")]
    last, last_shape = "lif", out_shape
    if readout is not None:
        flat = int(np.prod(out_shape))
        nodes["flatten"] = nir.Flatten(
            input_type={"input": np.array(out_shape)}, start_dim=0, end_dim=-1,
        )
        nodes["fc"] = nir.Linear(
            weight=_q(rng.normal(0.1, 1.0, (readout, flat)) * 3.0 / np.sqrt(flat))
        )
        nodes["out_lif"] = lif((readout,), 0.5)
        edges += [("lif", "flatten"), ("flatten", "fc"), ("fc", "out_lif")]
        last, last_shape = "out_lif", (readout,)
    out = nir.Output(output_type={"output": np.array(last_shape)})
    out.metadata = {"nirx.dtype": "real", "nirx.range": [0.0, 1.0]}
    nodes["output"] = out
    edges.append((last, "output"))
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


def lane_plan(
    graph: nir.NIRGraph | PopulationGraph,
    *,
    lanes: int,
    cores: int = 1,
    overlap: bool = False,
    event_lists: bool = False,
    overrides: dict[str, str] | None = None,
    core_overrides: dict[str, int] | None = None,
    probe_states: bool = False,
    spiking_history: str = "shift-register",
) -> tuple[VerilogPlan, tuple[str, ...]]:
    """`(plan, probes)`: the arch=cores plan with `conv_lanes=lanes` (`0` = all) and,
    with ``probe_states``, every state of every population as a probe (`interp.run`
    names `"<population id>.<state>"`)."""
    population_graph = (
        graph if isinstance(graph, PopulationGraph) else normalized(graph)
    )

    def build(probes: tuple[str, ...]) -> VerilogPlan:
        config = CompileConfig(
            target="verilog", domain="fixed", frac_bits=8, max_width=48,
            probes=probes, strategy_overrides=dict(overrides or {}), profile=PROFILE,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return lower(
                population_graph, config, arch="cores", cores=cores,
                conv_lanes=lanes, overlap=overlap, event_lists=event_lists,
                core_overrides=core_overrides, spiking_history=spiking_history,
            )

    plan = build(())
    if not probe_states:
        return plan, ()
    node_of: dict[str, str] = {}
    for name, (pid, *_rest) in population_graph.identity_map().items():
        node_of.setdefault(pid, name)
    specs, probes = [], []
    for core in {c.population: c for c in plan.cores}.values():
        for name in sorted(core.state_widths):
            specs.append(f"{node_of[core.population]}.{name}")
            probes.append(f"{core.population}.{name}")
    return build(tuple(specs)), tuple(probes)


def _plan(graph, cores: int = 1, lanes: int = 1, overrides=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lower(
            graph, _config(), arch="cores", cores=cores, conv_lanes=lanes,
            core_overrides=overrides,
        )


def _conv_cores(plan):
    return [c for c in plan.cores if c.population.startswith("nir.lif")]


def test_default_is_off_and_changes_nothing() -> None:
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=4)
    plan = _plan(graph)
    assert plan.conv_lanes == 1
    assert all(c.conv_lanes == 1 for c in plan.cores)
    assert not any(core_is_conv_laned(c) for c in plan.cores)


@pytest.mark.parametrize("lanes", [2, 3, 4, 0])
def test_a_conv_population_gets_min_of_lanes_and_channels(lanes: int) -> None:
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=4)
    plan = _plan(graph, lanes=lanes)
    (core,) = _conv_cores(plan)
    want = 4 if lanes == 0 else min(lanes, 4)
    assert core.conv_lanes == want
    shape = conv_lane_shape(core)
    assert shape is not None and shape.lanes == want
    assert shape.channels == 4 and shape.spatial == 16 and shape.kernel == 9
    assert shape.groups == -(-4 // want) and shape.slots == shape.groups * 16
    assert shape.window == max(9 + 4, want)
    assert shape.last == 4 - (shape.groups - 1) * want


def test_the_cycle_closed_form() -> None:
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=5)
    for lanes in (2, 3, 5):
        (core,) = _conv_cores(_plan(graph, lanes=lanes))
        s = conv_lane_shape(core)
        assert s is not None
        assert core_cycles(core) == (
            s.slots * s.window + s.last + core_pipeline_depth(core)
        )
        assert core_cycles(core) < core_cycles(_conv_cores(_plan(graph))[0])


def test_lanes_split_cores_only_along_whole_channels() -> None:
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=4)
    plan = _plan(graph, cores=3, lanes=2, overrides={"nir.lif@L0": 2})
    cores = _conv_cores(plan)
    assert len(cores) == 2
    for core in cores:
        assert core.n % 16 == 0 and core.start % 16 == 0
        assert core.weight_memory["input"][0].kernel_oc_start == core.start // 16
    assert sum(c.n for c in cores) == 64


def test_cores_above_the_lane_cap_are_not_wasted_on_the_conv_population() -> None:
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=4)
    # all lanes cover all 4 channels: one core is enough, however large the budget
    plan = _plan(graph, cores=4, lanes=0)
    assert len(_conv_cores(plan)) == 1


def test_a_non_conv_population_warns_and_stays_generic() -> None:
    graph = _lif_graph()
    with collect() as diagnostics, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = lower(graph, _config(), arch="cores", cores=1, conv_lanes=4)
    assert all(c.conv_lanes == 1 for c in plan.cores)
    assert not [d for d in diagnostics if d.code == "conv-lanes-ineligible"]


def test_lanes_need_the_cores_architecture() -> None:
    with pytest.raises(NircastError) as exc:
        lower(_conv_lif_graph(), _config(), conv_lanes=2)
    assert exc.value.code == "unsupported-option"




def _laned(plan: VerilogPlan) -> list:
    return [c for c in plan.cores if core_is_conv_laned(c)]


#: name -> builder kwargs: every source kind, uneven P, W = P, conv1d, the conv/pool
#: support geometry (stride, dilation, asymmetric padding, non-square input).
SHAPES: dict[str, dict] = {
    "binary": dict(out_ch=5),
    "graded": dict(source="graded", out_ch=4),
    "spiking": dict(source="spiking", in_ch=2, out_ch=6),
    "pooled": dict(source="pooled", in_ch=2, size=(8, 8), out_ch=5),
    "stride2": dict(source="graded", size=(7, 7), out_ch=5, stride=2),
    "dilation2": dict(out_ch=3, size=(6, 6), padding=2, dilation=2),
    "asymmetric": dict(out_ch=4, size=(5, 5), kernel=(2, 2), padding="same"),
    "non_square": dict(source="graded", size=(4, 7), out_ch=3),
    "conv1d": dict(size=(9,), kernel=(3,), out_ch=5),
    "conv1d_spiking": dict(source="spiking", size=(8,), kernel=(3,), out_ch=4,
                          stride=2),
    "wide_1x1": dict(in_ch=2, size=(3, 3), kernel=(1, 1), padding=0, out_ch=16),
    "bias_rom": dict(size=(2, 2), kernel=(1, 1), padding=0, out_ch=72),
}


@pytest.mark.parametrize("name", sorted(SHAPES))
@pytest.mark.parametrize(("lanes", "cores"), [(2, 1), (3, 2), (0, 1)])
def test_laned_resource_estimate_matches_emitted_rtl(
    name: str, lanes: int, cores: int
) -> None:
    """`resources.py` prices every node, register and memory a laned core builds
    (`_conv_lane_core_cost`), for every source kind and geometry."""
    graph = conv_lane_net(np.random.default_rng(1), **SHAPES[name])
    plan, _ = lane_plan(graph, lanes=lanes, cores=cores + 2)
    assert _laned(plan), "no laned core"
    _assert_matches_rtl(plan, (name, lanes, cores))


@pytest.mark.parametrize("overlap", [False, True])
def test_laned_resources_with_overlap_and_event_lists(overlap: bool) -> None:
    graph = conv_lane_net(np.random.default_rng(2), out_ch=4, readout=6)
    plan, _ = lane_plan(
        graph, lanes=2, cores=4, overlap=overlap, event_lists=True,
        overrides={"*": "event-wide"},
    )
    assert _laned(plan)
    _assert_matches_rtl(plan, overlap)


def test_the_kernel_rom_is_packed_oc_interleaved() -> None:
    """Word `g * K + tap` holds lane `l`'s weight in bits `[l * ww +: ww]`, zero for a
    short last group's padded lanes."""
    graph = conv_lane_net(np.random.default_rng(3), out_ch=5)
    plan, _ = lane_plan(graph, lanes=2)
    (core,) = _laned(plan)
    shape = conv_lane_shape(core)
    assert shape is not None and (shape.groups, shape.last) == (3, 1)
    (memory,) = core.weight_memory["input"]
    assert isinstance(memory, ConvWeightMemory)
    files = _render_core_hex_files(plan)
    (name,) = [f for f in files if f.endswith(".kernel")]
    words = [int(line, 16) for line in files[name].split()]
    assert len(words) == shape.groups * shape.kernel
    ww = _conv_kernel_width(memory)
    for g in range(shape.groups):
        for tap in range(shape.kernel):
            for lane in range(shape.lanes):
                oc = g * shape.lanes + lane
                field = (words[g * shape.kernel + tap] >> (lane * ww)) & ((1 << ww) - 1)
                want = (
                    int(memory.kernel[oc * shape.kernel + tap]) & ((1 << ww) - 1)
                    if oc < shape.channels else 0
                )
                assert field == want


def test_more_than_64_channels_put_the_bias_in_a_rom() -> None:
    graph = conv_lane_net(np.random.default_rng(4), **SHAPES["bias_rom"])
    plan, _ = lane_plan(graph, lanes=8)
    (core,) = _laned(plan)
    files = _render_core_hex_files(plan)
    bias_roms = [f for f in files if "_row_" in f and "bias" in f]
    assert len(bias_roms) == 1
    assert len(files[bias_roms[0]].split()) == 72  # one word per CHANNEL, not per row
    module = render_modules(plan)[f"net_core_{_ident(core.id)}"]
    assert any(i.name.endswith("bias_input_0") for i in module.instances)


def test_lanes_off_and_lanes_one_render_identical_rtl() -> None:
    """`conv_lanes=1` is the generic path: same modules, byte for byte."""
    graph = _conv_lif_graph(in_shape=(1, 4, 4), out_channels=4)
    off = _plan(graph)
    one = _plan(graph, lanes=1)
    a, b = render_modules(off), render_modules(one)
    assert a.keys() == b.keys()
    assert all(print_module(a[k]) == print_module(b[k]) for k in a)


def test_a_laned_core_builds_no_generic_accumulator() -> None:
    plan = _plan(_conv_lif_graph(in_shape=(1, 4, 4), out_channels=4), lanes=2)
    (core,) = _conv_cores(plan)
    module = next(
        m for k, m in render_modules(plan).items() if k.endswith("core0")
    )
    regs = {r.name for r in module.regs}
    assert "block_acc" not in regs and not any(r.startswith("port_total") for r in regs)
    assert {"lane0_acc", "lane1_acc", "lane0_hold", "lane1_hold", "feed_left"} <= regs
    kernel = next(i for i in module.instances if i.name.endswith("_k"))
    params = {p.name: p.value for p in kernel.parameters}
    shape = conv_lane_shape(core)
    assert shape is not None
    assert params["DEPTH"] == shape.groups * shape.kernel
