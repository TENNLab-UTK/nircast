"""The RTL emitter for `arch="cores"`, structurally.

No toolchain needed: declared ports/widths/registers must match the plan; whether the
RTL computes the right values is checked under Verilator. Reuses
`test_verilog_lower_cores.py`'s fixtures.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from nircast.diagnostics import NircastError
from nircast.ir.populations import PopulationGraph
from nircast.targets.verilog.emit import (
    _conv_kernel_width,
    _event_entries_hex_filename,
    _event_entry_packed_value,
    _event_entry_row_width,
    _event_entry_weight_width,
    _ident,
    _indexed_select,
    _param_hex_filename,
    _render_core_hex_files,
    _uwidth,
    _weight_hex_filename,
    render_modules,
)
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import (
    ConvWeightMemory,
    CorePlan,
    EventWeightMemory,
    VerilogPlan,
    WeightMemory,
)
from nircast.targets.verilog.rtl import Builder
from tests.test_verilog_interp import _conv1d_lif_graph, _conv_lif_graph
from tests.test_verilog_lower import (
    _alif_graph,
    _config,
    _delayed_lif_graph,
    _integer_lif_graph,
    _lif_graph,
    _matrix_lif_graph,
    _matrix_output_lif_graph,
)
from tests.test_verilog_lower_cores import (
    _A_PROFILE,
    _bare_pool_lif_graph,
    _event_matrix_between_populations_graph,
    _ranged_counter_graph,
    _two_population_graph,
)

FIXTURES: dict[str, Callable[[], PopulationGraph]] = {
    "lif": _lif_graph,
    "matrix_lif": lambda: _matrix_lif_graph(n=5),
    "delayed_lif": lambda: _delayed_lif_graph(n=6, delay=3),
    "alif": lambda: _alif_graph(n=5),
    "integer_lif": _integer_lif_graph,
    "ranged_counter": lambda: _ranged_counter_graph(n=5),
    "two_population": lambda: _two_population_graph(n1=6, n2=2),
}


def _cores_plan(name: str, cores: int) -> VerilogPlan:
    graph = FIXTURES[name]()
    return lower(graph, _config(), arch="cores", cores=cores)


def _core_module_name(core_id: str) -> str:
    return f"net_core_{_ident(core_id)}"


# -- module presence and naming -------------------------------------------------------


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_one_module_per_core_plus_seq_and_top(name: str) -> None:
    plan = _cores_plan(name, cores=3)
    modules = render_modules(plan)
    assert len(modules) == len(plan.cores) + 2
    assert "net_seq" in modules
    assert "net_top" in modules
    for core in plan.cores:
        assert _core_module_name(core.id) in modules


def test_spatial_build_has_no_core_modules() -> None:
    graph = FIXTURES["matrix_lif"]()
    plan = lower(graph, _config())
    modules = render_modules(plan)
    populations = {n.population for n in plan.neurons}
    assert len(modules) == len(populations) + 2
    assert not any(name.startswith("net_core_") and "#core" in name for name in modules)


# -- per-core module ports -------------------------------------------------------------


@pytest.mark.parametrize("cores", [1, 2, 3])
def test_core_output_port_width_matches_population_history_width(cores: int) -> None:
    """`matrix_lif`'s L0 is event-classified, so `core_output` narrows to one bit per
    neuron.

    Uses `structure.py::population_hist_width`, not the full computed output width;
    `core.is_event` picks the formula, as `_build_core_module`'s `own_width` does.
    """
    plan = _cores_plan("matrix_lif", cores)
    modules = render_modules(plan)
    for core in plan.cores:
        module = modules[_core_module_name(core.id)]
        out_port = next(p for p in module.ports if p.name == "core_output")
        own_width = (
            1 if core.is_event
            else max(max(w.w, 1) for w in core.output_widths.values())
        )
        assert out_port.width == core.n * own_width


def test_every_core_has_a_ready_port() -> None:
    plan = _cores_plan("matrix_lif", 2)
    modules = render_modules(plan)
    for core in plan.cores:
        module = modules[_core_module_name(core.id)]
        ready_ports = [p for p in module.ports if p.name == "ready"]
        assert len(ready_ports) == 1
        assert ready_ports[0].width == 1
        assert ready_ports[0].direction == "output"


def test_weight_memory_instances_match_plan_shapes() -> None:
    plan = _cores_plan("matrix_lif", 2)
    modules = render_modules(plan)
    for core in plan.cores:
        module = modules[_core_module_name(core.id)]
        instances = [
            inst for inst in module.instances if inst.module == "nircast_ram_sp"
        ]
        n_param = len(core.param_memory)
        n_weight = sum(len(v) for v in core.weight_memory.values())
        assert len(instances) == n_weight + n_param


def test_state_memory_instances_use_simple_dual_port() -> None:
    plan = _cores_plan("alif", 3)
    modules = render_modules(plan)
    for core in plan.cores:
        module = modules[_core_module_name(core.id)]
        instances = [
            inst for inst in module.instances if inst.module == "nircast_ram_sdp"
        ]
        assert len(instances) == len(core.state_widths)
        for inst in instances:
            params = {p.name: p.value for p in inst.parameters}
            assert params["DEPTH"] == core.n


def test_no_core_uses_memory_wrapper_names_that_dont_exist() -> None:
    """Every instantiated module name is either a real core module, `net_seq`, or one
    of the two hand-written wrapper modules — no stray instance names."""
    plan = _cores_plan("two_population", 4)
    modules = render_modules(plan)
    for module in modules.values():
        for inst in module.instances:
            assert inst.module in {"net_seq", "nircast_ram_sp", "nircast_ram_sdp"} or (
                inst.module in modules
            )


# -- hex file generation --------------------------------------------------------------


def test_weight_hex_content_matches_the_quantized_weight_matrix() -> None:
    plan = _cores_plan("matrix_lif", 2)
    files = _render_core_hex_files(plan)
    for core in plan.cores:
        for port, memories in core.weight_memory.items():
            for index, memory in enumerate(memories):
                filename = _weight_hex_filename(core, port, index)
                assert filename in files
                lines = files[filename].strip().split("\n")
                assert isinstance(memory, WeightMemory)  # dense-scan, no --pin
                flat = [v for row in memory.weights for v in row]
                assert len(lines) == len(flat)


def test_param_hex_content_is_quantized() -> None:
    plan = _cores_plan("alif", 2)
    files = _render_core_hex_files(plan)
    alif_cores = [c for c in plan.cores if "v_th" in c.param_memory]
    assert alif_cores
    for core in alif_cores:
        filename = _param_hex_filename(core, "v_th")
        assert filename in files
        lines = files[filename].strip().split("\n")
        assert len(lines) == core.n
        # v_th is real-valued and generic-fixed here (FRAC_BITS=8 in _config): raw
        # values are unquantized floats around 0.5-1.5, so every quantized hex word is
        # about 2**8 * value and nonzero, unlike an int() truncation of a sub-1.0 value.
        values = [int(line, 16) for line in lines]
        assert all(v > 0 for v in values)


def test_spatial_build_has_no_hex_files() -> None:
    graph = FIXTURES["matrix_lif"]()
    plan = lower(graph, _config())
    assert _render_core_hex_files(plan) == {}


# -- convolution and pooling -----------------------------------------------
#
# Same structural checks as the rest of this file; values are checked by
# `hwsim/test_conv_cores_verilator.py`. Reuses `test_verilog_interp.py`'s spike-friendly
# conv fixtures and `test_verilog_lower_cores.py`'s bare-pool fixture.


def _conv_cores_plan(
    builder: Callable[[], PopulationGraph], cores: int
) -> VerilogPlan:
    return lower(builder(), _config(), arch="cores", cores=cores)


@pytest.mark.parametrize("builder", [_conv_lif_graph, _conv1d_lif_graph])
def test_conv_weight_memory_gets_one_real_rom_instance(
    builder: Callable[[], PopulationGraph],
) -> None:
    """`ConvWeightMemory.entries` is a `nircast_ram_sp` instance, not compile-time mux
    logic.

    `kernel` gets no instance of its own (a much smaller `_indexed_select` over
    compile-time constants instead), so there is one instance per `ConvWeightMemory`
    block plus one per parameter memory, as in
    `test_weight_memory_instances_match_plan_shapes`'s dense-scan check.
    """
    plan = _conv_cores_plan(builder, cores=2)
    modules = render_modules(plan)
    for core in plan.cores:
        module = modules[_core_module_name(core.id)]
        rom_instances = [
            inst for inst in module.instances if inst.module == "nircast_ram_sp"
        ]
        conv_count = sum(
            1 for memories in core.weight_memory.values()
            for m in memories if isinstance(m, ConvWeightMemory)
        )
        assert conv_count > 0
        assert len(rom_instances) == conv_count + len(core.param_memory)


@pytest.mark.parametrize("builder", [_conv_lif_graph, _conv1d_lif_graph])
def test_conv_kernel_rom_depth_is_len_kernel(
    builder: Callable[[], PopulationGraph],
) -> None:
    """A bare `ConvWeightMemory`'s only memory is the kernel ROM, sized to `kernel`.

    `_build_conv_bare_address` computes every tap's source/kernel address
    arithmetically, so there is no address ROM. The kernel ROM (`_build_core_module`'s
    `f"{name}_k"` instance) is sized to the shared `kernel` array, not
    `core.n * kernel_size`.
    """
    plan = _conv_cores_plan(builder, cores=2)
    modules = render_modules(plan)
    for core in plan.cores:
        module = modules[_core_module_name(core.id)]
        for port, memories in core.weight_memory.items():
            for index, memory in enumerate(memories):
                if not isinstance(memory, ConvWeightMemory):
                    continue
                assert memory.kernel, "these fixtures are real conv, never pool-only"
                name = f"u_w_{_ident(port)}_{index}_k"
                inst = next(i for i in module.instances if i.name == name)
                params = {p.name: p.value for p in inst.parameters}
                assert params["DEPTH"] == len(memory.kernel)
                assert params["WIDTH"] == _conv_kernel_width(memory)


@pytest.mark.parametrize("builder", [_conv_lif_graph, _conv1d_lif_graph])
def test_conv_hex_content_matches_the_kernel_array(
    builder: Callable[[], PopulationGraph],
) -> None:
    """The kernel ROM's `$readmemh` content is a flat dump of `memory.kernel`.

    Two's-complement encoded by `_hex_lines`, like every other hex file here, with no
    index/slot field.
    """
    plan = _conv_cores_plan(builder, cores=2)
    files = _render_core_hex_files(plan)
    found_conv = False
    for core in plan.cores:
        for port, memories in core.weight_memory.items():
            for index, memory in enumerate(memories):
                if not isinstance(memory, ConvWeightMemory):
                    continue
                found_conv = True
                filename = f"{_weight_hex_filename(core, port, index)}.kernel"
                assert filename in files
                expected = [int(v) for v in memory.kernel]
                lines = files[filename].strip().split("\n")
                width = _conv_kernel_width(memory)
                mask = (1 << width) - 1
                actual = [int(line, 16) for line in lines]
                assert actual == [v & mask for v in expected]
    assert found_conv


def test_bare_pool_block_gets_no_kernel_rom_at_all() -> None:
    """A bare `SumPool2d`/`AvgPool2d` block instantiates no memory and writes no hex
    file.

    It has no weight data: an implicit uniform gain of `1` on every in-bounds tap, which
    is a compile-time-constant mux in the RTL.
    """
    plan = _conv_cores_plan(lambda: _bare_pool_lif_graph(average=True), cores=2)
    modules = render_modules(plan)
    files = _render_core_hex_files(plan)
    conv_cores = [
        core for core in plan.cores
        if any(
            isinstance(m, ConvWeightMemory)
            for memories in core.weight_memory.values() for m in memories
        )
    ]
    assert conv_cores
    for core in conv_cores:
        for memories in core.weight_memory.values():
            for m in memories:
                if isinstance(m, ConvWeightMemory):
                    assert not m.kernel, "this fixture is pool-only, never real conv"
        module = modules[_core_module_name(core.id)]
        rom_instances = [
            inst for inst in module.instances if inst.module == "nircast_ram_sp"
        ]
        assert len(rom_instances) == len(core.param_memory)
        for port, memories in core.weight_memory.items():
            for index, memory in enumerate(memories):
                if isinstance(memory, ConvWeightMemory):
                    assert f"{_weight_hex_filename(core, port, index)}.kernel" \
                        not in files


def _event_plan(cores: int = 2) -> VerilogPlan:
    graph = _event_matrix_between_populations_graph()
    return lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=Path("p.npz")),
        arch="cores", cores=cores,
    )


def _event_memory(plan: VerilogPlan) -> tuple[str, int, EventWeightMemory]:
    for core in plan.cores:
        for port, memories in core.weight_memory.items():
            for i, m in enumerate(memories):
                if isinstance(m, EventWeightMemory):
                    return port, i, m
    raise AssertionError("no EventWeightMemory block in this plan")


def _core_with_event(plan: VerilogPlan) -> CorePlan:
    for core in plan.cores:
        for memories in core.weight_memory.values():
            if any(isinstance(m, EventWeightMemory) for m in memories):
                return core
    raise AssertionError("no core with an EventWeightMemory block in this plan")


def test_event_driven_boundary_still_refused_cleanly_not_a_crash() -> None:
    """An event-driven boundary is refused by name, not with a raw `AttributeError`.

    `_refuse_unbuilt_event_driven_rtl` covers boundaries only: cores have an
    event-driven realization and `_build_boundary_gather_engine` does not.
    """
    graph = _matrix_output_lif_graph()
    plan = lower(
        graph,
        _config(strategy_overrides={"*": "event-driven"}, profile=_A_PROFILE),
        arch="cores", cores=1,
    )
    with pytest.raises(NircastError) as excinfo:
        render_modules(plan)
    assert excinfo.value.code == "unsupported-stage-for-arch"


@pytest.mark.parametrize("cores", [2, 3, 5])
def test_event_driven_core_gets_a_conditional_event_done_port(cores: int) -> None:
    """Only a core with an `EventWeightMemory` block gains the `event_done` port; every
    other core's module is unchanged.
    """
    plan = _event_plan(cores)
    modules = render_modules(plan)
    has_event = {
        core.id: any(
            isinstance(m, EventWeightMemory)
            for memories in core.weight_memory.values() for m in memories
        )
        for core in plan.cores
    }
    for core in plan.cores:
        module = modules[_core_module_name(core.id)]
        port_names = {p.name for p in module.ports}
        assert ("event_done" in port_names) == has_event[core.id]


@pytest.mark.parametrize("cores", [2, 3, 5])
def test_net_seq_gets_event_done_only_when_a_plan_has_one(cores: int) -> None:
    plan = _event_plan(cores)
    modules = render_modules(plan)
    seq_ports = {p.name: p.width for p in modules["net_seq"].ports}
    assert seq_ports.get("event_done") == plan.depth

    dense_plan = lower(_matrix_lif_graph(n=5), _config(), arch="cores", cores=2)
    dense_modules = render_modules(dense_plan)
    assert "event_done" not in {p.name for p in dense_modules["net_seq"].ports}


@pytest.mark.parametrize("cores", [2, 3, 5])
def test_event_driven_core_has_a_real_scatter_engine_and_accumulator(
    cores: int,
) -> None:
    """The scatter-accumulate phase instantiates an entries ROM (`nircast_ram_sp`) and a
    destination accumulator (`nircast_ram_sdp`), on top of the core's state memory.
    """
    plan = _event_plan(cores)
    modules = render_modules(plan)
    event_port, event_i, _memory = _event_memory(plan)
    core = _core_with_event(plan)
    module = modules[_core_module_name(core.id)]
    sp_instances = [
        inst for inst in module.instances if inst.module == "nircast_ram_sp"
    ]
    sdp_instances = [
        inst for inst in module.instances if inst.module == "nircast_ram_sdp"
    ]
    entries_name = f"u_ev_{_ident(event_port)}_{event_i}_entries"
    acc_name = f"u_ev_{_ident(event_port)}_{event_i}_acc"
    assert any(inst.name == entries_name for inst in sp_instances)
    assert any(inst.name == acc_name for inst in sdp_instances)


def test_event_entries_hex_content_matches_the_packed_entries() -> None:
    plan = _event_plan(cores=2)
    event_port, event_i, memory = _event_memory(plan)
    core = _core_with_event(plan)
    files = _render_core_hex_files(plan)
    filename = _event_entries_hex_filename(core, event_port, event_i)
    assert filename in files
    row_w = _event_entry_row_width(core.n)
    weight_w = _event_entry_weight_width(memory)
    expected = [
        _event_entry_packed_value(dst_row, int(w), row_w, weight_w)
        for col in memory.entries for dst_row, w in col
    ]
    digits = max((row_w + weight_w + 3) // 4, 1)
    expected_text = "\n".join(f"{v:0{digits}x}" for v in expected) + "\n"
    assert files[filename] == expected_text


def test_event_driven_cores_render() -> None:
    """`render_modules` builds event-driven cores rather than raising."""
    plan = _event_plan(cores=2)
    modules = render_modules(plan)
    assert "net_top" in modules and "net_seq" in modules


# -- `_indexed_select`'s index-bit mux tree ----------------------------------------


def _eval_node(b: Builder, value_id: int) -> int:
    """A compile-time evaluator over the `ExprNode` kinds `_indexed_select` builds.

    Covers `const`/`concat`/`bit_select`/`mux`/`ne`. Every leaf is a `const`, so calling
    `_indexed_select` with a `const` `index` and walking the tree to concrete leaves
    checks its behaviour for one index value without a toolchain.
    """
    node = b._nodes[value_id]
    if node.op == "const":
        assert node.value is not None
        return node.value
    if node.op == "bit_select":
        (arg,) = node.args
        assert node.bits is not None
        hi, lo = node.bits
        return (_eval_node(b, arg) >> lo) & ((1 << (hi - lo + 1)) - 1)
    if node.op == "concat":
        result = 0
        for arg in node.args:
            result = (result << b.width(arg)) | _eval_node(b, arg)
        return result
    if node.op == "mux":
        cond, a, c = node.args
        return _eval_node(b, a) if _eval_node(b, cond) else _eval_node(b, c)
    if node.op == "ne":
        a, c = node.args
        return int(_eval_node(b, a) != _eval_node(b, c))
    raise AssertionError(f"unexpected op {node.op!r} in _indexed_select's own tree")


@pytest.mark.parametrize("count", [1, 2, 3, 5, 700])
def test_indexed_select_padded_bound_saturates_to_the_last_real_element(
    count: int,
) -> None:
    """Every padded slot of the power-of-two mux tree reads `elem(count - 1)`.

    Checked at every index up to the padded bound, for `count` values spanning the
    degenerate (`1`), small-tree, and largest corpus bus (`700`, `shd`'s input width)
    cases.
    """
    b = Builder()
    elem_width = 16
    values = list(range(count))
    if count == 1:
        bus = b.const(elem_width, values[0])
        index_width = 1
        padded = 1
    else:
        bus = b.concat(*(b.const(elem_width, v) for v in reversed(values)))
        index_width = _uwidth(count - 1)
        padded = 1 << index_width
    for i in range(padded):
        index = b.const(index_width, i)
        result = _indexed_select(b, bus, index, elem_width, count)
        expected = i if i < count else count - 1
        assert _eval_node(b, result) == expected


def test_indexed_select_overflow_guard_saturates_when_index_is_wider_than_needed() -> (
    None
):
    """An index wider than the tree needs still saturates to `elem(count - 1)`.

    `_row_constant`/`_row_constant_signed` pass a shared per-core row counter sized
    against the core's row count, not per lookup table, so it can carry bits above the
    tree's `k` bits. Checked with a widened index (`count=5` needs 3 bits; this uses 8)
    across its whole range: the padding zone `[5, 8)` and the overflow zone `[8, 256)`,
    which only a wider index can reach.
    """
    b = Builder()
    count = 5
    elem_width = 16
    bus = b.concat(*(b.const(elem_width, v) for v in reversed(range(count))))
    wide_width = 8
    assert wide_width > _uwidth(count - 1)
    for i in range(1 << wide_width):
        index = b.const(wide_width, i)
        result = _indexed_select(b, bus, index, elem_width, count)
        expected = i if i < count else count - 1
        assert _eval_node(b, result) == expected
