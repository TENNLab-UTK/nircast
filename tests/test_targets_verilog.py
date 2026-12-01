"""`VerilogTarget`: registration, the declared option schema, and an end-to-end
`nircast.compile(target="verilog", ...)` round trip through the `Target` protocol.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nircast.compiler import compile as compile_network
from nircast.diagnostics import NircastError
from nircast.targets.base import resolve_options
from nircast.targets.verilog import VerilogTarget
from tests.test_verilog_interp import _matrix_lif_graph


def test_verilog_target_satisfies_the_target_protocol() -> None:
    from nircast.targets.base import Target

    assert isinstance(VerilogTarget(), Target)


def test_verilog_declares_arch_and_cores() -> None:
    """`cores` is declared; `device_profile`/`boundary_style` are not."""
    target = VerilogTarget()
    assert [option.name for option in target.options] == [
        "arch", "cores", "overlap", "event_lists",
        "event_columns", "event_pipeline", "input_word", "conv_lanes",
        "spiking_history", "fire_first_prepass",
    ]
    (
        arch, cores, overlap, event_lists, event_columns,
        event_pipeline, input_word, conv_lanes, spiking_history, fire_first_prepass,
    ) = target.options
    # Opt-in, off by default.
    assert overlap.choices == ("off", "on") and overlap.default == "off"
    # Opt-in, off by default.
    assert event_lists.choices == ("off", "on") and event_lists.default == "off"
    assert event_columns.choices == ("1", "2") and event_columns.default == "1"
    assert event_pipeline.choices == ("off", "on", "deep") and event_pipeline.default == "off"
    assert input_word.choices == () and input_word.default == "0"
    assert conv_lanes.default == "1"
    assert spiking_history.choices == ("shift-register", "memory", "auto")
    assert spiking_history.default == "shift-register"
    assert fire_first_prepass.choices == ("always", "undelayed")
    assert fire_first_prepass.default == "always"
    assert arch.choices == ("spatial", "cores")
    assert arch.default == "spatial"
    assert arch.repeatable is False
    # Free-form (`Option.choices == ()`) and repeatable; see `targets/verilog/
    # __init__.py` for the combined grammar.
    assert cores.choices == ()
    assert cores.default == ""
    assert cores.repeatable is True


def test_resolve_options_defaults_and_validates() -> None:
    target = VerilogTarget()
    assert resolve_options(target, {}) == {
        "arch": "spatial", "cores": "",
        "overlap": "off", "event_lists": "off", "event_columns": "1",
        "event_pipeline": "off", "input_word": "0", "conv_lanes": "1",
        "spiking_history": "shift-register", "fire_first_prepass": "always",
    }
    assert resolve_options(target, {"arch": "spatial"}) == {
        "arch": "spatial", "cores": "",
        "overlap": "off", "event_lists": "off", "event_columns": "1",
        "event_pipeline": "off", "input_word": "0", "conv_lanes": "1",
        "spiking_history": "shift-register", "fire_first_prepass": "always",
    }
    # `cores` is free-form: any string is accepted without a membership check; parsing
    # is `_parse_cores`'s job inside `VerilogTarget.lower()`.
    assert resolve_options(target, {"cores": "not an int"}) == {
        "arch": "spatial", "cores": "not an int",
        "overlap": "off", "event_lists": "off", "event_columns": "1",
        "event_pipeline": "off", "input_word": "0", "conv_lanes": "1",
        "spiking_history": "shift-register", "fire_first_prepass": "always",
    }

    with pytest.raises(NircastError) as unknown:
        resolve_options(target, {"device_profile": "generic"})
    assert unknown.value.code == "unsupported-option"

    with pytest.raises(NircastError) as bad_choice:
        resolve_options(target, {"arch": "bespoke"})
    assert bad_choice.value.code == "unsupported-option"


def test_calibrate_refuses_by_name() -> None:
    with pytest.raises(NotImplementedError):
        VerilogTarget().calibrate()


def test_cost_model_is_none() -> None:
    """There are no alternative candidates yet for a cost model to rank."""
    assert VerilogTarget().cost_model is None


def test_runner_is_wired_up() -> None:
    """`VerilogRunner` itself is covered in `tests/test_verilog_runner.py`."""
    assert VerilogTarget().runner is not None


def test_compile_through_the_registry_writes_a_verilog_build(tmp_path: Path) -> None:
    """`nircast.compile(target="verilog", ...)` reaches `VerilogTarget.lower`/`.emit`
    through `get_target()`."""
    graph = _matrix_lif_graph()
    out = tmp_path / "build"
    network = compile_network(
        graph,
        target="verilog",
        domain="fixed",
        frac_bits=8,
        max_width=32,
        out_dir=out,
    )
    assert network.artifact_path == out / "net_top.v"
    assert (out / "net_top.v").exists()
    assert (out / "net_tb.v").exists()
    assert (out / "net.plan.json").exists()

    obj = json.loads((out / "net.plan.json").read_text())
    assert obj["target"] == "verilog"
    assert obj["config"]["target_options"] == {
        "arch": "spatial", "cores": "",
        "overlap": "off", "event_lists": "off", "event_columns": "1",
        "event_pipeline": "off", "input_word": "0", "conv_lanes": "1",
        "spiking_history": "shift-register", "fire_first_prepass": "always",
    }
    resources = obj["resources"]
    assert resources["register_bits"] > 0
    assert resources["cycles_per_timestep"] == network.plan.depth
    assert resources["memory_bits"] == 0
    assert resources["memory_instances"] == 0
    assert resources["toggle_estimate"] is None


def test_compile_refuses_an_unknown_verilog_option(tmp_path: Path) -> None:
    graph = _matrix_lif_graph()
    with pytest.raises(NircastError) as caught:
        compile_network(
            graph,
            target="verilog",
            domain="fixed",
            out_dir=tmp_path / "build",
            target_options={"device_profile": "generic"},
        )
    assert caught.value.code == "unsupported-option"


def test_compile_through_the_registry_reaches_core_mode(tmp_path: Path) -> None:
    """`cores` reaches `lower()` through the `Target` protocol/CLI path."""
    graph = _matrix_lif_graph()
    out = tmp_path / "build"
    network = compile_network(
        graph,
        target="verilog",
        domain="fixed",
        frac_bits=8,
        max_width=32,
        out_dir=out,
        target_options={"arch": "cores", "cores": "2"},
    )
    obj = json.loads((out / "net.plan.json").read_text())
    assert obj["config"]["target_options"] == {
        "arch": "cores", "cores": "2",
        "overlap": "off", "event_lists": "off", "event_columns": "1",
        "event_pipeline": "off", "input_word": "0", "conv_lanes": "1",
        "spiking_history": "shift-register", "fire_first_prepass": "always",
    }
    assert obj["resources"]["register_bits"] > 0
    assert obj["resources"]["memory_instances"] > 0
    assert network.plan.cores


def test_compile_arch_cores_needs_a_cores_value(tmp_path: Path) -> None:
    graph = _matrix_lif_graph()
    with pytest.raises(NircastError) as caught:
        compile_network(
            graph,
            target="verilog",
            domain="fixed",
            out_dir=tmp_path / "build",
            target_options={"arch": "cores"},
        )
    assert caught.value.code == "unsupported-option"


def test_compile_per_population_cores_override_reaches_lower(tmp_path: Path) -> None:
    graph = _matrix_lif_graph()
    (population_id,) = [p.id for p in graph.populations]
    out = tmp_path / "build"
    network = compile_network(
        graph,
        target="verilog",
        domain="fixed",
        out_dir=out,
        target_options={"arch": "cores", "cores": f"3,{population_id}=2"},
    )
    assert {core.population for core in network.plan.cores} == {population_id}
    # The override sets the core count for this population (2), not its neuron count:
    # `_matrix_lif_graph`'s 3 neurons split across those 2 cores, so `core.n` sums to 3.
    assert len(network.plan.cores) == 2
    assert sum(core.n for core in network.plan.cores) == 3


def test_compile_unknown_cores_override_population_is_refused(tmp_path: Path) -> None:
    graph = _matrix_lif_graph()
    with pytest.raises(NircastError) as caught:
        compile_network(
            graph,
            target="verilog",
            domain="fixed",
            out_dir=tmp_path / "build",
            target_options={"arch": "cores", "cores": "2,nope=1"},
        )
    assert caught.value.code == "unsupported-option"
    assert "nope" in str(caught.value)


def test_compile_malformed_cores_value_is_refused(tmp_path: Path) -> None:
    graph = _matrix_lif_graph()
    with pytest.raises(NircastError) as caught:
        compile_network(
            graph,
            target="verilog",
            domain="fixed",
            out_dir=tmp_path / "build",
            target_options={"arch": "cores", "cores": "not-a-number"},
        )
    assert caught.value.code == "unsupported-option"
