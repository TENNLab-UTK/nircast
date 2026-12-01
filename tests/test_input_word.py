"""Double-buffered word input (`input_word=W`, arch='cores').

Structural and cost-model checks, no simulator: the option round-trips into the plan and
`net.plan.json`; off, the flat `in_<boundary>` pin is unchanged; on, every "parallel"
input boundary has a W-bit word write port (`in_wr_` / `in_waddr_` /
`in_wdata_<boundary>`), ceil(bits / W) shadow words and one live register, while a
"memory" input boundary keeps its element write port; `resources.py` matches the RTL.
RTL == plan checks are in `hwsim/test_input_word_verilator.py`.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

import nircast
from nircast.diagnostics import NircastError
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import input_word_count, render_modules
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import VerilogPlan
from tests.test_verilog_event_lists import EXACT_CASES, STRATEGIES, lists_plan
from tests.test_verilog_overlap import PROFILE, chain_graph, normalized
from tests.test_verilog_resources import _assert_matches_rtl


def _plan(graph, strategy="event-wide", cores=3, *, word=8, lists=True, overlap=False):
    population_graph = normalized(graph)
    overrides = {"*": strategy} if isinstance(strategy, str) else dict(strategy)
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=8, max_width=48,
        strategy_overrides=overrides, profile=PROFILE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lower(
            population_graph, config, arch="cores", cores=cores, overlap=overlap,
            event_lists=lists, input_word=word,
        )


def _top_ports(plan: VerilogPlan) -> dict[str, int]:
    return {p.name: p.width for p in render_modules(plan)["net_top"].ports}


def test_option_round_trips_through_compile_and_the_plan_json(tmp_path: Path) -> None:
    graph = chain_graph(["lif", "lif"], recurrence={0: 1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = nircast.compile(
            graph, target="verilog", domain="fixed", frac_bits=8, max_width=48,
            strategy_overrides={"*": "event-wide"}, profile=PROFILE,
            target_options={"arch": "cores", "cores": "3", "input_word": "8"},
            out_dir=tmp_path,
        )
    plan = artifact.plan
    assert plan.input_word == 8
    on_disk = json.loads((tmp_path / "net.plan.json").read_text())
    assert on_disk["input_word"] == 8 and on_disk["schema"] == 1
    text = (tmp_path / "net_top.v").read_text()
    assert "in_wr_input" in text and "in_live_input" in text
    assert "in_wr_input" in (tmp_path / "net_tb.v").read_text()


def test_default_is_the_flat_pin() -> None:
    plan = _plan(chain_graph(["lif", "lif"]), word=0)
    ports = _top_ports(plan)
    assert plan.input_word == 0
    assert ports["in_input"] == 12
    assert not any(
        name.startswith(("in_wr_", "in_waddr_", "in_wdata_")) for name in ports
    )


@pytest.mark.parametrize("word", [1, 5, 8, 12, 64])
def test_word_port_shape(word: int) -> None:
    plan = _plan(chain_graph(["lif", "lif"]), word=word)
    ports = _top_ports(plan)
    words = input_word_count(12, word)
    assert "in_input" not in ports
    assert ports["in_wr_input"] == 1 and ports["in_wdata_input"] == word
    assert ports["in_waddr_input"] == max(1, (words - 1).bit_length())
    regs = {r.name: r.width for r in render_modules(plan)["net_top"].regs}
    assert regs["in_live_input"] == 12
    shadows = [regs[f"in_sh{k}_input"] for k in range(words)]
    assert sum(shadows) == 12 and f"in_sh{words}_input" not in regs


def test_refusals_and_the_unused_warning() -> None:
    config = CompileConfig(target="verilog", domain="fixed", frac_bits=8, max_width=48)
    with pytest.raises(NircastError) as spatial:
        lower(normalized(chain_graph(["lif"])), config, input_word=8)
    assert spatial.value.code == "input-word-needs-cores"
    with pytest.raises(NircastError) as negative:
        lower(
            normalized(chain_graph(["lif"])), config, arch="cores", cores=1,
            input_word=-1,
        )
    assert negative.value.code == "unsupported-option"
    # A dense build's input is "memory": it keeps its element port, the option warns.
    with pytest.warns(Warning, match="input-word-unused"):
        plan = lower(
            normalized(chain_graph(["lif", "lif"])), config, arch="cores", cores=2,
            input_word=8,
        )
    ports = _top_ports(plan)
    assert "in_we_input" in ports and "in_wr_input" not in ports


def test_a_pinned_parallel_dense_input_takes_the_word_port_too() -> None:
    plan = _plan(
        chain_graph(["lif", "lif"]), {"*": "dense-scan", "input": "parallel"},
        lists=False, word=5,
    )
    assert "in_wr_input" in _top_ports(plan)
    _assert_matches_rtl(plan, "dense parallel")


@pytest.mark.parametrize("name", sorted(EXACT_CASES))
@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
@pytest.mark.parametrize("word", [1, 7, 64])
@pytest.mark.parametrize("overlap", [False, True])
def test_resource_estimate_matches_emitted_rtl_with_the_word_port(
    name: str, strategy: str, word: int, overlap: bool,
) -> None:
    kinds, kw = EXACT_CASES[name]
    try:
        plan = lists_plan(
            chain_graph(kinds, **kw), STRATEGIES[strategy], len(kinds) + 1,
            overlap=overlap, input_word=word,
        )
    except NircastError as exc:  # a shape overlap cannot schedule
        assert overlap and exc.code == "overlap-cross-level-recurrence"
        return
    assert "in_wr_input" in _top_ports(plan)
    _assert_matches_rtl(plan, (name, strategy, word, overlap))
