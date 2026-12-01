"""An output-first population split over cores of unequal size.

Every core of an output-first (fire-first) population starts its gather on
`output_ready_in`, the AND of all its siblings' output-only pre-passes, so a core with
fewer rows than the widest sibling waits `2 * (widest - n)` cycles longer than its own
pre-pass. `structure.level_cycles` must charge that wait: when such a narrower core is
the level's slowest (csr-scan rows vary), a ceiling without it cuts the last row off and
that neuron's state never changes (`hwsim/fuzz_event.py` seed 188 at T=300). The RTL ==
plan check is `hwsim/test_output_first_sibling_wait_verilator.py`.
"""

from __future__ import annotations

import warnings

from hwsim.fuzz_event import random_network

from nircast.diagnostics import collect
from nircast.passes.import_ import import_graph
from nircast.passes.normalize import normalize
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.plan import VerilogPlan
from nircast.targets.verilog.structure import (
    core_cycles,
    core_needs_output_first_split,
    level_cycles,
)
from tests.test_verilog_resources import _assert_matches_rtl


def seed_188_plan(probes: tuple[str, ...] = ()) -> VerilogPlan:
    """Fuzz seed 188's network (FirstLI -> Norse ALIF with an undelayed self-loop ->
    LIF), every block csr-scan, 5 cores: the ALIF splits 19 / 18 and the 18-row core is
    the slowest."""
    nir_graph, _info = random_network(188 * 1000)
    with collect(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = normalize(import_graph(nir_graph))
    config = CompileConfig(
        target="verilog", domain="fixed", frac_bits=8, max_width=64, probes=probes,
        strategy_overrides={"*": "csr-scan"},
    )
    return lower(graph, config, arch="cores", cores=5)


def test_a_narrower_sibling_is_charged_the_widest_pre_pass() -> None:
    plan = seed_188_plan()
    alif = [c for c in plan.cores if core_needs_output_first_split(c) and c.level == 1]
    assert sorted(c.n for c in alif) == [18, 19]
    narrow = min(alif, key=lambda c: c.n)
    wide = max(alif, key=lambda c: c.n)
    assert core_cycles(narrow) > core_cycles(wide)  # the failing shape
    assert level_cycles(plan)[1] == core_cycles(narrow) + 2 * (wide.n - narrow.n)


def test_resource_estimate_still_matches_emitted_rtl() -> None:
    _assert_matches_rtl(seed_188_plan(), "seed 188 csr c5")
