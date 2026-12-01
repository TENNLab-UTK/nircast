"""Yosys and Icarus syntax checks on compiled builds of every fixture in
`tests/test_verilog_emit.py`. Needs `yosys` and `iverilog` on PATH (see
`hwsim/README.md`).

Icarus is stricter than Yosys in at least one way that matters: a part-select on a
plain 1-bit scalar net (`wire x;`, no `[0:0]`) elaborates under Yosys but not Icarus.
The two frontends disagree often enough that both are run.

Run with `uv run pytest hwsim/` after `source ~/tools/oss-cad-suite/environment`. The
testbench (`net_tb.v`) is excluded: its simulation constructs (`initial`,
`@(posedge clk)`, `$readmemh`) are not a synthesis frontend's job.
"""

from __future__ import annotations

import pytest
from tests.test_verilog_emit import FIXTURES

from hwsim.iverilog_check import check_syntax as iverilog_check
from hwsim.yosys_check import check_syntax as yosys_check
from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import render_modules
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.rtl_printer import print_module

FRAC_BITS = 8


def _combined_source(name: str) -> str:
    graph = FIXTURES[name]()
    plan = v_lower(
        graph,
        CompileConfig(
            target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
        ),
    )
    modules = render_modules(plan)
    return "\n".join(print_module(m) for m in modules.values())


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_yosys_accepts_every_fixtures_build(name: str) -> None:
    yosys_check(_combined_source(name), top="net_top")


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_iverilog_accepts_every_fixtures_build(name: str) -> None:
    iverilog_check(_combined_source(name), top="net_top")
