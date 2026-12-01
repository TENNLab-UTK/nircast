"""Self-test of the Yosys syntax oracle. Needs `yosys` on PATH (see `hwsim/README.md`).

Run with `uv run pytest hwsim/` after `source ~/tools/oss-cad-suite/environment`.
"""

from __future__ import annotations

from hwsim.yosys_check import check_syntax
from nircast.targets.verilog.rtl import ModuleBuilder, Parameter, RegUpdate
from nircast.targets.verilog.rtl_printer import print_module


def _spiking_neuron(reset_style: str) -> str:
    """A small spike-gated accumulator with a `mul`, a signed comparison and an
    enabled register, covering most of `rtl.py`'s op vocabulary."""
    m = ModuleBuilder("neuron0", reset_style=reset_style)
    m.port("clk", 1, "input")
    m.port("rst", 1, "input")
    m.port("enable", 1, "input")
    spike0 = m.port("spike0", 1, "input")
    weight_in = m.port("weight_in", 8, "input")
    m.port("fired", 1, "output")

    e = m.exprs
    zero8 = e.const(8, 0)
    term = e.op("mux", spike0, weight_in, zero8)
    v = m.reg("v", 8, reset_value=0)
    next_v = e.op("add", v, term)
    threshold = e.const(8, 100)
    over = e.op("slt", threshold, next_v)
    product = e.op("mul", weight_in, weight_in)
    m.wire("weight_sq", 8)
    m.assign("weight_sq", e.bit_select(product, 7, 0))

    m.always_ff("clk", [RegUpdate("v", next_v, enable=m.exprs.ref("enable"))])
    m.assign("fired", over)
    return print_module(m.build())


def test_spiking_neuron_is_valid_verilog_under_every_reset_style() -> None:
    for style in ("sync", "async", "none"):
        check_syntax(_spiking_neuron(style), top="neuron0")


def test_a_module_with_an_instance_is_valid_verilog() -> None:
    leaf = ModuleBuilder("leaf")
    leaf.parameter("WIDTH", 4)
    leaf.port("a", 4, "input")
    leaf.port("y", 4, "output")
    leaf.assign("y", leaf.exprs.ref("a"))
    leaf_text = print_module(leaf.build())

    top = ModuleBuilder("top")
    top.port("a", 4, "input")
    top.port("y", 4, "output")
    top.instance("leaf", "u_leaf", [Parameter("WIDTH", 4)], [("a", "a"), ("y", "y")])
    top_text = print_module(top.build())

    check_syntax(leaf_text + "\n" + top_text, top="top")
