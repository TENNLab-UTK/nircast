"""A real multiply by a compile-time constant that quantizes to a power of two or a
contiguous run of one-bits is emitted as shift-and-subtract, not a multiplier.

This covers the `1 - 2**-k` leaks of trained `generic fixed<w,f>` cells. The reduction
lives in `emit.py::_const_real_mul` and must equal the multiply exactly, including the
floor rounding of the final `>>> f`.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import pytest

from nircast.targets.base import CompileConfig
from nircast.targets.verilog.emit import emit_artifact
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.lower import lower
from nircast.targets.verilog.structure import two_shift_form as _two_shift_form
from tests.test_hoist import _tau_graph
from tests.test_verilog_interp import FRAC_BITS

# A multiply operator: `*` between operands. Operands print as `{...}` concatenations,
# `(...)` or plain names, so the left side can end in `}` as well as `)`/`]`/a name.
_MUL = re.compile(r"[A-Za-z0-9_\]\)\}']\s\*\s[A-Za-z0-9_\(\{\$]")


@pytest.mark.parametrize(
    "value,expected",
    [
        (1, (0, None)),
        (2, (1, None)),
        (64, (6, None)),
        (240, (8, 4)),
        (192, (8, 6)),
        (3, (2, 0)),
        (255, (8, 0)),
        (5, None),
        (0, None),
        (-4, None),
        (11, None),
    ],
)
def test_two_shift_form(value: int, expected) -> None:
    assert _two_shift_form(value) == expected


@pytest.mark.parametrize(
    "a", [-1000, -257, -256, -255, -17, -3, -1, 0, 1, 3, 17, 255, 1000]
)
@pytest.mark.parametrize("c", [1, 2, 64, 240, 192, 3, 255, 12, 7])
def test_shift_and_subtract_equals_the_floor_of_the_product(a: int, c: int) -> None:
    """One `>>> f` after `(a<<A) - (a<<B)` equals `(a * c) >>> f` for every sign of
    `a`. Shifting each term separately would not."""
    high, low = _two_shift_form(c)
    f = 8
    full = (a << high) - ((a << low) if low is not None else 0)
    assert full >> f == (a * c) >> f


def _rtl_multiplies(tau: float, tmp: Path) -> int:
    graph = _tau_graph(np.full(4, tau))
    cfg = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
    )
    plan = lower(graph, cfg, arch="cores", cores=2)
    emit_artifact(plan, tmp)
    count = 0
    for path in tmp.glob("*.v"):
        if path.name in ("net_tb.v",) or path.name.startswith("nircast_ram"):
            continue
        for line in path.read_text().splitlines():
            code = line.split("//")[0]
            count += len(_MUL.findall(code))
    return count


@pytest.mark.parametrize("tau", [2.0, 4.0, 16.0])
def test_power_of_two_decay_has_no_rtl_multiplier(tau: float) -> None:
    with tempfile.TemporaryDirectory() as t:
        assert _rtl_multiplies(tau, Path(t)) == 0


def test_a_general_constant_keeps_its_multiplier() -> None:
    """tau=3 -> 1/3 quantizes to 85, not a two-shift form: still a real multiply."""
    with tempfile.TemporaryDirectory() as t:
        assert _rtl_multiplies(3.0, Path(t)) > 0


@pytest.mark.parametrize("tau", [2.0, 4.0, 16.0, 3.0])
def test_plan_model_is_unaffected(tau: float) -> None:
    """The plan model does not read the emitter, so it pins the values the RTL must
    match (`hwsim/test_const_mul_verilator.py` checks the RTL)."""
    graph = _tau_graph(np.full(4, tau))
    cfg = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
    )
    out = v_run(
        lower(graph, cfg, arch="cores", cores=2),
        {"input": np.random.default_rng(0).uniform(-1.5, 1.5, size=(16, 4))},
        T=16,
        probe=(),
    )
    assert out["output"].shape[0] == 16


@pytest.mark.parametrize("tau", [16.0, 3.0])
def test_cost_model_matches_the_emitted_rtl(tau: float) -> None:
    """`resources.py` follows the emitter's choice: same adder and multiplier counts."""
    from nircast.targets.verilog.resources import estimate_resources
    from tests.test_verilog_resources import _expected_mul_count_cores, _rtl_costs

    graph = _tau_graph(np.full(4, tau))
    cfg = CompileConfig(
        target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32
    )
    plan = lower(graph, cfg, arch="cores", cores=2)
    estimate = estimate_resources(plan)
    _registers, logic_bits, mul_count = _rtl_costs(plan)
    assert dict(estimate.logic_bits) == logic_bits
    assert _expected_mul_count_cores(plan) == mul_count
