"""Native-integer auto-detection."""

from __future__ import annotations

from pathlib import Path

from nirx.library import ALIF, IntegerCuBaLIF, IntegerLIF

from nircast.analysis import is_native_integer
from tests.conftest import load_primitive
from tests.corpus.primitives import BarrelLIF


def test_integer_lif_qualifies() -> None:
    """Every state/param is int, every op (`>>`, `+`, `>=`) is integer-closed."""
    assert is_native_integer(IntegerLIF.primitive)


def test_integer_cuba_lif_qualifies() -> None:
    """Two integer states, both decayed by `x - (x >> k)` plus `clamp`, stay
    integer-closed."""
    assert is_native_integer(IntegerCuBaLIF.primitive)


def test_leaky_builtin_never_qualifies() -> None:
    """`exp` is never integer-closed, regardless of how state/params are declared."""
    from nirx.semantics import resolve

    lif = resolve("nir")["LIF"].primitive
    assert not is_native_integer(lif)


def test_real_declared_state_disqualifies_even_with_integer_closed_ops() -> None:
    """`nir.i` uses only `+`/`*` (integer-closed), but its state is declared real."""
    from nirx.semantics import resolve

    integrator = resolve("nir")["I"].primitive
    assert not is_native_integer(integrator)


def test_real_declared_param_disqualifies() -> None:
    assert not is_native_integer(ALIF.primitive)


def test_runtime_shift_amount_is_still_integer_closed() -> None:
    """`shl`/`shr` are integer-closed whether the amount is a wire or a barrel
    shifter."""
    assert is_native_integer(BarrelLIF.primitive)


def test_a_declared_int_primitive_using_div_does_not_qualify(tmp_path: Path) -> None:
    """`div` is never integer-closed: true division always produces a `real`."""
    ast = load_primitive(
        """
class DivByTwo(nirx.NonSpikingPrimitive):
    v = nirx.State(dtype=int, init=0)
    i = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.v = floor(self.v / 2) + self.i
        self.output = self.v
""",
        tmp_path,
    )
    assert not is_native_integer(ast)


def test_a_purely_integer_primitive_with_no_declared_ports_qualifies(
    tmp_path: Path,
) -> None:
    ast = load_primitive(
        """
class Counter(nirx.NonSpikingPrimitive):
    v = nirx.State(dtype=int, init=0)
    i = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.v = self.v + self.i
        self.output = self.v
""",
        tmp_path,
    )
    assert is_native_integer(ast)


def test_a_bool_state_primitive_qualifies(tmp_path: Path) -> None:
    ast = load_primitive(
        """
class Latch(nirx.NonSpikingPrimitive):
    gate = nirx.State(dtype=bool, init=False)
    i = nirx.InputPort(dtype=bool)

    def step(self) -> None:
        self.gate = self.gate or self.i
        self.output = self.gate
""",
        tmp_path,
    )
    assert is_native_integer(ast)
