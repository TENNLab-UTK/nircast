"""The typed Verilog AST and printer. No toolchain needed.

- Structural round trip: two constructions of the same module, differing only in
  authoring order or commutative-operand spelling, canonicalize to the identical
  `Module`.
- The width-equality invariant: every op that requires equal-width operands raises
  when they differ.
- Numeric correctness of the width/signedness tricks, checked with a small independent
  evaluator: in particular the "sign-extend to the full product width, multiply
  unsigned, keep the low bits" identity `mul` depends on, and the `$signed(...)`
  comparisons.
"""

from __future__ import annotations

import itertools

import pytest

from nircast.diagnostics import NircastError
from nircast.targets.verilog.rtl import (
    Builder,
    Module,
    ModuleBuilder,
    Parameter,
    RegUpdate,
    canonicalize,
)
from nircast.targets.verilog.rtl_printer import print_module

# -- a tiny independent evaluator, test-only -----------------------------------------
#
# Interprets a `Builder`'s value table on Python ints holding raw unsigned bit patterns
# (0..2**width-1), as the printer's literals do. It does not reuse `rtl.py`'s code, so a
# bug in the printer cannot also be baked into the check.


def _to_signed(value: int, width: int) -> int:
    return value - (1 << width) if value >= (1 << (width - 1)) else value


def _from_signed(value: int, width: int) -> int:
    return value & ((1 << width) - 1)


def _eval(builder: Builder, value_id: int, env: dict[str, int]) -> int:
    node = builder.nodes[value_id]
    mask = (1 << node.width) - 1
    match node.op:
        case "const":
            return node.value or 0
        case "ref":
            return env[node.name or ""]
        case "not":
            (a,) = node.args
            return (~_eval(builder, a, env)) & mask
        case "neg":
            (a,) = node.args
            return (-_eval(builder, a, env)) & mask
        case "and":
            a, b = node.args
            return _eval(builder, a, env) & _eval(builder, b, env)
        case "or":
            a, b = node.args
            return _eval(builder, a, env) | _eval(builder, b, env)
        case "xor":
            a, b = node.args
            return _eval(builder, a, env) ^ _eval(builder, b, env)
        case "add":
            a, b = node.args
            return (_eval(builder, a, env) + _eval(builder, b, env)) & mask
        case "sub":
            a, b = node.args
            return (_eval(builder, a, env) - _eval(builder, b, env)) & mask
        case "lt" | "le" | "gt" | "ge" | "eq" | "ne":
            a, b = node.args
            va, vb = _eval(builder, a, env), _eval(builder, b, env)
            return int(
                {
                    "lt": va < vb, "le": va <= vb, "gt": va > vb,
                    "ge": va >= vb, "eq": va == vb, "ne": va != vb,
                }[node.op]
            )
        case "slt" | "sle" | "sgt" | "sge":
            a, b = node.args
            wa = builder.width(a)
            va = _to_signed(_eval(builder, a, env), wa)
            vb = _to_signed(_eval(builder, b, env), wa)
            table = {"slt": va < vb, "sle": va <= vb, "sgt": va > vb, "sge": va >= vb}
            return int(table[node.op])
        case "mux":
            cond, a, b = node.args
            if _eval(builder, cond, env):
                return _eval(builder, a, env)
            return _eval(builder, b, env)
        case "mul":
            a, b = node.args
            return (_eval(builder, a, env) * _eval(builder, b, env)) & mask
        case "concat":
            result = 0
            for arg in node.args:
                result = (result << builder.width(arg)) | _eval(builder, arg, env)
            return result
        case "replicate":
            (a,) = node.args
            piece = _eval(builder, a, env)
            piece_width = builder.width(a)
            result = 0
            for _ in range(node.value or 0):
                result = (result << piece_width) | piece
            return result
        case "bit_select":
            (a,) = node.args
            hi, lo = node.bits or (0, 0)
            return (_eval(builder, a, env) >> lo) & ((1 << (hi - lo + 1)) - 1)
        case "shl_const":
            (a,) = node.args
            return (_eval(builder, a, env) << (node.value or 0)) & mask
        case "shr_const":
            (a,) = node.args
            return (_eval(builder, a, env) >> (node.value or 0)) & mask
        case "ashr_const":
            (a,) = node.args
            wa = builder.width(a)
            signed = _to_signed(_eval(builder, a, env), wa)
            return _from_signed(signed >> (node.value or 0), wa) & mask
        case "shl":
            a, amount = node.args
            return (_eval(builder, a, env) << _eval(builder, amount, env)) & mask
        case "shr":
            a, amount = node.args
            return (_eval(builder, a, env) >> _eval(builder, amount, env)) & mask
    raise AssertionError(f"evaluator has no case for {node.op!r}")  # pragma: no cover


def _all_values(width: int) -> range:
    return range(1 << width)


# -- structural round trip ------------------------------------------------------------


def _adder_tree_module(*, swap_operands: bool, declare_reversed: bool) -> Module:
    """The same 3-input spike-gated adder feeding a threshold-compared register.

    Built two ways: with a commutative operand pair swapped, and with wire/reg
    declaration order reversed. Both must canonicalize to the identical `Module`.
    """
    m = ModuleBuilder("neuron0")
    m.port("clk", 1, "input")
    m.port("rst", 1, "input")
    spike0 = m.port("spike0", 1, "input")
    spike1 = m.port("spike1", 1, "input")
    m.port("fired", 1, "output")

    e = m.exprs
    w0 = e.const(8, 30)
    w1 = e.const(8, 200)
    zero8 = e.const(8, 0)
    term0 = e.op("mux", spike0, w0, zero8)
    term1 = e.op("mux", spike1, w1, zero8)
    total = e.op("add", term1, term0) if swap_operands else e.op("add", term0, term1)

    reg_names = ("v", "acc") if declare_reversed else ("acc", "v")
    regs = {}
    for name in reg_names:
        regs[name] = m.reg(name, 8, reset_value=0)
    v = regs["v"]

    threshold = e.const(8, 100)
    next_v = e.op("add", v, total)
    over = e.op("gt", next_v, threshold)

    m.always_ff("clk", [RegUpdate("v", next_v)])
    m.assign("fired", over)
    return canonicalize(m.build())


def test_canonicalize_is_invariant_to_commutative_operand_order() -> None:
    a = _adder_tree_module(swap_operands=False, declare_reversed=False)
    b = _adder_tree_module(swap_operands=True, declare_reversed=False)
    assert a == b


def test_canonicalize_is_invariant_to_declaration_order() -> None:
    a = _adder_tree_module(swap_operands=False, declare_reversed=False)
    b = _adder_tree_module(swap_operands=False, declare_reversed=True)
    assert a == b


def test_canonicalize_is_idempotent() -> None:
    m = _adder_tree_module(swap_operands=False, declare_reversed=False)
    assert canonicalize(m) == m


# -- the width-equality invariant is enforced ------------------------------------------


def test_add_with_mismatched_widths_raises() -> None:
    e = Builder()
    e.declare("a", 4)
    e.declare("b", 8)
    a, b = e.ref("a"), e.ref("b")
    with pytest.raises(NircastError, match="equal-width"):
        e.op("add", a, b)


def test_mux_with_mismatched_branch_widths_raises() -> None:
    e = Builder()
    e.declare("cond", 1)
    e.declare("a", 4)
    e.declare("b", 8)
    with pytest.raises(NircastError, match="equal-width"):
        e.op("mux", e.ref("cond"), e.ref("a"), e.ref("b"))


def test_mux_with_non_1_bit_condition_raises() -> None:
    e = Builder()
    e.declare("cond", 2)
    e.declare("a", 4)
    e.declare("b", 4)
    with pytest.raises(NircastError, match="1 bit"):
        e.op("mux", e.ref("cond"), e.ref("a"), e.ref("b"))


def test_assign_with_mismatched_width_raises() -> None:
    m = ModuleBuilder("m")
    m.port("clk", 1, "input")
    m.port("out", 8, "output")
    narrow = m.exprs.const(4, 5)
    with pytest.raises(NircastError, match="width"):
        m.assign("out", narrow)


def test_const_out_of_range_raises() -> None:
    e = Builder()
    with pytest.raises(NircastError, match="does not fit"):
        e.const(4, 16)


def test_bit_select_out_of_bounds_raises() -> None:
    e = Builder()
    e.declare("a", 4)
    a = e.ref("a")
    with pytest.raises(NircastError, match="out of bounds"):
        e.bit_select(a, 4, 0)


def test_sign_extend_cannot_narrow() -> None:
    e = Builder()
    e.declare("a", 8)
    a = e.ref("a")
    with pytest.raises(NircastError, match="cannot narrow"):
        e.sign_extend(a, 4)


def test_declaring_the_same_signal_twice_raises() -> None:
    e = Builder()
    e.declare("a", 4)
    with pytest.raises(NircastError, match="already declared"):
        e.declare("a", 8)


# -- numeric correctness of the width/signedness tricks --------------------------------


def test_two_complement_negate_matches_python_signed_arithmetic() -> None:
    for width in (2, 3, 4, 5):
        e = Builder()
        e.declare("a", width)
        a = e.ref("a")
        neg = e.op("neg", a)
        for value in _all_values(width):
            got = _to_signed(_eval(e, neg, {"a": value}), width)
            # Two's complement negation of the most negative value wraps to itself.
            want = _to_signed(_from_signed(-_to_signed(value, width), width), width)
            assert got == want


def test_sub_matches_python_signed_arithmetic() -> None:
    width = 4
    e = Builder()
    e.declare("a", width)
    e.declare("b", width)
    a, b = e.ref("a"), e.ref("b")
    diff = e.op("sub", a, b)
    for va, vb in itertools.product(_all_values(width), repeat=2):
        got = _to_signed(_eval(e, diff, {"a": va, "b": vb}), width)
        want = _to_signed(
            _from_signed(_to_signed(va, width) - _to_signed(vb, width), width), width
        )
        assert got == want


def test_signed_comparison_matches_pythons_signed_interpretation() -> None:
    width = 4
    e = Builder()
    e.declare("a", width)
    e.declare("b", width)
    a, b = e.ref("a"), e.ref("b")
    slt = e.op("slt", a, b)
    for va, vb in itertools.product(_all_values(width), repeat=2):
        got = bool(_eval(e, slt, {"a": va, "b": vb}))
        want = _to_signed(va, width) < _to_signed(vb, width)
        assert got == want


def test_unsigned_comparison_ignores_signed_interpretation() -> None:
    width = 4
    e = Builder()
    e.declare("a", width)
    e.declare("b", width)
    a, b = e.ref("a"), e.ref("b")
    lt = e.op("lt", a, b)
    for va, vb in itertools.product(_all_values(width), repeat=2):
        got = bool(_eval(e, lt, {"a": va, "b": vb}))
        assert got == (va < vb)


def test_sign_extend_preserves_signed_value() -> None:
    width, new_width = 4, 8
    e = Builder()
    e.declare("a", width)
    a = e.ref("a")
    extended = e.sign_extend(a, new_width)
    assert e.width(extended) == new_width
    for value in _all_values(width):
        got = _to_signed(_eval(e, extended, {"a": value}), new_width)
        assert got == _to_signed(value, width)


def test_zero_extend_preserves_unsigned_value() -> None:
    width, new_width = 4, 8
    e = Builder()
    e.declare("a", width)
    a = e.ref("a")
    extended = e.zero_extend(a, new_width)
    for value in _all_values(width):
        assert _eval(e, extended, {"a": value}) == value


def test_arithmetic_shift_right_preserves_sign() -> None:
    width = 5
    e = Builder()
    e.declare("a", width)
    a = e.ref("a")
    shifted = e.shift_const("ashr_const", a, 2)
    for value in _all_values(width):
        got = _to_signed(_eval(e, shifted, {"a": value}), width)
        want = _to_signed(value, width) >> 2
        assert got == want


def test_logical_shift_right_zero_fills_regardless_of_sign() -> None:
    width = 5
    e = Builder()
    e.declare("a", width)
    a = e.ref("a")
    shifted = e.shift_const("shr_const", a, 2)
    for value in _all_values(width):
        assert _eval(e, shifted, {"a": value}) == value >> 2


def test_signed_multiply_via_sign_extend_matches_exact_product() -> None:
    """`mul`'s identity: sign-extend both operands to the full product width, multiply
    unsigned, and the low bits are the two's-complement product. Checked exhaustively.
    """
    wa, wb = 3, 3
    product_width = wa + wb
    e = Builder()
    e.declare("a", wa)
    e.declare("b", wb)
    a, b = e.ref("a"), e.ref("b")
    a_ext = e.sign_extend(a, product_width)
    b_ext = e.sign_extend(b, product_width)
    product = e.op("mul", a_ext, b_ext)
    for va, vb in itertools.product(_all_values(wa), _all_values(wb)):
        got = _to_signed(_eval(e, product, {"a": va, "b": vb}), product_width)
        want = _to_signed(va, wa) * _to_signed(vb, wb)
        assert got == want


# -- the printer produces text, deterministically, with no `signed` keyword -----------


def test_printer_is_deterministic() -> None:
    m = _adder_tree_module(swap_operands=False, declare_reversed=False)
    assert print_module(m) == print_module(m)


def test_printer_output_has_module_and_endmodule() -> None:
    m = _adder_tree_module(swap_operands=False, declare_reversed=False)
    text = print_module(m)
    assert text.startswith("module neuron0")
    assert text.rstrip().endswith("endmodule")


def test_printer_never_emits_the_signed_keyword() -> None:
    """No declaration is `signed`; a signed comparison appears only as an explicit
    `$signed(...)` cast.
    """
    e = Builder()
    m = ModuleBuilder("cmp")
    m.port("a", 4, "input")
    m.port("b", 4, "input")
    m.port("lt", 1, "output")
    e = m.exprs
    slt = e.op("slt", e.ref("a"), e.ref("b"))
    m.assign("lt", slt)
    text = print_module(m.build())
    assert "$signed(" in text
    assert "signed " not in text and " signed" not in text


def test_a_string_valued_instance_parameter_prints_with_double_quotes() -> None:
    """A string instance parameter (e.g. `INIT_FILE`) prints double-quoted, as Verilog
    requires, not with Python's single-quoted `repr()`."""
    m = ModuleBuilder("top")
    m.port("clk", 1, "input")
    m.instance(
        "nircast_ram_sp", "u_mem",
        [Parameter("WIDTH", 8), Parameter("INIT_FILE", "foo.hex")],
        [("clk", "clk")],
    )
    text = print_module(m.build())
    assert '.INIT_FILE("foo.hex")' in text
    assert ".WIDTH(8)" in text
    assert "'foo.hex'" not in text
