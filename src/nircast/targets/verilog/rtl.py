"""The typed Verilog AST.

Like `primitives/expr.py`: a hash-consed, topologically ordered value table built
through an interning `Builder`, with `canonicalize` for an authoring-order-independent
identity. One table holds a whole module's combinational expressions.

Every node has an explicit width and nothing is declared `signed`, which closes off
Verilog's implicit width and signedness rules:

- Every declared net is a plain unsigned `[N-1:0]` vector.
- Every binary op requires equal-width operands (`Builder.op` raises otherwise), so
  context-determined widths never differ from self-determined ones. Callers extend the
  narrower operand explicitly (`sign_extend`, `zero_extend`).
- Signed semantics (arithmetic shift, signed compare) use expression-local
  `$signed(...)` casts.
- The printer puts every `mul` result in its own wire; see `rtl_printer.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

from nircast.diagnostics import NircastError

__all__ = [
    "AlwaysFF",
    "Assign",
    "Builder",
    "ExprNode",
    "Instance",
    "Module",
    "ModuleBuilder",
    "Parameter",
    "Port",
    "Reg",
    "RegUpdate",
    "Wire",
    "canonicalize",
]

#: Binary ops requiring equal-width operands, width preserved.
_BITWISE = frozenset({"and", "or", "xor"})
_ARITH = frozenset({"add", "sub"})
#: Comparisons: equal-width operands, 1-bit result. The `s`-prefixed ones cast each
#: operand with `$signed(...)`; equality needs no signed variant.
_COMPARE_UNSIGNED = frozenset({"lt", "le", "gt", "ge", "eq", "ne"})
_COMPARE_SIGNED = frozenset({"slt", "sle", "sgt", "sge"})
#: Unary, width preserved.
_UNARY = frozenset({"not", "neg"})
#: Shift by a compile-time constant, carried on `ExprNode.value`. Width preserved.
_SHIFT_CONST = frozenset({"shl_const", "shr_const", "ashr_const"})
#: Shift by a runtime amount (a second operand). Width preserved. Verilog treats a
#: shift amount as unsigned, so `amount` needs no cast.
_SHIFT_VAR = frozenset({"shl", "shr"})


@dataclass(frozen=True, slots=True)
class ExprNode:
    """One entry in a module's shared expression value table.

    ``value`` depends on the op: the bit pattern for ``const``, the shift amount for a
    ``*_const`` op, the count for ``replicate``.
    """

    op: str
    args: tuple[int, ...]
    width: int
    name: str | None = None  # `ref`
    value: int | None = None  # `const`, `*_const` shift amount, `replicate` count
    bits: tuple[int, int] | None = None  # `bit_select`: (hi, lo)

    @property
    def key(self) -> tuple[object, ...]:
        return (self.op, self.args, self.width, self.name, self.value, self.bits)


@dataclass(frozen=True, slots=True)
class Parameter:
    name: str
    value: int | str


@dataclass(frozen=True, slots=True)
class Port:
    name: str
    width: int
    direction: str  # "input" | "output"


@dataclass(frozen=True, slots=True)
class Wire:
    name: str
    width: int


@dataclass(frozen=True, slots=True)
class Reg:
    name: str
    width: int
    #: The reset-value bit pattern (0..2**width-1). Unused when the module's
    #: `reset_style` is `"none"`.
    reset_value: int


@dataclass(frozen=True, slots=True)
class Assign:
    """A continuous assignment: ``assign target = <value>;``."""

    target: str
    value: int  # expr id


@dataclass(frozen=True, slots=True)
class RegUpdate:
    """One register's behavior inside an `AlwaysFF` block.

    ``enable`` is the 1-bit clock enable (a level-sequencer bit); ``None`` means the
    register updates every clock.
    """

    reg: str
    next_value: int  # expr id, must match the reg's own width
    enable: int | None = None  # expr id, width 1


@dataclass(frozen=True, slots=True)
class AlwaysFF:
    """One clocked block. Reset style is a `Module`-wide setting."""

    clock: str
    updates: tuple[RegUpdate, ...]


@dataclass(frozen=True, slots=True)
class Instance:
    """A module instantiation.

    ``connections`` maps port names to signal names declared in the enclosing module,
    never to expressions; an expression input goes through a wire first.
    """

    module: str
    name: str
    parameters: tuple[Parameter, ...]
    connections: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class Module:
    name: str
    parameters: tuple[Parameter, ...]
    ports: tuple[Port, ...]
    wires: tuple[Wire, ...]
    regs: tuple[Reg, ...]
    values: tuple[ExprNode, ...]
    assigns: tuple[Assign, ...]
    always_blocks: tuple[AlwaysFF, ...]
    instances: tuple[Instance, ...]
    #: `"sync" | "async" | "none"`. Applies to every `AlwaysFF` in it.
    reset_style: str = "sync"
    reset_name: str = "rst"


def _validate_reset_style(style: str) -> None:
    if style not in ("sync", "async", "none"):
        raise NircastError("internal", f"unknown reset style {style!r}")


class Builder:
    """Interns expression nodes into one module's shared value table.

    Hash-consing keeps shared subexpressions (such as partial sums of a fan-in adder
    tree) as one node, so the printer never emits the same gates twice.
    """

    def __init__(self) -> None:
        self._nodes: list[ExprNode] = []
        self._index: dict[tuple[object, ...], int] = {}
        self._widths: dict[str, int] = {}

    # -- signal declarations (so `ref` knows the width) -----------------------------

    def declare(self, name: str, width: int) -> None:
        if name in self._widths:
            raise NircastError("internal", f"signal {name!r} already declared")
        if width < 1:
            raise NircastError("internal", f"signal {name!r} has non-positive width")
        self._widths[name] = width

    def width_of_signal(self, name: str) -> int:
        try:
            return self._widths[name]
        except KeyError:
            raise NircastError(
                "internal", f"signal {name!r} was never declared"
            ) from None

    # -- interning ------------------------------------------------------------------

    def _intern(self, node: ExprNode) -> int:
        existing = self._index.get(node.key)
        if existing is not None:
            return existing
        value_id = len(self._nodes)
        self._nodes.append(node)
        self._index[node.key] = value_id
        return value_id

    # -- leaves -----------------------------------------------------------------

    def const(self, width: int, value: int) -> int:
        if width < 1:
            raise NircastError("internal", "a constant needs a positive width")
        if not (0 <= value < (1 << width)):
            raise NircastError(
                "internal",
                f"constant {value} does not fit in {width} unsigned bits",
            )
        return self._intern(ExprNode("const", (), width, value=value))

    def ref(self, name: str) -> int:
        return self._intern(ExprNode("ref", (), self.width_of_signal(name), name=name))

    # -- width-preserving ops -----------------------------------------------------

    def width(self, value_id: int) -> int:
        return self._nodes[value_id].width

    def op(self, name: str, *args: int) -> int:
        """Intern an op node; every binary op except a shift requires equal widths."""
        if name in _UNARY:
            (a,) = args
            return self._intern(ExprNode(name, (a,), self.width(a)))
        if name in _BITWISE or name in _ARITH:
            a, b = args
            w = self._require_equal_width(a, b, name)
            return self._intern(ExprNode(name, (a, b), w))
        if name in _COMPARE_UNSIGNED or name in _COMPARE_SIGNED:
            a, b = args
            self._require_equal_width(a, b, name)
            return self._intern(ExprNode(name, (a, b), 1))
        if name == "mux":
            cond, a, b = args
            if self.width(cond) != 1:
                raise NircastError("internal", "mux condition must be 1 bit wide")
            w = self._require_equal_width(a, b, name)
            return self._intern(ExprNode(name, (cond, a, b), w))
        if name == "mul":
            a, b = args
            w = self._require_equal_width(a, b, name)
            return self._intern(ExprNode(name, (a, b), w))
        if name in _SHIFT_VAR:
            a, amount = args
            return self._intern(ExprNode(name, (a, amount), self.width(a)))
        raise NircastError("internal", f"unknown op {name!r}; use a dedicated method")

    def _require_equal_width(self, a: int, b: int, op: str) -> int:
        wa, wb = self.width(a), self.width(b)
        if wa != wb:
            raise NircastError(
                "internal",
                f"{op} requires equal-width operands, got {wa} and {wb}; "
                f"the caller must extend the narrower one explicitly first",
            )
        return wa

    def concat(self, *args: int) -> int:
        if not args:
            raise NircastError("internal", "concat needs at least one operand")
        total = sum(self.width(a) for a in args)
        return self._intern(ExprNode("concat", tuple(args), total))

    def replicate(self, count: int, arg: int) -> int:
        if count < 1:
            raise NircastError("internal", "replicate count must be positive")
        width = count * self.width(arg)
        return self._intern(ExprNode("replicate", (arg,), width, value=count))

    def bit_select(self, arg: int, hi: int, lo: int) -> int:
        if not (0 <= lo <= hi < self.width(arg)):
            raise NircastError(
                "internal",
                f"bit range [{hi}:{lo}] out of bounds for width {self.width(arg)}",
            )
        return self._intern(ExprNode("bit_select", (arg,), hi - lo + 1, bits=(hi, lo)))

    def shift_const(self, name: str, arg: int, amount: int) -> int:
        if name not in _SHIFT_CONST:
            raise NircastError("internal", f"{name!r} is not a constant-amount shift")
        if amount < 0:
            raise NircastError("internal", "shift amount must be non-negative")
        return self._intern(ExprNode(name, (arg,), self.width(arg), value=amount))

    # -- extension, built from concat + replicate -----------------------------------

    def sign_extend(self, arg: int, new_width: int) -> int:
        w = self.width(arg)
        if new_width < w:
            raise NircastError("internal", "sign_extend cannot narrow")
        if new_width == w:
            return arg
        # A 1-bit value is its own sign bit. Selecting it would print `x[0:0]`, which
        # Icarus rejects as a part-select of a scalar.
        msb = arg if w == 1 else self.bit_select(arg, w - 1, w - 1)
        pad = self.replicate(new_width - w, msb)
        return self.concat(pad, arg)

    def zero_extend(self, arg: int, new_width: int) -> int:
        w = self.width(arg)
        if new_width < w:
            raise NircastError("internal", "zero_extend cannot narrow")
        if new_width == w:
            return arg
        pad = self.const(new_width - w, 0)
        return self.concat(pad, arg)

    # -- access -------------------------------------------------------------------

    @property
    def nodes(self) -> list[ExprNode]:
        return self._nodes


class ModuleBuilder:
    """Assembles one `Module`: declarations, a shared `Builder`, and statements."""

    def __init__(
        self, name: str, *, reset_style: str = "sync", reset_name: str = "rst"
    ) -> None:
        _validate_reset_style(reset_style)
        self.name = name
        self.reset_style = reset_style
        self.reset_name = reset_name
        self.exprs = Builder()
        self._parameters: list[Parameter] = []
        self._ports: list[Port] = []
        self._wires: list[Wire] = []
        self._regs: list[Reg] = []
        self._assigns: list[Assign] = []
        self._always: list[AlwaysFF] = []
        self._instances: list[Instance] = []

    def parameter(self, name: str, value: int | str) -> None:
        self._parameters.append(Parameter(name, value))

    def port(self, name: str, width: int, direction: str) -> int:
        if direction not in ("input", "output"):
            raise NircastError("internal", f"unknown port direction {direction!r}")
        self.exprs.declare(name, width)
        self._ports.append(Port(name, width, direction))
        return self.exprs.ref(name)

    def wire(self, name: str, width: int) -> int:
        self.exprs.declare(name, width)
        self._wires.append(Wire(name, width))
        return self.exprs.ref(name)

    def reg(self, name: str, width: int, reset_value: int = 0) -> int:
        if not (0 <= reset_value < (1 << width)):
            raise NircastError(
                "internal", f"reset value for {name!r} does not fit in {width} bits"
            )
        self.exprs.declare(name, width)
        self._regs.append(Reg(name, width, reset_value))
        return self.exprs.ref(name)

    def assign(self, target: str, value: int) -> None:
        target_width = self.exprs.width_of_signal(target)
        if self.exprs.width(value) != target_width:
            raise NircastError(
                "internal",
                f"assign to {target!r} (width {target_width}) from a width-"
                f"{self.exprs.width(value)} expression",
            )
        self._assigns.append(Assign(target, value))

    def always_ff(self, clock: str, updates: list[RegUpdate]) -> None:
        for update in updates:
            reg_width = self.exprs.width_of_signal(update.reg)
            if self.exprs.width(update.next_value) != reg_width:
                raise NircastError(
                    "internal",
                    f"register {update.reg!r} (width {reg_width}) driven by a "
                    f"width-{self.exprs.width(update.next_value)} expression",
                )
            if update.enable is not None and self.exprs.width(update.enable) != 1:
                raise NircastError(
                    "internal", f"enable for {update.reg!r} must be 1 bit wide"
                )
        self._always.append(AlwaysFF(clock, tuple(updates)))

    def instance(
        self,
        module: str,
        name: str,
        parameters: list[Parameter],
        connections: list[tuple[str, str]],
    ) -> None:
        self._instances.append(
            Instance(module, name, tuple(parameters), tuple(connections))
        )

    def build(self) -> Module:
        return Module(
            name=self.name,
            parameters=tuple(self._parameters),
            ports=tuple(self._ports),
            wires=tuple(self._wires),
            regs=tuple(self._regs),
            values=tuple(self.exprs.nodes),
            assigns=tuple(self._assigns),
            always_blocks=tuple(self._always),
            instances=tuple(self._instances),
            reset_style=self.reset_style,
            reset_name=self.reset_name,
        )


def canonicalize(module: Module) -> Module:
    """Renumber the value table into a structural order, independent of authoring order.

    Two modules built in a different statement order, or with commutative operands
    swapped, then compare equal. A Kahn topological sort with a structural tie-break;
    commutative operands are re-sorted after renumbering, and declarations and
    statements are sorted by name.
    """
    assigned: dict[int, int] = {}
    order: list[int] = []

    def canonical_args(node: ExprNode) -> tuple[int, ...]:
        args = tuple(assigned[arg] for arg in node.args)
        if len(args) == 2 and node.op in _BITWISE | _ARITH | {"mul", "eq", "ne"}:
            return tuple(sorted(args))
        return args

    def key(value_id: int) -> tuple[object, ...]:
        node = module.values[value_id]
        return (
            node.op,
            node.width,
            node.name or "",
            -1 if node.value is None else node.value,
            node.bits or (-1, -1),
            canonical_args(node),
        )

    remaining = set(range(len(module.values)))
    while remaining:
        ready = [
            value_id
            for value_id in remaining
            if all(arg in assigned for arg in module.values[value_id].args)
        ]
        if not ready:  # pragma: no cover - the table is acyclic by construction
            raise NircastError("internal", "expression table is not acyclic")
        for value_id in sorted(ready, key=key):
            assigned[value_id] = len(order)
            order.append(value_id)
            remaining.discard(value_id)

    values = tuple(
        ExprNode(
            node.op,
            canonical_args(node),
            node.width,
            node.name,
            node.value,
            node.bits,
        )
        for node in (module.values[old] for old in order)
    )

    def remap(value_id: int) -> int:
        return assigned[value_id]

    return Module(
        name=module.name,
        parameters=tuple(sorted(module.parameters, key=lambda p: p.name)),
        ports=tuple(sorted(module.ports, key=lambda p: p.name)),
        wires=tuple(sorted(module.wires, key=lambda w: w.name)),
        regs=tuple(sorted(module.regs, key=lambda r: r.name)),
        values=values,
        assigns=tuple(
            sorted(
                (Assign(a.target, remap(a.value)) for a in module.assigns),
                key=lambda a: a.target,
            )
        ),
        always_blocks=tuple(
            AlwaysFF(
                block.clock,
                tuple(
                    sorted(
                        (
                            RegUpdate(
                                u.reg,
                                remap(u.next_value),
                                None if u.enable is None else remap(u.enable),
                            )
                            for u in block.updates
                        ),
                        key=lambda u: u.reg,
                    )
                ),
            )
            for block in module.always_blocks
        ),
        instances=tuple(sorted(module.instances, key=lambda i: i.name)),
        reset_style=module.reset_style,
        reset_name=module.reset_name,
    )
