"""Render a `Module` to synthesizable Verilog-2005 text.

Every expression is fully parenthesized, so Verilog's precedence table never matters.
`rtl.py`'s equal-width rule makes every node's width self-evident, so widths appear
only at declarations and literals.

Some nodes are always hoisted into their own `_tN` wire instead of inlined:

- A bit-select operand that is not a bare identifier: Verilog-2005 allows a
  bit-select only after an identifier (`{a, b}[3:0]` is a syntax error).
- `mul`: `*` is self-determined (sum of operand widths) inside `{...}` but
  context-determined as an assign right-hand side. Assigning it to a wire of its
  declared width always gives the context-determined case, and the low ``N`` bits of a
  product depend only on the operands modulo ``2**N``, so the result is exact.
- `ashr_const`: an inline `$signed(X) >>> N` used as an operand of `+`/`-` loses its
  sign extension (seen in both Verilator and Icarus); a wire of its own width fixes it.

String instance parameters print with double quotes, as Verilog requires.
"""

from __future__ import annotations

from nircast.diagnostics import NircastError
from nircast.targets.verilog.rtl import AlwaysFF, Instance, Module, Reg, RegUpdate

__all__ = ["print_module"]

_INFIX_UNSIGNED = {
    "and": "&", "or": "|", "xor": "^",
    "add": "+", "sub": "-",
    "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!=",
}
_INFIX_SIGNED = {"slt": "<", "sle": "<=", "sgt": ">", "sge": ">="}
_PREFIX = {"not": "~", "neg": "-"}

#: An inline expression longer than this is hoisted into its own wire, keeping lines
#: well under Verilator's limit of 40,000 preprocessor tokens per line.
_MAX_INLINE_CHARS = 4000


def _range(width: int) -> str:
    return "" if width == 1 else f"[{width - 1}:0] "


class _Printer:
    def __init__(self, module: Module) -> None:
        self.module = module
        self._hoisted: dict[int, str] = {}
        self._hoist_decls: list[str] = []
        self._hoist_assigns: list[str] = []

    # -- expressions ------------------------------------------------------------------

    def _atomize(self, value_id: int) -> str:
        """Render ``value_id`` as a bare identifier, hoisting it if needed."""
        node = self.module.values[value_id]
        if node.op == "ref":
            return str(node.name)
        return self._hoist(value_id)

    def _hoist(self, value_id: int) -> str:
        """Materialize ``value_id`` into its own uniquely-named wire, memoized."""
        if value_id in self._hoisted:
            return self._hoisted[value_id]
        node = self.module.values[value_id]
        name = f"_t{value_id}"
        self._hoisted[value_id] = name
        text = self._render_inline(value_id)
        self._hoist_decls.append(f"    wire {_range(node.width)}{name};")
        self._hoist_assigns.append(f"    assign {name} = {text};")
        return name

    def _render(self, value_id: int) -> str:
        """Render a value, hoisting `mul`, `ashr_const` and over-long expressions.

        Long expressions come from large `mux` trees over per-row lookup tables;
        inlined, they produce one huge line that Verilator rejects. A wire of the
        value's own width is a transparent substitution.
        """
        node = self.module.values[value_id]
        if node.op in ("mul", "ashr_const"):
            return self._hoist(value_id)
        text = self._render_inline(value_id)
        if len(text) > _MAX_INLINE_CHARS:
            return self._hoist(value_id)
        return text

    def _render_inline(self, value_id: int) -> str:
        node = self.module.values[value_id]
        match node.op:
            case "const":
                return f"{node.width}'d{node.value}"
            case "ref":
                return str(node.name)
            case "not" | "neg":
                (a,) = node.args
                return f"({_PREFIX[node.op]}{self._render(a)})"
            case op if op in _INFIX_UNSIGNED:
                a, b = node.args
                return f"({self._render(a)} {_INFIX_UNSIGNED[op]} {self._render(b)})"
            case op if op in _INFIX_SIGNED:
                a, b = node.args
                return (
                    f"($signed({self._render(a)}) {_INFIX_SIGNED[op]} "
                    f"$signed({self._render(b)}))"
                )
            case "mux":
                cond, a, b = node.args
                return f"({self._render(cond)} ? {self._render(a)} : {self._render(b)})"
            case "mul":
                a, b = node.args
                return f"({self._render(a)} * {self._render(b)})"
            case "concat":
                parts = [self._render(a) for a in node.args]
                # Per-row lookup tables can have thousands of elements; one line
                # would exceed Verilator's per-line token limit, so wrap every 32.
                if len(parts) > 32:
                    rows = [
                        ", ".join(parts[i : i + 32])
                        for i in range(0, len(parts), 32)
                    ]
                    return "{\n            " + ",\n            ".join(rows) + "}"
                return "{" + ", ".join(parts) + "}"
            case "replicate":
                (a,) = node.args
                return f"{{{node.value}{{{self._render(a)}}}}}"
            case "bit_select":
                (a,) = node.args
                hi, lo = node.bits or (0, 0)
                return f"{self._atomize(a)}[{hi}:{lo}]"
            case "shl_const" | "shr_const":
                (a,) = node.args
                spelling = "<<" if node.op == "shl_const" else ">>"
                return f"({self._render(a)} {spelling} {node.value})"
            case "ashr_const":
                (a,) = node.args
                return f"($signed({self._render(a)}) >>> {node.value})"
            case "shl" | "shr":
                a, amount = node.args
                spelling = "<<" if node.op == "shl" else ">>"
                return f"({self._render(a)} {spelling} {self._render(amount)})"
        msg = f"no Verilog rendering for op {node.op!r}"
        raise AssertionError(msg)  # pragma: no cover

    # -- declarations -------------------------------------------------------------

    def _port_header(self) -> list[str]:
        lines = []
        for index, port in enumerate(self.module.ports):
            comma = "," if index < len(self.module.ports) - 1 else ""
            direction = f"{port.direction:<6}"
            lines.append(f"    {direction} wire {_range(port.width)}{port.name}{comma}")
        return lines

    def _parameter_header(self) -> str:
        if not self.module.parameters:
            return ""
        items = ", ".join(
            f"parameter {p.name} = "
            f"{repr(p.value) if isinstance(p.value, str) else p.value}"
            for p in self.module.parameters
        )
        return f" #({items})"

    def _declarations(self) -> list[str]:
        lines = []
        for wire in self.module.wires:
            lines.append(f"    wire {_range(wire.width)}{wire.name};")
        for reg in self.module.regs:
            lines.append(f"    reg  {_range(reg.width)}{reg.name};")
        return lines

    def _assigns(self) -> list[str]:
        return [
            f"    assign {a.target} = {self._render(a.value)};"
            for a in self.module.assigns
        ]

    def _always_block(self, block: AlwaysFF) -> list[str]:
        style = self.module.reset_style
        sensitivity = f"posedge {block.clock}"
        if style == "async":
            sensitivity += f" or posedge {self.module.reset_name}"
        lines = [f"    always @({sensitivity}) begin"]
        body_indent = "        "
        if style == "none":
            for update in block.updates:
                lines.append(self._reg_update_line(update, body_indent))
        else:
            lines.append(f"{body_indent}if ({self.module.reset_name}) begin")
            for update in block.updates:
                reg = next(r for r in self.module.regs if r.name == update.reg)
                lines.append(
                    f"{body_indent}    {reg.name} <= {self._reset_literal(reg)};"
                )
            lines.append(f"{body_indent}end else begin")
            for update in block.updates:
                lines.append(self._reg_update_line(update, body_indent + "    "))
            lines.append(f"{body_indent}end")
        lines.append("    end")
        return lines

    def _reset_literal(self, reg: Reg) -> str:
        """A register's reset literal.

        A zero reset prints as `{width{1'b0}}`: Verilator rejects a sized decimal
        literal wider than its implementation limit, and wide history registers hit
        it. Nonzero resets are only neuron-width initial states.
        """
        if reg.reset_value == 0:
            return f"{{{reg.width}{{1'b0}}}}"
        return f"{reg.width}'d{reg.reset_value}"

    def _reg_update_line(self, update: RegUpdate, indent: str) -> str:
        assignment = f"{update.reg} <= {self._render(update.next_value)};"
        if update.enable is None:
            return f"{indent}{assignment}"
        return f"{indent}if ({self._render(update.enable)}) {assignment}"

    def _instance(self, instance: Instance) -> list[str]:
        lines = []
        header = instance.module
        if instance.parameters:
            rendered = [
                f'"{p.value}"' if isinstance(p.value, str) else str(p.value)
                for p in instance.parameters
            ]
            items = ", ".join(
                f".{p.name}({value})"
                for p, value in zip(instance.parameters, rendered, strict=True)
            )
            header += f" #({items})"
        lines.append(f"    {header} {instance.name} (")
        for index, (port, signal) in enumerate(instance.connections):
            comma = "," if index < len(instance.connections) - 1 else ""
            lines.append(f"        .{port}({signal}){comma}")
        lines.append("    );")
        return lines

    def render(self) -> str:
        # Rendered before assembly, since rendering fills `_hoist_decls` and
        # `_hoist_assigns`.
        assign_lines = self._assigns()
        always_lines: list[str] = []
        for block in self.module.always_blocks:
            always_lines.extend(self._always_block(block))
            always_lines.append("")
        instance_lines: list[str] = []
        for instance in self.module.instances:
            instance_lines.extend(self._instance(instance))
            instance_lines.append("")

        lines = [f"module {self.module.name}{self._parameter_header()} ("]
        lines.extend(self._port_header())
        lines.append(");")
        lines.extend(self._declarations())
        lines.extend(self._hoist_decls)
        if self.module.wires or self.module.regs or self._hoist_decls:
            lines.append("")
        lines.extend(self._hoist_assigns)
        lines.extend(assign_lines)
        if self.module.assigns or self._hoist_assigns:
            lines.append("")
        lines.extend(always_lines)
        lines.extend(instance_lines)
        lines.append("endmodule")
        return "\n".join(lines) + "\n"


def print_module(module: Module) -> str:
    """Render ``module`` as synthesizable Verilog-2005 source."""
    if not module.ports:
        raise NircastError("internal", f"module {module.name!r} has no ports")
    return _Printer(module).render()
