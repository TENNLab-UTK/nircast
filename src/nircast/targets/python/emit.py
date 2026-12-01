"""`PythonPlan` to `build/net.py` + `net.npz` + `net.plan.json`.

A pure function of the plan; nothing here consults a `PopulationGraph`.

The generated module imports only numpy, so it runs on a machine without this
compiler. The timestep body is built once by `_timestep`, parameterized on a `ref`
callable, and rendered into both `run()` and `step()`; a test checks that
`run(x, reset=True)` equals `T` successive `step()` calls bit for bit.

In release mode nothing in the loop allocates: every temporary is preallocated by
``__init__`` and written through ``out=`` / ``+=`` / masked ``copyto``, and ring
windows and gather slices are views. Debug-mode integrality checks do allocate. Each
emitted numpy line has its readable infix form as a comment above it.

A feedthrough-free primitive (output depends on no input, e.g. `--semantics spyx`
`LIF`) with an undelayed self-loop needs its output computed before its own gather
runs, or the gather reads last timestep's `_o_*` buffer. `_sweep` handles this by
splitting the step into `_Population.output_phase` and `state_phase`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path

import numpy as np
from nirx.primitives.expr import ExprNode, Literal, PrimitiveDef
from nirx.primitives.types import DType

from nircast.analysis.recurrence import output_dependencies, primitive_feedthrough
from nircast.targets.python.emitters import EMITTERS
from nircast.targets.python.plan import (
    AnyBlockPlan,
    ArrayRef,
    BlockPlan,
    BoundaryPlan,
    ConvKernel,
    DirectRead,
    ExpandedMatvec,
    MatrixKernel,
    MatvecStep,
    PoolKernel,
    PopulationPlan,
    PostDelayStep,
    PythonPlan,
    ScalarBlockPlan,
    ScalarMatrix,
    ScalarPostDelay,
    ScalarRow,
    ScalarSource,
    SpatialStep,
    WindowGather,
)
from nircast.targets.python.scalar_emitters import SCALAR_EMITTERS, SCALAR_HELPERS

__all__ = ["emit_artifact", "render"]

Ref = Callable[[str], str]


def emit_artifact(plan: PythonPlan, out_dir: Path) -> Path:
    """Write the three files and return the module that was written.

    `net.plan.json` is compiler metadata, not a runtime dependency.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    module = out_dir / "net.py"
    module.write_text(render(plan), encoding="utf-8")
    # `savez`'s signature is `(file, *args, allow_pickle, **kwds)`, so a keyword
    # splat confuses the stubs.
    np.savez(str(out_dir / "net.npz"), **dict(plan.arrays))  # type: ignore[arg-type]
    (out_dir / "net.plan.json").write_text(plan.to_json(), encoding="utf-8")
    return module


# -- names -----------------------------------------------------------------------------


def _array(key: str) -> str:
    """The attribute an ``.npz`` key is bound to. Dots are not identifier characters."""
    return "_w_" + key.replace(".", "_")


def _pointer(ring: str) -> str:
    """The ring's origin index. ``_h_p0_output`` → ``_hp_p0_output``."""
    return ring[:2] + "p" + ring[2:]


def _literal(value: Literal) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    return repr(value)


def _quantize(value: float, frac_bits: int) -> int:
    """Round-to-nearest compile-time quantization, as in `lower.py`.

    Duplicated so this module stays a pure function of the plan.
    """
    return round(value * (1 << frac_bits))


# -- one population's straight-line body -----------------------------------------------


class _Population:
    def __init__(self, plan: PopulationPlan, ref: Ref) -> None:
        self.plan = plan
        self.ref = ref
        self.ast = plan.ast
        self.key = plan.key
        #: 0 under float64 and for a native-integer population, else the
        #: network-wide `--frac-bits` every real-typed value in this AST is scaled by.
        self.frac_bits = plan.frac_bits
        self.homes = {
            self.ast.state_next[name]: f"_s_{self.key}_{name}"
            for name, in_place in plan.commit.items()
            if in_place
        }

    def value(self, value_id: int) -> str:
        """A literal, a leaf's buffer, or the temporary a value is computed into."""
        node = self.ast.values[value_id]
        if node.op == "const":
            assert node.value is not None
            literal = node.value
            if self.frac_bits and node.type is DType.REAL:
                literal = _quantize(literal, self.frac_bits)
            return _literal(literal)
        if node.op == "param":
            return self.ref(f"_pm_{self.key}_{node.name}")
        if node.op == "state_in":
            return self.ref(f"_s_{self.key}_{node.name}")
        if node.op == "input":
            return self.ref(f"_g_{self.key}_{node.name}")
        if node.op == "rng":
            name = f"_x_{self.key}_{node.index}"
            return f"{self.ref(name)}[self.{_pointer(name)}]"
        return self.ref(self.homes.get(value_id, f"_t_{self.key}_{value_id}"))

    def readable(self, value_id: int, budget: int = 2) -> str:
        """The infix spelling for the annotation comment, depth-limited."""
        node = self.ast.values[value_id]
        if node.op == "const":
            assert node.value is not None
            return _literal(node.value)
        if node.op in {"param", "state_in", "input"}:
            return str(node.name)
        if node.op == "rng":
            return f"xi{node.index}"
        if budget == 0:
            return "..."
        parts = [self.readable(arg, budget - 1) for arg in node.args]
        if node.op == "select":
            return f"{parts[1]} if {parts[0]} else {parts[2]}"
        emitter = EMITTERS.get(node.op)
        if emitter is not None and emitter.infix and len(parts) == 2:
            return f"({parts[0]} {emitter.infix} {parts[1]})"
        return f"{node.op}({', '.join(parts)})"

    def body(self) -> list[str]:
        lines: list[str] = []
        # Chunked pre-draw: refill only at the top of a chunk. The pointer starts (and
        # restarts after `reset()`) at 0, so the first timestep always refills. Every
        # read this timestep indexes the same row via `self.<pointer>`, so the advance
        # happens at the end of this method.
        for tap in range(self.plan.rng_taps):
            name = f"_x_{self.key}_{tap}"
            generator = self.ref(f"_rng_{self.key}_{tap}")
            pointer = f"self.{_pointer(name)}"
            lines.append(f"if {pointer} == 0:")
            lines.append(f"    {generator}.random(out={self.ref(name)})")

        for value_id, node in enumerate(self.ast.values):
            if not node.args:
                continue
            lines.append(f"# {self.value(value_id)} = {self.readable(value_id)}")
            lines.extend(self._call(value_id, node))

        for name, in_place in sorted(self.plan.commit.items()):
            if in_place:
                continue
            lines.append(f"# commit {name}: read after it is written, so it shadows")
            lines.append(
                f"np.copyto({self.ref(f'_s_{self.key}_{name}')}, "
                f"{self.value(self.ast.state_next[name])})"
            )

        # Saturating registers, clipped in place after every state is finalized and
        # before anything reads it. An output port aliasing the register
        # (`self.output = self.v`) reads the buffer, so it sees the saturated value,
        # as a hardware register would.
        for name, (lo, hi) in sorted(self.plan.state_clip.items()):
            register = self.ref(f"_s_{self.key}_{name}")
            lines.append(f"np.clip({register}, {_literal(lo)}, {_literal(hi)}, "
                          f"out={register})")

        for port in sorted(self.plan.out_ports):
            lines.append(
                f"np.copyto({self.ref(f'_o_{self.key}_{port}')}, "
                f"{self.value(self.ast.output_values[port])})"
            )
        if self.ast.fired is not None:
            lines.append(
                f"np.copyto({self.ref(f'_f_{self.key}')}, {self.value(self.ast.fired)})"
            )
        for tap in range(self.plan.rng_taps):
            pointer = f"self.{_pointer(f'_x_{self.key}_{tap}')}"
            lines.append(f"{pointer} = ({pointer} + 1) % {self.plan.rng_chunk}")
        return lines

    def output_phase(self) -> list[str]:
        """The rng refill and the statements that compute the output ports and
        `fired`, plus the copies into `_o_*`/`_f_*`; nothing that reads gathered input.

        `_sweep` runs this before an undelayed self-loop's gather for a feedthrough-free
        primitive (checked by `_sweep`, not here), so the gather sees this timestep's
        output. It is safe in general: a feedthrough-free primitive's output cannot
        alias `state_next`, so nothing skipped here (state commits, `state_clip`)
        affects the values computed.
        """
        lines: list[str] = []
        for tap in range(self.plan.rng_taps):
            name = f"_x_{self.key}_{tap}"
            generator = self.ref(f"_rng_{self.key}_{tap}")
            pointer = f"self.{_pointer(name)}"
            lines.append(f"if {pointer} == 0:")
            lines.append(f"    {generator}.random(out={self.ref(name)})")

        needed = output_dependencies(self.ast)
        for value_id, node in enumerate(self.ast.values):
            if not node.args or value_id not in needed:
                continue
            lines.append(f"# {self.value(value_id)} = {self.readable(value_id)}")
            lines.extend(self._call(value_id, node))

        for port in sorted(self.plan.out_ports):
            lines.append(
                f"np.copyto({self.ref(f'_o_{self.key}_{port}')}, "
                f"{self.value(self.ast.output_values[port])})"
            )
        if self.ast.fired is not None:
            lines.append(
                f"np.copyto({self.ref(f'_f_{self.key}')}, {self.value(self.ast.fired)})"
            )
        return lines

    def state_phase(self) -> list[str]:
        """The rest of `body()` after `output_phase`: the remaining statements, state
        commits and `state_clip`. Reads gathered input, so `_sweep` runs it after the
        gather."""
        lines: list[str] = []
        needed = output_dependencies(self.ast)
        for value_id, node in enumerate(self.ast.values):
            if not node.args or value_id in needed:
                continue
            lines.append(f"# {self.value(value_id)} = {self.readable(value_id)}")
            lines.extend(self._call(value_id, node))

        for name, in_place in sorted(self.plan.commit.items()):
            if in_place:
                continue
            lines.append(f"# commit {name}: read after it is written, so it shadows")
            lines.append(
                f"np.copyto({self.ref(f'_s_{self.key}_{name}')}, "
                f"{self.value(self.ast.state_next[name])})"
            )

        for name, (lo, hi) in sorted(self.plan.state_clip.items()):
            register = self.ref(f"_s_{self.key}_{name}")
            lines.append(f"np.clip({register}, {_literal(lo)}, {_literal(hi)}, "
                          f"out={register})")

        for tap in range(self.plan.rng_taps):
            pointer = f"self.{_pointer(f'_x_{self.key}_{tap}')}"
            lines.append(f"{pointer} = ({pointer} + 1) % {self.plan.rng_chunk}")
        return lines

    def _call(self, value_id: int, node: ExprNode) -> list[str]:
        emitter = EMITTERS[node.op]
        out = self.value(value_id)
        args = [self.value(arg) for arg in node.args]

        if (
            node.op == "mul"
            and self.frac_bits
            and node.type is DType.REAL
            and all(self.ast.values[arg].type is DType.REAL for arg in node.args)
        ):
            # Truncating multiply: two scale-`f` operands give a scale-`2f` product,
            # so one floor shift (`np.right_shift`) returns it to scale `f`. Runtime
            # values truncate; compile-time constants round (in `value()`). Range
            # inference (`_check_multiply_widths`) proved the raw product fits
            # `int64`, so it can be computed straight into `out`.
            return [
                f"np.multiply({args[0]}, {args[1]}, out={out})",
                f"np.right_shift({out}, {self.frac_bits}, out={out})",
            ]
        if emitter.form == "select":
            # Both halves are masked, so the result buffer may alias an arm, as in
            # `self.v = v_reset if fired else self.v` written in place.
            mask = self.ref(f"_c_{self.key}_{value_id}")
            return [
                f"np.logical_not({args[0]}, out={mask})",
                f"np.copyto({out}, {args[1]}, where={args[0]})",
                f"np.copyto({out}, {args[2]}, where={mask})",
            ]
        if emitter.form == "clip":
            return [f"np.clip({args[0]}, {args[1]}, {args[2]}, out={out})"]
        if emitter.form == "real_to_int":
            pad = self.ref(f"_c_{self.key}_{value_id}")
            return [
                f"np.{emitter.numpy}({args[0]}, out={pad})",
                f'np.copyto({out}, {pad}, casting="unsafe")',
            ]
        if emitter.form == "sigmoid":
            # exp(-logaddexp(0, -x)): stable over the whole range, and chains through
            # the result buffer without scratch.
            return [
                f"np.negative({args[0]}, out={out})",
                f"np.logaddexp(0.0, {out}, out={out})",
                f"np.negative({out}, out={out})",
                f"np.exp({out}, out={out})",
            ]
        return [f"np.{emitter.numpy}({', '.join(args)}, out={out})"]


# -- the scalar strategy ---------------------------------------------------------------


class _SourceCache:
    """Loads each `(buffer, window depth)` once per batch column, and remembers it.

    A load's fixed cost (~0.12 us) dwarfs its per-element cost (~4.5 ns) at the widths
    where scalar is chosen, so two blocks reading one population at one depth share a
    load.
    """

    def __init__(self, ref: Ref) -> None:
        self.ref = ref
        self.lines: list[str] = []
        self._names: dict[tuple[str, int], str] = {}

    def name(self, source: ScalarSource) -> str:
        key = (source.buffer, source.window_depth)
        existing = self._names.get(key)
        if existing is not None:
            return existing
        local = f"_zl{len(self._names)}"
        self._names[key] = local
        buffer = self.ref(source.buffer)
        if source.kind == "buffer":
            self.lines.append(f"{local} = {buffer}[:, _b].tolist()")
        else:
            # The doubled ring makes the window contiguous from any origin, so the
            # reshape is a view and the flat index is `d * n + j`, as in the array
            # kernel.
            pointer = f"self.{_pointer(source.buffer)}"
            span = source.window_depth + 1
            self.lines.append(
                f"{local} = {buffer}[{pointer}:{pointer} + {span}]"
                f".reshape({span * source.n}, -1)[:, _b].tolist()"
            )
        return local


def _terms(row: ScalarRow, source: str, dtype: str, frac_bits: int = 0) -> str:
    """One output element as a Python expression, weights specialized.

    A unit weight emits no multiply and a weight of -1 emits a negation.

    Under `fixed<w,f>` (``frac_bits > 0``) every term must sit at scale `2f` for the
    truncating shift, so the `|weight| == 1` shortcut is disabled (a quantized weight of
    1 means a real weight of `2^-f`). The shift applies to the term sum only; the bias,
    quantized at scale `f`, is added after it.
    """
    parts: list[str] = []
    for index, weight in row.terms:
        element = f"{source}[{index}]"
        if not frac_bits and weight == 1:
            parts.append(element)
        elif not frac_bits and weight == -1:
            parts.append(f"-{element}")
        else:
            parts.append(f"{_literal(weight)} * {element}")
    if not frac_bits:
        if row.bias is not None:
            parts.append(_literal(row.bias))
        if not parts:
            # The input-less neuron: the empty sum is zero.
            return _zero(dtype)
        return " + ".join(parts).replace("+ -", "- ")
    if not parts:
        return _literal(row.bias) if row.bias is not None else _zero(dtype)
    summed = f"(({' + '.join(parts).replace('+ -', '- ')}) >> {frac_bits})"
    return f"{summed} + {_literal(row.bias)}" if row.bias is not None else summed


class _Scalar:
    """Scalar gathers and scalar population bodies."""

    def __init__(self, plan: PythonPlan, ref: Ref, debug: bool) -> None:
        self.plan = plan
        self.ref = ref
        self.debug = debug
        self.dtypes = {buffer.name: buffer.dtype for buffer in plan.buffers}

    # -- gathers -------------------------------------------------------------------

    def gather(
        self,
        target: str,
        n: int,
        blocks: list[ScalarBlockPlan],
        cache: _SourceCache,
        prefix: str,
    ) -> list[str]:
        """Sum every block into one port, into `n` locals."""
        dtype = self.dtypes.get(target, "float64")
        zero = _zero(dtype)
        lines: list[str] = []
        assigned: set[int] = set()
        for block in blocks:
            lines.append(
                f"# {block.key}: {block.src}:{block.src_port} -> {block.dst_port}"
            )
            source = cache.name(block.source)
            # The last stage writes the accumulators directly instead of building an
            # `n`-element list first.
            stages = list(block.stages)
            final = stages.pop() if stages else None
            for stage in stages:
                if isinstance(stage, ScalarMatrix):
                    source = self._matrix(stage, source, block, lines)
                else:
                    source = self._post_delay(stage, source, block, lines)
            if isinstance(final, ScalarMatrix):
                values = [
                    _terms(row, source, dtype, final.frac_bits) for row in final.rows
                ]
            else:
                if final is not None:
                    source = self._post_delay(final, source, block, lines)
                values = [f"{source}[{row}]" for row in range(block.n_out)]

            for row in range(block.n_out):
                slot = block.dst_offset + row
                local = f"{prefix}{slot}"
                value = values[row]
                if slot in assigned:
                    if value != zero:
                        lines.append(f"{local} += {value}")
                else:
                    lines.append(f"{local} = {value}")
                    assigned.add(slot)
        for slot in range(n):
            if slot not in assigned:
                lines.append(f"{prefix}{slot} = {zero}")
        narrowing = any(block.narrowing for block in blocks)
        lines.extend(self._integrality_check(blocks, n, prefix))
        if narrowing:
            # Round to nearest in every mode: in release there is no debug check, and
            # the plain assignment below would truncate a fraction toward zero.
            # `round()` is a no-op on integral values. The local is rebound because the
            # inlined step reads `{prefix}{i}` directly, not the buffer.
            for i in range(n):
                lines.append(f"{prefix}{i} = round({prefix}{i})")
        lines.append(
            f"{self.ref(target)}[:, _b] = {_tuple(prefix + str(i) for i in range(n))}"
        )
        return lines

    def _matrix(
        self,
        stage: ScalarMatrix,
        source: str,
        block: ScalarBlockPlan,
        lines: list[str],
    ) -> str:
        """One unrolled matrix stage into a fresh list of locals."""
        local = f"_zm{block.key}_{len(lines)}"
        rows = ", ".join(
            _terms(row, source, block.dtype, stage.frac_bits) for row in stage.rows
        )
        lines.append(f"{local} = [{rows}]")
        return local

    def _post_delay(
        self,
        stage: ScalarPostDelay,
        source: str,
        block: ScalarBlockPlan,
        lines: list[str],
    ) -> str:
        """The `post` residue: the scalar stage that round-trips through numpy.

        The ring is a numpy buffer like every history, so this stage pays two stores and
        a load. Written twice, span apart, so the window is contiguous from any origin.
        """
        ring = self.ref(stage.buffer)
        pointer = f"self.{_pointer(stage.buffer)}"
        span = stage.depth + 1
        values = _tuple(f"{source}[{i}]" for i in range(stage.n))
        lines.append(f"{ring}[{pointer}, :, _b] = {values}")
        lines.append(f"{ring}[{pointer} + {span}, :, _b] = {values}")
        window = f"_zd{block.key}_{len(lines)}"
        lines.append(
            f"{window} = {ring}[{pointer}:{pointer} + {span}]"
            f".reshape({span * stage.n}, -1)[:, _b].tolist()"
        )
        local = f"{window}_r"
        picked = ", ".join(
            f"{window}[{depth * stage.n + index}]"
            for index, depth in enumerate(stage.depths)
        )
        lines.append(f"{local} = [{picked}]")
        return local

    def _integrality_check(
        self, blocks: list[ScalarBlockPlan], n: int, prefix: str
    ) -> list[str]:
        """Debug check: a value reaching an `int` port must be an integer.

        Checked at the port, where plain assignment would silently truncate a fraction;
        the reference raises `error[non-integral-source]`. Debug-only because `mode`
        gates checks, not numerics; release mode rounds in `gather` instead.
        """
        if not self.debug or not any(block.narrowing for block in blocks):
            return []
        block = blocks[0]
        port = f"{block.dst}:{block.dst_port}"
        values = _tuple(f"{prefix}{i}" for i in range(n))
        return [
            f"if any(_zv != int(_zv) for _zv in {values}):",
            f"    raise ValueError({port!r} + ' error[non-integral-source]: received "
            f"a fractional value')",
        ]

    # -- a population body ---------------------------------------------------------

    def population(
        self,
        population: PopulationPlan,
        into: dict[tuple[str, str], list[AnyBlockPlan]],
    ) -> list[str]:
        key = population.key
        lines: list[str] = []
        # Drawn once per timestep as an `(N, B)` block from the same chunked buffer and
        # position as array mode, so the random stream does not depend on strategy.
        # The pointer advances once per timestep, after the `for _b` loop.
        for tap in range(population.rng_taps):
            name = f"_x_{key}_{tap}"
            generator = self.ref(f"_rng_{key}_{tap}")
            pointer = f"self.{_pointer(name)}"
            lines.append(f"if {pointer} == 0:")
            lines.append(f"    {generator}.random(out={self.ref(name)})")

        cache = _SourceCache(self.ref)
        inner: list[str] = []
        # As in `_sweep`: a feedthrough-free primitive with an undelayed self-loop
        # writes its output for this batch column before the gathers read it. The
        # full body below recomputes that output (it depends on no input) and the
        # states.
        self_loop = any(
            isinstance(block, ScalarBlockPlan)
            and block.src == population.id
            and block.delay_kind == "none"
            for port in population.in_ports
            for block in into.get((population.id, port), [])
        )
        output_first = (
            self._body(population, output_only=True)
            if self_loop and not primitive_feedthrough(population.ast)
            else []
        )
        for port in sorted(population.in_ports):
            blocks = [
                block
                for block in into.get((population.id, port), [])
                if isinstance(block, ScalarBlockPlan)
            ]
            inner.extend(
                self.gather(
                    f"_g_{key}_{port}",
                    population.n,
                    blocks,
                    cache,
                    f"_zg{key}_{port}_",
                )
            )
        inner.extend(self._body(population))
        lines.append("for _b in range(B):")
        lines.extend(_indent(output_first + cache.lines + inner, 4))
        for tap in range(population.rng_taps):
            pointer = f"self.{_pointer(f'_x_{key}_{tap}')}"
            lines.append(f"{pointer} = ({pointer} + 1) % {population.rng_chunk}")
        return lines

    def boundary(
        self,
        boundary: BoundaryPlan,
        into: dict[tuple[str, str], list[AnyBlockPlan]],
    ) -> list[str]:
        cache = _SourceCache(self.ref)
        blocks = [
            block
            for block in into.get((boundary.name, "input"), [])
            if isinstance(block, ScalarBlockPlan)
        ]
        inner = self.gather(
            f"_g_{boundary.key}",
            boundary.n,
            blocks,
            cache,
            f"_zb{boundary.key}_",
        )
        return ["for _b in range(B):", *_indent(cache.lines + inner, 4)]

    def _body(
        self, population: PopulationPlan, *, output_only: bool = False
    ) -> list[str]:
        """The neuron update, unrolled, in plain Python floats.

        ``output_only``: only `output_dependencies(ast)` and the `_o_*`/`_f_*` writes,
        with no state written (the output-first half `population` runs before the
        gathers of a feedthrough-free primitive with an undelayed self-loop).

        Neuron-major, so only one neuron's values are live at a time.

        Single-use values are inlined into their consumer, so a select arm used only by
        that select becomes part of the conditional and a Python `if` skips the untaken
        arm. A single-use value is moved, not copied, so the source stays linear in the
        AST.
        """
        ast = population.ast
        key = population.key
        n = population.n
        lines: list[str] = []

        for decl in ast.state:
            leaf = _leaf_id(ast, "state_in", decl.name)
            if leaf is None:
                continue
            names = _unpack(f"_zv{leaf}_{{}}", n)
            register = self.ref(f"_s_{key}_{decl.name}")
            lines.append(f"{names} = {register}[:, _b].tolist()")
        for tap in range(ast.rng_taps):
            leaf = _leaf_id(ast, "rng", tap)
            if leaf is None:  # pragma: no cover - a tap with no reader cannot exist
                continue
            names = _unpack(f"_zv{leaf}_{{}}", n)
            name = f"_x_{key}_{tap}"
            pointer = f"self.{_pointer(name)}"
            lines.append(f"{names} = {self.ref(name)}[{pointer}][:, _b].tolist()")

        uses = _use_counts(ast)
        # Saturating registers, applied to the expression of the clipped state's
        # `state_next` value (scalar mode has no buffer until the end of the neuron
        # loop). Every reader of that value, including an aliasing output port, sees
        # the clamped text via `text[value_id]`.
        clip_by_value = {
            ast.state_next[name]: bound for name, bound in population.state_clip.items()
        }
        state_text: dict[str, list[str]] = {decl.name: [] for decl in ast.state}
        output_text: dict[str, list[str]] = {port: [] for port in population.out_ports}
        fired_text: list[str] = []

        frac_bits = population.frac_bits
        needed = output_dependencies(ast) if output_only else None
        if output_only:
            state_text = {}
        for index in range(n):
            text: dict[int, str] = {}
            for value_id, node in enumerate(ast.values):
                if needed is not None and value_id not in needed:
                    continue
                if not node.args:
                    text[value_id] = self._leaf(population, node, value_id, index)
                    continue
                if (
                    node.op == "mul"
                    and frac_bits
                    and node.type is DType.REAL
                    and all(ast.values[a].type is DType.REAL for a in node.args)
                ):
                    # The truncating multiply from `_Population._call`: floor via `>>`.
                    # Only compile-time constants round (see `_leaf`).
                    a, b = (text[arg] for arg in node.args)
                    rendered = f"(({a} * {b}) >> {frac_bits})"
                else:
                    emitter = SCALAR_EMITTERS[node.op]
                    rendered = emitter.template.format(
                        *(text[argument] for argument in node.args)
                    )
                if value_id in clip_by_value:
                    lo, hi = clip_by_value[value_id]
                    rendered = (
                        f"min(max({rendered}, {_literal(lo)}), {_literal(hi)})"
                    )
                if uses[value_id] == 1:
                    text[value_id] = rendered
                else:
                    local = f"_zv{value_id}_{index}"
                    lines.append(f"{local} = {rendered}")
                    text[value_id] = local
            for name in state_text:
                state_text[name].append(text[ast.state_next[name]])
            for port in output_text:
                output_text[port].append(text[ast.output_values[port]])
            if ast.fired is not None:
                fired_text.append(text[ast.fired])

        for name, values in sorted(state_text.items()):
            lines.append(
                f"{self.ref(f'_s_{key}_{name}')}[:, _b] = {_tuple(values)}"
            )
        for port, values in sorted(output_text.items()):
            lines.append(
                f"{self.ref(f'_o_{key}_{port}')}[:, _b] = {_tuple(values)}"
            )
        if fired_text:
            lines.append(f"{self.ref(f'_f_{key}')}[:, _b] = {_tuple(fired_text)}")
        return lines

    def _leaf(
        self, population: PopulationPlan, node: ExprNode, value_id: int, index: int
    ) -> str:
        if node.op == "const":
            assert node.value is not None
            literal = node.value
            if population.frac_bits and node.type is DType.REAL:
                literal = _quantize(literal, population.frac_bits)
            return _literal(literal)
        if node.op == "param":
            # Inlined, so the array leaves the `.npz`. A real-valued param under
            # fixed<w,f> was already quantized in `lower.py`.
            values = population.scalar_params[str(node.name)]
            return _literal(values[index])
        if node.op == "input":
            return f"_zg{population.key}_{node.name}_{index}"
        # `state_in` and `rng` were unpacked into locals above.
        return f"_zv{value_id}_{index}"


def _unpack(pattern: str, n: int) -> str:
    """`a, b, c`, with the trailing comma a one-element unpack needs."""
    names = ", ".join(pattern.format(index) for index in range(n))
    return names + "," if n == 1 else names


def _tuple(values: object) -> str:
    items = list(values)  # type: ignore[call-overload]
    inner = ", ".join(items)
    return f"({inner},)" if len(items) == 1 else f"({inner})"


def _leaf_id(ast: PrimitiveDef, op: str, name: object) -> int | None:
    for index, node in enumerate(ast.values):
        if node.op != op:
            continue
        if op == "rng" and node.index == name:
            return index
        if op != "rng" and node.name == name:
            return index
    return None


def _use_counts(ast: PrimitiveDef) -> dict[int, int]:
    """How many places read each value, counting the roots that end the timestep.

    A value read exactly once can be inlined into that reader; anything else needs a
    local, because inlining it twice would evaluate it twice.
    """
    counts = dict.fromkeys(range(len(ast.values)), 0)
    for node in ast.values:
        for argument in node.args:
            counts[argument] += 1
    for target in ast.state_next.values():
        counts[target] += 1
    for target in ast.output_values.values():
        counts[target] += 1
    if ast.fired is not None:
        counts[ast.fired] += 1
    return counts


def _scalar_helpers(plan: PythonPlan) -> list[str]:
    """Helper definitions the artifact needs, in a stable order."""
    needed: set[str] = set()
    for population in plan.populations:
        if population.selection.strategy != "scalar":
            continue
        for node in population.ast.values:
            emitter = SCALAR_EMITTERS.get(node.op)
            if emitter is not None and emitter.uses:
                needed.add(emitter.uses)
    return [SCALAR_HELPERS[name] for name in sorted(needed)]


def _uses_scalar(plan: PythonPlan) -> bool:
    return any(
        population.selection.strategy == "scalar" for population in plan.populations
    ) or any(
        boundary.selection is not None and boundary.selection.strategy == "scalar"
        for boundary in plan.boundaries
    )


# -- blocks ----------------------------------------------------------------------------


class _Blocks:
    def __init__(self, plan: PythonPlan, ref: Ref, debug: bool) -> None:
        self.plan = plan
        self.ref = ref
        self.debug = debug
        self.rows = {buffer.name: buffer.shape[0] for buffer in plan.buffers}
        self.dtypes = {buffer.name: buffer.dtype for buffer in plan.buffers}

    def gather(self, target: str, n: int, blocks: list[BlockPlan]) -> list[str]:
        """Sum every block into one port (NIR sums edges into a port)."""
        # The zero must be in the buffer's dtype: `np.copyto(bool_buf, 0)` raises,
        # since an int scalar is not `same_kind` with a boolean.
        zero = _zero(self.dtypes.get(target, "float64"))
        lines = [f"np.copyto({self.ref(target)}, {zero})"]
        for block in blocks:
            lines.extend(self._block(block, self.ref(target), n))
        return lines

    def _block(self, block: BlockPlan, target: str, n: int) -> list[str]:
        lines = [f"# {block.key}: {block.src}:{block.src_port} -> {block.dst_port}"]
        source = self._read(block, lines)
        for step in block.steps:
            source = self._step(block, step, source, lines)

        slot = target
        if block.dst_offset or block.n_out != n:
            slot = f"{target}[{block.dst_offset}:{block.dst_offset + block.n_out}]"

        if _narrowing(block):
            if block.result is not None and source != self.ref(block.result):
                lines.append(f"np.copyto({self.ref(block.result)}, {source})")
                source = self.ref(block.result)
            lines.extend(self._integrality_check(block, source))
            # Round to nearest in every mode before the unsafe cast, which would
            # otherwise truncate a fraction toward zero. In place on `block.result`,
            # which is block-private, so no other reader sees it. Matches every other
            # real-to-int conversion in this target; a no-op on integral values.
            lines.append(f"np.rint({source}, out={source})")
            lines.append(f'np.add({slot}, {source}, out={slot}, casting="unsafe")')
        else:
            lines.append(f"np.add({slot}, {source}, out={slot})")
        return lines

    def _integrality_check(self, block: BlockPlan, source: str) -> list[str]:
        """Debug check: a value reaching an `int` port must be an integer.

        The reference raises here too (`error[non-integral-source]`). Debug-only because
        `mode` gates checks, not numerics, and because the check allocates (`np.rint`
        without `out=`, since ``source`` is still compared afterwards). Weights were
        proved integral at compile time, so only a non-integral source can fire it.
        """
        if not self.debug:
            return []
        port = f"{block.dst}:{block.dst_port}"
        return [
            f"if not np.array_equal({source}, np.rint({source})):",
            f"    raise ValueError({port!r} + ' error[non-integral-source]: received "
            f"a fractional value')",
        ]

    # -- the source read -----------------------------------------------------------

    def _read(self, block: BlockPlan, lines: list[str]) -> str:
        read = block.read
        if isinstance(read, DirectRead):
            source = self.ref(read.source)
            if read.offset or read.n != self.rows.get(read.source):
                return f"{source}[{read.offset}:{read.offset + read.n}]"
            return source
        if isinstance(read, WindowGather):
            return self._window(read, lines)
        assert isinstance(read, ExpandedMatvec)
        window = self._window_slice(read.ring, read.window_depth)
        rows = (read.window_depth + 1) * read.n_src
        self._matvec(read.kernel, f"{window}.reshape({rows}, -1)", read.out, lines)
        return self.ref(read.out)

    def _window_slice(self, ring: str, depth: int) -> str:
        """A contiguous view from the moving origin of the doubled buffer.

        Slot ``d`` is the frame from ``t - d``. Doubling removes the modulo: the origin
        never runs off the end of the array.
        """
        # Pointers stay attributes in both renderings. They are the only per-timestep
        # state the loop mutates, and binding them as locals in `run` would need a
        # write-back that the two wrappers could get out of sync on.
        pointer = f"self.{_pointer(ring)}"
        return f"{self.ref(ring)}[{pointer}:{pointer} + {depth + 1}]"

    def _window(self, read: WindowGather, lines: list[str]) -> str:
        window = self._window_slice(read.ring, read.window_depth)
        if read.uniform_depth is not None:
            source = f"{window}[{read.uniform_depth}]"
            if read.offset or read.n != self.rows.get(read.ring.replace("_h_", "_o_")):
                return f"{source}[{read.offset}:{read.offset + read.n}]"
            return source
        assert read.index is not None and read.out is not None
        rows = (read.window_depth + 1) * read.n
        lines.append(
            f"np.take({window}.reshape({rows}, -1), "
            f"{self.ref(_array(read.index.key))}, axis=0, out={self.ref(read.out)})"
        )
        return self.ref(read.out)

    # -- the pipeline --------------------------------------------------------------

    def _step(
        self,
        block: BlockPlan,
        step: MatvecStep | PostDelayStep | SpatialStep,
        source: str,
        lines: list[str],
    ) -> str:
        if isinstance(step, MatvecStep):
            self._matvec(step.kernel, source, step.out, lines)
            return self.ref(step.out)
        if isinstance(step, SpatialStep):
            if isinstance(step.kernel, ConvKernel):
                self._conv(step.kernel, source, step.out, lines)
            else:
                self._pool(step.kernel, source, step.out, lines)
            return self.ref(step.out)
        return self._post_delay(step, source, lines)

    def _post_delay(
        self, step: PostDelayStep, source: str, lines: list[str]
    ) -> str:
        """The `post` residue: the block buffers its own currents.

        The ring belongs to the block because nothing else computes the delayed value
        (this block's matrix output).
        """
        ring = self.ref(step.buffer)
        pointer = f"self.{_pointer(step.buffer)}"
        span = step.depth + 1
        lines.append(f"np.copyto({ring}[{pointer}], {source})")
        lines.append(f"np.copyto({ring}[{pointer} + {span}], {source})")
        window = f"{ring}[{pointer}:{pointer} + {span}]"
        if step.uniform_depth is not None:
            return f"{window}[{step.uniform_depth}]"
        assert step.index is not None and step.out is not None
        lines.append(
            f"np.take({window}.reshape({span * step.n}, -1), "
            f"{self.ref(_array(step.index.key))}, axis=0, out={self.ref(step.out)})"
        )
        return self.ref(step.out)

    def _matvec(
        self, kernel: MatrixKernel, source: str, out: str, lines: list[str]
    ) -> None:
        target = self.ref(out)
        if kernel.selection.strategy == "dense":
            assert kernel.weight is not None
            weight = self.ref(_array(kernel.weight.key))
            lines.append(f"np.matmul({weight}, {source}, out={target})")
        else:
            # Each op accepts `out=`. The gathered columns and their products share
            # one buffer: `(nnz, 1)` weights broadcast elementwise over `(nnz, B)`.
            assert kernel.indices is not None and kernel.data is not None
            assert kernel.offsets is not None and kernel.scratch is not None
            scratch = self.ref(kernel.scratch)
            lines.append(
                f"np.take({source}, {self.ref(_array(kernel.indices.key))}, "
                f"axis=0, out={scratch})"
            )
            lines.append(
                f"np.multiply({scratch}, {self.ref(_array(kernel.data.key))}, "
                f"out={scratch})"
            )
            lines.append(
                f"np.add.reduceat({scratch}, {self.ref(_array(kernel.offsets.key))}, "
                f"axis=0, out={target})"
            )
        if kernel.frac_bits:
            # Truncating shift for the row's accumulated sum: scale-`f` weights times
            # scale-`f` sources accumulate at scale `2f`, so one shift returns to
            # scale `f` before the bias (quantized at scale `f`) is added.
            # `_check_matrix_widths` proved the sum fits `int64` at this width.
            lines.append(f"np.right_shift({target}, {kernel.frac_bits}, out={target})")
        if kernel.bias is not None:
            bias = self.ref(_array(kernel.bias.key))
            lines.append(f"np.add({target}, {bias}, out={target})")

    # -- structural nodes: convolution and pooling -------------------------------

    def _conv(
        self, kernel: ConvKernel, source: str, out: str, lines: list[str]
    ) -> None:
        """im2col + GEMM, for 1-D or 2-D by ``len(kernel.kernel_size)``.

        Padding is copied into the padded buffer's interior every timestep; the border
        is zeroed once in `__init__` and never written again. Each tap position is one
        strided view (stride and dilation fold into the slice) copied into its row-block
        of the im2col buffer. Per-tap copies are used because `sliding_window_view` has
        no dilation argument. The GEMM runs once per group: PyTorch's grouped weight
        layout is contiguous per group, so the pre-flattened weight and the im2col
        buffer both slice by row range.

        Under `fixed<w,f>`, the weight is quantized to scale `f`, so each group's GEMM
        accumulates at scale `2f` into disjoint rows of the output. One truncating shift
        after all groups returns the buffer to scale `f`, then the scale-`f` bias is
        added.
        """
        channels_in = kernel.in_shape[0]
        channels_out = kernel.out_shape[0]
        in_spatial = kernel.in_shape[1:]
        out_spatial = kernel.out_shape[1:]
        taps = int(np.prod(kernel.kernel_size))
        per_group_in = channels_in // kernel.groups
        per_group_out = channels_out // kernel.groups
        rows_per_group = per_group_in * taps

        padded = self.ref(kernel.padded)
        im2col = self.ref(kernel.im2col)
        weight = self.ref(_array(kernel.weight.key))
        target = self.ref(out)

        src_view = f"{source}.reshape({channels_in}, {_dims(in_spatial)}, -1)"
        interior = ", ".join(
            f"{lo}:{lo + dim}"
            for dim, (lo, _hi) in zip(in_spatial, kernel.padding, strict=True)
        )
        lines.append(f"np.copyto({padded}[:, {interior}, :], {src_view})")

        expanded = (
            f"{im2col}.reshape({channels_in}, {_dims(kernel.kernel_size)}, "
            f"{_dims(out_spatial)}, -1)"
        )
        for tap in _tap_positions(kernel.kernel_size):
            tap_index = ", ".join(str(t) for t in tap)
            window = ", ".join(
                f"{t * dilation}:{t * dilation + o * stride}:{stride}"
                for t, dilation, o, stride in zip(
                    tap, kernel.dilation, out_spatial, kernel.stride, strict=True
                )
            )
            lines.append(
                f"np.copyto({expanded}[:, {tap_index}, :, :], "
                f"{padded}[:, {window}, :])"
            )

        im2col_2d = f"{im2col}.reshape({channels_in * taps}, -1)"
        target_2d = f"{target}.reshape({channels_out}, -1)"
        for group in range(kernel.groups):
            w_slice = i_slice = o_slice = ""
            if kernel.groups > 1:
                lo_out, hi_out = group * per_group_out, (group + 1) * per_group_out
                lo_in, hi_in = group * rows_per_group, (group + 1) * rows_per_group
                w_slice = f"[{lo_out}:{hi_out}, :]"
                i_slice = f"[{lo_in}:{hi_in}, :]"
                o_slice = f"[{lo_out}:{hi_out}, :]"
            lines.append(
                f"np.matmul({weight}{w_slice}, {im2col_2d}{i_slice}, "
                f"out={target_2d}{o_slice})"
            )
        if kernel.frac_bits:
            # As in `_matvec`: each group accumulates at scale `2f`, and
            # `_check_matrix_widths` proved the result fits `int64` at this width.
            lines.append(f"np.right_shift({target}, {kernel.frac_bits}, out={target})")
        if kernel.bias is not None:
            bias = self.ref(_array(kernel.bias.key))
            lines.append(f"np.add({target}, {bias}, out={target})")

    def _pool(
        self, kernel: PoolKernel, source: str, out: str, lines: list[str]
    ) -> None:
        """Sum (or mean) over each window, by per-tap accumulation.

        Each tap's strided view is added directly into a zeroed output; with no weight,
        an im2col buffer would be wasted. The `AvgPool2d` divisor is the full kernel
        area, padding included (`count_include_pad=True`).

        `SumPool2dStage` is exact in any dtype. `AvgPool2dStage` under `float64`
        multiplies by the reciprocal. Under an integer dtype (native or `fixed<w,f>`;
        the divisor is independent of `frac_bits`), the unsafe cast would truncate, so
        it uses round-to-nearest, ties away from zero, integer division:
        ``sign(S) * ((|S|*2 + K) // (2*K))`` for divisor ``K``. The sign goes to
        `kernel.sign` first because `np.abs` then overwrites `target` in place.
        `_check_matrix_widths` bounds the sum before division, not the doubled
        intermediate; at the default `--max-width` of 32 the extra bit is far from
        `int64`'s limit.
        """
        channels = kernel.in_shape[0]
        in_spatial = kernel.in_shape[1:]
        out_spatial = kernel.out_shape[1:]

        padded = self.ref(kernel.padded)
        target = self.ref(out)

        src_view = f"{source}.reshape({channels}, {_dims(in_spatial)}, -1)"
        interior = ", ".join(
            f"{lo}:{lo + dim}"
            for dim, (lo, _hi) in zip(in_spatial, kernel.padding, strict=True)
        )
        lines.append(f"np.copyto({padded}[:, {interior}, :], {src_view})")

        target_view = f"{target}.reshape({channels}, {_dims(out_spatial)}, -1)"
        lines.append(f"np.copyto({target}, {_zero(kernel.dtype)})")
        for tap in _tap_positions(kernel.kernel_size):
            window = ", ".join(
                f"{t}:{t + o * stride}:{stride}"
                for t, o, stride in zip(tap, out_spatial, kernel.stride, strict=True)
            )
            lines.append(
                f"np.add({target_view}, {padded}[:, {window}, :], "
                f"out={target_view})"
            )
        if kernel.average:
            divisor = int(np.prod(kernel.kernel_size))
            if kernel.dtype == "float64":
                lines.append(
                    f"np.multiply({target}, {1.0 / divisor!r}, out={target}, "
                    f'casting="unsafe")'
                )
            else:
                assert kernel.sign is not None
                sign = self.ref(kernel.sign)
                lines.append(f"np.sign({target}, out={sign})")
                lines.append(f"np.abs({target}, out={target})")
                lines.append(f"np.multiply({target}, 2, out={target})")
                lines.append(f"np.add({target}, {divisor}, out={target})")
                lines.append(
                    f"np.floor_divide({target}, {2 * divisor}, out={target})"
                )
                lines.append(f"np.multiply({target}, {sign}, out={target})")


def _dims(shape: tuple[int, ...]) -> str:
    return ", ".join(str(int(dim)) for dim in shape)


def _tap_positions(kernel_size: tuple[int, ...]) -> list[tuple[int, ...]]:
    return list(itertools.product(*(range(int(k)) for k in kernel_size)))


def _zero(dtype: str) -> str:
    """The additive identity, spelled in a dtype numpy will accept as `same_kind`."""
    if dtype == "bool":
        return "False"
    return "0" if np.dtype(dtype).kind == "i" else "0.0"


def _narrowing(block: BlockPlan) -> bool:
    read = block.read
    source = read.kernel.dtype if isinstance(read, ExpandedMatvec) else read.dtype
    return np.dtype(source).kind == "f" and np.dtype(block.dtype).kind == "i"


# -- the timestep ----------------------------------------------------------------------


def _rings(plan: PythonPlan) -> list[tuple[str, int]]:
    """Every rotating buffer, with its span. Population histories and block-owned
    `post` buffers rotate the same way at the same moment."""
    return [
        (buffer.name, buffer.shape[0] // 2)
        for buffer in plan.buffers
        if buffer.role in {"history", "post"} and buffer.shape[0] is not None
    ]


def _rotate(plan: PythonPlan) -> list[str]:
    """Rotate every ring at the timestep boundary, before anything runs.

    Rotating eagerly rather than when a source runs makes slot 1 hold `t-1` whether or
    not the source has run this sweep, so a delayed edge running backwards through the
    levels (a cut recurrent edge) reads `t-1`, not `t-2`.
    """
    lines = ["# --- rotate: every history advances before anything runs ---"]
    for ring, span in _rings(plan):
        pointer = f"self.{_pointer(ring)}"
        lines.append(f"{pointer} = ({pointer} - 1) % {span}")
    return lines


def _sweep(plan: PythonPlan, ref: Ref, debug: bool) -> list[str]:
    """Populations in `(level, id)` order, then the output boundaries' gathers.

    Each consumer is emitted in its chosen tier. The tiers need no glue: everything
    crossing between consumers is a ring or an output buffer, which is numpy either way.
    """
    blocks = _Blocks(plan, ref, debug)
    scalar = _Scalar(plan, ref, debug)
    into: dict[tuple[str, str], list[AnyBlockPlan]] = {}
    for block in plan.blocks:
        into.setdefault((block.dst, block.dst_port), []).append(block)

    def array_blocks(vertex: str, port: str) -> list[BlockPlan]:
        return [
            block
            for block in into.get((vertex, port), [])
            if isinstance(block, BlockPlan)
        ]

    lines: list[str] = []
    level = -1
    for population in plan.populations:
        if population.level != level:
            level = population.level
            lines.append(f"# --- level {level} ---")
        strategy = population.selection.strategy
        lines.append(
            f"# {population.key}: {population.id} (n={population.n}) [{strategy}]"
        )
        if strategy == "scalar":
            lines.extend(scalar.population(population, into))
        else:
            port_blocks = {
                port: array_blocks(population.id, port)
                for port in sorted(population.in_ports)
            }
            self_loop = any(
                block.src == population.id and block.delay_kind == "none"
                for blocks_for_port in port_blocks.values()
                for block in blocks_for_port
            )
            emitted = _Population(population, ref)
            if self_loop and not primitive_feedthrough(population.ast):
                # A feedthrough-free primitive with an undelayed self-loop: compute
                # the output before the gather, or the self-loop reads last
                # timestep's `_o_*` buffer (see `_Population.output_phase`).
                lines.extend(emitted.output_phase())
                for port, blocks_for_port in port_blocks.items():
                    lines.extend(
                        blocks.gather(
                            f"_g_{population.key}_{port}", population.n,
                            blocks_for_port,
                        )
                    )
                lines.extend(emitted.state_phase())
            else:
                for port, blocks_for_port in port_blocks.items():
                    lines.extend(
                        blocks.gather(
                            f"_g_{population.key}_{port}", population.n,
                            blocks_for_port,
                        )
                    )
                lines.extend(emitted.body())
        lines.extend(_write_rings(population, ref))

    lines.append("# --- output boundaries, gathered last ---")
    for boundary in plan.boundaries:
        if boundary.kind != "output":
            continue
        if boundary.selection is not None and boundary.selection.strategy == "scalar":
            lines.extend(scalar.boundary(boundary, into))
        else:
            lines.extend(
                blocks.gather(
                    f"_g_{boundary.key}",
                    boundary.n,
                    array_blocks(boundary.name, "input"),
                )
            )
    return lines


def _write_rings(population: PopulationPlan, ref: Ref) -> list[str]:
    """The two writes that keep the window contiguous from any origin.

    Only for delayed ports. A source every reader takes at depth 0 has no ring.
    """
    lines: list[str] = []
    for port, depth in sorted(population.history.items()):
        if not depth:
            continue
        ring = f"_h_{population.key}_{port}"
        pointer = f"self.{_pointer(ring)}"
        source = ref(f"_o_{population.key}_{port}")
        lines.append(f"np.copyto({ref(ring)}[{pointer}], {source})")
        lines.append(f"np.copyto({ref(ring)}[{pointer} + {depth + 1}], {source})")
    return lines


def _write_input_rings(plan: PythonPlan, ref: Ref) -> list[str]:
    lines: list[str] = []
    for boundary in plan.boundaries:
        if boundary.kind != "input" or not boundary.history:
            continue
        ring = f"_h_{boundary.key}_{boundary.port}"
        pointer = f"self.{_pointer(ring)}"
        source = ref(f"_o_{boundary.key}")
        lines.append(f"np.copyto({ref(ring)}[{pointer}], {source})")
        lines.append(f"np.copyto({ref(ring)}[{pointer} + {boundary.history + 1}], "
                     f"{source})")
    return lines


# -- the module ------------------------------------------------------------------------


def _indent(lines: list[str], depth: int) -> list[str]:
    pad = " " * depth
    return [pad + line if line else "" for line in lines]


def _self(name: str) -> str:
    return f"self.{name}"


def _local(name: str) -> str:
    return name


def _dtype_expr(dtype: str) -> str:
    return "bool" if dtype == "bool" else f"np.{dtype}"


def _shape_expr(shape: tuple[int | None, ...]) -> str:
    dims = ["B" if dim is None else str(dim) for dim in shape]
    return "(" + ", ".join(dims) + ("," if len(dims) == 1 else "") + ")"


def _header(plan: PythonPlan) -> list[str]:
    populations = ", ".join(
        f"{p.key}={p.id}[{p.selection.strategy[0]}]" for p in plan.populations
    )
    scalar = _uses_scalar(plan)
    lines = [
        '"""Generated by nircast — do not edit.',
        "",
        f"nircast {plan.nircast_version}; nir {plan.nir_version}; "
        f"semantics {plan.config.semantics!r}; mode {plan.config.mode!r}.",
        f"Source fingerprint: {plan.source.fingerprint}.",
        "",
        f"{len(plan.populations)} population(s) over {plan.depth} level(s), "
        f"{len(plan.blocks)} block(s).",
        f"Populations: {populations}.",
        "",
        "Depends on numpy (and the standard library) and nothing else.",
        "Copy this file and its .npz anywhere.",
        '"""',
        "",
        "import os",
        "",
        "import numpy as np",
        "",
        '_ARCHIVE = os.path.splitext(os.path.abspath(__file__))[0] + ".npz"',
        "",
        "",
        "def _load():",
        "    with np.load(_ARCHIVE) as archive:",
        "        return {key: archive[key] for key in archive.files}",
        "",
        "",
        "_ARRAYS = _load()",
        "",
    ]
    if scalar:
        # Only when needed: an all-array artifact does not import `math`.
        lines.insert(lines.index("import os"), "import math as _math")
        for helper in _scalar_helpers(plan):
            lines.extend(["", helper.rstrip("\n"), ""])
    return lines


def _tables(plan: PythonPlan) -> list[str]:
    """The identity map and probe namespace (`NODE_INDEX` and friends).

    Setup-time metadata, never used inside the timestep loop, and emitted in release
    builds too.
    """
    lines = [
        "# node name -> (population, first neuron, last neuron + 1)",
        "NODE_INDEX = {",
    ]
    for name, (key, start, stop) in sorted(plan.identity.items()):
        lines.append(f"    {name!r}: ({key!r}, {start}, {stop}),")
    lines.append("}")
    lines.append("")
    lines.append("# population -> name -> (buffer, kind). The probe grammar resolves")
    lines.append("# against this: one namespace, so a name is only ever one thing.")
    lines.append("POP_NAMES = {")
    for population in plan.populations:
        entries: list[str] = []
        for port in sorted(population.out_ports):
            entries.append(f"{port!r}: ('_o_{population.key}_{port}', 'output')")
        for decl in population.ast.state:
            entries.append(
                f"{decl.name!r}: ('_s_{population.key}_{decl.name}', 'state')"
            )
        for port in sorted(population.in_ports):
            entries.append(f"{port!r}: ('_g_{population.key}_{port}', 'input')")
        if population.ast.fired is not None:
            entries.append(f"'fired': ('_f_{population.key}', 'fired')")
        lines.append(f"    {population.key!r}: {{")
        for entry in entries:
            lines.append(f"        {entry},")
        lines.append("    },")
    lines.append("}")
    lines.append("")
    inputs = {b.name: b.n for b in plan.boundaries if b.kind == "input"}
    outputs = {b.name: b.n for b in plan.boundaries if b.kind == "output"}
    lines.append(f"INPUTS = {inputs!r}")
    lines.append(f"OUTPUTS = {outputs!r}")
    lines.append("")
    return lines


_RUNTIME = '''

def _resolve_probe(spec):
    """The probe grammar, resolved against the user's original node names.

    Three spellings: `"node"` is that node's default output port, `"node.name"` is a
    name in the node's one namespace, and `"node.fired"` is the spike raster, which is
    an error on a non-spiking primitive because it has none.
    """
    # Longest match first. Flattening joins hierarchy prefixes with `.` and a probe
    # separates a node from a name with `.`, so `outer.level1.lif` is a node name and
    # `outer.level1.lif.v` is that node's `v`. Declared names never contain a dot, so
    # splitting at the *last* one is unambiguous — splitting at the first is not.
    if spec in NODE_INDEX or "." not in spec:
        node, name = spec, "output"
    else:
        node, _, name = spec.rpartition(".")
    if node not in NODE_INDEX:
        raise ValueError(
            "error[unknown-probe]: no node named %r; try one of %s"
            % (node, sorted(NODE_INDEX)[:8])
        )
    key, start, stop = NODE_INDEX[node]
    names = POP_NAMES[key]
    if name not in names:
        raise ValueError(
            "error[unknown-probe]: %r has no %r; it has %s"
            % (node, name, sorted(names))
        )
    buffer, _kind = names[name]
    return buffer, start, stop


class Network:
    """One network, baked. Only state changes at run time."""

    def _frame(self, inputs, width):
        """Normalize one timestep of input into `{name: (n, B)}`.

        Shape agreement is by **element count**, so a `(2, 8, 8)` boundary takes
        either spelling and a batch-1 caller may omit the trailing
        axis entirely.
        """
        if not INPUTS:
            if inputs is not None:
                raise ValueError("error[unknown-boundary]: this graph has no inputs")
            return {}
        if inputs is None:
            raise ValueError(
                "error[unknown-boundary]: expected input(s) %s" % sorted(INPUTS)
            )
        if not isinstance(inputs, dict):
            if len(INPUTS) != 1:
                raise ValueError(
                    "error[unknown-boundary]: a bare array needs exactly one input; "
                    "this graph has %s" % sorted(INPUTS)
                )
            inputs = {next(iter(INPUTS)): inputs}
        unknown = sorted(set(inputs) - set(INPUTS))
        if unknown:
            raise ValueError(
                "error[unknown-boundary]: %r is not an input; this graph has %s"
                % (unknown[0], sorted(INPUTS))
            )
        missing = sorted(set(INPUTS) - set(inputs))
        if missing:
            raise ValueError(
                "error[unknown-boundary]: no value supplied for input %r" % missing[0]
            )
        frames = {}
        for name, value in inputs.items():
            array = np.asarray(value)
            expected = INPUTS[name] * self.batch * width
            if array.size != expected:
                raise ValueError(
                    "error[shape-mismatch]: input %r has %d elements; expected %d "
                    "(%d neurons x batch %d%s)"
                    % (name, array.size, expected, INPUTS[name], self.batch,
                       "" if width == 1 else " x %d timesteps" % width)
                )
            shape = (INPUTS[name], self.batch)
            frames[name] = array.reshape((width,) + shape if width != 1 or
                                         array.ndim > 2 else shape)
        return frames

    def _timesteps(self, inputs, T):
        """`T` is inferred from the input, and required without one."""
        if T is not None:
            return int(T)
        if not INPUTS or inputs is None:
            raise ValueError(
                "error[missing-steps]: this graph is free-running, so run() cannot "
                "infer T; pass T="
            )
        first = inputs if not isinstance(inputs, dict) else inputs[sorted(inputs)[0]]
        return int(np.asarray(first).shape[0])
'''


def _init(plan: PythonPlan) -> list[str]:
    lines = [
        "def __init__(self, batch=1, seed=None):",
        "    B = self.batch = int(batch)",
        "    if B < 1:",
        '        raise ValueError("batch must be at least 1; got %d" % B)',
        "",
        "    # Weights, per-neuron parameters, and index arrays, loaded once.",
    ]
    for key in sorted(plan.arrays):
        lines.append(f"    self.{_array(key)} = _ARRAYS[{key!r}]")
    lines.append("")
    lines.append("    # Every buffer this network will ever own. The loop")
    lines.append("    # allocates nothing, so an allocation failure happens here.")
    for buffer in plan.buffers:
        if buffer.role == "param":
            continue
        lines.append(
            f"    self.{buffer.name} = np.zeros({_shape_expr(buffer.shape)}, "
            f"dtype={_dtype_expr(buffer.dtype)})"
        )
    for buffer in plan.buffers:
        if buffer.role == "param":
            assert isinstance(buffer.init, type(buffer.init))
            lines.append(f"    self.{buffer.name} = self.{_array(_param_key(buffer))}")
    lines.append("")
    for ring, _span in _rings(plan):
        lines.append(f"    self.{_pointer(ring)} = 0")
    for buffer in plan.buffers:
        if buffer.role == "rng":
            lines.append(f"    self.{_pointer(buffer.name)} = 0")
    lines.append("    self.t = 0")
    lines.append("    self.reset(seed=seed)")
    return lines


def _param_key(buffer: object) -> str:
    from nircast.targets.python.plan import ArrayRef

    assert isinstance(getattr(buffer, "init", None), ArrayRef)
    return str(buffer.init.key)  # type: ignore[attr-defined]


def _reset(plan: PythonPlan) -> list[str]:
    lines = [
        "def reset(self, seed=None):",
        '    """t = 0: registers to `init`, histories to zero, streams rebuilt.',
        "",
        "    `seed=` is orthogonal to this: passing one reseeds, and",
        '    omitting one keeps the seed this object was built with."""',
    ]
    for population in plan.populations:
        for decl in population.ast.state:
            initial = population.init[decl.name]
            source = (
                f"self.{_array(initial.key)}"
                if isinstance(initial, ArrayRef)
                else _literal(initial)
            )
            register = f"self._s_{population.key}_{decl.name}"
            lines.append(f"    np.copyto({register}, {source})")
    for ring, _span in _rings(plan):
        lines.append(f"    self.{ring}.fill(0)")
        lines.append(f"    self.{_pointer(ring)} = 0")
    for buffer in plan.buffers:
        if buffer.role in {"output", "gather"}:
            lines.append(f"    self.{buffer.name}.fill(0)")
        elif buffer.role == "rng":
            # Reset the chunk pointer to 0 so the first timestep after reset refills.
            lines.append(f"    self.{_pointer(buffer.name)} = 0")

    taps = [(p.key, tap) for p in plan.populations for tap in range(p.rng_taps)]
    if taps:
        lines.append("    if seed is not None:")
        lines.append("        self.seed = int(seed)")
        lines.append("    elif getattr(self, 'seed', None) is None:")
        lines.append(
            "        self.seed = int(np.random.SeedSequence().entropy % (2 ** 63))"
        )
        lines.append("    # One generator per (population, tap), so the stream a tap")
        lines.append("    # sees does not depend on which strategy the selector picked.")
        for index, (key, tap) in enumerate(taps):
            lines.append(
                f"    self._rng_{key}_{tap} = np.random.default_rng("
                f"[self.seed, {index}])"
            )
    else:
        lines.append("    self.seed = seed")
    lines.append("    self.t = 0")
    return lines


def _input_write(boundary: BoundaryPlan, ref: Ref, source: str) -> list[str]:
    """Saturating clip on an input boundary's buffer.

    Applied right after the raw value is written and before anything reads it, as with
    the per-population state clip. `boundary.clip` is `None` under `float64` and
    present otherwise, since `check_ranges` requires a declared range on every input.

    A `fixed<w,f>` boundary (`frac_bits > 0`) also quantizes here, once, so
    `step()`/`run()` accept `float64` regardless of domain.
    """
    target = ref(f"_o_{boundary.key}")
    if boundary.frac_bits:
        scratch = ref(f"_qz_{boundary.key}")
        lines = [
            f"np.multiply({source}, {1 << boundary.frac_bits}, out={scratch})",
            f"np.rint({scratch}, out={scratch})",
            f'np.copyto({target}, {scratch}, casting="unsafe")',
        ]
    else:
        lines = [f"np.copyto({target}, {source})"]
    if boundary.clip is not None:
        lo, hi = boundary.clip
        lines.append(
            f"np.clip({target}, {_literal(lo)}, {_literal(hi)}, out={target})"
        )
    return lines


def _step(plan: PythonPlan, debug: bool) -> list[str]:
    """`step()`: one timestep, never resetting.

    The semantic model a hardware target implements (batch 1, fed by a sensor), and the
    path used for cross-target diffing.
    """
    lines = [
        "def step(self, inputs=None, *, probe=None):",
        '    """One timestep. Never resets, by definition."""',
        "    frames = self._frame(inputs, 1)",
        # Bound in array mode too so both wrappers share one template; only the scalar
        # body's batch loop uses it.
        "    B = self.batch",
    ]
    lines.extend(_indent(_rotate(plan), 4))
    for boundary in plan.boundaries:
        if boundary.kind != "input":
            continue
        lines.extend(
            _indent(_input_write(boundary, _self, f"frames[{boundary.name!r}]"), 4)
        )
    lines.extend(_indent(_write_input_rings(plan, _self), 4))
    lines.extend(_indent(_sweep(plan, _self, debug), 4))
    lines.append("    self.t += 1")
    lines.append("    out = {")
    for boundary in plan.boundaries:
        if boundary.kind == "output":
            if boundary.frac_bits:
                lines.append(
                    f"        {boundary.name!r}: self._g_{boundary.key} "
                    f"/ {1 << boundary.frac_bits},"
                )
            else:
                lines.append(
                    f"        {boundary.name!r}: self._g_{boundary.key}.copy(),"
                )
    lines.append("    }")
    lines.append("    for spec in probe or ():")
    lines.append("        buffer, start, stop = _resolve_probe(spec)")
    lines.append("        out[spec] = getattr(self, buffer)[start:stop].copy()")
    lines.append("    return out")
    return lines


def _run(plan: PythonPlan, debug: bool) -> list[str]:
    """`run()`: the same body, over locals, inside the loop.

    Runs reach thousands of timesteps, so a Python driver calling `step()` would pay
    call and re-binding overhead on each.
    """
    lines = [
        "def run(self, inputs=None, *, reset, T=None, seed=None, probe=None):",
        '    """`reset` is required and keyword-only: persistent state',
        "    across inferences is a first-class use case, and silently resetting it",
        '    degrades behaviour rather than erroring."""',
        "    if reset:",
        "        self.reset(seed=seed)",
        "    elif seed is not None:",
        "        raise ValueError(",
        '            "error[unsupported-option]: seed= without reset=True would '
        'reseed mid-run"',
        "        )",
        "    T = self._timesteps(inputs, T)",
        "    frames = self._frame(inputs, T) if INPUTS else {}",
        "    B = self.batch",
        "    outputs = {}",
    ]
    for boundary in plan.boundaries:
        if boundary.kind == "output":
            # A fixed<w,f> boundary's buffer is scaled int64, but step()/run() return
            # float64 regardless of domain, so the recorded array is float64.
            recorded = "float64" if boundary.frac_bits else boundary.dtype
            lines.append(
                f"    outputs[{boundary.name!r}] = np.zeros(({'T'}, {boundary.n}, B), "
                f"dtype={_dtype_expr(recorded)})"
            )
    lines.extend(
        [
            "    traces = []",
            "    for spec in probe or ():",
            "        buffer, start, stop = _resolve_probe(spec)",
            "        array = getattr(self, buffer)",
            "        record = np.zeros((T, stop - start, B), dtype=array.dtype)",
            "        outputs[spec] = record",
            "        traces.append((record, array, start, stop))",
            "",
            "    # Bound once, so the loop does no attribute lookup per array.",
        ]
    )
    for key in sorted(plan.arrays):
        lines.append(f"    {_array(key)} = self.{_array(key)}")
    for buffer in plan.buffers:
        lines.append(f"    {buffer.name} = self.{buffer.name}")
    for population in plan.populations:
        for tap in range(population.rng_taps):
            lines.append(
                f"    _rng_{population.key}_{tap} = self._rng_{population.key}_{tap}"
            )
    lines.append("")
    lines.append("    for _t in range(T):")
    lines.extend(_indent(_rotate(plan), 8))
    for boundary in plan.boundaries:
        if boundary.kind != "input":
            continue
        lines.extend(
            _indent(
                _input_write(boundary, _local, f"frames[{boundary.name!r}][_t]"), 8
            )
        )
    lines.extend(_indent(_write_input_rings(plan, _local), 8))
    lines.extend(_indent(_sweep(plan, _local, debug), 8))
    for boundary in plan.boundaries:
        if boundary.kind == "output":
            if boundary.frac_bits:
                # Dequantize into the preallocated slice, without allocating.
                lines.append(
                    f"        np.divide(_g_{boundary.key}, "
                    f"{1 << boundary.frac_bits}, "
                    f"out=outputs[{boundary.name!r}][_t])"
                )
            else:
                lines.append(
                    f"        outputs[{boundary.name!r}][_t] = _g_{boundary.key}"
                )
    lines.extend(
        [
            "        for record, array, start, stop in traces:",
            "            record[_t] = array[start:stop]",
            "    self.t += T",
            "    return outputs",
        ]
    )
    return lines


def render(plan: PythonPlan) -> str:
    """The generated module, as source. Deterministic for a given plan."""
    debug = plan.config.mode == "debug"
    lines = _header(plan)
    lines.extend(_tables(plan))
    lines.append(_RUNTIME.strip("\n"))
    lines.append("")
    for block in (_init(plan), _reset(plan), _step(plan, debug), _run(plan, debug)):
        lines.extend(_indent(block, 4))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
