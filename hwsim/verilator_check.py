"""Run an emitted Verilog build under Verilator and read back its outputs/probes.

`run_rtl` has the same signature and return shape as
`nircast.targets.verilog.interp.run`, so a test can run both on one `VerilogPlan` and
diff the results. The plan model and the RTL share the schedule, so a mismatch points
at the emitter.

It drives the `net_tb.v` that `emit.py` generates, via `verilator --binary`, with no
separate C++ harness, so the deliverable testbench itself is exercised.

Widths are read from the plan and from `render_modules(plan)`, never re-derived. A
boundary's element width comes from `structure.py::input_boundary_width` (input) or the
`net_top` port width divided by element count (output; every output element is
sign-extended to the same width). A probe's per-neuron widths come from
`NeuronPlan.state_widths`/`output_widths`, which need not be uniform (`_alif_graph`).
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, overload

import numpy as np

from hwsim.verilog_reflow import verilator_sources
from nircast.targets.verilog.emit import _ident, render_modules
from nircast.targets.verilog.interp import _quantize_input
from nircast.targets.verilog.plan import VerilogPlan
from nircast.targets.verilog.structure import input_boundary_width, wl

__all__ = ["RtlSession", "VerilatorNotFound", "VerilatorRunError", "run_rtl"]


class VerilatorNotFound(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            "verilator not found on PATH. Install oss-cad-suite and run "
            "`source ~/tools/oss-cad-suite/environment` (see hwsim/README.md)."
        )


class VerilatorRunError(RuntimeError):
    def __init__(self, step: str, result: subprocess.CompletedProcess[str]) -> None:
        self.result = result
        super().__init__(
            f"{step} failed (exit {result.returncode}):\n"
            f"{result.stdout}\n{result.stderr}"
        )


def _run(cmd: list[str], *, cwd: Path, step: str) -> None:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise VerilatorRunError(step, result)


def _twos(value: int, width: int) -> int:
    return value & ((1 << width) - 1)


def _pack_lsb0(values: Sequence[int], widths: Sequence[int]) -> int:
    """Element 0 in the low bits, the packing every bus in `emit.py` uses
    (`_concat_lsb0`)."""
    total = 0
    shift = 0
    for value, width in zip(values, widths, strict=True):
        total |= _twos(value, width) << shift
        shift += width
    return total


def _unpack_lsb0(raw: int, widths: Sequence[int], signed: Sequence[bool]) -> list[int]:
    """The inverse of `_pack_lsb0`. Boundary values are two's-complement signed, but a
    probe may not be: `fired` is an unsigned 0/1 flag, and a state that range inference
    proves non-negative has no sign bit (`WordLength.signed`). Sign-extending either
    would read `1` as `-1`.
    """
    out = []
    shift = 0
    for width, is_signed in zip(widths, signed, strict=True):
        field = (raw >> shift) & ((1 << width) - 1)
        if is_signed and field >= 1 << (width - 1):
            field -= 1 << width
        out.append(field)
        shift += width
    return out


def _write_hex(path: Path, values: list[int], width: int) -> None:
    digits = max((width + 3) // 4, 1)
    lines = [format(_twos(v, width), f"0{digits}x") for v in values]
    path.write_text("\n".join(lines) + "\n")


def _read_hex_log(path: Path) -> list[int]:
    return [int(line, 16) for line in path.read_text().splitlines() if line.strip()]


def _probe_widths(
    plan: VerilogPlan, pid: str, name: str
) -> tuple[list[int], list[bool]]:
    """Per-neuron `(width, signed)` for a probed name, `signed` from the plan's
    `WordLength.signed`.

    An `arch="cores"` plan has no `NeuronPlan`s: its probe port concatenates
    `plan.cores_by_population()[pid]` sorted by `core.start`, as
    `emit.py::_build_top_module` does, and every neuron in a core has that core's
    width (`CorePlan.state_widths`/`output_widths` are the widest neuron it serves)."""
    neurons = sorted(
        (n for n in plan.neurons if n.population == pid), key=lambda n: n.index
    )
    if neurons:
        if name == "fired":
            return [1] * len(neurons), [False] * len(neurons)
        if name in neurons[0].state_widths:
            wls = [n.state_widths[name] for n in neurons]
        else:
            wls = [n.output_widths[name] for n in neurons]
        return [wl(w) for w in wls], [w.signed for w in wls]

    cores = sorted(
        (c for c in plan.cores if c.population == pid), key=lambda c: c.start
    )
    widths: list[int] = []
    signed: list[bool] = []
    for core in cores:
        if name == "fired":
            w, s = 1, False
        elif name in core.state_widths:
            w, s = wl(core.state_widths[name]), core.state_widths[name].signed
        else:
            w, s = wl(core.output_widths[name]), core.output_widths[name].signed
        widths.extend([w] * core.n)
        signed.extend([s] * core.n)
    return widths, signed


class RtlSession:
    """One Verilator compile, many runs. `run_rtl` is `RtlSession(...).run(inputs)`; a
    driver checking many samples through one design compiles once and calls `run` per
    sample.

    `run` rewrites the input hex files, executes the built `Vnet_tb` in `build_dir`
    (the testbench reads its files by relative path, so a parallel worker needs its own
    copy of the directory) and reads back the output boundaries and `probe`s as
    `run_rtl` documents."""

    def __init__(
        self,
        plan: VerilogPlan,
        build_dir: Path,
        *,
        T: int,
        probe: Sequence[str] = (),
        compile: bool = True,  # False: only write the stimulus (a traced build follows)
    ) -> None:
        verilator = shutil.which("verilator")
        if verilator is None:
            raise VerilatorNotFound()
        self.plan = plan
        self.build_dir = build_dir
        self.T = T
        self.probe = tuple(probe)
        modules = render_modules(plan)
        self.top_ports = {p.name: p.width for p in modules["net_top"].ports}
        self.input_boundaries = [b for b in plan.boundaries if b.kind == "input"]
        self.output_boundaries = [b for b in plan.boundaries if b.kind == "output"]
        if not compile:
            return
        # Lines over 40,000 tokens stop Verilator's preprocessor, so they are re-flowed
        # in a copy under `obj_dir/`; the emitted files stay byte-identical.
        vfiles = verilator_sources(build_dir)
        obj_dir = build_dir / "obj_dir"
        _run(
            [
                verilator,
                "--binary",
                "-j",
                "0",
                f"-GT={T}",
                "--top-module",
                "net_tb",
                "-Wno-fatal",
                "--Mdir",
                str(obj_dir),
                *vfiles,
            ],
            cwd=build_dir,
            step="verilator --binary",
        )

    def write_inputs(self, inputs: Mapping[str, np.ndarray]) -> None:
        self._write_inputs(inputs)

    def _write_inputs(self, inputs: Mapping[str, np.ndarray]) -> None:
        T = self.T
        for boundary in self.input_boundaries:
            elem_w = input_boundary_width(boundary)
            raw = np.asarray(inputs[boundary.name])
            lines = [
                _pack_lsb0(
                    [
                        _quantize_input(float(raw[t, i]), boundary)
                        for i in range(boundary.n)
                    ],
                    [elem_w] * boundary.n,
                )
                for t in range(T)
            ]
            _write_hex(
                self.build_dir / f"in_{_ident(boundary.name)}.hex",
                lines,
                elem_w * boundary.n,
            )

    def run(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        self._write_inputs(inputs)
        _run(
            [str(self.build_dir / "obj_dir" / "Vnet_tb")],
            cwd=self.build_dir,
            step="the simulated binary",
        )
        return self._read_results()

    def _read_results(self) -> dict[str, np.ndarray]:
        T, build_dir, top_ports = self.T, self.build_dir, self.top_ports
        result: dict[str, np.ndarray] = {}
        for boundary in self.output_boundaries:
            # A "memory"-realization output boundary has no `out_<name>` port:
            # `net_tb.v`'s `res_<name>` register assembles the `n * elem_w`-bit log line
            # from per-element `out_data_<name>` reads, whose width is `elem_w`.
            flat_name = f"out_{_ident(boundary.name)}"
            if flat_name in top_ports:
                elem_w = top_ports[flat_name] // boundary.n
            else:
                elem_w = top_ports[f"out_data_{_ident(boundary.name)}"]
            raw_lines = _read_hex_log(build_dir / f"out_{_ident(boundary.name)}.log")
            signed = [True] * boundary.n
            values = [_unpack_lsb0(r, [elem_w] * boundary.n, signed) for r in raw_lines]
            array = np.array(values, dtype=np.int64).reshape(T, boundary.n, 1)
            if boundary.frac_bits:
                result[boundary.name] = array.astype(np.float64) / (
                    1 << boundary.frac_bits
                )
            else:
                result[boundary.name] = array

        for spec in self.probe:
            pid, _, name = spec.rpartition(".")
            widths, signed = _probe_widths(self.plan, pid, name)
            port_name = f"probe_{_ident(pid)}_{_ident(name)}"
            raw_lines = _read_hex_log(build_dir / f"{port_name}.log")
            values = [_unpack_lsb0(r, widths, signed) for r in raw_lines]
            result[spec] = np.array(values, dtype=np.int64).reshape(T, -1, 1)
        return result


#: `@overload`s so `rtl_out, cycles = run_rtl(..., measure_cycles=True)` type-checks
#: as a 2-tuple instead of the full `dict | tuple` union.
@overload
def run_rtl(
    plan: VerilogPlan,
    build_dir: Path,
    inputs: Mapping[str, np.ndarray],
    *,
    T: int,
    probe: Sequence[str] = (),
    measure_cycles: Literal[False] = False,
) -> dict[str, np.ndarray]: ...
@overload
def run_rtl(
    plan: VerilogPlan,
    build_dir: Path,
    inputs: Mapping[str, np.ndarray],
    *,
    T: int,
    probe: Sequence[str] = (),
    measure_cycles: Literal[True],
) -> tuple[dict[str, np.ndarray], list[int]]: ...
def run_rtl(
    plan: VerilogPlan,
    build_dir: Path,
    inputs: Mapping[str, np.ndarray],
    *,
    T: int,
    probe: Sequence[str] = (),
    measure_cycles: bool = False,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], list[int]]:
    """Compile (if not already) and run `build_dir`'s design under Verilator, returning
    every output boundary and requested probe as `(T, n, 1)` arrays, in the same shape
    and, for a probe, the same unscaled internal representation as `interp.run`.

    ``probe`` entries are `"{population_id}.{name}"`, as in `interp.run`, resolved
    against `plan.neurons`.

    ``measure_cycles`` reads the per-timestep `cycles.log` the testbench writes and
    returns `(result, cycles)`. It is off by default so the plain return matches
    `interp.run`'s `dict`.
    """
    sim = RtlSession(plan, build_dir, T=T, probe=probe)
    result = sim.run(inputs)

    if measure_cycles:
        cycles = [
            int(line)
            for line in (build_dir / "cycles.log").read_text().splitlines()
            if line.strip()
        ]
        return result, cycles
    return result
