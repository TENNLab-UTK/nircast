"""Run an emitted build through Yosys technology mapping (open-source synthesis check).

`yosys_check.py` only elaborates (`proc; opt; hierarchy`). This module runs
`synth_ice40`/`synth_ecp5` to completion, producing a gate-level netlist in the device's
LUTs, flip-flops and carry chains.

Two Lattice families through one Yosys install: `synth_ecp5` infers `MULT18X18D`
multipliers from the Verilog `*` operator that `synth_ice40` (no DSP blocks on the small
iCE40 parts) maps to `SB_LUT4`s. The target never instantiates vendor DSPs; the tool
infers a DSP or builds logic as the device allows. `vivado_synth_check.py` is the
vendor-tool counterpart.

Technology mapping only, not place-and-route: `nextpnr` would need a pin-constraint file
(PCF/LPF) for a board that does not exist. `synth_<family>`'s netlist and its `CHECK`
pass are device-specific evidence already.

Reads the files `emit_artifact` writes rather than a concatenated string, so the check
covers the literal build output. `net_tb.v` is excluded: it is simulation-only syntax
(`initial`/`$readmemh`/`@(posedge clk)`).

Resource stats are printed, never asserted on; comparing them with `resources.py`'s
estimate is a separate characterization job.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

__all__ = ["YosysNotFound", "YosysSynthesisError", "check_synthesis"]

#: The two Lattice families oss-cad-suite can target without a vendor tool, each via its
#: `synth_<family>` Yosys command.
FAMILIES = ("ice40", "ecp5")


class YosysNotFound(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            "yosys not found on PATH. Install oss-cad-suite and run "
            "`source ~/tools/oss-cad-suite/environment` (see hwsim/README.md)."
        )


class YosysSynthesisError(RuntimeError):
    def __init__(self, family: str, output: str) -> None:
        self.family = family
        self.output = output
        super().__init__(f"yosys synth_{family} failed:\n{output}")


def check_synthesis(build_dir: Path, *, top: str, family: str) -> str:
    """Run `synth_<family>` on every `*.v` in ``build_dir`` except `net_tb.v`.

    Raises ``YosysSynthesisError`` if Yosys reports a failure. Returns Yosys's "design
    hierarchy" resource-count block as plain text, for information only.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}; got {family!r}")
    yosys = shutil.which("yosys")
    if yosys is None:
        raise YosysNotFound()

    sources = sorted(p for p in build_dir.glob("*.v") if p.name != "net_tb.v")
    reads = "; ".join(f"read_verilog {source}" for source in sources)
    script = f"{reads}; hierarchy -top {top}; synth_{family} -top {top}"
    result = subprocess.run(
        [yosys, "-p", script], capture_output=True, text=True, check=False
    )
    output = result.stdout + result.stderr
    if result.returncode != 0 or "ERROR" in output:
        raise YosysSynthesisError(family, output)
    return _hierarchy_stats(output)


def _hierarchy_stats(output: str) -> str:
    """The "design hierarchy" resource-count block (totals including submodules).

    A plain substring extraction, not a structured parse: the text is diagnostic only
    and primitive names differ per family (`SB_LUT4` on iCE40,
    `LUT4`/`CCU2C`/`TRELLIS_FF`/`MULT18X18D` on ECP5).
    """
    match = re.search(
        r"=== design hierarchy ===.*?(?=\n\d+\.\d+\.|\Z)", output, re.DOTALL
    )
    return match.group(0).strip() if match else output
