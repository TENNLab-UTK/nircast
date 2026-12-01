"""Run an emitted build through Vivado synthesis.

Complements `yosys_synth_check.py` with a second, independently implemented Verilog
frontend.

`vivado` is found on `PATH` like the other `hwsim/` tools; source the install's
`settings64.sh` first (see `hwsim/README.md`).

The device part is a required argument with no default: a part string (for example
`xc7a12ticsg325-1L`) depends on the Vivado version and installed device packs, so a
baked-in default could fail for reasons unrelated to the design.
`hwsim/test_spatial_vivado_synthesis.py` reads it from `NIRCAST_VIVADO_PART`. The target
makes no device-specific claim, so any real Xilinx part will do.

Synthesis only (`synth_design`), no place-and-route: implementation needs pin
constraints for a board that does not exist. Resource stats from `report_utilization`
are returned and printed, never asserted on.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

__all__ = ["VivadoNotFound", "VivadoSynthesisError", "check_synthesis"]


class VivadoNotFound(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            "vivado not found on PATH. Source your Vivado install's own "
            "settings64.sh (e.g. `source ~/Xilinx/Vivado/<version>/settings64.sh`) "
            "and try again — see hwsim/README.md."
        )


class VivadoSynthesisError(RuntimeError):
    def __init__(self, part: str, output: str) -> None:
        self.part = part
        self.output = output
        super().__init__(f"vivado synth_design (part {part}) failed:\n{output}")


def check_synthesis(build_dir: Path, *, top: str, part: str) -> str:
    """Run `synth_design -top <top> -part <part>` on every `*.v` file in ``build_dir``
    except `net_tb.v` (simulation-only), raising ``VivadoSynthesisError`` if Vivado
    reports a failure.

    Returns `report_utilization`'s text, for information only.
    """
    vivado = shutil.which("vivado")
    if vivado is None:
        raise VivadoNotFound()

    sources = sorted(p for p in build_dir.glob("*.v") if p.name != "net_tb.v")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        util_report = tmp_dir / "utilization.rpt"
        file_list = " ".join(f"{{{source}}}" for source in sources)
        script = tmp_dir / "synth.tcl"
        script.write_text(
            f"read_verilog {file_list}\n"
            f"synth_design -top {top} -part {part}\n"
            f"report_utilization -file {{{util_report}}}\n"
        )
        result = subprocess.run(
            [vivado, "-mode", "batch", "-source", str(script), "-nojournal", "-nolog"],
            capture_output=True,
            text=True,
            cwd=tmp_dir,
            check=False,
        )
        output = result.stdout + result.stderr
        # Vivado's batch mode does not reliably exit non-zero on a Tcl/synthesis error
        # inside a `-source` script, but a failure always prints an `ERROR: [...]` line.
        if result.returncode != 0 or "ERROR:" in output or not util_report.exists():
            raise VivadoSynthesisError(part, output)
        return util_report.read_text()
