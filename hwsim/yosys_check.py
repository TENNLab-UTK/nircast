"""Feed generated Verilog through Yosys as a syntax oracle.

This target never reads Verilog back in, so a hand-rolled parser would only serve
self-tests; Yosys is an independent third party instead.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

__all__ = ["YosysNotFound", "YosysSyntaxError", "check_syntax"]


class YosysNotFound(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            "yosys not found on PATH. Install oss-cad-suite and run "
            "`source ~/tools/oss-cad-suite/environment` (see hwsim/README.md)."
        )


class YosysSyntaxError(RuntimeError):
    def __init__(self, verilog: str, output: str) -> None:
        self.verilog = verilog
        self.output = output
        super().__init__(f"yosys rejected the generated Verilog:\n{output}")


def check_syntax(verilog: str, *, top: str) -> None:
    """Raise if Yosys cannot read and elaborate ``verilog``.

    ``proc`` converts always-block processes to a netlist and ``opt`` runs basic
    cleanup: enough to catch a syntax or elaboration error (an undeclared signal, a
    width mismatch, a malformed instantiation) without a testbench or simulation.
    """
    yosys = shutil.which("yosys")
    if yosys is None:
        raise YosysNotFound()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "design.v"
        path.write_text(verilog)
        result = subprocess.run(
            [yosys, "-p", f"read_verilog {path}; proc; opt; hierarchy -top {top}"],
            capture_output=True,
            text=True,
            check=False,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0 or "ERROR" in output:
            raise YosysSyntaxError(verilog, output)
