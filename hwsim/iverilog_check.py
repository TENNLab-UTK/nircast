"""Feed generated Verilog through Icarus Verilog as a second syntax oracle.

Yosys's Verilog-2005 frontend is more lenient than Icarus about part-selects on a net
declared as a 1-bit scalar (`wire x;` rather than `wire [0:0] x;`): `x[0:0]` elaborates
under Yosys but Icarus rejects it. The two frontends catch different mistakes, so this
complements `yosys_check.py` rather than replacing it.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

__all__ = ["IverilogNotFound", "IverilogSyntaxError", "check_syntax"]


class IverilogNotFound(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            "iverilog not found on PATH. Install oss-cad-suite and run "
            "`source ~/tools/oss-cad-suite/environment` (see hwsim/README.md)."
        )


class IverilogSyntaxError(RuntimeError):
    def __init__(self, verilog: str, output: str) -> None:
        self.verilog = verilog
        self.output = output
        super().__init__(f"iverilog rejected the generated Verilog:\n{output}")


def check_syntax(verilog: str, *, top: str) -> None:
    """Raise if Icarus cannot compile and elaborate ``verilog``.

    `-g2005` pins the Verilog-2005 dialect this target uses rather than Icarus's
    default.
    """
    iverilog = shutil.which("iverilog")
    if iverilog is None:
        raise IverilogNotFound()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "design.v"
        path.write_text(verilog)
        out = Path(tmp) / "design.out"
        result = subprocess.run(
            [iverilog, "-g2005", "-s", top, "-o", str(out), str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0:
            raise IverilogSyntaxError(verilog, output)
