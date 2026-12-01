"""nircast: compiles NIRX (and therefore NIR) spiking neural networks to a numpy-only
fixed-point Python artifact and to synthesizable Verilog-2005.

Networks are authored with `nirx` (``import nirx as nir``). The public surface here is
`compile`, `record` (run a built artifact and log its activity), `verify` (check a build
against a recording) and the ``nircast`` command-line tool (`nircast.cli`).
"""

from nircast.activity import record, verify
from nircast.compiler import compile
from nircast.diagnostics import NircastError, NircastWarning

__version__ = "0.1.0"

__all__ = [
    "NircastError",
    "NircastWarning",
    "__version__",
    "compile",
    "record",
    "verify",
]
