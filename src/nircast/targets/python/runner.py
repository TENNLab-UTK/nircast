"""The Python target's `Runner` for `nircast.activity`.

Loads the generated `net.py` module and maps its `ValueError`s back to
`NircastError`s. Everything generic about record/verify lives in `nircast.activity`.

`PythonRunner` imports `nircast.compiler._load` at call time: `nircast.compiler`
imports this package to register the target, so a module-level import would be
circular.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from nircast.diagnostics import NircastError

__all__ = ["PythonRunner", "make_runner"]


class PythonRunner:
    """One `net.py` module, instantiated once, run as many times as asked."""

    def __init__(self, build_dir: Path, *, batch: int, seed: int | None) -> None:
        from nircast.compiler import _load

        module = _load(build_dir / "net.py")
        self._network: Any = module.Network(batch=batch, seed=seed)

    def run(
        self,
        *,
        inputs: Mapping[str, np.ndarray],
        probe: Sequence[str],
        T: int | None,
    ) -> Mapping[str, np.ndarray]:
        """Run the network, mapping its `ValueError`s to `NircastError`s.

        The artifact cannot import `nircast`, so it raises plain `ValueError`s whose
        message starts with `error[<code>]:`. Recover the code from that prefix.
        """
        try:
            result: Mapping[str, np.ndarray] = self._network.run(
                inputs=dict(inputs) or None, reset=True, T=T, probe=list(probe)
            )
            return result
        except ValueError as failure:
            text = str(failure)
            code, _, rest = text.partition("]: ")
            if text.startswith("error[") and rest:
                raise NircastError(code[len("error["):], rest) from failure
            raise NircastError("shape-mismatch", text) from failure


def make_runner(
    build_dir: Path, *, batch: int, seed: int | None
) -> PythonRunner:
    return PythonRunner(build_dir, batch=batch, seed=seed)
