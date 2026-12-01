"""Errors and warnings.

Built on `nirx.diagnostics`. `NircastError` is a `NirxError` and `NircastWarning` is a
`NirxWarning`, so ``except NirxError`` catches every failure from reading through
compiling, and one :func:`collect` block gathers diagnostics from both layers.

An error means the artifact would be wrong or unbuildable; a warning means the compiler
made an implicit decision or the input is likely unintended.
"""

from __future__ import annotations

from collections.abc import Sequence

from nirx import diagnostics as _nirx
from nirx.diagnostics import Diagnostic, Severity, Span, collect

__all__ = [
    "Diagnostic",
    "NircastError",
    "NircastErrors",
    "NircastWarning",
    "Severity",
    "Span",
    "collect",
    "emit",
    "raise_if_errors",
]


class NircastError(_nirx.NirxError):
    """A compilation error, carrying a diagnostic code and an optional source span."""


class NircastWarning(_nirx.NirxWarning):
    """Base class for every warning nircast emits, so users can filter on it."""


class NircastErrors(_nirx.NirxErrors, NircastError):
    """Several errors from one pass, rendered as a block.

    Both a `NircastError` and a `NirxErrors`, so it is caught and rendered like either.
    """


def emit(
    code: str,
    message: str,
    span: Span | None = None,
    severity: str = Severity.WARNING,
) -> None:
    """Report a diagnostic through NIRX's mechanism, with nircast's classes.

    Without a :func:`collect` sink, a warning goes to :mod:`warnings` and an error
    raises immediately.
    """
    _nirx.emit(
        code,
        message,
        span,
        severity,
        error=NircastError,
        warning=NircastWarning,
        stacklevel=3,
    )


def raise_if_errors(diagnostics: Sequence[Diagnostic]) -> None:
    """Re-emit the warnings, then raise the errors as one `NircastErrors`."""
    _nirx.raise_if_errors(diagnostics, errors=NircastErrors, warning=NircastWarning)
