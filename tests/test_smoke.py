"""Smoke tests: the package imports and its core dependency is available."""

import nir

import nircast


def test_package_exposes_version() -> None:
    assert nircast.__version__


def test_nir_primitives_available() -> None:
    """The NIR reference library is importable."""
    assert hasattr(nir, "NIRGraph")
