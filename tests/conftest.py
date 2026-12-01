"""Shared fixtures and the reparse helper the round-trip test is built on."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path

import nirx
import pytest
from nirx.io import write_nirx
from nirx.primitives.dsl import Primitive
from nirx.primitives.expr import PrimitiveDef

from tests.corpus import CORPUS
from tests.corpus.networks import NETWORKS


@pytest.fixture(params=CORPUS, ids=lambda cls: cls.primitive_name)
def corpus_primitive(request: pytest.FixtureRequest) -> type[Primitive]:
    """Each primitive in the corpus, one test per primitive."""
    return request.param  # type: ignore[no-any-return]


@pytest.fixture(scope="session")
def nirx_corpus(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Every corpus network written once, as `.nirx`, for the whole session.

    Generated rather than committed: HDF5 is not byte-reproducible (chunk allocation,
    B-tree layout, compression settings), so a checked-in binary would churn on every
    regeneration. The builders are under version control; the files are derived.
    """
    directory = tmp_path_factory.mktemp("nirx-corpus")
    written: dict[str, Path] = {}
    for name, build in sorted(NETWORKS.items()):
        path = directory / f"{name}.nirx"
        write_nirx(path, build())
        written[name] = path
    return written


def load_primitive(source: str, tmp_path: Path) -> PrimitiveDef:
    """Lower a primitive class from source text by importing it as a module.

    Importing executes the generated code. NIRX's ban on ``exec`` is about user-supplied
    Python inside a ``.nirx`` file; here we execute our own output, produced from an
    already-validated AST. Lowering happens at class-creation time, so the import runs
    the pass.
    """
    name = f"_nirx_generated_{uuid.uuid4().hex}"
    path = tmp_path / f"{name}.py"
    path.write_text("import nirx\n\n\n" + source, encoding="utf-8")

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        defined = [
            value
            for value in vars(module).values()
            if isinstance(value, type)
            and issubclass(value, nirx.Primitive)
            and value.__module__ == name
        ]
        assert len(defined) == 1, f"expected one primitive, found {len(defined)}"
        return defined[0].primitive
    finally:
        sys.modules.pop(name, None)
