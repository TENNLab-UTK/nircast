"""`nircast verify` with no toolchain (`src/nircast/targets/verilog/runner.py`).

`VerilogRunner` is wired up as `VerilogTarget.runner`; `shd`/`shd_cuba` verify
bit-exactly through `nircast.verify()`. Unlike `PythonRunner`, which imports the emitted
artifact module, `VerilogRunner` re-imports and re-lowers the original source file, and
refuses an in-memory build by name (`error[missing-build]`). So `_compiled` always
writes a `.nirx` file first and compiles from its path.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import nir
import numpy as np
import pytest
from nirx.io.nirx import write_nirx

from nircast.activity import ActivityLog, record, verify
from nircast.compiler import compile as nircast_compile
from nircast.diagnostics import NircastError, NircastWarning

FRAC_BITS = 8
N = 4


def _matrix_lif_nir(n: int = N, seed: int = 7) -> nir.NIRGraph:
    """`Input -> Affine -> LIF -> Output`, as a raw `nir.NIRGraph` so it can be written
    to a file.
    """
    rng = np.random.default_rng(seed)
    weight = rng.normal(size=(n, n)) / np.sqrt(n)
    bias = rng.normal(size=n) * 0.1
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(
                input_type={"input": np.array([n])},
                metadata={
                    "nirx.dtype": "real", "nirx.range": np.array([-2.0, 2.0])
                },
            ),
            "w": nir.Affine(weight=weight, bias=bias),
            "lif": nir.LIF(
                tau=np.full(n, 10.0), r=np.ones(n), v_leak=np.zeros(n),
                v_threshold=np.ones(n),
            ),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "w"), ("w", "lif"), ("lif", "output")],
    )


def _compiled(source: Path, out_dir: Path, **config: Any) -> object:
    write_nirx(source, _matrix_lif_nir())
    config.setdefault("frac_bits", FRAC_BITS)
    config.setdefault("max_width", 32)
    return nircast_compile(
        str(source), target="verilog", domain="fixed", out_dir=out_dir, **config,
    )


def _inputs(n: int, T: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"input": rng.uniform(-1.5, 1.5, size=(T, n, 1))}


def _corrupted(log: ActivityLog, key: str, timestep: int, delta: int) -> ActivityLog:
    arrays = dict(log.arrays)
    array = arrays[key].copy()
    array[timestep] += delta
    arrays[key] = array
    return ActivityLog(arrays=arrays, inputs=log.inputs)


# -- record/verify round trip, both arch values -------------------------------------


@pytest.mark.parametrize(
    "target_options", [{"arch": "spatial"}, {"arch": "cores", "cores": "2"}],
)
def test_a_correct_log_passes_silently(
    tmp_path: Path, target_options: dict[str, str],
) -> None:
    build_dir = tmp_path / "build"
    _compiled(tmp_path / "net.nirx", build_dir, target_options=target_options)
    inputs = _inputs(N, T=10, seed=1)

    log = record(build_dir, inputs, out=tmp_path / "log.npz")
    report = verify(build_dir, tmp_path / "log.npz")

    assert report.ok
    assert report.divergences == ()
    assert log.arrays["output"].shape == (10, N, 1)


_STANDALONE_VERIFY = """
import sys
import numpy as np
from nircast.activity import record, verify

log = record({build_dir!r}, {{"input": np.load({inputs_path!r})}})
report = verify({build_dir!r}, log)
sys.exit(0 if report.ok else 1)
"""


def test_nircast_activity_alone_resolves_the_verilog_target(tmp_path: Path) -> None:
    """A fresh process running only `nircast.activity` resolves `target="verilog"`.

    `nircast record`/`nircast verify` run as bare CLI verbs never import
    `nircast.compiler`, so `nircast.activity` must register the Verilog target itself,
    or the lookup fails with `error[unknown-target]`. In-process tests import
    `nircast.compiler` first, which registers both targets as a side effect, so this
    needs a separate interpreter.
    """
    build_dir = tmp_path / "build"
    _compiled(tmp_path / "net.nirx", build_dir)
    inputs_path = tmp_path / "input.npy"
    np.save(inputs_path, _inputs(N, T=5, seed=6)["input"])

    script = tmp_path / "standalone.py"
    script.write_text(
        textwrap.dedent(
            _STANDALONE_VERIFY.format(
                build_dir=str(build_dir), inputs_path=str(inputs_path),
            )
        )
    )
    completed = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_a_deliberately_wrong_output_is_caught(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    _compiled(tmp_path / "net.nirx", build_dir)
    inputs = _inputs(N, T=10, seed=1)

    log = record(build_dir, inputs)
    wrong = _corrupted(log, "output", timestep=3, delta=1000)
    report = verify(build_dir, wrong)

    assert not report.ok
    assert any(d.probe == "output" and d.timestep == 3 for d in report.divergences)


def test_a_probed_state_is_recorded_and_verified(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    _compiled(tmp_path / "net.nirx", build_dir, probes=("lif.v",))
    inputs = _inputs(N, T=8, seed=2)

    # `record`/`verify`'s `probe=` takes `interp.run()`'s spelling, the population id,
    # not the NIR node name `probes=` accepts at compile time.
    from nircast.passes.import_ import import_graph
    from nircast.passes.normalize import normalize
    from tests.test_verilog_interp import _v_key

    graph = normalize(import_graph(_matrix_lif_nir()))
    id_map = {name: pid for name, (pid, *_rest) in graph.identity_map().items()}
    v_probe = _v_key("lif.v", id_map)

    log = record(build_dir, inputs, probe=[v_probe])
    report = verify(build_dir, log)

    assert report.ok
    assert v_probe in log.arrays


# -- the two refusals ---------------------------------------------------------------


def test_a_build_from_an_in_memory_graph_is_refused(tmp_path: Path) -> None:
    """No source file on disk means nothing to re-lower from (see `runner.py`)."""
    from nircast.passes.import_ import import_graph
    from nircast.passes.normalize import normalize

    graph = normalize(import_graph(_matrix_lif_nir()))
    build_dir = tmp_path / "build"
    nircast_compile(
        graph, target="verilog", domain="fixed", frac_bits=FRAC_BITS, max_width=32,
        out_dir=build_dir,
    )
    inputs = _inputs(N, T=5, seed=3)
    with pytest.raises(NircastError) as failure:
        record(build_dir, inputs)
    assert failure.value.code == "missing-build"


def test_a_stale_source_file_is_refused(tmp_path: Path) -> None:
    """A changed source file is refused, not re-lowered.

    Unlike `nircast explain`'s note-only staleness check (`cli.py::_staleness_note`),
    `nircast verify` executes the re-derived plan, so a re-lower of a changed file would
    replay the wrong plan.
    """
    source = tmp_path / "net.nirx"
    build_dir = tmp_path / "build"
    _compiled(source, build_dir)
    inputs = _inputs(N, T=5, seed=4)
    record(build_dir, inputs, out=tmp_path / "log.npz")

    write_nirx(source, _matrix_lif_nir(seed=99))  # a different network, same path

    with pytest.raises(NircastError) as failure:
        verify(build_dir, tmp_path / "log.npz")
    assert failure.value.code == "stale-build"


def test_a_profile_survives_relowering(tmp_path: Path) -> None:
    """`profile` survives the `net.plan.json` round trip and re-lowering.

    `VerilogRunner` re-lowers the source file from scratch, so every fact `lower()`
    consults (including `profile`, which the event-driven traversal and
    `lower.py::_weight_memories`'s `error[missing-profile]` check read) must survive the
    round trip. Checks both directions: the plan file records the path, not just a
    presence flag, and re-lowering reconstructs the same `Path`. No block is pinned
    event-driven: this checks the round-trip mechanism alone.
    """
    from nircast.targets.verilog.runner import VerilogRunner

    build_dir = tmp_path / "build"
    profile = tmp_path / "profile.npz"
    ActivityLog(arrays={}, inputs=frozenset()).save(profile)

    _compiled(
        tmp_path / "net.nirx", build_dir, profile=profile,
        target_options={"arch": "cores", "cores": "2"},
    )

    plan_obj = json.loads((build_dir / "net.plan.json").read_text())
    assert plan_obj["config"]["profile"] == str(profile)

    runner = VerilogRunner(build_dir, batch=1, seed=None)
    assert runner._plan.config.profile == profile


def test_batch_other_than_one_is_refused(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    _compiled(tmp_path / "net.nirx", build_dir)
    log = ActivityLog(
        arrays={
            "input": np.zeros((3, N, 2)), "output": np.zeros((3, N, 2)),
        },
        inputs=frozenset({"input"}),
    )
    with pytest.raises(NircastError) as failure:
        verify(build_dir, log)
    assert failure.value.code == "unsupported-option"


# -- shd/shd_cuba verify bit-exactly --------------------------------------------------


_REAL_NETWORKS = Path(__file__).parent / "corpus" / "real_networks"
#: The smallest `--max-width` both fixtures compile under at the default `--frac-bits 8`
#: (`shd` alone fits at 32; `shd_cuba` needs 40).
_REAL_NETWORK_MAX_WIDTH = 40


@pytest.mark.parametrize("name", ["shd", "shd_cuba"])
def test_shd_verifies_bit_exactly_against_a_matching_fixed_domain_python_build(
    tmp_path: Path, name: str,
) -> None:
    """The Verilog build matches a fixed-domain Python build of the same fixture
    exactly.

    The committed activity log was recorded from the snnTorch model in `float64` and is
    verified with `atol=1e-5` elsewhere (`test_real_networks.py`); a `domain='fixed'`
    build cannot match it bit-exactly. So this records a fresh `domain='fixed'` log from
    the Python target (same `frac_bits`/`max_width`) on the fixture's inputs and
    verifies the Verilog build against it through `nircast.verify()`.
    """
    nir_path = _REAL_NETWORKS / name / f"{name}.nir"
    activity = ActivityLog.load(_REAL_NETWORKS / name / f"{name}.activity.npz")
    # One held-out example is enough, and `CompileConfig.batch`'s default (1) already
    # matches, so neither compile call needs `batch=`.
    inputs = {
        boundary: array[:, :, :1]
        for boundary, array in activity.arrays.items()
        if boundary in activity.inputs
    }

    py_dir = tmp_path / "py_build"
    v_dir = tmp_path / "v_build"
    common: dict[str, Any] = dict(
        domain="fixed", frac_bits=8, max_width=_REAL_NETWORK_MAX_WIDTH,
        use_calibration=False,
    )
    with pytest.warns(NircastWarning, match="implicit-delay"):
        nircast_compile(str(nir_path), target="python", out_dir=py_dir, **common)
    with pytest.warns(NircastWarning, match="implicit-delay"):
        nircast_compile(
            str(nir_path), target="verilog", out_dir=v_dir,
            target_options={"arch": "cores", "cores": "2"}, **common,
        )

    reference = record(py_dir, inputs, out=tmp_path / "reference.npz")
    # `VerilogRunner.__init__` re-imports the source file, so `implicit-delay` fires
    # again.
    with pytest.warns(NircastWarning, match="implicit-delay"):
        report = verify(v_dir, reference)

    assert report.ok, [
        (d.probe, d.timestep, float((d.expected - d.actual).max()))
        for d in report.divergences
    ]
