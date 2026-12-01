"""Double-buffered word input (`input_word=W`): RTL == plan, and the transfer law.

The host loads step t+1 through the W-bit word port while step t computes (as the
generated `net_tb.v` does); the live input register takes the shadow on the step
accept. Each case checks the output and every state of every population at every
timestep against `interp.py`, that the compute cycles (`cycles.log`) equal the flat-pin
build's, and that the extra load cycles past the step (`xfer.log`) are
`max(0, words - compute)` (one word per compute cycle; none after the last step).
Needs Verilator.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest
from tests.test_verilog_event_lists import EXACT_CASES, STRATEGIES, lists_plan
from tests.test_verilog_overlap import chain_graph, normalized

from hwsim.test_event_streaming_verilator import _network
from hwsim.verilator_check import run_rtl
from nircast.targets.verilog.emit import emit_artifact, input_word_count
from nircast.targets.verilog.interp import run as v_run

T = 24


def _probed(graph, strategy, cores: int, **kw):
    plan0 = lists_plan(graph, strategy, cores, **kw)
    id_map = {name: pid for name, (pid, *_rest) in graph.identity_map().items()}
    node_of: dict[str, str] = {}
    for node_name, pid in id_map.items():
        node_of.setdefault(pid, node_name)
    specs, probes = [], []
    for core in {c.population: c for c in plan0.cores}.values():
        for name in core.state_widths:
            specs.append(f"{node_of[core.population]}.{name}")
            probes.append(f"{core.population}.{name}")
    return lists_plan(graph, strategy, cores, probes=tuple(specs), **kw), tuple(probes)


def _run(plan, probes, x, tmp_path: Path, label: str):
    expected = v_run(plan, {"input": x}, T=len(x), probe=probes)
    emit_artifact(plan, tmp_path)
    got, cycles = run_rtl(
        plan, tmp_path, {"input": x}, T=len(x), probe=probes, measure_cycles=True
    )
    for key in expected:
        np.testing.assert_array_equal(
            np.asarray(got[key]).reshape(np.asarray(expected[key]).shape),
            np.asarray(expected[key]),
            err_msg=f"{label}: {key}",
        )
    xfer_log = tmp_path / "xfer.log"
    xfer = [int(v) for v in xfer_log.read_text().split()] if xfer_log.exists() else None
    return cycles, xfer


def _check_word_build(graph, strategy, cores, x, tmp_path, label, **kw) -> None:
    word = kw.pop("input_word")
    plan, probes = _probed(graph, strategy, cores, input_word=word, **kw)
    cycles, xfer = _run(plan, probes, x, tmp_path / "word", label)
    flat, probes0 = _probed(graph, strategy, cores, **kw)
    flat_cycles, none = _run(flat, probes0, x, tmp_path / "flat", label + " flat")
    assert none is None and xfer is not None
    assert cycles == flat_cycles, label
    words = input_word_count(x.shape[1], word)
    expect = [max(0, words - c) for c in cycles[:-1]] + [0]
    assert xfer == expect, (label, xfer, expect)


@pytest.mark.parametrize("cores", [2, 4])
@pytest.mark.parametrize("word", [1, 8, 64])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("columns", [1, 2])
def test_recurrent_chain_word_input(
    cores: int, word: int, overlap: bool, columns: int, tmp_path: Path
) -> None:
    """The Norse ALIF topology in miniature, `event-wide` + lists: W = 1 makes the load
    longer than a step (64 words vs ~60-90 cycles), W = 8 / 64 hide it."""
    graph = normalized(_network(np.random.default_rng(5), 64, 40, True))
    x = (np.random.default_rng(1).random((T, 64)) < 0.2).astype(np.int64)
    _check_word_build(
        graph, "event-wide", cores, x, tmp_path, f"chain c{cores} w{word}",
        input_word=word, overlap=overlap, event_columns=columns,
    )


@pytest.mark.parametrize("name", sorted(EXACT_CASES))
@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_word_input_rtl_matches_the_plan_model(
    name: str, strategy: str, tmp_path: Path
) -> None:
    kinds, kw = EXACT_CASES[name]
    graph = normalized(chain_graph(kinds, **kw))
    cores = len(kinds) + 1 + zlib.crc32(name.encode()) % 3
    rng = np.random.default_rng(zlib.crc32(f"{name}:{strategy}".encode()))
    x = (rng.random((T, 12)) < 0.4).astype(np.int64)
    _check_word_build(
        graph, STRATEGIES[strategy], cores, x, tmp_path, f"{name}/{strategy}",
        input_word=5,
    )


def test_a_pinned_parallel_dense_input(tmp_path: Path) -> None:
    graph = normalized(chain_graph(["lif", "lif"], recurrence={0: 1}))
    x = (np.random.default_rng(3).random((T, 12)) < 0.4).astype(np.int64)
    _check_word_build(
        graph, {"*": "dense-scan", "input": "parallel"}, 2, x, tmp_path, "dense",
        input_word=3, event_lists=False,
    )
