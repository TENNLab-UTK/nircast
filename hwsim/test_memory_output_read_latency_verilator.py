"""Pins the host read contract of a memory-realized output boundary.

The contract is documented above `out_data_name` in `emit.py`. Edge e0 sets `out_valid`
(a one-cycle pulse, seen `#1` later), e1 is the one edge that samples it high, and e2 =
e1 + 1. `out_data_<b>` is a registered read: the `out_addr_<b>` sampled at edge k
appears after edge k. The host rule: present the first address and scan one element per
edge; the data stays valid until the next step's finalize. Per realization of the output
population's history:

* RAM bank (normalization "memory", the default for a graded population): the bank's
  read is registered in series with `out_data_<b>_r`, so an address sampled at e1
  returns the previous step's value (0 for step 0); readable from e2. All variants
  are checked on this realization.
* shift register (normalization "shift-register", e.g. a spiking population; here the
  same graded network pinned): readable from e1 (an optimization a host need not
  exploit); the e0 sample is still the previous step's value.

Uses its own testbench rather than the generated `net_tb.v`: every stimulus change
happens `#1` after a rising edge and every `out_data` sample is taken `#1` after the
edge it follows. Expected values come from `interp.py`. Variants: flat-pin input,
memory-written input, `overlap=True` (output lag; flush steps on a zero input),
`input_word=32` (words loaded after the accept edge, step 0 preloaded), back-to-back
(the next `step_valid` raised the moment `out_valid`/`step_ready` are seen, so the scan
finishes while that step computes), and back-to-back with overlap and word input. Needs
Verilator (`source ~/tools/oss-cad-suite/environment`).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from tests.test_verilog_event_lists import lists_plan
from tests.test_verilog_overlap import chain_graph, normalized

from hwsim.verilator_check import _pack_lsb0, _twos
from hwsim.verilog_reflow import verilator_sources
from nircast.targets.verilog.emit import (
    _ident,
    emit_artifact,
    input_word_count,
    render_modules,
)
from nircast.targets.verilog.interp import _quantize_input
from nircast.targets.verilog.interp import run as v_run
from nircast.targets.verilog.structure import (
    history_realization_by_source,
    input_boundary_width,
)

T = 8
OUT_POP = "RangedLI@L1"  # the graded output population of `chain_graph(["lif", "rli"])`

#: name -> (strategy overrides, lists_plan kwargs, back_to_back)
CASES = {
    "flat_input": ({"*": "dense-scan", "input": "parallel"}, {}, False),
    "memory_input": ({"*": "dense-scan"}, {}, False),
    "overlap": ({"*": "dense-scan", "input": "parallel"}, {"overlap": True}, False),
    "input_word": ({"*": "dense-scan", "input": "parallel"}, {"input_word": 32}, False),
    "back_to_back": ({"*": "dense-scan", "input": "parallel"}, {}, True),
    "back_to_back_overlap_word": (
        {"*": "dense-scan", "input": "parallel"},
        {"overlap": True, "input_word": 32},
        True,
    ),
}

#: (history realization, case): every variant on the RAM bank, three on the register.
PARAMS = [("memory", name) for name in sorted(CASES)] + [
    ("shift-register", name) for name in ("back_to_back", "flat_input", "overlap")
]


def _testbench(
    top, plan, x_words, kind: str, back_to_back: bool, scan_from: int
) -> str:
    """`kind` is the input boundary's realization: "flat" (`in_<b>`), "memory"
    (`in_we_/in_addr_/in_data_`) or "word" (`in_wr_/in_waddr_/in_wdata_`)."""
    (ib,) = [b for b in plan.boundaries if b.kind == "input"]
    (ob,) = [b for b in plan.boundaries if b.kind == "output"]
    i, o = _ident(ib.name), _ident(ob.name)
    steps = T + plan.output_lag
    decl = [
        f"    {'reg ' if p.direction == 'input' else 'wire'} "
        f"{'' if p.width == 1 else f'[{p.width - 1}:0] '}{p.name};"
        for p in top.ports
    ]
    conn = ",\n".join(f"        .{p.name}({p.name})" for p in top.ports)
    mem_w = len(x_words[0]) * x_words[0][0][1]  # (value, width) per word/elem
    rows = []
    for s, row in enumerate(x_words):
        for k, (value, w) in enumerate(row):
            rows.append(f"        stim[{s}][{(k + 1) * w - 1}:{k * w}] = {w}'d{value};")
    n_in = len(x_words[0])
    in_w = x_words[0][0][1]

    def load(step: str) -> list[str]:
        if kind == "flat":
            return [f"        in_{i} = stim[{step}];"]
        if kind == "memory":
            return [
                f"        for (k = 0; k < {n_in}; k = k + 1) begin",
                f"            in_addr_{i} = k;",
                f"            in_data_{i} = stim[{step}][k*{in_w} +: {in_w}];",
                f"            in_we_{i} = 1; tick;",
                "        end",
                f"        in_we_{i} = 0;",
            ]
        return [  # word: one W-bit word per cycle into the shadow
            f"        for (k = 0; k < {n_in}; k = k + 1) begin",
            f"            in_waddr_{i} = k;",
            f"            in_wdata_{i} = stim[{step}][k*{in_w} +: {in_w}];",
            f"            in_wr_{i} = 1; tick;",
            "        end",
            f"        in_wr_{i} = 0;",
        ]

    init = {
        "flat": [f"        in_{i} = 0;"],
        "memory": [f"        in_we_{i} = 0; in_addr_{i} = 0; in_data_{i} = 0;"],
        "word": [f"        in_wr_{i} = 0; in_waddr_{i} = 0; in_wdata_{i} = 0;"],
    }[kind]
    body = [
        "`timescale 1ns/1ps",
        "module mo_tb;",
        *decl,
        "    net_top dut (",
        conn,
        "    );",
        f"    reg [{mem_w - 1}:0] stim [0:{steps}];",
        "    integer s, k, f;",
        "    initial clk = 0;",
        "    always #5 clk = ~clk;",
        "    task tick; begin @(posedge clk); #1; end endtask",
        "    initial begin",
        f"        for (s = 0; s <= {steps}; s = s + 1) stim[s] = 0;",
        *rows,
        '        f = $fopen("mo.log", "w");',
        "        rst = 1; step_valid = 0;",
        *init,
        f"        out_addr_{o} = 0;",
        "        tick; tick; rst = 0;",
        "        while (!step_ready) tick;",
    ]
    if kind == "word":
        body += load("0")  # preload step 0's words before its accept edge
    body += [f"        for (s = 0; s < {steps}; s = s + 1) begin"]
    if not back_to_back:
        body += [f"    {line}" for line in load("s")] if kind != "word" else []
        body += [
            f"            out_addr_{o} = 0;",
            "            while (!step_ready) tick;",
            "            step_valid = 1; tick; step_valid = 0;  // accept edge",
        ]
        if kind == "word":
            body += [f"    {line}" for line in load("s + 1")]
    else:
        # Back-to-back: step 0 is issued here; every later step's step_valid is raised
        # in the same #1 slot the previous step's out_valid is seen in.
        body += [
            "            if (s == 0) begin",
            *(f"        {line}" for line in (load("0") if kind != "word" else [])),
            f"                out_addr_{o} = 0;",
            "                step_valid = 1; tick; step_valid = 0;",
            *(f"        {line}" for line in (load("1") if kind == "word" else [])),
            "            end",
        ]
    body += [
        "            while (!out_valid) tick;  // #1 after e0: out_valid first seen",
        '            $fdisplay(f, "V %0d %0d %0d", s, $time, step_ready);',
        # address 0, sampled:
        f'            $fdisplay(f, "P0 %0d %h", s, out_data_{o});',
    ]
    if back_to_back:
        if kind == "flat":
            body += [f"            in_{i} = stim[s + 1];"]
        body += [f"            if (s + 1 < {steps}) step_valid = 1;  // accepted at e1"]
    if scan_from == 2:
        body += [
            "            tick;  // e1: the one edge that samples out_valid high",
            "            step_valid = 0;",
            f'            $fdisplay(f, "P1 %0d %h %0d", s, out_data_{o}, out_valid);',
        ]
    body += [
        f"            for (k = 0; k < {ob.n}; k = k + 1) begin",
        f"                out_addr_{o} = k; tick;  // sampled at E{scan_from} + k",
        "                step_valid = 0;",
        f'                $fdisplay(f, "D %0d %0d %h %0d", s, k, out_data_{o},'
        " out_valid);",
        "            end",
        '            $fdisplay(f, "E %0d %0d", s, $time);',
    ]
    if back_to_back:
        body += [f"            out_addr_{o} = 0;"]
        if kind == "word":
            body += [f"            if (s + 2 <= {steps}) begin"]
            body += [f"    {line}" for line in load("s + 2")]
            body += ["            end"]
    body += [
        "        end",
        "        $fclose(f);",
        "        $finish;",
        "    end",
        "endmodule",
    ]
    return "\n".join(body) + "\n"


def _stimulus(plan, x: np.ndarray, kind: str, word: int) -> list[list[tuple[int, int]]]:
    """Per step: `(value, width)` per memory element (memory) or per W-bit word
    (word), or one flat value (flat). Steps past `T` (overlap flush) are zero."""
    (ib,) = [b for b in plan.boundaries if b.kind == "input"]
    elem_w = input_boundary_width(ib)
    out = []
    for t in range(T):
        elems = [_quantize_input(float(x[t, j]), ib) for j in range(ib.n)]
        if kind == "memory":
            out.append([(_twos(v, elem_w), elem_w) for v in elems])
            continue
        flat = _pack_lsb0(elems, [elem_w] * ib.n)
        if kind == "flat":
            out.append([(flat, elem_w * ib.n)])
        else:
            words = input_word_count(elem_w * ib.n, word)
            out.append(
                [((flat >> (k * word)) & ((1 << word) - 1), word) for k in range(words)]
            )
    return out


def _signed(raw: int, w: int) -> int:
    return raw - (1 << w) if raw >= 1 << (w - 1) else raw


@pytest.mark.parametrize(("history", "name"), PARAMS)
def test_memory_output_read_latency(history: str, name: str, tmp_path: Path) -> None:
    verilator = shutil.which("verilator")
    if verilator is None:
        pytest.skip("verilator not on PATH")
    overrides, kw, back_to_back = CASES[name]
    graph = normalized(chain_graph(["lif", "rli"]))
    plan = lists_plan(
        graph, {**overrides, OUT_POP: history}, 2, event_lists=False, **kw
    )
    assert history_realization_by_source(plan)[OUT_POP] == history
    scan_from = 2 if history == "memory" else 1  # the first edge an address is fresh
    top = render_modules(plan)["net_top"]
    ports = {p.name: p.width for p in top.ports}
    (ib,) = [b for b in plan.boundaries if b.kind == "input"]
    (ob,) = [b for b in plan.boundaries if b.kind == "output"]
    i, o = _ident(ib.name), _ident(ob.name)
    assert f"out_addr_{o}" in ports, "fixture must have a memory-realized output"
    kind = (
        "memory"
        if f"in_we_{i}" in ports
        else "word"
        if f"in_wr_{i}" in ports
        else "flat"
    )
    assert kind == {"memory_input": "memory"}.get(
        name, "word" if "input_word" in kw else "flat"
    )
    lag = plan.output_lag
    assert bool(lag) == bool(kw.get("overlap"))

    x = (np.random.default_rng(1).random((T, ib.n)) < 0.4).astype(np.int64)
    expected = np.rint(
        np.asarray(v_run(plan, {ib.name: x}, T=T)[ob.name]).reshape(T, ob.n)
        * (1 << ob.frac_bits)
    ).astype(np.int64)
    # Element 0 must change between consecutive steps, or old cannot be told from new.
    assert sum(expected[t, 0] != expected[t - 1, 0] for t in range(1, T)) >= T - 2

    emit_artifact(plan, tmp_path)
    (tmp_path / "net_tb.v").unlink()
    stim = _stimulus(plan, x, kind, kw.get("input_word", 0))
    (tmp_path / "mo_tb.v").write_text(
        _testbench(top, plan, stim, kind, back_to_back, scan_from)
    )
    vfiles = verilator_sources(tmp_path)
    for cmd in (
        [
            verilator,
            "--binary",
            "-j",
            "0",
            "--top-module",
            "mo_tb",
            "-Wno-fatal",
            "--Mdir",
            str(tmp_path / "obj_dir"),
            *vfiles,
        ],
        [str(tmp_path / "obj_dir" / "Vmo_tb")],
    ):
        r = subprocess.run(
            cmd, cwd=tmp_path, capture_output=True, text=True, timeout=300, check=False
        )
        assert r.returncode == 0, r.stdout + r.stderr

    w = ports[f"out_data_{o}"]
    at_e0: dict[int, int] = {}
    at_e1: dict[int, int] = {}
    data: dict[tuple[int, int], int] = {}
    valid_at: dict[int, int] = {}
    scan_end: dict[int, int] = {}
    for line in (tmp_path / "mo.log").read_text().split("\n"):
        f = line.split()
        if not f:
            continue
        if f[0] == "V":
            valid_at[int(f[1])] = int(f[2])
            assert f[3] == "1", "step_ready rises with out_valid"
        elif f[0] == "P0":
            at_e0[int(f[1])] = _signed(int(f[2], 16), w)
        elif f[0] == "P1":
            at_e1[int(f[1])] = _signed(int(f[2], 16), w)
            assert f[3] == "0", "out_valid is a one-cycle pulse (low after e1)"
        elif f[0] == "D":
            data[int(f[1]), int(f[2])] = _signed(int(f[3], 16), w)
            assert f[4] == "0", "no out_valid during the scan"
        elif f[0] == "E":
            scan_end[int(f[1])] = int(f[2])
    steps = T + lag
    assert sorted(at_e0) == list(range(steps))
    assert sorted(at_e1) == (list(range(steps)) if scan_from == 2 else [])

    # Address 0 held from before step_valid: the e0 sample (and, for a RAM bank, the e1
    # sample too) is the previous step's element 0 (0 for step 0).
    assert at_e0[0] == 0
    for s in range(1, steps):
        assert at_e0[s] == data[s - 1, 0], (history, name, s)
    for s, value in at_e1.items():
        assert value == at_e0[s], (history, name, s)
    # From E<scan_from> on, address k at E<scan_from> + k returns element k; step s
    # carries timestep s - lag (the first `lag` steps are pipeline fill).
    for s in range(lag, steps):
        got = [data[s, k] for k in range(ob.n)]
        assert got == expected[s - lag].tolist(), (history, name, s, got)
    # The sample differed on most steps, so old and new values were distinguishable.
    assert sum(at_e0[s] != data[s, 0] for s in range(lag + 1, steps)) >= T - 2
    if back_to_back:
        # The scan finished while the next step was computing, before its finalize,
        # and (checked above) still read this step's values.
        for s in range(steps - 1):
            assert scan_end[s] < valid_at[s + 1], (history, name, s)
