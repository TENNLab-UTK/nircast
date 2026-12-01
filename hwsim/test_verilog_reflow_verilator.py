"""`hwsim/verilog_reflow.py` under Verilator: a >70,000-character line.

A synthetic module whose one `assign` is ~100,000 characters (> 40,000 tokens), the
shape of the Norse ALIF network's `event_pipeline=deep` `net_top.v` line, plus a long
`$display` string and long comment/literal forms the re-flow must leave alone. As
written, Verilator rejects it ("Too many preprocessor tokens on a line"); through
`verilator_sources` it compiles and prints what a hand-wrapped short-line version of the
same module prints (and what Python computes).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from hwsim.verilog_reflow import verilator_sources

N = 6000  # input bits: ~100,000 characters, ~54,000 tokens on one line
W = 13  # popcount width
STEPS = 8
# ~50,000 characters (one token) with many safe-looking ", " and spaces: `tb.v` is
# re-flowed too, and the string must arrive intact.
LABEL = ", ".join(f"label {i}" for i in range(4500))

pytestmark = pytest.mark.skipif(
    shutil.which("verilator") is None, reason="needs verilator (oss-cad-suite)"
)


def _terms() -> list[str]:
    # Mix of based literals, some with legal inner whitespace (`13 'd 0`, `13'h 0`).
    out = []
    for i in range(N):
        if i % 3 == 0:
            out.append(f"{{12'd0, x[{i}:{i}]}}")
        elif i % 3 == 1:
            out.append(f"(x[{i}] ? 13 'd 1 : 13'h 0)")
        else:
            out.append(f"{{{{12{{1'b0}}}}, x[{i}]}}")
    return out


def _module(long_line: bool) -> str:
    terms = _terms()
    if long_line:
        expr = " + ".join(terms)
    else:
        expr = "\n      + ".join(" + ".join(terms[i : i + 20]) for i in range(0, N, 20))
    return (
        f"module pop(input [{N - 1}:0] x, output [{W - 1}:0] y);\n"
        f"  assign y = {expr}; // popcount, with spaces, \"quotes\" and 8 'h FF\n"
        "endmodule\n"
    )


def _testbench() -> str:
    return f"""`timescale 1ns/1ps
module tb;
  reg [{N - 1}:0] x;
  wire [{W - 1}:0] y;
  integer s, k;
  reg [31:0] lfsr;
  pop dut(.x(x), .y(y));
  initial begin
    lfsr = 32'hACE1_2468;
    $display("{LABEL}");
    for (s = 0; s < {STEPS}; s = s + 1) begin
      for (k = 0; k < {N}; k = k + 1) begin
        lfsr = {{lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]}};
        x[k] = (lfsr[3:0] < s + 2);
      end
      #1 $display("%0d", y);
    end
    $finish;
  end
endmodule
"""


def _expected() -> list[int]:
    lfsr = 0xACE12468
    out = []
    for s in range(STEPS):
        count = 0
        for _ in range(N):
            bit = ((lfsr >> 31) ^ (lfsr >> 21) ^ (lfsr >> 1) ^ lfsr) & 1
            lfsr = ((lfsr << 1) | bit) & 0xFFFFFFFF
            count += (lfsr & 0xF) < s + 2
        out.append(count)
    return out


def _verilate(build: Path, vfiles: list[str]) -> subprocess.CompletedProcess[str]:
    verilator = shutil.which("verilator")
    assert verilator is not None
    return subprocess.run(
        [verilator, "--binary", "-j", "0", "--top-module", "tb", "-Wno-fatal",
         "--Mdir", str(build / "obj_dir"), *vfiles],
        cwd=build, capture_output=True, text=True, timeout=600, check=False,
    )  # fmt: skip


def _run(build: Path, long_line: bool) -> list[str]:
    build.mkdir()
    (build / "pop.v").write_text(_module(long_line))
    (build / "tb.v").write_text(_testbench())
    r = _verilate(build, verilator_sources(build))
    assert r.returncode == 0, r.stdout + r.stderr
    sim = subprocess.run(
        [str(build / "obj_dir" / "Vtb")],
        cwd=build, capture_output=True, text=True, timeout=300, check=True,
    )  # fmt: skip
    return [line for line in sim.stdout.splitlines() if not line.startswith("- ")]


def test_long_line_needs_the_reflow(tmp_path: Path) -> None:
    """The fixture exceeds Verilator's limit as written."""
    src = _module(long_line=True)
    assert max(len(line) for line in src.splitlines()) > 70_000
    (tmp_path / "pop.v").write_text(src)
    (tmp_path / "tb.v").write_text(_testbench())
    r = _verilate(tmp_path, sorted(str(p) for p in tmp_path.glob("*.v")))
    assert r.returncode != 0
    assert "Too many preprocessor tokens" in r.stdout + r.stderr


def test_reflowed_long_line_matches_short_lines(tmp_path: Path) -> None:
    long_out = _run(tmp_path / "long", long_line=True)
    short_out = _run(tmp_path / "short", long_line=False)
    # The emitted file is untouched; Verilator read the re-flowed copy.
    assert (tmp_path / "long" / "pop.v").read_text() == _module(long_line=True)
    assert (tmp_path / "long" / "obj_dir" / "reflowed" / "pop.v").exists()
    assert not (tmp_path / "short" / "obj_dir" / "reflowed" / "pop.v").exists()
    # `tb.v`'s ~50,000-character `$display` line has no safe break: copied, unsplit.
    tb = (tmp_path / "long" / "obj_dir" / "reflowed" / "tb.v").read_text()
    assert f'$display("{LABEL}");' in tb
    assert long_out == short_out
    assert long_out[0] == LABEL
    assert [int(v) for v in long_out[1:]] == _expected()
