"""`hwsim/verilog_reflow.py`: the Verilator harness's re-flow of over-long lines.

Pure Python. The Verilator check (a >70,000-character line that Verilator rejects as
emitted, compiles once re-flowed and simulates identically to a short-line version) is
`hwsim/test_verilog_reflow_verilator.py`.
"""

from __future__ import annotations

from pathlib import Path

from hwsim.verilog_reflow import reflow_long_lines, verilator_sources


def _breaks(src: str, out: str) -> list[int]:
    """The positions the re-flow changed; asserts every change is a space -> newline."""
    assert len(out) == len(src)
    diff = [i for i, (a, b) in enumerate(zip(src, out, strict=True)) if a != b]
    for i in diff:
        assert (src[i], out[i]) == (" ", "\n"), (i, src[i - 10 : i + 10])
    return diff


def _long_assign(n: int) -> str:
    return "  assign y = " + " | ".join(f"x[{i}:{i}]" for i in range(n)) + ";"


def test_short_text_is_returned_unchanged() -> None:
    src = "module m;\n  wire a;\nendmodule\n"
    assert reflow_long_lines(src, 40) is src


def test_long_line_wrapped_within_limit() -> None:
    src = (
        "module m(input [999:0] x, output y);\n" + _long_assign(1000) + "\nendmodule\n"
    )
    out = reflow_long_lines(src, 100)
    assert _breaks(src, out)
    assert max(len(line) for line in out.split("\n")) <= 100
    # Only the long line was touched.
    assert out.split("\n")[0] == src.split("\n")[0]
    assert out.split() == src.split()


def test_identifiers_and_numbers_never_split() -> None:
    words = " ".join(f"identifier_{i}_x 32'd123456789 1234567" for i in range(200))
    src = f"  assign y = {words};"
    out = reflow_long_lines(src, 50)
    assert _breaks(src, out)
    assert out.split() == src.split()  # every token intact


def test_string_literal_not_split() -> None:
    string = '"' + ", ".join(f'a{i} = %0d \\" quoted' for i in range(100)) + '"'
    src = f"    $display({string}, a, b);\n" + _long_assign(50)
    out = reflow_long_lines(src, 60)
    assert string in out  # the string is byte-identical, spaces included
    assert _breaks(src, out)


def test_line_comment_kept_intact() -> None:
    comment = "// " + " ".join(
        f'word{i}, /* not a block */ "no string' for i in range(50)
    )
    src = _long_assign(40) + " " + comment + "\n  wire z;"
    out = reflow_long_lines(src, 80)
    assert comment in out
    assert "\n  wire z;" in out


def test_block_comment_across_lines_not_split() -> None:
    body = " ".join(f"note{i}" for i in range(300))
    src = "  /* start\n" + body + " */ " + _long_assign(100).strip()
    out = reflow_long_lines(src, 70)
    assert body in out  # inside the comment: untouched
    assert _breaks(src, out)  # the code after `*/` on the same line was wrapped
    assert all(i > src.index("*/") for i in _breaks(src, out))


def test_escaped_identifier_not_split() -> None:
    esc = "\\bus[3]+weird/name"
    src = "  assign y = " + " | ".join(f"{esc}{i} " for i in range(200)) + ";"
    out = reflow_long_lines(src, 60)
    assert _breaks(src, out)
    for i in range(200):  # the terminating whitespace may become a newline
        assert f"{esc}{i}" in out


def test_based_literal_with_spaces_not_split() -> None:
    terms = " + ".join("8 'h FF" if i % 2 else "16'sd 7" for i in range(300))
    src = f"  assign y = {terms};"
    out = reflow_long_lines(src, 40)
    assert _breaks(src, out)
    assert out.count("8 'h FF") == 150
    assert out.count("16'sd 7") == 150


def test_directive_line_not_split() -> None:
    define = "`define BIG " + " + ".join(f"a{i}" for i in range(300)) + " \\\n  + tail"
    src = define + "\n" + _long_assign(100)
    out = reflow_long_lines(src, 50)
    assert out.startswith(define + "\n")  # the macro and its continuation line
    assert _breaks(src, out)


def test_no_safe_break_leaves_line_long() -> None:
    src = '  $display("' + "x" * 500 + '");'
    assert reflow_long_lines(src, 50) == src


def test_verilator_sources_copies_only_long_files(tmp_path: Path) -> None:
    short = "module s; endmodule\n"
    # 2,500 terms: ~35,000 characters, under the 40,000-character trigger.
    medium = (
        "module m(input [2499:0] x, output y);\n" + _long_assign(2500) + "\nendmodule\n"
    )
    long = (
        "module l(input [4999:0] x, output y);\n" + _long_assign(5000) + "\nendmodule\n"
    )
    (tmp_path / "a_short.v").write_text(short)
    (tmp_path / "b_medium.v").write_text(medium)
    (tmp_path / "c_long.v").write_text(long)
    files = verilator_sources(tmp_path)
    assert files[0] == str(tmp_path / "a_short.v")
    assert files[1] == str(tmp_path / "b_medium.v")  # verilates as is: not copied
    assert files[2] == str(tmp_path / "obj_dir" / "reflowed" / "c_long.v")
    assert not (tmp_path / "obj_dir" / "reflowed" / "b_medium.v").exists()
    # The emitted files are untouched; the copy is the re-flow.
    assert (tmp_path / "c_long.v").read_text() == long
    assert Path(files[2]).read_text() == reflow_long_lines(long)
    assert max(len(line) for line in Path(files[2]).read_text().split("\n")) <= 2000
