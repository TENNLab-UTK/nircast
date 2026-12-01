"""Re-flow over-long Verilog lines for Verilator, on a copy of the emitted sources.

Verilator's preprocessor refuses a line with more than 40,000 tokens. The emitter prints
one expression per line, and on a large design (the Norse ALIF network with
`event_pipeline=deep`) one `assign` in `net_top.v` is 73,740 characters. The emitted
text must not change (it is hashed, and Vivado/Yosys/iverilog have no such limit), so
the Verilator harness verilates a re-flowed copy (`verilator_sources`) of any file with
a line over `TRIGGER` characters.

`reflow_long_lines` only replaces single spaces with newlines, so the output has the
same length and, since whitespace is insignificant in Verilog, the same design. A space
is a break point only in plain code: never inside a string literal, a `//` or `/* */`
comment, an escaped identifier (`\\foo ` ends at its whitespace), on a compiler
directive line (`` `define `` bodies end at the newline) or next to a based numeric
literal's `'` (`8 'h FF` keeps its spaces).
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["LINE_LIMIT", "TRIGGER", "reflow_long_lines", "verilator_sources"]

#: Characters per line a re-flowed line is wrapped at, far below Verilator's 40,000
#: tokens (a token is at least one character).
LINE_LIMIT = 2000

#: A file is re-flowed only if one of its lines is longer than this. A token is at
#: least one character, so a line of at most 40,000 characters cannot reach Verilator's
#: 40,000-token limit.
TRIGGER = 40_000

# The text just before a space that must not become a break: a lone `'` or a base
# specifier (`'h`, `'sd`, ...) whose value follows after whitespace.
_BASE_BEFORE = re.compile(r"'[sS]?[bBoOdDhH]?$")


def reflow_long_lines(text: str, limit: int = LINE_LIMIT) -> str:
    """Wrap every line longer than `limit` characters at the last safe space before the
    limit (or the first one after it, if the segment has none). Lines within the limit
    are returned untouched."""
    if all(len(line) <= limit for line in text.split("\n")):
        return text
    out = list(text)
    n = len(text)
    i = 0
    state = "code"  # code | string | line_comment | block_comment | escaped
    line_start = 0  # index of the current (output) line's first character
    directive = False  # this source line is a compiler directive (or continues one)
    at_line_head = True  # only whitespace so far on this source line
    last_break = -1  # last safe space on the current output line
    while i < n:
        c = text[i]
        if c == "\n":
            if state in ("line_comment", "escaped"):
                state = "code"
            if state == "string":  # unterminated string: Verilator reports it; resync
                state = "code"
            directive = directive and i > 0 and text[i - 1] == "\\"
            at_line_head = True
            line_start = i + 1
            last_break = -1
            i += 1
            continue
        if at_line_head and c not in " \t":
            at_line_head = False
            if state == "code" and c == "`":
                directive = True
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line_comment"
                i += 2
                continue
            if c == "/" and nxt == "*":
                state = "block_comment"
                i += 2
                continue
            if c == '"':
                state = "string"
            elif c == "\\":
                state = "escaped"
            elif c == " " and not (directive or at_line_head) and _safe_space(text, i):
                last_break = i
        elif state == "string":
            if c == "\\":
                if nxt == "\n":  # a line continuation inside the string
                    line_start = i + 2
                    last_break = -1
                i += 2  # an escaped character, `\"` included
                continue
            if c == '"':
                state = "code"
        elif state == "block_comment":
            if c == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
        elif state == "escaped":
            if c in " \t\r\f":
                state = "code"
                # The terminating whitespace is itself a safe break.
                if c == " " and not directive:
                    last_break = i
        # line_comment: nothing to do until the newline
        if i - line_start >= limit and last_break > line_start:
            out[last_break] = "\n"
            line_start = last_break + 1
            last_break = -1
        i += 1
    return "".join(out)


def _safe_space(text: str, i: int) -> bool:
    """A code-state space at `i` that does not sit inside a based numeric literal."""
    j = i + 1
    while j < len(text) and text[j] in " \t":
        j += 1
    if j < len(text) and text[j] == "'":  # `8 'hFF`: the size before the base
        return False
    k = i
    while k > 0 and text[k - 1] in " \t":
        k -= 1
    return _BASE_BEFORE.search(text[max(0, k - 3) : k]) is None


def verilator_sources(
    build_dir: Path, limit: int = LINE_LIMIT, trigger: int = TRIGGER
) -> list[str]:
    """The `.v` files of `build_dir` to hand to Verilator, sorted by name. A file with a
    line longer than `trigger` is re-flowed (at `limit`) into
    `build_dir/obj_dir/reflowed/<name>` and that copy is passed instead; the emitted
    files are never rewritten."""
    out: list[str] = []
    for path in sorted(build_dir.glob("*.v")):
        text = path.read_text()
        if all(len(line) <= trigger for line in text.split("\n")):
            out.append(str(path))
            continue
        flowed = reflow_long_lines(text, limit)
        copy = build_dir / "obj_dir" / "reflowed" / path.name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(flowed)
        out.append(str(copy))
    return out
