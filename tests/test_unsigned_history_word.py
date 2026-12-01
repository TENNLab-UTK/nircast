"""A graded population whose neurons/cores mix signed and unsigned output words.

`word_length` reserves no sign bit for a range analysis proved non-negative, so the top
bit of an unsigned word is a magnitude bit. Two consequences, in both archs:

1. Width. A signed history must hold every unsigned member's word plus one bit
   (`structure.py::population_hist_width`); at the max of the members' widths, a 12-bit
   unsigned 8.0 (raw 2048) stored into a 12-bit signed history reads back as -8.0.
2. Extension. A member narrower than the history word is extended by its own
   signedness (`emit.py::_build_core_module`'s `_to_own_width` and the spatial `hist0`
   bus); sign-extending would turn 8.0 in a 12-bit unsigned word into -8.0 in a 13-bit
   signed history.

Only graded (multi-bit history) populations are affected: a spiking population's history
is one bit. From `hwsim/fuzz_event.py` seed 45;
`hwsim/test_unsigned_history_word_verilator.py` is the RTL == plan check.
"""

from __future__ import annotations

import nir
import numpy as np
import pytest
from hwsim.fuzz_event import _input, _output

from nircast.targets.verilog.emit import render_modules
from nircast.targets.verilog.lower import lower as v_lower
from nircast.targets.verilog.rtl_printer import print_module
from nircast.targets.verilog.structure import hist_widths_and_signs, referenced_sources
from tests.test_verilog_lower import _config, _normalized
from tests.test_verilog_overlap import FirstLI

#: Rows 2-3 take only non-negative weights (an unsigned word, range [0, 8], clamped at
#: 8.0 = raw 2048); rows 0-1 take mixed weights. "equal": row 0-1's signed word is as
#: wide as the unsigned one (12 bits, i=3); "narrower": it is wider (13 bits, i=4).
WEIGHTS = {
    "equal": [[0.5, -0.75, 0.5], [-0.5, 0.25, 0.75]],
    "narrower": [[-1.5, -0.75, 1.5], [-0.5, 1.25, -1.75]],
}
_POSITIVE = [[1.5, 1.0, 0.75], [1.25, 1.0, 1.5]]


def unsigned_member_graph(variant: str, *, reader: bool = True):
    """`input -> Linear -> FirstLI(4)` [`-> Linear -> FirstLI(2)`] `-> output`. At 2
    cores (cores arch, `reader=False`) rows 0-1 and 2-3 land on separate cores; the
    reader adds a downstream population that reads the graded history."""
    w = np.array(WEIGHTS[variant] + _POSITIVE)
    nodes = {"input": _input(3), "w0": nir.Linear(weight=w), "p0": FirstLI(shape=(4,))}
    edges = [("input", "w0"), ("w0", "p0")]
    last, n_out = "p0", 4
    if reader:
        w1 = np.array([[0.5, 0, 0.25, 0], [0, 0.25, 0, 0.5]])
        nodes["w1"] = nir.Linear(weight=w1)
        nodes["p1"] = FirstLI(shape=(2,))
        edges += [("p0", "w1"), ("w1", "p1")]
        last, n_out = "p1", 2
    nodes["output"] = _output(n_out)
    edges.append((last, "output"))
    return _normalized(nir.NIRGraph(nodes=nodes, edges=edges, type_check=False))


def stimulus(T: int = 24) -> np.ndarray:
    x = np.ones((T, 3), dtype=np.int64)
    x[::7] = 0
    return x


def _l0_words(plan):
    members = [c for c in plan.cores if c.population.startswith("FirstLI@L0")] or [
        n for n in plan.neurons if n.population.startswith("FirstLI@L0")
    ]
    return [m.output_widths["output"] for m in members]


@pytest.mark.parametrize("arch", ["cores", "spatial"])
def test_a_signed_history_word_holds_every_unsigned_member(arch: str) -> None:
    plan = v_lower(
        unsigned_member_graph("equal", reader=False), _config(), arch=arch,
        **({"cores": 2} if arch == "cores" else {}),
    )
    words = _l0_words(plan)
    assert any(w.signed for w in words) and not all(w.signed for w in words)
    unsigned_w = max(w.w for w in words if not w.signed)
    assert unsigned_w >= max(w.w for w in words if w.signed)  # the "equal" shape
    widths, signs = hist_widths_and_signs(plan, referenced_sources(plan))
    (pid,) = [p for p in widths if p.startswith("FirstLI@L0")]
    assert signs[pid]
    assert widths[pid] == unsigned_w + 1  # unsigned_w alone would read 8.0 back as -8.0


def test_an_all_unsigned_or_all_signed_history_keeps_its_width() -> None:
    """The extra bit is only for a mixed history."""
    from nircast.targets.verilog.plan import WordLength
    from nircast.targets.verilog.structure import population_hist_width

    class _M:
        is_event = False

        def __init__(self, w: WordLength) -> None:
            self.output_widths = {"output": w}

    u12, u10 = WordLength(w=12, i=4, f=8, signed=False), WordLength(10, 2, 8, False)
    s12, s13 = WordLength(w=12, i=3, f=8, signed=True), WordLength(13, 4, 8, True)
    assert population_hist_width([_M(u12), _M(u10)]) == 12
    assert population_hist_width([_M(s12), _M(s13)]) == 13
    assert population_hist_width([_M(s13), _M(u12)]) == 13
    assert population_hist_width([_M(s12), _M(u12)]) == 13
    assert population_hist_width([_M(s12), _M(u10)]) == 12


def test_a_narrower_unsigned_core_word_is_zero_extended_into_the_history() -> None:
    plan = v_lower(unsigned_member_graph("narrower", reader=False), _config(),
                   arch="cores", cores=2)
    words = {c.id: c.output_widths["output"] for c in plan.cores}
    (unsigned_core,) = [cid for cid, w in words.items() if not w.signed]
    signed_w = max(w.w for w in words.values() if w.signed)
    assert words[unsigned_core].w < signed_w  # the sign-extension shape
    modules = render_modules(plan)
    (name,) = [k for k in modules if k.endswith(unsigned_core.replace("@", "_")
                                                 .replace("#", "_"))]
    text = print_module(modules[name])
    (line,) = [ln for ln in text.splitlines() if "assign commit_value" in ln]
    pad = signed_w - words[unsigned_core].w
    assert f"{{{pad}'d0, " in line, line  # sign extension gives -8.0
