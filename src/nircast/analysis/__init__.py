"""Analyses over the primitive AST and the graph IRs.

Re-exports the primitive-level analyses (binding time, constant folding, peephole
rewrites, native-integer detection) and the graph recurrence analyses (feedthrough,
combinational cycles, levelization). Analyses that need a graph or the folding
evaluator (`ranges`, `sparsity`, `dce`, `cost_report`) are imported from their own
modules.
"""

from nircast.analysis.binding import Binding, classify, cost_of
from nircast.analysis.fold import fold
from nircast.analysis.native_int import is_native_integer
from nircast.analysis.peephole import peephole
from nircast.analysis.recurrence import (
    CombGraph,
    comb_graph,
    combinational_cycles,
    depth,
    feedthrough,
    levels,
)

__all__ = [
    "Binding",
    "CombGraph",
    "classify",
    "comb_graph",
    "combinational_cycles",
    "cost_of",
    "depth",
    "feedthrough",
    "fold",
    "is_native_integer",
    "levels",
    "peephole",
]
