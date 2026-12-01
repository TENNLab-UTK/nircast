"""Graph builders for the test corpus.

Builders, not committed files: HDF5 is not byte-reproducible (chunk allocation, B-tree
layout and compression settings leak in), so a committed binary would churn. Tests
write one to a temp path when they need a file.

The builders reproduce NIR's three example networks as topologies (right node types,
right wiring) with tiny channel counts and seeded weights. Import, flattening,
desugaring and validation never read a weight value.

`hairball.py` is generated instead: one seeded draw rendered either as one node per
neuron or as a coalesced population, so both renderings must normalize to the same
`PopulationGraph`.

Every builder takes shape arguments and a seed, so callers can ask for a larger
instance of the same topology.
"""

from collections.abc import Callable

import nir

from tests.corpus.networks.custom import (
    custom_alif,
    latch_net,
    mixed_net,
    narrowing_source,
    noisy,
)
from tests.corpus.networks.hairball import hairball
from tests.corpus.networks.nir_paper import SRNN_DELAY, lif_chain, scnn, srnn
from tests.corpus.networks.shapes import (
    ambiguous_subgraph,
    biased_delay,
    delayed,
    input_less,
    nested,
    unreachable,
)
from tests.corpus.networks.trajectories import TRAJECTORY_NODES, trajectory_net

__all__ = [
    "EXPECTED_DIAGNOSTICS",
    "NETWORKS",
    "SRNN_DELAY",
    "TRAJECTORY_NODES",
    "ambiguous_subgraph",
    "biased_delay",
    "custom_alif",
    "delayed",
    "hairball",
    "input_less",
    "latch_net",
    "lif_chain",
    "mixed_net",
    "narrowing_source",
    "nested",
    "noisy",
    "scnn",
    "srnn",
    "trajectory_net",
    "unreachable",
]

#: The graphs that must import. The last four hold custom primitives and so exist only
#: as `.nirx`; the rest are vanilla NIR. Excludes the fixtures built to fail, which each
#: test names directly. Every builder takes keyword-only shape and seed arguments.
NETWORKS: dict[str, Callable[..., nir.NIRGraph]] = {
    "lif_chain": lif_chain,
    "scnn": scnn,
    "srnn": srnn,
    "nested": nested,
    "delayed": delayed,
    "hairball": hairball,
    "input_less": input_less,
    "biased_delay": biased_delay,
    "custom_alif": custom_alif,
    "latch_net": latch_net,
    "mixed_net": mixed_net,
    "noisy": noisy,
}

#: Diagnostics a network is expected to produce, by code. The SRNN's recurrent edge is a
#: combinational cycle, so importing it warns; that is cycle breaking working as
#: intended.
EXPECTED_DIAGNOSTICS: dict[str, tuple[str, ...]] = {"srnn": ("implicit-delay",)}
