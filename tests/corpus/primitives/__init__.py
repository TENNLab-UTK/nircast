"""Primitive definitions that exercise something the compiler must handle.

`nirx.library` holds primitives a user should copy; this package holds primitives that
put pressure on the implementation, including intentionally wrong ones (a dead state
variable, a dense output port, one failing example per validation check) that must not
sit where users browse for guidance.

``Threshold``, ``Scale``, and ``LI`` shadow built-in NIR node types. `nirx.semantics`
owns the authoritative definitions; these diverge on purpose: ``LI`` integrates by
exponential rather than forward Euler, ``Threshold`` fires on ``>=`` rather than ``>``,
and ``Scale`` is identical and serves as the control. The compiler must treat all of
them alike.

``NoisyLIF`` is the ξ-tap fixture, ``GatedLIF`` the compile-time ``if`` and the
live-versus-deleted domain error, ``DualExpDecay`` the partial-binding fold case with
two independent `exp` calls, ``BarrelLIF`` the runtime shift amount, ``LatchLIF`` the
two-port neuron that feeds through on one port and not the other, and ``FiresFirstLIF``
a primitive whose declared output depends on no input port (the Lava/Loihi ordering).
Parameter values for all of them live in `tests.corpus.BINDINGS`.
"""

from tests.corpus.primitives.barrel_lif import BarrelLIF
from tests.corpus.primitives.dual_exp_decay import DualExpDecay
from tests.corpus.primitives.fires_first_lif import FiresFirstLIF
from tests.corpus.primitives.gated_lif import GatedLIF
from tests.corpus.primitives.latch_lif import LatchLIF
from tests.corpus.primitives.li import LI
from tests.corpus.primitives.noisy_lif import NoisyLIF
from tests.corpus.primitives.scale import Scale
from tests.corpus.primitives.threshold import Threshold

__all__ = [
    "FIXTURES",
    "LI",
    "BarrelLIF",
    "DualExpDecay",
    "FiresFirstLIF",
    "GatedLIF",
    "LatchLIF",
    "NoisyLIF",
    "Scale",
    "Threshold",
]

FIXTURES = [
    BarrelLIF, DualExpDecay, FiresFirstLIF, GatedLIF, LatchLIF, LI, NoisyLIF, Scale,
    Threshold,
]
