"""The test corpus: primitive definitions in ``primitives/``, graph builders in
``networks/``."""

from nirx.library import ALIF, IntegerLIF, Izhikevich, RefractoryLIF
from nirx.primitives.dsl import Primitive
from nirx.semantics import SEMANTICS

from tests.corpus.primitives import FIXTURES

__all__ = ["BINDINGS", "BUILTINS", "CORPUS", "LIBRARY"]

#: The shipped primitives, which are also the documented examples.
LIBRARY: list[type[Primitive]] = [ALIF, IntegerLIF, Izhikevich, RefractoryLIF]

#: The built-in NIR node types, under every semantics set that ships. Taken from the
#: registry so a new set is covered by the round-trip and folding suites automatically.
BUILTINS: list[type[Primitive]] = [
    cls for _set in SEMANTICS.values() for cls in _set.values()
]

#: Everything the round-trip and canonical-JSON tests run over.
CORPUS: list[type[Primitive]] = LIBRARY + BUILTINS + FIXTURES

#: One plausible parameter binding per primitive, for tests that need values (folding,
#: evaluation). Chosen to be live: no zero divisor, no negative shift, every gate on, so
#: a test that wants a folding failure has to ask for it.
BINDINGS: dict[str, dict[str, bool | int | float]] = {
    "nirx.alif": {"tau": 20.0, "tau_a": 100.0, "v_th": 1.0, "beta": 0.5},
    "nirx.integer_lif": {"leak_shift": 1, "v_th": 64, "v_reset": 0},
    "nirx.izhikevich": {
        "a": 0.02, "b": 0.2, "c": -65.0, "d": 8.0, "v_th": 30.0, "dt": 0.5,
    },
    "nirx.refractory_lif": {"tau": 20.0, "v_th": 1.0, "r_ref": 3},
    "nir.i": {"r": 1.0},
    "nir.if": {"r": 1.0, "v_threshold": 1.0, "v_reset": 0.0},
    "nir.li": {"tau": 20.0, "r": 1.0, "v_leak": 0.0},
    "nir.lif": {
        "tau": 20.0, "r": 1.0, "v_leak": 0.0, "v_threshold": 1.0, "v_reset": 0.0,
    },
    "nir.cuba_li": {
        "tau_syn": 5.0, "tau_mem": 20.0, "r": 1.0, "v_leak": 0.0, "w_in": 1.0,
    },
    "nir.cuba_lif": {
        "tau_syn": 5.0, "tau_mem": 20.0, "r": 1.0, "v_leak": 0.0,
        "v_threshold": 1.0, "v_reset": 0.0, "w_in": 1.0,
    },
    "nir.threshold": {"threshold": 0.5},
    "nir.scale": {"scale": 2.0},
    # The `spyx` semantics set (`nirx/semantics/spyx.py`): subtractive reset.
    # `v_reset` is declared and bound but never affects the computed value.
    "spyx.if": {"r": 1.0, "v_threshold": 1.0, "v_reset": 0.0},
    "spyx.lif": {
        "tau": 20.0, "r": 1.0, "v_leak": 0.0, "v_threshold": 1.0, "v_reset": 0.0,
    },
    "spyx.cuba_lif": {
        "tau_syn": 5.0, "tau_mem": 20.0, "r": 1.0, "v_leak": 0.0,
        "v_threshold": 1.0, "v_reset": 0.0, "w_in": 1.0,
    },
    "BarrelLIF": {"v_th": 64, "max_shift": 3},
    "FiresFirstLIF": {"tau": 20.0, "r": 1.0, "v_th": 1.0},
    "GatedLIF": {"tau": 20.0, "v_th": 1.0, "gate": 1, "adapt": 4.0},
    "LatchLIF": {"tau": 20.0, "v_th": 1.0},
    "LI": {"tau": 20.0, "r": 1.0},
    "NoisyLIF": {"tau": 20.0, "v_th": 1.0, "noise": 0.1, "jitter": 0.05},
    "DualExpDecay": {"tau": 20.0, "tau_a": 100.0, "v_th": 1.0},
    "Scale": {"scale": 2.0},
    "Threshold": {"threshold": 0.5},
}
