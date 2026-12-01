"""Analytic solutions for the built-in node types, under constant drive.

The `LI`, `IF`, `I` and refractory `LIF` trajectories with analytic spike times. Whether
an `LI` definition computes eq. 3 cannot be answered by reading an AST, and a structural
test passes with the leak term dropped.

These expectations are independent of the compiler: nothing here imports `interp`, the
op registry or the AST. They are the ODE solutions written out by hand, so comparing
them against `interp.step` compares two derivations. A graph evaluator must reproduce
the same trajectories at N = 1.

Every scenario uses a constant input, which is what makes a closed form exist; the
property under test is the update equation, not the input handling.

The membrane closed forms describe an unreset trajectory, so each is valid only for ``t
< first_spike``. Past that point the analytic statement is the spike time itself.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

__all__ = ["TRAJECTORIES", "Trajectory"]


@dataclass(frozen=True, slots=True)
class Trajectory:
    """One built-in, one constant drive, and what it must do."""

    primitive_name: str
    params: dict[str, float]
    #: The value present on the ``input`` port at every timestep.
    drive: float
    steps: int
    #: Membrane potential after ``t`` steps from ``v = 0``, ignoring reset. Valid for
    #: ``1 <= t < first_spike``.
    membrane: Callable[[int], float]
    #: Synaptic current after ``t`` steps, for the two-state nodes. Never reset, so it
    #: stays valid for the whole run.
    synapse: Callable[[int], float] | None = None

    @property
    def first_spike(self) -> int | None:
        """The first ``t`` whose membrane exceeds the threshold, or ``None``.

        Derived by scanning the closed form, not by simulating. The comparison is
        strictly ``>``: `nir.if`'s scenario lands on its threshold, where ``>=`` would
        fire a timestep early.
        """
        threshold = self.params.get("v_threshold")
        if threshold is None:
            return None
        return next(
            (t for t in range(1, self.steps + 1) if self.membrane(t) > threshold),
            None,
        )


def _integrator(r: float, drive: float) -> Callable[[int], float]:
    """``v̇ = R·i`` at ``dt = 1``: a straight line, since nothing bounds it."""
    return lambda t: t * r * drive


def _leaky(tau: float, r: float, v_leak: float, drive: float) -> Callable[[int], float]:
    """``τ·v̇ = (v_leak - v) + R·i``, forward Euler from ``v(0) = 0``.

    The recurrence ``v ← (1-a)·v + a·(v_leak + R·i)`` with ``a = 1/τ`` is geometric, so
    it converges to ``v* = v_leak + R·i`` as ``v(t) = v*·(1 - (1-a)^t)``.
    """
    decay = 1 - 1 / tau
    fixed_point = v_leak + r * drive
    return lambda t: fixed_point * (1 - decay**t)


def _cuba(
    tau_syn: float,
    tau_mem: float,
    r: float,
    v_leak: float,
    w_in: float,
    drive: float,
) -> tuple[Callable[[int], float], Callable[[int], float]]:
    """The two-pole solution: a geometric synapse driving a geometric membrane.

    The synapse converges to ``I* = w_in·s`` on its own. Substituting it into the
    membrane recurrence and summing the convolution gives a difference of the two poles.
    Requires ``τ_syn ≠ τ_mem``; equal time constants make the poles coincide and add a
    ``t·rho^t`` term, which no test here needs.
    """
    assert tau_syn != tau_mem, "the two-pole form is singular at equal time constants"
    syn_decay = 1 - 1 / tau_syn
    mem_decay = 1 - 1 / tau_mem
    a = 1 / tau_mem
    current = w_in * drive
    ratio = syn_decay / mem_decay

    def synapse(t: int) -> float:
        return current * (1 - syn_decay**t)

    def membrane(t: int) -> float:
        steady = (v_leak + r * current) * (1 - mem_decay**t)
        transient = (
            a * r * current * ratio * (syn_decay**t - mem_decay**t) / (ratio - 1)
        )
        return steady - transient

    return membrane, synapse


_CUBA_PARAMS = {
    "tau_syn": 5.0,
    "tau_mem": 20.0,
    "r": 1.3,
    "v_leak": -0.2,
    "w_in": 0.7,
}
_CUBA_DRIVE = 0.9
_CUBA_MEMBRANE, _CUBA_SYNAPSE = _cuba(drive=_CUBA_DRIVE, **_CUBA_PARAMS)

TRAJECTORIES: list[Trajectory] = [
    Trajectory(
        primitive_name="nir.i",
        params={"r": 1.5},
        drive=0.4,
        steps=20,
        membrane=_integrator(r=1.5, drive=0.4),
    ),
    Trajectory(
        # `v_leak` is non-zero and opposes the drive: with `v_leak = 0` the leak term
        # degenerates to `-v` and a definition that dropped `v_leak` would still pass.
        primitive_name="nir.li",
        params={"tau": 20.0, "r": 1.0, "v_leak": -0.5},
        drive=0.3,
        steps=100,
        membrane=_leaky(tau=20.0, r=1.0, v_leak=-0.5, drive=0.3),
    ),
    Trajectory(
        # 0.25 per step against a threshold of 1.0 puts `v` on the threshold at t = 4,
        # exactly representable in binary floating point. Strict `>` fires at t = 5;
        # `>=` at t = 4.
        primitive_name="nir.if",
        params={"r": 0.5, "v_threshold": 1.0, "v_reset": 0.0},
        drive=0.5,
        steps=12,
        membrane=_integrator(r=0.5, drive=0.5),
    ),
    Trajectory(
        primitive_name="nir.lif",
        params={
            "tau": 20.0,
            "r": 1.0,
            "v_leak": -0.2,
            "v_threshold": 0.3,
            "v_reset": 0.0,
        },
        drive=1.0,
        steps=60,
        membrane=_leaky(tau=20.0, r=1.0, v_leak=-0.2, drive=1.0),
    ),
    Trajectory(
        primitive_name="nir.cuba_li",
        params=dict(_CUBA_PARAMS),
        drive=_CUBA_DRIVE,
        steps=60,
        membrane=_CUBA_MEMBRANE,
        synapse=_CUBA_SYNAPSE,
    ),
    Trajectory(
        primitive_name="nir.cuba_lif",
        params={**_CUBA_PARAMS, "v_threshold": 0.09, "v_reset": 0.0},
        drive=_CUBA_DRIVE,
        steps=60,
        membrane=_CUBA_MEMBRANE,
        synapse=_CUBA_SYNAPSE,
    ),
]
