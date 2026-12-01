"""One randomly connected recurrent network, rendered two ways.

A hairball exported as one node per neuron and the same network in population form must
normalize to an identical `PopulationGraph`. One draw of weights and delays feeds both
renderings, so they cannot drift apart.

    form="neurons"      n LIF nodes of shape (1,), one Linear per synapse
    form="population"   one LIF node of shape (n,), one Linear per *delay value*

The population form is the D-bucket decomposition: a single elementwise `Delay` cannot
express per-synapse delays, so each distinct delay value gets its own weight matrix,
masked to the synapses carrying it.

Fully delayed, the network levelizes to depth 1 (every path between neurons passes
through a register). Undelayed, every cycle is combinational and delays must be
inserted.

The boundary is symmetric between the forms: each neuron is fed by its own one-hot row
of a `Linear` and writes back through its own one-hot column, which fuses into the
identity block the population form spells directly.

Neuron names are zero-padded on purpose. Normalization orders a population's members by
a sort of their original node names, so unpadded names at `n = 12` sort as
`n0, n1, n10, n11, n2, …` and the two renderings would differ by a permutation.
Padding makes that permutation the identity.
"""

from __future__ import annotations

import nir
import numpy as np

__all__ = ["hairball"]


def _lif(n: int) -> nir.LIF:
    return nir.LIF(
        tau=np.full(n, 20.0),
        r=np.ones(n),
        v_leak=np.zeros(n),
        v_threshold=np.ones(n),
    )


def _draw(
    n: int, density: float, seed: int, delay: int | tuple[int, int] | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Weights (post, pre) and, if asked for, a delay per synapse.

    The diagonal is always connected, so the graph always contains a cycle regardless
    of the seed.
    """
    rng = np.random.default_rng(seed)
    mask = rng.random((n, n)) < density
    np.fill_diagonal(mask, True)
    weights = rng.normal(size=(n, n)) * mask

    if delay is None:
        return weights, None
    if isinstance(delay, tuple):
        low, high = delay
        delays = rng.integers(low, high + 1, size=(n, n))
    else:
        delays = np.full((n, n), delay)
    return weights, delays * mask


def hairball(
    *,
    n: int = 8,
    density: float = 0.25,
    seed: int = 0,
    form: str = "neurons",
    delay: int | tuple[int, int] | None = 1,
) -> nir.NIRGraph:
    """A recurrent hairball. `delay=None` leaves every cycle combinational."""
    if form not in ("neurons", "population"):
        raise ValueError(f"form must be 'neurons' or 'population', not {form!r}")
    weights, delays = _draw(n, density, seed, delay)
    build = _as_neurons if form == "neurons" else _as_population
    return build(n, weights, delays)


def _as_neurons(
    n: int, weights: np.ndarray, delays: np.ndarray | None
) -> nir.NIRGraph:
    """One node per neuron and one per synapse, as an EONS export would produce."""
    width = len(str(n - 1))

    def label(index: int) -> str:
        return f"{index:0{width}d}"

    nodes: dict[str, nir.NIRNode] = {
        "input": nir.Input(input_type={"input": np.array([n])}),
        "output": nir.Output(output_type={"output": np.array([n])}),
    }
    edges: list[tuple[str, str]] = []

    for index in range(n):
        tag = label(index)
        nodes[f"n{tag}"] = _lif(1)
        nodes[f"in{tag}"] = nir.Linear(weight=np.eye(n)[index : index + 1])
        nodes[f"out{tag}"] = nir.Linear(weight=np.eye(n)[:, index : index + 1])
        edges += [
            ("input", f"in{tag}"),
            (f"in{tag}", f"n{tag}"),
            (f"n{tag}", f"out{tag}"),
            (f"out{tag}", "output"),
        ]

    for post, pre in zip(*np.nonzero(weights != 0), strict=True):
        synapse = f"syn{label(pre)}_{label(post)}"
        nodes[synapse] = nir.Linear(weight=np.array([[weights[post, pre]]]))
        edges.append((f"n{label(pre)}", synapse))
        if delays is None:
            edges.append((synapse, f"n{label(post)}"))
            continue
        register = f"dly{label(pre)}_{label(post)}"
        nodes[register] = nir.Delay(delay=np.full(1, delays[post, pre]))
        edges += [(synapse, register), (register, f"n{label(post)}")]

    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


def _as_population(
    n: int, weights: np.ndarray, delays: np.ndarray | None
) -> nir.NIRGraph:
    """The same network already coalesced: one population, one block per delay value."""
    nodes: dict[str, nir.NIRNode] = {
        "input": nir.Input(input_type={"input": np.array([n])}),
        "in_all": nir.Linear(weight=np.eye(n)),
        "pop": _lif(n),
        "out_all": nir.Linear(weight=np.eye(n)),
        "output": nir.Output(output_type={"output": np.array([n])}),
    }
    edges: list[tuple[str, str]] = [
        ("input", "in_all"),
        ("in_all", "pop"),
        ("pop", "out_all"),
        ("out_all", "output"),
    ]

    if delays is None:
        nodes["syn"] = nir.Linear(weight=weights)
        edges += [("pop", "syn"), ("syn", "pop")]
        return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)

    for value in sorted({int(d) for d in delays[weights != 0]}):
        bucket = f"syn_d{value}"
        register = f"dly_d{value}"
        nodes[bucket] = nir.Linear(weight=weights * (delays == value))
        nodes[register] = nir.Delay(delay=np.full(n, value))
        edges += [("pop", bucket), (bucket, register), (register, "pop")]

    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)
