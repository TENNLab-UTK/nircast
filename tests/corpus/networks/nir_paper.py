"""The NIR paper's three example networks: a single LIF, the SCNN, and the SRNN.

The test is that all three import and validate; they are the right shape for checking
that a real NIR file survives the import path without needing a trained file.
"""

from __future__ import annotations

import nir
import numpy as np

__all__ = ["SRNN_DELAY", "lif_chain", "scnn", "srnn"]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _lif(n: int, *, tau: float = 20.0) -> nir.LIF:
    """A LIF population of `n` neurons.

    `tau` defaults to 20 timesteps, not seconds: NIRX is unitless with `dt = 1`, so a
    value below 1 makes forward Euler unstable and earns a warning.
    """
    return nir.LIF(
        tau=np.full(n, tau),
        r=np.ones(n),
        v_leak=np.zeros(n),
        v_threshold=np.ones(n),
    )


def _cuba_lif(n: int) -> nir.CubaLIF:
    return nir.CubaLIF(
        tau_syn=np.full(n, 5.0),
        tau_mem=np.full(n, 20.0),
        r=np.ones(n),
        v_leak=np.zeros(n),
        v_threshold=np.ones(n),
        w_in=np.ones(n),
    )


def lif_chain(*, n: int = 4, seed: int = 0) -> nir.NIRGraph:
    """Experiment 1: a single leaky integrate-and-fire neuron under a spike train.

    The width is a parameter so tests can scale it without a second builder.
    """
    rng = _rng(seed)
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "fc": nir.Affine(weight=rng.normal(size=(n, n)), bias=np.zeros(n)),
            "lif": _lif(n),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "fc"), ("fc", "lif"), ("lif", "output")],
        type_check=False,
    )


def scnn(
    *, channels: tuple[int, int] = (2, 4), size: int = 8, classes: int = 4, seed: int =
    0
) -> nir.NIRGraph:
    """Experiment 2: the spiking convolutional network, in miniature.

    The original is 9 layers on N-MNIST; this reproduces the layer sequence (``Conv2d →
    IF → SumPool2d`` twice, then ``Flatten → Affine → IF``) at a size that keeps the
    suite fast.
    """
    rng = _rng(seed)
    c1, c2 = channels
    pooled = size // 4  # two 2x2 pools
    flat = c2 * pooled * pooled

    def conv(in_ch: int, out_ch: int, spatial: int) -> nir.Conv2d:
        return nir.Conv2d(
            input_shape=(spatial, spatial),
            weight=rng.normal(size=(out_ch, in_ch, 3, 3)),
            bias=np.zeros(out_ch),
            stride=1,
            padding=1,
            dilation=1,
            groups=1,
        )

    def integrate_and_fire(shape: tuple[int, ...]) -> nir.IF:
        # Parameters carry the feature-map shape, not a flattened length: an `IF` after
        # a `Conv2d` is elementwise over `(C, H, W)`, and its `N` is the product. This
        # puts a multi-dimensional population through import.
        return nir.IF(r=np.ones(shape), v_threshold=np.ones(shape))

    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([c1, size, size])}),
            "conv1": conv(c1, c1, size),
            "if1": integrate_and_fire((c1, size, size)),
            "pool1": nir.SumPool2d(
                kernel_size=np.array([2, 2]),
                stride=np.array([2, 2]),
                padding=np.array([0, 0]),
            ),
            "conv2": conv(c1, c2, size // 2),
            "if2": integrate_and_fire((c2, size // 2, size // 2)),
            "pool2": nir.SumPool2d(
                kernel_size=np.array([2, 2]),
                stride=np.array([2, 2]),
                padding=np.array([0, 0]),
            ),
            "flatten": nir.Flatten(
                input_type={"input": np.array([c2, pooled, pooled])},
                start_dim=0,
                end_dim=-1,
            ),
            "fc": nir.Affine(
                weight=rng.normal(size=(classes, flat)), bias=np.zeros(classes)
            ),
            "if3": integrate_and_fire((classes,)),
            "output": nir.Output(output_type={"output": np.array([classes])}),
        },
        edges=[
            ("input", "conv1"),
            ("conv1", "if1"),
            ("if1", "pool1"),
            ("pool1", "conv2"),
            ("conv2", "if2"),
            ("if2", "pool2"),
            ("pool2", "flatten"),
            ("flatten", "fc"),
            ("fc", "if3"),
            ("if3", "output"),
        ],
        type_check=False,
    )


#: The name cycle breaking gives the delay it inserts on the SRNN's recurrent edge.
#: `srnn(delay=1)` writes that delay down, and making it explicit must produce identical
#: IR, not merely similar IR.
SRNN_DELAY = "recurrent__to__hidden__delay"


def srnn(
    *, hidden: int = 8, classes: int = 4, seed: int = 0, delay: int | None = None
) -> nir.NIRGraph:
    """Experiment 3: the spiking recurrent network, one hidden CuBa-LIF layer.

    The graph contains a cycle: `hidden → recurrent → hidden` has no delay, so it is
    combinational and cycle breaking inserts one. Import must not reject it.

    Pass `delay=1` for the same network with the delay written down, which is what a
    user does to silence `warning[implicit-delay]`.
    """
    rng = _rng(seed)
    recurrent_edges = (
        [("recurrent", "hidden")]
        if delay is None
        else [("recurrent", SRNN_DELAY), (SRNN_DELAY, "hidden")]
    )
    explicit = (
        {} if delay is None else {SRNN_DELAY: nir.Delay(delay=np.full(hidden, delay))}
    )
    return nir.NIRGraph(
        nodes={
            **explicit,
            "input": nir.Input(input_type={"input": np.array([hidden])}),
            "fc_in": nir.Affine(
                weight=rng.normal(size=(hidden, hidden)), bias=np.zeros(hidden)
            ),
            "hidden": _cuba_lif(hidden),
            "recurrent": nir.Linear(weight=rng.normal(size=(hidden, hidden))),
            "fc_out": nir.Affine(
                weight=rng.normal(size=(classes, hidden)), bias=np.zeros(classes)
            ),
            "readout": nir.LI(
                tau=np.full(classes, 10.0),
                r=np.ones(classes),
                v_leak=np.zeros(classes),
            ),
            "output": nir.Output(output_type={"output": np.array([classes])}),
        },
        edges=[
            ("input", "fc_in"),
            ("fc_in", "hidden"),
            ("hidden", "recurrent"),
            *recurrent_edges,
            ("hidden", "fc_out"),
            ("fc_out", "readout"),
            ("readout", "output"),
        ],
        type_check=False,
    )
