"""One failing example per check graph import owns.

Also checks that several errors are reported at once: a file with fifty dangling edges
should take one run to diagnose, not fifty, which is what `emit(severity=ERROR)` inside
`collect()` provides.

Diagnostics graph import cannot reach are absent: a combinational cycle needs cycle
breaking, a custom node's missing parameter needs port addressing, and a missing
boundary dtype is only an error once a numeric domain has been chosen.
"""

from __future__ import annotations

import nir
import numpy as np
import pytest
from nirx.diagnostics import NirxError

from nircast.diagnostics import NircastError, NircastErrors, collect
from nircast.passes.import_ import import_graph
from nircast.passes.import_.validate import SCALE_GUARD
from tests.corpus.networks import delayed, lif_chain


def _fails(graph: nir.NIRGraph, **kwargs: object) -> NirxError:
    with pytest.raises(NirxError) as caught:
        import_graph(graph, **kwargs)  # type: ignore[arg-type]
    return caught.value


# -- structural ------------------------------------------------------------------------


def test_dangling_edge() -> None:
    graph = lif_chain()
    graph.edges.append(("lif", "nowhere"))
    error = _fails(graph)
    assert error.code == "dangling-edge"
    assert "nowhere" in str(error)


def test_duplicate_edge() -> None:
    graph = lif_chain()
    graph.edges.append(("input", "fc"))
    assert _fails(graph).code == "duplicate-edge"


def test_unknown_node_type() -> None:
    graph = lif_chain()
    graph.nodes["mystery"] = nir.Conv1d(
        input_shape=4,
        weight=np.ones((1, 1, 3)),
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=np.zeros(1),
    )
    # Conv1d is known; swap in something that is not.
    graph.nodes["mystery"] = object()  # type: ignore[assignment]
    assert _fails(graph).code == "unknown-node-type"


def test_a_reserved_character_in_a_node_name() -> None:
    """`:` is reserved for port addressing, since `.` is taken by flattening."""
    graph = lif_chain()
    graph.nodes["bad:name"] = graph.nodes.pop("lif")
    graph.edges = [("input", "fc"), ("fc", "bad:name"), ("bad:name", "output")]
    error = _fails(graph)
    assert error.code == "reserved-character"
    assert "addressing ports" in str(error)


# -- semantic --------------------------------------------------------------------------


def test_shape_mismatch_across_an_edge() -> None:
    graph = lif_chain(n=4)
    graph.nodes["lif"] = nir.LIF(
        tau=np.full(7, 20.0),
        r=np.ones(7),
        v_leak=np.zeros(7),
        v_threshold=np.ones(7),
    )
    error = _fails(graph)
    assert error.code in {"shape-mismatch", "invalid-nir"}


def test_a_fractional_delay_is_rejected() -> None:
    """Discrete-time only; a `Delay` becomes a register count."""
    error = _fails(delayed(steps=1.5))
    assert error.code == "fractional-delay"
    assert "whole number of timesteps" in str(error)


def test_a_negative_delay_is_rejected() -> None:
    assert _fails(delayed(steps=-2.0)).code == "fractional-delay"


# -- desugaring ------------------------------------------------------------------------


def test_an_unknown_semantics_set_lists_what_exists() -> None:
    error = _fails(lif_chain(), semantics="rockpool")
    assert error.code == "unknown-semantics"
    assert "nir" in str(error)


def test_an_unknown_key_in_our_metadata_namespace_is_an_error() -> None:
    """Strict where we own the semantics.

    A typo'd `nirx.sematics` silently compiling under the default set is the
    silent-mismatch class this project exists to eliminate, so it is an error, while a
    key outside the namespace is carried without comment.
    """
    graph = lif_chain()
    graph.nodes["lif"].metadata = {"nirx.sematics": "nir"}
    error = _fails(graph)
    assert error.code == "unknown-metadata"
    assert "typo" in str(error)


def test_a_bad_boundary_dtype_is_an_error() -> None:
    graph = lif_chain()
    graph.nodes["input"].metadata = {"nirx.dtype": "float32"}
    assert _fails(graph).code == "type"


def test_a_bad_boundary_range_is_an_error() -> None:
    graph = lif_chain()
    graph.nodes["input"].metadata = {"nirx.range": [0.0, 1.0, 2.0]}
    assert _fails(graph).code == "type"


def test_same_padding_refuses_a_nonunit_stride() -> None:
    """`padding='same'` with `stride != 1` is refused, as PyTorch does.

    A strided 'same' convolution cannot in general reproduce the input's size, so there
    is nothing sound to resolve it to (`passes/import_/desugar.py`).
    """
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2, 6, 6])}),
            "conv": nir.Conv2d(
                input_shape=(6, 6),
                weight=np.zeros((2, 2, 3, 3)),
                bias=np.zeros(2),
                stride=2,
                padding="same",
                dilation=1,
                groups=1,
            ),
            # `nir.Conv2d`'s `calculate_conv_output` returns the input shape for
            # `padding="same"` regardless of `stride`, so the declared output must match
            # that shape for the graph to reach desugaring's stride check rather than
            # failing shape-consistency first.
            "output": nir.Output(output_type={"output": np.array([2, 6, 6])}),
        },
        edges=[("input", "conv"), ("conv", "output")],
        type_check=False,
    )
    error = _fails(graph)
    assert error.code == "unsupported-option"
    assert "stride" in str(error)


def test_a_wrong_length_stride_is_rejected() -> None:
    """A wrong-dimensionality `stride`/`dilation`/`kernel_size`/`padding` is rejected.

    `nir.Conv2d.__post_init__` never validates a tuple's length (it only wraps a bare
    int), so a 3-element stride on a 2-D convolution passes the library and produces a
    meaningless output shape; `passes/import_/desugar.py::_spatial_tuple` catches it.
    """
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1, 6, 6])}),
            "conv": nir.Conv2d(
                input_shape=(6, 6),
                weight=np.zeros((2, 1, 3, 3)),
                bias=np.zeros(2),
                stride=(1, 1, 1),  # type: ignore[arg-type]
                padding=0,
                dilation=1,
                groups=1,
            ),
            "output": nir.Output(output_type={"output": np.array([2, 4, 4])}),
        },
        edges=[("input", "conv"), ("conv", "output")],
        type_check=False,
    )
    error = _fails(graph)
    assert error.code == "invalid-nir"
    assert "2 spatial dimension" in str(error)
    assert "got 3" in str(error)


def test_groups_must_evenly_divide_the_channel_counts() -> None:
    """`groups` must divide the channel counts.

    `ir/eval.py`'s `_conv1d`/`_conv2d` floor-divide `channels // groups`, which would
    drop the remainder channels instead of erroring.
    """
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1, 6, 6])}),
            "conv": nir.Conv2d(
                input_shape=(6, 6),
                weight=np.zeros((3, 1, 3, 3)),
                bias=np.zeros(3),
                stride=1,
                padding=1,
                dilation=1,
                groups=2,
            ),
            "output": nir.Output(output_type={"output": np.array([3, 6, 6])}),
        },
        edges=[("input", "conv"), ("conv", "output")],
        type_check=False,
    )
    error = _fails(graph)
    assert error.code == "invalid-nir"
    assert "groups=2" in str(error)


# -- reporting -------------------------------------------------------------------------


def test_several_errors_are_reported_together() -> None:
    """Fifty dangling edges, one run."""
    graph = lif_chain()
    graph.edges.extend([("lif", "nowhere"), ("gone", "output"), ("input", "fc")])
    with pytest.raises(NircastErrors) as caught:
        import_graph(graph)
    codes = [d.code for d in caught.value.diagnostics]
    assert codes.count("dangling-edge") == 2
    assert "duplicate-edge" in codes
    assert str(caught.value).count("\n") >= 2


def test_a_batch_still_answers_as_a_single_error() -> None:
    """`NircastErrors` subclasses `NircastError`, so existing handlers keep working."""
    graph = lif_chain()
    graph.edges.append(("lif", "nowhere"))
    with pytest.raises(NircastError) as caught:
        import_graph(graph)
    assert isinstance(caught.value, NircastErrors)
    assert caught.value.code == "dangling-edge"


def test_a_caller_may_collect_instead_of_catching() -> None:
    """Warnings reach an outer `collect()` though each phase collects internally."""
    with collect() as found:
        import_graph(lif_chain(n=4))
    assert [d.code for d in found] == []


def test_the_scale_guard_is_a_warning_not_an_error() -> None:
    """A slow import is annoying, not wrong; the fix is the exporter's."""
    n = 1
    nodes: dict[str, nir.NIRNode] = {
        "input": nir.Input(input_type={"input": np.array([n])})
    }
    edges = []
    previous = "input"
    for index in range(SCALE_GUARD + 1):
        name = f"n{index:06d}"
        nodes[name] = nir.LIF(
            tau=np.full(n, 20.0),
            r=np.ones(n),
            v_leak=np.zeros(n),
            v_threshold=np.ones(n),
        )
        edges.append((previous, name))
        previous = name
    nodes["output"] = nir.Output(output_type={"output": np.array([n])})
    edges.append((previous, "output"))

    with collect() as found:
        import_graph(
            nir.NIRGraph(nodes=nodes, edges=edges, type_check=False), verify=False
        )
    assert any(d.code == "graph-scale" for d in found)
