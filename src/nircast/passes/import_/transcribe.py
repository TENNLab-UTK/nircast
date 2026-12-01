"""Transcription: an elaborated NIRX graph's nodes become nircast IR nodes.

By now `nirx.elaborate` has turned every built-in neuron into a `PrimitiveInstance`, so
a neuron is one kind of node. Structural nodes are transcribed one-for-one into
`ir.nodes` types, with their stride, padding and delay fields canonicalized.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from functools import cache
from typing import Any

import nir
import numpy as np
from nirx.authoring import PrimitiveInstance
from nirx.metadata import parse_dtype, parse_range, split_metadata
from nirx.primitives.canonical import encode
from nirx.primitives.expr import PrimitiveDef
from nirx.primitives.types import DType
from nirx.semantics import SEMANTICS

from nircast.diagnostics import Severity, emit
from nircast.ir.nodes import (
    STRUCTURAL_TYPES,
    AvgPool2d,
    Conv1d,
    Conv2d,
    Delay,
    Input,
    Node,
    Output,
    Padding,
    PrimitiveNode,
    SumPool2d,
)

__all__ = ["transcribe_node"]


def transcribe_node(
    name: str, node: nir.NIRNode, hierarchy: tuple[str, ...]
) -> Node | None:
    """One node to one IR node. Returns `None` after emitting an error."""
    metadata, owned = split_metadata(getattr(node, "metadata", None))
    if isinstance(node, PrimitiveInstance):
        return _primitive_node(name, node, hierarchy, metadata)
    type_name = type(node).__name__
    if type_name in STRUCTURAL_TYPES:
        return _structural_node(name, node, type_name, hierarchy, metadata, owned)
    emit(
        "unknown-node-type",
        f"{name!r} has node type {type_name!r}, which nircast does not know. "
        f"Structural types are {', '.join(sorted(STRUCTURAL_TYPES))}",
        severity=Severity.ERROR,
    )
    return None


def _primitive_node(
    name: str,
    node: PrimitiveInstance,
    hierarchy: tuple[str, ...],
    metadata: dict[str, object],
) -> PrimitiveNode:
    return PrimitiveNode(
        name=name,
        primitive=node.primitive,
        params=dict(node.params),
        shape=node.shape,
        init=dict(node.init),
        range=dict(node.range),
        origin=_origin(node.primitive),
        hierarchy=hierarchy,
        metadata=metadata,
    )


def _origin(primitive: PrimitiveDef) -> str | None:
    """``"nir.LIF"`` for a primitive that is a semantics set's `LIF`, else `None`."""
    found = _semantics_definitions().get(primitive.name)
    if found is None or found[1] != encode(primitive):
        return None
    return found[0]


@cache
def _semantics_definitions() -> dict[str, tuple[str, str]]:
    """Primitive name to ``(origin, canonical JSON)`` over every semantics set."""
    return {
        definition.primitive.name: (f"nir.{type_name}", encode(definition.primitive))
        for definitions in SEMANTICS.values()
        for type_name, definition in definitions.items()
    }


# -- structural ------------------------------------------------------------------------


def _structural_node(
    name: str,
    node: nir.NIRNode,
    type_name: str,
    hierarchy: tuple[str, ...],
    metadata: dict[str, object],
    known: dict[str, Any],
) -> Node | None:
    cls = STRUCTURAL_TYPES[type_name]
    common: dict[str, Any] = {
        "name": name,
        "in_shape": _shape_of(node, "input"),
        "out_shape": _shape_of(node, "output"),
        "hierarchy": hierarchy,
        "metadata": metadata,
    }

    if cls in (Input, Output):
        return cls(
            **common,
            dtype=_boundary_dtype(known),
            range=_boundary_range(known),
        )

    fields = {
        field.name
        for field in dataclasses.fields(cls)
        if field.name not in common
    }
    extra: dict[str, Any] = {}
    for field_name in fields:
        value = getattr(node, field_name, None)
        if value is None:
            continue
        extra[field_name] = _coerce_field(field_name, value)

    if cls is Delay:
        delay = _integer_delay(name, extra.get("delay"))
        if delay is None:
            return None
        extra["delay"] = delay

    if (cls is Conv1d or cls is Conv2d) and not _resolve_conv_extra(
        name, common, extra, ndim=1 if cls is Conv1d else 2
    ):
        return None
    if (cls is SumPool2d or cls is AvgPool2d) and not _resolve_pool_extra(name, extra):
        return None

    return cls(**common, **extra)


# -- structural: convolution and pooling ---------------------------------------------


def _resolve_conv_extra(
    name: str, common: dict[str, Any], extra: dict[str, Any], *, ndim: int
) -> bool:
    """Canonicalize a conv node's `stride`, `dilation`, `padding` and `groups`.

    `stride`/`dilation` become per-dimension tuples, `padding` becomes
    `ir.nodes.Padding`, and `groups` is checked against the channel counts. Mutates
    `extra`; returns `False` after emitting an error on failure.
    """
    weight = extra["weight"]
    kernel_size = tuple(int(v) for v in weight.shape[2:])
    stride = _spatial_tuple(name, extra["stride"], ndim)
    dilation = _spatial_tuple(name, extra["dilation"], ndim)
    if stride is None or dilation is None:
        return False
    # `nir` shape inference takes input channels from `weight.shape[1]`, which is
    # `in_channels // groups`. Recompute from the weight so `groups > 1` passes the
    # shape check; this equals `nir`'s value when `groups == 1`.
    groups = int(extra["groups"])
    common["in_shape"] = (int(weight.shape[1]) * groups, *common["in_shape"][1:])
    if not _check_groups(
        name, int(common["in_shape"][0]), int(common["out_shape"][0]), groups,
    ):
        return False
    padding = _resolve_padding(name, extra["padding"], kernel_size, stride, dilation)
    if padding is None:
        return False
    extra["stride"] = stride
    extra["dilation"] = dilation
    extra["padding"] = padding
    return True


def _resolve_pool_extra(name: str, extra: dict[str, Any]) -> bool:
    """Canonicalize a pooling node's `kernel_size`, `stride` and `padding`."""
    kernel_size = _spatial_tuple(name, extra["kernel_size"], 2)
    if kernel_size is None:
        return False
    stride = _spatial_tuple(name, extra["stride"], 2)
    if stride is None:
        return False
    padding = _resolve_padding(name, extra["padding"], kernel_size, stride, (1, 1))
    if padding is None:
        return False
    extra["kernel_size"] = kernel_size
    extra["stride"] = stride
    extra["padding"] = padding
    return True


def _spatial_tuple(name: str, value: object, ndim: int) -> tuple[int, ...] | None:
    """A stride/dilation/kernel-size field as a per-dimension tuple.

    Needed because `nir.Conv1d` keeps a bare int where `nir.Conv2d` expands it.
    """
    if isinstance(value, int):
        return (value,) * ndim
    if not isinstance(value, Sequence):
        emit(
            "invalid-nir",
            f"{name!r} expected an int or a sequence of {ndim} spatial dimension(s), "
            f"got {value!r}",
            severity=Severity.ERROR,
        )
        return None
    result = tuple(int(v) for v in value)
    if len(result) != ndim:
        emit(
            "invalid-nir",
            f"{name!r} expected {ndim} spatial dimension(s), got {len(result)}: "
            f"{value!r}",
            severity=Severity.ERROR,
        )
        return None
    return result


def _check_groups(name: str, channels_in: int, channels_out: int, groups: int) -> bool:
    """`groups` must partition both channel counts evenly.

    The evaluator and targets floor-divide by `groups`, so an uneven split would
    silently drop channels.
    """
    if channels_in % groups or channels_out % groups:
        emit(
            "invalid-nir",
            f"{name!r} has groups={groups}, which does not evenly divide "
            f"channels_in={channels_in} or channels_out={channels_out}",
            severity=Severity.ERROR,
        )
        return False
    return True


def _resolve_padding(
    name: str,
    padding: object,
    kernel_size: tuple[int, ...],
    stride: tuple[int, ...],
    dilation: tuple[int, ...],
) -> Padding | None:
    """Padding as one ``(low, high)`` pair per spatial dimension (`ir.nodes.Padding`).

    An int or per-dimension tuple is symmetric. ``"valid"`` is zero padding. ``"same"``
    follows PyTorch: unit stride only, and when ``dilation * (kernel - 1)`` is odd the
    extra pixel goes on the high side. Only convolutions carry string padding.
    """
    ndim = len(kernel_size)
    if isinstance(padding, str):
        if padding == "valid":
            return tuple((0, 0) for _ in range(ndim))
        if padding == "same":
            if any(value != 1 for value in stride):
                emit(
                    "unsupported-option",
                    f"{name!r} has padding='same' with stride={stride}; 'same' "
                    f"padding is only defined for stride=1 in every spatial "
                    f"dimension",
                    severity=Severity.ERROR,
                )
                return None
            pairs = []
            for k, d in zip(kernel_size, dilation, strict=True):
                total = d * (k - 1)
                lo = total // 2
                pairs.append((lo, total - lo))
            return tuple(pairs)
        emit(
            "unsupported-option",
            f"{name!r} has padding={padding!r}; only 'same' and 'valid' string "
            f"padding are supported, alongside an int or per-dimension tuple",
            severity=Severity.ERROR,
        )
        return None
    if isinstance(padding, int):
        return tuple((padding, padding) for _ in range(ndim))
    if not isinstance(padding, Sequence):
        emit(
            "invalid-nir",
            f"{name!r} has padding={padding!r}, which is not an int, a string, or a "
            f"sequence",
            severity=Severity.ERROR,
        )
        return None
    values = tuple(int(v) for v in padding)
    if len(values) != ndim:
        emit(
            "invalid-nir",
            f"{name!r} has {len(values)}-element padding for a {ndim}-D spatial stage",
            severity=Severity.ERROR,
        )
        return None
    return tuple((v, v) for v in values)


#: Fields that stay `ndarray`. Other structural attributes (stride, padding, kernel
#: size, dimension indices) become plain tuples or ints.
_ARRAY_FIELDS = frozenset({"weight", "bias", "delay"})


def _coerce_field(name: str, value: Any) -> Any:
    """Normalize an attribute so the same graph fingerprints alike from file or memory.

    HDF5 round-trips `stride=(1, 1)` as `array([1, 1])` and `groups=1` as
    `np.int64(1)`; without this, in-memory and file graphs would fingerprint
    differently.
    """
    if name in _ARRAY_FIELDS:
        return np.asarray(value)
    if isinstance(value, np.ndarray | list | tuple):
        return tuple(int(item) for item in np.atleast_1d(np.asarray(value)).ravel())
    if isinstance(value, np.integer):
        return int(value)
    return value


def _integer_delay(name: str, delay: Any) -> np.ndarray | None:
    """The delay as int64, or `None` after emitting an error if missing, fractional or
    negative.

    A delay becomes a buffer depth, so it must be a whole number of timesteps.
    """
    if delay is None:
        emit(
            "invalid-nir",
            f"{name!r} is a Delay with no delay",
            severity=Severity.ERROR,
        )
        return None
    values = np.atleast_1d(np.asarray(delay))
    if not np.all(np.isfinite(values)) or np.any(values != np.floor(values)):
        emit(
            "fractional-delay",
            f"{name!r} has a non-integer delay; nircast is discrete-time only, so a "
            f"delay must be a whole number of timesteps",
            severity=Severity.ERROR,
        )
        return None
    if np.any(values < 0):
        emit(
            "fractional-delay",
            f"{name!r} has a negative delay",
            severity=Severity.ERROR,
        )
        return None
    return values.astype(np.int64)


# -- metadata --------------------------------------------------------------------------


def _boundary_dtype(owned: dict[str, Any]) -> DType | None:
    """`nirx.validate` has already refused a malformed value."""
    raw = owned.get("nirx.dtype")
    return None if raw is None else parse_dtype(raw)


def _boundary_range(owned: dict[str, Any]) -> tuple[float, float] | None:
    raw = owned.get("nirx.range")
    return None if raw is None else parse_range(raw)


# -- shapes ----------------------------------------------------------------------------


def _shape_of(node: nir.NIRNode, direction: str) -> tuple[int, ...]:
    """The node's shape, as resolved by the library's own inference.

    May be multi-dimensional (an `IF` after a `Conv2d` is `(C, H, W)`); the neuron
    count is its product.
    """
    types = getattr(node, f"{direction}_type", None) or {}
    if not types:
        return ()
    shape = next(iter(types.values()))
    if shape is None:
        return ()
    return tuple(int(dim) for dim in np.atleast_1d(np.asarray(shape)))
