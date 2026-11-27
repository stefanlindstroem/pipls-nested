"""Defensive array storage and common observation-index checks."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]


def _read_only_float_array(
    value: ArrayLike,
    *,
    name: str,
    ndim: int = 1,
    require_finite: bool = True,
) -> FloatArray:
    """Return a defensive read-only float64 copy with basic storage checks."""

    array = np.array(value, dtype=np.float64, copy=True)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional; got shape {array.shape}.")
    if require_finite and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    array.setflags(write=False)
    return array


def _read_only_int_array(
    value: ArrayLike,
    *,
    name: str,
    ndim: int = 1,
) -> IntArray:
    """Return a defensive read-only platform-integer copy."""

    raw = np.asarray(value)
    if raw.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional; got shape {raw.shape}.")
    if raw.dtype.kind not in "iu" or raw.dtype.kind == "b":
        raise ValueError(f"{name} must contain integers.")
    array = np.array(raw, dtype=np.intp, copy=True)
    array.setflags(write=False)
    return array


def _as_index_array(
    index: ArrayLike, *, name: str, n_samples: int | None = None,
) -> IntArray:
    """Return distinct nonnegative observation indices as a read-only copy."""

    array = np.asarray(index)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}.")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if array.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integer indices.")
    if n_samples is not None and (np.any(array < 0) or np.any(array >= n_samples)):
        raise ValueError(f"{name} contains an index outside [0, {n_samples}).")
    if np.any(array < 0) or np.any(array > np.iinfo(np.intp).max):
        raise ValueError(f"{name} must contain representable nonnegative indices.")
    converted = _read_only_int_array(array, name=name)
    if np.unique(converted).size != converted.size:
        raise ValueError(f"{name} must not contain duplicate indices.")
    return converted


def _validate_group_labels(
    groups: ArrayLike | None, *, n_samples: int,
) -> NDArray[Any] | None:
    """Validate the shape of optional group labels for partition checks."""

    if groups is None:
        return None
    array = np.asarray(groups)
    if array.shape != (n_samples,):
        raise ValueError("groups must contain one label per sample.")
    return array


def _validate_partition_separation(
    train: IntArray,
    validation: IntArray,
    *,
    groups: NDArray[Any] | None = None,
    context: str = "",
) -> None:
    """Check disjoint observations and, when supplied, disjoint groups."""

    if np.intersect1d(train, validation).size:
        raise ValueError(f"Training and validation indices overlap{context}.")
    if groups is not None and np.intersect1d(groups[train], groups[validation]).size:
        raise ValueError(f"Training and validation groups overlap{context}.")
