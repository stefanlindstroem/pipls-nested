"""Defensive array storage and common observation-index checks."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]


def _as_real_float_array(
    value: ArrayLike, *, name: str, copy: bool = False,
) -> FloatArray:
    """Convert to float64 without discarding imaginary components."""

    raw = np.asarray(value)
    if np.iscomplexobj(raw) or (
        raw.dtype.kind == "O"
        and any(isinstance(item, (complex, np.complexfloating)) for item in raw.flat)
    ):
        raise ValueError(f"{name} must contain only real-valued data.")
    if copy:
        return np.array(raw, dtype=np.float64, copy=True)
    return np.asarray(raw, dtype=np.float64)


def _read_only_float_array(
    value: ArrayLike,
    *,
    name: str,
    ndim: int = 1,
    require_finite: bool = True,
) -> FloatArray:
    """Return a defensive read-only float64 copy with basic storage checks."""

    array = _as_real_float_array(value, name=name, copy=True)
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


def _normalize_cv_indices(
    index: ArrayLike, *, name: str, n_samples: int,
) -> IntArray:
    """Normalize native CV masks at the boundary; stored evidence uses integers."""

    array = np.asarray(index)
    if array.dtype.kind == "b":
        if array.shape != (n_samples,):
            raise ValueError(f"{name} Boolean mask must have shape ({n_samples},).")
        array = np.flatnonzero(array)
    return _as_index_array(array, name=name, n_samples=n_samples)


def _encode_group_labels(
    groups: ArrayLike | None, *, n_samples: int,
) -> IntArray | None:
    """Encode valid scalar group labels for equality-based partition checks."""

    if groups is None:
        return None
    if isinstance(groups, np.ma.MaskedArray) and np.any(groups.mask):
        raise ValueError("groups must contain nonmissing labels.")
    # Object conversion preserves distinct labels such as 1 and "1" in a list.
    array = np.asarray(groups, dtype=object)
    if array.shape != (n_samples,):
        raise ValueError("groups must contain one label per sample.")
    codes = np.empty(n_samples, dtype=np.intp)
    identities: dict[object, int] = {}
    for i, label in enumerate(array):
        try:
            if isinstance(label, Decimal) and not label.is_finite():
                raise ValueError
            if label is None or np.ndim(label) != 0 or not bool(label == label):
                raise ValueError
            if isinstance(label, (float, complex, np.floating, np.complexfloating)):
                if not np.isfinite(label):
                    raise ValueError
            codes[i] = identities.setdefault(label, len(identities))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "groups must contain nonmissing, finite, hashable scalar labels."
            ) from exc
    codes.setflags(write=False)
    return codes


def _validate_partition_separation(
    train: IntArray,
    validation: IntArray,
    *,
    groups: IntArray | None = None,
    context: str = "",
) -> None:
    """Check disjoint observations and, when supplied, disjoint groups."""

    if np.intersect1d(train, validation).size:
        raise ValueError(f"Training and validation indices overlap{context}.")
    if groups is not None and np.intersect1d(groups[train], groups[validation]).size:
        raise ValueError(f"Training and validation groups overlap{context}.")
