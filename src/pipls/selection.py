"""Configuration objects for predictor-rank and component selection.

Rules are cloneable parameter containers. They do not fit models or retain
selection evidence. FixedRank and EPVRank are usable in direct regression;
all six rule objects are usable in PiPLSSearchCV.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

from ._core import _as_positive_int
from ._model_selection import _as_positive_float, _epv_predictor_rank

__all__ = [
    "FixedRank",
    "EPVRank",
    "CVRank",
    "FixedComponents",
    "MinimumCVMSE",
    "BestScore",
]

CandidateValues = Sequence[int] | NDArray[np.integer[Any]] | Literal["all"]


_DEFAULT_RELATIVE_TOLERANCE = float(np.sqrt(np.finfo(np.float64).eps))


def _resolve_relative_tolerance(
    value: object,
    *,
    name: str = "relative_tolerance",
) -> float:
    """Return one finite nonnegative relative tolerance."""

    if value is None:
        return _DEFAULT_RELATIVE_TOLERANCE
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative real number.")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite nonnegative real number.") from exc
    if not np.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real number.")
    return converted


def _resolve_absolute_tolerance(
    value: object,
    *,
    name: str = "absolute_tolerance",
) -> float:
    """Return one nonnegative absolute tolerance, allowing positive infinity."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(
            f"{name} must be a nonnegative real number or positive infinity."
        )
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{name} must be a nonnegative real number or positive infinity."
        ) from exc
    if np.isnan(converted) or converted < 0.0:
        raise ValueError(
            f"{name} must be a nonnegative real number or positive infinity."
        )
    return converted


def _validate_search_method(value: object) -> None:
    """Validate predictor-rank candidate coverage policy."""

    if not isinstance(value, str) or value not in ("adaptive", "exhaustive"):
        raise ValueError('search_method must be "adaptive" or "exhaustive".')


def _validate_candidates(values: CandidateValues) -> None:
    """Validate configuration, leaving data-dependent feasibility to fitting."""
    if isinstance(values, str) and values == "all":
        return
    if not isinstance(values, (Sequence, np.ndarray)) or isinstance(values, (str, bytes)):
        raise ValueError('candidates must be "all" or a nonempty sequence of positive integers.')
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError("candidates must be one-dimensional.")
    ranks = [_as_positive_int(value, name="candidates") for value in values]
    if not ranks:
        raise ValueError("candidates must not be empty.")
    if len(set(ranks)) != len(ranks):
        raise ValueError("candidates must not contain duplicate values.")


class FixedRank(BaseEstimator):  # type: ignore[misc]
    """Prescribe a positive integer predictor rank, without automatic clipping."""

    def __init__(self, rank: int) -> None:
        self.rank = rank

    def _validate(self) -> None:
        _as_positive_int(self.rank, name="rank")


class EPVRank(BaseEstimator):  # type: ignore[misc]
    """Configure fit-local EPV rank resolution, with an optional integer cap."""

    def __init__(
        self, samples_per_rank: float = 10.0, max_rank: int | None = None
    ) -> None:
        self.samples_per_rank = samples_per_rank
        self.max_rank = max_rank

    def _validate(self) -> None:
        c = _as_positive_float(self.samples_per_rank, name="samples_per_rank")
        if c <= 1.0:
            raise ValueError("samples_per_rank must be greater than 1.")
        if self.max_rank is not None:
            _as_positive_int(self.max_rank, name="max_rank")


def _epv_rank_limit(rule: EPVRank, *, n_samples: int, n_features: int) -> int:
    """Resolve the nominal, dimensionally feasible rank before numerical checks."""

    rank = min(
        n_samples - 1,
        _epv_predictor_rank(
            n_features=n_features,
            n_samples=n_samples,
            samples_per_rank=rule.samples_per_rank,
        ),
    )
    if rule.max_rank is not None:
        rank = min(rank, int(rule.max_rank))
    return rank


class CVRank(BaseEstimator):  # type: ignore[misc]
    """Configure integer predictor-rank search and score-based rank tolerances.

    ``candidates`` is "all" or a sequence of distinct positive integers.
    ``relative_tolerance=None`` uses the numerical-only default; positive
    infinity for ``absolute_tolerance`` disables the absolute cap.
    """

    def __init__(
        self,
        candidates: CandidateValues = "all",
        *,
        max_rank: int | None = None,
        search_method: Literal["exhaustive", "adaptive"] = "exhaustive",
        relative_tolerance: float | None = None,
        absolute_tolerance: float = float("inf"),
    ) -> None:
        self.candidates = candidates
        self.max_rank = max_rank
        self.search_method = search_method
        self.relative_tolerance = relative_tolerance
        self.absolute_tolerance = absolute_tolerance

    def _validate(self) -> None:
        _validate_candidates(self.candidates)
        if self.max_rank is not None:
            _as_positive_int(self.max_rank, name="max_rank")
        _validate_search_method(self.search_method)
        _resolve_relative_tolerance(self.relative_tolerance)
        _resolve_absolute_tolerance(self.absolute_tolerance)


class FixedComponents(BaseEstimator):  # type: ignore[misc]
    """Prescribe a positive integer component count."""

    def __init__(self, n_components: int) -> None:
        self.n_components = n_components

    def _validate(self) -> None:
        _as_positive_int(self.n_components, name="n_components")


class MinimumCVMSE(BaseEstimator):  # type: ignore[misc]
    """Configure component selection by CV-MSE on the conditioned path.

    ``candidates`` is "all" or a sequence of distinct positive integers.
    Tolerances are in relative and absolute CV-MSE units, respectively.
    """

    def __init__(
        self,
        candidates: CandidateValues = "all",
        *,
        relative_tolerance: float | None = None,
        absolute_tolerance: float = float("inf"),
    ) -> None:
        self.candidates = candidates
        self.relative_tolerance = relative_tolerance
        self.absolute_tolerance = absolute_tolerance

    def _validate(self) -> None:
        _validate_candidates(self.candidates)
        _resolve_relative_tolerance(self.relative_tolerance)
        _resolve_absolute_tolerance(self.absolute_tolerance)


class BestScore(BaseEstimator):  # type: ignore[misc]
    """Configure component selection by maximizing the configured CV score."""

    def __init__(self, candidates: CandidateValues = "all") -> None:
        self.candidates = candidates

    def _validate(self) -> None:
        _validate_candidates(self.candidates)
