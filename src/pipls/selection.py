"""Configuration objects for predictor-rank and component selection.

Rules are cloneable configurations; local rules also resolve a rank. They do not
fit models or retain selection evidence. The rule objects are used by
PiPLSSearchCV; PiPLSRegression accepts prescribed integer dimensions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

from ._core import FloatArray, _as_positive_int
from ._model_selection import _as_positive_float, _epv_predictor_rank
from ._result_validation import _read_only_float_array

__all__ = [
    "PredictorInfo",
    "RankPolicy",
    "FixedRank",
    "EPVRank",
    "RankSearch",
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


@dataclass(frozen=True, eq=False)
class PredictorInfo:
    """Spectral information from one centered, optionally scaled training block.

    The full thin SVD spectrum is descending, including numerically zero values.
    ``numerical_rank`` uses the verified full-spectrum tolerance. Singular values
    are stored as a defensive, read-only float64 vector.
    """

    n_samples: int
    n_features: int
    singular_values: FloatArray
    numerical_rank: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "singular_values",
            _read_only_float_array(self.singular_values, name="singular_values"),
        )

    def __reduce__(self) -> tuple[type[PredictorInfo], tuple[object, ...]]:
        """Reconstruct so unpickled singular values remain read-only."""
        return type(self), (
            self.n_samples, self.n_features, self.singular_values, self.numerical_rank,
        )


class RankPolicy(Protocol):
    """Resolve a positive integer rank from prepared predictor information.

    Policies are deterministic, independently cloneable configurations. They must
    not mutate their configuration or input during evaluation. The result must
    not exceed the centered algebraic or verified numerical rank. Local application
    raises a valid data-dependent policy result to the component count when necessary.
    ``PiPLSSearchCV.with_fixed_rank`` resolves the policy once and prescribes the rank.
    """

    def __call__(self, info: PredictorInfo, /) -> int: ...


def _describe_local_rank_policy(policy: RankPolicy) -> str:
    """Describe a local policy without retaining its executable configuration."""
    if type(policy) is EPVRank:
        cap = None if policy.max_rank is None else int(policy.max_rank)
        return f"EPVRank(samples_per_rank={float(policy.samples_per_rank)}, max_rank={cap})"
    return str(getattr(policy, "__qualname__", type(policy).__qualname__))


class FixedRank(BaseEstimator):  # type: ignore[misc]
    """Prescribe a positive integer predictor rank, without automatic clipping."""

    def __init__(self, rank: int) -> None:
        self.rank = rank

    def __call__(self, info: PredictorInfo) -> int:
        """Return the prescribed rank without clipping to the supplied spectrum."""
        return _as_positive_int(self.rank, name="rank")

    def _validate(self) -> None:
        _as_positive_int(self.rank, name="rank")


class EPVRank(BaseEstimator):  # type: ignore[misc]
    """Configure EPV rank resolution, with an optional integer cap.

    Pass this policy explicitly to ``PiPLSSearchCV`` to use EPV. For local
    resolution, the cap applies to the heuristic baseline, which search raises
    to the component count when necessary. ``PiPLSSearchCV.with_fixed_rank``
    instead prescribes the nominal dimensional rank without numerical clipping
    or component-count adjustment.
    """

    def __init__(
        self, samples_per_rank: float = 10.0, max_rank: int | None = None
    ) -> None:
        self.samples_per_rank = samples_per_rank
        self.max_rank = max_rank

    def __call__(self, info: PredictorInfo) -> int:
        """Resolve the EPV rank, including the verified numerical-rank cap."""
        self._validate()
        return min(
            info.numerical_rank,
            self._nominal_rank(n_samples=info.n_samples, n_features=info.n_features),
        )

    def _validate(self) -> None:
        c = _as_positive_float(self.samples_per_rank, name="samples_per_rank")
        if c <= 1.0:
            raise ValueError("samples_per_rank must be greater than 1.")
        if self.max_rank is not None:
            _as_positive_int(self.max_rank, name="max_rank")

    def _nominal_rank(self, *, n_samples: int, n_features: int) -> int:
        """Resolve the dimensional rank cap before the numerical-rank check."""
        rank = min(
            n_samples - 1,
            _epv_predictor_rank(
                n_features=n_features,
                n_samples=n_samples,
                samples_per_rank=self.samples_per_rank,
            ),
        )
        if self.max_rank is not None:
            rank = min(rank, int(self.max_rank))
        return rank


class RankSearch(BaseEstimator):  # type: ignore[misc]
    """Configure integer predictor-rank search and score-based rank tolerances.

    ``candidates`` is "all" or a sequence of distinct positive integers.
    Exhaustive coverage is the default; ``PiPLSSearchCV`` uses this policy when
    ``rank_selection=None``. ``relative_tolerance=None`` uses the numerical-only
    default; positive infinity for ``absolute_tolerance`` disables the absolute cap.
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
