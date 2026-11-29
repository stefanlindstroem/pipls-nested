"""Structured out-of-fold reporting for public Π-PLS estimators."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils import _safe_indexing, indexable
from sklearn.utils.validation import check_is_fitted

from ._model_selection import CVSplit, _pooled_oof_r2
from ._result_validation import (
    _as_index_array,
    _as_real_float_array,
    _encode_group_labels,
    _normalize_cv_indices,
    _read_only_float_array,
    _read_only_int_array,
    _validate_partition_separation,
)
from ._sklearn_compat import _terminal_pipeline_estimator
from .component_path import Selection
from .metrics import _response_scale_for_scoring, _response_standardized_mse

__all__ = [
    "FoldResult",
    "OOFReport",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]


@dataclass(frozen=True)
class FoldResult:
    """Evidence from one held-out fit, with indices in the input dataset's row order.

    Predictions preserve the dimensionality of the input responses. Response scales
    are training-derived; ``mse`` is response-standardized MSE. ``r2`` is the
    uniform-average validation score, or None
    for a singleton validation set. ``predictor_rank`` is the realized integer;
    ``rank_policy_description`` describes a data-dependent local policy when applicable.
    Inner splits, when present, are mapped into the original input row coordinates.
    The optional estimator is a mutable fitted object, not immutable evidence.
    """

    train_indices: IntArray
    validation_indices: IntArray
    predictions: FloatArray
    response_scale: FloatArray
    n_components: int
    predictor_rank: int
    rank_policy_description: str | None
    mse: float
    r2: float | None
    selection: Selection | None = None
    inner_splits: tuple[CVSplit, ...] = ()
    estimator: Any = None

    def __post_init__(self) -> None:
        for name in ("train_indices", "validation_indices"):
            indices = _as_index_array(getattr(self, name), name=name)
            object.__setattr__(self, name, indices)
        _validate_partition_separation(self.train_indices, self.validation_indices)
        ndim = np.ndim(self.predictions)
        if ndim not in (1, 2):
            raise ValueError("predictions must be one- or two-dimensional.")
        predictions = _read_only_float_array(self.predictions, name="predictions", ndim=ndim)
        scale = _read_only_float_array(self.response_scale, name="response_scale")
        n_targets = 1 if ndim == 1 else predictions.shape[1]
        if predictions.shape[0] != self.validation_indices.size:
            raise ValueError("predictions must align with validation indices.")
        if not n_targets or scale.size != n_targets or np.any(scale <= 0):
            raise ValueError("response_scale must contain one positive value per response.")
        for value in (self.n_components, self.predictor_rank):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError("Fitted ranks must be integers.")
        if not 1 <= self.n_components <= min(self.predictor_rank, n_targets):
            raise ValueError("Invalid fitted rank pair.")
        if not np.isfinite(self.mse) or self.mse < 0:
            raise ValueError("mse must be finite and nonnegative.")
        if self.r2 is not None and not np.isfinite(self.r2):
            raise ValueError("r2 must be finite or None.")
        if self.validation_indices.size == 1 and self.r2 is not None:
            raise ValueError("r2 is undefined for singleton validation sets.")
        object.__setattr__(self, "predictions", predictions)
        object.__setattr__(self, "response_scale", scale)
        inner = []
        for train, validation in self.inner_splits:
            a = _as_index_array(train, name="inner training indices")
            b = _as_index_array(validation, name="inner validation indices")
            if (
                np.intersect1d(a, b).size
                or not np.isin(a, self.train_indices).all()
                or not np.isin(b, self.train_indices).all()
            ):
                raise ValueError("Inner splits must be disjoint subsets of outer training data.")
            inner.append((a, b))
        object.__setattr__(self, "inner_splits", tuple(inner))

    def __reduce__(self) -> tuple[type[FoldResult], tuple[object, ...]]:
        return (type(self), (
            self.train_indices, self.validation_indices, self.predictions,
            self.response_scale, self.n_components, self.predictor_rank,
            self.rank_policy_description, self.mse, self.r2, self.selection,
            self.inner_splits, self.estimator,
        ))


def _aggregate_fold_predictions(
    y: ArrayLike, folds: tuple[FoldResult, ...],
) -> tuple[FloatArray, IntArray]:
    """Average held-out predictions and count coverage per observation."""
    targets = np.asarray(y)
    sums = np.zeros(targets.shape, dtype=np.float64)
    counts = np.zeros(targets.shape[0], dtype=np.intp)
    for fold in folds:
        indices = fold.validation_indices
        if np.any(indices >= counts.size) or fold.predictions.shape != sums[indices].shape:
            raise ValueError("Fold predictions do not align with input responses.")
        with np.errstate(over="ignore", invalid="ignore"):
            sums[indices] += fold.predictions
        counts[indices] += 1
    predictions = np.full(targets.shape, np.nan, dtype=np.float64)
    covered = counts > 0
    denominator = counts[covered] if targets.ndim == 1 else counts[covered, None]
    predictions[covered] = sums[covered] / denominator
    failed = ~np.isfinite(predictions[covered])
    if np.any(failed):
        # Divide each contribution before summation to avoid overflow.
        sums.fill(0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            for fold in folds:
                indices = fold.validation_indices
                divisor = counts[indices] if targets.ndim == 1 else counts[indices, None]
                sums[indices] += fold.predictions / divisor
        predictions[covered] = np.where(failed, sums[covered], predictions[covered])
        if not np.isfinite(predictions[covered]).all():
            raise ValueError("OOF prediction averaging produced nonfinite values.")
    return predictions, counts


def _finite_summary(operation: Callable[..., Any], values: ArrayLike, **kwargs: Any) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        result = float(operation(values, **kwargs))
    if not np.isfinite(result):
        raise ValueError("Fold summary calculation produced a nonfinite value.")
    return result


@dataclass(frozen=True)
class OOFReport:
    """Immutable held-out evidence and derived OOF diagnostics.

    Fold scores refer to individual fits; pooled OOF R2 refers to averaged
    out-of-fold estimates in original response units. OOF status does not establish
    independence of data-dependent selection. Repetition IDs are optional and
    identify complete partitions, not arbitrary blocks of folds.
    """

    fold_results: tuple[FoldResult, ...]
    oof_predictions: FloatArray
    oof_prediction_counts: IntArray
    pooled_oof_r2: float | None = None
    repetition_ids: tuple[int, ...] | None = None

    @classmethod
    def from_cv_results(
        cls,
        results: Mapping[str, Any],
        X: ArrayLike,
        y: ArrayLike,
        *,
        cv: object = None,
        groups: ArrayLike | None = None,
        repetition_ids: Sequence[int] | None = None,
        return_estimator: bool = False,
    ) -> OOFReport:
        """Construct evidence from sklearn cross_validate results without refitting.

        Require return_estimator=True and return_indices=True during execution.
        X and y must be the original data in their original row order. The caller
        is responsible for the provenance of the fitted estimators and indices.
        Nested folds require matching search and fitted regression selection records.
        Scores are recomputed from predictions, independently of native scoring.
        cv supplies repetition metadata only; groups enables separation checks.
        Retained estimators, if requested, are references to mutable fitted objects.
        """
        X_indexable, y_indexable, groups_indexable = indexable(X, y, groups)
        x_array = np.asarray(X_indexable)
        targets = _as_real_float_array(y_indexable, name="y")
        if x_array.ndim != 2 or targets.ndim not in (1, 2):
            raise ValueError("X must be two-dimensional and y one- or two-dimensional.")
        if not targets.size or not np.isfinite(targets).all():
            raise ValueError("y must contain finite responses.")
        group_array = _encode_group_labels(groups_indexable, n_samples=len(targets))
        try:
            estimators = tuple(results["estimator"])
            trains = tuple(results["indices"]["train"])
            tests = tuple(results["indices"]["test"])
        except (KeyError, TypeError) as exc:
            raise ValueError("Require native estimator and indices entries.") from exc
        if not estimators or not len(estimators) == len(trains) == len(tests):
            raise ValueError("Estimator and index sequences must be nonempty and aligned.")
        folds = tuple(
            _extract_validation_fold(
                estimator=estimator, X=X_indexable, y=y_indexable,
                train=_normalize_cv_indices(
                    train, name="training indices", n_samples=len(targets),
                ),
                validation=_normalize_cv_indices(
                    test, name="test indices", n_samples=len(targets),
                ),
                groups=group_array, return_estimator=return_estimator,
            )
            for estimator, train, test in zip(estimators, trains, tests, strict=True)
        )
        ids = _resolve_repetition_ids(cv, len(folds), repetition_ids)
        predictions, counts = _aggregate_fold_predictions(y_indexable, folds)
        return cls(
            folds, predictions, counts, _pooled_oof_r2(y_indexable, predictions, counts), ids,
        )

    def __post_init__(self) -> None:
        folds = tuple(self.fold_results)
        if not folds:
            raise ValueError("At least one fold result is required.")
        if len({f.selection is not None for f in folds}) != 1:
            raise ValueError("Cannot mix nested and ordinary fold evidence.")
        predictions = _as_real_float_array(self.oof_predictions, name="oof_predictions", copy=True)
        counts = _read_only_int_array(self.oof_prediction_counts, name="counts")
        if predictions.ndim not in (1, 2) or predictions.shape[0] != counts.size:
            raise ValueError("OOF predictions and counts must align.")
        if any(np.any(f.train_indices >= counts.size) for f in folds):
            raise ValueError("Training indices exceed the input sample count.")
        expected, expected_counts = _aggregate_fold_predictions(predictions, folds)
        if not np.array_equal(counts, expected_counts) or not np.array_equal(
            predictions, expected, equal_nan=True
        ):
            raise ValueError("OOF aggregates must agree with fold evidence.")
        if self.pooled_oof_r2 is not None and not np.isfinite(self.pooled_oof_r2):
            raise ValueError("pooled_oof_r2 must be finite or None.")
        predictions.setflags(write=False)
        object.__setattr__(self, "fold_results", folds)
        object.__setattr__(self, "oof_predictions", predictions)
        object.__setattr__(self, "oof_prediction_counts", counts)
        if self.repetition_ids is not None:
            ids = tuple(self.repetition_ids)
            if len(ids) != len(folds) or any(
                isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                or i < 0 for i in ids
            ):
                raise ValueError("Provide one nonnegative integer repetition ID per fold.")
            for i in dict.fromkeys(ids):
                indices = np.concatenate([
                    f.validation_indices for f, j in zip(folds, ids, strict=True) if i == j
                ])
                if not np.array_equal(np.sort(indices), np.arange(counts.size)):
                    raise ValueError("Each repetition must validate every observation once.")
            object.__setattr__(self, "repetition_ids", ids)

    def __reduce__(self) -> tuple[type[OOFReport], tuple[object, ...]]:
        return (
            type(self),
            (
                self.fold_results,
                self.oof_predictions,
                self.oof_prediction_counts,
                self.pooled_oof_r2,
                self.repetition_ids,
            ),
        )

    @property
    def has_complete_oof_coverage(self) -> bool:
        """Whether each input observation received at least one prediction."""
        return bool(np.all(self.oof_prediction_counts > 0))

    @property
    def validation_kind(self) -> str:
        """Whether inner selection was repeated, without inferring selection provenance."""
        return "nested" if all(f.selection is not None for f in self.fold_results) else "ordinary"

    @property
    def fold_mse(self) -> FloatArray:
        """Response-standardized MSE in materialized split order."""
        return _read_only_float_array([f.mse for f in self.fold_results], name="fold_mse")

    @property
    def fold_r2(self) -> tuple[float | None, ...]:
        """Uniform-average R2 in split order, preserving undefined values."""
        return tuple(f.r2 for f in self.fold_results)

    @property
    def mean_fold_mse(self) -> float:
        return _finite_summary(np.mean, self.fold_mse)

    @property
    def std_fold_mse(self) -> float:
        return _finite_summary(np.std, self.fold_mse)

    @property
    def weighted_fold_mse(self) -> float:
        return _finite_summary(np.average, self.fold_mse, weights=self._fold_sizes())

    def _fold_sizes(self) -> list[int]:
        return [f.validation_indices.size for f in self.fold_results]

    @property
    def mean_fold_r2(self) -> float | None:
        values = [v for v in self.fold_r2 if v is not None]
        return _finite_summary(np.mean, values) if len(values) == len(self.fold_results) else None

    @property
    def std_fold_r2(self) -> float | None:
        values = [v for v in self.fold_r2 if v is not None]
        return _finite_summary(np.std, values) if len(values) == len(self.fold_results) else None

    @property
    def repetition_mse(self) -> tuple[float, ...] | None:
        """Observation-weighted MSE for each known complete repetition."""
        if self.repetition_ids is None:
            return None
        ids = np.asarray(self.repetition_ids)
        weights = np.asarray(self._fold_sizes())
        mse = self.fold_mse
        return tuple(
            _finite_summary(np.average, mse[ids == i], weights=weights[ids == i])
            for i in dict.fromkeys(self.repetition_ids)
        )

    @property
    def repetition_r2(self) -> tuple[float | None, ...] | None:
        """Mean foldwise R2 per known repetition (None if any fold is undefined)."""
        if self.repetition_ids is None:
            return None
        result: list[float | None] = []
        for i in dict.fromkeys(self.repetition_ids):
            values = [
                f.r2 for f, j in zip(self.fold_results, self.repetition_ids, strict=True)
                if i == j
            ]
            defined = [v for v in values if v is not None]
            result.append(
                _finite_summary(np.mean, defined) if len(defined) == len(values) else None
            )
        return tuple(result)


def _extract_validation_fold(
    *,
    estimator: Any,
    X: ArrayLike,
    y: ArrayLike,
    train: NDArray[np.intp],
    validation: NDArray[np.intp],
    groups: NDArray[np.intp] | None,
    return_estimator: bool,
) -> FoldResult:
    """Extract scientific evidence from a fitted estimator; never fit or clone."""
    from .regression import PiPLSRegression
    from .search import PiPLSSearchCV

    _validate_partition_separation(train, validation, groups=groups)
    fitted = _terminal_pipeline_estimator(estimator)
    selection: Selection | None = None
    inner_splits: tuple[CVSplit, ...] = ()
    if isinstance(fitted, PiPLSSearchCV):
        if isinstance(estimator, Pipeline):
            raise ValueError("Place preprocessing inside the search estimator template.")
        if not fitted._refit_enabled():
            raise ValueError("OOF evaluation of a search requires refit=True.")
        check_is_fitted(fitted, attributes=["best_estimator_", "selection_"])
        selection = fitted.selection_
        mapped = []
        for a, b in fitted.cv_splits_:
            a = _as_index_array(a, name="inner training indices", n_samples=train.size)
            b = _as_index_array(b, name="inner validation indices", n_samples=train.size)
            _validate_partition_separation(train[a], train[b], groups=groups)
            mapped.append((train[a], train[b]))
        inner_splits = tuple(mapped)
        fitted = _terminal_pipeline_estimator(fitted.best_estimator_)
    if not isinstance(fitted, PiPLSRegression):
        raise TypeError("estimator must be a PiPLS regression or predictive search.")
    check_is_fitted(fitted, attributes=["predictor_rank_", "n_components_"])
    if selection is not None and getattr(fitted, "selection_", None) != selection:
        raise ValueError("Fitted regression does not retain the search selection provenance.")
    X_validation = _safe_indexing(X, validation)
    y_validation = _safe_indexing(y, validation)
    prediction = _as_real_float_array(estimator.predict(X_validation), name="predictions")
    scale = _as_real_float_array(_response_scale_for_scoring(estimator), name="response_scale")
    rank_policy_description = (
        None if selection is None else selection.rank_policy_description
    )
    r2 = None if validation.size < 2 else float(r2_score(y_validation, prediction))
    return FoldResult(
        train_indices=train, validation_indices=validation, predictions=prediction,
        response_scale=scale, n_components=int(fitted.n_components_),
        predictor_rank=int(fitted.predictor_rank_), rank_policy_description=rank_policy_description,
        mse=_response_standardized_mse(y_validation, prediction, scale), r2=r2,
        selection=selection, inner_splits=inner_splits,
        estimator=estimator if return_estimator else None,
    )


def _resolve_repetition_ids(
    cv: object, n_folds: int, repetition_ids: Sequence[int] | None,
) -> tuple[int, ...] | None:
    if repetition_ids is not None:
        return tuple(repetition_ids)
    if type(cv) is RepeatedKFold:
        repeated = cast(RepeatedKFold, cv)
        n_repeats = repeated.n_repeats
        if n_repeats <= 0 or n_folds != repeated.get_n_splits():
            raise ValueError("Fold count must match the configured split and repetition count.")
        per_repeat = n_folds // n_repeats
        return tuple(i // per_repeat for i in range(n_folds))
    return None
