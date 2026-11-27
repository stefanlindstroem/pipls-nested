"""Private fold engine used by :class:`pipls.PiPLSSearchCV`."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Any, cast

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import ArrayLike, NDArray
from sklearn.base import clone
from sklearn.utils import _safe_indexing

from ._core import PredictorDecomposition
from ._model_selection import CVSplit
from ._sklearn_compat import _terminal_pipeline_estimator
from .metrics import _response_scale_for_scoring, _response_standardized_mse

FloatArray = NDArray[np.float64]
Scorer = Callable[[Any, ArrayLike, ArrayLike], float]
WarningCategory = type[Warning]


@dataclass(frozen=True)
class _PiPLSCandidateResult:
    """Fold-level results for one Π-PLS candidate."""

    split_scores: FloatArray
    split_response_standardized_mse: FloatArray
    split_fit_times: FloatArray
    split_score_times: FloatArray
    split_predictor_ranks: NDArray[np.intp]


# Component count and configured rank; None uses the prepared local rank.
Candidate = tuple[int, int | None]
CandidateCache = dict[Candidate, _PiPLSCandidateResult]


@dataclass(frozen=True)
class FoldPredictors:
    """Search-local rank, reusable basis and optional fitted preprocessing."""

    decomposition: PredictorDecomposition | None
    local_rank: int | None
    preprocessing_steps: tuple[tuple[str, Any], ...] | None = None
    X_transformed: ArrayLike | None = None
    local_feasibility: tuple[int, int, int] | None = None


def _evaluate_candidate_batch(
    candidates: Iterable[Candidate],
    *,
    cache: CandidateCache,
    evaluate_candidate: Callable[[Candidate], _PiPLSCandidateResult],
    n_jobs: int | None,
) -> None:
    """Evaluate uncached candidates and update ``cache`` in input order."""

    pending = list(dict.fromkeys(candidate for candidate in candidates if candidate not in cache))
    if not pending:
        return

    results = cast(
        list[_PiPLSCandidateResult],
        Parallel(n_jobs=n_jobs)(delayed(evaluate_candidate)(candidate) for candidate in pending),
    )
    for candidate, result in zip(pending, results, strict=True):
        cache[candidate] = result


def _evaluate_candidate(
    candidate: Candidate,
    *,
    template: Any,
    n_components_key: str,
    predictor_rank_key: str,
    scorer: Scorer | None,
    use_default_scoring: bool,
    X: ArrayLike,
    y: ArrayLike,
    splits: tuple[CVSplit, ...],
    fold_predictors: tuple[FoldPredictors, ...],
    ignored_warning_categories: tuple[WarningCategory, ...],
) -> _PiPLSCandidateResult:
    """Evaluate one candidate on every materialized split."""

    split_scores = np.empty(len(splits), dtype=np.float64)
    split_mse = np.empty(len(splits), dtype=np.float64)
    split_fit_times = np.empty(len(splits), dtype=np.float64)
    split_score_times = np.empty(len(splits), dtype=np.float64)
    split_predictor_ranks = np.empty(len(splits), dtype=np.intp)
    n_components, predictor_rank = candidate
    for split_index, (train, validation) in enumerate(splits):
        fold = fold_predictors[split_index]
        rank = predictor_rank if predictor_rank is not None else fold.local_rank
        assert rank is not None
        if predictor_rank is None:
            rank = max(n_components, rank)
        estimator = clone(template).set_params(**{
            n_components_key: n_components, predictor_rank_key: rank,
        })
        X_train = _safe_indexing(X, train)
        y_train = _safe_indexing(y, train)
        X_validation = _safe_indexing(X, validation)
        y_validation = _safe_indexing(y, validation)
        fit_started = perf_counter()
        _fit_with_ignored_warnings(
            estimator,
            X_train,
            y_train,
            ignored_warning_categories=ignored_warning_categories,
            fold=fold_predictors[split_index],
        )
        split_fit_times[split_index] = perf_counter() - fit_started
        fitted_regression = _terminal_pipeline_estimator(estimator)
        split_predictor_ranks[split_index] = int(fitted_regression.predictor_rank_)

        score_started = perf_counter()
        prediction = estimator.predict(X_validation)
        mse = _response_standardized_mse(
            y_validation,
            prediction,
            _response_scale_for_scoring(estimator),
        )
        split_mse[split_index] = mse

        if use_default_scoring:
            split_scores[split_index] = -mse
        else:
            assert scorer is not None
            score = float(scorer(estimator, X_validation, y_validation))
            if not np.isfinite(score):
                raise ValueError(
                    "The scoring callable returned a nonfinite value for "
                    f"n_components={n_components}, "
                    f"predictor_rank={predictor_rank}, split={split_index}."
                )
            split_scores[split_index] = score
        split_score_times[split_index] = perf_counter() - score_started

    return _PiPLSCandidateResult(
        split_scores=split_scores,
        split_response_standardized_mse=split_mse,
        split_fit_times=split_fit_times,
        split_score_times=split_score_times,
        split_predictor_ranks=split_predictor_ranks,
    )


def _fit_with_ignored_warnings(
    estimator: Any,
    X: ArrayLike,
    y: ArrayLike,
    *,
    ignored_warning_categories: tuple[WarningCategory, ...] = (),
    fold: FoldPredictors | None = None,
    **fit_params: Any,
) -> None:
    """Fit one estimator while ignoring only caller-owned warning categories."""

    with warnings.catch_warnings():
        for category in ignored_warning_categories:
            warnings.simplefilter("ignore", category)
        target = estimator
        decomposition = None if fold is None else fold.decomposition
        if fold is not None and fold.preprocessing_steps is not None:
            # Each candidate owns its fitted transformers and writable training input.
            estimator.steps = [*deepcopy(fold.preprocessing_steps), estimator.steps[-1]]
            target = _terminal_pipeline_estimator(estimator)
            assert fold.X_transformed is not None
            X = deepcopy(fold.X_transformed)
        if decomposition is None:
            target.fit(X, y, **fit_params)
        else:
            target._fit_with_predictor_decomposition(
                X, y, predictor_decomposition=decomposition, **fit_params
            )
        if fold is not None and fold.local_rank is not None:
            fitted = _terminal_pipeline_estimator(estimator)
            realized = fitted.predictor_rank_
            expected = max(fitted.n_components_, fold.local_rank)
            if realized != expected:
                raise ValueError(
                    "Fitted predictor rank differs from the prepared training rank; "
                    f"expected {expected}, got {realized}."
                )
            if fold.local_feasibility is not None:
                actual = (
                    fitted.x_scores_.shape[0], fitted.n_features_in_,
                    fitted.decomposition_.predictor_numerical_rank,
                )
                if actual != fold.local_feasibility:
                    raise ValueError(
                        "Pipeline subclass preprocessing changed predictor feasibility "
                        "between preparation and fitting; local rank policies require "
                        "reproducible preprocessing."
                    )
