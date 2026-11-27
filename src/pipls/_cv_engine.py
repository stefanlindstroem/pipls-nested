"""Private fold engine used by :class:`pipls.PiPLSSearchCV`."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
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
from .selection import FixedRank

FloatArray = NDArray[np.float64]
Scorer = Callable[[Any, ArrayLike, ArrayLike], float]
WarningCategory = type[Warning]


@dataclass(frozen=True)
class _PiPLSCandidate:
    """One admissible configuration; None inherits the template EPV rule."""

    n_components: int
    predictor_rank: int | None

    @property
    def key(self) -> tuple[int, int | None]:
        """Return the stable cache key for this candidate."""

        return self.n_components, self.predictor_rank


@dataclass(frozen=True)
class _PiPLSCandidateResult:
    """Fold-level results for one Π-PLS candidate."""

    split_scores: FloatArray
    split_response_standardized_mse: FloatArray
    split_fit_times: FloatArray
    split_score_times: FloatArray
    split_predictor_ranks: NDArray[np.intp]


CandidateCache = dict[tuple[int, int | None], _PiPLSCandidateResult]
FoldDecompositions = tuple[PredictorDecomposition | None, ...]


def _evaluate_candidate_batch(
    *,
    candidates: Iterable[_PiPLSCandidate],
    cache: CandidateCache,
    template: Any,
    n_components_key: str,
    rank_selection_key: str,
    scorer: Scorer | None,
    use_default_scoring: bool,
    X: ArrayLike,
    y: ArrayLike,
    splits: tuple[CVSplit, ...],
    predictor_decompositions: FoldDecompositions,
    n_jobs: int | None,
    ignored_warning_categories: tuple[WarningCategory, ...] = (),
) -> None:
    """Evaluate uncached candidates and update ``cache`` in input order."""

    pending: list[_PiPLSCandidate] = []
    seen: set[tuple[int, int | None]] = set()
    for candidate in candidates:
        if candidate.key in cache or candidate.key in seen:
            continue
        pending.append(candidate)
        seen.add(candidate.key)
    if not pending:
        return

    results = cast(
        list[_PiPLSCandidateResult],
        Parallel(n_jobs=n_jobs)(
            delayed(_evaluate_candidate)(
                candidate=candidate,
                template=template,
                n_components_key=n_components_key,
                rank_selection_key=rank_selection_key,
                scorer=scorer,
                use_default_scoring=use_default_scoring,
                X=X,
                y=y,
                splits=splits,
                predictor_decompositions=predictor_decompositions,
                ignored_warning_categories=ignored_warning_categories,
            )
            for candidate in pending
        ),
    )
    for candidate, result in zip(pending, results, strict=True):
        cache[candidate.key] = result


def _evaluate_candidate(
    *,
    candidate: _PiPLSCandidate,
    template: Any,
    n_components_key: str,
    rank_selection_key: str,
    scorer: Scorer | None,
    use_default_scoring: bool,
    X: ArrayLike,
    y: ArrayLike,
    splits: tuple[CVSplit, ...],
    predictor_decompositions: FoldDecompositions,
    ignored_warning_categories: tuple[WarningCategory, ...],
) -> _PiPLSCandidateResult:
    """Evaluate one candidate on every materialized split."""

    split_scores = np.empty(len(splits), dtype=np.float64)
    split_mse = np.empty(len(splits), dtype=np.float64)
    split_fit_times = np.empty(len(splits), dtype=np.float64)
    split_score_times = np.empty(len(splits), dtype=np.float64)
    split_predictor_ranks = np.empty(len(splits), dtype=np.intp)
    params: dict[str, Any] = {n_components_key: candidate.n_components}
    if candidate.predictor_rank is not None:
        params[rank_selection_key] = FixedRank(candidate.predictor_rank)

    for split_index, (train, validation) in enumerate(splits):
        estimator = clone(template).set_params(**params)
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
            predictor_decomposition=predictor_decompositions[split_index],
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
                    f"n_components={candidate.n_components}, "
                    f"predictor_rank={candidate.predictor_rank}, split={split_index}."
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
    predictor_decomposition: PredictorDecomposition | None = None,
    **fit_params: Any,
) -> None:
    """Fit one estimator while ignoring only caller-owned warning categories."""

    with warnings.catch_warnings():
        for category in ignored_warning_categories:
            warnings.simplefilter("ignore", category)
        if predictor_decomposition is None:
            estimator.fit(X, y, **fit_params)
        else:
            estimator._fit_with_predictor_decomposition(
                X, y, predictor_decomposition=predictor_decomposition, **fit_params
            )
