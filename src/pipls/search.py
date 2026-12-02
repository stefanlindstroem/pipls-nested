"""Pipeline-aware cross-validated Π-PLS model selection."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import replace
from functools import partial
from typing import Any, cast
from uuid import uuid4

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import (
    BaseEstimator,
    MetaEstimatorMixin,
    MultiOutputMixin,
    RegressorMixin,
    clone,
)
from sklearn.metrics import check_scoring, get_scorer
from sklearn.pipeline import Pipeline
from sklearn.utils import _safe_indexing, indexable
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from ._core import PredictorDecomposition, _as_positive_int
from ._cv_engine import (
    Candidate,
    CandidateCache,
    FoldPredictors,
    Scorer,
    _evaluate_candidate,
    _evaluate_candidate_batch,
    _fit_with_ignored_warnings,
)
from ._model_selection import (
    CVSplit,
    _hard_predictor_rank_limit,
    _materialize_cv_splits,
    _rank_test_scores,
    _search_adaptive_predictor_ranks,
    _select_tolerant_predictor_rank,
    _tied_score_mask,
    _validate_singleton_validation_scoring,
)
from ._result_validation import _read_only_int_array
from ._sklearn_compat import _terminal_pipeline_estimator, _validate_estimator_data
from .component_path import (
    ComponentPath,
    PredictorRankEvidence,
    PredictorRankPolicy,
    PredictorRankProfile,
    RankArray,
    Selection,
    _cv_mse_tolerance_threshold,
)
from .exceptions import PredictorRankSupportWarning
from .metrics import neg_response_standardized_mse
from .regression import (
    PiPLSRegression,
    _clear_fitted_state,
    _verified_predictor_decomposition,
)
from .selection import (
    BestScore,
    CandidateValues,
    EPVRank,
    FixedComponents,
    FixedRank,
    MinimumCVMSE,
    PredictorInfo,
    RankPolicy,
    RankSearch,
    _describe_local_rank_policy,
    _resolve_absolute_tolerance,
    _resolve_relative_tolerance,
)

__all__ = ["PiPLSSearchCV"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
Scoring = str | Scorer | None
_CONTROLLED_FIT_WARNING_CATEGORIES = (PredictorRankSupportWarning,)
# Bound retained exact bases in the parent process; this is not a total memory limit.
_MAX_RETAINED_BASIS_BYTES = 64 * 1024**2
_MIN_EPV_SAMPLES_PER_RANK = 5


def _validate_search_data(
    X: ArrayLike,
    y: ArrayLike,
    *,
    estimator: BaseEstimator | None = None,
) -> FloatArray:
    """Validate raw search data, recording input metadata only for a new search fit."""

    validate = (
        check_X_y if estimator is None
        else partial(_validate_estimator_data, estimator, reset=True)
    )
    _, y_checked = cast(tuple[ArrayLike, ArrayLike], validate(
        X,
        y,
        accept_sparse=False,
        dtype=np.float64,
        multi_output=True,
        y_numeric=True,
        ensure_min_samples=2,
        copy=False,
    ))
    y_array = np.asarray(y_checked, dtype=np.float64)
    if not np.isfinite(y_array).all():
        raise ValueError("y must contain only finite values.")
    return y_array


def _component_index(path: ComponentPath, n_components: int) -> int:
    """Return the path index for an evaluated component count."""

    if isinstance(n_components, bool) or not isinstance(
        n_components,
        (int, np.integer),
    ):
        raise ValueError(
            "n_components must be an integer present in the fitted component path."
        )
    requested = int(n_components)
    index = int(np.searchsorted(path.n_components, requested))
    if index >= path.n_components.size or int(path.n_components[index]) != requested:
        available = ", ".join(str(int(value)) for value in path.n_components)
        raise ValueError(
            f"n_components={requested} was not evaluated. Available values are "
            f"[{available}]."
        )
    return index


def _select_minimum_cv_mse(
    path: ComponentPath,
    indices: IntArray,
    *,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> Selection:
    """Return the smallest path row within both CV-MSE tolerances."""

    mse = path.mean_cv_mse[indices]
    reference = path._selection_at_index(int(indices[np.argmin(mse)]))
    threshold = _cv_mse_tolerance_threshold(
        reference.mean_cv_mse,
        relative_tolerance,
        absolute_tolerance,
    )
    eligible = indices[mse <= threshold]
    return replace(
        path._selection_at_index(int(eligible[0])),
        rule="minimum_cv_mse",
        reference_minimum=reference,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )


class PiPLSSearchCV(
    RegressorMixin,  # type: ignore[misc]
    MultiOutputMixin,  # type: ignore[misc]
    MetaEstimatorMixin,  # type: ignore[misc]
    BaseEstimator,  # type: ignore[misc]
):
    r"""Cross-validated search over admissible Π-PLS component-count and predictor-rank pairs.

    Candidates are fitted independently in each training fold, with an integer
    predictor rank or fit-local rank policy. Use :meth:`with_fixed_rank` to resolve a
    policy before CV, and :meth:`select` and :meth:`fit_selected` for manual selection
    and refitting.

    Parameters
    ----------
    estimator : PiPLSRegression, sklearn.pipeline.Pipeline or None, default=None
        Regression or pipeline ending in :class:`pipls.PiPLSRegression`.
        Clones replace only component count and rank configuration.
        None uses a direct regression template. Both structural dimensions are overridden.
    rank_selection : RankPolicy, RankSearch or None, default=None
        None uses RankSearch() with exhaustive coverage of all feasible integer ranks,
        independently of the regression template. Pass EPVRank() explicitly to use
        the sample-size heuristic. Custom callable policies receive PredictorInfo
        from each prepared training partition.
        Data-dependent policy ranks are raised to the candidate component count when needed.
        Use direct regression or a standard sklearn Pipeline for custom policies.
    component_selection : FixedComponents, MinimumCVMSE, BestScore or None, default=None
        Component domain and default selection rule. None uses MinimumCVMSE().
    cv : int, splitter, iterable or None, default=5
        Cross-validation specification. ``None`` requests the standard five-fold
        regression split.
    scoring : str, callable or None, default=neg_response_standardized_mse
        Scikit-learn scorer name or callable; None uses estimator ``score``.
        Default: :func:`pipls.metrics.neg_response_standardized_mse`.
    refit : bool or np.bool_, default=True
        Fit the automatically selected model on the complete search input.
        False retains selection evidence but disables prediction and scoring.
    n_jobs : int or None, default=None
        Joblib parallelism across candidate pairs within each evaluation batch.

    Attributes
    ----------
    n_features_in_ : int
        Number of predictor columns seen during fitting.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Predictor names seen during fitting. Defined only when all input feature
        names are strings.
    n_targets_ : int
        Number of response columns seen during fitting.
    n_splits_ : int
        Number of materialized cross-validation splits.
    cv_splits_ : tuple of (ndarray, ndarray)
        Defensive read-only copies of the actual training and validation indices,
        relative to the input of this search.
    max_predictor_rank_ : int
        Common predictor-rank feasibility bound across the training folds and
        eventual refit partition. For a data-dependent local policy it bounds the admissible
        component counts; individual fits may realize larger predictor ranks.
    search_is_exhaustive_ : bool
        Whether every admissible pair was evaluated.
    rank_selection_ : RankPolicy or RankSearch
        Defensive clone of the rank rule used during fitting.
    component_selection_ : FixedComponents, MinimumCVMSE or BestScore
        Defensive clone of the configured component rule.
    scorer_ : callable
        Validated scikit-learn scorer used during fitting.
    cv_results_ : dict of str to ndarray
        Candidate columns ``n_components`` and ``predictor_rank`` (None for a
        data-dependent local policy), split and summary scores, response-standardized
        MSE, timings and minimum
        score ranks with numerical ties.
        ``split{k}_predictor_rank`` stores realized ranks; ``refit_predictor_rank``
        stores the full-input rank and ``rank_policy_description`` describes a
        data-dependent local policy (None for integer candidates). Local-policy
        params rows contain the search rank_selection rather than a fixed predictor_rank.
    selection_ : Selection
        Automatically selected conditioned path row.
    best_index_ : int
        Candidate index of that selection in cv_results_.
    best_params_ : dict
        Fixed integer dimensions for the full-input regression, including pipeline
        parameter prefixes, even with refit=False.
    best_score_ : float
        Mean configured CV score of the selected candidate, not necessarily the maximum.
    best_estimator_ : estimator
        Selected estimator fitted on the complete search input; only with refit=True.
    component_path_ : ComponentPath
        Read-only path with one conditionally selected rank per component count.
        Use :meth:`predictor_rank_profile` to inspect evaluated ranks.
    """

    def __init__(
        self,
        estimator: Any | None = None,
        *,
        rank_selection: RankPolicy | RankSearch | None = None,
        component_selection: FixedComponents | MinimumCVMSE | BestScore | None = None,
        cv: object = 5,
        scoring: Scoring = neg_response_standardized_mse,
        refit: bool | np.bool_ = True,
        n_jobs: int | None = None,
    ) -> None:
        self.estimator = estimator
        self.rank_selection = rank_selection
        self.component_selection = component_selection
        self.cv = cv
        self.scoring = scoring
        self.refit = refit
        self.n_jobs = n_jobs

    def with_fixed_rank(
        self, X: ArrayLike, y: ArrayLike | None = None,
    ) -> PiPLSSearchCV:
        """Return an unfitted search with its predictor rank prescribed.

        Resolve a predictor-information policy once on the supplied data, using
        the configured pipeline preprocessing and terminal predictor scaling.
        An explicit ``EPVRank`` uses only the prepared matrix dimensions, without
        numerical-rank clipping or an additional SVD. Other callable policies use
        the verified predictor spectrum. Pass ``y`` for supervised preprocessing.
        For a direct regression, ``y`` is unused.

        The original search and supplied data are unchanged. All parameters must
        support cloning; use a splitter or a list of explicit CV splits rather
        than a generator. The returned clone retains all other parameters and
        uses ``FixedRank``; no CV or regression fit is performed here. An already
        prescribed rank is retained. CV-based rank search (including the default)
        cannot be resolved by this method.
        Subsequent fits check the prescribed rank in every training partition.
        Fixing a spectral policy on complete development data makes CV conditional
        on that rank determination. Pipeline preprocessing can also use measured
        values to determine the transformed shape.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Development predictors used to determine the rank.
        y : array-like, optional
            Responses for pipeline preprocessing, when required.

        Returns
        -------
        PiPLSSearchCV
            New unfitted search with a prescribed predictor rank.
        """
        search = cast(PiPLSSearchCV, clone(self))
        rank_rule, _ = search._resolve_rules()
        if isinstance(rank_rule, RankSearch):
            raise ValueError(
                "with_fixed_rank requires EPVRank, FixedRank or a callable RankPolicy."
            )
        if type(rank_rule) is FixedRank:
            return search

        template = (
            PiPLSRegression(n_components=1, predictor_rank=1)
            if search.estimator is None else search.estimator
        )
        _validate_supported_estimator(template)
        if isinstance(template, Pipeline) and type(template) is not Pipeline:
            raise ValueError("with_fixed_rank requires a standard sklearn Pipeline.")
        if isinstance(template, Pipeline) and len(template.steps) > 1:
            if y is None:
                check_array(X, dtype=np.float64, ensure_min_samples=2)
            else:
                _validate_search_data(X, y)
            # Some transformers operate in place. Isolate both supplied arrays.
            X, y = deepcopy(X), deepcopy(y)
        final_estimator, X_transformed, _ = _prepare_fold_inputs(
            template=template, X=X, y=y, prepare_pipeline=True,
        )
        shape = np.shape(X_transformed)
        if len(shape) != 2 or min(shape[0] - 1, shape[1]) < 1:
            raise ValueError(
                "with_fixed_rank requires a two-dimensional predictor matrix "
                "with at least two observations and one predictor after preprocessing."
            )
        n_samples, n_features = map(int, shape)
        if type(rank_rule) is EPVRank:
            rank = rank_rule._nominal_rank(n_samples=n_samples, n_features=n_features)
        else:
            decomposition = _verified_predictor_decomposition(
                final_estimator, X_transformed,
                predictor_rank=min(n_samples - 1, n_features),
            )
            info = PredictorInfo(
                n_samples, n_features, decomposition.singular_values,
                decomposition.numerical_rank,
            )
            if info.numerical_rank < 1:
                raise ValueError(
                    "No positive predictor rank is numerically feasible in fixed rank resolution."
                )
            rank = _resolve_partition_rank(rank_rule, info, partition_name="fixed rank resolution")
        search.rank_selection = FixedRank(rank)
        return search

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        groups: ArrayLike | None = None,
    ) -> PiPLSSearchCV:
        """Evaluate the admissible Π-PLS component-count and predictor-rank pairs.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Predictor matrix.
        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            Response vector or matrix.
        groups : array-like of shape (n_samples,), optional
            Group labels passed to a group-aware splitter.

        Returns
        -------
        self : PiPLSSearchCV
            Fitted search object.
        """

        _clear_fitted_state(self)
        try:
            refit_predictors = self._fit(X, y, groups=groups)
            self.selection_ = self.select()
            selected = self.selection_
            matches = np.flatnonzero(
                (self.cv_results_["n_components"] == selected.n_components)
                & (self.cv_results_["predictor_rank"] == selected.predictor_rank)
            )
            self.best_index_ = int(matches[0])
            self.best_score_ = float(selected.mean_test_score)
            n_components_key, predictor_rank_key = _parameter_keys(
                _parameter_prefix(self._estimator_template_)
            )
            assert selected.refit_predictor_rank is not None
            self.best_params_ = {
                n_components_key: selected.n_components,
                predictor_rank_key: selected.refit_predictor_rank,
            }
            if self.refit:
                self.best_estimator_ = self._fit_selected(
                    X, y, selection=selected, fold=refit_predictors
                )
            return self
        except Exception:
            _clear_fitted_state(self)
            raise

    def _fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        groups: ArrayLike | None,
    ) -> FoldPredictors:
        template = (
            PiPLSRegression(n_components=1, predictor_rank=1)
            if self.estimator is None else self.estimator
        )
        param_prefix = _parameter_prefix(template)
        rank_rule, component_rule = self._resolve_rules()
        scorer = self._validate_constructor_parameters(template)
        rank_rule = cast(RankPolicy | RankSearch, clone(rank_rule, safe=False))
        self._estimator_template_ = clone(template)
        self._rank_selection_ = clone(rank_rule, safe=False)
        self._component_selection_ = clone(component_rule)
        search_fit_id = uuid4().hex
        y_array = _validate_search_data(X, y, estimator=self)
        y_2d = y_array.reshape(-1, 1) if y_array.ndim == 1 else y_array
        self.n_targets_ = int(y_2d.shape[1])
        X_indexable, y_indexable = indexable(X, y)

        n_components_key, predictor_rank_key = _parameter_keys(param_prefix)
        materialized = _materialize_cv_splits(self.cv, X_indexable, y_indexable, groups=groups)
        self._cv_splits_ = materialized.splits
        _validate_singleton_validation_scoring(self.scoring, self._cv_splits_)
        self.n_splits_ = len(self._cv_splits_)
        fold_feature_limit, fold_numerical_rank_limit, fold_predictors = (
            _fold_predictor_limits(
                template=template,
                X=X_indexable,
                y=y_indexable,
                splits=self._cv_splits_,
                rank_rule=rank_rule,
                refit=bool(self.refit),
            )
        )
        dimensional_limit = _hard_predictor_rank_limit(
            n_features=fold_feature_limit,
            n_train_min=materialized.n_train_min,
        )
        hard_limit = min(dimensional_limit, fold_numerical_rank_limit)
        cap = (
            rank_rule.max_rank
            if isinstance(rank_rule, RankSearch) else None
        )
        self.max_predictor_rank_ = hard_limit if cap is None else min(int(cap), hard_limit)
        predictor_rank_values: IntArray | None
        local_rule: RankPolicy | None = None
        predictor_rank_relative_tolerance: float | None = None
        predictor_rank_absolute_tolerance: float | None = None
        if type(rank_rule) is FixedRank:
            predictor_rank_policy: PredictorRankPolicy = "fixed"
            predictor_rank_values = _resolve_integer_values(
                [rank_rule.rank], name="rank_selection", lower=1, upper=self.max_predictor_rank_
            )
        elif isinstance(rank_rule, RankSearch):
            predictor_rank_policy = "cv"
            values = None if isinstance(rank_rule.candidates, str) else rank_rule.candidates
            predictor_rank_values = _resolve_integer_values(
                values, name="rank_selection.candidates", lower=1, upper=self.max_predictor_rank_
            )
            predictor_rank_relative_tolerance = _resolve_relative_tolerance(
                rank_rule.relative_tolerance
            )
            predictor_rank_absolute_tolerance = _resolve_absolute_tolerance(
                rank_rule.absolute_tolerance
            )
        else:
            predictor_rank_policy = "local"
            predictor_rank_values = None
            local_rule = rank_rule

        h_limit = min(
            self.n_targets_,
            (
                self.max_predictor_rank_
                if predictor_rank_values is None
                else int(np.max(predictor_rank_values))
            ),
        )
        component_values = _resolve_component_values(
            (
                [component_rule.n_components]
                if isinstance(component_rule, FixedComponents)
                else component_rule.candidates
            ),
            upper=h_limit,
        )
        admissible: tuple[Candidate, ...]
        if predictor_rank_values is None:
            admissible = tuple((int(h), None) for h in component_values)
        else:
            admissible = tuple(
                (int(h), int(r))
                for h in component_values
                for r in predictor_rank_values
                if h <= r
            )
        if not admissible:
            raise ValueError(
                "The supplied component and rank rules do not "
                "contain an admissible pair satisfying n_components <= predictor_rank."
            )
        self.scorer_ = scorer
        cache: CandidateCache = {}
        evaluate_candidate = partial(
            _evaluate_candidate,
            template=template,
            n_components_key=n_components_key,
            predictor_rank_key=predictor_rank_key,
            scorer=scorer,
            use_default_scoring=self.scoring is neg_response_standardized_mse,
            X=X_indexable,
            y=y_indexable,
            splits=self._cv_splits_,
            fold_predictors=fold_predictors[:-1],
            ignored_warning_categories=_CONTROLLED_FIT_WARNING_CATEGORIES,
        )
        evaluate = partial(
            _evaluate_candidate_batch,
            cache=cache,
            evaluate_candidate=evaluate_candidate,
            n_jobs=self.n_jobs,
        )
        if not isinstance(rank_rule, RankSearch) or rank_rule.search_method == "exhaustive":
            evaluate(admissible)
        else:
            assert predictor_rank_values is not None
            for h_value in component_values:
                h = int(h_value)
                _adaptive_path_search(
                    n_components=h,
                    allowed_ranks=predictor_rank_values[predictor_rank_values >= h],
                    cache=cache,
                    evaluate_pairs=evaluate,
                    relative_tolerance=predictor_rank_relative_tolerance,
                    absolute_tolerance=predictor_rank_absolute_tolerance,
                )

        evaluated_pairs = tuple(sorted(cache, key=lambda pair: (pair[0], pair[1] or 0)))
        self.search_is_exhaustive_ = len(evaluated_pairs) == len(admissible)

        rank_policy_description = (
            _describe_local_rank_policy(local_rule) if local_rule is not None else None
        )
        local_refit_rank = fold_predictors[-1].local_rank if local_rule is not None else None
        self.cv_results_ = _build_cv_results(
            cache=cache,
            evaluated_pairs=evaluated_pairs,
            rank_policy_description=rank_policy_description,
            local_refit_rank=local_refit_rank,
        )
        params = np.empty(len(evaluated_pairs), dtype=object)
        for index, (h, rank) in enumerate(evaluated_pairs):
            if rank is None:
                assert local_rule is not None
                params[index] = {
                    n_components_key: h, "rank_selection": clone(local_rule, safe=False),
                }
            else:
                params[index] = {n_components_key: h, predictor_rank_key: rank}
        self.cv_results_["params"] = params
        conditional_indices: list[int] = []
        predictor_rank_evidence: list[PredictorRankEvidence] = []
        for h_value in component_values:
            indices = np.flatnonzero(self.cv_results_["n_components"] == int(h_value))
            if not indices.size:
                continue
            if predictor_rank_policy == "cv":
                assert predictor_rank_relative_tolerance is not None
                assert predictor_rank_absolute_tolerance is not None
                ranks = cast(IntArray, self.cv_results_["predictor_rank"])[indices]
                scores = cast(FloatArray, self.cv_results_["mean_test_score"])[indices]
                rank_selection = _select_tolerant_predictor_rank(
                    ranks,
                    scores,
                    relative_tolerance=predictor_rank_relative_tolerance,
                    absolute_tolerance=predictor_rank_absolute_tolerance,
                )
                selected_local = int(
                    np.flatnonzero(ranks == rank_selection.selected_rank)[0]
                )
                reference_local = int(
                    np.flatnonzero(ranks == rank_selection.reference_rank)[0]
                )
                conditional_indices.append(int(indices[selected_local]))
                predictor_rank_evidence.append(
                    PredictorRankEvidence(
                        reference_predictor_rank=rank_selection.reference_rank,
                        reference_mean_test_score=rank_selection.reference_score,
                        reference_mean_cv_mse=float(
                            self.cv_results_["mean_response_standardized_mse"][
                                indices[reference_local]
                            ]
                        ),
                        reference_std_cv_mse=float(
                            self.cv_results_["std_response_standardized_mse"][
                                indices[reference_local]
                            ]
                        ),
                        relative_tolerance=predictor_rank_relative_tolerance,
                        absolute_tolerance=predictor_rank_absolute_tolerance,
                    )
                )
            else:
                # Local policies evaluate one candidate per component count.
                conditional_indices.append(int(indices[0]))

        self.component_path_ = _build_component_path(
            results=self.cv_results_,
            conditional_indices=np.asarray(conditional_indices, dtype=np.intp),
            predictor_rank_policy=predictor_rank_policy,
            n_splits=self.n_splits_,
            rank_policy_description=rank_policy_description,
            search_fit_id=search_fit_id,
            local_refit_rank=local_refit_rank,
            predictor_rank_evidence=(
                tuple(predictor_rank_evidence)
                if predictor_rank_policy == "cv"
                else None
            ),
        )
        return fold_predictors[-1]

    @property
    def rank_selection_(self) -> RankPolicy | RankSearch:
        """Return a clone of the evaluated rank configuration."""
        check_is_fitted(self, attributes=["_rank_selection_"])
        return cast(RankPolicy | RankSearch, clone(self._rank_selection_, safe=False))

    @property
    def component_selection_(self) -> FixedComponents | MinimumCVMSE | BestScore:
        """Return a clone of the evaluated component configuration."""
        check_is_fitted(self, attributes=["_component_selection_"])
        return cast(FixedComponents | MinimumCVMSE | BestScore, clone(self._component_selection_))

    @property
    def cv_splits_(self) -> tuple[CVSplit, ...]:
        """Return defensive, read-only copies of the materialized local splits."""
        check_is_fitted(self, attributes=["_cv_splits_"])
        return tuple(
            (
                _read_only_int_array(train, name="training indices"),
                _read_only_int_array(validation, name="validation indices"),
            )
            for train, validation in self._cv_splits_
        )

    def _refit_enabled(self) -> bool:
        if hasattr(self, "selection_"):
            return hasattr(self, "best_estimator_")
        return isinstance(self.refit, (bool, np.bool_)) and bool(self.refit)

    @available_if(_refit_enabled)  # type: ignore[untyped-decorator]
    def predict(self, X: ArrayLike) -> FloatArray:
        """Evaluate the selected estimator fitted on the complete search input.

        Estimates on that input are fitted responses, not independent predictions.
        """
        check_is_fitted(self, attributes=["best_estimator_"])
        return cast(FloatArray, self.best_estimator_.predict(X))

    @available_if(_refit_enabled)  # type: ignore[untyped-decorator]
    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Evaluate the fitted selected estimator using the configured scorer."""
        check_is_fitted(self, attributes=["best_estimator_"])
        return float(self.scorer_(self.best_estimator_, X, y))

    def select(
        self,
        *,
        n_components: int | None = None,
        component_selection: FixedComponents | MinimumCVMSE | BestScore | None = None,
    ) -> Selection:
        """Select an immutable row from existing conditioned CV evidence.

        With neither argument, apply the fitted search's configured component rule.
        A manual count or FixedComponents retrieves the corresponding row.
        MinimumCVMSE and BestScore operate on all stored rows or an explicit subset
        of evaluated counts. Missing counts and conflicting inputs are rejected.
        No fitting, rescoring or mutation occurs.
        """
        check_is_fitted(self, attributes=["cv_results_", "component_path_"])
        if n_components is not None and component_selection is not None:
            raise ValueError("Supply at most one of n_components and component_selection.")
        path = self.component_path_
        if n_components is not None:
            return path._selection_at_index(_component_index(path, n_components))
        rule = self._component_selection_ if component_selection is None else component_selection
        if not isinstance(rule, (FixedComponents, MinimumCVMSE, BestScore)):
            raise ValueError(
                "component_selection must be FixedComponents, MinimumCVMSE or BestScore."
            )
        rule._validate()
        if isinstance(rule, FixedComponents):
            return path._selection_at_index(_component_index(path, rule.n_components))
        candidates = None
        indices: IntArray = np.arange(path.n_components.size, dtype=np.intp)
        if not isinstance(rule.candidates, str):
            counts = tuple(sorted(int(h) for h in rule.candidates))
            indices = np.asarray([_component_index(path, h) for h in counts], dtype=np.intp)
            if counts != tuple(path.n_components):
                candidates = counts
        if isinstance(rule, BestScore):
            scores = path.mean_test_score[indices]
            # Rows are ordered by component count, with one rank per count.
            tied = indices[_tied_score_mask(scores, float(np.max(scores)))]
            selected = replace(path._selection_at_index(int(tied[0])), rule="best_score")
        else:
            selected = _select_minimum_cv_mse(
                path,
                indices,
                relative_tolerance=_resolve_relative_tolerance(rule.relative_tolerance),
                absolute_tolerance=_resolve_absolute_tolerance(rule.absolute_tolerance),
            )
        return replace(selected, component_candidates=candidates)

    def fit_selected(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        selection: Selection | None = None,
    ) -> Any:
        """Fit a fresh selected model on the supplied full training data.

        By default use the stored automatic selection_. An explicit immutable
        selection must exactly match this search's evidence. The fitted regression
        step owns that selection, including in a pipeline. The search and its
        automatic best estimator are unchanged.
        Refitting uses the template and policies saved during search, not later
        constructor changes. A data-dependent local policy is resolved on the
        supplied training partition and raised to the selected component count if needed;
        the returned regression has integer dimensions.
        Raw inputs must satisfy the same requirements as for fit(), before preprocessing.
        """
        return self._fit_selected(X, y, selection=selection)

    def _fit_selected(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        selection: Selection | None,
        fold: FoldPredictors | None = None,
    ) -> Any:
        check_is_fitted(self, attributes=["selection_"])
        selected = self._validate_selection_compatibility(
            self.selection_ if selection is None else selection
        )
        if fold is None:
            _validate_search_data(X, y)
        template = self._estimator_template_
        param_prefix = _parameter_prefix(template)
        n_components_key, predictor_rank_key = _parameter_keys(param_prefix)
        rank = selected.predictor_rank
        if rank is None:
            if fold is None:
                _, _, prepared = _fold_predictor_limits(
                    template=template, X=X, y=y, splits=(),
                    rank_rule=clone(self._rank_selection_, safe=False), refit=True,
                )
                fold = prepared[-1]
            assert fold.local_rank is not None
            rank = max(selected.n_components, fold.local_rank)
        estimator = clone(template).set_params(**{
            n_components_key: selected.n_components, predictor_rank_key: rank,
        })
        _fit_estimator(estimator, X, y, fold=fold)
        _terminal_pipeline_estimator(estimator).selection_ = selected
        return estimator

    def _validate_selection_compatibility(
        self,
        selection: Selection,
    ) -> Selection:
        """Return a selection after exact compatibility validation."""

        if not isinstance(selection, Selection):
            raise TypeError("selection must be a Selection.")
        if selection.search_fit_id != self.component_path_.search_fit_id:
            raise ValueError("selection is not compatible with this fitted search (different fit).")
        candidates: CandidateValues = (
            "all" if selection.component_candidates is None else selection.component_candidates
        )
        if selection.rule is None:
            expected = self.select(n_components=selection.n_components)
        elif selection.rule == "minimum_cv_mse":
            if selection.absolute_tolerance is None:
                raise ValueError("selection is not compatible with this fitted search.")
            expected = self.select(
                component_selection=MinimumCVMSE(
                    candidates,
                    relative_tolerance=selection.relative_tolerance,
                    absolute_tolerance=selection.absolute_tolerance,
                )
            )
        else:
            expected = self.select(component_selection=BestScore(candidates))
        if selection != expected:
            raise ValueError(
                "selection is not compatible with this fitted search. Use "
                "search.select(...) from this search or the fitted regression's selection_."
            )
        return selection

    def predictor_rank_profile(
        self,
        n_components: int,
    ) -> PredictorRankProfile:
        """Return evaluated predictor-rank results for one paired-mode count.

        Evaluated ranks are sorted ascending. See :class:`pipls.component_path.PredictorRankProfile`
        for reference and tolerance-qualified selections.

        Parameters
        ----------
        n_components : int
            Evaluated paired-mode count whose predictor-rank profile is requested.

        Returns
        -------
        PredictorRankProfile
            Frozen result containing aligned read-only candidate arrays and the
            conditional selection.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If the search has not been fitted.
        ValueError
            If ``n_components`` is not an integer or was not evaluated, or if
            a data-dependent local policy was used (there is no integer-rank sweep).
        """

        check_is_fitted(self, attributes=["cv_results_", "component_path_", "n_splits_"])
        path = self.component_path_
        selected = path._selection_at_index(_component_index(path, n_components))
        if selected.predictor_rank_policy == "local":
            raise ValueError(
                "A data-dependent local policy evaluates a rule, not an integer rank profile."
            )
        rows = np.flatnonzero(
            cast(IntArray, self.cv_results_["n_components"]) == selected.n_components
        )
        ranks = cast(IntArray, self.cv_results_["predictor_rank"])[rows]
        order = np.argsort(ranks)
        indices = rows[order]
        return PredictorRankProfile(
            n_components=selected.n_components,
            predictor_rank=cast(IntArray, self.cv_results_["predictor_rank"])[indices],
            mean_test_score=cast(FloatArray, self.cv_results_["mean_test_score"])[indices],
            mean_cv_mse=cast(
                FloatArray,
                self.cv_results_["mean_response_standardized_mse"],
            )[indices],
            std_cv_mse=cast(
                FloatArray,
                self.cv_results_["std_response_standardized_mse"],
            )[indices],
            predictor_rank_policy=selected.predictor_rank_policy,
            n_splits=self.n_splits_,
            predictor_rank_evidence=selected.predictor_rank_evidence,
            search_fit_id=selected.search_fit_id,
            split_predictor_ranks=_split_predictor_rank_matrix(
                self.cv_results_, self.n_splits_
            )[indices],
        )

    def _more_tags(self) -> dict[str, bool]:
        """Legacy scikit-learn tags for releases before the Tags dataclasses."""

        return {"multioutput": True}

    def __sklearn_tags__(self) -> Any:
        """Declare multi-output target support for the path evaluator."""

        parent = getattr(super(), "__sklearn_tags__", None)
        if parent is None:  # pragma: no cover - scikit-learn 1.4/1.5
            return self._more_tags()
        tags = parent()
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = True
        return tags

    def _resolve_rules(
        self,
    ) -> tuple[RankPolicy | RankSearch, FixedComponents | MinimumCVMSE | BestScore]:
        rank_rule = self.rank_selection
        if rank_rule is None:
            rank_rule = RankSearch()
        if not isinstance(rank_rule, RankSearch) and not callable(rank_rule):
            raise ValueError("rank_selection must be a callable RankPolicy or RankSearch.")
        component_rule = self.component_selection
        if component_rule is None:
            component_rule = MinimumCVMSE()
        if not isinstance(component_rule, (FixedComponents, MinimumCVMSE, BestScore)):
            raise ValueError(
                "component_selection must be FixedComponents, MinimumCVMSE or BestScore."
            )
        if isinstance(rank_rule, (FixedRank, EPVRank, RankSearch)):
            rank_rule._validate()
        component_rule._validate()
        if (
            isinstance(rank_rule, EPVRank)
            and rank_rule.samples_per_rank < _MIN_EPV_SAMPLES_PER_RANK
        ):
            warnings.warn(
                f"samples_per_rank={rank_rule.samples_per_rank:g} is below "
                f"{_MIN_EPV_SAMPLES_PER_RANK}. "
                "The EPV policy may have insufficient statistical support "
                "without external validation.",
                PredictorRankSupportWarning,
                stacklevel=3,
            )
        return rank_rule, component_rule

    def _validate_constructor_parameters(self, template: Any) -> Scorer:
        if not isinstance(self.refit, (bool, np.bool_)):
            raise ValueError("refit must be True or False.")
        _validate_n_jobs(self.n_jobs)
        _validate_cv(self.cv)
        return _resolve_scorer(self.scoring, template)


def _validate_supported_estimator(estimator: Any) -> None:
    if isinstance(estimator, PiPLSRegression):
        return
    if isinstance(estimator, Pipeline):
        if not estimator.steps or not isinstance(estimator.steps[-1][1], PiPLSRegression):
            raise ValueError(
                "estimator pipelines must end with a PiPLSRegression step."
            )
    else:
        raise ValueError(
            "estimator must be PiPLSRegression or a sklearn Pipeline whose final "
            "step is PiPLSRegression."
        )


def _parameter_prefix(template: Any) -> str:
    """Return the unique supported Π-PLS parameter prefix."""

    _validate_supported_estimator(template)
    if isinstance(template, PiPLSRegression):
        return ""

    assert isinstance(template, Pipeline)
    return cast(str, template.steps[-1][0])


def _parameter_keys(prefix: str) -> tuple[str, str]:
    separator = "__" if prefix else ""
    return (
        f"{prefix}{separator}n_components",
        f"{prefix}{separator}predictor_rank",
    )


def _resolve_partition_rank(
    policy: RankPolicy, info: PredictorInfo, *, partition_name: str,
) -> int:
    """Validate the policy return against the prepared predictor information."""
    rank = _as_positive_int(policy(info), name=f"rank_selection result in {partition_name}")
    limit = min(info.n_samples - 1, info.n_features, info.numerical_rank)
    if type(policy) is not FixedRank and rank > limit:
        raise ValueError(
            f"rank_selection result in {partition_name} must lie in [1, {limit}]; got {rank}."
        )
    return rank


def _fold_predictor_limits(
    *,
    template: Any,
    X: ArrayLike,
    y: ArrayLike,
    splits: tuple[CVSplit, ...],
    rank_rule: RankPolicy | RankSearch,
    refit: bool,
) -> tuple[int, int, tuple[FoldPredictors, ...]]:
    """Verify feasibility and prepare reusable training-local predictor information."""

    epv_rule = rank_rule if type(rank_rule) is EPVRank else None
    local_policy = type(rank_rule) is not FixedRank and not isinstance(rank_rule, RankSearch)
    if (
        local_policy and epv_rule is None
        and isinstance(template, Pipeline) and type(template) is not Pipeline
    ):
        raise ValueError(
            "User-defined local rank policies require a standard sklearn Pipeline, "
            "not a Pipeline subclass, to retain the training predictor spectrum."
        )
    prepare_pipeline = local_policy and type(template) is Pipeline
    candidate_rank_limit: int | None = None
    if type(rank_rule) is FixedRank:
        candidate_rank_limit = int(rank_rule.rank)
    elif isinstance(rank_rule, RankSearch):
        candidate_rank_limit = None if rank_rule.max_rank is None else int(rank_rule.max_rank)
        if not isinstance(rank_rule.candidates, str):
            maximum = max(int(rank) for rank in rank_rule.candidates)
            candidate_rank_limit = (
                maximum if candidate_rank_limit is None else min(candidate_rank_limit, maximum)
            )
    feature_counts: list[int] = []
    numerical_ranks: list[int] = []
    retained: list[FoldPredictors] = []
    remaining_bytes = _MAX_RETAINED_BASIS_BYTES
    y_shape = np.shape(y)
    n_targets = 1 if len(y_shape) == 1 else int(y_shape[1])
    partitions = [train for train, _ in splits]
    partitions.append(np.arange(np.shape(y)[0], dtype=np.intp))
    for split_index, train in enumerate(partitions):
        partition_name = (
            f"training split {split_index}" if split_index < len(splits) else "refit partition"
        )
        X_train = _safe_indexing(X, train)
        y_train = _safe_indexing(y, train)
        final_estimator, X_transformed, preprocessing_steps = _prepare_fold_inputs(
            template=template,
            X=X_train,
            y=y_train,
            prepare_pipeline=prepare_pipeline,
        )
        transformed_shape = np.shape(X_transformed)
        if len(transformed_shape) != 2:
            raise ValueError(
                "Pipeline preprocessing must produce a two-dimensional predictor "
                f"matrix; got shape={transformed_shape}."
            )
        n_samples, n_features = transformed_shape
        feature_counts.append(int(n_features))
        algebraic_limit = min(int(n_features), int(n_samples) - 1)
        if algebraic_limit < 1:
            raise ValueError(
                "No positive predictor rank is feasible after preprocessing in "
                f"{partition_name}."
            )

        decomposition = _verified_predictor_decomposition(
            final_estimator, X_transformed, predictor_rank=algebraic_limit
        )
        basis, numerical_rank, _, singular_values = decomposition
        local_rank: int | None = None
        verified_rank = min(algebraic_limit, numerical_rank)
        if verified_rank < 1:
            raise ValueError(
                "No positive predictor rank is numerically feasible after "
                f"preprocessing in {partition_name}."
            )
        if not isinstance(rank_rule, RankSearch):
            local_rank = _resolve_partition_rank(
                rank_rule,
                PredictorInfo(int(n_samples), int(n_features), singular_values, numerical_rank),
                partition_name=partition_name,
            )
        numerical_ranks.append(verified_rank)
        is_refit = split_index == len(splits)
        # Local-policy candidates share the fitted preprocessing used for feasibility.
        # Custom Pipeline subclasses retain their native fit path.
        prepared = preprocessing_steps if not is_refit or refit else None
        keep = (
            verified_rank if candidate_rank_limit is None
            else min(verified_rank, candidate_rank_limit)
        )
        if local_policy:
            assert local_rank is not None
            keep = max(local_rank, min(n_targets, verified_rank))
        retained_basis = basis[:, :keep]
        reusable: PredictorDecomposition | None = None
        can_reuse_basis = type(template) is PiPLSRegression or (
            prepared is not None and type(final_estimator) is PiPLSRegression
        )
        if (not is_refit or refit) and can_reuse_basis and retained_basis.nbytes <= remaining_bytes:
            retained_basis = retained_basis.copy(order="F")
            retained_basis.flags.writeable = False
            reusable = decomposition._replace(basis=retained_basis)
            remaining_bytes -= retained_basis.nbytes
        # A subclass owns its fit; verify EPV-relevant feasibility if it prepares again.
        local_feasibility = (
            (int(n_samples), int(n_features), numerical_rank)
            if epv_rule is not None and isinstance(template, Pipeline)
            and type(template) is not Pipeline else None
        )
        retained.append(FoldPredictors(
            reusable, local_rank, prepared, X_transformed if prepared is not None else None,
            local_feasibility,
        ))
        del decomposition, basis, retained_basis
    return min(feature_counts), min(numerical_ranks), tuple(retained)


def _prepare_fold_inputs(
    *,
    template: Any,
    X: ArrayLike,
    y: ArrayLike | None,
    prepare_pipeline: bool,
) -> tuple[PiPLSRegression, Any, tuple[tuple[str, Any], ...] | None]:
    """Fit training-local preprocessing and optionally retain its fitted steps."""

    if isinstance(template, PiPLSRegression):
        return clone(template), X, None

    assert isinstance(template, Pipeline)
    final_estimator = cast(PiPLSRegression, clone(template.steps[-1][1]))
    if len(template.steps) == 1:
        return final_estimator, X, None
    if prepare_pipeline:
        # A passthrough terminal preserves native validation and intermediate caching.
        preprocessor = clone(template)
        preprocessor.steps = [*preprocessor.steps[:-1], (template.steps[-1][0], "passthrough")]
        X_transformed = preprocessor.fit_transform(X, y)
        return final_estimator, X_transformed, tuple(preprocessor.steps[:-1])
    X_transformed = clone(template[:-1]).fit_transform(X, y)
    return final_estimator, X_transformed, None


def _fit_estimator(
    estimator: Any, X: ArrayLike, y: ArrayLike, *, fold: FoldPredictors | None = None
) -> None:
    """Fit a candidate, suppressing only the rank-support warning."""

    _fit_with_ignored_warnings(
        estimator,
        X,
        y,
        ignored_warning_categories=_CONTROLLED_FIT_WARNING_CATEGORIES,
        fold=fold,
    )


def _adaptive_path_search(
    *,
    n_components: int,
    allowed_ranks: IntArray,
    cache: CandidateCache,
    evaluate_pairs: Callable[[Iterable[Candidate]], None],
    relative_tolerance: float | None,
    absolute_tolerance: float | None,
) -> None:
    def evaluate(ranks: IntArray) -> None:
        evaluate_pairs((n_components, int(rank)) for rank in ranks)

    def evaluated_scores() -> tuple[IntArray, FloatArray]:
        ranks = np.asarray(
            sorted(r for h, r in cache if h == n_components and r is not None),
            dtype=np.intp,
        )
        scores = np.asarray(
            [
                np.mean(cache[(n_components, int(rank))].split_scores)
                for rank in ranks
            ],
            dtype=np.float64,
        )
        if not np.isfinite(scores).all():
            raise ValueError("Mean candidate scores must be finite.")
        return ranks, scores

    _search_adaptive_predictor_ranks(
        allowed_ranks=allowed_ranks,
        evaluate=evaluate,
        evaluated_scores=evaluated_scores,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )


def _build_cv_results(
    *,
    cache: CandidateCache,
    evaluated_pairs: tuple[Candidate, ...],
    rank_policy_description: str | None = None,
    local_refit_rank: int | None = None,
) -> dict[str, Any]:
    n_components = np.asarray([pair[0] for pair in evaluated_pairs], dtype=np.intp)
    configured_ranks = [pair[1] for pair in evaluated_pairs]
    predictor_rank = np.asarray(
        configured_ranks, dtype=object if any(r is None for r in configured_ranks) else np.intp
    )
    split_scores = np.vstack([cache[pair].split_scores for pair in evaluated_pairs])
    split_mse = np.vstack(
        [cache[pair].split_response_standardized_mse for pair in evaluated_pairs]
    )
    split_fit_times = np.vstack([cache[pair].split_fit_times for pair in evaluated_pairs])
    split_score_times = np.vstack([cache[pair].split_score_times for pair in evaluated_pairs])
    mean_scores = np.mean(split_scores, axis=1)
    split_predictor_ranks = np.vstack(
        [cache[pair].split_predictor_ranks for pair in evaluated_pairs]
    )
    descriptions = np.full(len(evaluated_pairs), rank_policy_description, dtype=object)
    refit_ranks = np.asarray(
        [
            max(h, local_refit_rank) if rank is None and local_refit_rank is not None else rank
            for h, rank in evaluated_pairs
        ], dtype=np.intp
    )
    results: dict[str, Any] = {
        "n_components": n_components,
        "predictor_rank": predictor_rank,
        "rank_policy_description": descriptions,
        "refit_predictor_rank": refit_ranks,
        "mean_test_score": mean_scores,
        "std_test_score": np.std(split_scores, axis=1),
        "mean_fit_time": np.mean(split_fit_times, axis=1),
        "std_fit_time": np.std(split_fit_times, axis=1),
        "mean_score_time": np.mean(split_score_times, axis=1),
        "std_score_time": np.std(split_score_times, axis=1),
        "mean_response_standardized_mse": np.mean(split_mse, axis=1),
        "std_response_standardized_mse": np.std(split_mse, axis=1),
    }
    if any(
        not np.isfinite(v).all() for k, v in results.items() if k.startswith(("mean_", "std_"))
    ):
        raise ValueError("Candidate score and timing summaries must be finite.")
    results["rank_test_score"] = _rank_test_scores(mean_scores)
    for split_index in range(split_scores.shape[1]):
        results[f"split{split_index}_predictor_rank"] = split_predictor_ranks[
            :, split_index
        ].copy()
        results[f"split{split_index}_test_score"] = split_scores[:, split_index].copy()
        results[f"split{split_index}_response_standardized_mse"] = split_mse[
            :, split_index
        ].copy()
    return results


def _split_predictor_rank_matrix(results: dict[str, Any], n_splits: int) -> IntArray:
    """Assemble row-by-split evidence from one-dimensional CV result columns."""
    return np.column_stack(
        [results[f"split{index}_predictor_rank"] for index in range(n_splits)]
    )


def _build_component_path(
    *,
    results: dict[str, Any],
    conditional_indices: IntArray,
    predictor_rank_policy: PredictorRankPolicy,
    n_splits: int,
    predictor_rank_evidence: tuple[PredictorRankEvidence, ...] | None,
    rank_policy_description: str | None = None,
    search_fit_id: str | None = None,
    local_refit_rank: int | None = None,
) -> ComponentPath:
    """Return one conditionally selected predictor-rank result per paired-mode count."""

    return ComponentPath(
        n_components=cast(IntArray, results["n_components"])[conditional_indices],
        predictor_rank=cast(RankArray, results["predictor_rank"])[conditional_indices],
        predictor_rank_policy=predictor_rank_policy,
        mean_test_score=cast(FloatArray, results["mean_test_score"])[conditional_indices],
        mean_cv_mse=cast(
            FloatArray,
            results["mean_response_standardized_mse"],
        )[conditional_indices],
        std_cv_mse=cast(
            FloatArray,
            results["std_response_standardized_mse"],
        )[conditional_indices],
        n_splits=n_splits,
        predictor_rank_evidence=predictor_rank_evidence,
        split_predictor_ranks=_split_predictor_rank_matrix(results, n_splits)[conditional_indices],
        rank_policy_description=rank_policy_description,
        search_fit_id=search_fit_id,
        local_refit_rank=local_refit_rank,
    )


def _resolve_component_values(values: CandidateValues, *, upper: int) -> IntArray:
    if isinstance(values, str) and values == "all":
        return np.arange(1, upper + 1, dtype=np.intp)
    return _resolve_integer_values(
        values,
        name="component_selection.candidates",
        lower=1,
        upper=upper,
    )


def _resolve_integer_values(
    values: CandidateValues | None,
    *,
    name: str,
    lower: int,
    upper: int,
) -> IntArray:
    """Resolve the domain of previously validated integer candidates."""
    if values is None:
        return np.arange(lower, upper + 1, dtype=np.intp)
    # Check bounds before converting to platform-sized integers.
    ordered = sorted(int(value) for value in values)
    if ordered[0] < lower or ordered[-1] > upper:
        raise ValueError(f"{name} values must lie in [{lower}, {upper}].")
    return np.asarray(ordered, dtype=np.intp)


def _resolve_scorer(scoring: Scoring, estimator: Any) -> Scorer:
    if isinstance(scoring, str):
        try:
            return cast(Scorer, get_scorer(scoring))
        except ValueError as error:
            raise ValueError(f"Unknown scoring value {scoring!r}.") from error
    if scoring is None:
        return cast(Scorer, check_scoring(estimator, scoring=None))
    if callable(scoring):
        return scoring
    raise ValueError(
        "scoring must be None, a scikit-learn scorer name, or callable; "
        f"got {scoring!r}."
    )


def _validate_n_jobs(n_jobs: int | None) -> None:
    if n_jobs is None:
        return
    if isinstance(n_jobs, (bool, np.bool_)) or not isinstance(n_jobs, (int, np.integer)):
        raise ValueError(f"n_jobs must be None or a nonzero integer; got {n_jobs!r}.")
    if int(n_jobs) == 0:
        raise ValueError("n_jobs must not be zero.")


def _validate_cv(cv: object) -> None:
    if isinstance(cv, (bool, np.bool_)):
        raise ValueError("cv must be an integer at least 2, a splitter, or an iterable of splits.")
    if isinstance(cv, (int, np.integer)) and int(cv) < 2:
        raise ValueError("cv must be at least 2 when supplied as an integer.")
    if cv is None:
        return
    if isinstance(cv, (float, np.floating, str, bytes)):
        raise ValueError("cv must be an integer at least 2, a splitter, or an iterable of splits.")
