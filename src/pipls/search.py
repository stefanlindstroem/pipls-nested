"""Pipeline-aware cross-validated Π-PLS model selection."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any, cast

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
from sklearn.utils.validation import check_is_fitted

from ._core import PredictorDecomposition, _resolve_predictor_svd_solver
from ._cv_engine import (
    CandidateCache,
    FoldDecompositions,
    _evaluate_candidate_batch,
    _fit_with_ignored_warnings,
    _PiPLSCandidate,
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
    EPVParameters,
    PiPLSComponentPath,
    PiPLSPredictorRankEvidence,
    PiPLSPredictorRankProfile,
    PiPLSSelection,
    PredictorRankPolicy,
    RankArray,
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
    CVRank,
    EPVRank,
    FixedComponents,
    FixedRank,
    MinimumCVMSE,
    _epv_rank_limit,
    _validated_absolute_tolerance,
    _validated_relative_tolerance,
)

__all__ = ["PiPLSSearchCV"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
Scorer = Callable[[Any, ArrayLike, ArrayLike], float]
Scoring = str | Scorer | None
_CONTROLLED_FIT_WARNING_CATEGORIES = (PredictorRankSupportWarning,)
# Bound retained exact bases in the parent process; this is not a total memory limit.
_MAX_RETAINED_BASIS_BYTES = 64 * 1024**2


def _default_pipls_template() -> PiPLSRegression:
    """Return a direct template with one component and the default rank rule."""

    return PiPLSRegression(n_components=1)


def _selection_at_count(
    path: PiPLSComponentPath,
    n_components: int,
) -> PiPLSSelection:
    """Return one stored component-path row by paired-mode count."""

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
    return path._selection_at_index(index)


def _minimum_cv_mse_reference(path: PiPLSComponentPath) -> PiPLSSelection:
    """Return the first exact minimum-CV-MSE path row without rule provenance."""

    return path._selection_at_index(int(np.argmin(path.cv_mse_mean)))


def _select_minimum_cv_mse(
    path: PiPLSComponentPath,
    *,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> PiPLSSelection:
    """Return the smallest path row within both CV-MSE tolerances."""

    reference = _minimum_cv_mse_reference(path)
    threshold = _cv_mse_tolerance_threshold(
        reference.cv_mse_mean,
        relative_tolerance,
        absolute_tolerance,
    )
    eligible = np.flatnonzero(path.cv_mse_mean <= threshold)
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

    Every candidate is a :class:`pipls.PiPLSRegression` clone with fixed
    ``n_components`` and either an integer predictor rank or a fit-local EPV
    rule, fitted independently inside each training fold. By default, fit selects
    a conditioned path row and refits on the complete input. Manual inspection
    and fitting remain available through :meth:`select` and :meth:`fit_selected`.
    CVRank() evaluates the complete
    hard-feasible integer domain by default; EPVRank() is fit-local.

    Parameters
    ----------
    estimator : PiPLSRegression, sklearn.pipeline.Pipeline or None, default=None
        Direct Π-PLS estimator or pipeline whose final step is
        :class:`pipls.PiPLSRegression`. Path preflight and candidate evaluation
        replace the component count and rank configuration on a clone, preserving
        preprocessing, scaling and decomposition settings. None creates a direct
        regression template with the default fit-local EPV rule.
    rank_selection : FixedRank, EPVRank, CVRank or None, default=None
        Explicit rule overrides the cloned template; None inherits its rank rule
        (EPVRank() for the default template).
    component_selection : FixedComponents, MinimumCVMSE, BestScore or None, default=None
        Component domain and default selection rule. None uses MinimumCVMSE().
    cv : int, splitter, iterable or None, default=5
        Cross-validation specification. ``None`` requests the standard five-fold
        regression split.
    scoring : str, callable or None, default=neg_response_standardized_mse
        Scikit-learn scorer name, scorer callable, or ``None`` to use estimator
        ``score``. The default is the public callable
        :func:`pipls.metrics.neg_response_standardized_mse`.
    refit : bool, default=True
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
        eventual refit partition. For fit-local EPV it bounds the admissible
        component counts; individual fits may realize larger predictor ranks.
    search_is_exhaustive_ : bool
        Whether every admissible pair was evaluated.
    rank_selection_ : FixedRank, EPVRank or CVRank
        Resolved clone of the rank rule used during fitting.
    component_selection_ : FixedComponents, MinimumCVMSE or BestScore
        Resolved clone of the configured component rule.
    scorer_ : callable
        Validated scikit-learn scorer used during fitting.
    cv_results_ : dict of str to ndarray
        Full candidate-level results with stable ``n_components`` and
        ``predictor_rank`` columns (None for fit-local EPV), split and summary
        scores, response-standardized MSE values, timing summaries, and minimum
        score ranks formed with the private numerical tie comparison.
        ``split{k}_predictor_rank`` stores each actual fitted rank;
        ``epv_parameters`` stores the immutable fit-local EPV configuration,
        or None for an integer candidate.
    selection_ : PiPLSSelection
        Automatically selected conditioned path row.
    best_index_ : int
        Candidate index of that selection in cv_results_.
    best_params_ : dict
        Selected regression configuration, including pipeline parameter prefixes.
    best_score_ : float
        Mean configured CV score of the selected candidate, not necessarily the maximum.
    best_estimator_ : estimator
        Selected estimator fitted on the complete search input; only with refit=True.
    component_path_ : PiPLSComponentPath
        Immutable concise view with one conditionally selected predictor-rank
        result per paired-mode count. Use :meth:`predictor_rank_profile` for the
        evaluated rank candidates at one paired-mode count.
    """

    def __init__(
        self,
        estimator: Any | None = None,
        *,
        rank_selection: FixedRank | EPVRank | CVRank | None = None,
        component_selection: FixedComponents | MinimumCVMSE | BestScore | None = None,
        cv: object = 5,
        scoring: Scoring = neg_response_standardized_mse,
        refit: bool = True,
        n_jobs: int | None = None,
    ) -> None:
        self.estimator = estimator
        self.rank_selection = rank_selection
        self.component_selection = component_selection
        self.cv = cv
        self.scoring = scoring
        self.refit = refit
        self.n_jobs = n_jobs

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
            self._fit(X, y, groups=groups)
            self.selection_ = self.select()
            selected = self.selection_
            matches = np.flatnonzero(
                (self.cv_results_["n_components"] == selected.n_components)
                & (self.cv_results_["predictor_rank"] == selected.predictor_rank)
            )
            self.best_index_ = int(matches[0])
            self.best_score_ = float(selected.mean_test_score)
            self.best_params_ = {
                key: clone(value, safe=False)
                for key, value in self.cv_results_["params"][self.best_index_].items()
            }
            if self.refit:
                self.best_estimator_ = self.fit_selected(X, y, selection=selected)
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
    ) -> PiPLSSearchCV:
        template = (
            _default_pipls_template() if self.estimator is None else self.estimator
        )
        pipls_param_prefix = _resolve_pipls_param_prefix(template)
        rank_rule, component_rule = self._resolve_rules(template)
        scorer = self._validate_constructor_parameters(template)
        epv_rule = rank_rule if isinstance(rank_rule, EPVRank) else None
        # Candidate evaluation overrides the cloned template, never the caller's estimator.
        prefix = f"{pipls_param_prefix}__" if pipls_param_prefix else ""
        template = clone(template).set_params(**{f"{prefix}rank_selection": epv_rule})
        self.rank_selection_ = clone(rank_rule)
        self.component_selection_ = clone(component_rule)
        validated = _validate_estimator_data(
            self,
            X,
            y,
            reset=True,
            accept_sparse=False,
            dtype=np.float64,
            multi_output=True,
            y_numeric=True,
            ensure_min_samples=2,
            copy=False,
        )
        X_checked, y_checked = cast(tuple[Any, Any], validated)
        X_array = np.asarray(X_checked, dtype=np.float64)
        y_array = np.asarray(y_checked, dtype=np.float64)
        y_2d = y_array.reshape(-1, 1) if y_array.ndim == 1 else y_array
        self.n_targets_ = int(y_2d.shape[1])
        X_indexable, y_indexable = indexable(X, y)

        n_components_key, rank_selection_key = _pipls_parameter_keys(
            pipls_param_prefix
        )
        materialized = _materialize_cv_splits(self.cv, X_indexable, y_indexable, groups=groups)
        self._cv_splits_ = materialized.splits
        self._n_samples_fit_ = int(X_array.shape[0])
        _validate_singleton_validation_scoring(self.scoring, self._cv_splits_)
        self.n_splits_ = len(self._cv_splits_)
        fold_feature_limit, fold_numerical_rank_limit, predictor_decompositions = (
            _fold_predictor_limits(
                template=template,
                X=X_indexable,
                y=y_indexable,
                splits=self._cv_splits_,
                rank_rule=rank_rule,
            )
        )
        dimensional_limit = _hard_predictor_rank_limit(
            n_features=fold_feature_limit,
            n_train_min=materialized.n_train_min,
        )
        hard_limit = min(dimensional_limit, fold_numerical_rank_limit)
        cap = rank_rule.max_predictor_rank if isinstance(rank_rule, (CVRank, EPVRank)) else None
        self.max_predictor_rank_ = hard_limit if cap is None else min(int(cap), hard_limit)
        predictor_rank_values: IntArray | None
        predictor_rank_relative_tolerance: float | None = None
        predictor_rank_absolute_tolerance: float | None = None
        if isinstance(rank_rule, EPVRank):
            predictor_rank_policy: PredictorRankPolicy = "epv"
            predictor_rank_values = None
        elif isinstance(rank_rule, FixedRank):
            predictor_rank_policy = "fixed"
            predictor_rank_values = _validated_integer_values(
                [rank_rule.rank], name="rank_selection", lower=1, upper=self.max_predictor_rank_
            )
        else:
            predictor_rank_policy = "optimized"
            values = None if isinstance(rank_rule.candidates, str) else rank_rule.candidates
            predictor_rank_values = _validated_integer_values(
                values, name="rank_selection.candidates", lower=1, upper=self.max_predictor_rank_
            )
            predictor_rank_relative_tolerance = _validated_relative_tolerance(
                rank_rule.relative_tolerance
            )
            predictor_rank_absolute_tolerance = _validated_absolute_tolerance(
                rank_rule.absolute_tolerance
            )

        h_limit = min(
            self.n_targets_,
            (
                self.max_predictor_rank_
                if predictor_rank_values is None
                else int(np.max(predictor_rank_values))
            ),
        )
        component_values = _validated_component_values(
            (
                [component_rule.n_components]
                if isinstance(component_rule, FixedComponents)
                else component_rule.candidates
            ),
            upper=h_limit,
        )
        admissible: tuple[tuple[int, int | None], ...]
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
        missing_components = [
            int(h)
            for h in component_values
            if not any(candidate_h == int(h) for candidate_h, _ in admissible)
        ]
        if missing_components:
            missing = ", ".join(map(str, missing_components))
            raise ValueError(
                "Every n_components value must have at least one admissible predictor "
                f"rank; missing ranks for {missing}."
            )
        self.scorer_ = scorer
        cache: CandidateCache = {}
        if not isinstance(rank_rule, CVRank) or rank_rule.search_method == "exhaustive":
            _evaluate_path_batch(
                pairs=admissible,
                cache=cache,
                template=template,
                n_components_key=n_components_key,
                rank_selection_key=rank_selection_key,
                scorer=scorer,
                scoring=self.scoring,
                X=X_indexable,
                y=y_indexable,
                splits=self._cv_splits_,
                predictor_decompositions=predictor_decompositions,
                n_jobs=self.n_jobs,
            )
        else:
            for h_value in component_values:
                h = int(h_value)
                allowed = np.asarray(
                    [
                        candidate_rank
                        for candidate_h, candidate_rank in admissible
                        if candidate_h == h and candidate_rank is not None
                    ],
                    dtype=np.intp,
                )
                _adaptive_path_search(
                    n_components=h,
                    allowed_ranks=allowed,
                    cache=cache,
                    template=template,
                    n_components_key=n_components_key,
                    rank_selection_key=rank_selection_key,
                    scorer=scorer,
                    scoring=self.scoring,
                    X=X_indexable,
                    y=y_indexable,
                    splits=self._cv_splits_,
                    predictor_decompositions=predictor_decompositions,
                    n_jobs=self.n_jobs,
                    relative_tolerance=predictor_rank_relative_tolerance,
                    absolute_tolerance=predictor_rank_absolute_tolerance,
                )

        evaluated_pairs = tuple(sorted(cache, key=lambda pair: (pair[0], pair[1] or 0)))
        self.search_is_exhaustive_ = len(evaluated_pairs) == len(admissible)

        epv_parameters: EPVParameters | None = None
        if epv_rule is not None:
            epv_parameters = (
                float(epv_rule.samples_per_rank),
                None if epv_rule.max_predictor_rank is None
                else int(epv_rule.max_predictor_rank),
            )
        self.cv_results_ = _build_path_cv_results(
            cache=cache,
            evaluated_pairs=evaluated_pairs,
            epv_parameters=epv_parameters,
        )
        params = np.empty(len(evaluated_pairs), dtype=object)
        for index, (h, rank) in enumerate(evaluated_pairs):
            candidate_rule: FixedRank | EPVRank
            if rank is None:
                assert epv_rule is not None
                candidate_rule = clone(epv_rule)
            else:
                candidate_rule = FixedRank(rank)
            params[index] = {n_components_key: h, rank_selection_key: candidate_rule}
        self.cv_results_["params"] = params
        conditional_indices: list[int] = []
        predictor_rank_evidence: list[PiPLSPredictorRankEvidence] = []
        for h_value in component_values:
            indices = np.flatnonzero(self.cv_results_["n_components"] == int(h_value))
            if not indices.size:
                continue
            if predictor_rank_policy == "optimized":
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
                    PiPLSPredictorRankEvidence(
                        reference_predictor_rank=rank_selection.reference_rank,
                        reference_mean_test_score=rank_selection.reference_score,
                        reference_cv_mse_mean=float(
                            self.cv_results_["mean_response_standardized_mse"][
                                indices[reference_local]
                            ]
                        ),
                        reference_cv_mse_std=float(
                            self.cv_results_["std_response_standardized_mse"][
                                indices[reference_local]
                            ]
                        ),
                        relative_tolerance=predictor_rank_relative_tolerance,
                        absolute_tolerance=predictor_rank_absolute_tolerance,
                    )
                )
            else:
                conditional_indices.append(_select_best_index(self.cv_results_, indices))

        self.component_path_ = _build_component_path(
            results=self.cv_results_,
            conditional_indices=np.asarray(conditional_indices, dtype=np.intp),
            predictor_rank_policy=predictor_rank_policy,
            n_splits=self.n_splits_,
            epv_parameters=epv_parameters,
            predictor_rank_evidence=(
                tuple(predictor_rank_evidence)
                if predictor_rank_policy == "optimized"
                else None
            ),
        )
        return self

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
        return self.refit is True

    @available_if(_refit_enabled)  # type: ignore[untyped-decorator]
    def predict(self, X: ArrayLike) -> FloatArray:
        """Predict with the selected estimator fitted on the complete search input."""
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
    ) -> PiPLSSelection:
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
            return _selection_at_count(path, n_components)
        rule = self.component_selection_ if component_selection is None else component_selection
        if not isinstance(rule, (FixedComponents, MinimumCVMSE, BestScore)):
            raise ValueError(
                "component_selection must be FixedComponents, MinimumCVMSE or BestScore."
            )
        rule._validate()
        if isinstance(rule, FixedComponents):
            return _selection_at_count(path, rule.n_components)
        candidates = None
        if not isinstance(rule.candidates, str):
            counts = tuple(sorted(int(h) for h in rule.candidates))
            for h in counts:
                _selection_at_count(path, h)
            if counts != tuple(path.n_components):
                candidates = counts
                indices = np.searchsorted(path.n_components, counts)
                path = replace(
                    path,
                    n_components=path.n_components[indices],
                    predictor_rank=path.predictor_rank[indices],
                    mean_test_score=path.mean_test_score[indices],
                    cv_mse_mean=path.cv_mse_mean[indices],
                    cv_mse_std=path.cv_mse_std[indices],
                    predictor_rank_evidence=(
                        None
                        if path.predictor_rank_evidence is None
                        else tuple(path.predictor_rank_evidence[int(i)] for i in indices)
                    ),
                    split_predictor_ranks=(
                        None
                        if path.split_predictor_ranks is None
                        else path.split_predictor_ranks[indices]
                    ),
                )
        if isinstance(rule, BestScore):
            selected = replace(
                path._selection_at_index(_select_best_path_index(path)), rule="best_score"
            )
        else:
            selected = _select_minimum_cv_mse(
                path,
                relative_tolerance=_validated_relative_tolerance(rule.relative_tolerance),
                absolute_tolerance=_validated_absolute_tolerance(rule.absolute_tolerance),
            )
        return replace(selected, component_candidates=candidates)

    def fit_selected(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        selection: PiPLSSelection | None = None,
    ) -> Any:
        """Fit a fresh selected model on the supplied full training data.

        By default use the stored automatic selection_. An explicit immutable
        selection must exactly match this search's evidence. The returned estimator
        owns that selection; the search and its automatic best estimator are unchanged.
        """
        check_is_fitted(self, attributes=["selection_"])
        selected = self._validate_selection_compatibility(
            self.selection_ if selection is None else selection
        )
        template = (
            _default_pipls_template() if self.estimator is None else self.estimator
        )
        pipls_param_prefix = _resolve_pipls_param_prefix(template)
        n_components_key, _ = _pipls_parameter_keys(pipls_param_prefix)
        estimator = _template_for_selection(template, selected).set_params(
            **{n_components_key: selected.n_components}
        )
        _fit_path_estimator(estimator, X, y)
        estimator.selection_ = selected
        return estimator

    def _validate_selection_compatibility(
        self,
        selection: PiPLSSelection,
    ) -> PiPLSSelection:
        """Return a selection after exact compatibility validation."""

        if not isinstance(selection, PiPLSSelection):
            raise TypeError("selection must be a PiPLSSelection.")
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
                "search.select(...) from this search or its exact model.selection_."
            )
        return selection

    def predictor_rank_profile(
        self,
        n_components: int,
    ) -> PiPLSPredictorRankProfile:
        """Return evaluated predictor-rank results for one paired-mode count.

        Rows are sorted by ascending predictor rank and include only candidates
        actually evaluated by the fitted search. ``reference_selection`` is the
        exact configured-score optimum; ``selection`` is the smallest evaluated
        rank satisfying the fitted predictor-rank tolerances.

        Parameters
        ----------
        n_components : int
            Evaluated paired-mode count whose predictor-rank profile is requested.

        Returns
        -------
        PiPLSPredictorRankProfile
            Frozen result containing aligned read-only candidate arrays and the
            conditional selection.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If the search has not been fitted.
        ValueError
            If ``n_components`` is not an integer or was not evaluated, or if
            fit-local EPV was used (there is no integer-rank sweep).
        """

        check_is_fitted(self, attributes=["cv_results_", "component_path_", "n_splits_"])
        selected = _selection_at_count(
            self.component_path_,
            n_components,
        )
        if selected.epv_parameters is not None:
            raise ValueError("Fit-local EPV evaluates a rank policy, not an integer rank profile.")
        rows = np.flatnonzero(
            cast(IntArray, self.cv_results_["n_components"]) == selected.n_components
        )
        ranks = cast(IntArray, self.cv_results_["predictor_rank"])[rows]
        order = np.argsort(ranks)
        indices = rows[order]
        return PiPLSPredictorRankProfile(
            n_components=selected.n_components,
            predictor_rank=cast(IntArray, self.cv_results_["predictor_rank"])[indices],
            mean_test_score=cast(FloatArray, self.cv_results_["mean_test_score"])[indices],
            cv_mse_mean=cast(
                FloatArray,
                self.cv_results_["mean_response_standardized_mse"],
            )[indices],
            cv_mse_std=cast(
                FloatArray,
                self.cv_results_["std_response_standardized_mse"],
            )[indices],
            predictor_rank_policy=selected.predictor_rank_policy,
            n_splits=self.n_splits_,
            predictor_rank_evidence=selected.predictor_rank_evidence,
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
        self, template: Any
    ) -> tuple[FixedRank | EPVRank | CVRank, FixedComponents | MinimumCVMSE | BestScore]:
        terminal = _terminal_pipeline_estimator(template)
        rank_rule = self.rank_selection
        if rank_rule is None:
            rank_rule = terminal._resolved_rank_rule()
        if not isinstance(rank_rule, (FixedRank, EPVRank, CVRank)):
            raise ValueError("rank_selection must be FixedRank, EPVRank or CVRank.")
        component_rule = self.component_selection
        if component_rule is None:
            component_rule = MinimumCVMSE()
        if not isinstance(component_rule, (FixedComponents, MinimumCVMSE, BestScore)):
            raise ValueError(
                "component_selection must be FixedComponents, MinimumCVMSE or BestScore."
            )
        rank_rule._validate()
        component_rule._validate()
        if isinstance(rank_rule, EPVRank) and rank_rule.samples_per_rank < 5:
            warnings.warn(
                f"samples_per_rank={rank_rule.samples_per_rank:g} is below 5. "
                "The EPV policy may have insufficient statistical support "
                "without external validation.",
                PredictorRankSupportWarning,
                stacklevel=3,
            )
        return rank_rule, component_rule

    def _validate_constructor_parameters(self, template: Any) -> Scorer:
        if not isinstance(self.refit, bool):
            raise ValueError("refit must be True or False.")
        _validate_n_jobs(self.n_jobs)
        _validate_cv(self.cv)
        return _resolve_path_scorer(self.scoring, template)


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


def _template_for_selection(template: Any, selection: PiPLSSelection) -> Any:
    """Clone the template and restore the immutable selected rank configuration."""
    result = clone(template)
    prefix = _resolve_pipls_param_prefix(template)
    separator = "__" if prefix else ""
    if selection.epv_parameters is not None:
        rule: FixedRank | EPVRank = EPVRank(*selection.epv_parameters)
    else:
        assert selection.predictor_rank is not None
        rule = FixedRank(selection.predictor_rank)
    result.set_params(**{f"{prefix}{separator}rank_selection": rule})
    return result


def _resolve_pipls_param_prefix(template: Any) -> str:
    """Return the unique supported Π-PLS parameter prefix."""

    _validate_supported_estimator(template)
    if isinstance(template, PiPLSRegression):
        return ""

    assert isinstance(template, Pipeline)
    return cast(str, template.steps[-1][0])


def _pipls_parameter_keys(prefix: str) -> tuple[str, str]:
    separator = "__" if prefix else ""
    return (
        f"{prefix}{separator}n_components",
        f"{prefix}{separator}rank_selection",
    )


def _fold_predictor_limits(
    *,
    template: Any,
    X: ArrayLike,
    y: ArrayLike,
    splits: tuple[CVSplit, ...],
    rank_rule: FixedRank | EPVRank | CVRank,
) -> tuple[int, int, FoldDecompositions]:
    """Verify fold and refit feasibility; retain eligible fold-local exact bases."""

    epv_rule = rank_rule if isinstance(rank_rule, EPVRank) else None
    candidate_rank_limit: int | None = None
    smallest_candidate_rank = 1
    if isinstance(rank_rule, FixedRank):
        candidate_rank_limit = smallest_candidate_rank = int(rank_rule.rank)
    elif isinstance(rank_rule, CVRank):
        candidate_rank_limit = rank_rule.max_predictor_rank
        if not isinstance(rank_rule.candidates, str):
            smallest_candidate_rank = int(np.min(rank_rule.candidates))
            maximum = int(np.max(rank_rule.candidates))
            candidate_rank_limit = (
                maximum if candidate_rank_limit is None else min(candidate_rank_limit, maximum)
            )
    feature_counts: list[int] = []
    numerical_ranks: list[int] = []
    retained: list[PredictorDecomposition | None] = []
    remaining_bytes = _MAX_RETAINED_BASIS_BYTES
    preflight_random_state = np.random.RandomState()
    preflight_random_state.set_state(np.random.get_state())
    partitions = [train for train, _ in splits]
    partitions.append(np.arange(np.shape(y)[0], dtype=np.intp))
    for split_index, train in enumerate(partitions):
        partition_name = (
            f"training split {split_index}" if split_index < len(splits) else "refit partition"
        )
        X_train = _safe_indexing(X, train)
        y_train = _safe_indexing(y, train)
        final_estimator, X_transformed = _prepare_fold_pipls_inputs(
            template=template,
            X=X_train,
            y=y_train,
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

        if final_estimator.random_state is None:
            final_estimator.set_params(random_state=preflight_random_state)
        requested_rank = (
            algebraic_limit
            if epv_rule is None
            else _epv_rank_limit(
                epv_rule, n_samples=int(n_samples), n_features=int(n_features)
            )
        )
        decomposition = _verified_predictor_decomposition(
            final_estimator, X_transformed, predictor_rank=requested_rank
        )
        basis, numerical_rank, exact, tolerance, solver = decomposition
        verified_rank = min(requested_rank, numerical_rank)
        if verified_rank < 1:
            raise ValueError(
                "No positive predictor rank is numerically feasible after "
                f"preprocessing in {partition_name}."
            )
        numerical_ranks.append(verified_rank)
        if split_index == len(splits):
            continue  # The refit is a new fit, not part of the candidate cache.
        # Only an unmodified bare regression has deterministic predictor preprocessing.
        # For auto, avoid sharing if any candidate could use randomized SVD.
        smallest_rank = requested_rank if epv_rule is not None else smallest_candidate_rank
        can_reuse = (
            type(template) is PiPLSRegression
            and exact
            and _resolve_predictor_svd_solver(
                shape=(int(n_samples), int(n_features)),
                predictor_rank=smallest_rank,
                svd_solver=final_estimator.svd_solver,
            ) == "full"
        )
        keep = (
            verified_rank if candidate_rank_limit is None
            else min(verified_rank, candidate_rank_limit)
        )
        retained_basis = basis[:, :keep]
        if can_reuse and retained_basis.nbytes <= remaining_bytes:
            # Copy only the useful columns, not the backing full SVD array.
            retained_basis = retained_basis.copy(order="F")
            retained_basis.flags.writeable = False
            retained.append((retained_basis, numerical_rank, exact, tolerance, solver))
            remaining_bytes -= retained_basis.nbytes
        else:
            retained.append(None)
        del decomposition, basis, retained_basis
    return min(feature_counts), min(numerical_ranks), tuple(retained)


def _prepare_fold_pipls_inputs(
    *,
    template: Any,
    X: ArrayLike,
    y: ArrayLike,
) -> tuple[PiPLSRegression, Any]:
    """Fit fold-local preprocessing and return its final Π-PLS template and X."""

    if isinstance(template, PiPLSRegression):
        return clone(template), X

    assert isinstance(template, Pipeline)
    final_estimator = cast(PiPLSRegression, clone(template.steps[-1][1]))
    if len(template.steps) == 1:
        return final_estimator, X
    preprocessor = clone(template[:-1])
    X_transformed = preprocessor.fit_transform(X, y)
    return final_estimator, X_transformed


def _evaluate_path_batch(
    *,
    pairs: Iterable[tuple[int, int | None]],
    cache: CandidateCache,
    template: Any,
    n_components_key: str,
    rank_selection_key: str,
    scorer: Scorer | None,
    scoring: Scoring,
    X: ArrayLike,
    y: ArrayLike,
    splits: tuple[CVSplit, ...],
    predictor_decompositions: FoldDecompositions,
    n_jobs: int | None,
) -> None:
    _evaluate_candidate_batch(
        candidates=(
            _PiPLSCandidate(n_components=h, predictor_rank=r) for h, r in pairs
        ),
        cache=cache,
        template=template,
        n_components_key=n_components_key,
        rank_selection_key=rank_selection_key,
        scorer=scorer,
        use_default_scoring=_uses_default_path_scoring(scoring),
        X=X,
        y=y,
        splits=splits,
        predictor_decompositions=predictor_decompositions,
        n_jobs=n_jobs,
        ignored_warning_categories=_CONTROLLED_FIT_WARNING_CATEGORIES,
    )


def _fit_path_estimator(estimator: Any, X: ArrayLike, y: ArrayLike) -> None:
    """Fit one path-owned estimator while suppressing only the support diagnostic."""

    _fit_with_ignored_warnings(
        estimator,
        X,
        y,
        ignored_warning_categories=_CONTROLLED_FIT_WARNING_CATEGORIES,
    )


def _adaptive_path_search(
    *,
    n_components: int,
    allowed_ranks: IntArray,
    cache: CandidateCache,
    template: Any,
    n_components_key: str,
    rank_selection_key: str,
    scorer: Scorer | None,
    scoring: Scoring,
    X: ArrayLike,
    y: ArrayLike,
    splits: tuple[CVSplit, ...],
    predictor_decompositions: FoldDecompositions,
    n_jobs: int | None,
    relative_tolerance: float | None,
    absolute_tolerance: float | None,
) -> None:
    def evaluate(ranks: IntArray) -> None:
        _evaluate_path_batch(
            pairs=((n_components, int(rank)) for rank in ranks),
            cache=cache,
            template=template,
            n_components_key=n_components_key,
            rank_selection_key=rank_selection_key,
            scorer=scorer,
            scoring=scoring,
            X=X,
            y=y,
            splits=splits,
            predictor_decompositions=predictor_decompositions,
            n_jobs=n_jobs,
        )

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
        return ranks, scores

    _search_adaptive_predictor_ranks(
        allowed_ranks=allowed_ranks,
        evaluate=evaluate,
        evaluated_scores=evaluated_scores,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )


def _uses_default_path_scoring(scoring: Scoring) -> bool:
    """Return whether the public default response-standardized scorer is requested."""

    return scoring is neg_response_standardized_mse


def _build_path_cv_results(
    *,
    cache: CandidateCache,
    evaluated_pairs: tuple[tuple[int, int | None], ...],
    epv_parameters: EPVParameters | None = None,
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
    epv_configurations = np.empty(len(evaluated_pairs), dtype=object)
    epv_configurations.fill(epv_parameters)
    results: dict[str, Any] = {
        "n_components": n_components,
        "predictor_rank": predictor_rank,
        "epv_parameters": epv_configurations,
        "mean_test_score": mean_scores,
        "std_test_score": np.std(split_scores, axis=1),
        "mean_fit_time": np.mean(split_fit_times, axis=1),
        "std_fit_time": np.std(split_fit_times, axis=1),
        "mean_score_time": np.mean(split_score_times, axis=1),
        "std_score_time": np.std(split_score_times, axis=1),
        "mean_response_standardized_mse": np.mean(split_mse, axis=1),
        "std_response_standardized_mse": np.std(split_mse, axis=1),
    }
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
    predictor_rank_evidence: tuple[PiPLSPredictorRankEvidence, ...] | None,
    epv_parameters: EPVParameters | None = None,
) -> PiPLSComponentPath:
    """Return one conditionally selected predictor-rank result per paired-mode count."""

    return PiPLSComponentPath(
        n_components=cast(IntArray, results["n_components"])[conditional_indices],
        predictor_rank=cast(RankArray, results["predictor_rank"])[conditional_indices],
        predictor_rank_policy=predictor_rank_policy,
        mean_test_score=cast(FloatArray, results["mean_test_score"])[conditional_indices],
        cv_mse_mean=cast(
            FloatArray,
            results["mean_response_standardized_mse"],
        )[conditional_indices],
        cv_mse_std=cast(
            FloatArray,
            results["std_response_standardized_mse"],
        )[conditional_indices],
        n_splits=n_splits,
        predictor_rank_evidence=predictor_rank_evidence,
        split_predictor_ranks=_split_predictor_rank_matrix(results, n_splits)[conditional_indices],
        epv_parameters=epv_parameters,
    )


def _select_best_path_index(path: PiPLSComponentPath) -> int:
    """Return the configured-score optimum on the conditioned component path."""

    maximum = float(np.max(path.mean_test_score))
    tied = np.flatnonzero(_tied_score_mask(path.mean_test_score, maximum))
    if path.epv_parameters is not None:
        return int(tied[np.argmin(path.n_components[tied])])
    return int(
        tied[
            np.lexsort(
                (
                    path.predictor_rank[tied],
                    path.n_components[tied],
                )
            )[0]
        ]
    )


def _select_best_index(
    results: dict[str, Any],
    indices: IntArray | None = None,
) -> int:
    all_scores = cast(FloatArray, results["mean_test_score"])
    candidate_indices = (
        np.arange(all_scores.size, dtype=np.intp) if indices is None else indices
    )
    scores = all_scores[candidate_indices]
    maximum = float(np.max(scores))
    tied = candidate_indices[_tied_score_mask(scores, maximum)]
    n_components = cast(IntArray, results["n_components"])[tied]
    predictor_rank = cast(RankArray, results["predictor_rank"])[tied]
    if predictor_rank.dtype == object:
        return int(tied[np.argmin(n_components)])
    return int(tied[np.lexsort((predictor_rank, n_components))[0]])


def _validated_component_values(values: CandidateValues, *, upper: int) -> IntArray:
    if isinstance(values, str) and values == "all":
        return np.arange(1, upper + 1, dtype=np.intp)
    return _validated_integer_values(
        values,
        name="component_selection.candidates",
        lower=1,
        upper=upper,
    )


def _validated_integer_values(
    values: CandidateValues | None,
    *,
    name: str,
    lower: int,
    upper: int,
) -> IntArray:
    if values is None:
        return np.arange(lower, upper + 1, dtype=np.intp)
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0 or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty one-dimensional integer sequence.")
    converted = np.asarray(array, dtype=np.intp)
    if np.unique(converted).size != converted.size:
        raise ValueError(f"{name} must not contain duplicate values.")
    if np.any(converted < lower) or np.any(converted > upper):
        raise ValueError(f"{name} values must lie in [{lower}, {upper}].")
    return np.sort(converted)


def _resolve_path_scorer(scoring: Scoring, estimator: Any) -> Scorer:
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
