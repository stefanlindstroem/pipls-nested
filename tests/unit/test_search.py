from __future__ import annotations

import pickle
import warnings
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from pipls import PiPLSRegression, PiPLSSearchCV, PredictorRankSupportWarning
from pipls.component_path import (
    ComponentPath,
    PredictorRankEvidence,
    PredictorRankProfile,
    Selection,
    SelectionRule,
)
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import BestScore, EPVRank, FixedComponents, FixedRank, MinimumCVMSE, RankSearch
from tests.native_validation import native_report


class _WarningTransformer(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Small step proving that path fits suppress only package support warnings."""

    def fit(self, X: object, y: object = None) -> _WarningTransformer:
        del X, y
        warnings.warn("unrelated path warning", RuntimeWarning, stacklevel=2)
        return self

    def transform(self, X: object) -> object:
        return X


class _RankTwoTransformer(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Return three columns whose numerical rank is at most two."""

    def fit(self, X: object, y: object = None) -> _RankTwoTransformer:
        del X, y
        return self

    def transform(self, X: object) -> np.ndarray:
        array = np.asarray(X, dtype=np.float64)
        return np.column_stack([array[:, 0], array[:, 1], array[:, 0] + array[:, 1]])


def _data(n_samples: int = 36) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260716)
    X = rng.normal(size=(n_samples, 8))
    B = rng.normal(size=(8, 3))
    Y = X @ B + 0.05 * rng.normal(size=(n_samples, 3))
    return X, Y


def _rank_two_data(n_samples: int = 30) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260723)
    latent = rng.normal(size=(n_samples, 2))
    X = np.column_stack(
        [
            latent[:, 0],
            latent[:, 1],
            latent[:, 0] + latent[:, 1],
            2.0 * latent[:, 0],
            np.ones(n_samples),
        ]
    )
    Y = np.column_stack(
        [
            latent[:, 0] + 0.05 * rng.normal(size=n_samples),
            latent[:, 1] + 0.05 * rng.normal(size=n_samples),
            latent.sum(axis=1) + 0.05 * rng.normal(size=n_samples),
        ]
    )
    return X, Y


def _selection_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 6))
    coefficients = np.zeros((6, 3))
    coefficients[:2, :] = rng.normal(size=(2, 3))
    Y = X @ coefficients + rng.normal(size=(24, 3))
    return X, Y


def _low_variance_response_data() -> tuple[np.ndarray, np.ndarray]:
    """Return data whose predictive direction enters late in the X-SVD path."""

    rng = np.random.default_rng(4)
    n_samples = 60
    n_features = 20
    feature_scales = np.geomspace(5.0, 0.2, n_features)
    X = rng.normal(size=(n_samples, n_features)) * feature_scales
    Y = 3.0 * X[:, [14]] + 0.01 * rng.normal(size=(n_samples, 1))
    return X, Y


def _search_with_component_path(path: ComponentPath) -> PiPLSSearchCV:
    """Return minimal fitted-state evidence for exact selection tests."""

    search = PiPLSSearchCV()
    search.cv_results_ = {
        "n_components": path.n_components,
        "predictor_rank": path.predictor_rank,
        "mean_test_score": path.mean_test_score,
    }
    search.component_path_ = path
    search._component_selection_ = MinimumCVMSE()
    return search


def test_default_search_covers_the_full_hard_feasible_domain() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(cv=3, n_jobs=1).fit(X, Y)

    assert isinstance(search.rank_selection_, RankSearch)
    assert search.max_predictor_rank_ == 8
    assert search.search_is_exhaustive_
    assert search.cv_results_["n_components"].size == 21
    np.testing.assert_array_equal(
        search.component_path_.n_components,
        np.array([1, 2, 3]),
    )
    np.testing.assert_array_equal(
        search.predictor_rank_profile(1).predictor_rank,
        np.arange(1, 9),
    )
    evaluated_pairs = set(
        zip(
            search.cv_results_["n_components"],
            search.cv_results_["predictor_rank"],
            strict=True,
        )
    )
    assert evaluated_pairs == {
        (h, r)
        for h in range(1, 4)
        for r in range(h, 9)
    }


def test_full_domain_reference_optimum_can_lie_above_epv_rank() -> None:
    X, Y = _low_variance_response_data()
    estimator = PiPLSRegression(
        n_components=1, predictor_rank=1, scale_x=False, scale_y=False,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", PredictorRankSupportWarning)
        search = PiPLSSearchCV(
            estimator=estimator,
            component_selection=FixedComponents(1),
            cv=5,
            n_jobs=1,
            rank_selection=RankSearch(),
        ).fit(X, Y)

    profile = search.predictor_rank_profile(1)
    evidence = profile.selection.predictor_rank_evidence

    assert search.max_predictor_rank_ == X.shape[1]
    np.testing.assert_array_equal(profile.predictor_rank, np.arange(1, X.shape[1] + 1))
    assert isinstance(evidence, PredictorRankEvidence)
    assert evidence.reference_predictor_rank == X.shape[1]
    assert profile.selection.predictor_rank == X.shape[1]
    assert evidence.reference_predictor_rank > int(np.ceil(X.shape[0] / 5.0))


def test_explicit_epv_uses_training_sizes_and_component_rank_floor() -> None:
    X, _ = _data()
    rng = np.random.default_rng(20260818)
    Y = X @ rng.normal(size=(X.shape[1], 6))
    search = PiPLSSearchCV(rank_selection=EPVRank(), cv=3, n_jobs=1).fit(X, Y)

    assert search.max_predictor_rank_ == X.shape[1]
    np.testing.assert_array_equal(search.component_path_.n_components, np.arange(1, 7))
    assert search.component_path_.predictor_rank.tolist() == [None] * 6
    np.testing.assert_array_equal(
        search.component_path_.split_predictor_ranks,
        np.repeat(np.maximum(np.arange(1, 7), 3)[:, None], 3, axis=1),
    )
    np.testing.assert_array_equal(
        search.cv_results_["refit_predictor_rank"], np.maximum(np.arange(1, 7), 4)
    )
    assert search.component_path_.predictor_rank_policy == "local"
    assert search.component_path_.predictor_rank_evidence is None
    assert search.fit_selected(X, Y).predictor_rank_ == max(4, search.selection_.n_components)
    with pytest.raises(ValueError, match="not an integer rank profile"):
        search.predictor_rank_profile(3)


def test_epv_c_one_is_rejected() -> None:
    X, Y = _data()
    with pytest.raises(ValueError, match="greater than 1"):
        PiPLSSearchCV(rank_selection=EPVRank(1), cv=3).fit(X, Y)


def test_low_epv_c_warns_once_and_reaches_hard_ceiling() -> None:
    X, Y = _data()
    with pytest.warns(PredictorRankSupportWarning, match="below 5") as caught:
        search = PiPLSSearchCV(rank_selection=EPVRank(1.1), cv=3, n_jobs=1).fit(X, Y)
    assert len(caught) == 1
    assert search.max_predictor_rank_ == X.shape[1]
    np.testing.assert_array_equal(
        search.component_path_.split_predictor_ranks, np.full((Y.shape[1], 3), X.shape[1])
    )
    assert search.search_is_exhaustive_


def test_epv_is_clipped_by_verified_fold_numerical_rank() -> None:
    X, Y = _rank_two_data()
    with pytest.warns(PredictorRankSupportWarning):
        search = PiPLSSearchCV(rank_selection=EPVRank(1.1), cv=3, n_jobs=1).fit(X, Y)
    assert search.max_predictor_rank_ == 2
    np.testing.assert_array_equal(search.component_path_.n_components, [1, 2])
    np.testing.assert_array_equal(search.component_path_.split_predictor_ranks, np.full((2, 3), 2))


def test_explicit_predictor_rank_sequence_defines_exact_exhaustive_domain() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([2, 4, 6]),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    np.testing.assert_array_equal(search.predictor_rank_profile(1).predictor_rank, [2, 4, 6])
    np.testing.assert_array_equal(search.predictor_rank_profile(2).predictor_rank, [2, 4, 6])
    np.testing.assert_array_equal(search.predictor_rank_profile(3).predictor_rank, [4, 6])
    assert search.search_is_exhaustive_


def test_adaptive_default_domain_reaches_the_hard_ceiling_without_exhausting_it() -> None:
    rng = np.random.default_rng(20260818)
    X = rng.normal(size=(80, 20))
    Y = rng.normal(size=(80, 1))

    def constant_scorer(
        estimator: object,
        X_validation: object,
        y_validation: object,
    ) -> float:
        del estimator, X_validation, y_validation
        return 1.0

    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=RankSearch(search_method="adaptive"),
        scoring=constant_scorer,
        cv=4,
        n_jobs=1,
    ).fit(X, Y)
    ranks = search.predictor_rank_profile(1).predictor_rank

    assert search.max_predictor_rank_ == X.shape[1]
    assert ranks[0] == 1
    assert ranks[-1] == X.shape[1]
    assert ranks.size < X.shape[1]
    assert not search.search_is_exhaustive_


def test_search_method_is_owned_by_rank_search() -> None:
    search = PiPLSSearchCV(rank_selection=RankSearch())
    assert search.rank_selection.search_method == "exhaustive"
    assert search.get_params()["rank_selection__search_method"] == "exhaustive"
    assert clone(search).rank_selection.search_method == "exhaustive"
    search.set_params(rank_selection__search_method="adaptive")
    assert search.rank_selection.search_method == "adaptive"
    assert pickle.loads(pickle.dumps(search)).rank_selection.search_method == "adaptive"


@pytest.mark.parametrize("rank_rule", [FixedRank(2), EPVRank(), RankSearch([2])])
def test_one_candidate_rank_policies_are_exhaustive(rank_rule) -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2]), rank_selection=rank_rule, cv=3, n_jobs=1
    ).fit(X, Y)
    assert search.search_is_exhaustive_


def test_path_caps_candidates_at_minimum_fold_numerical_rank() -> None:
    X, Y = _rank_two_data()
    search = PiPLSSearchCV(
        estimator=PiPLSRegression(
            n_components=1,
            predictor_rank=1,
        ),
        rank_selection=RankSearch(),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    assert search.max_predictor_rank_ == 2
    np.testing.assert_array_equal(
        search.component_path_.n_components,
        np.array([1, 2]),
    )
    assert np.max(search.cv_results_["predictor_rank"]) == 2
    assert set(
        zip(
            search.cv_results_["n_components"],
            search.cv_results_["predictor_rank"],
            strict=True,
        )
    ) == {(1, 1), (1, 2), (2, 2)}


def test_path_uses_the_minimum_numerical_rank_across_training_folds() -> None:
    X = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 2.0],
            [2.0, 2.0, 4.0],
            [3.0, 3.0, 6.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
        ]
    )
    Y = np.column_stack([X[:, 0] + X[:, 1], X[:, 0] - X[:, 1]])
    splits = (
        (np.arange(0, 4), np.arange(4, 8)),
        (np.arange(4, 8), np.arange(0, 4)),
    )

    search = PiPLSSearchCV(
        estimator=PiPLSRegression(
            n_components=1,
            predictor_rank=1,
            scale_x=False,
            scale_y=False,
        ),
        rank_selection=RankSearch(max_rank=3),
        cv=splits,
        n_jobs=1,
    ).fit(X, Y)

    assert search.max_predictor_rank_ == 1
    np.testing.assert_array_equal(search.cv_results_["predictor_rank"], np.array([1]))


def test_pipeline_rank_preflight_uses_fold_local_transformed_predictors() -> None:
    X, Y = _data(30)
    pipeline = Pipeline(
        [
            ("rank_two", _RankTwoTransformer()),
            (
                "regression",
                PiPLSRegression(
                    n_components=1,
                    predictor_rank=1,
                    scale_x=False,
                    scale_y=False,
                ),
            ),
        ]
    )

    search = PiPLSSearchCV(
        estimator=pipeline,
        rank_selection=RankSearch(max_rank=4),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    assert search.max_predictor_rank_ == 2
    assert np.max(search.cv_results_["predictor_rank"]) == 2


def test_explicit_rank_above_fold_numerical_limit_is_rejected_before_scoring() -> None:
    X, Y = _rank_two_data()
    score_calls = 0

    def counting_scorer(
        estimator: object,
        X_validation: object,
        y_validation: object,
    ) -> float:
        nonlocal score_calls
        del estimator, X_validation, y_validation
        score_calls += 1
        return 0.0

    message = r"rank_selection values must lie in \[1, 2\]"
    with pytest.raises(ValueError, match=message):
        PiPLSSearchCV(
            rank_selection=FixedRank(3),
            cv=3,
            scoring=counting_scorer,
            n_jobs=1,
        ).fit(X, Y)

    assert score_calls == 0


def test_no_positive_fold_numerical_rank_fails_transactionally() -> None:
    X, Y = _data(24)
    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(1),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    with pytest.raises(ValueError, match="No positive predictor rank is numerically feasible"):
        search.fit(np.ones_like(X), Y)

    for name in (
        "max_predictor_rank_",
        "cv_results_",
        "component_path_",
    ):
        assert not hasattr(search, name)


def test_all_component_sentinel_matches_explicit_complete_range() -> None:
    X, Y = _data()
    all_search = PiPLSSearchCV(
        rank_selection=RankSearch([1, 2, 3], max_rank=3),
        cv=3,
    ).fit(X, Y)
    explicit_search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([1, 2, 3], max_rank=3),
        cv=3,
    ).fit(X, Y)

    np.testing.assert_array_equal(
        all_search.component_path_.n_components,
        np.array([1, 2, 3]),
    )
    np.testing.assert_allclose(
        all_search.cv_results_["mean_test_score"],
        explicit_search.cv_results_["mean_test_score"],
    )


def test_default_scorer_name_resolves_to_the_public_callable() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(1),
        cv=3,
    ).fit(X, Y)

    assert search.scorer_ is neg_response_standardized_mse
    np.testing.assert_allclose(
        search.cv_results_["mean_test_score"],
        -search.cv_results_["mean_response_standardized_mse"],
    )


def test_post_fit_select_returns_immutable_stored_results_without_mutation() -> None:
    X, Y = _selection_data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=4,
        n_jobs=1,
    ).fit(X, Y)
    state_before = dict(search.__dict__)

    selected = search.select(n_components=np.int64(2))
    assert selected == search.predictor_rank_profile(2).selection
    assert selected.rule is None
    assert selected.reference_minimum is None

    best = search.select(component_selection=BestScore())
    best_row = search.select(n_components=best.n_components)
    assert best.rule == "best_score"
    assert best.reference_minimum is None
    assert best.n_components == best_row.n_components
    assert best.predictor_rank == best_row.predictor_rank
    assert best.mean_cv_mse == best_row.mean_cv_mse

    path = search.component_path_
    minimum_index = int(np.argmin(path.mean_cv_mse))
    minimum = search.select(component_selection=MinimumCVMSE())
    assert minimum.n_components == int(path.n_components[minimum_index])
    assert minimum.predictor_rank == int(path.predictor_rank[minimum_index])
    assert minimum.mean_cv_mse == path.mean_cv_mse[minimum_index]
    assert minimum.rule == "minimum_cv_mse"
    assert minimum.reference_minimum == search.select(
        n_components=minimum.reference_minimum.n_components
    )
    assert minimum.relative_tolerance == pytest.approx(
        np.sqrt(np.finfo(np.float64).eps)
    )
    assert np.isposinf(minimum.absolute_tolerance)
    assert minimum.cv_mse_threshold is not None

    with pytest.raises(FrozenInstanceError):
        selected.n_components = 99  # type: ignore[misc]

    assert search.__dict__.keys() == state_before.keys()
    for name, value in state_before.items():
        assert search.__dict__[name] is value


def test_post_fit_select_validates_selection_input_and_fitted_state() -> None:
    X, Y = _data()
    unfitted = PiPLSSearchCV()

    with pytest.raises(NotFittedError):
        unfitted.select(component_selection=BestScore())

    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2]),
        rank_selection=RankSearch([1, 2]),
        cv=3,
    ).fit(X, Y)
    assert search.select() == search.select(component_selection=MinimumCVMSE())
    with pytest.raises(ValueError):
        search.select(component_selection=BestScore(), n_components=1)
    with pytest.raises(ValueError):
        search.select(component_selection="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        search.select(n_components=3)
    with pytest.raises(ValueError):
        search.select(n_components=2.0)  # type: ignore[arg-type]


def test_select_component_count_returns_the_complete_exact_stored_row() -> None:
    path = ComponentPath(
        n_components=[1, 2, 4],
        predictor_rank=[3, 4, 5],
        predictor_rank_policy="cv",
        mean_test_score=[-0.8, -0.5, -0.45],
        mean_cv_mse=[0.8, 0.5, 0.45],
        std_cv_mse=[0.1, 0.08, 0.07],
        n_splits=5,
    )
    search = _search_with_component_path(path)

    selected = search.select(n_components=np.int64(2))

    assert selected == Selection(
        n_components=2,
        predictor_rank=4,
        predictor_rank_policy="cv",
        mean_test_score=-0.5,
        mean_cv_mse=0.5,
        std_cv_mse=0.08,
        n_splits=5,
    )
    assert type(selected.n_components) is int
    assert type(selected.predictor_rank) is int
    assert type(selected.mean_test_score) is float


def test_select_minimum_cv_mse_returns_first_exact_stored_tie() -> None:
    path = ComponentPath(
        n_components=[1, 2, 4],
        predictor_rank=[2, 4, 6],
        predictor_rank_policy="cv",
        mean_test_score=[-0.5, -0.4, -0.4],
        mean_cv_mse=[0.5, 0.4, 0.4],
        std_cv_mse=[0.1, 0.08, 0.07],
        n_splits=5,
    )
    search = _search_with_component_path(path)

    selected = search.select(component_selection=MinimumCVMSE())

    reference = path._selection_at_index(1)
    assert selected == Selection(
        n_components=2,
        predictor_rank=4,
        predictor_rank_policy="cv",
        mean_test_score=-0.4,
        mean_cv_mse=0.4,
        std_cv_mse=0.08,
        n_splits=5,
        rule="minimum_cv_mse",
        reference_minimum=reference,
        relative_tolerance=np.sqrt(np.finfo(np.float64).eps),
        absolute_tolerance=np.inf,
    )

    subset = search.select(component_selection=MinimumCVMSE([4, 1]))
    assert subset.n_components == 4
    assert subset.reference_minimum == path._selection_at_index(2)
    assert subset.component_candidates == (1, 4)
    assert search.select(component_selection=MinimumCVMSE([4, 1, 2])) == selected


def test_select_minimum_cv_mse_default_resolves_machine_tolerance() -> None:
    minimum = 0.4
    default = np.sqrt(np.finfo(np.float64).eps)
    path = ComponentPath(
        n_components=[1, 2, 3],
        predictor_rank=[2, 3, 4],
        predictor_rank_policy="cv",
        mean_test_score=[-(minimum * (1.0 + 0.5 * default)), -0.5, -minimum],
        mean_cv_mse=[minimum * (1.0 + 0.5 * default), 0.5, minimum],
        std_cv_mse=[0.1, 0.1, 0.1],
        n_splits=5,
    )
    search = _search_with_component_path(path)

    selected = search.select(component_selection=MinimumCVMSE())

    assert selected.n_components == 1
    assert selected.reference_minimum == path._selection_at_index(2)
    assert selected.relative_tolerance == pytest.approx(default)
    assert np.isposinf(selected.absolute_tolerance)
    assert selected.cv_mse_threshold == pytest.approx(minimum * (1.0 + default))


def test_select_minimum_cv_mse_zero_tolerances_select_exact_minimum() -> None:
    path = ComponentPath(
        n_components=[1, 2, 3],
        predictor_rank=[2, 3, 4],
        predictor_rank_policy="cv",
        mean_test_score=[-0.41, -0.40, -0.42],
        mean_cv_mse=[0.41, 0.40, 0.42],
        std_cv_mse=[0.1, 0.1, 0.1],
        n_splits=5,
    )
    search = _search_with_component_path(path)

    selected = search.select(
        component_selection=MinimumCVMSE(relative_tolerance=0.0, absolute_tolerance=0.0),
    )

    assert selected.n_components == 2
    assert selected.reference_minimum == path._selection_at_index(1)
    assert selected.cv_mse_threshold == pytest.approx(0.40)


def test_select_minimum_cv_mse_requires_both_tolerances() -> None:
    path = ComponentPath(
        n_components=[1, 2, 3],
        predictor_rank=[2, 3, 4],
        predictor_rank_policy="cv",
        mean_test_score=[-1.05, -1.02, -1.00],
        mean_cv_mse=[1.05, 1.02, 1.00],
        std_cv_mse=[0.1, 0.1, 0.1],
        n_splits=5,
    )
    search = _search_with_component_path(path)

    selected = search.select(
        component_selection=MinimumCVMSE(relative_tolerance=0.1, absolute_tolerance=0.02),
    )

    assert selected.n_components == 2
    assert selected.cv_mse_threshold == pytest.approx(1.02)
    assert selected.relative_tolerance == pytest.approx(0.10)
    assert selected.absolute_tolerance == pytest.approx(0.02)


def test_select_minimum_cv_mse_includes_exact_threshold_only() -> None:
    minimum = 0.4
    threshold = minimum * 1.10
    path = ComponentPath(
        n_components=[1, 2, 3],
        predictor_rank=[2, 3, 4],
        predictor_rank_policy="cv",
        mean_test_score=[-np.nextafter(threshold, np.inf), -threshold, -minimum],
        mean_cv_mse=[np.nextafter(threshold, np.inf), threshold, minimum],
        std_cv_mse=[0.1, 0.1, 0.1],
        n_splits=5,
    )
    search = _search_with_component_path(path)

    selected = search.select(
        component_selection=MinimumCVMSE(relative_tolerance=0.1),
    )

    assert selected.n_components == 2
    assert selected.cv_mse_threshold == pytest.approx(threshold)


def test_select_minimum_cv_mse_zero_minimum_disables_relative_allowance() -> None:
    path = ComponentPath(
        n_components=[1, 2],
        predictor_rank=[2, 3],
        predictor_rank_policy="cv",
        mean_test_score=[-1e-12, 0.0],
        mean_cv_mse=[1e-12, 0.0],
        std_cv_mse=[0.0, 0.0],
        n_splits=5,
    )
    search = _search_with_component_path(path)

    selected = search.select(
        component_selection=MinimumCVMSE(relative_tolerance=1.0, absolute_tolerance=1.0),
    )

    assert selected.n_components == 2
    assert selected.cv_mse_threshold == 0.0


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("relative_tolerance", -0.1, "finite nonnegative"),
        ("relative_tolerance", np.inf, "finite nonnegative"),
        ("relative_tolerance", np.nan, "finite nonnegative"),
        ("relative_tolerance", True, "finite nonnegative"),
        ("absolute_tolerance", -0.1, "nonnegative real"),
        ("absolute_tolerance", np.nan, "nonnegative real"),
        ("absolute_tolerance", -np.inf, "nonnegative real"),
        ("absolute_tolerance", False, "nonnegative real"),
    ],
)
def test_select_minimum_cv_mse_rejects_invalid_tolerances(
    name: str,
    value: object,
    message: str,
) -> None:
    path = ComponentPath(
        n_components=[1],
        predictor_rank=[1],
        predictor_rank_policy="fixed",
        mean_test_score=[-0.4],
        mean_cv_mse=[0.4],
        std_cv_mse=[0.1],
        n_splits=5,
    )
    search = _search_with_component_path(path)
    kwargs = {name: value}

    with pytest.raises(ValueError, match=message):
        search.select(component_selection=MinimumCVMSE(**kwargs))  # type: ignore[arg-type]


def test_manual_selection_rejects_removed_tolerance_arguments() -> None:
    search = PiPLSSearchCV()
    with pytest.raises(TypeError):
        search.select(n_components=1, relative_tolerance=0.1)


def test_minimum_cv_mse_selection_supports_one_validation_split() -> None:
    search = _search_with_component_path(
        ComponentPath(
            n_components=[1, 2],
            predictor_rank=[2, 3],
            predictor_rank_policy="cv",
            mean_test_score=[-0.4, -0.5],
            mean_cv_mse=[0.4, 0.5],
            std_cv_mse=[0.0, 0.1],
            n_splits=1,
        )
    )

    selected = search.select(component_selection=MinimumCVMSE())

    assert selected.n_components == 1
    assert selected.std_cv_mse == 0.0


def test_least_squares_template_propagates_through_search_and_refit() -> None:
    X, Y = _data(18)
    splits = [
        (np.arange(0, 12), np.arange(12, 18)),
        (np.arange(6, 18), np.arange(0, 6)),
    ]
    template = PiPLSRegression(
        n_components=2,
        predictor_rank=3,
        response_subspace="least_squares",
    )
    search = PiPLSSearchCV(
        estimator=template,
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(2),
        cv=splits,
        n_jobs=1,
    ).fit(X, Y)

    for split_index, (train, validation) in enumerate(splits):
        manual = clone(template).set_params(
            n_components=1,
            predictor_rank=2,
        ).fit(X[train], Y[train])
        prediction = manual.predict(X[validation])
        response_scale = np.std(Y[train], axis=0, ddof=1)
        expected_mse = np.mean(
            ((Y[validation] - prediction) / response_scale[None, :]) ** 2
        )
        assert search.cv_results_[
            f"split{split_index}_response_standardized_mse"
        ][0] == pytest.approx(expected_mse)

    selection = search.select(n_components=1)
    model = search.fit_selected(X, Y, selection=selection)
    independent = clone(template).set_params(
        n_components=selection.n_components,
        predictor_rank=selection.predictor_rank,
    ).fit(X, Y)

    assert template.response_subspace == "least_squares"
    assert template.n_components == 2
    assert template.predictor_rank == 3
    assert not hasattr(template, "coef_")
    assert isinstance(model, PiPLSRegression)
    assert model.response_subspace == "least_squares"
    assert clone(model).response_subspace == "least_squares"
    np.testing.assert_allclose(model.coef_, independent.coef_)
    np.testing.assert_allclose(model.intercept_, independent.intercept_)
    np.testing.assert_allclose(model.predict(X), independent.predict(X))


def test_least_squares_template_propagates_through_oof_reporting() -> None:
    X, Y = _data(18)
    splits = [
        (np.arange(0, 12), np.arange(12, 18)),
        (np.arange(6, 18), np.arange(0, 6)),
    ]
    template = PiPLSRegression(
        n_components=1,
        predictor_rank=2,
        response_subspace="least_squares",
    )
    search = PiPLSSearchCV(
        estimator=template,
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(2),
        cv=splits,
        n_jobs=1,
    ).fit(X, Y)
    selection = search.select(n_components=1)
    report = native_report(
        search.fit_selected(X, Y, selection=selection),
        X, Y, cv=search.cv_splits_, n_jobs=search.n_jobs,
    )

    expected_sum = np.zeros_like(Y, dtype=np.float64)
    expected_counts = np.zeros(X.shape[0], dtype=np.intp)
    for train, validation in splits:
        manual = clone(template).fit(X[train], Y[train])
        expected_sum[validation] += manual.predict(X[validation])
        expected_counts[validation] += 1
    expected = np.full_like(Y, np.nan, dtype=np.float64)
    covered = expected_counts > 0
    expected[covered] = expected_sum[covered] / expected_counts[covered, None]

    np.testing.assert_array_equal(report.oof_prediction_counts, expected_counts)
    np.testing.assert_allclose(report.oof_predictions, expected, equal_nan=True)
    assert template.response_subspace == "least_squares"
    assert not hasattr(template, "coef_")


def test_least_squares_pipeline_template_propagates_through_search_and_refit() -> None:
    X, Y = _data(18)
    splits = [
        (np.arange(0, 12), np.arange(12, 18)),
        (np.arange(6, 18), np.arange(0, 6)),
    ]
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "regression",
                PiPLSRegression(
                    n_components=2,
                    predictor_rank=3,
                    response_subspace="least_squares",
                    scale_x=False,
                    scale_y=False,
                ),
            ),
        ]
    )
    search = PiPLSSearchCV(
        estimator=pipeline,
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(2),
        cv=splits,
        n_jobs=1,
    ).fit(X, Y)

    manual = clone(pipeline).set_params(
        regression__n_components=1,
        regression__predictor_rank=2,
    ).fit(X[:12], Y[:12])
    prediction = manual.predict(X[12:18])
    response_scale = np.std(Y[:12], axis=0, ddof=1)
    expected_mse = np.mean(
        ((Y[12:18] - prediction) / response_scale[None, :]) ** 2
    )
    assert search.cv_results_[
        "split0_response_standardized_mse"
    ][0] == pytest.approx(expected_mse)

    selection = search.select(n_components=1)
    model = search.fit_selected(X, Y, selection=selection)
    independent = clone(pipeline).set_params(
        regression__n_components=selection.n_components,
        regression__predictor_rank=selection.predictor_rank,
    ).fit(X, Y)

    assert isinstance(model, Pipeline)
    assert model is not pipeline
    assert pipeline.named_steps["regression"].response_subspace == "least_squares"
    assert not hasattr(pipeline.named_steps["regression"], "coef_")
    assert model.named_steps["regression"].response_subspace == "least_squares"
    np.testing.assert_allclose(model.predict(X), independent.predict(X))


def test_post_fit_refit_returns_fitted_direct_model_for_best_score() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2]),
        rank_selection=RankSearch([1, 2, 3]),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    model = search.fit_selected(X, Y, selection=search.select(component_selection=BestScore()))

    assert isinstance(model, PiPLSRegression)
    assert model.response_subspace == "cross_covariance"
    assert model.n_components == model.selection_.n_components
    assert model.predictor_rank_ == model.selection_.predictor_rank
    assert hasattr(model, "coef_")
    assert model.predict(X).shape == Y.shape
    assert model.selection_ == search.select(component_selection=BestScore())


def test_post_fit_refit_supports_manual_component_selection() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=4,
        n_jobs=1,
    ).fit(X, Y)
    expected = search.select(n_components=2)

    model = search.fit_selected(X, Y, selection=search.select(n_components=2))

    assert isinstance(model, PiPLSRegression)
    assert model.n_components == expected.n_components
    assert model.predictor_rank_ == expected.predictor_rank
    assert model.selection_ == expected
    assert model.selection_.rule is None


def test_post_fit_refit_supports_component_path_rules() -> None:
    X, Y = _selection_data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=4,
        n_jobs=1,
    ).fit(X, Y)

    expected_by_rule = {
        rule: search.select(
            component_selection=BestScore() if rule == "best_score" else MinimumCVMSE()
        )
        for rule in ("best_score", "minimum_cv_mse")
    }
    for rule, expected in expected_by_rule.items():
        model = search.fit_selected(X, Y, selection=expected)
        assert isinstance(model, PiPLSRegression)
        assert model.n_components == expected.n_components
        assert model.predictor_rank_ == expected.predictor_rank
        assert model.selection_ == expected
        assert model.selection_.rule == rule


@pytest.mark.parametrize(
    ("rule", "n_components", "relative_tolerance", "absolute_tolerance"),
    [
        pytest.param(None, 2, None, np.inf, id="manual"),
        pytest.param("best_score", None, None, np.inf, id="best-score"),
        pytest.param(
            "minimum_cv_mse",
            None,
            0.10,
            0.05,
            id="minimum-cv-mse",
        ),
    ],
)
def test_post_fit_refit_accepts_one_existing_selection(
    rule: SelectionRule | None,
    n_components: int | None,
    relative_tolerance: float | None,
    absolute_tolerance: float,
) -> None:
    X, Y = _selection_data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=4,
        n_jobs=1,
    ).fit(X, Y)
    selection = search.select(
        n_components=n_components,
        component_selection=(
            None if rule is None else BestScore() if rule == "best_score" else
            MinimumCVMSE(relative_tolerance=relative_tolerance,
                         absolute_tolerance=absolute_tolerance)
        ),
    )

    model = search.fit_selected(X, Y, selection=selection)

    assert isinstance(model, PiPLSRegression)
    assert model.n_components == selection.n_components
    assert model.predictor_rank_ == selection.predictor_rank
    assert model.selection_ is selection


def test_best_score_and_minimum_cv_mse_rules_can_select_different_models() -> None:
    X, Y = _data()
    search_kwargs = {
        "component_selection": MinimumCVMSE([1, 2, 3]),
        "rank_selection": FixedRank(3),
        "cv": 3,
        "n_jobs": 1,
    }
    baseline = PiPLSSearchCV(**search_kwargs).fit(X, Y)
    minimum_components = baseline.select(component_selection=MinimumCVMSE()).n_components
    favored_components = 3 if minimum_components != 3 else 1

    def component_scorer(
        estimator: object,
        X_validation: object,
        y_validation: object,
    ) -> float:
        del X_validation, y_validation
        return float(
            estimator.n_components == favored_components
        )

    search = PiPLSSearchCV(
        **search_kwargs,
        scoring=component_scorer,
    ).fit(X, Y)
    best_selected = search.select(component_selection=BestScore())
    minimum_selected = search.select(component_selection=MinimumCVMSE())
    best_model = search.fit_selected(X, Y, selection=best_selected)
    minimum_model = search.fit_selected(
        X,
        Y,
        selection=search.select(component_selection=MinimumCVMSE()),
    )

    assert best_model.selection_ is best_selected
    assert best_selected.n_components == favored_components
    assert minimum_selected.n_components == minimum_components
    assert best_model.n_components == best_selected.n_components
    assert minimum_model.n_components == minimum_selected.n_components
    assert best_model.n_components != minimum_model.n_components


def test_refit_and_oof_report_share_selection_without_mutating_search() -> None:
    X, Y = _selection_data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=4,
        n_jobs=1,
    ).fit(X, Y)
    before = pickle.dumps(search)
    selection = search.select(
        component_selection=MinimumCVMSE(relative_tolerance=0.1, absolute_tolerance=0.05),
    )

    model = search.fit_selected(X, Y, selection=selection)
    report = native_report(
        model,
        X, Y, cv=search.cv_splits_, n_jobs=search.n_jobs,
    )

    assert model.selection_ is selection
    assert all(f.selection is None for f in report.fold_results)
    assert model.n_components == selection.n_components
    assert model.predictor_rank_ == selection.predictor_rank
    assert selection.reference_minimum is not None
    assert selection.relative_tolerance == pytest.approx(0.10)
    assert selection.absolute_tolerance == pytest.approx(0.05)
    assert selection.cv_mse_threshold is not None
    assert pickle.dumps(search) == before


def test_selection_driven_refit_matches_rule_driven_model() -> None:
    X, Y = _selection_data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=4,
        n_jobs=1,
    ).fit(X, Y)
    selection = search.select(
        component_selection=MinimumCVMSE(relative_tolerance=0.1, absolute_tolerance=0.05),
    )

    selected_model = search.fit_selected(X, Y, selection=selection)
    resolved_model = search.fit_selected(
        X,
        Y,
        selection=search.select(
            component_selection=MinimumCVMSE(relative_tolerance=0.1, absolute_tolerance=0.05)
        ),
    )

    assert selected_model.selection_ is selection
    assert resolved_model.selection_ == selection
    np.testing.assert_allclose(selected_model.coef_, resolved_model.coef_)
    np.testing.assert_allclose(
        selected_model.predict(X),
        resolved_model.predict(X),
    )


def test_fit_selected_rejects_changed_tolerance_provenance() -> None:
    X, Y = _selection_data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=4,
        n_jobs=1,
    ).fit(X, Y)
    selected = search.select(
        component_selection=MinimumCVMSE(relative_tolerance=0.1),
    )
    false_reference = Selection(
        n_components=selected.n_components,
        predictor_rank=selected.predictor_rank,
        predictor_rank_policy=selected.predictor_rank_policy,
        mean_test_score=selected.mean_test_score,
        mean_cv_mse=selected.mean_cv_mse,
        std_cv_mse=selected.std_cv_mse,
        n_splits=selected.n_splits,
        search_fit_id=selected.search_fit_id,
    )
    incompatible = Selection(
        n_components=selected.n_components,
        predictor_rank=selected.predictor_rank,
        predictor_rank_policy=selected.predictor_rank_policy,
        mean_test_score=selected.mean_test_score,
        mean_cv_mse=selected.mean_cv_mse,
        std_cv_mse=selected.std_cv_mse,
        n_splits=selected.n_splits,
        search_fit_id=selected.search_fit_id,
        rule="minimum_cv_mse",
        reference_minimum=false_reference,
        relative_tolerance=0.10,
        absolute_tolerance=np.inf,
    )

    with pytest.raises(ValueError, match="not compatible"):
        search.fit_selected(X, Y, selection=incompatible)


def test_post_fit_refit_accepts_only_selection() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(cv=3).fit(X, Y)
    assert search.fit_selected(X, Y).selection_ == search.selection_
    with pytest.raises(TypeError):
        search.fit_selected(X, Y, n_components=1)
    with pytest.raises(TypeError):
        search.fit_selected(X, Y, selection=object())


def test_post_fit_refit_requires_a_fitted_search() -> None:
    X, Y = _data()
    search = PiPLSSearchCV()
    selection = Selection(
        n_components=1,
        predictor_rank=1,
        predictor_rank_policy="fixed",
        mean_test_score=-1.0,
        mean_cv_mse=1.0,
        std_cv_mse=0.1,
        n_splits=3,
    )

    with pytest.raises(NotFittedError):
        search.fit_selected(X, Y)
    with pytest.raises(NotFittedError):
        search.fit_selected(X, Y, selection=selection)


def test_refitted_model_selection_is_pickle_stable_and_not_cloned() -> None:
    X, Y = _selection_data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=4,
        n_jobs=1,
    ).fit(X, Y)

    selection = search.select(
        component_selection=MinimumCVMSE(relative_tolerance=0.1),
    )
    model = search.fit_selected(X, Y, selection=selection)
    restored = pickle.loads(pickle.dumps(model))
    cloned = clone(model)

    assert model.selection_ is selection
    assert restored.selection_ == selection
    assert restored.selection_.reference_minimum == search.select(
        component_selection=MinimumCVMSE(),
    ).reference_minimum
    assert not hasattr(cloned, "selection_")


def test_refit_attaches_selection_only_after_successful_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(1),
        cv=3,
    ).fit(X, Y)

    def fail_fit(estimator: object, X_fit: object, y_fit: object, **kwargs: object) -> None:
        del X_fit, y_fit
        assert not hasattr(estimator, "selection_")
        raise RuntimeError("intentional refit failure")

    monkeypatch.setattr("pipls.search._fit_estimator", fail_fit)
    selection = search.select(n_components=1)

    with pytest.raises(RuntimeError, match="intentional refit failure"):
        search.fit_selected(X, Y, selection=selection)


def test_failed_post_fit_refit_leaves_search_state_unchanged() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(1),
        cv=3,
    ).fit(X, Y)
    selection = search.select(n_components=1)
    before = pickle.dumps(search)

    with pytest.raises(ValueError):
        search.fit_selected(X[:-1], Y, selection=selection)

    assert pickle.dumps(search) == before


def test_pipeline_is_cloned_inside_each_fold_and_prefix_is_inferred() -> None:
    X, Y = _data(18)
    splits = [
        (np.arange(0, 12), np.arange(12, 18)),
        (np.arange(6, 18), np.arange(0, 6)),
    ]
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "regression",
                PiPLSRegression(
                    n_components=1,
                    predictor_rank=1,
                    scale_x=False,
                    scale_y=False,
                ),
            ),
        ]
    )
    search = PiPLSSearchCV(
        estimator=pipeline,
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(1),
        cv=splits,
        n_jobs=1,
    ).fit(X, Y)

    manual = pipeline.fit(X[:12], Y[:12])
    prediction = manual.predict(X[12:18])
    response_scale = np.std(Y[:12], axis=0, ddof=1)
    expected = np.mean(((Y[12:18] - prediction) / response_scale[None, :]) ** 2)

    assert search.cv_results_["split0_response_standardized_mse"][0] == pytest.approx(expected)
    model = search.fit_selected(X, Y, selection=search.select(component_selection=BestScore()))
    assert isinstance(model, Pipeline)
    assert model is not pipeline


def test_adaptive_path_skips_candidates_with_constant_scorer() -> None:
    rng = np.random.default_rng(20260717)
    X = rng.normal(size=(80, 20))
    Y = X @ rng.normal(size=(20, 3)) + 0.05 * rng.normal(size=(80, 3))

    def constant_scorer(estimator: object, X_validation: object, y_validation: object) -> float:
        del estimator, X_validation, y_validation
        return 1.0

    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=RankSearch(list(range(1, 13)), max_rank=12, search_method="adaptive"),
        cv=4,
        scoring=constant_scorer,
        n_jobs=1,
    ).fit(X, Y)

    best = search.select(component_selection=BestScore())
    assert best.n_components == 1
    assert best.predictor_rank == 1
    assert search.cv_results_["predictor_rank"].size < 12
    assert not search.search_is_exhaustive_

    profile = search.predictor_rank_profile(1)
    np.testing.assert_array_equal(
        profile.predictor_rank,
        np.sort(search.cv_results_["predictor_rank"]),
    )
    assert profile.predictor_rank.size == search.cv_results_["predictor_rank"].size
    assert profile.selection.predictor_rank == 1


def test_rank_test_score_one_matches_the_best_score_tolerance_group() -> None:
    X, Y = _data()
    score_by_rank = {
        1: 1.0,
        2: 1.0 - 0.75e-12,
        3: 1.0 - 1.50e-12,
    }

    def chained_scores(
        estimator: object,
        X_validation: object,
        y_validation: object,
    ) -> float:
        del X_validation, y_validation
        predictor_rank = int(estimator.predictor_rank_)
        return score_by_rank[predictor_rank]

    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=RankSearch([1, 2, 3], max_rank=3),
        scoring=chained_scores,
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    np.testing.assert_array_equal(
        search.cv_results_["predictor_rank"],
        np.array([1, 2, 3]),
    )
    np.testing.assert_array_equal(
        search.cv_results_["rank_test_score"],
        np.array([1, 1, 3]),
    )
    best = search.select(component_selection=BestScore())
    assert best.predictor_rank == 1
    assert best.mean_test_score == pytest.approx(1.0)


def test_global_tie_breaking_prefers_lower_components_then_rank() -> None:
    X, Y = _data()

    def constant_scorer(estimator: object, X_validation: object, y_validation: object) -> float:
        del estimator, X_validation, y_validation
        return 1.0

    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2]),
        rank_selection=RankSearch([1, 2, 3]),
        scoring=constant_scorer,
        cv=3,
    ).fit(X, Y)

    best = search.select(component_selection=BestScore())
    assert best.n_components == 1
    assert best.predictor_rank == 1
    assert search.select(component_selection=BestScore([2, 1])) == best
    subset = search.select(component_selection=BestScore([2]))
    assert (subset.n_components, subset.predictor_rank) == (2, 2)
    assert subset.component_candidates == (2,)
    np.testing.assert_array_equal(search.component_path_.predictor_rank, np.array([1, 2]))
    np.testing.assert_allclose(search.component_path_.mean_test_score, np.array([1.0, 1.0]))
    assert not np.allclose(
        search.component_path_.mean_cv_mse,
        -search.component_path_.mean_test_score,
    )

    profile = search.predictor_rank_profile(2)
    assert profile.selection.predictor_rank == 2
    assert np.all(profile.mean_test_score == 1.0)
    assert not np.allclose(profile.mean_cv_mse, -profile.mean_test_score)


def test_explicit_max_predictor_rank_restricts_the_full_domain() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=RankSearch(max_rank=3),
        cv=3,
    ).fit(X, Y)

    assert search.max_predictor_rank_ == 3
    np.testing.assert_array_equal(
        search.predictor_rank_profile(1).predictor_rank,
        np.array([1, 2, 3]),
    )


def test_low_samples_per_predictor_rank_warns_for_epv() -> None:
    X, Y = _data()
    with pytest.warns(PredictorRankSupportWarning, match="statistical support"):
        PiPLSSearchCV(
            component_selection=FixedComponents(1),
            rank_selection=EPVRank(samples_per_rank=4),
            cv=3,
        ).fit(X, Y)


def test_epv_coefficient_is_not_a_search_or_rank_search_parameter() -> None:
    with pytest.raises(TypeError, match="samples_per_predictor_rank"):
        PiPLSSearchCV(samples_per_predictor_rank=5)
    with pytest.raises(TypeError, match="samples_per_rank"):
        RankSearch(samples_per_rank=5)


def test_oof_generation_does_not_rescore_the_selected_candidate() -> None:
    X, Y = _data(18)
    calls = 0

    def counting_scorer(
        estimator: object,
        X_validation: object,
        y_validation: object,
    ) -> float:
        nonlocal calls
        del estimator, X_validation, y_validation
        calls += 1
        return 0.0

    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(1),
        cv=3,
        scoring=counting_scorer,
        n_jobs=1,
    ).fit(X, Y)
    selection = search.select(n_components=1)
    native_report(
        search.fit_selected(X, Y, selection=selection),
        X, Y, cv=search.cv_splits_, n_jobs=search.n_jobs,
    )

    assert calls == 3


def test_path_suppresses_support_warning_but_native_cv_preserves_it() -> None:
    X, Y = _data(12)

    with warnings.catch_warnings():
        warnings.simplefilter("error", PredictorRankSupportWarning)
        search = PiPLSSearchCV(
            component_selection=FixedComponents(1),
            rank_selection=FixedRank(4),
            cv=3,
            n_jobs=1,
        ).fit(X, Y)
        model = search.fit_selected(
            X,
            Y,
            selection=search.select(component_selection=BestScore()),
        )
    with pytest.warns(PredictorRankSupportWarning):
        report = native_report(
            model,
            X, Y, cv=search.cv_splits_, n_jobs=search.n_jobs,
        )

    assert model.selection_.predictor_rank == 4
    assert isinstance(model, PiPLSRegression)
    assert model.predictor_rank_ == 4
    np.testing.assert_array_equal(report.oof_prediction_counts, np.ones(X.shape[0]))


def test_path_does_not_suppress_unrelated_estimator_warnings() -> None:
    X, Y = _data(18)
    pipeline = Pipeline(
        [
            ("warning", _WarningTransformer()),
            ("regression", PiPLSRegression(n_components=1, predictor_rank=1)),
        ]
    )

    with pytest.warns(RuntimeWarning, match="unrelated path warning"):
        search = PiPLSSearchCV(
            estimator=pipeline,
            component_selection=FixedComponents(1),
            rank_selection=FixedRank(1),
            cv=2,
            n_jobs=1,
        ).fit(X, Y)
    selection = search.select(n_components=1)
    with pytest.warns(RuntimeWarning, match="unrelated path warning"):
        native_report(
            search.fit_selected(X, Y, selection=selection),
            X, Y, cv=search.cv_splits_, n_jobs=search.n_jobs,
        )
    with pytest.warns(RuntimeWarning, match="unrelated path warning"):
        search.fit_selected(X, Y, selection=search.select(n_components=1))


def test_path_clones_the_fixed_estimator_template_without_mutating_it() -> None:
    X, Y = _data()
    template = PiPLSRegression(n_components=2, predictor_rank=2)

    search = PiPLSSearchCV(
        estimator=template,
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(3),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)
    model = search.fit_selected(X, Y, selection=search.select(n_components=1))

    assert template.n_components == 2
    assert template.predictor_rank == 2
    assert not hasattr(template, "coef_")
    assert model.n_components == 1
    assert model.predictor_rank_ == 3


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rank_selection": RankSearch(search_method="unsupported")}, "search_method"),
        ({"rank_selection": RankSearch(max_rank=0)}, "max_rank"),
        ({"rank_selection": RankSearch(max_rank="unsupported")}, "max_rank"),
        ({"rank_selection": EPVRank(0.0)}, "positive finite"),
        ({"rank_selection": EPVRank(np.inf)}, "positive finite"),
        ({"rank_selection": EPVRank(True)}, "positive finite"),
        ({"component_selection": MinimumCVMSE([])}, "must not be empty"),
        ({"component_selection": MinimumCVMSE(None)}, 'must be "all"'),
        ({"component_selection": MinimumCVMSE("everything")}, 'must be "all"'),
        ({"scoring": "not_a_scorer"}, "Unknown scoring"),
        ({"rank_selection": RankSearch([1.0])}, "positive integer"),
        ({"rank_selection": "unsupported"}, "rank_selection"),
        ({"component_selection": "unsupported"}, "component_selection"),
        ({"n_jobs": 0}, "must not be zero"),
    ],
)
def test_invalid_public_controls_are_rejected(kwargs: dict, message: str) -> None:
    X, Y = _data()
    with pytest.raises(ValueError, match=message):
        PiPLSSearchCV(**kwargs).fit(X, Y)


def test_component_path_exposes_conditional_scores_and_cv_mse_summaries() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    path = search.component_path_
    assert isinstance(path, ComponentPath)
    np.testing.assert_array_equal(path.n_components, np.array([1, 2]))
    assert path.n_splits == 3
    assert path.predictor_rank_policy == "cv"
    assert path.predictor_rank_evidence is not None
    assert len(path.predictor_rank_evidence) == path.n_components.size

    for row_index, h in enumerate((1, 2)):
        rank = int(path.predictor_rank[row_index])
        result_index = np.flatnonzero(
            (search.cv_results_["n_components"] == h)
            & (search.cv_results_["predictor_rank"] == rank)
        )
        assert result_index.size == 1
        index = int(result_index[0])
        assert path.mean_test_score[row_index] == pytest.approx(
            search.cv_results_["mean_test_score"][index]
        )
        assert path.mean_cv_mse[row_index] == pytest.approx(
            search.cv_results_["mean_response_standardized_mse"][index]
        )
        assert path.std_cv_mse[row_index] == pytest.approx(
            search.cv_results_["std_response_standardized_mse"][index]
        )

    selected = search.select(component_selection=BestScore())
    best_index = np.flatnonzero(
        (search.cv_results_["n_components"] == selected.n_components)
        & (search.cv_results_["predictor_rank"] == selected.predictor_rank)
    )
    assert best_index.size == 1
    assert selected.mean_test_score == pytest.approx(
        search.cv_results_["mean_test_score"][int(best_index[0])]
    )

    restored = pickle.loads(pickle.dumps(search))
    np.testing.assert_array_equal(restored.component_path_.n_components, path.n_components)
    assert not restored.component_path_.n_components.flags.writeable


@pytest.mark.parametrize(
    ("cv", "expected_n_splits"),
    [
        pytest.param(
            RepeatedKFold(n_splits=3, n_repeats=2, random_state=0),
            6,
            id="repeated-k-fold",
        ),
        pytest.param(
            [(np.arange(6, 18), np.arange(0, 6))],
            1,
            id="one-split",
        ),
        pytest.param(
            [
                (np.arange(3, 18), np.arange(0, 3)),
                (np.concatenate((np.arange(0, 3), np.arange(8, 18))), np.arange(3, 8)),
                (np.arange(0, 8), np.arange(8, 18)),
            ],
            3,
            id="unequal-validation-lengths",
        ),
    ],
)
def test_cv_mse_summaries_use_equal_weight_for_every_materialized_split(
    cv: object,
    expected_n_splits: int,
) -> None:
    X, Y = _data(n_samples=18)
    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(1),
        cv=cv,
        n_jobs=1,
    ).fit(X, Y)

    split_mse = np.array(
        [
            search.cv_results_[f"split{split_index}_response_standardized_mse"][0]
            for split_index in range(expected_n_splits)
        ],
        dtype=np.float64,
    )
    path = search.component_path_

    assert search.n_splits_ == expected_n_splits
    assert path.n_splits == expected_n_splits
    assert path.mean_cv_mse[0] == pytest.approx(np.mean(split_mse))
    assert path.std_cv_mse[0] == pytest.approx(np.std(split_mse, ddof=0))
    assert search.cv_results_["mean_response_standardized_mse"][0] == pytest.approx(
        np.mean(split_mse)
    )
    assert search.cv_results_["std_response_standardized_mse"][0] == pytest.approx(
        np.std(split_mse, ddof=0)
    )

    if expected_n_splits == 1:
        assert path.std_cv_mse[0] == 0.0


def test_predictor_rank_profile_is_sorted_and_consistent_with_cv_results() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    profile = search.predictor_rank_profile(2)

    assert isinstance(profile, PredictorRankProfile)
    assert profile.n_components == 2
    assert profile.n_splits == 3
    np.testing.assert_array_equal(profile.predictor_rank, np.array([2, 3, 4]))
    assert all(
        not array.flags.writeable
        for array in (
            profile.predictor_rank,
            profile.mean_test_score,
            profile.mean_cv_mse,
            profile.std_cv_mse,
        )
    )
    rows = np.flatnonzero(search.cv_results_["n_components"] == 2)
    order = np.argsort(search.cv_results_["predictor_rank"][rows])
    indices = rows[order]
    np.testing.assert_allclose(
        profile.mean_test_score,
        search.cv_results_["mean_test_score"][indices],
    )
    np.testing.assert_allclose(
        profile.mean_cv_mse,
        search.cv_results_["mean_response_standardized_mse"][indices],
    )
    np.testing.assert_allclose(
        profile.std_cv_mse,
        search.cv_results_["std_response_standardized_mse"][indices],
    )
    assert profile.selection == search.select(n_components=2)


def test_predictor_rank_profile_requires_fitted_evaluated_component_count() -> None:
    search = PiPLSSearchCV()

    with pytest.raises(NotFittedError):
        search.predictor_rank_profile(1)

    X, Y = _data()
    search.set_params(
        component_selection=MinimumCVMSE([1, 2]), rank_selection=RankSearch(), cv=3
    ).fit(X, Y)
    with pytest.raises(ValueError, match="was not evaluated"):
        search.predictor_rank_profile(3)
    with pytest.raises(ValueError, match="must be an integer"):
        search.predictor_rank_profile(2.0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("rank_rule", "expected_policy"),
    [(RankSearch(), "cv"), (FixedRank(3), "fixed"), (EPVRank(), "local"),
     (RankSearch([2, 3, 4]), "cv"), (RankSearch([3]), "cv")],
)
def test_component_path_records_predictor_rank_policy(rank_rule, expected_policy: str) -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2]), rank_selection=rank_rule, cv=3, n_jobs=1
    ).fit(X, Y)
    assert search.component_path_.predictor_rank_policy == expected_policy
    if expected_policy == "cv":
        assert search.component_path_.predictor_rank_evidence is not None
    else:
        assert search.component_path_.predictor_rank_evidence is None
    if expected_policy == "local":
        assert search.component_path_.predictor_rank.tolist() == [None, None]
        np.testing.assert_array_equal(
            search.component_path_.split_predictor_ranks, np.full((2, 3), 3)
        )
        with pytest.raises(ValueError, match="not an integer rank profile"):
            search.predictor_rank_profile(2)
    else:
        profile = search.predictor_rank_profile(2)
        assert profile.selection.predictor_rank == search.select(n_components=2).predictor_rank
        if expected_policy == "fixed":
            np.testing.assert_array_equal(search.component_path_.predictor_rank, [3, 3])
            assert profile.predictor_rank.size == 1


def test_fixed_predictor_rank_must_support_every_component_count() -> None:
    X, Y = _data()

    with pytest.raises(
        ValueError, match=r"component_selection.candidates values must lie in \[1, 2\]"
    ):
        PiPLSSearchCV(
            component_selection=MinimumCVMSE([1, 2, 3]),
            rank_selection=FixedRank(2),
            cv=3,
        ).fit(X, Y)


def test_oof_report_uses_existing_model_selection() -> None:
    X, Y = _selection_data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2, 3]),
        rank_selection=RankSearch([1, 2, 3, 4]),
        cv=4,
        n_jobs=1,
    ).fit(X, Y)
    model = search.fit_selected(
        X,
        Y,
        selection=search.select(component_selection=MinimumCVMSE(relative_tolerance=0.1)),
    )

    before = pickle.dumps(search)
    report = native_report(
        model,
        X, Y, cv=search.cv_splits_, n_jobs=search.n_jobs,
    )

    assert all(f.selection is None for f in report.fold_results)
    assert model.selection_.rule == "minimum_cv_mse"
    assert model.selection_.reference_minimum is not None
    assert model.selection_.cv_mse_threshold is not None
    assert pickle.dumps(search) == before


def test_fit_selected_rejects_non_result_and_incompatible_selection() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2]),
        rank_selection=RankSearch([1, 2, 3]),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    with pytest.raises(TypeError, match="selection must be a Selection"):
        search.fit_selected(X, Y, selection=object())  # type: ignore[arg-type]

    other = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(1),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)
    other_selection = other.select(n_components=1)
    with pytest.raises(ValueError, match="not compatible with this fitted search"):
        search.fit_selected(X, Y, selection=other_selection)


def test_least_squares_search_pickle_round_trip_preserves_template_and_refit() -> None:
    X, Y = _data()
    template = PiPLSRegression(
        n_components=1,
        predictor_rank=1,
        response_subspace="least_squares",
    )
    search = PiPLSSearchCV(
        estimator=template,
        component_selection=MinimumCVMSE([1, 2]),
        rank_selection=RankSearch([1, 2, 3]),
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    restored = pickle.loads(pickle.dumps(search))
    assert isinstance(restored.estimator, PiPLSRegression)
    assert restored.estimator.response_subspace == "least_squares"

    selection = restored.select(n_components=2)
    model = restored.fit_selected(X, Y, selection=selection)
    fresh = PiPLSRegression(
        n_components=selection.n_components,
        predictor_rank=selection.predictor_rank,
        response_subspace="least_squares",
    ).fit(X, Y)

    assert model.response_subspace == "least_squares"
    np.testing.assert_array_equal(model.coef_, fresh.coef_)
    np.testing.assert_array_equal(model.intercept_, fresh.intercept_)
    np.testing.assert_array_equal(model.predict(X), fresh.predict(X))


def test_predictor_rank_relative_tolerance_conditions_the_component_path() -> None:
    X, Y = _data()
    score_by_rank = {1: 0.91, 2: 1.0, 3: 0.95}

    def scorer(estimator: object, X_validation: object, y_validation: object) -> float:
        del X_validation, y_validation
        return score_by_rank[int(estimator.predictor_rank_)]

    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=RankSearch([1, 2, 3], max_rank=3, relative_tolerance=0.10),
        scoring=scorer,
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    selected = search.select(n_components=1)
    profile = search.predictor_rank_profile(1)
    evidence = selected.predictor_rank_evidence

    assert isinstance(evidence, PredictorRankEvidence)
    assert evidence.reference_predictor_rank == 2
    assert evidence.reference_mean_test_score == pytest.approx(1.0)
    assert evidence.relative_tolerance == pytest.approx(0.10)
    assert np.isposinf(evidence.absolute_tolerance)
    assert evidence.score_threshold == pytest.approx(0.90)
    assert selected.predictor_rank == 1
    assert selected.mean_test_score == pytest.approx(0.91)
    assert profile.reference_selection.predictor_rank == 2
    assert profile.reference_selection.predictor_rank_evidence is None
    assert profile.selection == selected
    assert search.component_path_.predictor_rank_evidence == (evidence,)

    model = search.fit_selected(X, Y, selection=search.select(n_components=1))
    report = native_report(
        model,
        X, Y, cv=search.cv_splits_, n_jobs=search.n_jobs,
    )
    assert model.selection_ == selected
    assert all(f.predictor_rank == selected.predictor_rank for f in report.fold_results)
    assert model.selection_.predictor_rank_evidence is evidence


def test_predictor_rank_absolute_tolerance_can_control_qualification() -> None:
    X, Y = _data()
    score_by_rank = {1: 0.91, 2: 1.0, 3: 0.96}

    def scorer(estimator: object, X_validation: object, y_validation: object) -> float:
        del X_validation, y_validation
        return score_by_rank[int(estimator.predictor_rank_)]

    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=RankSearch(
            [1, 2, 3],
            max_rank=3,
            relative_tolerance=0.10,
            absolute_tolerance=0.05,
        ),
        scoring=scorer,
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    selected = search.select(n_components=1)
    assert selected.predictor_rank == 2
    assert selected.predictor_rank_evidence is not None
    assert selected.predictor_rank_evidence.score_threshold == pytest.approx(0.95)


def test_best_score_selects_from_the_conditioned_component_path() -> None:
    X, Y = _data()
    score_by_pair = {
        (1, 1): 0.91,
        (1, 2): 1.00,
        (1, 3): 0.95,
        (2, 2): 0.95,
        (2, 3): 0.94,
    }

    def scorer(estimator: object, X_validation: object, y_validation: object) -> float:
        del X_validation, y_validation
        key = (int(estimator.n_components), int(estimator.predictor_rank_))
        return score_by_pair[key]

    search = PiPLSSearchCV(
        component_selection=MinimumCVMSE([1, 2]),
        rank_selection=RankSearch([1, 2, 3], max_rank=3, relative_tolerance=0.10),
        scoring=scorer,
        cv=3,
        n_jobs=1,
    ).fit(X, Y)

    global_index = int(np.argmax(search.cv_results_["mean_test_score"]))
    assert tuple(
        int(search.cv_results_[name][global_index])
        for name in ("n_components", "predictor_rank")
    ) == (1, 2)
    np.testing.assert_array_equal(search.component_path_.predictor_rank, [1, 2])
    np.testing.assert_allclose(search.component_path_.mean_test_score, [0.91, 0.95])

    best = search.select(component_selection=BestScore())
    assert (best.n_components, best.predictor_rank) == (2, 2)
    assert best.mean_test_score == pytest.approx(0.95)


def test_predictor_rank_tolerance_refines_adaptive_candidate_coverage() -> None:
    rng = np.random.default_rng(20260827)
    X = rng.normal(size=(80, 30))
    Y = rng.normal(size=(80, 1))

    def scorer(estimator: object, X_validation: object, y_validation: object) -> float:
        del X_validation, y_validation
        return float(estimator.predictor_rank_) / 30.0

    common = {
        "component_selection": FixedComponents(1),
        "scoring": scorer,
        "cv": 3,
        "n_jobs": 1,
    }
    exact = PiPLSSearchCV(
        **common,
        rank_selection=RankSearch(list(range(1, 31)), max_rank=30,
                                  search_method="adaptive", relative_tolerance=0.0,
                                  absolute_tolerance=0.0),
    ).fit(X, Y)
    tolerant = PiPLSSearchCV(
        **common,
        rank_selection=RankSearch(list(range(1, 31)), max_rank=30,
                                  search_method="adaptive", relative_tolerance=0.50,
                                  absolute_tolerance=np.inf),
    ).fit(X, Y)

    exact_ranks = exact.predictor_rank_profile(1).predictor_rank
    tolerant_profile = tolerant.predictor_rank_profile(1)
    assert 15 not in exact_ranks
    assert 15 in tolerant_profile.predictor_rank
    assert tolerant_profile.reference_selection.predictor_rank == 30
    assert tolerant_profile.selection.predictor_rank == 15
    assert not tolerant.search_is_exhaustive_


@pytest.mark.parametrize("factory, args", [(FixedRank, (3,)), (EPVRank, (5,))])
@pytest.mark.parametrize("keyword", ["relative_tolerance", "absolute_tolerance"])
def test_local_rank_rules_do_not_accept_rank_tolerances(factory, args, keyword):
    with pytest.raises(TypeError, match=keyword):
        factory(*args, **{keyword: 0.10})


def test_search_rejects_invalid_predictor_rank_tolerance() -> None:
    X, Y = _data()
    with pytest.raises(ValueError, match="finite nonnegative"):
        PiPLSSearchCV(rank_selection=RankSearch(relative_tolerance=-0.1)).fit(X, Y)


def test_predictor_rank_tolerance_parameters_clone_and_pickle() -> None:
    search = PiPLSSearchCV(
        rank_selection=RankSearch(relative_tolerance=0.10, absolute_tolerance=0.25),
    )
    cloned = clone(search)
    restored = pickle.loads(pickle.dumps(search))

    for result in (cloned, restored):
        assert result.rank_selection.relative_tolerance == pytest.approx(0.10)
        assert result.rank_selection.absolute_tolerance == pytest.approx(0.25)


@pytest.mark.parametrize("strategy", ["exhaustive", "adaptive"])
def test_search_rejects_nonfinite_candidate_summaries(strategy: str) -> None:
    X, Y = _data()
    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=RankSearch([1, 2, 3], search_method=strategy),
        scoring=lambda estimator, X, y: 1e308,
        cv=3, n_jobs=1,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="[Mm]ean candidate scores|Candidate score"):
            search.fit(X, Y)
    with pytest.raises(NotFittedError):
        check_is_fitted(search)
