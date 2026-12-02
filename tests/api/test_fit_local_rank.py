from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression, PiPLSSearchCV, PredictorRankSupportWarning
from pipls.selection import (
    EPVRank,
    FixedComponents,
    FixedRank,
    PredictorInfo,
    RankPolicy,
    RankSearch,
)


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(111)
    X = rng.normal(size=(46, 14))
    Y = rng.normal(size=(46, 3))
    return X, Y


@pytest.mark.parametrize("response_subspace", ["cross_covariance", "least_squares"])
def test_rules_match_explicit_fixed_rank(response_subspace: str) -> None:
    X, Y = _data()
    reference = PiPLSRegression(
        n_components=3, predictor_rank=10, response_subspace=response_subspace,
    ).fit(X, Y)
    for rule in (FixedRank(10), EPVRank(5)):
        search = PiPLSSearchCV(
            estimator=PiPLSRegression(
                n_components=1, predictor_rank=1, response_subspace=response_subspace,
            ), rank_selection=rule, component_selection=FixedComponents(3), cv=3,
        ).fit(X, Y)
        model = search.best_estimator_
        assert model.predictor_rank == model.predictor_rank_ == 10
        assert model.n_components == model.n_components_ == 3
        np.testing.assert_allclose(model.predict(X), reference.predict(X), atol=1e-12)
        assert search.rank_selection is rule


def test_epv_and_clone_resolve_training_local_rank() -> None:
    X, Y = _data()
    assert PiPLSSearchCV(rank_selection=EPVRank()).fit(X, Y).best_estimator_.predictor_rank_ == 5
    search = PiPLSSearchCV(rank_selection=EPVRank(5), component_selection=FixedComponents(3))
    model = search.fit(X, Y).best_estimator_
    assert model.predictor_rank_ == 10
    cloned = clone(model)
    assert not hasattr(cloned, "predictor_rank_")
    assert cloned.fit(X[:36], Y[:36]).predictor_rank_ == 10
    assert search.fit_selected(X[:36], Y[:36]).predictor_rank_ == 8
    assert search.fit_selected(X[:28], Y[:28]).predictor_rank_ == 6
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict(X), model.predict(X))


def test_epv_uses_numerical_rank_and_user_cap() -> None:
    X, Y = _data()
    X = np.column_stack([X[:, 0], X[:, 1], X[:, 0], np.ones(len(X))])
    model = PiPLSSearchCV(rank_selection=EPVRank(5)).fit(X, Y).best_estimator_
    assert model.predictor_rank_ == 2
    assert model.decomposition_.predictor_numerical_rank == 2
    # The policy cap is subordinate to the requested component count.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        search = PiPLSSearchCV(
            rank_selection=EPVRank(5, 1), component_selection=FixedComponents(2),
        ).fit(X, Y)
        assert search.selection_.local_refit_rank == 1
        assert search.selection_.refit_predictor_rank == 2
        assert search.best_estimator_.predictor_rank_ == 2
        assert search.fit_selected(X[:28], Y[:28]).predictor_rank_ == 2
        search.set_params(refit=False).fit(X, Y)
        assert search.best_params_["predictor_rank"] == 2
        assert search.fit_selected(X, Y).predictor_rank_ == 2
    with pytest.raises(ValueError, match="component_selection"):
        search.set_params(component_selection=FixedComponents(3)).fit(X, Y)
    with pytest.raises(ValueError, match="numerical rank"):
        PiPLSRegression(n_components=1, predictor_rank=3).fit(X, Y)


def test_epv_rejects_infeasibility_and_clears_fitted_state() -> None:
    X, Y = _data()
    search = PiPLSSearchCV(rank_selection=EPVRank(5), component_selection=FixedComponents(3))
    search.fit(X, Y)
    with pytest.raises(ValueError, match="component_selection"):
        search.set_params(cv=2).fit(X[:5], Y[:5])
    for attr in ("selection_", "best_estimator_", "component_path_"):
        assert not hasattr(search, attr)
    with pytest.raises(ValueError, match="No positive predictor rank"):
        search.fit(np.ones_like(X), Y)
    with pytest.raises(TypeError, match="predictor_rank"):
        PiPLSRegression(n_components=1)


def test_epv_uses_one_policy_resolution_per_partition(monkeypatch: pytest.MonkeyPatch) -> None:
    X, Y = _data()
    information = []
    resolve = EPVRank.__call__

    def record(rule, info):
        information.append(info)
        return resolve(rule, info)

    monkeypatch.setattr(EPVRank, "__call__", record)
    splits = [(np.arange(28), np.arange(28, 46)), (np.arange(36), np.arange(36, 46))]
    search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=splits).fit(X, Y)
    assert search.best_estimator_.predictor_rank_ == 10
    assert len(information) == 3
    for info, block in zip(information, (X[:28], X[:36], X), strict=True):
        expected = np.linalg.svd(
            (block - block.mean(axis=0)) / block.std(axis=0, ddof=1), compute_uv=False,
        )
        np.testing.assert_allclose(info.singular_values, expected)
        assert (info.n_samples, info.n_features, info.numerical_rank) == (len(block), 14, 14)


def test_callable_local_policies_and_defensive_spectral_information():
    spectrum = np.array([3.0, 2.0, 0.0])
    info = PredictorInfo(10, 3, spectrum, 2)
    spectrum[:] = 0.0
    for record in (info, pickle.loads(pickle.dumps(info))):
        np.testing.assert_array_equal(record.singular_values, [3.0, 2.0, 0.0])
        with pytest.raises(ValueError, match="read-only"):
            record.singular_values[0] = 0.0
        fixed: RankPolicy = FixedRank(3)
        epv: RankPolicy = EPVRank(2)
        assert fixed(record) == 3  # The fixed policy does not clip its rank.
        assert epv(record) == 2
        assert EPVRank(2, 1)(record) == 1
        with pytest.raises(ValueError, match="positive integer"):
            FixedRank(True)(record)
        with pytest.raises(ValueError, match="greater than 1"):
            EPVRank(1)(record)


def test_pipeline_cv_resolves_epv_in_each_training_partition() -> None:
    X, Y = _data()
    template = make_pipeline(StandardScaler(), PiPLSRegression(n_components=1, predictor_rank=1))
    splits = [(np.arange(28), np.arange(28, 46)), (np.arange(36), np.arange(36, 46))]
    search = PiPLSSearchCV(estimator=template, rank_selection=EPVRank(5), cv=splits).fit(X, Y)
    assert search.selection_.split_predictor_ranks == (6, 8)
    with pytest.warns(PredictorRankSupportWarning):
        results = cross_validate(
            search.best_estimator_, X, Y, cv=splits, return_estimator=True, error_score="raise",
        )
    assert [e[-1].predictor_rank_ for e in results["estimator"]] == [10, 10]


def test_support_warning_uses_prescribed_rank() -> None:
    X, Y = _data()
    with pytest.warns(PredictorRankSupportWarning):
        PiPLSRegression(n_components=1, predictor_rank=9).fit(X[:10], Y[:10])
    with warnings.catch_warnings():
        warnings.simplefilter("error", PredictorRankSupportWarning)
        PiPLSRegression(n_components=1, predictor_rank=2).fit(X[:10], Y[:10])


def test_search_owns_rank_rule_without_mutating_template() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    default = PiPLSSearchCV(estimator=model).fit(X, Y)
    assert default.component_path_.predictor_rank_policy == "cv"
    assert default.component_path_.rank_policy_description is None
    assert default.best_estimator_.predictor_rank_ == default.selection_.predictor_rank
    assert default.max_predictor_rank_ == X.shape[1]
    overridden = PiPLSSearchCV(estimator=model, rank_selection=FixedRank(3)).fit(X, Y)
    assert overridden.component_path_.predictor_rank_policy == "fixed"
    assert overridden.fit_selected(X, Y).predictor_rank_ == 3
    assert model.predictor_rank == 2
    assert not hasattr(model, "predictor_rank_")


def test_epv_recalculates_numerical_rank_between_fits() -> None:
    X, Y = _data()
    X[:28, 2:] = X[:28, :1]
    search = PiPLSSearchCV(rank_selection=EPVRank(5), component_selection=FixedComponents(2))
    assert search.fit(X, Y).best_estimator_.predictor_rank_ == 10
    model = search.fit_selected(X[:28], Y[:28])
    assert model.predictor_rank_ == 2
    np.testing.assert_allclose(
        model.predict(X[:28]),
        PiPLSRegression(n_components=2, predictor_rank=2).fit(X[:28], Y[:28]).predict(X[:28]),
        atol=1e-10,
    )


def test_epv_uses_transformed_feature_count_and_algebraic_cap() -> None:
    from sklearn.decomposition import PCA

    X, Y = _data()
    pipe = make_pipeline(PCA(n_components=2), PiPLSRegression(n_components=1, predictor_rank=1))
    search = PiPLSSearchCV(estimator=pipe, rank_selection=EPVRank()).fit(X, Y)
    assert search.best_estimator_[-1].predictor_rank_ == 2
    info = PredictorInfo(3, 14, np.array([4., 2., 1e-16]), 2)
    assert EPVRank(1.1)(info) == 2


class VarianceRank:
    """Keep a prescribed fraction of the numerically supported predictor energy."""

    def __init__(self, fraction=0.99):
        if not 0 < fraction <= 1:
            raise ValueError("fraction must lie in (0, 1].")
        self.fraction = fraction

    def __call__(self, info: PredictorInfo) -> int:
        s = info.singular_values[:info.numerical_rank]
        if not s.size:
            raise ValueError("No numerically supported predictor directions.")
        energy = np.cumsum((s / s[0]) ** 2)
        return int(np.searchsorted(energy, self.fraction * energy[-1]) + 1)


@pytest.mark.filterwarnings("ignore::pipls.exceptions.PredictorRankSupportWarning")
def test_custom_spectral_policy_search_lifecycle():
    from pipls.metrics import neg_response_standardized_mse
    from pipls.selection import MinimumCVMSE
    from pipls.validation import OOFReport

    X, Y = _data()
    X[:28, 2:] = X[:28, :1]
    template = make_pipeline(
        StandardScaler(), PiPLSRegression(n_components=1, predictor_rank=1, scale_x=False),
    )
    policy = VarianceRank()
    search = PiPLSSearchCV(
        estimator=template, rank_selection=policy, component_selection=MinimumCVMSE([1, 2]),
        cv=3, n_jobs=2,
    ).fit(X, Y)

    def reference_rank(block):
        # Independent spectral reference on the actual centered transformed matrix.
        transformed = StandardScaler().fit_transform(block)
        singular_values = np.linalg.svd(
            transformed - transformed.mean(axis=0), compute_uv=False,
        )
        energy = singular_values ** 2
        return int(np.count_nonzero(np.cumsum(energy) < 0.99 * energy.sum()) + 1)

    split_ranks = tuple(reference_rank(X[train]) for train, _ in search.cv_splits_)
    full_rank = reference_rank(X)
    assert search.selection_.split_predictor_ranks == split_ranks
    assert search.selection_.refit_predictor_rank == full_rank
    assert search.max_predictor_rank_ == min(
        np.linalg.matrix_rank(StandardScaler().fit_transform(X[train]))
        for train, _ in search.cv_splits_
    )
    assert search.selection_.predictor_rank_policy == "local"
    assert search.selection_.predictor_rank is None
    assert search.best_params_["piplsregression__predictor_rank"] == full_rank
    h = search.selection_.n_components
    for j, (train, validation) in enumerate(search.cv_splits_):
        reference = clone(template).set_params(
            piplsregression__n_components=h, piplsregression__predictor_rank=split_ranks[j],
        ).fit(X[train], Y[train])
        np.testing.assert_allclose(
            search.cv_results_[f"split{j}_test_score"][search.best_index_],
            neg_response_standardized_mse(reference, X[validation], Y[validation]),
        )
    reference = clone(template).set_params(**search.best_params_).fit(X, Y)
    np.testing.assert_allclose(search.predict(X), reference.predict(X))
    cloned = clone(search)
    assert cloned.rank_selection is not policy
    policy.fraction = 0.01
    search.rank_selection_.fraction = 0.01
    search.cv_results_["params"][0]["rank_selection"].fraction = 0.01
    restored = pickle.loads(pickle.dumps(search))
    assert restored.selection_ == search.selection_
    np.testing.assert_allclose(restored.predict(X), search.predict(X))
    manual = restored.fit_selected(X[:28], Y[:28], selection=search.selection_)
    assert manual[-1].predictor_rank_ == reference_rank(X[:28]) == 2
    assert manual[-1].selection_ == search.selection_
    assert restored.best_estimator_[-1].predictor_rank_ == full_rank
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        restored.fit_selected(X, Y[:-1])
    assert restored.selection_ == search.selection_

    evidence_only = cloned.set_params(refit=False, n_jobs=1).fit(X, Y)
    assert evidence_only.best_params_ == search.best_params_
    assert not hasattr(evidence_only, "best_estimator_")
    results = cross_validate(
        cloned.set_params(refit=True), X, Y, cv=3,
        return_estimator=True, return_indices=True,
        scoring=neg_response_standardized_mse, error_score="raise",
    )
    report = OOFReport.from_cv_results(results, X, Y)
    assert report.validation_kind == "nested"
    np.testing.assert_allclose(report.fold_mse, -results["test_score"])
    for fold, fitted in zip(report.fold_results, results["estimator"], strict=True):
        assert fold.predictor_rank == reference_rank(X[fold.train_indices])
        assert fold.rank_policy_description == "VarianceRank"
        assert fitted.selection_.split_predictor_ranks == tuple(
            reference_rank(X[train]) for train, _ in fold.inner_splits
        )


def test_custom_rank_policy_rejects_invalid_results():
    X, Y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        search = PiPLSSearchCV(
            rank_selection=lambda info: 1, component_selection=FixedComponents(3), cv=2,
        ).fit(X, Y)
        assert search.best_estimator_.predictor_rank_ == 3
        assert search.selection_.split_predictor_ranks == (3, 3)
        assert search.selection_.local_refit_rank == 1
        assert search.selection_.refit_predictor_rank == 3
        assert search.fit_selected(X, Y).predictor_rank_ == 3
    for value in (0, -1, True, np.bool_(True), 1.0, None, 100):
        search.set_params(rank_selection=lambda info, value=value: value)
        with pytest.raises(ValueError, match="rank_selection result in training split 0"):
            search.fit(X, Y)
        assert not hasattr(search, "selection_")
    X_low_rank = np.column_stack([X[:, 0], X[:, 1], X[:, 0]])
    search.set_params(rank_selection=lambda info: 3)
    with pytest.raises(ValueError, match=r"training split 0 must lie in \[1, 2\]"):
        search.fit(X_low_rank, Y)
    search.set_params(rank_selection=lambda info: info.n_samples if info.n_samples == 46 else 1,
                      refit=False)
    with pytest.raises(ValueError, match="rank_selection result in refit partition"):
        search.fit(X, Y)
    search.set_params(rank_selection=lambda info: np.int64(1), refit=True).fit(X, Y)
    assert search.best_params_["predictor_rank"] == 3


@pytest.mark.filterwarnings("ignore::pipls.exceptions.PredictorRankSupportWarning")
def test_fixed_epv_uses_shape_only_and_retains_rank_in_nested_cv(monkeypatch):
    from pipls.metrics import neg_response_standardized_mse
    from pipls.validation import OOFReport

    X, Y = _data()
    search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=3)

    def no_svd(*args, **kwargs):
        pytest.fail("Fixed EPV must not compute a predictor SVD.")

    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "svd", no_svd)
        fixed = search.with_fixed_rank(X)
        # Even a rank-deficient reference gives the same nominal rank.
        assert search.with_fixed_rank(np.zeros_like(X)).rank_selection.rank == 10
        capped = PiPLSSearchCV(rank_selection=EPVRank(5, 2)).with_fixed_rank(X)
        assert capped.rank_selection.rank == 2
        assert search.with_fixed_rank(X[:2]).rank_selection.rank == 1
    assert fixed is not search
    assert isinstance(search.rank_selection, EPVRank)
    assert isinstance(fixed.rank_selection, FixedRank)
    assert fixed.rank_selection.rank == 10
    assert not hasattr(fixed, "selection_")
    cv_options = dict(
        cv=3, scoring=neg_response_standardized_mse, return_estimator=True,
        return_indices=True, error_score="raise",
    )
    results = cross_validate(fixed, X, Y, **cv_options)
    reference = cross_validate(
        PiPLSSearchCV(rank_selection=FixedRank(10), cv=3), X, Y, **cv_options,
    )
    report = OOFReport.from_cv_results(results, X, Y)
    reference_report = OOFReport.from_cv_results(reference, X, Y)
    assert report.validation_kind == "nested"
    np.testing.assert_allclose(report.fold_mse, -results["test_score"])
    np.testing.assert_allclose(report.fold_mse, reference_report.fold_mse)
    np.testing.assert_allclose(report.oof_predictions, reference_report.oof_predictions)
    for fold, fitted in zip(report.fold_results, results["estimator"], strict=True):
        assert fold.predictor_rank == 10
        assert fold.rank_policy_description is None
        assert fitted.selection_.predictor_rank_policy == "fixed"
        assert fitted.selection_.split_predictor_ranks == (10, 10, 10)
        assert fitted.best_estimator_.predictor_rank_ == 10
    assert not hasattr(fixed, "selection_")
    assert not hasattr(search, "selection_")
    assert fixed.fit(X, Y) is fixed
    assert fixed.best_estimator_.predictor_rank_ == 10
    with pytest.raises(ValueError, match="rank_selection"):
        fixed.fit(X[:, :3], Y)
    assert not hasattr(fixed, "selection_")
    with pytest.raises(ValueError, match="component_selection"):
        capped.set_params(component_selection=FixedComponents(3)).fit(X, Y)
    # The reference dimensions alone cannot certify numerical feasibility.
    X_dependent = np.tile(X[:, :1], (1, X.shape[1]))
    with pytest.raises(ValueError, match="rank_selection"):
        search.with_fixed_rank(X_dependent).fit(X_dependent, Y)


def test_fixed_rank_respects_internal_scaling_and_preserves_configuration():
    X, Y = _data()
    X[:, 0] *= 100
    policy = VarianceRank(0.9)
    search = PiPLSSearchCV(
        estimator=PiPLSRegression(n_components=1, predictor_rank=1, scale_x=False, copy=False),
        rank_selection=policy, component_selection=FixedComponents(1), cv=3, refit=False,
    ).fit(X, Y)
    original_selection = search.selection_
    X_original = X.copy()
    unscaled = search.with_fixed_rank(X)
    scaled = clone(search).set_params(estimator__scale_x=True).with_fixed_rank(X)
    for fixed, expected_X in (
        (unscaled, X - X.mean(axis=0)),
        (scaled, StandardScaler().fit_transform(X)),
    ):
        spectrum = np.linalg.svd(expected_X, compute_uv=False)
        expected = np.searchsorted(np.cumsum(spectrum**2), 0.9 * np.sum(spectrum**2)) + 1
        assert fixed.rank_selection.rank == expected
        assert fixed.cv == 3 and not fixed.refit
        assert fixed.component_selection.n_components == 1
        assert fixed.estimator is not search.estimator
        assert not hasattr(fixed, "selection_")
        assert clone(fixed).rank_selection.rank == expected
        assert pickle.loads(pickle.dumps(fixed)).rank_selection.rank == expected
    assert unscaled.rank_selection.rank == 1 < scaled.rank_selection.rank
    assert search.selection_ == original_selection
    assert search.rank_selection is policy
    np.testing.assert_array_equal(X, X_original)


def test_fixed_rank_uses_configured_supervised_pipeline(monkeypatch):
    from sklearn.feature_selection import SelectKBest, f_regression

    X, Y = _data()
    y = Y[:, 0].copy()
    X_original, y_original = X.copy(), y.copy()
    template = make_pipeline(
        StandardScaler(copy=False), SelectKBest(f_regression, k=3),
        PiPLSRegression(n_components=1, predictor_rank=1, scale_x=False),
    )
    search = PiPLSSearchCV(estimator=template, rank_selection=EPVRank(5))

    def no_svd(*args, **kwargs):
        pytest.fail("EPV must not compute an additional SVD after preprocessing.")

    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "svd", no_svd)
        fixed = search.with_fixed_rank(X, y)
    assert fixed.rank_selection.rank == 3
    assert not hasattr(fixed.estimator[0], "mean_")
    assert not hasattr(template[0], "mean_")
    policy = VarianceRank(0.7)
    spectral = clone(search).set_params(rank_selection=policy).with_fixed_rank(X, y)
    transformed = clone(template[:-1]).fit_transform(X.copy(), y)
    spectrum = np.linalg.svd(transformed - transformed.mean(axis=0), compute_uv=False)
    expected = np.searchsorted(np.cumsum(spectrum**2), 0.7 * np.sum(spectrum**2)) + 1
    assert spectral.rank_selection.rank == expected
    # Unsupervised preprocessing also works without supplying responses.
    unsupervised = make_pipeline(
        StandardScaler(copy=False),
        PiPLSRegression(n_components=1, predictor_rank=1, scale_x=False),
    )
    fixed_unsupervised = clone(search).set_params(
        estimator=unsupervised, rank_selection=policy,
    ).with_fixed_rank(X)
    spectrum = np.linalg.svd(StandardScaler().fit_transform(X), compute_uv=False)
    expected = np.searchsorted(np.cumsum(spectrum**2), 0.7 * np.sum(spectrum**2)) + 1
    assert fixed_unsupervised.rank_selection.rank == expected
    np.testing.assert_array_equal(X, X_original)
    np.testing.assert_array_equal(y, y_original)


def test_with_fixed_rank_validates_policy_and_dimensions():
    X, _ = _data()
    for rule in (None, RankSearch()):
        with pytest.raises(ValueError, match="with_fixed_rank requires"):
            PiPLSSearchCV(rank_selection=rule).with_fixed_rank(X)
    fixed = PiPLSSearchCV(rank_selection=FixedRank(3))
    assert fixed.with_fixed_rank(X).rank_selection.rank == 3
    for value in (0, True, 1.0, 100):
        search = PiPLSSearchCV(rank_selection=lambda info, value=value: value)
        with pytest.raises(ValueError, match="rank_selection result in fixed rank resolution"):
            search.with_fixed_rank(X)
    for invalid in (X[0], X[:1], X[:, :0]):
        with pytest.raises(ValueError, match="two-dimensional predictor matrix"):
            PiPLSSearchCV(rank_selection=EPVRank()).with_fixed_rank(invalid)
    with pytest.raises(ValueError, match="numerically feasible"):
        PiPLSSearchCV(rank_selection=lambda info: 1).with_fixed_rank(np.zeros_like(X))
