"""Qualification of fit-local exact predictor-decomposition reuse."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline

import pipls._core as core
import pipls.regression as regression
import pipls.search as search_module
from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import EPVRank, FixedComponents, FixedRank, RankSearch


def _data():
    rng = np.random.default_rng(251125)
    X = rng.normal(size=(45, 9))
    Y = X @ rng.normal(size=(9, 3)) + 0.2 * rng.normal(size=(45, 3))
    return X, Y


def _count_decompositions(monkeypatch):
    calls = []
    original = core._decompose_predictors

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(None)
        return result

    monkeypatch.setattr(core, "_decompose_predictors", counted)
    monkeypatch.setattr(regression, "_decompose_predictors", counted)
    return calls


def _compare_searches(actual, expected):
    assert actual.best_index_ == expected.best_index_
    assert actual.selection_.n_components == expected.selection_.n_components
    assert actual.selection_.predictor_rank == expected.selection_.predictor_rank
    for name, values in actual.cv_results_.items():
        if "time" in name or name in ("params", "rank_policy_description"):
            continue
        if name == "predictor_rank":
            np.testing.assert_array_equal(values, expected.cv_results_[name])
        else:
            np.testing.assert_allclose(values, expected.cv_results_[name], rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("response_subspace", ["cross_covariance", "least_squares"])
@pytest.mark.parametrize(
    "rank_rule",
    [RankSearch(), RankSearch(search_method="adaptive"), EPVRank(5, 1), FixedRank(4)],
)
def test_exact_reuse_across_all_evaluated_candidates(monkeypatch, response_subspace, rank_rule):
    X, Y = _data()
    # Numerical rank is smaller than the algebraic limit, including a constant column.
    X[:, -2] = X[:, 0]
    X[:, -1] = 0.1
    calls = _count_decompositions(monkeypatch)
    template = PiPLSRegression(
        n_components=1, predictor_rank=1, response_subspace=response_subspace,
    )
    search = PiPLSSearchCV(estimator=template, rank_selection=rank_rule, cv=3, n_jobs=1)
    actual = clone(search).fit(X, Y)
    assert len(calls) == 4  # Three inner preparations and the full-input preparation.
    calls.clear()
    monkeypatch.setattr(search_module, "_MAX_RETAINED_BASIS_BYTES", 0)
    expected = clone(search).fit(X, Y)
    assert len(calls) == 5 + 3 * len(expected.cv_results_["params"])
    _compare_searches(actual, expected)
    np.testing.assert_allclose(actual.predict(X), expected.predict(X), rtol=1e-11, atol=1e-12)
    assert actual.best_estimator_.decomposition_.predictor_numerical_rank == 7
    assert not hasattr(actual, "predictor_decompositions_")


@pytest.mark.parametrize("response_subspace", ["cross_covariance", "least_squares"])
def test_reused_candidates_match_independently_fitted_models(response_subspace):
    X, Y = _data()
    # Include a repeated predictor singular spectrum on the first training partition.
    X[:30] = np.vstack([np.eye(9), -np.eye(9), np.zeros((12, 9))])
    X_original, Y_original = X.copy(), Y.copy()
    X_frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    splits = [(np.arange(30), np.arange(30, 45)), (np.arange(15, 45), np.arange(15))]
    evidence = []

    def record(estimator, X_val, y_val):
        evidence.append(estimator)
        return neg_response_standardized_mse(estimator, X_val, y_val)

    template = PiPLSRegression(
        n_components=1, predictor_rank=1, scale_x=False, scale_y=True, copy=False,
        response_subspace=response_subspace,
    )
    search = PiPLSSearchCV(
        estimator=template, rank_selection=RankSearch(candidates=[3, 5]),
        cv=splits, refit=False, scoring=record, n_jobs=1,
    ).fit(X_frame, Y)
    assert len(evidence) == len(search.cv_results_["params"]) * len(splits)
    for index, params in enumerate(search.cv_results_["params"]):
        result = cross_validate(
            clone(template).set_params(**params), X_frame, Y, cv=splits,
            scoring=neg_response_standardized_mse, return_estimator=True, error_score="raise",
        )
        for split_index, (reference, (_, validation)) in enumerate(
            zip(result["estimator"], splits, strict=True)
        ):
            actual = evidence[index * len(splits) + split_index]
            np.testing.assert_allclose(actual.coef_, reference.coef_, rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(
                actual.predict(X_frame.iloc[validation]),
                reference.predict(X_frame.iloc[validation]),
                rtol=1e-11, atol=1e-12,
            )
            a, b = actual.x_rotations_, reference.x_rotations_
            np.testing.assert_allclose(a @ a.T, b @ b.T, rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(
                actual.decomposition_.rank_tolerance,
                reference.decomposition_.rank_tolerance,
                rtol=1e-12,
                atol=0.0,
            )
            assert (
                actual.decomposition_.predictor_numerical_rank
                == reference.decomposition_.predictor_numerical_rank
            )
            np.testing.assert_array_equal(actual.feature_names_in_, reference.feature_names_in_)
    np.testing.assert_array_equal(X_frame.to_numpy(), X_original)
    np.testing.assert_array_equal(Y, Y_original)


class _CountingTransformer(TransformerMixin, BaseEstimator):
    fits = 0

    def fit(self, X, y=None):
        type(self).fits += 1
        return self

    def transform(self, X):
        return X


@pytest.mark.parametrize("cached", [False, True])
def test_pipeline_preserves_generic_fit_and_native_caching(monkeypatch, tmp_path, cached):
    X, Y = _data()
    _CountingTransformer.fits = 0
    calls = _count_decompositions(monkeypatch)
    template = make_pipeline(
        _CountingTransformer(), PiPLSRegression(n_components=1, predictor_rank=1),
        memory=str(tmp_path) if cached else None,
    )
    search = PiPLSSearchCV(
        estimator=template, rank_selection=RankSearch(candidates=[2, 3]),
        component_selection=FixedComponents(1), cv=3, refit=False, n_jobs=1,
    ).fit(X, Y)
    assert len(calls) == 4 + 3 * len(search.cv_results_["params"])
    # Preflight still fits each partition independently; Pipeline.memory reuses only
    # intermediate transformer results during ordinary candidate fitting.
    assert _CountingTransformer.fits == (7 if cached else 10)


class _RandomProjection(TransformerMixin, BaseEstimator):
    fits = 0
    rng = np.random.default_rng(0)

    def fit(self, X, y):
        type(self).fits += 1
        self.projection_ = type(self).rng.normal(size=(X.shape[1], 2 + self.fits % 3))
        self.response_mean_ = np.mean(y, axis=0)
        return self

    def transform(self, X):
        return X @ self.projection_

    def training_transform(self, X, y):
        # Supervised fit_transform may differ from prediction-time transform.
        transformed = self.transform(X)
        transformed[:, 0] += y[:, 0] - self.response_mean_[0]
        return transformed

    def fit_transform(self, X, y):
        return self.fit(X, y).training_transform(X, y)


def _spectral_rank(info):
    return int(np.count_nonzero(info.singular_values > 0.5 * info.singular_values[0]))


@pytest.mark.parametrize("policy", [EPVRank(5), _spectral_rank])
def test_local_policy_pipeline_reuses_stochastic_training_preparation(monkeypatch, policy):
    X, Y = _data()
    calls = _count_decompositions(monkeypatch)
    evidence = []

    def record(estimator, X_val, y_val):
        evidence.append(estimator)
        return neg_response_standardized_mse(estimator, X_val, y_val)

    template = make_pipeline(
        _RandomProjection(), PiPLSRegression(n_components=1, predictor_rank=1, copy=False)
    )
    search = PiPLSSearchCV(
        estimator=template, rank_selection=policy, cv=3, scoring=record, n_jobs=1,
    )
    _RandomProjection.fits = 0
    _RandomProjection.rng = np.random.default_rng(42)
    search.fit(X.copy(), Y.copy())
    assert _RandomProjection.fits == 4  # One preparation per inner fold and full input.
    assert len(calls) == 4  # No candidate or automatic-refit SVDs.
    if isinstance(policy, EPVRank):
        np.testing.assert_array_equal(search.component_path_.split_predictor_ranks, [[3, 4, 2]] * 2)

    def expected_rank(block):
        if isinstance(policy, EPVRank):
            return block.shape[1]
        spectrum = np.linalg.svd(
            (block - block.mean(axis=0)) / block.std(axis=0, ddof=1), compute_uv=False,
        )
        return np.count_nonzero(spectrum > 0.5 * spectrum[0])
    for index, h in enumerate(search.component_path_.n_components):
        for split_index, (train, validation) in enumerate(search.cv_splits_):
            actual = evidence[index * 3 + split_index]
            transformer, model = actual.steps[0][1], actual.steps[1][1]
            np.testing.assert_allclose(transformer.response_mean_, Y[train].mean(axis=0))
            X_train = transformer.training_transform(X[train], Y[train])
            assert model.predictor_rank_ == max(model.n_components_, expected_rank(X_train))
            reference = clone(model).set_params(
                n_components=int(h), predictor_rank=model.predictor_rank_,
            ).fit(X_train, Y[train])
            np.testing.assert_allclose(
                actual.predict(X[validation]),
                reference.predict(transformer.transform(X[validation])),
            )
    transformer, model = search.best_estimator_.steps[0][1], search.best_estimator_.steps[1][1]
    np.testing.assert_allclose(transformer.response_mean_, Y.mean(axis=0))
    X_train = transformer.training_transform(X, Y)
    assert model.predictor_rank_ == max(model.n_components_, expected_rank(X_train))
    reference = clone(model).fit(X_train, Y.copy())
    np.testing.assert_allclose(search.predict(X), reference.predict(transformer.transform(X)))
    calls.clear()
    _RandomProjection.fits = 0
    manual = search.fit_selected(X.copy(), Y.copy())
    assert len(calls) == _RandomProjection.fits == 1
    assert manual[-1].predictor_rank_ == max(
        manual[-1].n_components_, expected_rank(manual[0].training_transform(X, Y))
    )
    # Candidate workers consume the parent's preparations, not new transformer fits.
    _RandomProjection.fits = 0
    _RandomProjection.rng = np.random.default_rng(42)
    monkeypatch.setattr(search_module, "_MAX_RETAINED_BASIS_BYTES", 0)
    parallel = clone(search).set_params(n_jobs=2, scoring=neg_response_standardized_mse)
    parallel.fit(X.copy(), Y.copy())
    assert _RandomProjection.fits == 4
    _compare_searches(search, parallel)
    np.testing.assert_allclose(search.predict(X), parallel.predict(X))


class _CountingPipeline(Pipeline):
    fits = 0

    def fit(self, X, y=None, **params):
        type(self).fits += 1
        return super().fit(X, y, **params)


class _CountingRegression(PiPLSRegression):
    fits = 0

    def fit(self, X, y):
        type(self).fits += 1
        return super().fit(X, y)


def test_subclass_fit_semantics_are_preserved():
    X, Y = _data()
    _CountingRegression.fits = 0
    search = PiPLSSearchCV(
        estimator=_CountingRegression(n_components=1, predictor_rank=1),
        rank_selection=FixedRank(3), cv=3, refit=False, n_jobs=1,
    ).fit(X, Y)
    assert _CountingRegression.fits == 3 * len(search.cv_results_["params"])
    _CountingRegression.fits = 0
    _CountingTransformer.fits = 0
    search = PiPLSSearchCV(
        estimator=make_pipeline(
            _CountingTransformer(), _CountingRegression(n_components=1, predictor_rank=1),
        ),
        rank_selection=EPVRank(5), cv=3, refit=True, n_jobs=1,
    ).fit(X, Y)
    assert _CountingRegression.fits == 3 * len(search.cv_results_["params"]) + 1
    assert _CountingTransformer.fits == 4
    _CountingPipeline.fits = 0
    custom = _CountingPipeline([
        ("scale", _CountingTransformer()),
        ("regression", _CountingRegression(n_components=1, predictor_rank=1)),
    ])
    # A custom Pipeline retains its own public fit path.
    search.set_params(estimator=custom).fit(X, Y)
    assert _CountingPipeline.fits == 3 * len(search.cv_results_["params"]) + 1
    _RandomProjection.fits = 0
    _RandomProjection.rng = np.random.default_rng(42)
    custom.set_params(scale=_RandomProjection())
    with pytest.raises(ValueError, match="preprocessing changed predictor feasibility"):
        search.fit(X, Y)
    search.set_params(rank_selection=_spectral_rank)
    with pytest.raises(ValueError, match="standard sklearn Pipeline"):
        search.fit(X, Y)


def test_parallel_results_and_independent_search_fits(monkeypatch):
    X, Y = _data()
    search = PiPLSSearchCV(
        rank_selection=RankSearch(candidates=[2, 3, 4]), cv=KFold(3), refit=False, n_jobs=1,
    )
    serial = clone(search).fit(X, Y)
    parallel = clone(search).set_params(n_jobs=2).fit(X, Y)
    _compare_searches(serial, parallel)
    calls = _count_decompositions(monkeypatch)
    X_new = X.copy()
    X_new[:, 0] += np.arange(len(X))
    serial.fit(X_new, Y)
    assert len(calls) == 4
    expected = clone(search).fit(X_new, Y)
    _compare_searches(serial, expected)


def test_memory_budget_retains_only_complete_eligible_fold_bases(monkeypatch):
    X, Y = _data()
    search = PiPLSSearchCV(
        rank_selection=RankSearch(candidates=[2, 3]), cv=3, refit=False, n_jobs=1,
    )
    expected = clone(search).fit(X, Y)
    calls = _count_decompositions(monkeypatch)
    # Exactly enough for one nine-feature, three-column basis.
    monkeypatch.setattr(search_module, "_MAX_RETAINED_BASIS_BYTES", 9 * 3 * 8)
    actual = clone(search).fit(X, Y)
    assert len(calls) == 4 + 2 * len(actual.cv_results_["params"])
    _compare_searches(actual, expected)


def test_epv_reuse_preserves_fold_local_numerical_rank_clipping(monkeypatch):
    X, Y = _data()
    X[:24, 2:] = X[:24, :1]
    splits = [(np.arange(24), np.arange(24, 45)), (np.arange(36), np.arange(36, 45))]
    search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=splits, refit=False, n_jobs=1)
    actual = clone(search).fit(X, Y)
    np.testing.assert_array_equal(actual.cv_results_["split0_predictor_rank"], [2, 2])
    np.testing.assert_array_equal(actual.cv_results_["split1_predictor_rank"], [8, 8])
    monkeypatch.setattr(search_module, "_MAX_RETAINED_BASIS_BYTES", 0)
    expected = clone(search).fit(X, Y)
    _compare_searches(actual, expected)
