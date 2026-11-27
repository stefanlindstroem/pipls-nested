"""Independent scientific qualification of nested validation (Decision 0166)."""

import pickle

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold, RepeatedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.selection import EPVRank, FixedRank, MinimumCVMSE, RankSearch
from tests.native_validation import assert_equivalent_selections, native_report


class SupervisedProjection(TransformerMixin, BaseEstimator):
    """Data-dependent projection that records every supervised fit partition."""

    fitted_rows = []

    def fit(self, X, y):
        self.fitted_rows.append((X[:, 0].copy(), y.copy()))
        self.weights_ = 1 + np.abs(X.T @ y[:, 0]) / len(X)
        return self

    def transform(self, X):
        return X * self.weights_


@pytest.fixture
def data():
    rng = np.random.default_rng(1010)
    X = rng.normal(size=(37, 6))
    X[:, 0] = np.arange(len(X))
    y = X @ rng.normal(size=(6, 3)) + rng.normal(size=(37, 3)) * 2
    return X, y


def search_for(rule, inner):
    return PiPLSSearchCV(
        estimator=make_pipeline(
            SupervisedProjection(),
            PiPLSRegression(n_components=1, predictor_rank=1, scale_x=False),
        ),
        rank_selection=rule, component_selection=MinimumCVMSE(candidates=[1, 2]),
        cv=inner, n_jobs=1,
    )


@pytest.mark.parametrize("rule", [FixedRank(3), EPVRank(5), RankSearch([2, 3])])
def test_outer_holdout_perturbation_and_supervised_preprocessing(data, rule):
    X, y = data
    train, test = np.arange(29), np.arange(29, 37)
    inner = KFold(3, shuffle=True, random_state=10)
    search = search_for(rule, inner)
    allowed = [train] + [train[a] for a, _ in inner.split(X[train])]
    SupervisedProjection.fitted_rows.clear()
    original = native_report(search, X, y, cv=[(train, test)], return_estimator=True)
    assert SupervisedProjection.fitted_rows
    for rows, targets in SupervisedProjection.fitted_rows:
        indices = rows.astype(int)
        assert any(np.array_equal(indices, a) for a in allowed)
        np.testing.assert_array_equal(targets, y[indices])
    a = original.fold_results[0]
    changed_y = y.copy()
    changed_y[test] += 100
    changed_X = X.copy()
    changed_X[test, 1:] += 20
    for predictors, responses, same_predictions in (
        (X, changed_y, True), (changed_X, y, False),
    ):
        b = native_report(
            search, predictors, responses, cv=[(train, test)], return_estimator=True,
        ).fold_results[0]
        assert_equivalent_selections(a.selection, b.selection)
        assert a.predictor_rank == b.predictor_rank
        np.testing.assert_array_equal(a.response_scale, b.response_scale)
        np.testing.assert_allclose(a.estimator.predict(X), b.estimator.predict(X))
        np.testing.assert_allclose(a.estimator.cv_results_["mean_test_score"],
                                   b.estimator.cv_results_["mean_test_score"])
        if same_predictions:
            np.testing.assert_array_equal(a.predictions, b.predictions)
            assert a.mse != pytest.approx(b.mse)
        else:
            assert not np.allclose(a.predictions, b.predictions)


@pytest.mark.parametrize("policy", ["fixed", "epv", "cv"])
def test_independent_candidate_grid_and_outer_reference(data, policy):
    X, y = data
    inner = KFold(3, shuffle=True, random_state=11)
    outer = KFold(3, shuffle=True, random_state=12)
    rules = {"fixed": FixedRank(3), "epv": EPVRank(5), "cv": RankSearch([2, 3])}
    search = PiPLSSearchCV(
        rank_selection=rules[policy], component_selection=MinimumCVMSE(candidates=[1, 2]),
        cv=inner,
    )
    report = native_report(search, X, y, cv=outer, return_estimator=True)
    for fold in report.fold_results:
        train, test = fold.train_indices, fold.validation_indices
        candidates = [None] if policy == "epv" else ([3] if policy == "fixed" else [2, 3])
        scores = {}
        for h in (1, 2):
            for r in candidates:
                losses = []
                for ia, ib in inner.split(X[train]):
                    a, b = train[ia], train[ib]
                    rank = (len(a) + 4) // 5 if r is None else r
                    model = PiPLSRegression(n_components=h, predictor_rank=rank)
                    model.fit(X[a], y[a])
                    residual = (y[b] - model.predict(X[b])) / y[a].std(axis=0, ddof=1)
                    losses.append(np.mean(residual**2))
                scores[h, r] = np.asarray(losses)
        results = fold.estimator.cv_results_
        for i, (h, r) in enumerate(zip(results["n_components"], results["predictor_rank"],
                                       strict=True)):
            observed = [-results[f"split{k}_test_score"][i] for k in range(3)]
            np.testing.assert_allclose(observed, scores[h, r], rtol=1e-10, atol=1e-12)
        # Random data have separated minima; zero numerical ties are expected.
        ordered = sorted(scores, key=lambda pair: np.mean(scores[pair]))
        assert np.mean(scores[ordered[1]]) - np.mean(scores[ordered[0]]) > 1e-7
        h, r = ordered[0]
        rank = (len(train) + 4) // 5 if r is None else r
        assert (fold.n_components, fold.predictor_rank) == (h, rank)
        model = PiPLSRegression(n_components=h, predictor_rank=rank)
        model.fit(X[train], y[train])
        prediction = model.predict(X[test])
        np.testing.assert_allclose(fold.predictions, prediction)
        assert fold.mse == pytest.approx(
            np.mean(((y[test] - prediction) / y[train].std(axis=0, ddof=1)) ** 2)
        )
        ss_res = np.sum((y[test] - prediction)**2, axis=0)
        ss_tot = np.sum((y[test] - y[test].mean(axis=0))**2, axis=0)
        assert fold.r2 == pytest.approx(np.mean(1 - ss_res / ss_tot))


def test_temporal_nested_partial_coverage(data):
    X, y = data
    search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=TimeSeriesSplit(2))
    report = native_report(search, X, y, cv=TimeSeriesSplit(3, gap=1))
    for fold in report.fold_results:
        assert fold.train_indices.max() + 1 < fold.validation_indices.min()
        for a, b in fold.inner_splits:
            assert a.max() < b.min()
            assert np.isin(a, fold.train_indices).all()
            assert np.isin(b, fold.train_indices).all()
    assert not report.has_complete_oof_coverage
    uncovered = report.oof_prediction_counts == 0
    assert np.isnan(report.oof_predictions[uncovered]).all()
    assert report.repetition_ids is None


def test_nested_parallel_retention_and_repeated_aggregation(data):
    X, y = data
    search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=3, n_jobs=1)
    cv = RepeatedKFold(n_splits=3, n_repeats=2, random_state=13)
    a = native_report(search, X, y, cv=cv, n_jobs=1, return_estimator=True)
    b = native_report(search, X, y, cv=cv, n_jobs=2)
    assert len(pickle.dumps(b)) < len(pickle.dumps(a))
    restored = pickle.loads(pickle.dumps(b))
    assert not restored.fold_results[0].predictions.flags.writeable
    np.testing.assert_allclose(restored.oof_predictions, b.oof_predictions)
    total = np.zeros_like(y)
    for f, g in zip(a.fold_results, b.fold_results, strict=True):
        assert_equivalent_selections(f.selection, g.selection)
        np.testing.assert_allclose(f.predictions, g.predictions)
        assert g.estimator is None
        total[f.validation_indices] += f.predictions
    np.testing.assert_array_equal(b.oof_prediction_counts, 2)
    np.testing.assert_allclose(b.oof_predictions, total / 2)
    np.testing.assert_allclose(a.fold_mse, b.fold_mse)
    np.testing.assert_allclose(a.repetition_mse, b.repetition_mse)
    ss_res = np.sum((y - total / 2)**2, axis=0)
    ss_tot = np.sum((y - y.mean(axis=0))**2, axis=0)
    assert b.pooled_oof_r2 == pytest.approx(np.mean(1 - ss_res / ss_tot))
