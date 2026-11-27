"""Automatic selection and predictive search contracts (N06)."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import EPVRank, FixedRank, MinimumCVMSE, RankSearch


@pytest.fixture
def data():
    rng = np.random.default_rng(213)
    X = rng.normal(size=(46, 10))
    y = X @ rng.normal(size=(10, 3)) + rng.normal(size=(46, 3))
    return X, y


@pytest.mark.parametrize("rank_rule", [FixedRank(5), EPVRank(5), RankSearch([3, 5])])
@pytest.mark.parametrize("pipeline", [False, True])
def test_automatic_refit(data, rank_rule, pipeline):
    X, y = data
    template = PiPLSRegression(n_components=1, predictor_rank=1)
    if pipeline:
        template = make_pipeline(SimpleImputer(), StandardScaler(), template)
    search = PiPLSSearchCV(
        estimator=template,
        rank_selection=rank_rule,
        component_selection=MinimumCVMSE(relative_tolerance=0.1),
        cv=3,
    )
    assert is_regressor(search)
    with pytest.raises(NotFittedError):
        search.predict(X)
    assert search.fit(X, y) is search
    assert search.selection_ == search.select()
    best = search.best_estimator_
    regression = best.steps[-1][1] if pipeline else best
    assert regression.selection_ is search.selection_
    if pipeline:
        assert not hasattr(best, "selection_")
    assert search.best_score_ == search.cv_results_["mean_test_score"][search.best_index_]
    manual = search.fit_selected(X, y, selection=search.selection_)
    np.testing.assert_allclose(search.predict(X), manual.predict(X))
    assert search.score(X, y) == pytest.approx(neg_response_standardized_mse(manual, X, y))
    # Manual refits share the search input contract, even with an imputer.
    missing = X.copy()
    missing[0, 0] = np.nan
    infinite = y.copy()
    infinite[0, 0] = np.inf
    for predictors, responses, match in (
        (X, y[:-1], "inconsistent numbers of samples"),
        (X[:-1], y, "inconsistent numbers of samples"),
        (missing, y, "NaN"),
        (X, infinite, "infinity"),
        (X, np.full(y.shape, "nan"), "finite|NaN"),
        (X.astype(complex), y, "Complex data"),
        (X[:1], y[:1], "minimum of 2"),
    ):
        with pytest.raises(ValueError, match=match):
            search.fit_selected(predictors, responses)
    assert search.best_estimator_ is best
    assert search.selection_ is regression.selection_
    np.testing.assert_array_equal(search.predict(X), manual.predict(X))
    candidate = clone(template).set_params(**search.best_params_).fit(X, y)
    np.testing.assert_allclose(search.predict(X), candidate.predict(X))
    assert not hasattr(clone(search), "best_estimator_")
    restored = pickle.loads(pickle.dumps(search))
    np.testing.assert_allclose(restored.predict(X), search.predict(X))
    restored_best = restored.best_estimator_
    restored_regression = restored_best.steps[-1][1] if pipeline else restored_best
    assert restored_regression.selection_ is restored.selection_
    cloned_best = clone(best)
    cloned_regression = cloned_best.steps[-1][1] if pipeline else cloned_best
    assert not hasattr(cloned_regression, "selection_")
    best.fit(X, y + X[:, :1])
    assert not hasattr(regression, "selection_")


def test_refit_disabled_and_failed_fit_clear_state(data):
    X, y = data
    search = PiPLSSearchCV(cv=3).fit(X, y)
    search.set_params(refit=False).fit(X, y)
    assert not hasattr(search, "best_estimator_")
    assert not hasattr(search, "predict")
    assert not hasattr(search, "score")
    assert search.selection_ == search.select()
    search.set_params(refit=True).fit(X, y)
    with pytest.raises(ValueError):
        search.fit(X, y[:-1])
    for name in (
        "best_estimator_", "selection_", "best_params_", "cv_results_", "_estimator_template_",
    ):
        assert not hasattr(search, name)
    with pytest.raises(NotFittedError):
        search.predict(X)


def test_failed_automatic_refit_clears_state(data, monkeypatch):
    X, y = data
    search = PiPLSSearchCV(cv=3).fit(X, y)

    def fail(*args, **kwargs):
        raise RuntimeError("refit failure")

    monkeypatch.setattr(search, "_fit_selected", fail)
    with pytest.raises(RuntimeError, match="refit failure"):
        search.fit(X, y)
    assert not hasattr(search, "best_estimator_")
    assert not hasattr(search, "selection_")
    assert not hasattr(search, "cv_results_")
    assert not hasattr(search, "_estimator_template_")


def test_configured_score_delegation(data):
    X, y = data
    search = PiPLSSearchCV(cv=3, scoring="r2").fit(X, y)
    assert search.score(X, y) == pytest.approx(search.best_estimator_.score(X, y))
    with pytest.raises(ValueError, match="refit"):
        PiPLSSearchCV(refit="yes").fit(X, y)


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("refit", [False, True])
def test_manual_refit_uses_fit_time_template(data, pipeline, refit):
    X, y = data
    regression = PiPLSRegression(n_components=1, predictor_rank=1, scale_x=True, scale_y=True)
    template = make_pipeline(StandardScaler(), regression) if pipeline else regression
    search = PiPLSSearchCV(
        estimator=template, rank_selection=FixedRank(3), cv=3, refit=refit,
    ).fit(X, y)
    selection = search.select(n_components=1)
    expected = search.fit_selected(X, y, selection=selection).predict(X)
    regression.set_params(scale_x=False, scale_y=False, response_subspace="least_squares")
    if pipeline:
        template.steps[0][1].set_params(with_std=False)
    np.testing.assert_array_equal(
        search.fit_selected(X, y, selection=selection).predict(X), expected
    )
    search.set_params(estimator=PiPLSRegression(
        n_components=1, predictor_rank=1, scale_x=False, scale_y=False,
    ))
    for fitted in (search, pickle.loads(pickle.dumps(search))):
        actual = fitted.fit_selected(X, y, selection=selection)
        fitted_regression = actual.steps[-1][1] if pipeline else actual
        assert fitted_regression.selection_ == selection
        np.testing.assert_array_equal(actual.predict(X), expected)
        assert hasattr(actual, "steps") == pipeline
    search.fit(X, y)
    actual = search.fit_selected(X[:, :-1], y, selection=search.select(n_components=1))
    assert actual.n_features_in_ == X.shape[1] - 1
    assert search.n_features_in_ == X.shape[1]
    assert actual.scale_x is False
    assert actual.scale_y is False
    assert not hasattr(actual, "steps")


@pytest.mark.parametrize("refit", [np.bool_(False), np.bool_(True)])
def test_predictive_availability_uses_fit_time_state(data, refit):
    X, y = data
    search = PiPLSSearchCV(cv=3, refit=refit)
    assert search.refit is refit
    assert hasattr(search, "predict") == refit
    assert hasattr(clone(search), "score") == refit
    search.fit(X, y)
    if refit:
        expected = search.predict(X)
        score = search.score(X, y)
    search.set_params(refit=not refit)
    assert hasattr(search, "predict") == refit
    assert hasattr(search, "score") == refit
    if refit:
        np.testing.assert_array_equal(search.predict(X), expected)
        assert search.score(X, y) == score
    assert hasattr(clone(search), "predict") == (not refit)
    search.fit(X, y)
    assert hasattr(search, "predict") == (not refit)


def test_inverse_transform_uses_fitted_component_count(data):
    X, y = data
    model = PiPLSRegression(n_components=1, predictor_rank=3).fit(X, y)
    scores = model.transform(X, y)
    expected = model.inverse_transform(*scores)
    model.set_params(n_components=2)
    for actual, reference in zip(model.inverse_transform(*scores), expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
    with pytest.raises(ValueError, match="expected 1"):
        model.inverse_transform(np.zeros((len(X), 2)))
    with pytest.raises(ValueError, match="expected 1"):
        model.inverse_transform(scores[0], np.zeros((len(X), 2)))
    model.fit(X, y)
    assert model.transform(X).shape[1] == 2
    with pytest.raises(ValueError, match="expected 2"):
        model.inverse_transform(*scores)
