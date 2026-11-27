"""Automatic selection and predictive search contracts (N06)."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import CVRank, EPVRank, FixedRank, MinimumCVMSE


@pytest.fixture
def data():
    rng = np.random.default_rng(213)
    X = rng.normal(size=(46, 10))
    y = X @ rng.normal(size=(10, 3)) + rng.normal(size=(46, 3))
    return X, y


@pytest.mark.parametrize("rank_rule", [FixedRank(5), EPVRank(5), CVRank([3, 5])])
@pytest.mark.parametrize("pipeline", [False, True])
def test_automatic_refit(data, rank_rule, pipeline):
    X, y = data
    template = PiPLSRegression(n_components=1)
    if pipeline:
        template = make_pipeline(StandardScaler(), template)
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
    assert search.best_estimator_.selection_ is search.selection_
    assert search.best_score_ == search.cv_results_["mean_test_score"][search.best_index_]
    manual = search.fit_selected(X, y, selection=search.selection_)
    np.testing.assert_allclose(search.predict(X), manual.predict(X))
    assert search.score(X, y) == pytest.approx(neg_response_standardized_mse(manual, X, y))
    candidate = clone(template).set_params(**search.best_params_).fit(X, y)
    np.testing.assert_allclose(search.predict(X), candidate.predict(X))
    assert not hasattr(clone(search), "best_estimator_")
    np.testing.assert_allclose(pickle.loads(pickle.dumps(search)).predict(X), search.predict(X))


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
    for name in ("best_estimator_", "selection_", "best_params_", "cv_results_"):
        assert not hasattr(search, name)
    with pytest.raises(NotFittedError):
        search.predict(X)


def test_failed_automatic_refit_clears_state(data, monkeypatch):
    X, y = data
    search = PiPLSSearchCV(cv=3).fit(X, y)

    def fail(*args, **kwargs):
        raise RuntimeError("refit failure")

    monkeypatch.setattr(search, "fit_selected", fail)
    with pytest.raises(RuntimeError, match="refit failure"):
        search.fit(X, y)
    assert not hasattr(search, "best_estimator_")
    assert not hasattr(search, "selection_")
    assert not hasattr(search, "cv_results_")


def test_configured_score_delegation(data):
    X, y = data
    search = PiPLSSearchCV(cv=3, scoring="r2").fit(X, y)
    assert search.score(X, y) == pytest.approx(search.best_estimator_.score(X, y))
    with pytest.raises(ValueError, match="refit"):
        PiPLSSearchCV(refit="yes").fit(X, y)
