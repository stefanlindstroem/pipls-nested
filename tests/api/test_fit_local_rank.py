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
from pipls.selection import CVRank, EPVRank, FixedRank


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(111)
    X = rng.normal(size=(46, 14))
    Y = rng.normal(size=(46, 3))
    return X, Y


@pytest.mark.parametrize("solver", ["full", "randomized", "auto"])
@pytest.mark.parametrize("response_subspace", ["cross_covariance", "least_squares"])
def test_rules_match_explicit_fixed_rank(solver: str, response_subspace: str) -> None:
    X, Y = _data()
    common = dict(n_components=3, svd_solver=solver, response_subspace=response_subspace)
    reference = PiPLSRegression(rank_selection=FixedRank(10), **common).fit(X, Y)
    for rule in (FixedRank(10), EPVRank(5)):
        model = PiPLSRegression(rank_selection=rule, **common).fit(X, Y)
        assert model.predictor_rank_ == 10
        assert model.n_components_ == 3
        np.testing.assert_allclose(model.predict(X), reference.predict(X), atol=1e-12)
        assert model.rank_selection is rule
        assert "predictor_rank" not in model.get_params(deep=False)


def test_default_and_clone_resolve_training_local_rank() -> None:
    X, Y = _data()
    assert PiPLSRegression(n_components=1).fit(X, Y).predictor_rank_ == 5
    model = PiPLSRegression(n_components=3, rank_selection=EPVRank(5)).fit(X, Y)
    assert model.predictor_rank_ == 10
    cloned = clone(model)
    assert not hasattr(cloned, "predictor_rank_")
    assert cloned.rank_selection.samples_per_rank == 5
    assert cloned.fit(X[:36], Y[:36]).predictor_rank_ == 8
    assert cloned.fit(X[:28], Y[:28]).predictor_rank_ == 6
    restored = pickle.loads(pickle.dumps(model))
    assert restored.predictor_rank_ == 10
    np.testing.assert_allclose(restored.predict(X), model.predict(X))


def test_epv_uses_numerical_rank_and_user_cap() -> None:
    X, Y = _data()
    X = np.column_stack([X[:, 0], X[:, 1], X[:, 0], np.ones(len(X))])
    model = PiPLSRegression(n_components=2, rank_selection=EPVRank(5)).fit(X, Y)
    assert model.predictor_rank_ == 2
    assert model.max_predictor_rank_ == 4
    assert model.decomposition_.predictor_numerical_rank == 2
    capped = PiPLSRegression(n_components=1, rank_selection=EPVRank(5, 1)).fit(X, Y)
    assert capped.predictor_rank_ == 1
    with pytest.raises(ValueError, match="numerical rank"):
        PiPLSRegression(n_components=1, rank_selection=FixedRank(3)).fit(X, Y)


def test_epv_rejects_infeasibility_and_clears_fitted_state() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=3, rank_selection=EPVRank(5)).fit(X, Y)
    with pytest.raises(ValueError, match="resolved EPV predictor rank"):
        model.fit(X[:5], Y[:5])
    for attr in ("predictor_rank_", "n_components_", "coef_", "decomposition_"):
        assert not hasattr(model, attr)
    with pytest.raises(ValueError, match="No positive predictor rank"):
        model.fit(np.ones_like(X), Y)
    with pytest.raises(ValueError, match="FixedRank or EPVRank"):
        PiPLSRegression(n_components=1, rank_selection=CVRank()).fit(X, Y)
    with pytest.raises(TypeError, match="predictor_rank"):
        PiPLSRegression(n_components=1, predictor_rank=2, rank_selection=FixedRank(2)).fit(X, Y)


def test_epv_uses_one_predictor_decomposition(monkeypatch: pytest.MonkeyPatch) -> None:
    import pipls.regression as regression

    X, Y = _data()
    original = regression._decompose_predictors
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs["predictor_rank"])
        return original(*args, **kwargs)

    monkeypatch.setattr(regression, "_decompose_predictors", counted)
    model = PiPLSRegression(n_components=1, rank_selection=EPVRank(5)).fit(X, Y)
    assert calls == [10]
    assert model.predictor_rank_ == 10


def test_pipeline_cv_resolves_epv_in_each_training_partition() -> None:
    X, Y = _data()
    model = make_pipeline(
        StandardScaler(), PiPLSRegression(n_components=1, rank_selection=EPVRank(5))
    )
    splits = [(np.arange(28), np.arange(28, 46)), (np.arange(36), np.arange(36, 46))]
    results = cross_validate(model, X, Y, cv=splits, return_estimator=True, error_score="raise")
    assert [e[-1].predictor_rank_ for e in results["estimator"]] == [6, 8]


def test_support_warning_uses_realized_rank() -> None:
    X, Y = _data()
    with pytest.warns(PredictorRankSupportWarning):
        PiPLSRegression(n_components=1, rank_selection=EPVRank(1.1)).fit(X[:10], Y[:10])
    with warnings.catch_warnings():
        warnings.simplefilter("error", PredictorRankSupportWarning)
        PiPLSRegression(n_components=1, rank_selection=EPVRank(1.1, 2)).fit(X[:10], Y[:10])


def test_search_inherits_or_overrides_rank_rule_without_mutating_template() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=1, rank_selection=EPVRank(5))
    inherited = PiPLSSearchCV(estimator=model).fit(X, Y)
    assert inherited.component_path_.epv_parameters == (5.0, None)
    overridden = PiPLSSearchCV(estimator=model, rank_selection=FixedRank(2)).fit(X, Y)
    assert overridden.component_path_.predictor_rank_policy == "fixed"
    assert overridden.fit_selected(X, Y).predictor_rank_ == 2
    assert model.rank_selection.samples_per_rank == 5
    assert not hasattr(model, "predictor_rank_")
    fixed = PiPLSSearchCV(
        estimator=PiPLSRegression(n_components=1, rank_selection=FixedRank(2))
    ).fit(X, Y)
    assert fixed.fit_selected(X, Y).predictor_rank_ == 2


@pytest.mark.parametrize("solver", ["full", "randomized"])
def test_epv_recalculates_numerical_rank_between_fits(solver: str) -> None:
    X, Y = _data()
    X[:28, 2:] = X[:28, :1]
    model = PiPLSRegression(n_components=2, rank_selection=EPVRank(5), svd_solver=solver)
    assert model.fit(X, Y).predictor_rank_ == 10
    assert model.fit(X[:28], Y[:28]).predictor_rank_ == 2
    assert model.decomposition_.predictor_numerical_rank_is_exact == (solver == "full")
    np.testing.assert_allclose(
        model.predict(X[:28]),
        PiPLSRegression(n_components=2, rank_selection=FixedRank(2), svd_solver=solver)
        .fit(X[:28], Y[:28]).predict(X[:28]),
        atol=1e-10,
    )


def test_epv_uses_transformed_feature_count_and_algebraic_cap() -> None:
    from sklearn.decomposition import PCA

    X, Y = _data()
    pipe = make_pipeline(PCA(n_components=2), PiPLSRegression(n_components=1))
    pipe.fit(X, Y)
    assert pipe[-1].predictor_rank_ == 2
    # ceil(3 / 1.1) = 3, but a centered three-row block has rank at most two.
    with pytest.warns(PredictorRankSupportWarning):
        model = PiPLSRegression(n_components=1, rank_selection=EPVRank(1.1)).fit(X[:3], Y[:3])
    assert model.predictor_rank_ == 2
