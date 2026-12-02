"""N05: compositional search-rule ownership and selection dispatch."""

from dataclasses import replace

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.selection import BestScore, EPVRank, FixedComponents, FixedRank, MinimumCVMSE, RankSearch


@pytest.fixture
def data():
    rng = np.random.default_rng(420)
    X = rng.normal(size=(46, 14))
    return X, X @ rng.normal(size=(14, 8)) + rng.normal(size=(46, 8))


def test_default_rules(data):
    X, y = data
    search = PiPLSSearchCV(cv=5).fit(X, y)
    assert isinstance(search.rank_selection_, RankSearch)
    assert search.rank_selection_.search_method == "exhaustive"
    assert search.rank_selection is None
    assert isinstance(search.component_selection_, MinimumCVMSE)
    assert search.select() == search.select(component_selection=MinimumCVMSE())
    assert search.fit_selected(X, y).predictor_rank_ == search.selection_.predictor_rank
    explicit = clone(search).set_params(rank_selection=RankSearch()).fit(X, y)
    for key in ("n_components", "predictor_rank"):
        np.testing.assert_array_equal(search.cv_results_[key], explicit.cv_results_[key])
    np.testing.assert_allclose(
        search.cv_results_["mean_test_score"], explicit.cv_results_["mean_test_score"],
        rtol=1e-12, atol=1e-14,
    )
    assert search.best_params_ == explicit.best_params_
    np.testing.assert_allclose(search.predict(X), explicit.predict(X))


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("rule", [FixedRank(9), EPVRank(5), RankSearch([4, 6, 9])])
def test_search_override_and_refit(data, pipeline, rule):
    X, y = data
    template = PiPLSRegression(n_components=1, predictor_rank=3)
    estimator = make_pipeline(StandardScaler(), template) if pipeline else template
    search = PiPLSSearchCV(
        estimator=estimator, rank_selection=rule,
        component_selection=FixedComponents(2), cv=5,
    )
    copied = clone(search).fit(X, y)
    selected = copied.select()
    assert selected.n_components == 2
    fitted = copied.fit_selected(X, y)
    terminal = fitted[-1] if pipeline else fitted
    assert template.predictor_rank == 3
    assert not hasattr(template, "predictor_rank_")
    if isinstance(rule, EPVRank):
        assert terminal.predictor_rank == 10
        assert terminal.predictor_rank_ == 10
        assert selected.split_predictor_ranks == (8,) * 5
    else:
        assert terminal.predictor_rank == selected.predictor_rank
        assert terminal.predictor_rank_ == selected.predictor_rank


def test_configured_component_rule_dispatch(data):
    X, y = data
    rule = MinimumCVMSE(relative_tolerance=100.0)
    search = PiPLSSearchCV(rank_selection=FixedRank(9), component_selection=rule, cv=5).fit(X, y)
    expected = search.select(component_selection=MinimumCVMSE(relative_tolerance=100.0))
    assert search.select() == expected
    assert search.fit_selected(X, y).selection_ == expected
    rule.set_params(relative_tolerance=0.0)
    assert search.select() == expected
    search.set_params(component_selection=BestScore()).fit(X, y)
    assert search.select() == search.select(component_selection=BestScore())


def test_singleton_rank_search_has_optimization_evidence(data):
    X, y = data
    search = PiPLSSearchCV(
        rank_selection=RankSearch([9]), component_selection=FixedComponents(2), cv=5
    ).fit(X, y)
    assert search.select().predictor_rank_policy == "cv"
    assert search.predictor_rank_profile(2).predictor_rank.tolist() == [9]


@pytest.mark.parametrize("factory", [BestScore, MinimumCVMSE])
def test_post_search_subset_preserves_provenance(data, factory, monkeypatch):
    X, y = data
    search = PiPLSSearchCV(
        rank_selection=FixedRank(9),
        component_selection=MinimumCVMSE([1, 2, 3]),
        refit=False,
    ).fit(X, y)
    with monkeypatch.context() as guard:
        def forbid_fit(*args, **kwargs):
            pytest.fail("Selection must not fit an estimator")

        guard.setattr(PiPLSRegression, "fit", forbid_fit)
        selected = search.select(component_selection=factory([3, 2]))
        assert selected.n_components in (2, 3)
        assert selected.component_candidates == (2, 3)
        with pytest.raises(ValueError, match="not evaluated"):
            search.select(component_selection=factory([4]))
    fitted = search.fit_selected(X, y, selection=selected)
    assert fitted.selection_ is selected
    with pytest.raises(ValueError, match="not compatible"):
        search.fit_selected(X, y, selection=replace(selected, component_candidates=(3, 2)))
    assert search.fit_selected(X, y).selection_ is search.selection_


def test_integer_candidates_normalized_before_domain_resolution(data):
    X, y = data
    ranks = [np.uint64(4), 2]
    counts = [np.uint64(2), 1]
    search = PiPLSSearchCV(
        rank_selection=RankSearch(ranks), component_selection=MinimumCVMSE(counts), cv=3
    )
    assert search.rank_selection.candidates is ranks
    assert search.component_selection.candidates is counts
    search.fit(X, y)
    np.testing.assert_array_equal(search.cv_results_["predictor_rank"], [2, 4, 2, 4])
    np.testing.assert_array_equal(search.cv_results_["n_components"], [1, 1, 2, 2])
    assert ranks == [4, 2]
    assert counts == [2, 1]
    # Neither unsigned wrapping nor conversion overflow may admit an infeasible rank.
    for invalid in (np.uint64(2**64 - 1), 2**64 + 1):
        search.set_params(rank_selection=RankSearch([1, invalid]))
        with pytest.raises(ValueError, match=r"rank_selection.candidates values must lie in"):
            search.fit(X, y)
