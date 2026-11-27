"""Candidate configuration and fold-local rank evidence during the N04 migration."""

from __future__ import annotations

import pickle
import warnings
from dataclasses import replace

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression, PiPLSSearchCV, PredictorRankSupportWarning
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import BestScore, EPVRank, MinimumCVMSE, RankSearch
from tests.native_validation import native_report


def _data():
    rng = np.random.default_rng(486)
    X = rng.normal(size=(46, 14))
    y = X @ rng.normal(size=(14, 8)) + 0.1 * rng.normal(size=(46, 8))
    return X, y


def _splits():
    return [(np.arange(28), np.arange(28, 46)), (np.arange(36), np.arange(36, 46))]


@pytest.mark.parametrize("pipeline", [False, True])
def test_epv_search_matches_independent_fold_fits(pipeline):
    X, y = _data()
    regression = PiPLSRegression(n_components=1, predictor_rank=1)
    template = make_pipeline(StandardScaler(), regression) if pipeline else regression
    prefix = "piplsregression__" if pipeline else ""
    splits = _splits()
    search = PiPLSSearchCV(estimator=template, rank_selection=EPVRank(5), cv=splits).fit(X, y)
    path = search.component_path_
    np.testing.assert_array_equal(path.n_components, np.arange(1, 9))
    assert path.predictor_rank.tolist() == [None] * 8
    assert path.rank_policy_description == "EPVRank(samples_per_rank=5.0, max_rank=None)"
    assert search.search_is_exhaustive_
    assert search.max_predictor_rank_ == 14
    np.testing.assert_array_equal(
        path.split_predictor_ranks, np.maximum(path.n_components[:, None], [6, 8])
    )
    for row, h in enumerate(path.n_components):
        for k, (train, validation) in enumerate(splits):
            rank = max(int(h), [6, 8][k])
            reference = clone(template).set_params(**{
                prefix + "n_components": int(h), prefix + "predictor_rank": rank,
            })
            reference.fit(X[train], y[train])
            score = neg_response_standardized_mse(reference, X[validation], y[validation])
            assert search.cv_results_[f"split{k}_test_score"][row] == pytest.approx(score)
            assert search.cv_results_[f"split{k}_predictor_rank"][row] == rank
        assert search.cv_results_["rank_policy_description"][row] == path.rank_policy_description
        assert search.cv_results_["refit_predictor_rank"][row] == 10
    # Each cv_results_ column remains one-dimensional (DataFrame-compatible).
    assert all(np.ndim(column) == 1 for column in search.cv_results_.values())
    selection = search.select(n_components=3)
    assert selection.predictor_rank is None
    assert selection.split_predictor_ranks == (6, 8)
    assert search.select(component_selection=BestScore()).predictor_rank is None
    minimum = search.select(component_selection=MinimumCVMSE()).reference_minimum
    assert minimum.rank_policy_description == path.rank_policy_description
    assert minimum.search_fit_id == selection.search_fit_id == path.search_fit_id
    assert selection.refit_predictor_rank == 10
    assert search.best_params_ == {
        prefix + "n_components": search.selection_.n_components, prefix + "predictor_rank": 10,
    }
    assert prefix + "predictor_rank" not in search.cv_results_["params"][0]
    assert isinstance(search.cv_results_["params"][0]["rank_selection"], EPVRank)
    with pytest.raises(ValueError, match="not an integer rank profile"):
        search.predictor_rank_profile(3)
    model = search.fit_selected(X, y, selection=selection)
    terminal = model[-1] if pipeline else model
    assert terminal.predictor_rank_ == 10
    assert terminal.predictor_rank == 10
    assert terminal.selection_ is selection
    assert regression.predictor_rank == 1
    assert not hasattr(regression, "predictor_rank_")

    # Ordinary CV retains the full-input rank; the smallest fold has <3 samples/rank.
    with pytest.warns(PredictorRankSupportWarning):
        report = native_report(
            model, X, y, cv=search.cv_splits_, n_jobs=search.n_jobs,
        )
    predictions = np.zeros_like(y)
    counts = np.zeros(len(X), dtype=int)
    for train, validation in splits:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PredictorRankSupportWarning)
            reference = clone(model).fit(X[train], y[train])
        predictions[validation] += reference.predict(X[validation])
        counts[validation] += 1
    covered = counts > 0
    np.testing.assert_allclose(
        report.oof_predictions[covered], predictions[covered] / counts[covered, None]
    )
    assert np.isnan(report.oof_predictions[~covered]).all()
    np.testing.assert_array_equal(report.oof_prediction_counts, counts)


def test_rank_evidence_is_immutable_and_pickle_stable():
    X, y = _data()
    search = PiPLSSearchCV(
        rank_selection=EPVRank(5, 7),
        cv=_splits(),
        component_selection=MinimumCVMSE([1, 2]),
    ).fit(X, y)
    selected = search.select(n_components=2)
    assert selected.rank_policy_description == "EPVRank(samples_per_rank=5.0, max_rank=7)"
    assert selected.split_predictor_ranks == (6, 7)
    assert selected.refit_predictor_rank == 7
    automatic = search.select()
    restored = pickle.loads(pickle.dumps(search))
    assert restored.select(n_components=2) == selected
    assert restored.fit_selected(X, y, selection=selected).selection_ == selected
    for path in (search.component_path_, restored.component_path_):
        assert not path.predictor_rank.flags.writeable
        assert not path.split_predictor_ranks.flags.writeable
    search.cv_results_["split0_predictor_rank"][:] = 99
    assert search.select(n_components=2) == selected
    with pytest.raises(ValueError, match="not compatible"):
        search.fit_selected(
            X, y, selection=replace(selected, rank_policy_description="Different policy")
        )
    with pytest.raises(ValueError, match="not compatible"):
        search.fit_selected(X, y, selection=replace(selected, split_predictor_ranks=(7, 7)))
    with pytest.raises(ValueError, match="not compatible"):
        search.fit_selected(X, y, selection=replace(selected, local_refit_rank=6))
    # Equal numerical evidence from another fit is not the same selection origin.
    other = clone(search).fit(X, y)
    foreign = other.select(n_components=2)
    assert foreign.search_fit_id != selected.search_fit_id
    assert replace(foreign, search_fit_id=selected.search_fit_id) == selected
    with pytest.raises(ValueError, match="different fit"):
        search.fit_selected(X, y, selection=foreign)
    # Neither public fitted configurations nor mutable result params own the refit rule.
    search.rank_selection.set_params(samples_per_rank=10)
    search.rank_selection_.set_params(samples_per_rank=10)
    search.component_selection_.set_params(
        candidates=[3 - automatic.n_components], relative_tolerance=100.0
    )
    search.cv_results_["params"][0]["rank_selection"].set_params(samples_per_rank=10)
    search.best_params_["predictor_rank"] = 1
    assert search.select() == automatic
    assert search.fit_selected(X, y, selection=selected).predictor_rank_ == 7
    # Manual refit resolves the saved policy on the new input.
    assert search.fit_selected(X[:28], y[:28], selection=selected).predictor_rank_ == 6
    search.fit(X, y)
    with pytest.raises(ValueError, match="different fit"):
        search.fit_selected(X, y, selection=selected)


def test_integer_candidates_have_the_same_realized_rank_evidence():
    X, y = _data()
    search = PiPLSSearchCV(
        rank_selection=RankSearch([2, 3, 4]),
        component_selection=MinimumCVMSE([1, 2]),
        cv=_splits(),
    ).fit(X, y)
    for k in range(2):
        np.testing.assert_array_equal(
            search.cv_results_[f"split{k}_predictor_rank"], search.cv_results_["predictor_rank"]
        )
    path = search.component_path_
    assert path.rank_policy_description is None
    np.testing.assert_array_equal(
        search.cv_results_["refit_predictor_rank"], search.cv_results_["predictor_rank"]
    )
    np.testing.assert_array_equal(
        path.split_predictor_ranks, np.repeat(path.predictor_rank[:, None], 2, axis=1)
    )
    profile = search.predictor_rank_profile(2)
    assert profile.selection == search.select(n_components=2)
    restored = pickle.loads(pickle.dumps(profile))
    assert restored.selection == profile.selection
    assert profile.search_fit_id == path.search_fit_id
    assert not restored.split_predictor_ranks.flags.writeable
    np.testing.assert_array_equal(restored.split_predictor_ranks, profile.split_predictor_ranks)


class _RefitRankDrop(TransformerMixin, BaseEstimator):
    """A preprocessing rule whose eventual refit has fewer available features."""

    def fit(self, X, y=None):
        self.width_ = 2 if len(X) == 46 else 8
        return self

    def transform(self, X):
        return X[:, :self.width_]


@pytest.mark.parametrize("epv", [False, True])
def test_domain_accounts_for_refit_preprocessing(epv):
    X, y = _data()
    regression = PiPLSRegression(
        n_components=1, predictor_rank=1
    )
    template = make_pipeline(_RefitRankDrop(), regression)
    search = PiPLSSearchCV(
        estimator=template, rank_selection=EPVRank(5) if epv else RankSearch(), cv=_splits(),
        refit=False,
    ).fit(X, y)
    assert search.max_predictor_rank_ == 2
    np.testing.assert_array_equal(search.component_path_.n_components, [1, 2])
    if epv:
        np.testing.assert_array_equal(
            search.component_path_.split_predictor_ranks, [[6, 8], [6, 8]]
        )
    selected = search.select(n_components=2)
    assert selected.refit_predictor_rank == 2
    assert not hasattr(search, "best_estimator_")
    assert search.best_params_["piplsregression__predictor_rank"] == 2
    model = search.fit_selected(X, y, selection=selected)
    assert model[-1].predictor_rank_ == 2
    with pytest.raises(ValueError, match="component_selection.candidates values must lie"):
        search.set_params(component_selection=MinimumCVMSE([3])).fit(X, y)
    assert not hasattr(search, "component_path_")


def test_epv_fold_numerical_rank_is_not_frozen_at_common_minimum():
    X, y = _data()
    X[:28, 2:] = X[:28, :1]
    search = PiPLSSearchCV(
        rank_selection=EPVRank(5),
        cv=_splits(),
    ).fit(X, y)
    assert search.max_predictor_rank_ == 2
    np.testing.assert_array_equal(search.component_path_.split_predictor_ranks, [[2, 8], [2, 8]])
    assert search.fit_selected(X, y, selection=search.select(n_components=2)).predictor_rank_ == 10
