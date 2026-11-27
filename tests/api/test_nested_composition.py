"""Native scikit-learn composition, without a package-owned outer loop (N07)."""

import pickle

import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RepeatedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import CVRank, EPVRank, FixedRank, MinimumCVMSE


@pytest.fixture
def data():
    rng = np.random.default_rng(1707)
    X = rng.normal(size=(36, 9))
    y = X @ rng.normal(size=(9, 3)) + rng.normal(size=(36, 3))
    return X, y


@pytest.mark.parametrize("rule", [FixedRank(4), EPVRank(5), CVRank([3, 4])])
@pytest.mark.parametrize("pipeline", [False, True])
def test_native_nested_cv_matches_reference(data, rule, pipeline):
    X, y = data
    template = PiPLSRegression(n_components=1)
    if pipeline:
        template = make_pipeline(StandardScaler(), template)
    search = PiPLSSearchCV(
        estimator=template, rank_selection=rule,
        component_selection=MinimumCVMSE(candidates=[1, 2]), cv=3,
    )
    splits = list(KFold(3, shuffle=True, random_state=7).split(X))
    result = cross_validate(
        search, X, y, cv=splits, scoring=neg_response_standardized_mse,
        return_estimator=True, error_score="raise",
    )
    predictions = cross_val_predict(search, X, y, cv=splits)
    for k, (train, test) in enumerate(splits):
        reference = clone(search).fit(X[train], y[train])
        fitted = result["estimator"][k]
        expected = reference.predict(X[test])
        np.testing.assert_allclose(predictions[test], expected)
        np.testing.assert_allclose(fitted.predict(X[test]), expected)
        assert fitted.selection_ == reference.selection_
        scale = y[train].std(axis=0, ddof=1)
        expected_score = -np.mean(((y[test] - expected) / scale) ** 2)
        assert result["test_score"][k] == pytest.approx(expected_score)
        assert fitted.score(X[test], y[test]) == pytest.approx(expected_score)
        for inner_train, inner_test in fitted.cv_splits_:
            assert not np.intersect1d(train[inner_train], test).size
            assert not np.intersect1d(train[inner_test], test).size
        if isinstance(rule, EPVRank):
            assert fitted.selection_.split_predictor_ranks == (4, 4, 4)
            terminal = fitted.best_estimator_
            if pipeline:
                terminal = terminal.steps[-1][1]
            assert terminal.predictor_rank_ == 5
    assert not hasattr(search, "best_estimator_")


@pytest.mark.parametrize("routing", [False, True])
def test_nested_groups(data, routing):
    X, y = data
    groups = np.repeat(np.arange(12), 3)
    outer = GroupKFold(3)
    search = PiPLSSearchCV(rank_selection=FixedRank(3), cv=GroupKFold(3))
    with config_context(enable_metadata_routing=routing):
        if routing:
            search.set_fit_request(groups=True)
        kwargs = {"params": {"groups": groups}}
        if not routing:
            kwargs["groups"] = groups
        result = cross_validate(
            search, X, y, cv=outer, return_estimator=True, error_score="raise", **kwargs,
        )
    for fitted, (train, test) in zip(result["estimator"], outer.split(X, y, groups), strict=True):
        assert not np.intersect1d(groups[train], groups[test]).size
        for inner_train, inner_test in fitted.cv_splits_:
            assert not np.intersect1d(groups[train[inner_train]], groups[train[inner_test]]).size


def test_split_provenance_is_defensive(data):
    X, y = data
    search = PiPLSSearchCV(cv=3)
    with pytest.raises(NotFittedError):
        _ = search.cv_splits_
    search.fit(X, y)
    restored = pickle.loads(pickle.dumps(search))
    for fitted in (search, restored):
        train = fitted.cv_splits_[0][0]
        original = train.copy()
        assert not train.flags.writeable
        train.setflags(write=True)
        train[:] = 0
        np.testing.assert_array_equal(fitted.cv_splits_[0][0], original)


def test_group_overlap_and_nonlocal_indices_rejected(data):
    X, y = data
    groups = np.repeat(np.arange(12), 3)
    with pytest.raises(ValueError, match="groups overlap"):
        PiPLSSearchCV(cv=[(np.arange(1, 36), [0])]).fit(X, y, groups=groups)
    full_splits = list(KFold(3).split(X))
    with pytest.raises(ValueError, match="outside"):
        PiPLSSearchCV(cv=full_splits).fit(X[:24], y[:24])


def test_repeated_outer_scores_and_exact_split_reuse(data):
    X, y = data
    search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=3)
    outer = RepeatedKFold(n_splits=3, n_repeats=2, random_state=8)
    result = cross_validate(search, X, y, cv=outer, error_score="raise")
    assert result["test_score"].shape == (6,)
    assert np.isfinite(result["test_score"]).all()
    search.fit(X, y)
    predictions = cross_val_predict(search.best_estimator_, X, y, cv=search.cv_splits_)
    for train, test in search.cv_splits_:
        expected = clone(search.best_estimator_).fit(X[train], y[train]).predict(X[test])
        np.testing.assert_allclose(predictions[test], expected)
