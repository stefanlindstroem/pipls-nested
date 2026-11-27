"""Primary fold evidence for the shared OOF engine (N08)."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneOut, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.selection import EPVRank, FixedComponents, FixedRank, RankSearch
from pipls.validation import _aggregate_fold_predictions
from tests.native_validation import assert_equivalent_selections, native_report


def _native_folds(*, template, X, y, splits, **kwargs):
    return native_report(template, X, y, cv=splits, **kwargs).fold_results


@pytest.fixture
def data():
    rng = np.random.default_rng(808)
    X = rng.normal(size=(36, 9))
    return X, X @ rng.normal(size=(9, 3)) + rng.normal(size=(36, 3))


@pytest.mark.parametrize("rule", [FixedRank(3), EPVRank(5), RankSearch([2, 3])])
@pytest.mark.parametrize("retain", [False, True])
def test_nested_fold_evidence(data, rule, retain):
    X, y = data
    search = PiPLSSearchCV(
        estimator=make_pipeline(
            StandardScaler(), PiPLSRegression(n_components=1, predictor_rank=1),
        ),
        rank_selection=rule, component_selection=FixedComponents(2), cv=3,
    )
    splits = tuple(KFold(3, shuffle=True, random_state=8).split(X))
    folds = _native_folds(
        template=search, X=X, y=y, splits=splits, n_jobs=1, return_estimator=retain,
    )
    for fold, (train, test) in zip(folds, splits, strict=True):
        fitted = clone(search).fit(X[train], y[train])
        prediction = fitted.predict(X[test])
        np.testing.assert_array_equal(fold.train_indices, train)
        np.testing.assert_array_equal(fold.validation_indices, test)
        np.testing.assert_allclose(fold.predictions, prediction)
        scale = y[train].std(axis=0, ddof=1)
        np.testing.assert_allclose(fold.response_scale, scale)
        assert fold.mse == pytest.approx(np.mean(((y[test] - prediction) / scale) ** 2))
        assert fold.r2 == pytest.approx(r2_score(y[test], prediction))
        assert_equivalent_selections(fold.selection, fitted.selection_)
        if retain:
            assert fold.selection == fold.estimator.selection_
        assert fold.predictor_rank == fitted.best_estimator_.steps[-1][1].predictor_rank_
        assert (fold.estimator is not None) == retain
        for (a, b), (ia, ib) in zip(fold.inner_splits, fitted.cv_splits_, strict=True):
            np.testing.assert_array_equal(a, train[ia])
            np.testing.assert_array_equal(b, train[ib])
        restored = pickle.loads(pickle.dumps(fold))
        assert restored.selection == fold.selection
        for array in (restored.predictions, restored.response_scale, restored.train_indices,
                      restored.validation_indices, *restored.inner_splits[0]):
            assert not array.flags.writeable
    assert not hasattr(search, "best_estimator_")


def test_repeated_report_retains_primary_evidence(data):
    X, y = data
    search = PiPLSSearchCV(
        rank_selection=EPVRank(5), component_selection=FixedComponents(2),
        cv=RepeatedKFold(n_splits=3, n_repeats=2, random_state=8),
    ).fit(X, y)
    report = native_report(
        search.fit_selected(X, y, selection=search.selection_),
        X, y, cv=search.cv_splits_, n_jobs=search.n_jobs,
    )
    assert len(report.fold_results) == 6
    expected = np.zeros_like(y)
    for fold in report.fold_results:
        expected[fold.validation_indices] += fold.predictions
        assert fold.predictor_rank == search.best_estimator_.predictor_rank_
        assert fold.rank_policy_description is None
    np.testing.assert_allclose(report.oof_predictions, expected / 2)
    np.testing.assert_array_equal(report.oof_prediction_counts, 2)
    restored = pickle.loads(pickle.dumps(report))
    assert not restored.fold_results[0].predictions.flags.writeable


@pytest.mark.parametrize("column", [False, True])
def test_singleton_and_partial_coverage(data, column):
    X, y = data
    y = y[:, :1] if column else y[:, 0]
    splits = tuple(LeaveOneOut().split(X))[:2]
    folds = _native_folds(
        template=PiPLSRegression(n_components=1, predictor_rank=2),
        X=X, y=y, splits=splits, n_jobs=1,
    )
    assert all(fold.r2 is None for fold in folds)
    predictions, counts = _aggregate_fold_predictions(y, folds)
    assert predictions.shape == y.shape
    np.testing.assert_array_equal(counts[:2], 1)
    np.testing.assert_array_equal(counts[2:], 0)
    assert np.isnan(predictions[2:]).all()


def test_grouped_fold_evidence(data):
    X, y = data
    groups = np.repeat(np.arange(12), 3)
    search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=GroupKFold(3))
    splits = tuple(GroupKFold(3).split(X, y, groups))
    folds = _native_folds(
        template=search, X=X, y=y, splits=splits, n_jobs=1, groups=groups,
    )
    for fold in folds:
        for a, b in fold.inner_splits:
            assert not np.intersect1d(groups[a], groups[b]).size


def test_parallel_and_serial_fold_evidence_agree(data):
    X, y = data
    splits = tuple(KFold(3).split(X))
    kwargs = dict(template=PiPLSRegression(n_components=1, predictor_rank=2),
                  X=X, y=y, splits=splits)
    serial = _native_folds(**kwargs, n_jobs=1)
    parallel = _native_folds(**kwargs, n_jobs=2)
    for a, b in zip(serial, parallel, strict=True):
        np.testing.assert_allclose(a.predictions, b.predictions)
        assert a.mse == pytest.approx(b.mse)
        assert not b.predictions.flags.writeable


def test_fold_evidence_rejects_invalid_records(data):
    from dataclasses import replace

    X, y = data
    folds = _native_folds(
        template=PiPLSRegression(n_components=1, predictor_rank=2),
        X=X, y=y, splits=tuple(KFold(3).split(X)), n_jobs=1,
    )
    fold = folds[0]
    with pytest.raises(ValueError, match="overlap"):
        replace(fold, train_indices=fold.validation_indices)
    with pytest.raises(ValueError, match="positive"):
        replace(fold, response_scale=np.zeros(3))
    with pytest.raises(ValueError, match="response_scale.*real-valued"):
        replace(fold, response_scale=fold.response_scale + 1j)
    with pytest.raises(ValueError, match="predictions.*real-valued"):
        replace(fold, predictions=fold.predictions + 1j)
    with pytest.raises(ValueError, match="align"):
        replace(fold, predictions=fold.predictions[:-1])
    with pytest.raises(ValueError, match="subsets"):
        replace(fold, inner_splits=((fold.train_indices, fold.validation_indices),))
