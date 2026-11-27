"""Public standalone OOF reporting (N09)."""

import pickle
from dataclasses import replace

import numpy as np
import pytest
from sklearn.model_selection import GroupKFold, LeaveOneOut, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.selection import EPVRank, FixedComponents, FixedRank, RankSearch
from tests.native_validation import native_report


@pytest.fixture
def data():
    rng = np.random.default_rng(909)
    X = rng.normal(size=(31, 6))
    y = X @ rng.normal(size=(6, 2)) + rng.normal(size=(31, 2))
    return X, y


@pytest.mark.parametrize("rule", [FixedRank(2), EPVRank(5), RankSearch([1, 2])])
def test_public_nested_repeated_oof(data, rule):
    X, y = data
    search = PiPLSSearchCV(
        rank_selection=rule, component_selection=FixedComponents(1), cv=3,
        estimator=make_pipeline(
            StandardScaler(), PiPLSRegression(n_components=1, predictor_rank=1),
        ),
    )
    outer_cv = RepeatedKFold(n_splits=3, n_repeats=2, random_state=9)
    report = native_report(search, X, y, cv=outer_cv, return_estimator=True)
    assert report.validation_kind == "nested"
    assert not hasattr(search, "best_estimator_")
    assert report.repetition_ids == (0, 0, 0, 1, 1, 1)
    np.testing.assert_array_equal(report.oof_prediction_counts, 2)
    expected_mse = []
    weights = []
    for fold in report.fold_results:
        train, test = fold.train_indices, fold.validation_indices
        assert fold.selection is not None
        assert fold.estimator is not None
        np.testing.assert_allclose(fold.predictions, fold.estimator.predict(X[test]))
        expected_mse.append(np.mean(((y[test] - fold.predictions) / fold.response_scale) ** 2))
        weights.append(len(test))
        for inner_train, inner_test in fold.inner_splits:
            assert np.isin(inner_train, train).all()
            assert np.isin(inner_test, train).all()
            assert not np.intersect1d(inner_test, test).size
    np.testing.assert_allclose(report.fold_mse, expected_mse)
    assert report.mean_fold_mse == pytest.approx(np.mean(expected_mse))
    assert report.std_fold_mse == pytest.approx(np.std(expected_mse))
    assert report.weighted_fold_mse == pytest.approx(np.average(expected_mse, weights=weights))
    assert report.mean_fold_r2 == pytest.approx(np.mean(report.fold_r2))
    assert report.std_fold_r2 == pytest.approx(np.std(report.fold_r2))
    for i in range(2):
        a, b = 3 * i, 3 * (i + 1)
        assert report.repetition_mse[i] == pytest.approx(
            np.average(expected_mse[a:b], weights=weights[a:b])
        )
        assert report.repetition_r2[i] == pytest.approx(np.mean(report.fold_r2[a:b]))
    restored = pickle.loads(pickle.dumps(report))
    np.testing.assert_allclose(restored.oof_predictions, report.oof_predictions)
    assert not restored.oof_predictions.flags.writeable
    assert not restored.fold_mse.flags.writeable


def test_selected_configuration_is_cloned_without_reselection(data):
    X, y = data
    search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=3).fit(X, y)
    before = pickle.dumps(search)
    report = native_report(search.best_estimator_, X, y, cv=search.cv_splits_)
    assert report.validation_kind == "ordinary"
    assert report.repetition_ids is None
    assert report.repetition_mse is None
    assert report.repetition_r2 is None
    assert all(f.selection is None and not f.inner_splits for f in report.fold_results)
    assert all(f.estimator is None for f in report.fold_results)
    assert all(
        f.predictor_rank == search.best_estimator_.predictor_rank_
        and f.rank_policy_description is None for f in report.fold_results
    )
    assert pickle.dumps(search) == before


def test_explicit_repetitions_and_invalid_membership(data):
    X, y = data
    model = PiPLSRegression(predictor_rank=2, n_components=1)
    splits = tuple(RepeatedKFold(n_splits=3, n_repeats=2, random_state=9).split(X))
    ids = (4, 4, 4, 7, 7, 7)
    report = native_report(model, X, y, cv=splits, repetition_ids=ids)
    assert report.repetition_ids == ids
    assert len(report.repetition_mse) == 2
    with pytest.raises(ValueError, match="every observation once"):
        replace(report, repetition_ids=(0, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError, match="agree with fold evidence"):
        replace(report, oof_prediction_counts=np.ones(len(X), dtype=int))
    with pytest.raises(ValueError, match="At least one fold"):
        replace(report, fold_results=())


def test_partial_singleton_coverage_preserves_undefined_scores(data):
    X, y = data
    model = PiPLSRegression(predictor_rank=2, n_components=1)
    report = native_report(model, X, y, cv=tuple(LeaveOneOut().split(X))[:3])
    assert report.fold_r2 == (None, None, None)
    assert report.mean_fold_r2 is None and report.std_fold_r2 is None
    assert not report.has_complete_oof_coverage
    assert np.isnan(report.oof_predictions[3:]).all()
    assert report.pooled_oof_r2 is not None


def test_grouped_nested_reporting(data):
    X, y = data
    groups = np.arange(len(X)) // 3
    search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=GroupKFold(3))
    report = native_report(search, X, y, cv=GroupKFold(3), groups=groups)
    for fold in report.fold_results:
        assert not np.intersect1d(groups[fold.train_indices], groups[fold.validation_indices]).size
        for a, b in fold.inner_splits:
            assert not np.intersect1d(groups[a], groups[b]).size


def test_reject_nonpredictive_and_externally_preprocessed_search(data):
    X, y = data
    # Construct native evidence with a scorer that does not require prediction,
    # so the report constructor itself rejects unsupported fitted objects.
    from sklearn.model_selection import cross_validate

    from pipls.validation import OOFReport

    for estimator, error, message in (
        (PiPLSSearchCV(refit=False), ValueError, "refit=True"),
        (make_pipeline(StandardScaler(), PiPLSSearchCV()), ValueError, "inside the search"),
        (StandardScaler(), TypeError, "PiPLS regression"),
    ):
        results = cross_validate(
            estimator, X, y, cv=3, scoring=lambda *args: 0.0,
            return_estimator=True, return_indices=True, error_score="raise",
        )
        with pytest.raises(error, match=message):
            OOFReport.from_cv_results(results, X, y)
