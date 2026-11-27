"""Native validation evidence extraction (N18)."""

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GroupKFold, LeaveOneOut, RepeatedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import CVRank, EPVRank, FixedComponents, FixedRank
from pipls.validation import PiPLSOOFReport


@pytest.fixture
def data():
    rng = np.random.default_rng(18)
    X = rng.normal(size=(30, 6))
    return X, X[:, :2] + rng.normal(size=(30, 2))


def native(estimator, X, y, cv, **kwargs):
    return cross_validate(
        estimator, X, y, cv=cv, return_estimator=True, return_indices=True,
        scoring=neg_response_standardized_mse, error_score="raise", **kwargs,
    )


@pytest.mark.parametrize("rule", [FixedRank(2), EPVRank(5), CVRank([1, 2])])
def test_native_nested_equivalence(data, rule, monkeypatch):
    X, y = data
    search = PiPLSSearchCV(
        estimator=make_pipeline(StandardScaler(), PiPLSRegression(n_components=1)),
        rank_selection=rule, component_selection=FixedComponents(1), cv=3,
    )
    cv = RepeatedKFold(n_splits=3, n_repeats=2, random_state=18)
    from sklearn.base import clone

    splits = tuple(cv.split(X, y))
    reference = [clone(search).fit(X[a], y[a]) for a, _ in splits]
    predictions = [model.predict(X[b]) for model, (a, b) in zip(reference, splits, strict=True)]
    results = native(search, X, y, cv)

    def forbidden(*args, **kwargs):
        pytest.fail("Report construction must not fit or split.")

    monkeypatch.setattr(PiPLSRegression, "fit", forbidden)
    monkeypatch.setattr(PiPLSSearchCV, "fit", forbidden)
    monkeypatch.setattr(RepeatedKFold, "split", forbidden)
    report = PiPLSOOFReport.from_cv_results(results, X, y, cv=cv)
    np.testing.assert_allclose(report.fold_mse, -results["test_score"])
    assert report.repetition_ids == (0, 0, 0, 1, 1, 1)
    assert report.validation_kind == "nested"
    for actual, fitted, prediction, (train, _) in zip(
        report.fold_results, reference, predictions, splits, strict=True,
    ):
        np.testing.assert_allclose(actual.predictions, prediction)
        assert actual.predictor_rank == fitted.best_estimator_.steps[-1][1].predictor_rank_
        assert actual.n_components == fitted.selection_.n_components
        assert actual.estimator is None
        np.testing.assert_allclose(actual.response_scale, y[train].std(axis=0, ddof=1))
        for (a, b), (c, d) in zip(actual.inner_splits, fitted.cv_splits_, strict=True):
            np.testing.assert_array_equal(a, train[c])
            np.testing.assert_array_equal(b, train[d])


def test_partial_singleton_and_retention(data):
    X, y = data
    y = y[:, 0]
    model = PiPLSRegression(n_components=1, rank_selection=FixedRank(2))
    splits = tuple(LeaveOneOut().split(X))[:3]
    results = native(model, X, y, splits)
    del results["test_score"]
    report = PiPLSOOFReport.from_cv_results(results, X, y, return_estimator=True)
    assert report.fold_r2 == (None, None, None)
    assert np.isnan(report.oof_predictions[3:]).all()
    assert report.validation_kind == "ordinary"
    assert report.fold_results[0].estimator is results["estimator"][0]


def test_malformed_native_results(data):
    X, y = data
    model = PiPLSRegression(n_components=1, rank_selection=FixedRank(2))
    results = native(model, X, y, 3)
    with pytest.raises(ValueError, match="estimator and indices"):
        PiPLSOOFReport.from_cv_results({}, X, y)
    with pytest.raises(ValueError, match="aligned"):
        PiPLSOOFReport.from_cv_results(dict(results, estimator=[]), X, y)
    for bad in ([0, 0], [-1], [len(X)], [0.5], []):
        indices = dict(results["indices"], train=[bad, *results["indices"]["train"][1:]])
        with pytest.raises(ValueError):
            PiPLSOOFReport.from_cv_results(dict(results, indices=indices), X, y)
    with pytest.raises(NotFittedError):
        PiPLSOOFReport.from_cv_results(
            dict(results, estimator=[model, *results["estimator"][1:]]), X, y,
        )
    with pytest.raises(ValueError, match="repetition count"):
        PiPLSOOFReport.from_cv_results(results, X, y, cv=RepeatedKFold(n_repeats=2))


def test_group_checks_and_mixed_evidence(data):
    X, y = data
    groups = np.arange(len(X)) // 3
    model = PiPLSRegression(n_components=1, rank_selection=FixedRank(2))
    cv = GroupKFold(3)
    results = native(model, X, y, cv, groups=groups)
    PiPLSOOFReport.from_cv_results(results, X, y, groups=groups)
    with pytest.raises(ValueError, match="groups overlap"):
        PiPLSOOFReport.from_cv_results(results, X, y, groups=np.zeros(len(X)))
    search = PiPLSSearchCV(rank_selection=FixedRank(2), cv=3)
    nested = native(search, X, y, list(cv.split(X, y, groups)))
    with pytest.raises(ValueError, match="mix nested and ordinary"):
        PiPLSOOFReport.from_cv_results(
            dict(results, estimator=[nested["estimator"][0], *results["estimator"][1:]]),
            X, y,
        )


def test_native_grouped_nested(data):
    from sklearn import config_context

    X, y = data
    groups = np.arange(len(X)) // 3
    search = PiPLSSearchCV(rank_selection=FixedRank(2), cv=GroupKFold(3))
    cv = GroupKFold(3)
    with config_context(enable_metadata_routing=True):
        search.set_fit_request(groups=True)
        results = native(search, X, y, cv, params={"groups": groups})
    report = PiPLSOOFReport.from_cv_results(results, X, y, groups=groups)
    for fold in report.fold_results:
        for a, b in fold.inner_splits:
            assert not np.intersect1d(groups[a], groups[b]).size


def test_native_pipeline_and_alternative_scoring(data):
    X, y = data
    model = make_pipeline(
        StandardScaler(), PiPLSRegression(n_components=1, rank_selection=FixedRank(2)),
    )
    results = cross_validate(
        model, X, y, cv=3, return_estimator=True, return_indices=True,
        scoring="r2", error_score="raise",
    )
    report = PiPLSOOFReport.from_cv_results(results, X, y)
    np.testing.assert_allclose(report.fold_r2, results["test_score"])
    for fold in report.fold_results:
        residual = (y[fold.validation_indices] - fold.predictions) / fold.response_scale
        np.testing.assert_allclose(fold.mse, np.mean(residual ** 2))


def test_obsolete_execution_interface_removed():
    from pipls import _cv_engine, validation

    assert not hasattr(validation, "oof_report")
    assert not hasattr(_cv_engine, "_evaluate_validation_folds")
    assert not hasattr(_cv_engine, "_fit_predict_split")


def test_native_stochastic_splits_and_pandas_row_order(data, monkeypatch):
    import pandas as pd
    from sklearn.model_selection import KFold

    X, y = data
    # Nonconsecutive and reversed labels ensure indexing remains positional.
    index = np.arange(len(X))[::-1] * 10 + 7
    frame = pd.DataFrame(X, index=index, columns=[f"x{i}" for i in range(X.shape[1])])
    targets = pd.DataFrame(y, index=index, columns=["a", "b"])
    cv = KFold(3, shuffle=True, random_state=np.random.RandomState(22))
    model = make_pipeline(
        StandardScaler(), PiPLSRegression(n_components=1, rank_selection=FixedRank(2)),
    )
    results = native(model, frame, targets, cv)
    predictions = [
        fitted.predict(frame.iloc[test])
        for fitted, test in zip(results["estimator"], results["indices"]["test"], strict=True)
    ]

    def forbidden(*args, **kwargs):
        pytest.fail("Report construction must not fit or replay a stochastic splitter.")

    monkeypatch.setattr(KFold, "split", forbidden)
    monkeypatch.setattr(PiPLSRegression, "fit", forbidden)
    monkeypatch.setattr(StandardScaler, "fit", forbidden)
    report = PiPLSOOFReport.from_cv_results(results, frame, targets, cv=cv)
    assert report.repetition_ids is None
    np.testing.assert_allclose(report.fold_mse, -results["test_score"])
    for fold, train, test, expected in zip(
        report.fold_results, results["indices"]["train"], results["indices"]["test"],
        predictions, strict=True,
    ):
        np.testing.assert_array_equal(fold.train_indices, train)
        np.testing.assert_array_equal(fold.validation_indices, test)
        np.testing.assert_allclose(fold.predictions, expected)
        np.testing.assert_allclose(fold.response_scale, y[train].std(axis=0, ddof=1))


def test_native_partial_fit_failure_is_not_silently_omitted(data):
    from sklearn.exceptions import FitFailedWarning

    X, y = data
    model = PiPLSRegression(n_components=1, rank_selection=FixedRank(2))
    splits = [(np.arange(20), np.arange(20, 30)), (np.array([0]), np.arange(1, 30))]
    with pytest.warns(FitFailedWarning):
        results = cross_validate(
            model, X, y, cv=splits, return_estimator=True, return_indices=True,
            scoring=neg_response_standardized_mse, error_score=np.nan,
        )
    assert np.isfinite(results["test_score"][0])
    assert np.isnan(results["test_score"][1])
    with pytest.raises(NotFittedError):
        PiPLSOOFReport.from_cv_results(results, X, y)


def test_native_repetition_metadata_for_explicit_splits(data):
    X, y = data
    cv = RepeatedKFold(n_splits=3, n_repeats=2, random_state=7)
    splits = tuple(cv.split(X, y))
    model = PiPLSRegression(n_components=1, rank_selection=FixedRank(2))
    results = native(model, X, y, splits)
    ordinary = PiPLSOOFReport.from_cv_results(results, X, y)
    assert ordinary.repetition_ids is None
    report = PiPLSOOFReport.from_cv_results(results, X, y, repetition_ids=[0, 0, 0, 1, 1, 1])
    inferred = PiPLSOOFReport.from_cv_results(results, X, y, cv=cv)
    np.testing.assert_allclose(report.repetition_mse, inferred.repetition_mse)
    with pytest.raises(ValueError, match="validate every observation once"):
        PiPLSOOFReport.from_cv_results(results, X, y, repetition_ids=[0, 1, 0, 1, 1, 0])
