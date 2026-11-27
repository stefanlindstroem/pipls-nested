"""Native validation evidence extraction (N18)."""

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GroupKFold, KFold, LeaveOneOut, RepeatedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import EPVRank, FixedComponents, FixedRank, RankSearch
from pipls.validation import OOFReport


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


@pytest.mark.parametrize("rule", [FixedRank(2), EPVRank(5), RankSearch([1, 2])])
def test_native_nested_equivalence(data, rule, monkeypatch):
    X, y = data
    search = PiPLSSearchCV(
        estimator=make_pipeline(
            StandardScaler(), PiPLSRegression(n_components=1, predictor_rank=1),
        ),
        rank_selection=rule, component_selection=FixedComponents(1), cv=3,
    )
    cv = RepeatedKFold(n_splits=3, n_repeats=2, random_state=18)
    splits = tuple(cv.split(X, y))
    results = native(search, X, y, cv)
    reference = results["estimator"]
    predictions = [model.predict(X[b]) for model, (_, b) in zip(reference, splits, strict=True)]

    def forbidden(*args, **kwargs):
        pytest.fail("Report construction must not fit or split.")

    monkeypatch.setattr(PiPLSRegression, "fit", forbidden)
    monkeypatch.setattr(PiPLSSearchCV, "fit", forbidden)
    monkeypatch.setattr(RepeatedKFold, "split", forbidden)
    report = OOFReport.from_cv_results(results, X, y, cv=cv)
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
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    splits = tuple(LeaveOneOut().split(X))[:3]
    results = native(model, X, y, splits)
    del results["test_score"]
    report = OOFReport.from_cv_results(results, X, y, return_estimator=True)
    assert report.fold_r2 == (None, None, None)
    assert np.isnan(report.oof_predictions[3:]).all()
    assert report.validation_kind == "ordinary"
    assert report.fold_results[0].estimator is results["estimator"][0]


def test_malformed_native_results(data):
    X, y = data
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    results = native(model, X, y, 3)
    with pytest.raises(ValueError, match="estimator and indices"):
        OOFReport.from_cv_results({}, X, y)
    with pytest.raises(ValueError, match="aligned"):
        OOFReport.from_cv_results(dict(results, estimator=[]), X, y)
    for bad in ([0, 0], [-1], [len(X)], [0.5], []):
        indices = dict(results["indices"], train=[bad, *results["indices"]["train"][1:]])
        with pytest.raises(ValueError):
            OOFReport.from_cv_results(dict(results, indices=indices), X, y)
    with pytest.raises(NotFittedError):
        OOFReport.from_cv_results(
            dict(results, estimator=[model, *results["estimator"][1:]]), X, y,
        )
    with pytest.raises(ValueError, match="repetition count"):
        OOFReport.from_cv_results(results, X, y, cv=RepeatedKFold(n_repeats=2))


def test_group_checks_and_mixed_evidence(data):
    X, y = data
    groups = np.arange(len(X)) // 3
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    cv = GroupKFold(3)
    results = native(model, X, y, cv, groups=groups)
    OOFReport.from_cv_results(results, X, y, groups=groups)
    with pytest.raises(ValueError, match="groups overlap"):
        OOFReport.from_cv_results(results, X, y, groups=np.zeros(len(X)))
    search = PiPLSSearchCV(rank_selection=FixedRank(2), cv=3)
    nested = native(search, X, y, list(cv.split(X, y, groups)))
    with pytest.raises(ValueError, match="mix nested and ordinary"):
        OOFReport.from_cv_results(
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
    report = OOFReport.from_cv_results(results, X, y, groups=groups)
    for fold in report.fold_results:
        for a, b in fold.inner_splits:
            assert not np.intersect1d(groups[a], groups[b]).size


def test_native_pipeline_and_alternative_scoring(data):
    X, y = data
    model = make_pipeline(
        StandardScaler(), PiPLSRegression(n_components=1, predictor_rank=2),
    )
    results = cross_validate(
        model, X, y, cv=3, return_estimator=True, return_indices=True,
        scoring="r2", error_score="raise",
    )
    report = OOFReport.from_cv_results(results, X, y)
    np.testing.assert_allclose(report.fold_r2, results["test_score"])
    for fold in report.fold_results:
        residual = (y[fold.validation_indices] - fold.predictions) / fold.response_scale
        np.testing.assert_allclose(fold.mse, np.mean(residual ** 2))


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
        StandardScaler(), PiPLSRegression(n_components=1, predictor_rank=2),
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
    report = OOFReport.from_cv_results(results, frame, targets, cv=cv)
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
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    splits = [(np.arange(20), np.arange(20, 30)), (np.array([0]), np.arange(1, 30))]
    with pytest.warns(FitFailedWarning):
        results = cross_validate(
            model, X, y, cv=splits, return_estimator=True, return_indices=True,
            scoring=neg_response_standardized_mse, error_score=np.nan,
        )
    assert np.isfinite(results["test_score"][0])
    assert np.isnan(results["test_score"][1])
    with pytest.raises(NotFittedError):
        OOFReport.from_cv_results(results, X, y)


def test_native_repetition_metadata_for_explicit_splits(data):
    X, y = data
    cv = RepeatedKFold(n_splits=3, n_repeats=2, random_state=7)
    splits = tuple(cv.split(X, y))
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    results = native(model, X, y, splits)
    ordinary = OOFReport.from_cv_results(results, X, y)
    assert ordinary.repetition_ids is None
    report = OOFReport.from_cv_results(results, X, y, repetition_ids=[0, 0, 0, 1, 1, 1])
    inferred = OOFReport.from_cv_results(results, X, y, cv=cv)
    np.testing.assert_allclose(report.repetition_mse, inferred.repetition_mse)
    with pytest.raises(ValueError, match="validate every observation once"):
        OOFReport.from_cv_results(results, X, y, repetition_ids=[0, 1, 0, 1, 1, 0])


def test_native_boolean_masks_and_search(data):
    X, y = data
    splits = tuple(RepeatedKFold(n_splits=3, n_repeats=2, random_state=7).split(X))
    masks = [(np.isin(np.arange(len(X)), a), np.isin(np.arange(len(X)), b)) for a, b in splits]
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    integer_results = native(model, X, y, splits)
    mask_results = native(model, X, y, masks)
    expected = OOFReport.from_cv_results(integer_results, X, y)
    actual = OOFReport.from_cv_results(mask_results, X, y)
    np.testing.assert_array_equal(actual.oof_predictions, expected.oof_predictions)
    for fold, (a, b) in zip(actual.fold_results, splits, strict=True):
        np.testing.assert_array_equal(fold.train_indices, a)
        np.testing.assert_array_equal(fold.validation_indices, b)
        assert not fold.validation_indices.flags.writeable
    search = PiPLSSearchCV(rank_selection=FixedRank(2), cv=masks).fit(X, y)
    reference = PiPLSSearchCV(rank_selection=FixedRank(2), cv=splits).fit(X, y)
    np.testing.assert_array_equal(search.predict(X), reference.predict(X))
    for (a, b), (c, d) in zip(search.cv_splits_, splits, strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_inconsistent_repeated_split_count(data):
    X, y = data
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    cv = RepeatedKFold(n_splits=3, n_repeats=2, random_state=7)
    results = native(model, X, y, cv)
    wrong = RepeatedKFold(n_splits=2, n_repeats=2, random_state=7)
    with pytest.raises(ValueError, match="repetition count"):
        OOFReport.from_cv_results(results, X, y, cv=wrong)
    report = OOFReport.from_cv_results(
        results, X, y, cv=wrong, repetition_ids=(0, 0, 0, 1, 1, 1),
    )
    assert report.repetition_ids == (0, 0, 0, 1, 1, 1)


@pytest.mark.parametrize("missing", [None, np.nan])
def test_missing_groups_rejected_at_both_boundaries(data, missing):
    X, y = data
    groups = np.arange(len(X), dtype=object)
    groups[0] = missing
    search = PiPLSSearchCV(rank_selection=FixedRank(2), cv=3)
    with pytest.raises(ValueError, match="nonmissing"):
        search.fit(X, y, groups=groups)
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    results = native(model, X, y, 3)
    with pytest.raises(ValueError, match="nonmissing"):
        OOFReport.from_cv_results(results, X, y, groups=groups)


class MaskKFold(KFold):
    def split(self, X, y=None, groups=None):
        for train, test in super().split(X, y, groups):
            rows = np.arange(len(X))
            yield np.isin(rows, train), np.isin(rows, test)


def test_native_nested_masks_map_inner_indices(data):
    X, y = data
    outer = MaskKFold(n_splits=3)
    search = PiPLSSearchCV(
        rank_selection=FixedRank(2), component_selection=FixedComponents(1),
        cv=MaskKFold(n_splits=3),
    )
    results = native(search, X, y, outer)
    report = OOFReport.from_cv_results(results, X, y)
    assert report.validation_kind == "nested"
    np.testing.assert_allclose(report.fold_mse, -results["test_score"])
    for fold, (train, test) in zip(report.fold_results, KFold(3).split(X), strict=True):
        np.testing.assert_array_equal(fold.train_indices, train)
        np.testing.assert_array_equal(fold.validation_indices, test)
        for (a, b), (c, d) in zip(fold.inner_splits, KFold(3).split(X[train]), strict=True):
            np.testing.assert_array_equal(a, train[c])
            np.testing.assert_array_equal(b, train[d])


def test_wrong_length_masks_rejected_at_both_boundaries(data):
    X, y = data
    train, test = next(MaskKFold(3).split(X))
    search = PiPLSSearchCV(rank_selection=FixedRank(2), cv=[(train[:-1], test)])
    with pytest.raises(ValueError, match="Boolean mask"):
        search.fit(X, y)
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    results = native(model, X, y, [(train, test)])
    results["indices"]["train"] = (train[:-1],)
    with pytest.raises(ValueError, match="Boolean mask"):
        OOFReport.from_cv_results(results, X, y)


def test_categorical_groups_at_both_boundaries(data):
    import pandas as pd

    X, y = data
    groups = pd.Categorical(np.repeat(np.arange(10).astype(str), 3))
    cv = GroupKFold(3)
    search = PiPLSSearchCV(rank_selection=FixedRank(2), cv=cv).fit(X, y, groups=groups)
    for a, b in search.cv_splits_:
        assert not np.intersect1d(groups[a], groups[b]).size
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    results = native(model, X, y, cv, groups=groups)
    report = OOFReport.from_cv_results(results, X, y, groups=groups)
    for fold in report.fold_results:
        assert not np.intersect1d(groups[fold.train_indices], groups[fold.validation_indices]).size


@pytest.mark.parametrize("kind", ["ordinary", "nested", "nested_pipeline"])
def test_report_uses_fitted_rank_rule_after_parameter_changes(data, kind):
    X, y = data
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    template = make_pipeline(StandardScaler(), model) if kind == "nested_pipeline" else model
    estimator = (
        PiPLSSearchCV(estimator=template, rank_selection=EPVRank(5, 2),
                      component_selection=FixedComponents(1), cv=3)
        if kind != "ordinary" else template
    )
    results = native(estimator, X, y, KFold(3))
    expected = OOFReport.from_cv_results(results, X, y)
    for fitted in results["estimator"]:
        if kind != "ordinary":
            fitted.set_params(refit=False)
            fitted = fitted.best_estimator_
        if kind == "nested_pipeline":
            fitted = fitted.steps[-1][1]
        fitted.set_params(predictor_rank=1, n_components=2)
    actual = OOFReport.from_cv_results(results, X, y)
    np.testing.assert_array_equal(actual.oof_predictions, expected.oof_predictions)
    for fold, reference in zip(actual.fold_results, expected.fold_results, strict=True):
        assert fold.rank_policy_description == reference.rank_policy_description
        assert fold.rank_policy_description == (
            None if kind == "ordinary" else "EPVRank(samples_per_rank=5.0, max_rank=2)"
        )
        assert fold.n_components == reference.n_components == 1
        assert fold.predictor_rank == reference.predictor_rank

    if kind != "ordinary":
        search = results["estimator"][0]
        train = results["indices"]["train"][0]
        best = search.best_estimator_
        regression = best.steps[-1][1] if kind == "nested_pipeline" else best
        regression.set_params(n_components=1, predictor_rank=2)
        best.fit(X[train], y[train])
        with pytest.raises(ValueError, match="selection provenance"):
            OOFReport.from_cv_results(results, X, y)


def test_report_rejects_nonrefitted_search_after_refit_parameter_change(data):
    X, y = data
    results = cross_validate(
        PiPLSSearchCV(refit=False, cv=3), X, y, cv=KFold(3),
        scoring=lambda *args: 0.0, return_estimator=True, return_indices=True,
        error_score="raise",
    )
    for fitted in results["estimator"]:
        fitted.set_params(refit=True)
    with pytest.raises(ValueError, match="refit=True"):
        OOFReport.from_cv_results(results, X, y)


def test_report_rejects_complex_evidence(data, monkeypatch):
    from dataclasses import replace

    X, y = data
    model = PiPLSRegression(n_components=1, predictor_rank=2)
    results = native(model, X, y, KFold(3))
    report = OOFReport.from_cv_results(results, X, y)
    with pytest.raises(ValueError, match="y.*real-valued"):
        OOFReport.from_cv_results(results, X, y + 0j)
    with pytest.raises(ValueError, match="oof_predictions.*real-valued"):
        replace(report, oof_predictions=report.oof_predictions + 1j)
    fitted = results["estimator"][0]
    monkeypatch.setattr(fitted, "predict", lambda X: np.ones((len(X), 2)) + 1j)
    with pytest.raises(ValueError, match="predictions.*real-valued"):
        OOFReport.from_cv_results(results, X, y)
