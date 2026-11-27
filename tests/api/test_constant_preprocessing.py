"""Exact constants must not acquire numerical rank through centering roundoff."""

import numpy as np
import pytest

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.inspection import prediction_diagnostics
from pipls.metrics import response_standardized_mse
from pipls.selection import EPVRank, FixedRank, RankSearch


@pytest.mark.parametrize("value", [0.0, 1.0, 0.1, -0.3, 1e-308, 1e100])
@pytest.mark.parametrize("scale", [False, True])
def test_constant_columns_do_not_contribute_rank_or_response_variance(value, scale):
    signal = np.linspace(-1.0, 1.0, 30)
    X = np.column_stack((signal, np.full(30, value)))
    Y = np.column_stack((2 * signal, np.full(30, value)))
    model = PiPLSRegression(
        n_components=1, predictor_rank=1, scale_x=scale, scale_y=scale,
    ).fit(X, Y)
    assert model.x_mean_[1] == value
    assert model.y_mean_[1] == value
    assert model.x_scale_[1] == model.y_scale_[1] == 1.0
    assert model.decomposition_.predictor_numerical_rank == 1
    np.testing.assert_array_equal(model.predict(X)[:, 1], Y[:, 1])
    np.testing.assert_array_equal(model._response_scale_for_scoring_[1], 1.0)
    assert response_standardized_mse(model, X, Y) < 1e-28
    with pytest.raises(ValueError, match="numerical rank"):
        PiPLSRegression(
            n_components=1, predictor_rank=2, scale_x=scale, scale_y=scale,
        ).fit(X, Y)


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("rule", [FixedRank(1), EPVRank(5)])
def test_all_constant_predictors_are_infeasible(scale, rule):
    X = np.tile([0.1, -0.3, 0.7], (30, 1))
    Y = np.linspace(-1.0, 1.0, 30)
    with pytest.raises(ValueError):
        PiPLSRegression(n_components=1, predictor_rank=1, scale_x=scale, scale_y=scale).fit(X, Y)
    with pytest.raises(ValueError, match="No positive predictor rank"):
        PiPLSSearchCV(
            estimator=PiPLSRegression(
                n_components=1, predictor_rank=1, scale_x=scale, scale_y=scale,
            ),
            rank_selection=rule, cv=3,
        ).fit(X, Y)


@pytest.mark.parametrize("rule", [RankSearch(), EPVRank(5)])
def test_search_preflight_excludes_constant_columns(rule):
    X = np.column_stack((np.arange(30.0), np.full(30, 0.1)))
    Y = np.column_stack((X[:, 0], np.full(30, -0.3)))
    search = PiPLSSearchCV(rank_selection=rule, cv=3).fit(X, Y)
    assert search.best_estimator_.predictor_rank_ == 1
    for key, ranks in search.cv_results_.items():
        if key.startswith("split") and key.endswith("_predictor_rank"):
            np.testing.assert_array_equal(ranks, 1)


def test_inspection_rejects_noninteger_constant_response():
    Y = np.full((30, 1), 0.1)
    with pytest.raises(ValueError, match="constant response columns"):
        prediction_diagnostics(Y, Y, prediction_kind="external")
