from __future__ import annotations

import warnings

import numpy as np
import pytest

from pipls import PiPLSRegression, PredictorRankSupportWarning
from pipls.selection import FixedRank


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260716)
    X = rng.normal(size=(24, 6))
    Y = X @ rng.normal(size=(6, 3)) + 0.02 * rng.normal(size=(24, 3))
    return X, Y


@pytest.mark.parametrize(
    "value",
    [0, True, np.bool_(False), 1.0, np.float64(1.0), None],
)
def test_n_components_rejects_nonpositive_and_noninteger_values(value: object) -> None:
    X, Y = _data()
    with pytest.raises(ValueError, match="n_components must be a positive integer"):
        PiPLSRegression(
            n_components=value,  # type: ignore[arg-type]
            rank_selection=FixedRank(2),
        ).fit(X, Y)


def test_n_components_accepts_numpy_integer() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=np.int64(2), rank_selection=FixedRank(3)).fit(X, Y)
    assert model.x_rotations_.shape[1] == 2


def test_n_components_rejects_more_components_than_response_columns() -> None:
    X, Y = _data()
    with pytest.raises(ValueError, match="number of response columns"):
        PiPLSRegression(n_components=4, rank_selection=FixedRank(4)).fit(X, Y)


def test_regression_rejects_invalid_fixed_rank() -> None:
    X, Y = _data()
    with pytest.raises(ValueError, match="rank must be a positive integer"):
        PiPLSRegression(
            n_components=1,
            rank_selection=FixedRank(2.0),  # type: ignore[arg-type]
        ).fit(X, Y)


def test_predictor_rank_accepts_numpy_integer() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=2, rank_selection=FixedRank(np.int64(3))).fit(X, Y)
    assert model.predictor_rank_ == 3


def test_predictor_rank_rejects_rank_above_matrix_dimensions() -> None:
    X, Y = _data()
    with pytest.raises(ValueError, match="predictor_rank <= min"):
        PiPLSRegression(n_components=1, rank_selection=FixedRank(7)).fit(X, Y)


def test_predictor_rank_rejects_rank_above_numerical_rank() -> None:
    X, Y = _data()
    X[:, 2:] = X[:, :1]
    with pytest.raises(ValueError, match="numerical rank"):
        PiPLSRegression(n_components=1, rank_selection=FixedRank(3)).fit(X, Y)


def test_support_warning_boundary_is_strictly_below_three() -> None:
    X, Y = _data()
    rng = np.random.default_rng(13)
    X_wide = np.column_stack([X, rng.normal(size=(X.shape[0], 3))])

    with warnings.catch_warnings():
        warnings.simplefilter("error", PredictorRankSupportWarning)
        PiPLSRegression(n_components=1, rank_selection=FixedRank(8)).fit(X_wide, Y)

    with pytest.warns(PredictorRankSupportWarning):
        PiPLSRegression(n_components=1, rank_selection=FixedRank(9)).fit(X_wide, Y)


@pytest.mark.parametrize("parameter", ["scale_x", "scale_y", "copy"])
@pytest.mark.parametrize("value", [0, 1, 1.0, "true", None, []])
def test_boolean_parameters_reject_nonboolean_values(parameter: str, value: object) -> None:
    X, Y = _data()
    kwargs = {parameter: value}
    with pytest.raises(ValueError, match=f"{parameter} must be boolean"):
        PiPLSRegression(
            n_components=1,
            rank_selection=FixedRank(2),
            **kwargs,  # type: ignore[arg-type]
        ).fit(X, Y)


def test_numpy_boolean_parameters_are_accepted() -> None:
    X, Y = _data()
    model = PiPLSRegression(
        n_components=1,
        rank_selection=FixedRank(2),
        scale_x=np.bool_(False),
        scale_y=np.bool_(True),
        copy=np.bool_(False),
    ).fit(X, Y)
    assert model.predictor_rank_ == 2
