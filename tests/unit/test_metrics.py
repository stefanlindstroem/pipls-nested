import numpy as np
import pytest

from pipls import PiPLSRegression
from pipls.metrics import (
    neg_response_standardized_mse,
    response_standardized_mse,
)
from pipls.selection import FixedRank


def test_response_standardized_metric_uses_training_response_scale_when_scale_is_false() -> None:
    X = np.arange(24, dtype=np.float64).reshape(8, 3)
    y = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0])
    model = PiPLSRegression(
        n_components=1,
        rank_selection=FixedRank(1),
        scale_x=False,
        scale_y=False,
    ).fit(X, y)

    prediction = model.predict(X)
    expected = np.mean(((y - prediction) / np.std(y, ddof=1)) ** 2)

    assert response_standardized_mse(model, X, y) == expected
    assert neg_response_standardized_mse(model, X, y) == -expected
    with pytest.raises(ValueError, match="y_true.*real-valued"):
        response_standardized_mse(model, X, y + 1j)


def test_training_response_scale_uses_sample_standard_deviation() -> None:
    y_train = np.array(
        [
            [1.0, 5.0],
            [3.0, 5.0],
            [5.0, 5.0],
        ]
    )

    X = np.arange(3.0).reshape(-1, 1)
    model = PiPLSRegression(n_components=1, rank_selection=FixedRank(1)).fit(X, y_train)

    np.testing.assert_allclose(model.y_scale_, [2.0, 1.0])
    np.testing.assert_array_equal(model._response_scale_for_scoring_, model.y_scale_)
    assert not np.shares_memory(model._response_scale_for_scoring_, model.y_scale_)


def test_sample_scale_is_unit_for_singleton_centered_data() -> None:
    from pipls.metrics import _safe_sample_scale

    np.testing.assert_array_equal(
        _safe_sample_scale(np.zeros((1, 2))),
        np.ones(2),
    )


def test_response_standardized_mse_is_uniform_over_samples_and_responses() -> None:
    from pipls.metrics import _response_standardized_mse

    y_true = np.array([[3.0, 9.0], [5.0, 13.0]])
    y_pred = np.array([[1.0, 5.0], [4.0, 9.0]])
    scale = np.array([2.0, 4.0])

    loss = _response_standardized_mse(y_true, y_pred, scale)

    expected = np.mean(np.array([1.0, 1.0, 0.25, 1.0]))
    assert loss == expected


def test_response_standardized_mse_supports_one_dimensional_targets() -> None:
    from pipls.metrics import _response_standardized_mse

    loss = _response_standardized_mse(
        np.array([2.0, 6.0]),
        np.array([0.0, 4.0]),
        np.array([2.0]),
    )

    assert loss == 1.0
    with pytest.raises(ValueError, match="y_pred.*real-valued"):
        _response_standardized_mse([2.0, 6.0], [0j, 4j], [2.0])
    with pytest.raises(ValueError, match="response_scale.*real-valued"):
        _response_standardized_mse([2.0, 6.0], [0.0, 4.0], [2 + 0j])


def test_response_standardized_mse_rejects_invalid_scale() -> None:
    from pipls.metrics import _response_standardized_mse

    with pytest.raises(ValueError, match="positive finite"):
        _response_standardized_mse(
            np.ones((2, 2)),
            np.zeros((2, 2)),
            np.array([1.0, 0.0]),
        )


@pytest.mark.parametrize(
    ("observed", "predicted", "scale", "expected"),
    [
        ([1e308], [-1e308], [1e308], 4.0),
        ([1e154, 1e154], [0.0, 0.0], [1.0], 1e308),
        ([1.5e154, 0.0], [0.0, 0.0], [1.0], 1.125e308),
    ],
)
def test_response_standardized_mse_recovers_finite_overflow_cases(
    observed, predicted, scale, expected,
) -> None:
    from pipls.metrics import _response_standardized_mse

    with np.errstate(over="raise", invalid="raise"):
        assert _response_standardized_mse(observed, predicted, scale) == pytest.approx(expected)
