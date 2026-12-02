from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pipls.decomposition import PiPLSDecomposition
from pipls.inspection import pipls_display_factors


def _decomposition(
    predictor_directions: np.ndarray,
    response_directions: np.ndarray,
    dilation: np.ndarray,
) -> PiPLSDecomposition:
    _, n_components = predictor_directions.shape
    return PiPLSDecomposition(
        predictor_directions=predictor_directions,
        dilation=dilation,
        response_directions=response_directions,
        predictor_numerical_rank=n_components,
        rank_tolerance=1e-12,
    )


def test_pipls_display_factors_use_first_largest_predictor_entry_for_sign() -> None:
    predictor_directions = np.array(
        [
            [-2.0, 0.0, 0.0],
            [2.0, -3.0, 0.0],
            [1.0, 1.0, 0.0],
        ]
    )
    response_directions = np.array(
        [
            [0.5, -0.25, 1.0],
            [-1.5, 0.75, 0.0],
        ]
    )
    dilation = np.array([3.0, 2.0, 0.0])
    decomposition = _decomposition(predictor_directions, response_directions, dilation)

    factors = pipls_display_factors(decomposition)

    np.testing.assert_array_equal(
        factors.predictor_directions,
        predictor_directions * np.array([-1.0, -1.0, 1.0]),
    )
    np.testing.assert_array_equal(
        factors.response_directions,
        response_directions * np.array([-1.0, -1.0, 1.0]),
    )
    np.testing.assert_array_equal(
        factors.weighted_response_directions,
        factors.response_directions * dilation,
    )
    assert factors.predictor_directions.shape == (3, 3)
    assert factors.response_directions.shape == (2, 3)
    assert factors.n_components == 3


def test_pipls_display_factors_can_anchor_signs_to_a_response() -> None:
    predictor_directions = np.array(
        [
            [-4.0, 1.0, -3.0],
            [2.0, -2.0, 1.0],
        ]
    )
    response_directions = np.array(
        [
            [-2.0, 3.0, 0.0],
            [1.0, -1.0, 4.0],
        ]
    )
    dilation = np.array([3.0, 2.0, 1.0])
    decomposition = _decomposition(predictor_directions, response_directions, dilation)

    positive = pipls_display_factors(
        decomposition,
        response_index=0,
        response_sign="positive",
    )
    negative = pipls_display_factors(
        decomposition,
        response_index=np.int64(0),
        response_sign="negative",
    )

    positive_signs = np.array([-1.0, 1.0, -1.0])
    negative_signs = np.array([1.0, -1.0, -1.0])
    np.testing.assert_array_equal(
        positive.predictor_directions,
        predictor_directions * positive_signs,
    )
    np.testing.assert_array_equal(
        positive.response_directions,
        response_directions * positive_signs,
    )
    np.testing.assert_array_equal(
        negative.predictor_directions,
        predictor_directions * negative_signs,
    )
    np.testing.assert_array_equal(
        negative.response_directions,
        response_directions * negative_signs,
    )
    assert np.all(positive.response_directions[0] >= 0.0)
    assert np.all(negative.response_directions[0] <= 0.0)


def test_pipls_display_factors_validate_response_orientation() -> None:
    decomposition = _decomposition(np.eye(2), np.eye(2), np.ones(2))

    with pytest.raises(ValueError, match="response_sign must be"):
        pipls_display_factors(
            decomposition,
            response_index=0,
            response_sign="up",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="requires response_index"):
        pipls_display_factors(decomposition, response_sign="negative")
    with pytest.raises(TypeError, match="response_index must be an integer or None"):
        pipls_display_factors(decomposition, response_index=True)
    with pytest.raises(TypeError, match="response_index must be an integer or None"):
        pipls_display_factors(decomposition, response_index=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"between 0 and 1; got -1"):
        pipls_display_factors(decomposition, response_index=-1)
    with pytest.raises(ValueError, match=r"between 0 and 1; got 2"):
        pipls_display_factors(decomposition, response_index=2)


def test_pipls_display_factors_are_defensive_read_only_copies() -> None:
    predictor_directions = np.eye(2)
    response_directions = np.eye(2)
    dilation = np.array([2.0, 1.0])
    decomposition = _decomposition(predictor_directions, response_directions, dilation)

    factors = pipls_display_factors(decomposition)

    for values in (
        factors.predictor_directions,
        factors.dilation,
        factors.response_directions,
        factors.weighted_response_directions,
    ):
        assert not values.flags.writeable
    assert "weighted_response_directions" not in vars(factors)
    assert not np.shares_memory(factors.predictor_directions, decomposition.predictor_directions)
    assert not np.shares_memory(factors.response_directions, decomposition.response_directions)
    assert not np.shares_memory(factors.dilation, decomposition.dilation)

    predictor_directions[0, 0] = 7.0
    response_directions[0, 0] = 8.0
    dilation[0] = 9.0
    assert factors.predictor_directions[0, 0] == 1.0
    assert factors.response_directions[0, 0] == 1.0
    assert factors.dilation[0] == 2.0

    with pytest.raises(ValueError, match="read-only"):
        factors.predictor_directions[0, 0] = 0.0
    with pytest.raises(FrozenInstanceError):
        factors.dilation = np.ones(2)  # type: ignore[misc]


def test_pipls_display_factors_require_public_decomposition() -> None:
    with pytest.raises(TypeError, match="PiPLSDecomposition"):
        pipls_display_factors(object())  # type: ignore[arg-type]


def test_pipls_display_factors_rejects_unrepresentable_weighting() -> None:
    decomposition = _decomposition(
        np.eye(2),
        np.array([[np.finfo(np.float64).max, 0.0], [0.0, 1.0]]),
        np.array([2.0, 1.0]),
    )

    with pytest.raises(ValueError, match="weighted_response_directions cannot be represented"):
        pipls_display_factors(decomposition)
