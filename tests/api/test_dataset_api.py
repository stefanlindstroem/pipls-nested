from __future__ import annotations

import numpy as np
import pytest

from pipls.datasets import make_synthetic_data


@pytest.mark.parametrize(
    ("parameter", "value", "error"),
    [
        ("n_samples", 0, ValueError),
        ("n_samples", True, TypeError),
        ("n_features", 0, ValueError),
        ("n_targets", 2.0, TypeError),
        ("n_shared", -1, ValueError),
        ("n_predictor_specific", True, TypeError),
        ("n_response_specific", -1, ValueError),
        ("noise", -0.1, ValueError),
        ("noise", (0.1, -0.1), ValueError),
        ("random_state", None, TypeError),
        ("random_state", 2**32, ValueError),
    ],
)
def test_synthetic_generator_rejects_invalid_public_controls(
    parameter: str,
    value: object,
    error: type[Exception],
) -> None:
    values: dict[str, object] = {
        "n_samples": 12,
        "n_features": 5,
        "n_targets": 4,
        "n_shared": 2,
        "n_predictor_specific": 1,
        "n_response_specific": 1,
    }
    values[parameter] = value
    with pytest.raises(error):
        make_synthetic_data(**values)  # type: ignore[arg-type]


def test_synthetic_generator_rejects_latent_dimensions_larger_than_spaces() -> None:
    with pytest.raises(ValueError, match="n_features"):
        make_synthetic_data(
            n_samples=10,
            n_features=2,
            n_targets=5,
            n_shared=2,
            n_predictor_specific=1,
        )
    with pytest.raises(ValueError, match="n_targets"):
        make_synthetic_data(
            n_samples=10,
            n_features=5,
            n_targets=2,
            n_shared=2,
            n_response_specific=1,
        )


def test_synthetic_generator_returns_float64_arrays() -> None:
    X, Y = make_synthetic_data(
        n_samples=1,
        n_features=3,
        n_targets=2,
        n_shared=1,
        random_state=4,
    )

    assert X.shape == (1, 3)
    assert Y.shape == (1, 2)
    assert X.dtype == np.float64
    assert Y.dtype == np.float64
