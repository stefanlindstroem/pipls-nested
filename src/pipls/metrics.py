"""Scoring utilities for Π-PLS model selection."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.utils.validation import check_is_fitted

from ._result_validation import _as_real_float_array

FloatArray = NDArray[np.float64]


__all__ = [
    "neg_response_standardized_mse",
    "response_standardized_mse",
]


def response_standardized_mse(
    estimator: Any,
    X: ArrayLike,
    y: ArrayLike,
) -> float:
    r"""Return response-standardized mean squared error.

    Divide residuals by training-response sample standard deviations (one for
    constant columns), independently of model scaling. Average squared values
    uniformly over observations and responses. Raise ValueError for complex
    responses or nonfinite loss.

    Parameters
    ----------
    estimator : estimator
        Fitted Π-PLS regression or refitted search, including supported pipelines.
    X : array-like of shape (n_samples, n_features)
        Predictor observations to score.
    y : array-like of shape (n_samples,) or (n_samples, n_targets)
        Observed responses.

    Returns
    -------
    float
        Nonnegative response-standardized MSE.
    """

    response_scale = _response_scale_for_scoring(estimator)
    return _response_standardized_mse(
        y,
        estimator.predict(X),
        response_scale,
    )


def neg_response_standardized_mse(
    estimator: Any,
    X: ArrayLike,
    y: ArrayLike,
) -> float:
    r"""Return negative response-standardized MSE.

    Maximizing this scorer minimizes :func:`response_standardized_mse`.

    Parameters
    ----------
    estimator : estimator
        Fitted Π-PLS regression or refitted search, including supported pipelines.
    X : array-like of shape (n_samples, n_features)
        Predictor observations to score.
    y : array-like of shape (n_samples,) or (n_samples, n_targets)
        Observed responses.

    Returns
    -------
    float
        Nonpositive negative response-standardized MSE.
    """

    return -response_standardized_mse(estimator, X, y)


def _safe_column_mean(values: FloatArray) -> FloatArray:
    """Return ordinary column means with exact constants and an overflow fallback."""

    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(values, axis=0)
    failed = ~np.isfinite(mean)
    if np.any(failed):
        mean[failed] = _range_normalized_column_mean(values[:, failed])
    # A rounded mean must not turn an exact constant into a nonzero centered column.
    constant = np.all(values == values[0], axis=0)
    mean[constant] = values[0, constant]
    return np.asarray(mean, dtype=np.float64)


def _range_normalized_column_mean(values: FloatArray) -> FloatArray:
    """Compute range-normalized column means, preserving exact constants."""

    magnitude = np.max(np.abs(values), axis=0)
    means = np.zeros(values.shape[1], dtype=np.float64)
    nonzero = magnitude > 0.0
    if np.any(nonzero):
        normalized = values[:, nonzero] / magnitude[nonzero]
        means[nonzero] = np.mean(normalized, axis=0) * magnitude[nonzero]
    constant = np.all(values == values[0], axis=0)
    means[constant] = values[0, constant]
    return means


def _safe_sample_scale(centered: FloatArray) -> FloatArray:
    """Return ordinary sample scales, with range-safe boundary fallbacks."""

    if centered.shape[0] <= 1:
        return np.ones(centered.shape[1], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scale = np.std(centered, axis=0, ddof=1)
    magnitude = np.max(np.abs(centered), axis=0)
    failed = (~np.isfinite(scale)) | ((scale == 0.0) & (magnitude > 0.0))
    if np.any(failed):
        # Normalize before recomputing an overflowed or underflowed scale.
        normalized_scale = np.std(
            centered[:, failed] / magnitude[failed],
            axis=0,
            ddof=1,
        )
        computed = normalized_scale * magnitude[failed]
        scale[failed] = np.where(computed > 0.0, computed, magnitude[failed])
    return np.where(scale == 0.0, 1.0, scale).astype(np.float64, copy=False)


def _response_standardized_mse(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    response_scale: ArrayLike,
) -> float:
    """Return uniformly response-weighted MSE after response scaling."""

    true_array = _as_2d_targets(y_true, name="y_true")
    pred_array = _as_2d_targets(y_pred, name="y_pred")
    if true_array.shape != pred_array.shape:
        raise ValueError(
            "y_true and y_pred must have identical shapes: "
            f"got {true_array.shape} and {pred_array.shape}."
        )
    scale = _as_real_float_array(response_scale, name="response_scale")
    if scale.ndim != 1 or scale.shape[0] != true_array.shape[1]:
        raise ValueError(
            "response_scale must contain one value per response: "
            f"expected {(true_array.shape[1],)}, got {scale.shape}."
        )
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("response_scale must contain positive finite values.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        residual = true_array - pred_array
        standardized_residual = residual / scale[None, :]
        mse = float(np.mean(np.square(standardized_residual)))
        if not np.isfinite(mse):
            overflow = ~np.isfinite(residual)
            if np.any(overflow):
                # Scale before subtraction when the raw residual overflows.
                standardized_residual[overflow] = (true_array / scale - pred_array / scale)[
                    overflow
                ]
            if np.isfinite(standardized_residual).all():
                magnitude = np.max(np.abs(standardized_residual))
                mse = float(
                    np.mean(np.square(standardized_residual / magnitude)) * magnitude * magnitude
                )
    if not np.isfinite(mse):
        raise ValueError(
            "Response-standardized MSE is not representable as a finite float64 value."
        )
    return mse


def _response_scale_for_scoring(estimator: Any) -> ArrayLike:
    """Resolve response scales through fitted searches and terminal pipeline steps."""

    if hasattr(estimator, "_response_scale_for_scoring_"):
        check_is_fitted(estimator, attributes=["_response_scale_for_scoring_"])
        return cast(ArrayLike, estimator._response_scale_for_scoring_)
    if hasattr(estimator, "best_estimator_"):
        return _response_scale_for_scoring(estimator.best_estimator_)
    steps = getattr(estimator, "steps", None)
    if steps:
        return _response_scale_for_scoring(steps[-1][1])
    raise ValueError("The estimator does not contain fitted Pi-PLS response scaling state.")


def _as_2d_targets(values: ArrayLike, *, name: str) -> FloatArray:
    array = _as_real_float_array(values, name=name)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(f"{name} must be one- or two-dimensional; got shape {array.shape}.")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one sample and one response.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array
