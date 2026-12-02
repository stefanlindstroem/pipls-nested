"""Pure numerical utilities for fitted-model inspection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._result_validation import _as_real_float_array, _read_only_float_array, _read_only_int_array
from .metrics import _range_normalized_column_mean

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]


__all__ = [
    "BiplotCoordinates",
    "ObservationDiagnostics",
    "biplot_coordinates",
    "observation_diagnostics",
]


@dataclass(frozen=True)
class BiplotCoordinates:
    r"""Immutable balanced coordinates for a two-component PLS biplot.

    ``sample_coordinates`` and ``predictor_coordinates`` preserve the selected
    score-loading reconstruction while giving both coordinate sets equal
    Euclidean norm within each component. Arrays are defensive read-only copies;
    instances are normally obtained from :func:`biplot_coordinates`.

    Attributes
    ----------
    sample_coordinates : ndarray of shape (n_samples, 2)
        Balanced X-score coordinates for the observations.
    predictor_coordinates : ndarray of shape (n_features, 2)
        Balanced X-loading coordinates for the predictors.
    component_indices : ndarray of shape (2,)
        Selected zero-based component indices.
    scaling_factors : ndarray of shape (2,)
        Positive factors applied to scores and inversely to loadings.
    """

    sample_coordinates: FloatArray
    predictor_coordinates: FloatArray
    component_indices: IntArray
    scaling_factors: FloatArray

    def __post_init__(self) -> None:
        """Store defensive read-only copies of coordinate arrays."""

        object.__setattr__(
            self,
            "sample_coordinates",
            _read_only_float_array(
                self.sample_coordinates, name="sample_coordinates", ndim=2
            ),
        )
        object.__setattr__(
            self,
            "predictor_coordinates",
            _read_only_float_array(
                self.predictor_coordinates, name="predictor_coordinates", ndim=2
            ),
        )
        object.__setattr__(
            self,
            "component_indices",
            _read_only_int_array(self.component_indices, name="component_indices"),
        )
        object.__setattr__(
            self,
            "scaling_factors",
            _read_only_float_array(self.scaling_factors, name="scaling_factors"),
        )

    def __reduce__(self) -> tuple[type[BiplotCoordinates], tuple[object, ...]]:
        """Reconstruct so unpickled arrays remain read-only."""

        return (
            type(self),
            (
                self.sample_coordinates,
                self.predictor_coordinates,
                self.component_indices,
                self.scaling_factors,
            ),
        )


@dataclass(frozen=True)
class ObservationDiagnostics:
    r"""Immutable raw PLS-family observation diagnostics.

    ``score_distance`` is the squared Mahalanobis distance from the fitted
    training-score center, using the Moore--Penrose inverse of the fitted
    training-score covariance. ``x_reconstruction_residual`` is the row-wise
    squared Euclidean norm of the supplied reconstruction errors in their
    chosen predictor coordinates. No theoretical warning limits are attached.
    Returned arrays are defensive read-only copies.

    Attributes
    ----------
    score_distance : ndarray of shape (n_samples,)
        Raw squared score distances for the supplied observations.
    x_reconstruction_residual : ndarray of shape (n_samples,)
        Squared X-reconstruction residuals in the supplied coordinates.
    """

    score_distance: FloatArray
    x_reconstruction_residual: FloatArray

    def __post_init__(self) -> None:
        """Store defensive read-only copies of observation diagnostics."""

        object.__setattr__(
            self,
            "score_distance",
            _read_only_float_array(self.score_distance, name="score_distance"),
        )
        object.__setattr__(
            self,
            "x_reconstruction_residual",
            _read_only_float_array(
                self.x_reconstruction_residual, name="x_reconstruction_residual"
            ),
        )

    def __reduce__(self) -> tuple[type[ObservationDiagnostics], tuple[object, ...]]:
        """Reconstruct so unpickled arrays remain read-only."""

        return type(self), (self.score_distance, self.x_reconstruction_residual)


def biplot_coordinates(
    x_scores: ArrayLike,
    x_loadings: ArrayLike,
    *,
    components: Sequence[int] = (0, 1),
) -> BiplotCoordinates:
    r"""Return balanced coordinates for a two-component PLS score-loading biplot.

    For selected score and X-loading columns $t_k$ and $p_k$, define

    \begin{equation}
    a_k
    =
    \sqrt{\frac{\lVert p_k \rVert_2}{\lVert t_k \rVert_2}},
    \qquad
    \widetilde t_k=a_kt_k,
    \qquad
    \widetilde p_k=\frac{p_k}{a_k}.
    \end{equation}

    The balanced coordinates preserve
    $\widetilde{\mathbf{T}}\widetilde{\mathbf{P}}^{\mathsf T}
    =\mathbf{T}_{\mathcal K}\mathbf{P}_{\mathcal K}^{\mathsf T}$ and
    have equal score and loading norm within each selected component.

    Parameters
    ----------
    x_scores : array-like of shape (n_samples, n_components)
        X-score matrix, for example ``model.x_scores_``.
    x_loadings : array-like of shape (n_features, n_components)
        Matching X-reconstruction loadings, for example ``model.x_loadings_``.
    components : sequence of int, default=(0, 1)
        Exactly two distinct zero-based component indices.

    Returns
    -------
    BiplotCoordinates
        Read-only balanced sample and predictor coordinates.
    """

    scores = _finite_matrix(x_scores, name="x_scores")
    loadings = _finite_matrix(x_loadings, name="x_loadings")
    if scores.shape[1] != loadings.shape[1]:
        raise ValueError("x_scores and x_loadings must contain the same number of components.")
    indices = _two_component_indices(components, size=scores.shape[1])
    selected_scores = scores[:, indices]
    selected_loadings = loadings[:, indices]
    scaling_factors = _safe_biplot_scaling_factors(
        selected_scores,
        selected_loadings,
    )
    sample_coordinates = _finite_product(
        selected_scores,
        scaling_factors[None, :],
        name="balanced sample coordinates",
    )
    predictor_coordinates = _finite_divide(
        selected_loadings,
        scaling_factors[None, :],
        name="balanced predictor coordinates",
    )

    return BiplotCoordinates(
        sample_coordinates=sample_coordinates,
        predictor_coordinates=predictor_coordinates,
        component_indices=np.array(indices, dtype=np.int64),
        scaling_factors=scaling_factors,
    )


def observation_diagnostics(
    x_scores: ArrayLike,
    x_residuals: ArrayLike,
    *,
    training_scores: ArrayLike,
) -> ObservationDiagnostics:
    r"""Return raw score-distance and X-reconstruction diagnostics.

    Score distances use the training-score center and sample covariance
    pseudoinverse (:func:`numpy.linalg.pinv`). Reconstruction residuals are
    squared row norms in the supplied predictor coordinates. No theoretical
    warning limits are calculated.

    Parameters
    ----------
    x_scores : array-like of shape (n_samples, n_components)
        Scores of the assessed observations, in the training score basis.
    x_residuals : array-like of shape (n_samples, n_features)
        Predictor reconstruction errors for the same observations, preferably
        in the fitted model's centered and optionally scaled coordinates.
    training_scores : array-like of shape (n_train, n_components)
        Training-score reference, with at least two observations.
        For calibration assessment, supply the training scores as both score
        arguments.

    Returns
    -------
    ObservationDiagnostics
        Read-only raw score distances and squared X-reconstruction residuals.
    """

    scores = _finite_matrix(x_scores, name="x_scores")
    residuals = _finite_matrix(x_residuals, name="x_residuals")
    reference_scores = _finite_matrix(training_scores, name="training_scores")
    if reference_scores.shape[0] < 2:
        raise ValueError("training_scores must contain at least two training observations.")
    if scores.shape[1] != reference_scores.shape[1]:
        raise ValueError(
            "x_scores and training_scores must contain the same number of components."
        )
    if scores.shape[0] != residuals.shape[0]:
        raise ValueError(
            "x_scores and x_residuals must contain the same number of observations."
        )

    score_center = _safe_column_mean(reference_scores, name="training-score center")
    centered_training_scores = _finite_difference(
        reference_scores,
        score_center[None, :],
        name="centered training scores",
    )
    covariance_scale = float(np.max(np.abs(centered_training_scores)))
    if covariance_scale == 0.0:
        scaled_training_scores = centered_training_scores
    else:
        scaled_training_scores = centered_training_scores / covariance_scale
    score_covariance = (
        scaled_training_scores.T @ scaled_training_scores
    ) / (reference_scores.shape[0] - 1)
    inverse_covariance = _finite_derived_array(
        np.linalg.pinv(score_covariance),
        name="training-score covariance pseudoinverse",
    )

    centered_scores = _finite_difference(
        scores,
        score_center[None, :],
        name="centered assessed scores",
    )
    scaled_scores = (
        centered_scores if covariance_scale == 0.0 else centered_scores / covariance_scale
    )
    with np.errstate(over="ignore", invalid="ignore"):
        score_distance = np.einsum(
            "ij,jk,ik->i",
            scaled_scores,
            inverse_covariance,
            scaled_scores,
        )
    score_distance = _finite_derived_array(score_distance, name="score_distance")
    score_distance = np.maximum(score_distance, 0.0)
    x_reconstruction_residual = _safe_squared_row_norms(
        residuals,
        name="x_reconstruction_residual",
    )

    return ObservationDiagnostics(
        score_distance=score_distance,
        x_reconstruction_residual=x_reconstruction_residual,
    )


def _finite_matrix(values: ArrayLike, *, name: str) -> FloatArray:
    array = _as_real_float_array(values, name=name)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional; got shape {array.shape}.")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one row and one column.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _two_component_indices(components: Sequence[int], *, size: int) -> tuple[int, int]:
    values = tuple(components)
    if len(values) != 2:
        raise ValueError("components must contain exactly two indices.")
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in values):
        raise TypeError("components must contain integer indices.")
    first, second = (int(value) for value in values)
    if first == second:
        raise ValueError("components must contain two distinct indices.")
    if first < 0 or second < 0 or first >= size or second >= size:
        raise ValueError(f"components must lie in [0, {size - 1}]; got {(first, second)}.")
    return first, second


def _finite_derived_array(values: ArrayLike, *, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} cannot be represented as finite float64 values.")
    return np.array(array, dtype=np.float64, copy=True)


def _finite_difference(left: ArrayLike, right: ArrayLike, *, name: str) -> FloatArray:
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    return _finite_derived_array(difference, name=name)


def _finite_product(left: ArrayLike, right: ArrayLike, *, name: str) -> FloatArray:
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        product = np.asarray(left, dtype=np.float64) * np.asarray(right, dtype=np.float64)
    return _finite_derived_array(product, name=name)


def _finite_divide(numerator: ArrayLike, denominator: ArrayLike, *, name: str) -> FloatArray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        quotient = np.asarray(numerator, dtype=np.float64) / np.asarray(
            denominator,
            dtype=np.float64,
        )
    return _finite_derived_array(quotient, name=name)


def _safe_column_mean(values: FloatArray, *, name: str) -> FloatArray:
    return _finite_derived_array(_range_normalized_column_mean(values), name=name)


def _safe_biplot_scaling_factors(
    scores: FloatArray,
    loadings: FloatArray,
) -> FloatArray:
    score_maxima = np.max(np.abs(scores), axis=0)
    loading_maxima = np.max(np.abs(loadings), axis=0)
    if np.any(score_maxima == 0.0):
        raise ValueError("Selected PLS score columns must have nonzero norm.")
    if np.any(loading_maxima == 0.0):
        raise ValueError("Selected PLS X-loading columns must have nonzero norm.")

    normalized_scores = scores / score_maxima[None, :]
    normalized_loadings = loadings / loading_maxima[None, :]
    score_norm_factors = np.sqrt(np.sum(normalized_scores * normalized_scores, axis=0))
    loading_norm_factors = np.sqrt(
        np.sum(normalized_loadings * normalized_loadings, axis=0)
    )
    log_factors = 0.5 * (
        np.log(loading_maxima)
        + np.log(loading_norm_factors)
        - np.log(score_maxima)
        - np.log(score_norm_factors)
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaling_factors = np.exp(log_factors)
    scaling_factors = _finite_derived_array(
        scaling_factors,
        name="biplot scaling_factors",
    )
    if np.any(scaling_factors == 0.0):
        raise ValueError("biplot scaling_factors cannot be represented as positive float64 values.")
    return scaling_factors


def _safe_squared_row_norms(values: FloatArray, *, name: str) -> FloatArray:
    maxima = np.max(np.abs(values), axis=1)
    squared_norms = np.zeros(values.shape[0], dtype=np.float64)
    nonzero = maxima > 0.0
    if np.any(nonzero):
        normalized = values[nonzero, :] / maxima[nonzero, None]
        normalized_squares = np.sum(normalized * normalized, axis=1)
        limits = np.sqrt(np.finfo(np.float64).max / normalized_squares)
        if np.any(maxima[nonzero] > limits):
            raise ValueError(f"{name} cannot be represented as finite float64 values.")
        squared_norms[nonzero] = (
            maxima[nonzero] * maxima[nonzero] * normalized_squares
        )
    return _finite_derived_array(squared_norms, name=name)
