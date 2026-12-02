from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from pipls import PiPLSRegression
from pipls.inspection import (
    BiplotCoordinates,
    ObservationDiagnostics,
    biplot_coordinates,
    observation_diagnostics,
)

ModelKind = Literal["pls", "pipls"]


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(441)
    X = rng.normal(size=(36, 7))
    Y = X[:, :3] @ np.array(
        [
            [1.0, -0.5, 0.2],
            [0.4, 0.8, -0.3],
            [-0.2, 0.3, 0.9],
        ]
    ) + 0.1 * rng.normal(size=(36, 3))
    return X, Y


def _fitted_model(kind: ModelKind) -> tuple[Any, np.ndarray]:
    X, Y = _data()
    if kind == "pls":
        model = PLSRegression(n_components=3, scale=True).fit(X, Y)
    else:
        model = PiPLSRegression(
            n_components=3,
            predictor_rank=5,
            scale_x=True,
            scale_y=True,
        ).fit(X, Y)
    return model, X


@pytest.mark.parametrize("kind", ["pls", "pipls"])
def test_observation_diagnostics_match_model_coordinate_calculation(kind: ModelKind) -> None:
    model, X = _fitted_model(kind)
    center = X.mean(axis=0) if kind == "pls" else model.x_mean_
    scale = X.std(axis=0, ddof=1) if kind == "pls" else model.x_scale_
    scores = model.x_scores_
    residuals = (X - center) / scale - scores @ model.x_loadings_.T
    diagnostics = observation_diagnostics(scores, residuals, training_scores=scores)

    centered_scores = scores - scores.mean(axis=0)
    covariance = centered_scores.T @ centered_scores / (len(scores) - 1)
    expected_distance = np.einsum(
        "ij,jk,ik->i", centered_scores, np.linalg.pinv(covariance), centered_scores,
    )
    reconstructed = np.asarray(model.inverse_transform(scores), dtype=np.float64)
    expected_residual = np.sum(((X - reconstructed) / scale) ** 2, axis=1)

    assert isinstance(diagnostics, ObservationDiagnostics)
    np.testing.assert_allclose(diagnostics.score_distance, expected_distance)
    np.testing.assert_allclose(diagnostics.x_reconstruction_residual, expected_residual)
    assert diagnostics.score_distance.shape == (len(X),)
    assert not diagnostics.score_distance.flags.writeable
    assert not diagnostics.x_reconstruction_residual.flags.writeable


@pytest.mark.parametrize("kind", ["pls", "pipls"])
def test_observation_diagnostics_accept_external_observations(kind: ModelKind) -> None:
    model, X = _fitted_model(kind)
    X_test = np.random.default_rng(442).normal(loc=2.0, size=(5, X.shape[1]))
    scores = model.transform(X_test)
    scale = X.std(axis=0, ddof=1) if kind == "pls" else model.x_scale_
    residuals = (X_test - model.inverse_transform(scores)) / scale
    training_scores = model.x_scores_
    diagnostics = observation_diagnostics(scores, residuals, training_scores=training_scores)
    centered = scores - training_scores.mean(axis=0)
    expected = np.einsum(
        "ij,jk,ik->i", centered, np.linalg.pinv(np.cov(training_scores, rowvar=False)), centered,
    )
    np.testing.assert_allclose(diagnostics.score_distance, expected)
    np.testing.assert_allclose(diagnostics.x_reconstruction_residual, np.sum(residuals**2, axis=1))
    single = observation_diagnostics(scores[:1], residuals[:1], training_scores=training_scores)
    np.testing.assert_allclose(single.score_distance, expected[:1])
    np.testing.assert_allclose(single.x_reconstruction_residual, np.sum(residuals[:1]**2, axis=1))


def test_observation_diagnostics_validate_input_matrices() -> None:
    scores = np.eye(2)
    residuals = np.ones((2, 3))
    with pytest.raises(ValueError, match="same number of observations"):
        observation_diagnostics(scores, residuals[:1], training_scores=scores)
    with pytest.raises(ValueError, match="same number of components"):
        observation_diagnostics(scores, residuals, training_scores=np.eye(3))
    with pytest.raises(ValueError, match="at least two training observations"):
        observation_diagnostics(scores, residuals, training_scores=scores[:1])
    for invalid, message in (
        (np.ones(2), "two-dimensional"),
        (np.empty((0, 2)), "at least one row and one column"),
        (np.full((2, 2), np.nan), "finite values"),
        (np.eye(2, dtype=complex), "real-valued"),
    ):
        with pytest.raises(ValueError, match=f"x_scores.*{message}"):
            observation_diagnostics(invalid, residuals, training_scores=scores)
        with pytest.raises(ValueError, match=f"x_residuals.*{message}"):
            observation_diagnostics(scores, invalid, training_scores=scores)
        with pytest.raises(ValueError, match=f"training_scores.*{message}"):
            observation_diagnostics(scores, residuals, training_scores=invalid)


@pytest.mark.parametrize("scale_x", [True, False])
def test_observation_diagnostics_follow_fitted_predictor_scaling(scale_x: bool) -> None:
    X, Y = _data()
    unit_factors = np.geomspace(0.1, 100.0, X.shape[1])
    results = []
    for predictors in (X, X * unit_factors):
        model = PiPLSRegression(
            n_components=3, predictor_rank=5, scale_x=scale_x,
        ).fit(predictors, Y)
        scores = model.x_scores_
        residuals = (predictors - model.x_mean_) / model.x_scale_ - scores @ model.x_loadings_.T
        diagnostics = observation_diagnostics(scores, residuals, training_scores=scores)
        reconstructed = model.inverse_transform(scores)
        expected = np.sum(((predictors - reconstructed) / model.x_scale_) ** 2, axis=1)
        np.testing.assert_allclose(diagnostics.x_reconstruction_residual, expected)
        results.append(diagnostics)
    if scale_x:
        np.testing.assert_allclose(results[0].score_distance, results[1].score_distance)
        np.testing.assert_allclose(
            results[0].x_reconstruction_residual, results[1].x_reconstruction_residual,
        )


@pytest.mark.parametrize("kind", ["pls", "pipls"])
def test_biplot_coordinates_preserve_reconstruction_and_balance_norms(
    kind: ModelKind,
) -> None:
    model, _ = _fitted_model(kind)
    scores_before = model.x_scores_.copy()
    loadings_before = model.x_loadings_.copy()

    coordinates = biplot_coordinates(model.x_scores_, model.x_loadings_, components=(0, 2))

    assert isinstance(coordinates, BiplotCoordinates)
    expected = model.x_scores_[:, [0, 2]] @ model.x_loadings_[:, [0, 2]].T
    reconstructed = coordinates.sample_coordinates @ coordinates.predictor_coordinates.T
    np.testing.assert_allclose(reconstructed, expected)
    np.testing.assert_allclose(
        np.linalg.norm(coordinates.sample_coordinates, axis=0),
        np.linalg.norm(coordinates.predictor_coordinates, axis=0),
    )
    np.testing.assert_array_equal(coordinates.component_indices, np.array([0, 2]))
    assert coordinates.sample_coordinates.shape[0] == model.x_scores_.shape[0]
    assert coordinates.predictor_coordinates.shape[0] == model.x_loadings_.shape[0]
    for values in (
        coordinates.sample_coordinates,
        coordinates.predictor_coordinates,
        coordinates.component_indices,
        coordinates.scaling_factors,
    ):
        assert not values.flags.writeable
    np.testing.assert_array_equal(model.x_scores_, scores_before)
    np.testing.assert_array_equal(model.x_loadings_, loadings_before)


@pytest.mark.parametrize(
    ("components", "message"),
    [
        ((0,), "exactly two"),
        ((0, 0), "distinct"),
        ((0, 3), "must lie"),
    ],
)
def test_biplot_coordinates_reject_invalid_component_selections(
    components: tuple[int, ...],
    message: str,
) -> None:
    model, _ = _fitted_model("pls")
    with pytest.raises(ValueError, match=message):
        biplot_coordinates(model.x_scores_, model.x_loadings_, components=components)


def test_biplot_coordinates_reject_zero_norm_columns() -> None:
    scores = np.eye(2)
    loadings = np.eye(2)
    with pytest.raises(ValueError, match="X-loading columns"):
        biplot_coordinates(scores, np.zeros_like(loadings))
    with pytest.raises(ValueError, match="score columns"):
        biplot_coordinates(np.zeros_like(scores), loadings)


def test_biplot_coordinates_validate_input_matrices() -> None:
    scores = np.eye(2)
    loadings = np.eye(2)
    with pytest.raises(ValueError, match="same number of components"):
        biplot_coordinates(scores, np.ones((3, 3)))
    for invalid, message in (
        (np.ones(2), "two-dimensional"),
        (np.empty((0, 2)), "at least one row and one column"),
        (np.full((2, 2), np.nan), "finite values"),
        (np.eye(2, dtype=complex), "real-valued"),
    ):
        with pytest.raises(ValueError, match=f"x_scores.*{message}"):
            biplot_coordinates(invalid, loadings)
        with pytest.raises(ValueError, match=f"x_loadings.*{message}"):
            biplot_coordinates(scores, invalid)


def test_biplot_coordinates_handle_extreme_representable_norms() -> None:
    scores = np.array([[1.0e200, 0.0], [0.0, 1.0e200]])
    loadings = np.array([[1.0e-200, 0.0], [0.0, 1.0e-200]])

    with np.errstate(all="raise"):
        coordinates = biplot_coordinates(scores, loadings)

    assert np.all(np.isfinite(coordinates.sample_coordinates))
    assert np.all(np.isfinite(coordinates.predictor_coordinates))
    np.testing.assert_allclose(
        coordinates.sample_coordinates @ coordinates.predictor_coordinates.T,
        np.eye(2),
    )


def test_observation_diagnostics_handle_extreme_score_covariance() -> None:
    scores = np.array([[-1.0e200, 0.0], [1.0e200, 0.0], [0.0, 1.0e200]])
    with np.errstate(all="raise"):
        diagnostics = observation_diagnostics(scores, np.zeros((3, 2)), training_scores=scores)

    np.testing.assert_allclose(diagnostics.score_distance, np.full(3, 4.0 / 3.0))
    np.testing.assert_array_equal(diagnostics.x_reconstruction_residual, np.zeros(3))
    # A singular covariance uses the Moore--Penrose inverse, not an ordinary inverse.
    singular_scores = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
    singular = observation_diagnostics(
        singular_scores, np.zeros((3, 2)), training_scores=singular_scores,
    )
    np.testing.assert_allclose(singular.score_distance, [1.0, 0.0, 1.0], atol=1e-14)


def test_observation_diagnostics_reject_unrepresentable_reconstruction_residuals() -> None:
    scores = np.eye(2)
    residuals = np.array([[np.finfo(np.float64).max, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="x_reconstruction_residual cannot be represented"):
        observation_diagnostics(scores, residuals, training_scores=scores)
