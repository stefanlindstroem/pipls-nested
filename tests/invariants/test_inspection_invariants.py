from __future__ import annotations

import numpy as np

from pipls import PiPLSRegression


def test_balanced_biplot_preserves_selected_score_loading_reconstruction() -> None:
    from pipls.inspection import biplot_coordinates

    rng = np.random.default_rng(2301)
    X = rng.normal(size=(48, 9))
    Y = X[:, :4] @ rng.normal(size=(4, 3)) + 0.05 * rng.normal(size=(48, 3))
    model = PiPLSRegression(
        n_components=3,
        predictor_rank=6,
    ).fit(X, Y)

    coordinates = biplot_coordinates(model.x_scores_, model.x_loadings_, components=(0, 2))

    expected = model.x_scores_[:, [0, 2]] @ model.x_loadings_[:, [0, 2]].T
    actual = coordinates.sample_coordinates @ coordinates.predictor_coordinates.T
    scores = model.x_scores_[:, [0, 2]]
    loadings = model.x_loadings_[:, [0, 2]]
    factors = np.sqrt(np.linalg.norm(loadings, axis=0) / np.linalg.norm(scores, axis=0))
    np.testing.assert_allclose(coordinates.sample_coordinates, scores * factors)
    np.testing.assert_allclose(coordinates.predictor_coordinates, loadings / factors)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        np.linalg.norm(coordinates.sample_coordinates, axis=0),
        np.linalg.norm(coordinates.predictor_coordinates, axis=0),
        rtol=1e-13,
        atol=1e-13,
    )
