import pickle

import numpy as np
import pytest
from sklearn.base import clone

from pipls import PiPLSRegression
from pipls.selection import FixedRank


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(12)
    X = rng.normal(size=(40, 8))
    B = rng.normal(size=(8, 3))
    Y = X @ B + 0.05 * rng.normal(size=(40, 3))
    return X, Y


def test_fit_exposes_expected_fixed_rank_attributes() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=2, rank_selection=FixedRank(4)).fit(X, Y)

    assert model.predictor_rank_ == 4
    assert not hasattr(model, "max_predictor_rank_")
    assert model.decomposition_.predictor_numerical_rank == X.shape[1]
    assert model.decomposition_.predictor_directions.shape == (8, 2)
    assert model.decomposition_.dilation.shape == (2,)
    assert model.decomposition_.response_directions.shape == (3, 2)
    assert model.coef_.shape == (3, 8)
    assert model.intercept_.shape == (3,)
    assert model.x_scores_.shape == (40, 2)
    assert model.y_scores_.shape == (40, 2)


def test_prediction_matches_affine_attributes() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=2, rank_selection=FixedRank(4)).fit(X, Y)

    np.testing.assert_allclose(model.predict(X), X @ model.coef_.T + model.intercept_)


def test_transform_uses_fitted_centering_and_scaling() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=2, rank_selection=FixedRank(4)).fit(X, Y)

    x_scores, y_scores = model.transform(X, Y)
    np.testing.assert_allclose(x_scores, model.x_scores_)
    np.testing.assert_allclose(y_scores, model.y_scores_)


def test_disabled_scaling_still_centers() -> None:
    X, Y = _data()
    model = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(4),
        scale_x=False,
        scale_y=False,
    ).fit(X, Y)

    np.testing.assert_allclose(model.x_scale_, 1.0)
    np.testing.assert_allclose(model.y_scale_, 1.0)
    np.testing.assert_allclose(np.mean(model.x_scores_, axis=0), 0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("scale_x", "scale_y"),
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_predictor_and_response_scaling_can_be_controlled_independently(
    scale_x: bool,
    scale_y: bool,
) -> None:
    X, Y = _data()
    model = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(4),
        scale_x=scale_x,
        scale_y=scale_y,
    ).fit(X, Y)

    expected_x_scale = np.std(X, axis=0, ddof=1) if scale_x else np.ones(X.shape[1])
    expected_y_scale = np.std(Y, axis=0, ddof=1) if scale_y else np.ones(Y.shape[1])
    np.testing.assert_allclose(model.x_scale_, expected_x_scale)
    np.testing.assert_allclose(model.y_scale_, expected_y_scale)


def test_one_dimensional_response_round_trips_as_one_dimensional() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=1, rank_selection=FixedRank(3)).fit(X, Y[:, 0])

    assert model.predict(X).shape == (X.shape[0],)
    assert isinstance(model.score(X, Y[:, 0]), float)


def test_invalid_constructor_combination_is_rejected() -> None:
    X, Y = _data()
    with pytest.raises(ValueError, match="n_components <= predictor_rank"):
        PiPLSRegression(n_components=3, rank_selection=FixedRank(2)).fit(X, Y)


def test_wrong_feature_count_is_rejected_at_prediction() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=2, rank_selection=FixedRank(4)).fit(X, Y)

    with pytest.raises(ValueError, match="expecting 8 features"):
        model.predict(X[:, :-1])


def test_components_are_required_and_keyword_only() -> None:
    with pytest.raises(TypeError):
        PiPLSRegression()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        PiPLSRegression(rank_selection=FixedRank(1))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        PiPLSRegression(1, rank_selection=FixedRank(1))  # type: ignore[call-arg]


def test_response_subspace_default_and_clone_contract() -> None:
    model = PiPLSRegression(n_components=2, rank_selection=FixedRank(4))

    assert model.response_subspace == "cross_covariance"
    assert model.scale_x is True
    assert model.scale_y is True
    assert model.get_params()["response_subspace"] == "cross_covariance"
    cloned = clone(
        PiPLSRegression(
            n_components=2,
            rank_selection=FixedRank(4),
            response_subspace="least_squares",
        )
    )
    assert cloned.response_subspace == "least_squares"
    assert not hasattr(cloned, "coef_")


def test_explicit_cross_covariance_matches_default_fit_exactly() -> None:
    X, Y = _data()
    default = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(4),
    ).fit(X, Y)
    explicit = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(4),
        response_subspace="cross_covariance",
    ).fit(X, Y)

    np.testing.assert_array_equal(
        explicit.decomposition_.predictor_directions,
        default.decomposition_.predictor_directions,
    )
    np.testing.assert_array_equal(
        explicit.decomposition_.dilation,
        default.decomposition_.dilation,
    )
    np.testing.assert_array_equal(
        explicit.decomposition_.response_directions,
        default.decomposition_.response_directions,
    )
    np.testing.assert_array_equal(explicit.coef_, default.coef_)
    np.testing.assert_array_equal(explicit.intercept_, default.intercept_)
    np.testing.assert_array_equal(explicit.predict(X), default.predict(X))


def test_least_squares_response_subspace_supports_public_fit_surfaces() -> None:
    X, Y = _data()
    model = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(4),
        response_subspace="least_squares",
    ).fit(X, Y)

    prediction = model.predict(X)
    x_scores, y_scores = model.transform(X, Y)
    assert model.response_subspace == "least_squares"
    assert model.decomposition_.predictor_directions.shape == (X.shape[1], 2)
    assert model.decomposition_.response_directions.shape == (Y.shape[1], 2)
    assert prediction.shape == Y.shape
    assert x_scores.shape == (X.shape[0], 2)
    assert y_scores.shape == (X.shape[0], 2)
    assert np.all(np.isfinite(prediction))
    assert np.all(np.isfinite(model.coef_))


@pytest.mark.parametrize("value", ["xcov", "lstsq", "var", 1, None])
def test_invalid_response_subspace_is_rejected_without_fitted_state(value: object) -> None:
    X, Y = _data()
    model = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(4),
        response_subspace=value,  # type: ignore[arg-type]
    )

    with pytest.raises(
        ValueError,
        match='response_subspace must be "cross_covariance" or "least_squares"',
    ):
        model.fit(X, Y)

    assert not hasattr(model, "coef_")
    assert not hasattr(model, "decomposition_")


@pytest.mark.parametrize(
    ("scale_x", "scale_y"),
    [
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ],
)
def test_least_squares_response_subspace_supports_all_scaling_combinations(
    scale_x: bool,
    scale_y: bool,
) -> None:
    X, Y = _data()
    model = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(4),
        response_subspace="least_squares",
        scale_x=scale_x,
        scale_y=scale_y,
    ).fit(X, Y)

    expected_x_scale = (
        np.std(X, axis=0, ddof=1) if scale_x else np.ones(X.shape[1])
    )
    expected_y_scale = (
        np.std(Y, axis=0, ddof=1) if scale_y else np.ones(Y.shape[1])
    )
    np.testing.assert_allclose(model.x_scale_, expected_x_scale)
    np.testing.assert_allclose(model.y_scale_, expected_y_scale)
    expected_coef_matrix = (
        model.decomposition_.standardized_regression_map
        * model.y_scale_[None, :]
        / model.x_scale_[:, None]
    )
    np.testing.assert_allclose(model.coef_.T, expected_coef_matrix)
    assert np.all(np.isfinite(model.predict(X)))
    assert np.all(np.isfinite(model.x_scores_))
    assert np.all(np.isfinite(model.y_scores_))


def test_fitted_least_squares_estimator_pickle_round_trip() -> None:
    X, Y = _data()
    model = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(4),
        response_subspace="least_squares",
        scale_x=True,
        scale_y=False,
    ).fit(X, Y)

    restored = pickle.loads(pickle.dumps(model))

    assert restored.response_subspace == "least_squares"
    np.testing.assert_array_equal(restored.coef_, model.coef_)
    np.testing.assert_array_equal(restored.intercept_, model.intercept_)
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    np.testing.assert_array_equal(
        restored.decomposition_.standardized_regression_map,
        model.decomposition_.standardized_regression_map,
    )


def test_set_params_response_subspace_refit_matches_fresh_estimator() -> None:
    X, Y = _data()
    model = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(4),
        response_subspace="cross_covariance",
    ).fit(X, Y)

    model.set_params(response_subspace="least_squares").fit(X, Y)
    fresh = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(4),
        response_subspace="least_squares",
    ).fit(X, Y)

    assert model.response_subspace == "least_squares"
    np.testing.assert_array_equal(model.coef_, fresh.coef_)
    np.testing.assert_array_equal(model.intercept_, fresh.intercept_)
    np.testing.assert_array_equal(model.predict(X), fresh.predict(X))
    np.testing.assert_array_equal(
        model.decomposition_.standardized_regression_map,
        fresh.decomposition_.standardized_regression_map,
    )


def test_fixed_fit_creates_no_search_state() -> None:
    X, Y = _data()
    model = PiPLSRegression(n_components=2, rank_selection=FixedRank(4)).fit(X, Y)

    assert not hasattr(model, "selection_")
    assert not hasattr(model, "cv_results_")
    assert not hasattr(model, "oof_report_")


def test_decomposition_reports_complete_numerical_rank() -> None:
    X, Y = _data()
    model = PiPLSRegression(
        n_components=2,
        rank_selection=FixedRank(3),
    ).fit(X, Y)
    assert model.decomposition_.predictor_numerical_rank == np.linalg.matrix_rank(
        X - X.mean(axis=0)
    )
