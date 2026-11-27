"""Public Π-PLS regression estimator with fit-local predictor rank."""

from __future__ import annotations

import warnings
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    MultiOutputMixin,
    RegressorMixin,
    TransformerMixin,
    clone,
)
from sklearn.metrics import r2_score
from sklearn.utils.validation import check_array, check_is_fitted

from ._core import (
    PiPLSCoreResult,
    PredictorDecomposition,
    ResponseSubspace,
    _as_positive_int,
    _as_response_subspace,
    _decompose_predictors,
    _fit_from_predictor_basis,
    fit_pipls_core,
)
from ._sklearn_compat import _validate_estimator_data
from .decomposition import PiPLSDecomposition
from .exceptions import PredictorRankSupportWarning
from .metrics import _safe_column_mean, _safe_sample_scale
from .selection import EPVRank, FixedRank, _epv_rank_limit

__all__ = ["PiPLSRegression"]

FloatArray = NDArray[np.float64]
_MIN_SAMPLES_PER_RANK = 3.0


class PiPLSRegression(
    ClassNamePrefixFeaturesOutMixin,  # type: ignore[misc]
    TransformerMixin,  # type: ignore[misc]
    RegressorMixin,  # type: ignore[misc]
    MultiOutputMixin,  # type: ignore[misc]
    BaseEstimator,  # type: ignore[misc]
):
    r"""Π-PLS regression with prescribed components and fit-local rank.

    Parameters
    ----------
    n_components : int
        Required number of paired latent modes $h$. It must satisfy
        ``1 <= n_components <= min(n_targets, predictor_rank_)``.
    rank_selection : FixedRank or EPVRank or None, default=None
        None uses EPVRank(), resolved per training partition without changing the rule.
        Fixed rank cannot exceed min(n_features, n_samples - 1) or numerical rank.
    response_subspace : {"cross_covariance", "least_squares"}, default="cross_covariance"
        Construction of response basis $\mathbf{C}$. ``"cross_covariance"`` follows
        the published method; ``"least_squares"`` is an RRR-inspired software extension.
    scale_x : bool, default=True
        Scale centered predictors by training-sample standard deviations
        (one for constant columns).
    scale_y : bool, default=True
        Scale centered responses by training-sample standard deviations
        (one for constant columns).
    copy : bool, default=True
        If true, preserve the supplied arrays. If false, fitting may reuse writable
        float64 storage; dtype conversion or unsafe aliasing can still require copies.

    Attributes
    ----------
    n_features_in_ : int
        Number of predictor columns seen during fitting.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Predictor names seen during fitting. Defined only when all input feature
        names are strings.
    n_targets_ : int
        Number of response columns seen during fitting.
    predictor_rank_ : int
        Realized retained predictor rank.
    n_components_ : int
        Realized number of paired components.
    selection_ : Selection
        Exact immutable search selection, present only after fitting through
        PiPLSSearchCV. A subsequent fit of this regression clears it.
    decomposition_ : PiPLSDecomposition
        Immutable Π-PLS predictor directions, dilations, response directions,
        and numerical diagnostics.
    coef_ : ndarray of shape (n_targets_, n_features_in_)
        Regression coefficients in original predictor and response units.
    intercept_ : ndarray of shape (n_targets_,)
        Regression intercept in original response units.
    x_mean_ : ndarray of shape (n_features_in_,)
        Predictor means learned from the training data.
    y_mean_ : ndarray of shape (n_targets_,)
        Response means learned from the training data.
    x_scale_ : ndarray of shape (n_features_in_,)
        Predictor scales learned from the training data, or ones when effective
        predictor scaling is disabled. Constant columns receive scale one.
    y_scale_ : ndarray of shape (n_targets_,)
        Response scales learned from the training data, or ones when effective
        response scaling is disabled. Constant columns receive scale one.
    x_rotations_ : ndarray of shape (n_features_in_, n_components)
        Predictor directions.
    y_rotations_ : ndarray of shape (n_targets_, n_components)
        Response directions.
    x_scores_ : ndarray of shape (n_samples, n_components)
        Training predictor scores.
    y_scores_ : ndarray of shape (n_samples, n_components)
        Training response scores.
    x_loadings_ : ndarray of shape (n_features_in_, n_components)
        Least-squares predictor loadings for reconstructing centered/scaled X.
    y_loadings_ : ndarray of shape (n_targets_, n_components)
        Least-squares response loadings for reconstructing centered/scaled y.

    Notes
    -----
    This estimator performs no CV; use :class:`pipls.PiPLSSearchCV` for selection.
    Constructor changes configure the next fit; prediction, transformation and
    reconstruction use the existing fitted state.
    """

    def __init__(
        self,
        *,
        n_components: int,
        rank_selection: FixedRank | EPVRank | None = None,
        response_subspace: ResponseSubspace = "cross_covariance",
        scale_x: bool | np.bool_ = True,
        scale_y: bool | np.bool_ = True,
        copy: bool | np.bool_ = True,
    ) -> None:
        self.n_components = n_components
        self.scale_x = scale_x
        self.scale_y = scale_y
        self.copy = copy
        self.rank_selection = rank_selection
        self.response_subspace = response_subspace

    def fit(self, X: ArrayLike, y: ArrayLike) -> PiPLSRegression:
        """Fit one Π-PLS model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Predictor matrix. Sparse input is not supported.
        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            Response vector or matrix.

        Returns
        -------
        self : PiPLSRegression
            Fitted estimator.
        """

        return self._fit_with_predictor_decomposition(X, y)

    def _fit_with_predictor_decomposition(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        predictor_decomposition: PredictorDecomposition | None = None,
    ) -> PiPLSRegression:
        """Fit transactionally, optionally reusing a training-local exact basis."""
        _clear_fitted_state(self)
        try:
            return self._fit(X, y, predictor_decomposition=predictor_decomposition)
        except np.linalg.LinAlgError as error:
            _clear_fitted_state(self)
            raise ValueError(
                "Pi-PLS fitting failed during numerical decomposition."
            ) from error
        except Exception:
            _clear_fitted_state(self)
            raise

    def _fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        predictor_decomposition: PredictorDecomposition | None = None,
    ) -> PiPLSRegression:
        self._validate_constructor_parameters()
        validated = _validate_estimator_data(
            self,
            X,
            y,
            reset=True,
            accept_sparse=False,
            dtype=np.float64,
            multi_output=True,
            y_numeric=True,
            ensure_min_samples=2,
            copy=self.copy,
        )
        X_checked, y_checked = cast(tuple[ArrayLike, ArrayLike], validated)
        X_array = np.asarray(X_checked, dtype=np.float64)
        y_array_raw = np.asarray(y_checked, dtype=np.float64)
        if self.copy:
            y_array_raw = y_array_raw.copy()
        if not X_array.flags.writeable:
            X_array = X_array.copy()
        if not y_array_raw.flags.writeable or np.may_share_memory(X_array, y_array_raw):
            y_array_raw = y_array_raw.copy()
        self._y_was_1d = y_array_raw.ndim == 1
        y_array = y_array_raw.reshape(-1, 1) if self._y_was_1d else y_array_raw

        self.n_targets_ = int(y_array.shape[1])
        if self.n_components > self.n_targets_:
            raise ValueError(
                "n_components must not exceed the number of response columns: "
                f"got n_components={self.n_components}, n_targets={self.n_targets_}."
            )

        n_samples, n_features = X_array.shape
        max_predictor_rank = min(n_features, n_samples - 1)
        rule = self._resolved_rank_rule()
        self._fitted_rank_rule_ = clone(rule)
        if isinstance(rule, FixedRank):
            predictor_rank = int(rule.rank)
        else:
            predictor_rank = _epv_rank_limit(
                rule, n_samples=n_samples, n_features=n_features
            )
        if predictor_rank > max_predictor_rank:
            raise ValueError(
                "predictor_rank must satisfy predictor_rank <= min(n_features, "
                "n_samples - 1) after centering; "
                f"got predictor_rank={predictor_rank}, n_features={n_features}, "
                f"n_samples={n_samples}."
            )
        if isinstance(rule, FixedRank):
            _warn_rank_support(n_samples, predictor_rank)
        self._fit_fixed_rank(
            X_array,
            y_array,
            predictor_rank=predictor_rank,
            automatic_rank=isinstance(rule, EPVRank),
            predictor_decomposition=predictor_decomposition,
        )
        return self

    def predict(self, X: ArrayLike, copy: bool = True) -> FloatArray:
        """Predict responses in their original units.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Predictor matrix.
        copy : bool, default=True
            Whether validation may copy ``X``.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,) or (n_samples, n_targets)
            Predictions in original response units. A one-dimensional response
            supplied to ``fit`` produces one-dimensional predictions.
        """

        check_is_fitted(self, attributes=["coef_", "intercept_"])
        X_checked = cast(
            FloatArray,
            _validate_estimator_data(
                self,
                X,
                reset=False,
                accept_sparse=False,
                dtype=np.float64,
                copy=copy,
            ),
        )
        with np.errstate(over="ignore", invalid="ignore"):
            prediction: FloatArray = (
                np.asarray(X_checked, dtype=np.float64) @ self.coef_.T + self.intercept_
            )
        _require_finite_output(prediction, operation="Prediction")
        if self._y_was_1d:
            return prediction[:, 0]
        return prediction

    def transform(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
        copy: bool = True,
    ) -> FloatArray | tuple[FloatArray, FloatArray]:
        """Transform predictors, and optionally responses, to latent scores.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Predictor matrix.
        y : array-like of shape (n_samples,) or (n_samples, n_targets), optional
            Response vector or matrix.
        copy : bool, default=True
            Whether validation may copy the supplied arrays.

        Returns
        -------
        x_scores : ndarray of shape (n_samples, n_components)
            Predictor scores when ``y`` is omitted.
        (x_scores, y_scores) : tuple of ndarray
            Predictor and response scores when ``y`` is supplied. Both arrays
            have shape ``(n_samples, n_components)``.
        """

        check_is_fitted(self, attributes=["x_rotations_", "y_rotations_", "x_mean_", "y_mean_"])
        X_checked = cast(
            FloatArray,
            _validate_estimator_data(
                self,
                X,
                reset=False,
                accept_sparse=False,
                dtype=np.float64,
                copy=copy,
            ),
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            X_cs = (np.asarray(X_checked, dtype=np.float64) - self.x_mean_) / self.x_scale_
            x_scores = X_cs @ self.x_rotations_
        _require_finite_output(x_scores, operation="Predictor transformation")
        if y is None:
            return x_scores

        y_checked = check_array(
            y,
            ensure_2d=False,
            dtype=np.float64,
            ensure_min_samples=X_cs.shape[0],
            copy=copy,
        )
        y_array = np.asarray(y_checked, dtype=np.float64)
        if y_array.ndim == 1:
            y_array = y_array.reshape(-1, 1)
        if y_array.shape[0] != X_cs.shape[0]:
            raise ValueError(
                "X and y must contain the same number of samples: "
                f"got {X_cs.shape[0]} and {y_array.shape[0]}."
            )
        if y_array.shape[1] != self.n_targets_:
            raise ValueError(
                "y has an incompatible number of targets: "
                f"expected {self.n_targets_}, got {y_array.shape[1]}."
            )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            y_cs = (y_array - self.y_mean_) / self.y_scale_
            y_scores = y_cs @ self.y_rotations_
        _require_finite_output(y_scores, operation="Response transformation")
        return x_scores, y_scores

    def fit_transform(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Fit the model and return predictor and response scores.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Predictor matrix.
        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            Response vector or matrix. ``y`` is required.

        Returns
        -------
        x_scores, y_scores : tuple of ndarray
            Training predictor and response scores, each with shape
            ``(n_samples, n_components)``.
        """

        if y is None:
            raise ValueError("y is required to fit PiPLSRegression.")
        self.fit(X, y)
        return self.x_scores_.copy(), self.y_scores_.copy()

    def inverse_transform(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
    ) -> FloatArray | tuple[FloatArray, FloatArray]:
        """Reconstruct predictors, and optionally responses, from latent scores.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)
            Predictor scores.
        y : array-like of shape (n_samples, n_components), optional
            Response scores.

        Returns
        -------
        X_reconstructed : ndarray of shape (n_samples, n_features_in_)
            Predictor reconstruction when ``y`` is omitted.
        (X_reconstructed, y_reconstructed) : tuple of ndarray
            Predictor and response reconstructions when ``y`` is supplied.

        Notes
        -----
        Reconstruction is least-squares and is exact only when the retained
        latent spaces span the corresponding centered/scaled data spaces.
        """

        check_is_fitted(self, attributes=["x_loadings_", "y_loadings_"])
        x_scores = check_array(X, ensure_2d=True, dtype=np.float64)
        if x_scores.shape[1] != self.n_components_:
            raise ValueError(
                "X has an incompatible number of latent components: "
                f"expected {self.n_components_}, got {x_scores.shape[1]}."
            )
        with np.errstate(over="ignore", invalid="ignore"):
            X_original = (x_scores @ self.x_loadings_.T) * self.x_scale_ + self.x_mean_
        _require_finite_output(X_original, operation="Predictor reconstruction")
        if y is None:
            return np.asarray(X_original, dtype=np.float64)

        y_scores = check_array(y, ensure_2d=False, dtype=np.float64)
        if y_scores.ndim == 1:
            y_scores = y_scores.reshape(-1, 1)
        if y_scores.shape[0] != x_scores.shape[0]:
            raise ValueError(
                "X and y scores must contain the same number of samples: "
                f"got {x_scores.shape[0]} and {y_scores.shape[0]}."
            )
        if y_scores.shape[1] != self.n_components_:
            raise ValueError(
                "y has an incompatible number of latent components: "
                f"expected {self.n_components_}, got {y_scores.shape[1]}."
            )
        with np.errstate(over="ignore", invalid="ignore"):
            y_original = (y_scores @ self.y_loadings_.T) * self.y_scale_ + self.y_mean_
        _require_finite_output(y_original, operation="Response reconstruction")
        return (
            np.asarray(X_original, dtype=np.float64),
            np.asarray(y_original, dtype=np.float64),
        )

    def score(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        r"""Return uniformly averaged $R^2$ in original response units.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Predictor matrix.
        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            Observed responses.
        sample_weight : array-like of shape (n_samples,), optional
            Sample weights passed to :func:`sklearn.metrics.r2_score`.

        Returns
        -------
        score : float
            Uniform average of response-wise $R^2$ values.
        """

        return float(
            r2_score(
                y,
                self.predict(X),
                sample_weight=sample_weight,
                multioutput="uniform_average",
            )
        )

    def _more_tags(self) -> dict[str, bool]:
        """Legacy scikit-learn tags for releases before the Tags dataclasses."""

        return {"multioutput": True, "poor_score": True}

    def __sklearn_tags__(self) -> Any:
        """Declare multi-output regression and PLS-like score expectations."""

        parent = getattr(super(), "__sklearn_tags__", None)
        if parent is None:  # pragma: no cover - scikit-learn 1.4/1.5
            return self._more_tags()
        tags = parent()
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = True
        if tags.regressor_tags is not None:
            tags.regressor_tags.poor_score = True
        return tags

    def _fit_fixed_rank(
        self,
        X: FloatArray,
        y: FloatArray,
        *,
        predictor_rank: int,
        automatic_rank: bool,
        predictor_decomposition: PredictorDecomposition | None = None,
    ) -> None:
        self.x_mean_, self.x_scale_ = _preprocess_predictor_block(
            X,
            scale=bool(self.scale_x),
        )
        self.y_mean_ = _safe_column_mean(y)
        # Check centering before modifying the caller's response buffer.
        centered = y - self.y_mean_
        if not np.all(np.isfinite(centered)):
            raise ValueError("Centering y_train produced nonfinite values.")
        self._response_scale_for_scoring_ = _safe_sample_scale(centered)
        y[...] = centered
        del centered

        if self.scale_y:
            self.y_scale_ = self._response_scale_for_scoring_.copy()
            _scale_training_block(y, self.y_scale_, operation="Response scaling")
        else:
            self.y_scale_ = np.ones(y.shape[1], dtype=np.float64)

        X_cs = X
        y_cs = y
        _check_core_product_range(X_cs, y_cs)
        if predictor_decomposition is not None:
            basis, verified_rank, _ = predictor_decomposition
            if (
                basis.shape[0] != X_cs.shape[1]
                or basis.shape[1] < min(predictor_rank, verified_rank)
            ):
                raise ValueError("Incompatible cached exact predictor decomposition.")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if automatic_rank:
                decomposition = (
                    _decompose_predictors(
                        X_cs,
                        predictor_rank=predictor_rank,
                    )
                    if predictor_decomposition is None
                    else predictor_decomposition
                )
                basis, verified_rank, tolerance = decomposition
                predictor_rank = min(predictor_rank, verified_rank)
                if predictor_rank < 1:
                    raise ValueError("No positive predictor rank is numerically feasible for EPV.")
                if self.n_components > predictor_rank:
                    raise ValueError(
                        "n_components must not exceed the resolved EPV predictor rank; "
                        f"got n_components={self.n_components}, predictor_rank={predictor_rank}."
                    )
                _warn_rank_support(X_cs.shape[0], predictor_rank)
                result = _fit_from_predictor_basis(
                    X_cs,
                    y_cs,
                    decomposition=(
                        basis[:, :predictor_rank], verified_rank, tolerance
                    ),
                    n_components=self.n_components,
                    response_subspace=self.response_subspace,
                )
            else:
                result = fit_pipls_core(
                    X_cs,
                    y_cs,
                    predictor_rank=predictor_rank,
                    n_components=self.n_components,
                    response_subspace=self.response_subspace,
                    predictor_decomposition=predictor_decomposition,
                )

        _require_finite_core_result(result)
        self.predictor_rank_ = predictor_rank
        self.n_components_ = int(self.n_components)
        self.decomposition_ = PiPLSDecomposition._from_core_result(result)
        self.x_rotations_ = self.decomposition_.predictor_directions
        self.y_rotations_ = self.decomposition_.response_directions
        self._n_features_out = self.n_components

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            coef_matrix = (
                result.standardized_regression_map
                * self.y_scale_[None, :]
                / self.x_scale_[:, None]
            )
            self.coef_ = np.asarray(coef_matrix.T, dtype=np.float64)
            self.intercept_ = self.y_mean_ - self.x_mean_ @ coef_matrix
            self.x_scores_ = X_cs @ self.x_rotations_
            self.y_scores_ = y_cs @ self.y_rotations_
        for name in ("coef_", "intercept_", "x_scores_", "y_scores_"):
            _require_finite_output(getattr(self, name), operation=f"Fitted {name}")
        x_loadings, _, _, _ = np.linalg.lstsq(self.x_scores_, X_cs, rcond=None)
        y_loadings, _, _, _ = np.linalg.lstsq(self.y_scores_, y_cs, rcond=None)
        self.x_loadings_ = np.asarray(x_loadings.T, dtype=np.float64)
        self.y_loadings_ = np.asarray(y_loadings.T, dtype=np.float64)
        _require_finite_output(self.x_loadings_, operation="Fitted x_loadings_")
        _require_finite_output(self.y_loadings_, operation="Fitted y_loadings_")

    def _resolved_rank_rule(self) -> FixedRank | EPVRank:
        if self.rank_selection is None:
            return EPVRank()
        if not isinstance(self.rank_selection, (FixedRank, EPVRank)):
            raise ValueError("rank_selection must be FixedRank or EPVRank for direct regression.")
        return self.rank_selection

    def _validate_constructor_parameters(self) -> None:
        _as_positive_int(self.n_components, name="n_components")
        rule = self._resolved_rank_rule()
        rule._validate()
        _as_response_subspace(self.response_subspace)
        if isinstance(rule, FixedRank) and self.n_components > rule.rank:
            raise ValueError(
                "n_components must satisfy n_components <= predictor_rank; "
                f"got n_components={self.n_components}, "
                f"predictor_rank={rule.rank}."
            )
        for name, value in (
            ("scale_x", self.scale_x), ("scale_y", self.scale_y), ("copy", self.copy),
        ):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be boolean; got {value!r}.")


def _warn_rank_support(n_samples: int, predictor_rank: int) -> None:
    if n_samples < _MIN_SAMPLES_PER_RANK * predictor_rank:
        warnings.warn(
            f"The fitted model has {n_samples / predictor_rank:.3g} samples per "
            "retained predictor-rank direction, below the recommended minimum of "
            f"{_MIN_SAMPLES_PER_RANK:g}. "
            "The model may have poor statistical support; use external validation.",
            PredictorRankSupportWarning,
            stacklevel=3,
        )


def _preprocess_predictor_block(
    X: FloatArray,
    *,
    scale: bool,
) -> tuple[FloatArray, FloatArray]:
    """Center and optionally scale one writable predictor training block."""

    x_mean = _safe_column_mean(X)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        X -= x_mean
    _require_finite_output(X, operation="Predictor centering")

    if scale:
        x_scale = _safe_sample_scale(X)
        _scale_training_block(X, x_scale, operation="Predictor scaling")
    else:
        x_scale = np.ones(X.shape[1], dtype=np.float64)
    return x_mean, x_scale


def _scale_training_block(
    values: FloatArray, scale: FloatArray, *, operation: str,
) -> None:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        values /= scale
    _require_finite_output(values, operation=operation)


def _verified_predictor_decomposition(
    estimator: PiPLSRegression,
    X: ArrayLike,
    *,
    predictor_rank: int,
) -> PredictorDecomposition:
    """Verify the predictor decomposition after the estimator's X preprocessing."""

    probe = estimator.set_params(n_components=1, rank_selection=FixedRank(predictor_rank))
    probe._validate_constructor_parameters()
    X_checked = check_array(
        X,
        ensure_2d=True,
        dtype=np.float64,
        ensure_min_samples=2,
        copy=True,
    )
    X_array = np.asarray(X_checked, dtype=np.float64)
    _preprocess_predictor_block(X_array, scale=bool(probe.scale_x))

    return _decompose_predictors(
        X_array,
        predictor_rank=predictor_rank,
    )


def _clear_fitted_state(estimator: BaseEstimator) -> None:
    for name in tuple(vars(estimator)):
        if name.endswith("_") or name in {"_n_features_out", "_y_was_1d"}:
            delattr(estimator, name)


def _check_core_product_range(X: FloatArray, y: FloatArray) -> None:
    x_max = float(np.max(np.abs(X)))
    y_max = float(np.max(np.abs(y)))
    if x_max == 0.0 or y_max == 0.0:
        return
    log_bound = np.log(x_max) + np.log(y_max) + np.log(X.shape[0])
    if log_bound >= np.log(np.finfo(np.float64).max):
        raise FloatingPointError(
            "Pi-PLS cross-products may overflow; enable predictor and/or response scaling, "
            "or rescale the input data."
        )


def _require_finite_core_result(result: PiPLSCoreResult) -> None:
    for value in (result.Pi, result.C, result.W, result.P, result.D, result.Q):
        if not np.all(np.isfinite(value)):
            raise FloatingPointError(
                "Pi-PLS fitting produced nonfinite factorization values."
            )


def _require_finite_output(value: ArrayLike, *, operation: str) -> None:
    if not np.all(np.isfinite(np.asarray(value, dtype=np.float64))):
        raise FloatingPointError(
            f"{operation} produced values that are not representable as finite float64."
        )
