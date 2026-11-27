"""Theory-faithful fixed-parameter Π-PLS numerical core.

This private module operates on predictor and response matrices that have already
been centered and, when requested by a caller, scaled. It contains no estimator,
cross-validation, or preprocessing policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
ResponseSubspace = Literal["cross_covariance", "least_squares"]


class PredictorDecomposition(NamedTuple):
    """Exact predictor basis and full-spectrum rank evidence."""

    basis: FloatArray
    numerical_rank: int
    tolerance: float
    singular_values: FloatArray


class _PredictorRankInfeasibleError(ValueError):
    """Report a requested rank above the predictor rank verified by the SVD."""

    def __init__(
        self,
        *,
        requested_rank: int,
        verified_rank: int,
        tolerance: float,
    ) -> None:
        self.requested_rank = requested_rank
        self.verified_rank = verified_rank
        self.tolerance = tolerance
        super().__init__(
            "predictor_rank exceeds the numerical rank of X: "
            f"predictor_rank={requested_rank}, "
            f"numerical_rank={verified_rank}, "
            f"tolerance={tolerance:.6g}."
        )


@dataclass(frozen=True)
class PiPLSCoreResult:
    """Result of the fixed-parameter Π-PLS construction.

    Attributes
    ----------
    Pi:
        Retained predictor basis with shape ``(p, r_pi)``.
    C:
        Response basis with shape ``(q, h)``.
    W:
        Least-squares map with shape ``(r_pi, h)``.
    P:
        Orthonormal predictor directions with shape ``(p, h)``.
    D:
        Nonnegative diagonal dilation matrix with shape ``(h, h)``.
    Q:
        Orthonormal response directions with shape ``(q, h)``.
    numerical_rank:
        Numerical rank of the supplied predictor matrix.
    rank_tolerance:
        Relative-scale tolerance used to assess retained predictor singular
        values.
    """

    Pi: FloatArray
    C: FloatArray
    W: FloatArray
    P: FloatArray
    D: FloatArray
    Q: FloatArray
    numerical_rank: int
    rank_tolerance: float

    @property
    def standardized_regression_map(self) -> FloatArray:
        """Return the centered/scaled regression map with shape ``(p, q)``."""

        standardized_regression_map: FloatArray = self.P @ self.D @ self.Q.T
        return standardized_regression_map


def _cross_covariance_response_basis(
    Z: FloatArray,
    Y: FloatArray,
    *,
    n_components: int,
) -> FloatArray:
    """Return the published cross-covariance-driven response basis."""

    cross_product = Z.T @ Y
    _, _, cross_vt = np.linalg.svd(cross_product, full_matrices=False)
    return np.asarray(cross_vt[:n_components, :].T, dtype=np.float64)


def _least_squares_response_basis(
    Z: FloatArray,
    Y: FloatArray,
    *,
    n_components: int,
) -> FloatArray:
    """Return the RRR-inspired response basis (a software extension)."""

    Z_basis, _ = np.linalg.qr(Z, mode="reduced")
    projected_response = Z_basis.T @ Y
    _, _, response_vt = np.linalg.svd(projected_response, full_matrices=False)
    return np.asarray(response_vt[:n_components, :].T, dtype=np.float64)


def fit_pipls_core(
    X: ArrayLike,
    Y: ArrayLike,
    *,
    predictor_rank: int,
    n_components: int,
    response_subspace: ResponseSubspace = "cross_covariance",
    predictor_decomposition: PredictorDecomposition | None = None,
) -> PiPLSCoreResult:
    r"""Fit the fixed-parameter Π-PLS core to preprocessed matrices.

    Parameters
    ----------
    X:
        Centered, optionally scaled predictor matrix with shape ``(n, p)``.
    Y:
        Centered, optionally scaled response matrix with shape ``(n, q)``.
    predictor_rank:
        Retained predictor-subspace dimension $r_\Pi$.
    n_components:
        Number of paired latent modes $h$.
    response_subspace:
        Private response-basis construction policy. ``"cross_covariance"``
        uses the peer-reviewed construction; ``"least_squares"`` uses the
        least-squares/RRR-inspired software extension from Decision 0155.
    predictor_decomposition:
        Private, verified exact predictor decomposition of the same preprocessed X.
        When supplied, reuse its retained basis rather than factor X again.

    Returns
    -------
    PiPLSCoreResult
        The complete private factorization used by later estimator layers.

    Raises
    ------
    ValueError
        If arrays are nonfinite or incompatible, dimensions are inadmissible,
        or the requested predictor rank exceeds the verified numerical rank.
    """

    X_array = _as_finite_matrix(X, name="X")
    Y_array = _as_finite_matrix(Y, name="Y")

    if X_array.shape[0] != Y_array.shape[0]:
        raise ValueError(
            "X and Y must contain the same number of samples: "
            f"got {X_array.shape[0]} and {Y_array.shape[0]}."
        )

    n_samples, n_features = X_array.shape
    n_targets = Y_array.shape[1]
    if n_samples == 0 or n_features == 0 or n_targets == 0:
        raise ValueError("X and Y must have at least one sample and one column.")

    r_pi = _as_positive_int(predictor_rank, name="predictor_rank")
    h = _as_positive_int(n_components, name="n_components")
    resolved_response_subspace = _as_response_subspace(response_subspace)

    if h > min(r_pi, n_targets):
        raise ValueError(
            "n_components must satisfy n_components <= min(predictor_rank, n_targets); "
            f"got n_components={h}, predictor_rank={r_pi}, n_targets={n_targets}."
        )

    decomposition = (
        _decompose_predictors(X_array, predictor_rank=r_pi)
        if predictor_decomposition is None
        else predictor_decomposition
    )
    Pi, numerical_rank, rank_tolerance, _ = decomposition
    if r_pi > numerical_rank:
        raise _PredictorRankInfeasibleError(
            requested_rank=r_pi,
            verified_rank=numerical_rank,
            tolerance=rank_tolerance,
        )

    return _fit_from_predictor_basis(
        X_array,
        Y_array,
        decomposition=decomposition._replace(basis=Pi[:, :r_pi]),
        n_components=h,
        response_subspace=resolved_response_subspace,
    )


def _fit_from_predictor_basis(
    X_array: FloatArray,
    Y_array: FloatArray,
    *,
    decomposition: PredictorDecomposition,
    n_components: int,
    response_subspace: ResponseSubspace,
) -> PiPLSCoreResult:
    """Complete the numerical construction with an already verified predictor basis."""
    Pi, numerical_rank, rank_tolerance, _ = decomposition
    h = n_components
    Z = X_array @ Pi

    if response_subspace == "cross_covariance":
        C = _cross_covariance_response_basis(
            Z,
            Y_array,
            n_components=h,
        )
    else:
        C = _least_squares_response_basis(
            Z,
            Y_array,
            n_components=h,
        )

    Y_C = Y_array @ C
    W_raw, _, _, _ = np.linalg.lstsq(Z, Y_C, rcond=None)
    W = cast(FloatArray, np.asarray(W_raw, dtype=np.float64))

    # Pair predictor and response directions through the coupling SVD.
    M, dilation, N_t = np.linalg.svd(W, full_matrices=False)
    M = np.asarray(M[:, :h], dtype=np.float64)
    dilation = np.asarray(dilation[:h], dtype=np.float64)
    N = np.asarray(N_t[:h, :].T, dtype=np.float64)

    P = np.asarray(Pi @ M, dtype=np.float64)
    D = np.diag(dilation).astype(np.float64, copy=False)
    Q = np.asarray(C @ N, dtype=np.float64)

    return PiPLSCoreResult(
        Pi=Pi,
        C=C,
        W=W,
        P=P,
        D=D,
        Q=Q,
        numerical_rank=numerical_rank,
        rank_tolerance=rank_tolerance,
    )


def _decompose_predictors(
    X: ArrayLike,
    *,
    predictor_rank: int,
) -> PredictorDecomposition:
    """Return the retained predictor basis and verified rank evidence."""

    X_array = _as_finite_matrix(X, name="X")
    n_samples, n_features = X_array.shape
    r_pi = _as_positive_int(predictor_rank, name="predictor_rank")
    algebraic_limit = min(n_samples, n_features)
    if r_pi > algebraic_limit:
        raise ValueError(
            "predictor_rank must satisfy predictor_rank <= min(n_samples, n_features); "
            f"got predictor_rank={r_pi}, min(...)={algebraic_limit}."
        )

    _, x_singular_values, x_vt = np.linalg.svd(X_array, full_matrices=False)

    rank_tolerance = _svd_rank_tolerance(
        (n_samples, n_features),
        x_singular_values,
    )
    numerical_rank = int(np.count_nonzero(x_singular_values > rank_tolerance))
    return PredictorDecomposition(
        np.asarray(x_vt[:r_pi, :].T, dtype=np.float64),
        numerical_rank,
        rank_tolerance,
        np.asarray(x_singular_values, dtype=np.float64),
    )


def _as_response_subspace(response_subspace: object) -> ResponseSubspace:
    """Validate and narrow the private response-subspace policy."""

    if not isinstance(response_subspace, str) or response_subspace not in (
        "cross_covariance",
        "least_squares",
    ):
        raise ValueError(
            'response_subspace must be "cross_covariance" or "least_squares"; '
            f"got {response_subspace!r}."
        )
    return cast(ResponseSubspace, response_subspace)


def _as_finite_matrix(value: ArrayLike, *, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array; got ndim={array.ndim}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _as_positive_int(value: object, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    integer = int(value)
    if integer < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    return integer


def _svd_rank_tolerance(shape: tuple[int, int], singular_values: FloatArray) -> float:
    if singular_values.size == 0:
        return 0.0
    return float(max(shape) * np.finfo(np.float64).eps * singular_values[0])
