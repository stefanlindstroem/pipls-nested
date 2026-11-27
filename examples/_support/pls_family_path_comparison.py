"""Shared numerical evaluation for maintained PLS-family path comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.model_selection import KFold

from pipls import PiPLSSearchCV

from .pls_component_path import PLSComponentPath, evaluate_pls_component_path

REFERENCE_DATASET_NAMES = ("pulp", "sugarcane", "tobacco")
SYNTHETIC_STRESS_CASE = "synthetic_stress"
COMPARISON_CASES = (*REFERENCE_DATASET_NAMES, SYNTHETIC_STRESS_CASE)
ResponseSubspace = Literal["cross_covariance", "least_squares"]
CVSplit = tuple[NDArray[np.intp], NDArray[np.intp]]


@dataclass(frozen=True)
class PLSFamilyPathEvaluation:
    """Numerical result for one matched-CV PLS-family comparison."""

    cv_splits: list[CVSplit]
    pipls_searches: dict[ResponseSubspace, PiPLSSearchCV]
    pls_path: PLSComponentPath


def materialize_comparison_cv_splits(
    X: ArrayLike,
    Y: ArrayLike,
) -> list[CVSplit]:
    """Return the maintained seeded five-fold comparison protocol."""

    X_array = np.asarray(X)
    Y_array = np.asarray(Y)
    return [
        (np.asarray(train, dtype=np.intp), np.asarray(validation, dtype=np.intp))
        for train, validation in KFold(
            n_splits=5,
            shuffle=True,
            random_state=0,
        ).split(X_array, Y_array)
    ]


def comparison_search_settings(case: str) -> tuple[Literal["exhaustive", "adaptive"], int | None]:
    """Use adaptive search for spectra and bound Tobacco parallelism."""
    if case not in COMPARISON_CASES:
        raise ValueError(f"Unknown comparison case: {case!r}.")
    method = "adaptive" if case in ("sugarcane", "tobacco") else "exhaustive"
    return method, 4 if case == "tobacco" else None


def evaluate_pls_family_paths(
    X: ArrayLike,
    Y: ArrayLike,
    *,
    searches: dict[ResponseSubspace, PiPLSSearchCV],
) -> PLSFamilyPathEvaluation:
    """Fit the supplied searches and ordinary PLS on one materialized protocol."""
    if not searches:
        raise ValueError("At least one Pi-PLS search is required.")

    cv_splits = materialize_comparison_cv_splits(X, Y)
    for search in searches.values():
        search.set_params(cv=cv_splits).fit(X, Y)

    reference_components = next(iter(searches.values())).component_path_.n_components
    if any(
        not np.array_equal(reference_components, search.component_path_.n_components)
        for search in searches.values()
    ):
        raise RuntimeError("Pi-PLS paths must contain the same component counts.")

    pls_path = evaluate_pls_component_path(
        X,
        Y,
        max_n_components=int(reference_components[-1]),
        cv=cv_splits,
    )
    if not np.array_equal(reference_components, pls_path.n_components):
        raise RuntimeError("Pi-PLS and ordinary PLS paths must contain the same component counts.")

    return PLSFamilyPathEvaluation(
        cv_splits=cv_splits,
        pipls_searches=searches,
        pls_path=pls_path,
    )
