"""Smoke-test a clean installation of Π-PLS outside the repository checkout."""

from __future__ import annotations

import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

import pipls
from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.datasets import load_pulp, load_sugarcane, load_tobacco
from pipls.selection import EPVRank, FixedComponents, FixedRank, RankSearch


def main() -> None:
    repository = Path(sys.argv[1]).resolve()
    artifact_label = sys.argv[2]
    package_file = Path(pipls.__file__).resolve()
    source_root = (repository / "src").resolve()
    environment_root = Path(sys.prefix).resolve()

    if package_file.is_relative_to(source_root):
        raise AssertionError(
            f"pipls imported from the repository checkout: {package_file}"
        )
    if not package_file.is_relative_to(environment_root):
        raise AssertionError(
            f"pipls did not import from the clean environment: {package_file}"
        )
    if version("pipls") != pipls.__version__:
        raise AssertionError("Installed metadata and package versions disagree.")

    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 4))
    Y = np.column_stack((X[:, 0] + X[:, 1], X[:, 2] - X[:, 3]))

    model = PiPLSRegression(n_components=1, predictor_rank=2).fit(X, Y)
    if model.response_subspace != "cross_covariance":
        raise AssertionError(
            "Installed fixed estimator does not use cross-covariance response "
            "selection by default."
        )
    prediction = model.predict(X[:2])
    if prediction.shape != (2, 2) or not np.isfinite(prediction).all():
        raise AssertionError("Installed fixed-estimator prediction failed.")

    least_squares_model = PiPLSRegression(
        n_components=1,
        predictor_rank=2,
        response_subspace="least_squares",
    ).fit(X, Y)
    least_squares_prediction = least_squares_model.predict(X[:2])
    if (
        least_squares_model.response_subspace != "least_squares"
        or least_squares_prediction.shape != (2, 2)
        or not np.isfinite(least_squares_prediction).all()
    ):
        raise AssertionError(
            "Installed least-squares response-subspace estimator failed."
        )

    search_defaults = PiPLSSearchCV().fit(X, Y)
    if (
        not isinstance(search_defaults.rank_selection_, RankSearch)
        or search_defaults.rank_selection_.search_method != "exhaustive"
        or not search_defaults.search_is_exhaustive_
    ):
        raise AssertionError("Installed search does not use exhaustive rank search by default.")
    pairs = set(
        zip(
            search_defaults.cv_results_["n_components"],
            search_defaults.cv_results_["predictor_rank"],
            strict=True,
        )
    )
    if pairs != {(h, r) for h in range(1, 3) for r in range(h, 5)}:
        raise AssertionError("Installed default search did not evaluate the full feasible domain.")

    search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        cv=2,
        n_jobs=1,
        rank_selection=RankSearch(),
    ).fit(X, Y)
    if search.max_predictor_rank_ != 4 or not search.search_is_exhaustive_:
        raise AssertionError("Installed search did not resolve the full hard-feasible rank domain.")
    evaluated_ranks = set(search.cv_results_["predictor_rank"].tolist())
    if evaluated_ranks != {1, 2, 3, 4}:
        raise AssertionError(
            f"Installed exhaustive search evaluated unexpected ranks: {sorted(evaluated_ranks)}"
        )
    selection = search.select(n_components=1)
    refitted = search.fit_selected(X, Y, selection=selection)
    if not np.isfinite(refitted.predict(X[:2])).all():
        raise AssertionError("Installed search and refit workflow failed.")

    epv_search = PiPLSSearchCV(
        component_selection=FixedComponents(1),
        rank_selection=EPVRank(),
        cv=2,
        n_jobs=1,
    ).fit(X, Y)
    epv_selection = epv_search.select(n_components=1)
    if (
        epv_selection.predictor_rank is not None
        or epv_selection.predictor_rank_policy != "local"
        or epv_selection.split_predictor_ranks != (1, 1)
        or epv_search.fit_selected(X, Y).predictor_rank_ != 2
    ):
        raise AssertionError("Installed EPV policy did not resolve fitting-local ranks.")

    original_selection = epv_search.selection_
    fixed_epv_search = epv_search.with_fixed_rank(X)
    if (
        fixed_epv_search is epv_search
        or not isinstance(fixed_epv_search.rank_selection, FixedRank)
        or fixed_epv_search.rank_selection.rank != 2
        or hasattr(fixed_epv_search, "selection_")
        or epv_search.selection_ is not original_selection
        or not isinstance(epv_search.rank_selection, EPVRank)
    ):
        raise AssertionError("Installed fixed EPV configuration failed.")
    if fixed_epv_search.fit(X, Y) is not fixed_epv_search:
        raise AssertionError("Installed search fit did not return self.")
    if (
        fixed_epv_search.selection_.predictor_rank_policy != "fixed"
        or fixed_epv_search.selection_.split_predictor_ranks != (2, 2)
        or fixed_epv_search.best_estimator_.predictor_rank_ != 2
        or not np.isfinite(fixed_epv_search.predict(X[:2])).all()
    ):
        raise AssertionError("Installed fixed EPV search and refit failed.")

    least_squares_search = PiPLSSearchCV(
        estimator=PiPLSRegression(
            n_components=1,
            predictor_rank=2,
            response_subspace="least_squares",
        ),
        component_selection=FixedComponents(1),
        rank_selection=FixedRank(2),
        cv=2,
        n_jobs=1,
    ).fit(X, Y)
    least_squares_selection = least_squares_search.select(n_components=1)
    least_squares_refit = least_squares_search.fit_selected(
        X,
        Y,
        selection=least_squares_selection,
    )
    if least_squares_refit.response_subspace != "least_squares":
        raise AssertionError(
            "Installed search did not preserve least-squares response selection."
        )
    if not np.isfinite(least_squares_refit.predict(X[:2])).all():
        raise AssertionError(
            "Installed least-squares search and refit workflow failed."
        )

    expected_shapes = {
        "pulp": ((46, 14), (46, 8)),
        "sugarcane": ((57, 1721), (57, 4)),
        "tobacco": ((347, 1557), (347, 13)),
    }
    for name, loader in (
        ("pulp", load_pulp),
        ("sugarcane", load_sugarcane),
        ("tobacco", load_tobacco),
    ):
        dataset = loader()
        if (dataset.X.shape, dataset.Y.shape) != expected_shapes[name]:
            raise AssertionError(f"Installed {name} dataset has unexpected shapes.")

    print(
        f"{artifact_label} installation passed: "
        f"pipls {pipls.__version__} from {package_file}"
    )


if __name__ == "__main__":
    main()
