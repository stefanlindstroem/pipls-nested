"""Compare Π-PLS response policies and ordinary PLS on four matched-CV cases."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _support.pls_family_path_comparison import (
    COMPARISON_CASES,
    SYNTHETIC_STRESS_CASE,
    PLSFamilyPathEvaluation,
    comparison_search_settings,
    evaluate_pls_family_paths,
)

from pipls import PiPLSRegression, PiPLSSearchCV
from pipls.datasets import (
    load_pulp,
    load_sugarcane,
    load_tobacco,
    make_synthetic_data,
)
from pipls.selection import RankSearch

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "pls_path_comparison"


def _load_dataset(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    if dataset == "pulp":
        return load_pulp(return_X_y=True)
    if dataset == "sugarcane":
        return load_sugarcane(return_X_y=True)
    if dataset == "tobacco":
        return load_tobacco(return_X_y=True)
    if dataset == SYNTHETIC_STRESS_CASE:
        # Near-saturated training folds challenge predictor-rank feasibility.
        n_shared, n_predictor_specific, n_response_specific = 5, 15, 0
        noise = 0.2
        X, Y = make_synthetic_data(
            n_samples=25,
            n_features=40,
            n_targets=10,
            n_shared=n_shared,
            n_predictor_specific=n_predictor_specific,
            n_response_specific=n_response_specific,
            noise=noise,
            random_state=0,
        )
        print(f"Synthetic stress case: X shape={X.shape}, Y shape={Y.shape}")
        print(
            f"  latent dimensions: shared={n_shared}, predictor-specific={n_predictor_specific}, "
            f"response-specific={n_response_specific}"
        )
        print(f"  noise SD: X={noise}, Y={noise}")
        return X, Y
    raise ValueError(f"Unknown comparison case: {dataset!r}.")


def _case_title(dataset: str) -> str:
    if dataset == SYNTHETIC_STRESS_CASE:
        return "Synthetic stress-case PLS-family component-path comparison"
    return f"{dataset.capitalize()} PLS-family component-path comparison"


def run_dataset(dataset: str) -> PLSFamilyPathEvaluation:
    """Run one three-way matched-CV comparison and write its PDF figure."""
    X, Y = _load_dataset(dataset)
    if dataset != SYNTHETIC_STRESS_CASE:
        print(f"{dataset.capitalize()}: X shape={X.shape}, Y shape={Y.shape}")

    search_method, n_jobs = comparison_search_settings(dataset)
    searches = {
        response_subspace: PiPLSSearchCV(
            estimator=PiPLSRegression(
                n_components=1, predictor_rank=1, response_subspace=response_subspace,
            ),
            rank_selection=RankSearch(search_method=search_method),
            refit=False,
            n_jobs=n_jobs,
        )
        for response_subspace in ("cross_covariance", "least_squares")
    }
    # The shared evaluator fits all methods on exactly the same seeded five folds.
    evaluation = evaluate_pls_family_paths(X, Y, searches=searches)
    cv_splits = evaluation.cv_splits
    cross_covariance_search = evaluation.pipls_searches["cross_covariance"]
    least_squares_search = evaluation.pipls_searches["least_squares"]
    cross_covariance_path = cross_covariance_search.component_path_
    least_squares_path = least_squares_search.component_path_
    pls_path = evaluation.pls_path

    figure, axis = plt.subplots(figsize=(8.4, 5.2), layout="constrained")
    axis.errorbar(
        cross_covariance_path.n_components,
        cross_covariance_path.mean_cv_mse,
        yerr=cross_covariance_path.std_cv_mse,
        fmt="o-",
        capsize=4,
        label=r"$\Pi$-PLS (cross-covariance)",
    )
    axis.errorbar(
        least_squares_path.n_components,
        least_squares_path.mean_cv_mse,
        yerr=least_squares_path.std_cv_mse,
        fmt="^--",
        capsize=4,
        label=r"$\Pi$-PLS (least squares)",
    )
    axis.errorbar(
        pls_path.n_components,
        pls_path.mean_cv_mse,
        yerr=pls_path.std_cv_mse,
        fmt="s:",
        capsize=4,
        label=f"PLS ({pls_path.algorithm})",
    )
    upper = max(
        float(np.max(cross_covariance_path.mean_cv_mse + cross_covariance_path.std_cv_mse)),
        float(np.max(least_squares_path.mean_cv_mse + least_squares_path.std_cv_mse)),
        float(np.max(pls_path.mean_cv_mse + pls_path.std_cv_mse)),
    )
    axis.set_title(_case_title(dataset))
    axis.set_xlabel("Number of components")
    axis.set_ylabel("Standardized CV-MSE (±1 SD)")
    axis.set_xticks(cross_covariance_path.n_components)
    axis.set_ylim(0.0, max(1.0, 1.05 * upper))
    axis.margins(x=0.05)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()

    output_path = RESULTS_DIR / f"{dataset}_component_path_comparison.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path)
    plt.close(figure)

    if dataset == SYNTHETIC_STRESS_CASE:
        fold_training_size = min(len(train) for train, _ in cv_splits)
        print(
            f"  minimum fold training size: {fold_training_size}; "
            f"centered predictor rank cannot exceed {fold_training_size - 1} in that fold"
        )
    print(f"  shared validation protocol: {len(cv_splits)} materialized folds")
    print(
        "  cross_covariance (peer-reviewed default) predictor ranks: "
        f"{cross_covariance_path.predictor_rank.tolist()}"
    )
    print(
        "  least_squares (software extension; not part of the peer-reviewed "
        "publication) predictor ranks: "
        f"{least_squares_path.predictor_rank.tolist()}"
    )
    print(
        "  path CV-MSE values are model-development evidence, not independent "
        "post-selection validation."
    )

    return evaluation


def main(argv: Sequence[str] | None = None) -> None:
    """Run one requested comparison case or all three datasets plus the synthetic case."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=COMPARISON_CASES,
        help="Run only one comparison case; the default runs all four.",
    )
    args = parser.parse_args(argv)
    datasets = COMPARISON_CASES if args.dataset is None else (args.dataset,)
    for dataset in datasets:
        run_dataset(dataset)
    print(f"Wrote results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
