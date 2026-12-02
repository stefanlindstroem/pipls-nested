"""Fit and inspect a Sugarcane Π-PLS model directly in memory."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _support.metric_plotting import response_r2_ylim
from numpy.typing import NDArray
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_validate

from pipls import PiPLSSearchCV
from pipls.component_path import ComponentPath, Selection
from pipls.datasets import load_sugarcane
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import EPVRank
from pipls.validation import OOFReport

ANALYSIS_DIR = Path(__file__).resolve().parent / "results" / "sugarcane_post_analysis"


def main() -> None:
    data = load_sugarcane()
    X = data.X
    Y = data.Y
    wavelengths = np.asarray(data.feature_names, dtype=np.float64)
    response_names = list(data.target_names)

    # Opt into EPV with five samples per rank instead of exhaustive rank search.
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    search = PiPLSSearchCV(
        rank_selection=EPVRank(samples_per_rank=5.0),
        cv=cv,
    ).fit(X, Y)
    path = search.component_path_
    selection = search.selection_

    # Reuse search splits for selection-conditioned CV at fixed dimensions.
    model = search.best_estimator_
    results = cross_validate(
        model, X, Y, cv=search.cv_splits_, n_jobs=search.n_jobs,
        scoring=neg_response_standardized_mse,
        return_estimator=True, return_indices=True, error_score="raise",
    )
    conditional = OOFReport.from_cv_results(results, X, Y)
    del results
    covered = conditional.oof_prediction_counts > 0
    Y_oof = conditional.oof_predictions[covered]
    Y_cs = (Y[covered] - model.y_mean_) / model.y_scale_
    Y_oof_cs = (Y_oof - model.y_mean_) / model.y_scale_
    response_r2 = r2_score(Y[covered], Y_oof, multioutput="raw_values")
    if not conditional.has_complete_oof_coverage:
        print(f"OOF coverage: {covered.sum()}/{len(Y)} observations")

    # Inspect the fitted model.
    # Orient all displayed component quantities consistently.
    decomposition = model.decomposition_
    P = decomposition.predictor_directions
    Q = decomposition.response_directions
    dilation = decomposition.dilation
    pivots = np.argmax(np.abs(P), axis=0)
    component_signs = np.where(P[pivots, np.arange(dilation.size)] < 0.0, -1.0, 1.0)
    predictor_directions = P * component_signs
    response_directions = Q * component_signs
    weighted_response_directions = response_directions * dilation

    # Render the results.
    _plot_component_path(
        path,
        selection,
        ANALYSIS_DIR / "component_path.pdf",
    )
    _plot_pipls_factors(
        predictor_directions,
        dilation,
        response_directions,
        weighted_response_directions,
        wavelengths,
        response_names,
        selected_predictor_rank=model.predictor_rank_,
        output_path=ANALYSIS_DIR / "pipls_factors.pdf",
    )
    _plot_response_assessment(
        Y_cs,
        Y_oof_cs,
        response_r2,
        response_names,
        ANALYSIS_DIR / "prediction_diagnostics.pdf",
    )
    _plot_latent_structure(
        model.x_scores_ * component_signs,
        model.x_loadings_ * component_signs,
        model.y_loadings_ * component_signs,
        wavelengths,
        response_names,
        ANALYSIS_DIR / "latent_structure.pdf",
    )
    _plot_coefficients(
        model.coef_,
        wavelengths,
        response_names,
        ANALYSIS_DIR / "coefficients.pdf",
    )

    print(f"X shape: {X.shape}; Y shape: {Y.shape}")
    print(f"Selection-conditioned CV-MSE: {conditional.mean_fold_mse:.3f} (fixed dimensions)")
    print(
        "Selected Π-PLS: "
        f"n_components={model.n_components}, predictor_rank={model.predictor_rank_}"
    )
    print(
        "Inner-search EPV predictor ranks: "
        f"splits={selection.split_predictor_ranks}, full-input={model.predictor_rank_} "
        "(samples_per_rank=5.0)"
    )
    print(f"Wrote PDF figures to {ANALYSIS_DIR}")


# Rendering helpers.


def _plot_component_path(
    path: ComponentPath,
    selection: Selection,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(
        figsize=(7.0, 4.5),
        layout="constrained",
    )
    axis.errorbar(
        path.n_components,
        path.mean_cv_mse,
        yerr=path.std_cv_mse,
        fmt="o-",
        capsize=4,
    )
    axis.scatter(
        [selection.n_components],
        [selection.mean_cv_mse],
        marker="D",
        color="tab:orange",
        s=70,
        label=f"Chosen: {selection.n_components} components",
        zorder=3,
    )
    axis.set_xlabel("Number of components")
    axis.set_ylabel("Standardized CV-MSE (±1 SD)")
    axis.set_title(r"Sugarcane $\Pi$-PLS component path")
    axis.set_xticks(path.n_components)
    upper = float(np.max(path.mean_cv_mse + path.std_cv_mse))
    axis.set_ylim(0.0, max(1.0, 1.05 * upper))
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(output_path)
    plt.close(figure)


def _plot_pipls_factors(
    predictor_directions: NDArray[np.float64],
    dilation: NDArray[np.float64],
    response_directions: NDArray[np.float64],
    weighted_response_directions: NDArray[np.float64],
    wavelengths: NDArray[np.float64],
    response_names: list[str],
    *,
    selected_predictor_rank: int,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(12.0, 9.0),
        layout="constrained",
    )
    n_components = dilation.size
    for component in range(n_components):
        axes[0, 0].plot(
            wavelengths,
            predictor_directions[:, component],
            label=f"Component {component + 1}",
        )
    axes[0, 0].axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axes[0, 0].set_xlim(float(wavelengths[0]), float(wavelengths[-1]))
    axes[0, 0].set_xlabel("Wavelength (nm)")
    axes[0, 0].set_ylabel(r"Predictor direction $P_{:k}$")
    axes[0, 0].legend()

    dilation_positions = np.arange(n_components)
    axes[0, 1].bar(dilation_positions, dilation)
    axes[0, 1].set_xticks(dilation_positions)
    axes[0, 1].set_xticklabels(np.arange(1, n_components + 1))
    axes[0, 1].set_xlabel("Component")
    axes[0, 1].set_ylabel(r"Dilation $D_k$")

    response_positions = np.arange(len(response_names))
    response_width = 0.8 / n_components
    for component in range(n_components):
        offset = (component - (n_components - 1) / 2.0) * response_width
        axes[1, 0].bar(
            response_positions + offset,
            response_directions[:, component],
            width=response_width,
            label=f"Component {component + 1}",
        )
        axes[1, 1].bar(
            response_positions + offset,
            weighted_response_directions[:, component],
            width=response_width,
            label=f"Component {component + 1}",
        )
    for axis, ylabel in (
        (axes[1, 0], r"Response direction $Q_{:k}$"),
        (axes[1, 1], r"Weighted response direction $D_kQ_{:k}$"),
    ):
        axis.axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
        axis.set_xticks(response_positions)
        axis.set_xticklabels(response_names)
        axis.set_xlabel("Response")
        axis.set_ylabel(ylabel)
        axis.legend()
    figure.suptitle(
        r"Sugarcane $\Pi$-PLS factors "
        f"({n_components} components, predictor rank {selected_predictor_rank})"
    )
    figure.savefig(output_path)
    plt.close(figure)


def _plot_response_assessment(
    observed: NDArray[np.float64],
    estimated: NDArray[np.float64],
    response_r2: NDArray[np.float64],
    response_names: list[str],
    output_path: Path,
) -> None:
    residuals = observed - estimated
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(13.0, 4.2),
        layout="constrained",
    )
    for response, name in enumerate(response_names):
        axes[0].scatter(
            observed[:, response],
            estimated[:, response],
            label=name,
            alpha=0.75,
        )
        axes[1].scatter(
            estimated[:, response],
            residuals[:, response],
            label=name,
            alpha=0.75,
        )
    identity_values = np.concatenate(
        [
            observed.ravel(),
            estimated.ravel(),
        ]
    )
    identity_lower = float(identity_values.min())
    identity_upper = float(identity_values.max())
    identity_margin = (
        0.05 * (identity_upper - identity_lower)
        if identity_upper > identity_lower
        else 1.0
    )
    identity_limits = (
        identity_lower - identity_margin,
        identity_upper + identity_margin,
    )
    axes[0].plot(
        identity_limits,
        identity_limits,
        linewidth=1.0,
        linestyle="--",
        color="0.35",
    )
    axes[0].set_xlim(identity_limits)
    axes[0].set_ylim(identity_limits)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("Observed response (standardized)")
    axes[0].set_ylabel("Estimated response (standardized)")

    axes[1].axhline(0.0, linewidth=1.0, linestyle="--", color="0.35")
    axes[1].set_xlabel("Estimated response (standardized)")
    axes[1].set_ylabel("Standardized residual")

    positions = np.arange(len(response_names))
    axes[2].bar(positions, response_r2)
    axes[2].axhline(0.0, linewidth=0.8, linestyle="--", color="0.35")
    axes[2].set_xticks(positions)
    axes[2].set_xticklabels(response_names)
    axes[2].set_xlabel("Response")
    axes[2].set_ylabel(r"Response-wise CV $R^2$")
    axes[2].set_ylim(*response_r2_ylim(response_r2))
    axes[0].legend()
    axes[1].legend()
    figure.suptitle(
        r"Sugarcane $\Pi$-PLS response diagnostics — selection-conditioned CV"
    )
    figure.savefig(output_path)
    plt.close(figure)


def _plot_latent_structure(
    x_scores: NDArray[np.float64],
    x_loadings: NDArray[np.float64],
    y_loadings: NDArray[np.float64],
    wavelengths: NDArray[np.float64],
    response_names: list[str],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(15.0, 4.5),
        layout="constrained",
        gridspec_kw={"width_ratios": (1.0, 1.6, 1.0)},
    )
    n_components = min(2, x_scores.shape[1])
    if n_components == 2:
        axes[0].scatter(x_scores[:, 0], x_scores[:, 1], alpha=0.75)
        axes[0].axvline(0.0, linewidth=0.8, linestyle="--", color="0.45")
        axes[0].set_xlabel("X score component 1")
        axes[0].set_ylabel("X score component 2")
    else:
        axes[0].scatter(
            np.arange(x_scores.shape[0]), x_scores[:, 0], alpha=0.75,
        )
        axes[0].set_xlabel("Observation")
        axes[0].set_ylabel("X score component 1")
    axes[0].axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")

    for component in range(n_components):
        axes[1].plot(
            wavelengths,
            x_loadings[:, component],
            label=f"Component {component + 1}",
        )
    axes[1].axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axes[1].set_xlim(float(wavelengths[0]), float(wavelengths[-1]))
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylabel("X loading")
    axes[1].legend()

    response_positions = np.arange(len(response_names))
    component_width = 0.8 / n_components
    for component in range(n_components):
        offset = (component - (n_components - 1) / 2) * component_width
        axes[2].bar(
            response_positions + offset,
            y_loadings[:, component],
            width=component_width,
            label=f"Component {component + 1}",
        )
    axes[2].axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axes[2].set_xticks(response_positions)
    axes[2].set_xticklabels(response_names)
    axes[2].set_xlabel("Response")
    axes[2].set_ylabel("Y loading")
    axes[2].legend()
    figure.suptitle(r"Sugarcane $\Pi$-PLS latent structure")
    figure.savefig(output_path)
    plt.close(figure)


def _plot_coefficients(
    coefficients: NDArray[np.float64],
    wavelengths: NDArray[np.float64],
    response_names: list[str],
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(
        figsize=(10.0, 5.0),
        layout="constrained",
    )
    for response, name in enumerate(response_names):
        axis.plot(wavelengths, coefficients[response], label=name)
    axis.axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axis.set_xlim(float(wavelengths[0]), float(wavelengths[-1]))
    axis.set_xlabel("Wavelength (nm)")
    axis.set_ylabel("Regression coefficient")
    axis.legend(title="Response")
    figure.savefig(output_path)
    plt.close(figure)


if __name__ == "__main__":
    main()
