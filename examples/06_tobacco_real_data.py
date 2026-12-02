"""Fit and inspect a Tobacco Π-PLS model directly in memory."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _support.metric_plotting import response_r2_ylim
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_validate

from pipls import PiPLSSearchCV
from pipls.component_path import (
    ComponentPath,
    PredictorRankProfile,
    Selection,
)
from pipls.datasets import load_tobacco
from pipls.inspection import ObservationDiagnostics, observation_diagnostics
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import MinimumCVMSE, RankSearch
from pipls.validation import OOFReport

ANALYSIS_DIR = Path(__file__).resolve().parent / "results" / "tobacco_post_analysis"
DISPLAY_COMPONENT_COUNT = 4
RESPONSES_PER_PAGE = 5
PREDICTOR_RANK_RELATIVE_TOLERANCE = 0.20
COMPONENT_RELATIVE_TOLERANCE = 0.20


def main() -> None:
    data = load_tobacco()
    X = data.X
    Y = data.Y
    wavenumbers = np.asarray(data.feature_names, dtype=np.float64)
    response_names = list(data.target_names)
    response_pages = tuple(
        tuple(range(start, min(start + RESPONSES_PER_PAGE, len(response_names))))
        for start in range(0, len(response_names), RESPONSES_PER_PAGE)
    )

    # Prefer smaller ranks within 20% of the reference CV score magnitude.
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    search = PiPLSSearchCV(
        rank_selection=RankSearch(
            search_method="adaptive",
            relative_tolerance=PREDICTOR_RANK_RELATIVE_TOLERANCE,
        ),
        component_selection=MinimumCVMSE(relative_tolerance=COMPONENT_RELATIVE_TOLERANCE),
        n_jobs=4,
        cv=cv,
    ).fit(X, Y)
    path = search.component_path_
    selection = search.selection_
    rank_profile = search.predictor_rank_profile(selection.n_components)

    # Reuse search splits for inexpensive, selection-conditioned CV diagnostics.
    model = search.best_estimator_
    results = cross_validate(
        model, X, Y, cv=search.cv_splits_, n_jobs=search.n_jobs,
        scoring=neg_response_standardized_mse,
        return_estimator=True, return_indices=True, error_score="raise",
    )
    conditional = OOFReport.from_cv_results(results, X, Y)
    del results
    minimum = selection.reference_minimum
    component_cv_mse_threshold = selection.cv_mse_threshold
    component_relative_tolerance = selection.relative_tolerance
    predictor_rank_evidence = rank_profile.predictor_rank_evidence
    if (
        minimum is None
        or component_cv_mse_threshold is None
        or component_relative_tolerance is None
        or predictor_rank_evidence is None
    ):
        raise RuntimeError("The tolerance selections lack their reference evidence.")
    predictor_rank_cv_mse_threshold = -predictor_rank_evidence.score_threshold
    predictor_rank_reference = rank_profile.reference_selection
    predictor_rank_selection = rank_profile.selection
    display_components = tuple(
        range(min(DISPLAY_COMPONENT_COUNT, selection.n_components))
    )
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
    X_cs = (X - model.x_mean_) / model.x_scale_
    T = model.x_scores_
    X_residuals = X_cs - T @ model.x_loadings_.T
    observations = observation_diagnostics(T, X_residuals, training_scores=T)

    # Render the results.
    _plot_component_path(
        path,
        minimum,
        selection,
        cv_mse_threshold=component_cv_mse_threshold,
        component_relative_tolerance=component_relative_tolerance,
        output_path=ANALYSIS_DIR / "component_path.pdf",
    )
    _plot_predictor_rank_profile(
        rank_profile,
        cv_mse_threshold=predictor_rank_cv_mse_threshold,
        predictor_rank_relative_tolerance=(
            predictor_rank_evidence.relative_tolerance
        ),
        output_path=ANALYSIS_DIR / "predictor_rank_profile.pdf",
    )
    _plot_pipls_factors(
        predictor_directions,
        dilation,
        response_directions,
        weighted_response_directions,
        wavenumbers,
        response_names,
        selected_predictor_rank=model.predictor_rank_,
        output_path=ANALYSIS_DIR / "pipls_factors.pdf",
    )
    _write_response_assessment_report(
        Y_cs,
        Y_oof_cs,
        response_r2,
        response_names,
        response_pages,
        ANALYSIS_DIR / "prediction_diagnostics.pdf",
    )
    _plot_latent_structure(
        model.x_scores_ * component_signs,
        model.x_loadings_ * component_signs,
        model.y_loadings_ * component_signs,
        observations,
        wavenumbers,
        response_names,
        display_components,
        output_path=ANALYSIS_DIR / "latent_structure.pdf",
    )
    _write_coefficients_report(
        model.coef_,
        wavenumbers,
        response_names,
        response_pages,
        ANALYSIS_DIR / "coefficients.pdf",
    )

    print(f"X shape: {X.shape}; Y shape: {Y.shape}")
    print(f"Selection-conditioned CV-MSE: {conditional.mean_fold_mse:.3f}")
    print(
        "Predictor-rank choice at "
        f"n_components={selection.n_components}: "
        f"exact optimum r_pi={predictor_rank_reference.predictor_rank}, "
        f"{100.0 * predictor_rank_evidence.relative_tolerance:.0f}% "
        f"retained r_pi={predictor_rank_selection.predictor_rank}, "
        f"CV-MSE threshold={predictor_rank_cv_mse_threshold:.6g}"
    )
    print(
        "Component-count choice on the conditioned path: "
        f"exact minimum h={minimum.n_components}, "
        f"{100.0 * component_relative_tolerance:.0f}% "
        f"retained h={selection.n_components}, "
        f"CV-MSE threshold={component_cv_mse_threshold:.6g}"
    )
    print(
        "Final Π-PLS model: "
        f"n_components={model.n_components}, predictor_rank={model.predictor_rank_}"
    )
    print(f"Wrote PDF figures to {ANALYSIS_DIR}")


# Rendering helpers.


def _plot_component_path(
    path: ComponentPath,
    minimum: Selection,
    selected: Selection,
    *,
    cv_mse_threshold: float,
    component_relative_tolerance: float,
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
        [minimum.n_components],
        [minimum.mean_cv_mse],
        marker="X",
        color="0.35",
        s=70,
        label=(
            "Conditioned-path minimum: "
            f"{minimum.n_components} components"
        ),
        zorder=3,
    )
    axis.axhline(
        cv_mse_threshold,
        linewidth=1.2,
        linestyle="--",
        color="0.35",
        label=(
            f"{100.0 * component_relative_tolerance:.0f}% "
            "component-count threshold"
        ),
    )
    axis.scatter(
        [selected.n_components],
        [selected.mean_cv_mse],
        marker="D",
        color="tab:orange",
        s=70,
        label=(
            f"{100.0 * component_relative_tolerance:.0f}% "
            "component-count selection: "
            f"{selected.n_components} components, "
            f"predictor rank {selected.predictor_rank}"
        ),
        zorder=3,
    )
    axis.set_xlabel("Number of components")
    axis.set_ylabel("Standardized CV-MSE (±1 SD)")
    axis.set_title(r"Tobacco $\Pi$-PLS component path")
    axis.set_xticks(path.n_components)
    upper = max(
        float(np.max(path.mean_cv_mse + path.std_cv_mse)),
        float(cv_mse_threshold),
    )
    axis.set_ylim(0.0, max(1.0, 1.05 * upper))
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(output_path)
    plt.close(figure)


def _plot_predictor_rank_profile(
    profile: PredictorRankProfile,
    *,
    cv_mse_threshold: float,
    predictor_rank_relative_tolerance: float,
    output_path: Path,
) -> None:
    reference = profile.reference_selection
    selected = profile.selection
    figure, axis = plt.subplots(
        figsize=(7.0, 4.5),
        layout="constrained",
    )
    axis.errorbar(
        profile.predictor_rank,
        profile.mean_cv_mse,
        yerr=profile.std_cv_mse,
        fmt="o-",
        capsize=4,
    )
    axis.scatter(
        [reference.predictor_rank],
        [reference.mean_cv_mse],
        marker="X",
        color="0.35",
        s=70,
        label=f"Exact conditional minimum: rank {reference.predictor_rank}",
        zorder=3,
    )
    axis.axhline(
        cv_mse_threshold,
        linewidth=1.2,
        linestyle="--",
        color="0.35",
        label=(
            f"{100.0 * predictor_rank_relative_tolerance:.0f}% "
            "predictor-rank threshold"
        ),
    )
    axis.scatter(
        [selected.predictor_rank],
        [selected.mean_cv_mse],
        marker="D",
        color="tab:orange",
        s=70,
        label=(
            f"{100.0 * predictor_rank_relative_tolerance:.0f}% "
            f"predictor-rank selection: rank {selected.predictor_rank}"
        ),
        zorder=3,
    )
    axis.set_xlabel("Predictor rank")
    axis.set_ylabel("Standardized CV-MSE (±1 SD)")
    axis.set_title(
        rf"Tobacco $\Pi$-PLS predictor-rank profile at "
        f"{profile.n_components} components"
    )
    axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    upper = max(
        float(np.max(profile.mean_cv_mse + profile.std_cv_mse)),
        float(cv_mse_threshold),
    )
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
    wavenumbers: NDArray[np.float64],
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
            wavenumbers,
            predictor_directions[:, component],
            label=f"Component {component + 1}",
        )
    axes[0, 0].axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axes[0, 0].set_xlim(float(wavenumbers[0]), float(wavenumbers[-1]))
    axes[0, 0].set_xlabel("Wavenumber (cm$^{-1}$)")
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
        axis.set_xticklabels(response_names, rotation=45, ha="right")
        axis.set_xlabel("Response")
        axis.set_ylabel(ylabel)
        axis.legend()
    figure.suptitle(
        r"Tobacco $\Pi$-PLS factors "
        f"({n_components} components, predictor rank {selected_predictor_rank})"
    )
    figure.savefig(output_path)
    plt.close(figure)


def _write_response_assessment_report(
    observed: NDArray[np.float64],
    estimated: NDArray[np.float64],
    response_r2: NDArray[np.float64],
    response_names: list[str],
    response_pages: tuple[tuple[int, ...], ...],
    output_path: Path,
) -> None:
    residuals = observed - estimated
    with PdfPages(output_path) as report:
        for page_number, responses in enumerate(response_pages, start=1):
            figure, axes = plt.subplots(
                1,
                3,
                figsize=(13.0, 4.2),
                layout="constrained",
            )
            response_array = np.array(responses, dtype=np.int64)
            for response in responses:
                axes[0].scatter(
                    observed[:, response],
                    estimated[:, response],
                    label=response_names[response],
                    alpha=0.75,
                )
                axes[1].scatter(
                    estimated[:, response],
                    residuals[:, response],
                    label=response_names[response],
                    alpha=0.75,
                )
            identity_values = np.concatenate(
                [
                    observed[:, response_array].ravel(),
                    estimated[:, response_array].ravel(),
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
            positions = np.arange(len(responses))
            page_response_r2 = response_r2[response_array]
            axes[2].bar(positions, page_response_r2)
            axes[2].axhline(0.0, linewidth=0.8, linestyle="--", color="0.35")
            axes[2].set_xticks(positions)
            axes[2].set_xticklabels(
                [response_names[index] for index in responses],
                rotation=45,
                ha="right",
            )
            axes[2].set_xlabel("Response")
            axes[2].set_ylabel(r"Response-wise CV $R^2$")
            axes[2].set_ylim(*response_r2_ylim(page_response_r2))
            if len(responses) > 1:
                axes[0].legend()
                axes[1].legend()
            figure.suptitle(
                r"Tobacco $\Pi$-PLS response diagnostics — "
                f"response page {page_number}/{len(response_pages)} — "
                "selection-conditioned CV"
            )
            report.savefig(figure)
            plt.close(figure)


def _plot_latent_structure(
    x_scores: NDArray[np.float64],
    x_loadings: NDArray[np.float64],
    y_loadings: NDArray[np.float64],
    observations: ObservationDiagnostics,
    wavenumbers: NDArray[np.float64],
    response_names: list[str],
    display_components: tuple[int, ...],
    *,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(12.0, 9.0),
        layout="constrained",
    )
    if x_scores.shape[1] >= 2:
        axes[0, 0].scatter(
            x_scores[:, 0],
            x_scores[:, 1],
            alpha=0.75,
        )
        axes[0, 0].axvline(0.0, linewidth=0.8, linestyle="--", color="0.45")
        axes[0, 0].set_xlabel("X score component 1")
        axes[0, 0].set_ylabel("X score component 2")
    else:
        observation_positions = np.arange(x_scores.shape[0])
        axes[0, 0].scatter(
            observation_positions,
            x_scores[:, 0],
            alpha=0.75,
        )
        axes[0, 0].set_xlabel("Observation")
        axes[0, 0].set_ylabel("X score component 1")
    axes[0, 0].axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")

    for component in display_components:
        axes[0, 1].plot(
            wavenumbers,
            x_loadings[:, component],
            label=f"Component {component + 1}",
        )
    axes[0, 1].axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axes[0, 1].set_xlim(float(wavenumbers[0]), float(wavenumbers[-1]))
    axes[0, 1].set_xlabel("Wavenumber (cm$^{-1}$)")
    axes[0, 1].set_ylabel("X loading")
    axes[0, 1].legend()

    response_positions = np.arange(len(response_names))
    component_width = 0.8 / len(display_components)
    for series, component in enumerate(display_components):
        offset = (series - (len(display_components) - 1) / 2) * component_width
        axes[1, 0].bar(
            response_positions + offset,
            y_loadings[:, component],
            width=component_width,
            label=f"Component {component + 1}",
        )
    axes[1, 0].axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axes[1, 0].set_xticks(response_positions)
    axes[1, 0].set_xticklabels(response_names, rotation=45, ha="right")
    axes[1, 0].set_xlabel("Response")
    axes[1, 0].set_ylabel("Y loading")
    axes[1, 0].legend()

    axes[1, 1].scatter(
        observations.score_distance,
        observations.x_reconstruction_residual,
        alpha=0.75,
    )
    axes[1, 1].set_xlabel("Score distance")
    axes[1, 1].set_ylabel("Squared X-reconstruction residual (model coordinates)")
    figure.suptitle(
        r"Tobacco $\Pi$-PLS latent structure and observation diagnostics"
    )
    figure.savefig(output_path)
    plt.close(figure)


def _write_coefficients_report(
    coefficients: NDArray[np.float64],
    wavenumbers: NDArray[np.float64],
    response_names: list[str],
    response_pages: tuple[tuple[int, ...], ...],
    output_path: Path,
) -> None:
    with PdfPages(output_path) as report:
        for page_number, responses in enumerate(response_pages, start=1):
            figure, axis = plt.subplots(
                figsize=(10.0, 5.0),
                layout="constrained",
            )
            for response in responses:
                axis.plot(
                    wavenumbers,
                    coefficients[response],
                    label=response_names[response],
                )
            axis.axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
            axis.set_xlim(float(wavenumbers[0]), float(wavenumbers[-1]))
            axis.set_xlabel("Wavenumber (cm$^{-1}$)")
            axis.set_ylabel("Regression coefficient")
            axis.set_title(
                rf"Tobacco $\Pi$-PLS — "
                f"response page {page_number}/{len(response_pages)}"
            )
            axis.legend(title="Response")
            report.savefig(figure)
            plt.close(figure)


if __name__ == "__main__":
    main()
