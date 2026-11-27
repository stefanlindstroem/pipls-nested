"""Fit and inspect a Pulp Pi-PLS model directly in memory."""

# --8<-- [start:pulp-tutorial-setup]
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _support.metric_plotting import response_r2_ylim
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from sklearn.model_selection import RepeatedKFold, cross_validate

from pipls import PiPLSSearchCV
from pipls.component_path import (
    ComponentPath,
    PredictorRankProfile,
    Selection,
)
from pipls.datasets import load_pulp
from pipls.inspection import (
    LatentStructure,
    PiPLSDisplayFactors,
    PredictionDiagnostics,
    biplot_coordinates,
    latent_structure,
    pipls_display_factors,
    prediction_diagnostics,
)
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import FixedComponents, RankSearch
from pipls.validation import OOFReport

# The documentation renderer can override only the output location and format.
ANALYSIS_DIR = globals().get(
    "ANALYSIS_DIR", Path(__file__).resolve().parent / "results" / "pulp_post_analysis"
)
FIGURE_SUFFIX = globals().get("FIGURE_SUFFIX", ".pdf")
INNER_CV = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
# --8<-- [end:pulp-tutorial-setup]


# --8<-- [start:load-pulp-data]
data = load_pulp()
X, Y = data.X, data.Y
predictor_names = data.feature_names
response_names = data.target_names
# --8<-- [end:load-pulp-data]

# --8<-- [start:pulp-exhaustive-search]
search = PiPLSSearchCV(
    cv=INNER_CV,
    rank_selection=RankSearch(search_method="exhaustive"),
    refit=False,
).fit(X, Y)
path = search.component_path_
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
# Inspect the component path before choosing model complexity.
print("Components | Standardized CV-MSE")
for count, error in zip(path.n_components, path.mean_cv_mse, strict=True):
    print(f"{count:10d} | {error:.3f}")
# --8<-- [end:pulp-exhaustive-search]

# --8<-- [start:fit-pulp-model]
# Select three components manually from the CV-MSE path.
n_components = 3
selection = search.select(n_components=n_components)
rank_profile = search.predictor_rank_profile(n_components)
# --8<-- [end:fit-pulp-model]

# --8<-- [start:pulp-nested-assessment]
# Repeat rank selection within each outer training fold.
# Assessment is conditional on the component count chosen using all data.
outer_cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=1)
assessment = PiPLSSearchCV(
    cv=INNER_CV,
    rank_selection=RankSearch(search_method="exhaustive"),
    component_selection=FixedComponents(n_components),
)
results = cross_validate(
    assessment, X, Y, cv=outer_cv,
    scoring=neg_response_standardized_mse,
    return_estimator=True, return_indices=True, error_score="raise",
)
report = OOFReport.from_cv_results(results, X, Y, cv=outer_cv)
del results
print(f"Nested rank selection at h={n_components}, chosen on all data")
print("Mean +/- SD across outer folds:")
print(f"Standardized CV-MSE: {report.mean_fold_mse:.3f} +/- {report.std_fold_mse:.3f}")
print(f"CV-R2: {report.mean_fold_r2:.3f} +/- {report.std_fold_r2:.3f}")
# For cheaper non-nested CV diagnostics, see Example 05 (Sugarcane).
# --8<-- [end:pulp-nested-assessment]

# --8<-- [start:pulp-oof-inspection-results]
oof_diagnostics = prediction_diagnostics(
    Y,
    report.oof_predictions,
    prediction_kind="nested_oof",
)
# --8<-- [end:pulp-oof-inspection-results]

# --8<-- [start:pulp-final-refit]
model = search.fit_selected(X, Y, selection=selection)
# --8<-- [end:pulp-final-refit]

# --8<-- [start:pulp-fitted-model-inspection-results]
factors = pipls_display_factors(
    model.decomposition_,
    response_index=response_names.index("TI"),
    response_sign="positive",
)
structure = latent_structure(model)
# --8<-- [end:pulp-fitted-model-inspection-results]

print(f"X shape: {X.shape}; Y shape: {Y.shape}")
print(
    f"Selected Pi-PLS: n_components={model.n_components_}, "
    f"predictor_rank={model.predictor_rank_}"
)

# Rendering helpers.


def _save_figure(figure: Figure, path: Path) -> None:
    if path.suffix == ".svg":
        figure.savefig(path, metadata={"Creator": "Pi-PLS repository", "Date": None})
    else:
        figure.savefig(path)
    plt.close(figure)


def _candidate_surface(search: PiPLSSearchCV) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_components = np.asarray(search.cv_results_["n_components"], dtype=np.intp)
    predictor_rank = np.asarray(search.cv_results_["predictor_rank"], dtype=np.intp)
    cv_mse = np.asarray(
        search.cv_results_["mean_response_standardized_mse"],
        dtype=np.float64,
    )

    component_values = np.arange(1, int(np.max(n_components)) + 1, dtype=np.intp)
    rank_values = np.arange(1, search.max_predictor_rank_ + 1, dtype=np.intp)
    surface = np.full(
        (rank_values.size, component_values.size),
        np.nan,
        dtype=np.float64,
    )
    for h_value, rank_value, mse_value in zip(
        n_components,
        predictor_rank,
        cv_mse,
        strict=True,
    ):
        surface[int(rank_value) - 1, int(h_value) - 1] = float(mse_value)
    return component_values, rank_values, surface


def _search_surface_figure(
    search: PiPLSSearchCV,
    *,
    title: str,
) -> tuple[Figure, Axes, np.ndarray, np.ndarray, np.ndarray]:
    component_values, rank_values, surface = _candidate_surface(search)
    figure, axis = plt.subplots(figsize=(7.4, 5.0), layout="constrained")
    colormap = plt.get_cmap("viridis").copy()
    colormap.set_bad("0.92")
    image = axis.imshow(
        np.ma.masked_invalid(surface),
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=(
            0.5,
            float(component_values[-1]) + 0.5,
            0.5,
            float(rank_values[-1]) + 0.5,
        ),
        cmap=colormap,
    )
    axis.set_xticks(component_values)
    axis.set_yticks(rank_values)
    axis.set_xticks(
        np.arange(1.5, float(component_values[-1]) + 0.5),
        minor=True,
    )
    axis.set_yticks(
        np.arange(1.5, float(rank_values[-1]) + 0.5),
        minor=True,
    )
    axis.grid(which="minor", linewidth=0.5, color="white", alpha=0.65)
    axis.tick_params(which="minor", bottom=False, left=False)
    axis.set_xlabel(r"Number of components $h$")
    axis.set_ylabel(r"Predictor rank $r_\Pi$")
    axis.set_title(title)
    colorbar = figure.colorbar(image, ax=axis, shrink=0.86)
    colorbar.set_label("Standardized CV-MSE")
    return figure, axis, component_values, rank_values, surface


def _render_search_domain(
    search: PiPLSSearchCV,
    *,
    output_path: Path,
) -> None:
    figure, axis, component_values, _, _ = _search_surface_figure(
        search,
        title="Pulp exhaustive search domain",
    )
    axis.text(
        float(component_values[-1]) - 1.3,
        2.1,
        r"$r_\Pi < h$" + "\nnot admissible",
        ha="center",
        va="center",
    )
    _save_figure(figure, output_path)


# --8<-- [start:define-pulp-component-path-plotter]
def _plot_component_path(
    component_path: ComponentPath,
    *,
    selection: Selection | None,
    title: str,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7.4, 4.8), layout="constrained")
    axis.errorbar(
        component_path.n_components,
        component_path.mean_cv_mse,
        yerr=component_path.std_cv_mse,
        fmt="o-",
        capsize=4,
    )
    if selection is not None:
        axis.scatter(
            [selection.n_components],
            [selection.mean_cv_mse],
            marker="D",
            color="tab:orange",
            s=70,
            label=f"Chosen: {selection.n_components} components",
            zorder=3,
        )
        axis.legend()
    axis.set_title(title)
    axis.set_xlabel("Number of components")
    axis.set_ylabel("Standardized CV-MSE (±1 SD)")
    axis.set_xticks(component_path.n_components)
    upper = float(np.max(component_path.mean_cv_mse + component_path.std_cv_mse))
    axis.set_ylim(0.0, max(1.0, 1.05 * upper))
    axis.grid(axis="y", alpha=0.25)
    _save_figure(figure, output_path)


# --8<-- [end:define-pulp-component-path-plotter]


def _render_predictor_rank_profile(
    profile: PredictorRankProfile,
    *,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7.4, 4.8), layout="constrained")
    axis.errorbar(
        profile.predictor_rank,
        profile.mean_cv_mse,
        yerr=profile.std_cv_mse,
        fmt="o-",
        capsize=4,
    )
    axis.scatter(
        [profile.selection.predictor_rank],
        [profile.selection.mean_cv_mse],
        marker="D",
        color="tab:orange",
        s=70,
        label=f"Selected rank: {profile.selection.predictor_rank}",
        zorder=3,
    )
    axis.set_title(
        "Pulp Π-PLS predictor-rank profile at "
        f"{profile.n_components} components"
    )
    axis.set_xlabel("Predictor rank")
    axis.set_ylabel("Standardized CV-MSE (±1 SD)")
    axis.set_xticks(profile.predictor_rank)
    upper = float(np.max(profile.mean_cv_mse + profile.std_cv_mse))
    axis.set_ylim(0.0, max(1.0, 1.05 * upper))
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    _save_figure(figure, output_path)


def _render_biplot(
    structure: LatentStructure,
    *,
    predictor_names: tuple[str, ...],
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(9.0, 7.0), layout="constrained")
    # --8<-- [start:render-pulp-biplot]
    biplot = biplot_coordinates(structure, components=(0, 1))
    sample_xy = biplot.sample_coordinates
    predictor_xy = biplot.predictor_coordinates
    axis.scatter(sample_xy[:, 0], sample_xy[:, 1], alpha=0.75, label="Samples")
    for endpoint, name in zip(predictor_xy, predictor_names, strict=True):
        axis.add_patch(
            FancyArrowPatch(
                (0.0, 0.0),
                (float(endpoint[0]), float(endpoint[1])),
                arrowstyle="->",
                mutation_scale=10.0,
                linewidth=1.0,
            )
        )
        axis.annotate(
            name,
            (float(endpoint[0]), float(endpoint[1])),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=9,
        )
    first, second = biplot.component_indices
    axis.axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axis.axvline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axis.set_xlabel(f"Balanced component {first + 1}")
    axis.set_ylabel(f"Balanced component {second + 1}")
    axis.set_title(r"Pulp $\Pi$-PLS score-loading biplot")
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.1)
    axis.legend()
    # --8<-- [end:render-pulp-biplot]
    _save_figure(figure, output_path)


def _render_predictor_directions(
    factors: PiPLSDisplayFactors,
    *,
    predictor_names: tuple[str, ...],
    output_path: Path,
) -> None:
    # --8<-- [start:render-pulp-predictor-directions]
    figure, axis = plt.subplots(figsize=(10.0, 5.4), layout="constrained")
    predictor_positions = np.arange(len(predictor_names))
    n_components = factors.n_components
    predictor_width = 0.8 / n_components
    for component in range(n_components):
        offset = (component - (n_components - 1) / 2.0) * predictor_width
        axis.bar(
            predictor_positions + offset,
            factors.predictor_directions[:, component],
            width=predictor_width,
            label=f"Component {component + 1}",
        )
    axis.axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axis.set_xticks(predictor_positions)
    axis.set_xticklabels(predictor_names)
    axis.set_xlabel("Predictor")
    axis.set_ylabel(r"Predictor direction $P_{:k}$")
    axis.legend()
    axis.tick_params(axis="x", labelrotation=45)
    for label in axis.get_xticklabels():
        label.set_horizontalalignment("right")
    # --8<-- [end:render-pulp-predictor-directions]
    _save_figure(figure, output_path)


def _render_weighted_response_directions(
    factors: PiPLSDisplayFactors,
    *,
    response_names: tuple[str, ...],
    output_path: Path,
) -> None:
    # --8<-- [start:render-pulp-weighted-response-directions]
    figure, axis = plt.subplots(figsize=(8.2, 5.4), layout="constrained")
    response_positions = np.arange(len(response_names))
    n_components = factors.n_components
    response_width = 0.8 / n_components
    for component in range(n_components):
        offset = (component - (n_components - 1) / 2.0) * response_width
        axis.bar(
            response_positions + offset,
            factors.weighted_response_directions[:, component],
            width=response_width,
            label=f"Component {component + 1}",
        )
    axis.axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axis.set_xticks(response_positions)
    axis.set_xticklabels(response_names)
    axis.set_xlabel("Response")
    axis.set_ylabel(r"Weighted response direction $D_kQ_{:k}$")
    axis.legend()
    axis.tick_params(axis="x", labelrotation=45)
    for label in axis.get_xticklabels():
        label.set_horizontalalignment("right")
    # --8<-- [end:render-pulp-weighted-response-directions]
    _save_figure(figure, output_path)


def _render_observed_vs_predicted(
    diagnostics: PredictionDiagnostics,
    *,
    response_names: tuple[str, ...],
    output_path: Path,
) -> None:
    # --8<-- [start:render-pulp-observed-vs-predicted]
    figure, axis = plt.subplots(figsize=(6.4, 5.0), layout="constrained")
    for response, response_name in enumerate(response_names):
        axis.scatter(
            diagnostics.observed_standardized[:, response],
            diagnostics.predicted_standardized[:, response],
            label=response_name,
            alpha=0.75,
        )
    values = np.concatenate(
        [
            diagnostics.observed_standardized.ravel(),
            diagnostics.predicted_standardized.ravel(),
        ]
    )
    lower = float(values.min())
    upper = float(values.max())
    margin = 0.05 * (upper - lower) if upper > lower else 1.0
    limits = (lower - margin, upper + margin)
    axis.plot(limits, limits, linewidth=1.0, linestyle="--", color="0.35")
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Observed response (standardized)")
    axis.set_ylabel("Nested CV-predicted response (standardized)")
    axis.set_title(
        r"Pulp $\Pi$-PLS — Nested CV predictions"
        "\nAveraged OOF; component count chosen on all data"
    )
    axis.legend(title="Response", fontsize="small", ncols=2)
    # --8<-- [end:render-pulp-observed-vs-predicted]
    _save_figure(figure, output_path)


def _render_oof_response_r2(
    diagnostics: PredictionDiagnostics,
    *,
    response_names: tuple[str, ...],
    output_path: Path,
) -> None:
    # --8<-- [start:render-pulp-oof-response-r2]
    figure, axis = plt.subplots(figsize=(7.4, 5.0), layout="constrained")
    positions = np.arange(len(response_names))
    axis.bar(positions, diagnostics.response_r2)
    axis.axhline(0.0, linewidth=0.8, linestyle="--", color="0.35")
    axis.set_xticks(positions)
    axis.set_xticklabels(response_names)
    axis.set_xlabel("Response")
    axis.set_ylabel(r"Response-wise Nested CV $R^2$")
    axis.set_ylim(*response_r2_ylim(diagnostics.response_r2))
    axis.set_title(
        r"Pulp $\Pi$-PLS — Nested CV predictions"
        "\nAveraged OOF; component count chosen on all data"
    )
    axis.tick_params(axis="x", labelrotation=45)
    for label in axis.get_xticklabels():
        label.set_horizontalalignment("right")
    # --8<-- [end:render-pulp-oof-response-r2]
    _save_figure(figure, output_path)


# --8<-- [start:plot-pulp-component-path]
_plot_component_path(
    path, selection=None, title=r"Pulp $\Pi$-PLS component path before manual selection",
    output_path=ANALYSIS_DIR / f"component_path{FIGURE_SUFFIX}",
)
# --8<-- [end:plot-pulp-component-path]
_render_search_domain(search, output_path=ANALYSIS_DIR / f"search_domain{FIGURE_SUFFIX}")
# --8<-- [start:plot-pulp-selected-component-path]
_plot_component_path(
    path, selection=selection, title=r"Pulp $\Pi$-PLS selected component path",
    output_path=ANALYSIS_DIR / f"selected_component_path{FIGURE_SUFFIX}",
)
# --8<-- [end:plot-pulp-selected-component-path]
_render_predictor_rank_profile(
    rank_profile, output_path=ANALYSIS_DIR / f"predictor_rank_profile{FIGURE_SUFFIX}",
)
_render_observed_vs_predicted(
    oof_diagnostics, response_names=response_names,
    output_path=ANALYSIS_DIR / f"observed_vs_predicted{FIGURE_SUFFIX}",
)
_render_oof_response_r2(
    oof_diagnostics, response_names=response_names,
    output_path=ANALYSIS_DIR / f"oof_response_r2{FIGURE_SUFFIX}",
)
_render_biplot(
    structure, predictor_names=predictor_names,
    output_path=ANALYSIS_DIR / f"biplot{FIGURE_SUFFIX}",
)
_render_predictor_directions(
    factors, predictor_names=predictor_names,
    output_path=ANALYSIS_DIR / f"predictor_directions{FIGURE_SUFFIX}",
)
_render_weighted_response_directions(
    factors, response_names=response_names,
    output_path=ANALYSIS_DIR / f"weighted_response_directions{FIGURE_SUFFIX}",
)
print(f"Wrote figures to {ANALYSIS_DIR}")
