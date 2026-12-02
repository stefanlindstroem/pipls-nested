"""Fit and inspect a Pulp Pi-PLS model directly in memory."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _support.metric_plotting import response_r2_ylim
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from numpy.typing import NDArray

# --8<-- [start:pulp-imports]
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold, cross_validate

from pipls import PiPLSSearchCV
from pipls.component_path import ComponentPath, PredictorRankProfile, Selection
from pipls.datasets import load_pulp
from pipls.inspection import BiplotCoordinates, biplot_coordinates
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import FixedComponents, RankSearch
from pipls.validation import OOFReport

# --8<-- [end:pulp-imports]

# The documentation renderer can override only the output location and format.
ANALYSIS_DIR = globals().get(
    "ANALYSIS_DIR", Path(__file__).resolve().parent / "results" / "pulp_post_analysis"
)
FIGURE_SUFFIX = globals().get("FIGURE_SUFFIX", ".pdf")


# --8<-- [start:load-pulp-data]
data = load_pulp()
X, Y = data.X, data.Y
predictor_names = data.feature_names
response_names = data.target_names
# --8<-- [end:load-pulp-data]

# --8<-- [start:pulp-exhaustive-search]
inner_cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
search = PiPLSSearchCV(
    cv=inner_cv,
    rank_selection=RankSearch(search_method="exhaustive"),
    refit=False,
).fit(X, Y)
path = search.component_path_
# --8<-- [end:pulp-exhaustive-search]

# Inspect the component path before choosing a component count.
print("Components | Standardized CV-MSE")
for count, error in zip(path.n_components, path.mean_cv_mse, strict=True):
    print(f"{count:10d} | {error:.3f}")

# --8<-- [start:fit-pulp-model]
# Select three components manually from the CV-MSE path.
selection = search.select(n_components=3)
rank_profile = search.predictor_rank_profile(selection.n_components)
# --8<-- [end:fit-pulp-model]

# --8<-- [start:pulp-nested-assessment]
# Repeat rank selection within each outer training fold.
# Assessment is conditional on the component count chosen using all data.
assessment = PiPLSSearchCV(
    cv=inner_cv,
    rank_selection=RankSearch(search_method="exhaustive"),
    component_selection=FixedComponents(selection.n_components),
)
outer_cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=1)
results = cross_validate(
    assessment, X, Y, cv=outer_cv,
    scoring=neg_response_standardized_mse,
    return_estimator=True, return_indices=True, error_score="raise",
)
report = OOFReport.from_cv_results(results, X, Y, cv=outer_cv)
# --8<-- [end:pulp-nested-assessment]
del results
print(f"Nested rank selection at h={selection.n_components}, chosen on all data")
print("Mean +/- SD across outer folds:")
print(f"Standardized CV-MSE: {report.mean_fold_mse:.3f} +/- {report.std_fold_mse:.3f}")
print(f"CV-R2: {report.mean_fold_r2:.3f} +/- {report.std_fold_r2:.3f}")

# --8<-- [start:pulp-final-refit]
model = search.fit_selected(X, Y, selection=selection)
# --8<-- [end:pulp-final-refit]

# --8<-- [start:pulp-oof-inspection-results]
covered = report.oof_prediction_counts > 0
Y_oof = report.oof_predictions[covered]
Y_cs = (Y - model.y_mean_) / model.y_scale_
Y_oof_cs = (Y_oof - model.y_mean_) / model.y_scale_
oof_response_r2 = r2_score(Y[covered], Y_oof, multioutput="raw_values")
# --8<-- [end:pulp-oof-inspection-results]
if not report.has_complete_oof_coverage:
    print(f"OOF coverage: {covered.sum()}/{len(Y)} observations")

# --8<-- [start:pulp-fitted-model-inspection-results]
decomposition = model.decomposition_
P = decomposition.predictor_directions
Q = decomposition.response_directions
dilation = decomposition.dilation
pivots = np.argmax(np.abs(P), axis=0)
component_signs = np.where(P[pivots, np.arange(dilation.size)] < 0.0, -1.0, 1.0)
# Use positive TI orientation, falling back to the predictor sign at zero.
anchor = Q[response_names.index("TI")]
component_signs = np.where(anchor == 0.0, component_signs, np.sign(anchor))
predictor_directions = P * component_signs
response_directions = Q * component_signs
weighted_response_directions = response_directions * dilation
# --8<-- [end:pulp-fitted-model-inspection-results]

# --8<-- [start:pulp-biplot-coordinates]
biplot = biplot_coordinates(
    model.x_scores_ * component_signs,
    model.x_loadings_ * component_signs,
    components=(0, 1),
)
# --8<-- [end:pulp-biplot-coordinates]

# --8<-- [start:pulp-final-fit-diagnostics]
Y_fitted = model.predict(X)
Y_fitted_cs = (Y_fitted - model.y_mean_) / model.y_scale_
fitted_residuals = Y_cs - Y_fitted_cs
fitted_response_r2 = r2_score(Y, Y_fitted, multioutput="raw_values")
# --8<-- [end:pulp-final-fit-diagnostics]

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


def plot_search_domain(search: PiPLSSearchCV) -> Figure:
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
    return figure


def plot_component_path(
    component_path: ComponentPath,
    *,
    selection: Selection | None,
    title: str,
) -> Figure:
    figure, axis = plt.subplots(figsize=(7.4, 4.8), layout="constrained")
    axis.errorbar(
        component_path.n_components,
        component_path.mean_cv_mse,
        yerr=component_path.std_cv_mse,
        fmt="o-",
        color="tab:blue",
        ecolor="0.55",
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
        axis.legend(frameon=False)
    axis.set_title(title)
    axis.set_xlabel("Number of components")
    axis.set_ylabel("Standardized CV-MSE (±1 SD)")
    axis.set_xticks(component_path.n_components)
    upper = float(np.max(component_path.mean_cv_mse + component_path.std_cv_mse))
    axis.set_ylim(0.0, max(1.0, 1.05 * upper))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.2)
    return figure


def plot_predictor_rank_profile(profile: PredictorRankProfile) -> Figure:
    figure, axis = plt.subplots(figsize=(7.4, 4.8), layout="constrained")
    axis.errorbar(
        profile.predictor_rank,
        profile.mean_cv_mse,
        yerr=profile.std_cv_mse,
        fmt="o-",
        color="tab:blue",
        ecolor="0.55",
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
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False)
    return figure


def plot_biplot(
    biplot: BiplotCoordinates,
    *,
    predictor_names: tuple[str, ...],
) -> Figure:
    figure, axis = plt.subplots(figsize=(9.0, 7.0), layout="constrained")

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
    axis.legend(frameon=False)
    return figure


def plot_predictor_directions(
    predictor_directions: NDArray[np.float64],
    *,
    predictor_names: tuple[str, ...],
) -> Figure:
    figure, axis = plt.subplots(figsize=(10.0, 5.4), layout="constrained")
    predictor_positions = np.arange(len(predictor_names))
    n_components = predictor_directions.shape[1]
    predictor_width = 0.8 / n_components
    for component in range(n_components):
        offset = (component - (n_components - 1) / 2.0) * predictor_width
        axis.bar(
            predictor_positions + offset,
            predictor_directions[:, component],
            width=predictor_width,
            label=f"Component {component + 1}",
        )
    axis.axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axis.set_xticks(predictor_positions)
    axis.set_xticklabels(predictor_names)
    axis.set_xlabel("Predictor")
    axis.set_ylabel(r"Predictor direction $P_{:k}$")
    axis.legend(frameon=False)
    axis.tick_params(axis="x", labelrotation=45)
    for label in axis.get_xticklabels():
        label.set_horizontalalignment("right")
    return figure


def plot_weighted_response_directions(
    weighted_response_directions: NDArray[np.float64],
    *,
    response_names: tuple[str, ...],
) -> Figure:
    figure, axis = plt.subplots(figsize=(8.2, 5.4), layout="constrained")
    response_positions = np.arange(len(response_names))
    n_components = weighted_response_directions.shape[1]
    response_width = 0.8 / n_components
    for component in range(n_components):
        offset = (component - (n_components - 1) / 2.0) * response_width
        axis.bar(
            response_positions + offset,
            weighted_response_directions[:, component],
            width=response_width,
            label=f"Component {component + 1}",
        )
    axis.axhline(0.0, linewidth=0.8, linestyle="--", color="0.45")
    axis.set_xticks(response_positions)
    axis.set_xticklabels(response_names)
    axis.set_xlabel("Response")
    axis.set_ylabel(r"Weighted response direction $D_kQ_{:k}$")
    axis.legend(frameon=False)
    axis.tick_params(axis="x", labelrotation=45)
    for label in axis.get_xticklabels():
        label.set_horizontalalignment("right")
    return figure


def plot_response_diagnostics(
    observed: NDArray[np.float64],
    estimated: NDArray[np.float64],
    response_r2: NDArray[np.float64],
    *,
    response_names: tuple[str, ...],
    fitted: bool = False,
    residuals: bool = False,
) -> Figure:
    """Plot standardized responses or residuals, retaining their provenance."""
    estimate_label = "Fitted" if fitted else "Estimated"
    x = estimated if residuals else observed
    y = observed - estimated if residuals else estimated
    figure, axis = plt.subplots(figsize=(7.2, 5.4), layout="constrained")
    markers = ("o", "s", "^", "D", "v", "P", "X", "<")
    colors = plt.get_cmap("tab10")
    for response, name in enumerate(response_names):
        axis.scatter(
            x[:, response], y[:, response], label=name,
            color=colors(response), marker=markers[response], s=30,
            alpha=0.8, linewidths=0.4, edgecolors="white", zorder=2,
        )
    if residuals:
        axis.axhline(0.0, linestyle="--", color="0.5", linewidth=1.0)
        axis.set_xlabel(f"{estimate_label} response (standardized)")
        axis.set_ylabel("Standardized residual")
    else:
        lower = min(float(x.min()), float(y.min()))
        upper = max(float(x.max()), float(y.max()))
        margin = 0.05 * (upper - lower) if upper > lower else 1.0
        limits = (lower - margin, upper + margin)
        axis.plot(limits, limits, "--", color="0.5", linewidth=1.0, zorder=1)
        axis.set_xlim(limits)
        axis.set_ylim(limits)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("Observed response (standardized)")
        axis.set_ylabel(f"{estimate_label} response (standardized)")
    assessment_label = "Final fit" if fitted else "Conditional nested CV"
    title = f"Pulp: {assessment_label}"
    if residuals:
        title += " residuals"
    else:
        title += f"\nMean $R^2$ = {response_r2.mean():.2f}"
    axis.set_title(title)
    axis.set_axisbelow(True)
    axis.grid(alpha=0.2)
    axis.legend(title="Response", loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    return figure


def plot_response_r2(
    response_r2: NDArray[np.float64],
    *,
    response_names: tuple[str, ...],
    fitted: bool = False,
) -> Figure:
    figure, axis = plt.subplots(figsize=(7.4, 5.0), layout="constrained")
    positions = np.arange(len(response_names))
    colors = plt.get_cmap("tab10")
    axis.bar(positions, response_r2, color=colors(positions))
    axis.axhline(0.0, linewidth=0.8, linestyle="--", color="0.35")
    axis.set_xticks(positions, response_names, rotation=45, ha="right")
    axis.set_xlabel("Response")
    axis.set_ylabel(r"Fitted $R^2$" if fitted else r"Response-wise Nested CV $R^2$")
    axis.set_ylim(*response_r2_ylim(response_r2))
    title = "Final fit" if fitted else "Conditional nested CV"
    axis.set_title(f"Pulp: {title}")
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.2)
    return figure


def plot_residual_distribution(
    residuals: NDArray[np.float64],
) -> Figure:
    residuals = residuals.ravel()
    residual_mean = float(np.mean(residuals))
    residual_std = float(np.std(residuals, ddof=1))

    figure, axis = plt.subplots(layout="constrained", figsize=(7.0, 4.8))
    axis.hist(
        residuals,
        bins=18,
        density=True,
        alpha=0.65,
        label="Standardized residuals",
    )
    if residual_std > 0.0:
        x_values = np.linspace(float(residuals.min()), float(residuals.max()), 300)
        normal_density = np.exp(
            -0.5 * ((x_values - residual_mean) / residual_std) ** 2
        ) / (residual_std * np.sqrt(2.0 * np.pi))
        axis.plot(
            x_values,
            normal_density,
            linewidth=1.5,
            label="Matched normal density",
        )
    axis.axvline(0.0, linewidth=0.8, linestyle="--", color="0.35")
    axis.set_xlabel("Standardized residual")
    axis.set_ylabel("Density")
    axis.set_title(r"Final $\Pi$-PLS fit: residual distribution")
    axis.legend()
    return figure


ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
figures = {
    "search_domain": plot_search_domain(search),
    "component_path": plot_component_path(
        path, selection=selection, title=r"Pulp $\Pi$-PLS component path",
    ),
    "predictor_rank_profile": plot_predictor_rank_profile(rank_profile),
    "observed_vs_predicted": plot_response_diagnostics(
        Y_cs[covered], Y_oof_cs, oof_response_r2, response_names=response_names,
    ),
    "residuals_vs_predicted": plot_response_diagnostics(
        Y_cs[covered], Y_oof_cs, oof_response_r2, response_names=response_names, residuals=True,
    ),
    "oof_response_r2": plot_response_r2(oof_response_r2, response_names=response_names),
    "biplot": plot_biplot(biplot, predictor_names=predictor_names),
    "predictor_directions": plot_predictor_directions(
        predictor_directions, predictor_names=predictor_names,
    ),
    "weighted_response_directions": plot_weighted_response_directions(
        weighted_response_directions, response_names=response_names,
    ),
    "final_fit_observed_vs_predicted": plot_response_diagnostics(
        Y_cs, Y_fitted_cs, fitted_response_r2, response_names=response_names, fitted=True,
    ),
    "final_fit_r2": plot_response_r2(
        fitted_response_r2, response_names=response_names, fitted=True,
    ),
    "final_fit_residual_distribution": plot_residual_distribution(fitted_residuals),
}
for name, figure in figures.items():
    _save_figure(figure, ANALYSIS_DIR / f"{name}{FIGURE_SUFFIX}")
print(f"Wrote figures to {ANALYSIS_DIR}")
