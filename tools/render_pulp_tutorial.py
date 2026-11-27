"""Generate deterministic single-chart figures for the Pulp tutorial."""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPOSITORY_ROOT / "src"
EXAMPLES_DIR = REPOSITORY_ROOT / "examples"
for path in (SRC_DIR, EXAMPLES_DIR):
    path_entry = str(path)
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "pipls-pulp-tutorial"
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from _support.metric_plotting import response_r2_ylim  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from sklearn.model_selection import RepeatedKFold  # noqa: E402

from pipls import PiPLSSearchCV  # noqa: E402
from pipls.component_path import PiPLSSelection  # noqa: E402
from pipls.datasets import PiPLSDataset  # noqa: E402
from pipls.inspection import (  # noqa: E402
    PredictionDiagnostics,
    prediction_diagnostics,
)
from pipls.selection import EPVRank  # noqa: E402
from pipls.validation import PiPLSOOFReport  # noqa: E402

DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "docs" / "assets" / "generated" / "pulp"
DOMAIN_PREDICTOR_RELATIVE_TOLERANCE = 0.15
DOMAIN_COMPONENT_RELATIVE_TOLERANCE = 0.50
EPV_SAMPLES_PER_PREDICTOR_RANK = 5.0
FIGURE_FILENAMES = (
    "search_domain.svg",
    "conditioned_search_domain.svg",
    "conditioned_component_path.svg",
    "epv_search_domain.svg",
    "component_path.svg",
    "selected_component_path.svg",
    "predictor_rank_profile.svg",
    "biplot.svg",
    "predictor_directions.svg",
    "weighted_response_directions.svg",
    "observed_vs_predicted.svg",
    "residuals_vs_predicted.svg",
    "oof_response_r2.svg",
    "final_fit_observed_vs_predicted.svg",
    "final_fit_r2.svg",
    "final_fit_residual_distribution.svg",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _figure(*, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    return plt.subplots(figsize=figsize, layout="constrained")


def _save_svg(figure: Figure, path: Path) -> None:
    figure.savefig(
        path,
        format="svg",
        metadata={"Creator": "Pi-PLS repository", "Date": None},
    )
    plt.close(figure)


def _relative_tolerance_path(
    domain: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    relative_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    component_values, rank_values, surface = domain
    exact_ranks = np.empty(component_values.size, dtype=np.intp)
    selected_ranks = np.empty(component_values.size, dtype=np.intp)
    selected_mse = np.empty(component_values.size, dtype=np.float64)

    for column, _ in enumerate(component_values):
        mse = surface[:, column]
        admissible = np.flatnonzero(np.isfinite(mse))
        admissible_mse = mse[admissible]
        exact_offset = int(np.argmin(admissible_mse))
        exact_index = int(admissible[exact_offset])
        threshold = (1.0 + relative_tolerance) * float(mse[exact_index])
        qualifying = admissible[mse[admissible] <= threshold]
        selected_index = int(qualifying[0])
        exact_ranks[column] = rank_values[exact_index]
        selected_ranks[column] = rank_values[selected_index]
        selected_mse[column] = mse[selected_index]

    return component_values, exact_ranks, selected_ranks, selected_mse


def _render_conditioned_search_domain(
    domain: tuple[np.ndarray, np.ndarray, np.ndarray],
    surface_axes: tuple[Figure, Axes],
    *,
    output_path: Path,
) -> None:
    figure, axis = surface_axes
    component_values, _, _ = domain
    (
        _,
        exact_ranks,
        selected_ranks,
        _,
    ) = _relative_tolerance_path(
        domain,
        relative_tolerance=DOMAIN_PREDICTOR_RELATIVE_TOLERANCE,
    )
    if np.array_equal(exact_ranks, selected_ranks):
        raise RuntimeError("Illustrative predictor-rank tolerance must change the path.")

    axis.plot(
        component_values,
        exact_ranks,
        linestyle="none",
        marker="o",
        markerfacecolor="black",
        markeredgecolor="white",
        markeredgewidth=1.8,
        markersize=10,
        label="Exact minimum at fixed h",
        zorder=3,
    )
    axis.plot(
        component_values,
        selected_ranks,
        marker="D",
        color="tab:orange",
        linewidth=1.5,
        markersize=6,
        label=(
            f"Smallest rank within "
            f"{100.0 * DOMAIN_PREDICTOR_RELATIVE_TOLERANCE:.0f}%"
        ),
        zorder=4,
    )
    axis.legend(loc="lower right", framealpha=0.0)
    _save_svg(figure, output_path)


def _render_conditioned_component_path(
    domain: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    output_path: Path,
) -> None:
    (
        component_values,
        _,
        selected_ranks,
        selected_mse,
    ) = _relative_tolerance_path(
        domain,
        relative_tolerance=DOMAIN_PREDICTOR_RELATIVE_TOLERANCE,
    )
    exact_index = int(np.argmin(selected_mse))
    threshold = (
        1.0 + DOMAIN_COMPONENT_RELATIVE_TOLERANCE
    ) * float(selected_mse[exact_index])
    selected_index = int(np.flatnonzero(selected_mse <= threshold)[0])
    if selected_index == exact_index:
        raise RuntimeError("Illustrative component tolerance must change the selection.")

    figure, axis = _figure(figsize=(7.4, 4.8))
    axis.plot(component_values, selected_mse, "o-", label="Conditioned component path")
    axis.axhline(
        threshold,
        linewidth=1.0,
        linestyle="--",
        color="0.35",
        label=(
            f"{100.0 * DOMAIN_COMPONENT_RELATIVE_TOLERANCE:.0f}% "
            "relative threshold"
        ),
    )
    axis.scatter(
        [component_values[exact_index]],
        [selected_mse[exact_index]],
        marker="o",
        facecolors="none",
        edgecolors="black",
        linewidths=1.5,
        s=80,
        label="Exact path minimum",
        zorder=3,
    )
    axis.scatter(
        [component_values[selected_index]],
        [selected_mse[selected_index]],
        marker="D",
        color="tab:orange",
        s=70,
        label=f"Selected h = {component_values[selected_index]}",
        zorder=4,
    )
    for index, (h_value, rank_value, mse_value) in enumerate(
        zip(component_values, selected_ranks, selected_mse, strict=True)
    ):
        if index == 0:
            xytext = (0, 7)
            va = "bottom"
        elif index == 1:
            xytext = (-4, -8)
            va = "top"
        else:
            xytext = (0, -7)
            va = "top"

        axis.annotate(
            rf"$r_\pi={int(rank_value)}$",
            (h_value, mse_value),
            xytext=xytext,
            textcoords="offset points",
            ha="center",
            va=va,
        )
    axis.set_title("Pulp conditioned component path")
    axis.set_xlabel(r"Number of components $h$")
    axis.set_ylabel("Standardized CV-MSE")
    axis.set_xticks(component_values)
    upper = max(float(np.max(selected_mse)), threshold)
    axis.set_ylim(0.0, max(1.0, 1.05 * upper))
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    _save_svg(figure, output_path)


def _render_residuals_vs_predicted(
    diagnostics: PredictionDiagnostics,
    *,
    response_names: tuple[str, ...],
    output_path: Path,
) -> None:
    # --8<-- [start:render-pulp-residuals-vs-predicted]
    figure, axis = _figure(figsize=(6.4, 5.0))
    for response, response_name in enumerate(response_names):
        axis.scatter(
            diagnostics.predicted_standardized[:, response],
            diagnostics.residual_standardized[:, response],
            label=response_name,
            alpha=0.75,
        )
    predicted = diagnostics.predicted_standardized
    residual = diagnostics.residual_standardized
    predicted_span = float(predicted.max() - predicted.min())
    residual_span = float(residual.max() - residual.min())
    axis.set_xlim(
        float(predicted.min())
        - (0.05 * predicted_span if predicted_span > 0.0 else 1.0),
        float(predicted.max())
        + (0.05 * predicted_span if predicted_span > 0.0 else 1.0),
    )
    axis.set_ylim(
        float(residual.min())
        - (0.05 * residual_span if residual_span > 0.0 else 1.0),
        float(residual.max())
        + (0.05 * residual_span if residual_span > 0.0 else 1.0),
    )
    axis.axhline(0.0, linewidth=1.0, linestyle="--", color="0.35")
    axis.set_xlabel("Nested CV-predicted response (standardized)")
    axis.set_ylabel("Standardized residual")
    axis.set_title(r"Pulp $\Pi$-PLS — Nested CV predictions")
    axis.legend(title="Response", fontsize="small", ncols=2)
    # --8<-- [end:render-pulp-residuals-vs-predicted]
    _save_svg(figure, output_path)


def _render_final_fit_observed_vs_predicted(
    diagnostics: PredictionDiagnostics,
    *,
    response_names: tuple[str, ...],
    output_path: Path,
) -> None:
    figure, axis = _figure(figsize=(6.2, 6.2))
    for response, response_name in enumerate(response_names):
        axis.scatter(
            diagnostics.observed_standardized[:, response],
            diagnostics.predicted_standardized[:, response],
            label=response_name,
            alpha=0.7,
        )

    limits_source = np.concatenate(
        [
            diagnostics.observed_standardized.ravel(),
            diagnostics.predicted_standardized.ravel(),
        ]
    )
    lower = float(limits_source.min())
    upper = float(limits_source.max())
    margin = 0.05 * (upper - lower) if upper > lower else 1.0
    limits = (lower - margin, upper + margin)
    axis.plot(limits, limits, linewidth=1.0, linestyle="--", color="0.35")
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Observed response (standardized)")
    axis.set_ylabel("Fitted response (standardized)")
    axis.set_title(r"Final $\Pi$-PLS fit: observed versus fitted")
    axis.legend(title="Response", fontsize="small", ncols=2)
    axis.grid(alpha=0.2)
    _save_svg(figure, output_path)


def _render_final_fit_r2(
    diagnostics: PredictionDiagnostics,
    *,
    response_names: tuple[str, ...],
    output_path: Path,
) -> None:
    positions = np.arange(len(response_names))
    figure, axis = _figure(figsize=(8.2, 4.8))
    axis.bar(positions, diagnostics.response_r2)
    axis.axhline(0.0, linewidth=0.8, color="0.35")
    axis.set_xticks(positions)
    axis.set_xticklabels(response_names, rotation=45, ha="right")
    axis.set_xlabel("Response")
    axis.set_ylabel(r"Fitted $R^2$")
    axis.set_title(r"Final $\Pi$-PLS fit: response-wise $R^2$")
    axis.set_ylim(*response_r2_ylim(diagnostics.response_r2))
    axis.grid(axis="y", alpha=0.2)
    _save_svg(figure, output_path)


def _render_final_fit_residual_distribution(
    diagnostics: PredictionDiagnostics,
    *,
    output_path: Path,
) -> None:
    residuals = diagnostics.residual_standardized.ravel()
    residual_mean = float(np.mean(residuals))
    residual_std = float(np.std(residuals, ddof=1))

    figure, axis = _figure(figsize=(7.0, 4.8))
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
    _save_svg(figure, output_path)

def _write_manifest(
    output_dir: Path,
    *,
    data: PiPLSDataset,
    search: PiPLSSearchCV,
    selection: PiPLSSelection,
    report: PiPLSOOFReport,
    oof_diagnostics: PredictionDiagnostics,
    fitted_diagnostics: PredictionDiagnostics,
    displayed_components: tuple[int, ...],
    epv_selection: PiPLSSelection,
    epv_refit_rank: int,
    inner_cv: RepeatedKFold,
    outer_cv: RepeatedKFold,
) -> Path:
    figures = [
        {"filename": filename, "sha256": _sha256(output_dir / filename)}
        for filename in FIGURE_FILENAMES
    ]
    manifest = {
        "schema_version": 5,
        "dataset": {
            "id": data.metadata["dataset"]["id"],
            "version": data.metadata["dataset"]["version"],
            "source_doi": data.metadata["source"]["doi"],
            "license": data.metadata["license"]["identifier"],
            "resource_sha256": dict(data.metadata["integrity"]["resource_sha256"]),
            "array_sha256": dict(data.metadata["integrity"]["array_sha256"]),
        },
        "analysis": {
            "chosen_n_components": selection.n_components,
            "chosen_predictor_rank": selection.predictor_rank,
            "rank_policy": "CVRank",
            "component_selection": "manual",
            "validation_kind": report.validation_kind,
            "nested_mean_fold_mse": report.mean_fold_mse,
            "nested_std_fold_mse": report.std_fold_mse,
            "displayed_components": [
                component + 1 for component in displayed_components
            ],
            "factor_sign_anchor": {"response": "TI", "sign": "positive"},
            "detailed_responses": list(data.target_names),
            "prediction_kind": oof_diagnostics.prediction_kind,
            "path_selection_explanation": {
                "predictor_rank_relative_tolerance": (
                    DOMAIN_PREDICTOR_RELATIVE_TOLERANCE
                ),
                "component_relative_tolerance": DOMAIN_COMPONENT_RELATIVE_TOLERANCE,
                "epv_samples_per_predictor_rank": EPV_SAMPLES_PER_PREDICTOR_RANK,
                "epv_split_predictor_ranks": list(epv_selection.split_predictor_ranks),
                "epv_refit_predictor_rank": epv_refit_rank,
            },
            "cross_validation": {
                "splitter": type(inner_cv).__name__,
                "n_splits": search.n_splits_ // inner_cv.n_repeats,
                "n_repeats": inner_cv.n_repeats,
                "random_state": inner_cv.random_state,
                "materialized_splits": search.n_splits_,
            },
            "outer_cross_validation": {
                "splitter": type(outer_cv).__name__,
                "n_splits": len(report.fold_results) // outer_cv.n_repeats,
                "n_repeats": outer_cv.n_repeats,
                "random_state": outer_cv.random_state,
                "materialized_splits": len(report.fold_results),
            },
            "outer_predictor_ranks": [fold.predictor_rank for fold in report.fold_results],
            "oof_predictions_per_observation": int(
                report.oof_prediction_counts[0]
            ),
            "response_r2": [
                {"response": name, "value": float(value)}
                for name, value in zip(
                    data.target_names, oof_diagnostics.response_r2, strict=True
                )
            ],
        },
        "final_fit": {
            "prediction_kind": fitted_diagnostics.prediction_kind,
            "response_r2": [
                {"response": name, "value": float(value)}
                for name, value in zip(
                    data.target_names, fitted_diagnostics.response_r2, strict=True
                )
            ],
            "pooled_standardized_residuals": {
                "count": int(fitted_diagnostics.residual_standardized.size),
                "mean": float(np.mean(fitted_diagnostics.residual_standardized)),
                "sample_sd": float(
                    np.std(fitted_diagnostics.residual_standardized, ddof=1)
                ),
            },
        },
        "figures": figures,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def render_pulp_tutorial_assets(output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Run the maintained showcase once, then render documentation-only illustrations."""
    output_dir = output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    showcase = runpy.run_path(
        str(EXAMPLES_DIR / "04_pulp_real_data.py"),
        init_globals={"ANALYSIS_DIR": output_dir, "FIGURE_SUFFIX": ".svg"},
    )
    data = showcase["data"]
    X, Y = data.X, data.Y
    search = showcase["search"]
    selection = showcase["selection"]
    report = showcase["report"]
    model = showcase["model"]
    inner_cv = showcase["INNER_CV"]
    outer_cv = showcase["outer_cv"]
    oof_diagnostics = showcase["oof_diagnostics"]
    if not search.search_is_exhaustive_:
        raise RuntimeError("The Pulp domain figure requires exhaustive search.")
    if not np.all(report.oof_prediction_counts == outer_cv.n_repeats):
        raise RuntimeError("Repeated Pulp CV must predict every observation once per repetition.")

    # The additional path-selection illustrations reuse the already evaluated domain.
    figure, axis, components, ranks, errors = showcase["_search_surface_figure"](
        search, title="Pulp exhaustive search: conditional rank selection",
    )
    _render_conditioned_search_domain(
        (components, ranks, errors), (figure, axis),
        output_path=output_dir / "conditioned_search_domain.svg",
    )
    _render_conditioned_component_path(
        (components, ranks, errors), output_path=output_dir / "conditioned_component_path.svg",
    )
    epv_search = PiPLSSearchCV(
        rank_selection=EPVRank(EPV_SAMPLES_PER_PREDICTOR_RANK), cv=inner_cv,
    ).fit(X, Y)
    epv_selection = epv_search.select()
    showcase["_plot_component_path"](
        epv_search.component_path_, selection=epv_selection,
        title="Pulp fit-local EPV component path",
        output_path=output_dir / "epv_search_domain.svg",
    )

    # Extended diagnostics are not required in the introductory executable example.
    # --8<-- [start:pulp-final-fit-diagnostics]
    fitted_diagnostics = prediction_diagnostics(
        Y, model.predict(X), prediction_kind="fitted values",
    )
    # --8<-- [end:pulp-final-fit-diagnostics]
    _render_residuals_vs_predicted(
        oof_diagnostics, response_names=data.target_names,
        output_path=output_dir / "residuals_vs_predicted.svg",
    )
    _render_final_fit_observed_vs_predicted(
        fitted_diagnostics, response_names=data.target_names,
        output_path=output_dir / "final_fit_observed_vs_predicted.svg",
    )
    _render_final_fit_r2(
        fitted_diagnostics, response_names=data.target_names,
        output_path=output_dir / "final_fit_r2.svg",
    )
    _render_final_fit_residual_distribution(
        fitted_diagnostics, output_path=output_dir / "final_fit_residual_distribution.svg",
    )
    return _write_manifest(
        output_dir, data=data, search=search, selection=selection, report=report,
        oof_diagnostics=oof_diagnostics, fitted_diagnostics=fitted_diagnostics,
        displayed_components=tuple(range(selection.n_components)),
        epv_selection=epv_selection, epv_refit_rank=epv_search.best_estimator_.predictor_rank_,
        inner_cv=inner_cv, outer_cv=outer_cv,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory receiving the generated SVG files and manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = render_pulp_tutorial_assets(args.output_dir)
    print(f"Wrote Pulp tutorial figures to {manifest.parent}")


if __name__ == "__main__":
    main()
