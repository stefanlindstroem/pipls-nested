"""Exercise the canonical Pulp workflow once through its documentation renderer."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure
from sklearn import model_selection
from sklearn.metrics import r2_score

from pipls import PiPLSSearchCV


def test_pulp_showcase_manual_selection_and_nested(tmp_path, monkeypatch):
    repository = Path(__file__).resolve().parents[2]
    source = repository / "examples" / "04_pulp_real_data.py"
    repeated_kfold = model_selection.RepeatedKFold

    def one_repetition(*, n_splits, n_repeats, random_state):
        return repeated_kfold(n_splits=n_splits, n_repeats=1, random_state=random_state)

    monkeypatch.setattr(model_selection, "RepeatedKFold", one_repetition)
    figures = {}
    original_savefig = Figure.savefig

    def capture_figure(self, filename, *args, **kwargs):
        figures[Path(filename).name] = self
        return original_savefig(self, filename, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_figure)
    adaptive_profiles = []
    original_profile = PiPLSSearchCV.predictor_rank_profile

    def capture_profile(self, n_components):
        profile = original_profile(self, n_components)
        if getattr(self.rank_selection_, "search_method", None) == "adaptive":
            adaptive_profiles.append(profile)
        return profile

    monkeypatch.setattr(PiPLSSearchCV, "predictor_rank_profile", capture_profile)
    renderer = runpy.run_path(str(repository / "tools" / "render_pulp_tutorial.py"))
    original_run_path = runpy.run_path
    executions = []

    def record_execution(filename, **kwargs):
        namespace = original_run_path(filename, **kwargs)
        executions.append((Path(filename), namespace))
        return namespace

    monkeypatch.setattr(runpy, "run_path", record_execution)
    output_dir = tmp_path / "tutorial"
    output_dir.mkdir()
    unrelated = output_dir / "notes.txt"
    unrelated.touch()
    manifest = renderer["render_pulp_tutorial_assets"](output_dir)
    assert unrelated.is_file()
    assert len(executions) == 1
    path, namespace = executions[0]
    assert path == source
    assert manifest.is_file()
    assert all((manifest.parent / name).is_file() for name in figures)
    search, selection, model = (namespace[name] for name in ("search", "selection", "model"))
    report = namespace["report"]
    assert search.search_is_exhaustive_
    assert not search.refit
    assert selection.n_components == model.n_components_ == 3
    assert selection.rule is None
    assert selection.predictor_rank == model.predictor_rank_
    assert report.validation_kind == "nested"
    assert all(fold.n_components == selection.n_components for fold in report.fold_results)
    assert all(fold.selection is not None for fold in report.fold_results)
    np.testing.assert_array_equal(report.oof_prediction_counts, 1)

    nominal_axis = figures["epv_nominal_rank.svg"].axes[0]
    for line, c in zip(nominal_axis.lines, (5, 10), strict=True):
        np.testing.assert_array_equal(line.get_ydata(), np.ceil(line.get_xdata() / c))
    adjustment_axis = figures["epv_component_adjustment.svg"].axes[0]
    baseline, lower_bound, adjusted = adjustment_axis.lines
    np.testing.assert_array_equal(lower_bound.get_ydata(), adjusted.get_xdata())
    np.testing.assert_array_equal(
        adjusted.get_ydata(), np.maximum(adjusted.get_xdata(), baseline.get_ydata()[0])
    )

    (adaptive_profile,) = adaptive_profiles
    exhaustive_profile = search.predictor_rank_profile(adaptive_profile.n_components)
    exhaustive_axis, adaptive_axis = figures["adaptive_rank_comparison.svg"].axes
    assert set(adaptive_profile.predictor_rank) < set(exhaustive_profile.predictor_rank)
    shared_indices = np.searchsorted(
        exhaustive_profile.predictor_rank, adaptive_profile.predictor_rank,
    )
    np.testing.assert_allclose(
        adaptive_profile.mean_cv_mse, exhaustive_profile.mean_cv_mse[shared_indices],
    )
    for axis, profile in (
        (exhaustive_axis, exhaustive_profile), (adaptive_axis, adaptive_profile),
    ):
        evaluated, selected = axis.lines
        np.testing.assert_array_equal(evaluated.get_xdata(), profile.predictor_rank)
        np.testing.assert_allclose(evaluated.get_ydata(), profile.mean_cv_mse)
        np.testing.assert_array_equal(selected.get_xdata(), [profile.selection.predictor_rank])
        np.testing.assert_allclose(selected.get_ydata(), [profile.selection.mean_cv_mse])
    assert exhaustive_axis.get_ylim() == adaptive_axis.get_ylim()

    rank_axis = figures["predictor_rank_profile.svg"].axes[0]
    profile = namespace["rank_profile"]
    assert profile.n_components == selection.n_components
    upper = max(1.0, 1.05 * np.max(profile.mean_cv_mse + profile.std_cv_mse))
    assert rank_axis.get_ylim() == pytest.approx((0.0, upper))
    assert rank_axis.get_ylabel() == "Standardized CV-MSE (±1 SD)"
    assert rank_axis.get_legend() is not None

    surface_axis, colorbar_axis = figures["search_domain.svg"].axes
    (image,) = surface_axis.images
    assert image.origin == "lower"
    assert image.get_interpolation() == "nearest"
    assert colorbar_axis.get_ylabel() == "Standardized CV-MSE"
    components = surface_axis.get_xticks()
    ranks = surface_axis.get_yticks()
    surface = image.get_array()
    np.testing.assert_array_equal(np.ma.getmaskarray(surface), ranks[:, None] < components)
    for h, r, mse in zip(
        search.cv_results_["n_components"],
        search.cv_results_["predictor_rank"],
        search.cv_results_["mean_response_standardized_mse"],
        strict=True,
    ):
        assert surface[int(r) - 1, int(h) - 1] == pytest.approx(mse)

    # Check the alternate PDF rendering on existing evidence, without refitting the showcase.
    figure = namespace["plot_search_domain"](search)
    namespace["_save_figure"](figure, tmp_path / "search_domain.pdf")
    pdf_axis = figures["search_domain.pdf"].axes[0]
    pdf_image = pdf_axis.images[0]
    assert (tmp_path / "search_domain.pdf").is_file()
    np.testing.assert_array_equal(pdf_image.get_array(), surface)
    np.testing.assert_array_equal(pdf_axis.get_xticks(), components)
    np.testing.assert_array_equal(pdf_axis.get_yticks(), ranks)
    assert pdf_image.get_extent() == image.get_extent()
    assert pdf_image.get_clim() == image.get_clim()
    np.testing.assert_array_equal(pdf_image.get_cmap().get_bad(), image.get_cmap().get_bad())

    decomposition = model.decomposition_
    P = decomposition.predictor_directions
    Q = decomposition.response_directions
    dilation = decomposition.dilation
    pivots = np.argmax(np.abs(P), axis=0)
    predictor_signs = np.where(P[pivots, np.arange(dilation.size)] < 0, -1.0, 1.0)
    anchor = Q[namespace["response_names"].index("TI")]
    signs = np.where(anchor == 0, predictor_signs, np.sign(anchor))
    for name, expected in (
        ("predictor_directions", P * signs),
        ("weighted_response_directions", Q * signs * dilation),
    ):
        axis = figures[f"{name}.svg"].axes[0]
        np.testing.assert_array_equal(
            np.column_stack([[bar.get_height() for bar in bars] for bars in axis.containers]),
            expected,
        )
    np.testing.assert_allclose(
        namespace["predictor_directions"] @ namespace["weighted_response_directions"].T,
        decomposition.standardized_regression_map, atol=1e-14,
    )
    biplot = namespace["biplot"]
    np.testing.assert_allclose(
        biplot.sample_coordinates,
        model.x_scores_[:, :2] * signs[:2] * biplot.scaling_factors,
    )
    np.testing.assert_allclose(
        biplot.predictor_coordinates,
        model.x_loadings_[:, :2] * signs[:2] / biplot.scaling_factors,
    )
    biplot_axis = figures["biplot.svg"].axes[0]
    np.testing.assert_array_equal(
        biplot_axis.collections[0].get_offsets(), biplot.sample_coordinates
    )
    assert biplot_axis.get_aspect() == 1.0
    assert tuple(label.get_text() for label in biplot_axis.texts) == namespace["predictor_names"]
    np.testing.assert_array_equal(
        [label.xy for label in biplot_axis.texts], biplot.predictor_coordinates
    )

    prediction_axis = figures["observed_vs_predicted.svg"].axes[0]
    assert prediction_axis.get_ylabel() == "Estimated response (standardized)"
    assert figures["residuals_vs_predicted.svg"].axes[0].get_xlabel() == (
        "Estimated response (standardized)"
    )
    assert prediction_axis.get_xlim() == prediction_axis.get_ylim()
    assert prediction_axis.get_aspect() == 1.0
    r2_axis = figures["oof_response_r2.svg"].axes[0]
    assert r2_axis.get_ylim()[0] <= 0.0
    assert r2_axis.get_ylim()[1] == 1.0
    assert r2_axis.get_ylabel() == r"Response-wise Nested CV $R^2$"

    X, Y = namespace["X"], namespace["Y"]
    covered = report.oof_prediction_counts > 0
    Y_cs = (Y - model.y_mean_) / model.y_scale_
    Y_oof = report.oof_predictions[covered]
    Y_oof_cs = (Y_oof - model.y_mean_) / model.y_scale_
    Y_fitted = model.predict(X)
    Y_fitted_cs = (Y_fitted - model.y_mean_) / model.y_scale_
    for name, x, y in (
        ("observed_vs_predicted", Y_cs[covered], Y_oof_cs),
        ("residuals_vs_predicted", Y_oof_cs, Y_cs[covered] - Y_oof_cs),
        ("final_fit_observed_vs_predicted", Y_cs, Y_fitted_cs),
    ):
        axis = figures[f"{name}.svg"].axes[0]
        artists = {artist.get_label(): artist for artist in axis.collections}
        for index, response in enumerate(namespace["response_names"]):
            np.testing.assert_allclose(
                artists[response].get_offsets(), np.column_stack((x[:, index], y[:, index])),
            )
    oof_r2 = r2_score(Y[covered], Y_oof, multioutput="raw_values")
    fitted_r2 = r2_score(Y, Y_fitted, multioutput="raw_values")
    assert oof_r2.mean() == pytest.approx(report.pooled_oof_r2)
    metadata = json.loads(manifest.read_text())
    for name, scores, key, kind in (
        ("oof_response_r2", oof_r2, "analysis", "nested_oof"),
        ("final_fit_r2", fitted_r2, "final_fit", "fitted"),
    ):
        bars = figures[f"{name}.svg"].axes[0].patches
        np.testing.assert_allclose([bar.get_height() for bar in bars], scores)
        assert metadata[key]["prediction_kind"] == kind
        assert metadata[key]["response_coordinate_reference"] == "final_fitted_model"
        np.testing.assert_allclose(
            [entry["value"] for entry in metadata[key]["response_r2"]], scores,
        )
    residuals = Y_cs - Y_fitted_cs
    summary = metadata["final_fit"]["pooled_standardized_residuals"]
    assert summary["count"] == residuals.size
    assert summary["mean"] == pytest.approx(residuals.mean())
    assert summary["sample_sd"] == pytest.approx(residuals.std(ddof=1))
