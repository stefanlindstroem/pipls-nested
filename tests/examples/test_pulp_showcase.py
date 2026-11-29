"""Exercise the canonical Pulp workflow once through its documentation renderer."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure
from sklearn import model_selection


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
    assert namespace["oof_diagnostics"].prediction_kind == "nested_oof"
    assert all(fold.n_components == selection.n_components for fold in report.fold_results)
    assert all(fold.selection is not None for fold in report.fold_results)
    np.testing.assert_array_equal(report.oof_prediction_counts, 1)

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

    biplot = namespace["biplot"]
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

    for name, diagnostics, x_field, y_field in (
        ("observed_vs_predicted", namespace["oof_diagnostics"],
         "observed_standardized", "estimated_standardized"),
        ("residuals_vs_predicted", namespace["oof_diagnostics"],
         "estimated_standardized", "residual_standardized"),
        ("final_fit_observed_vs_predicted", namespace["fitted_diagnostics"],
         "observed_standardized", "estimated_standardized"),
    ):
        axis = figures[f"{name}.svg"].axes[0]
        artists = {artist.get_label(): artist for artist in axis.collections}
        for index, response in enumerate(namespace["response_names"]):
            np.testing.assert_allclose(
                artists[response].get_offsets(),
                np.column_stack((getattr(diagnostics, x_field)[:, index],
                                 getattr(diagnostics, y_field)[:, index])),
            )
    assert namespace["fitted_diagnostics"].prediction_kind == "fitted"
    for name, diagnostics in (
        ("oof_response_r2", namespace["oof_diagnostics"]),
        ("final_fit_r2", namespace["fitted_diagnostics"]),
    ):
        bars = figures[f"{name}.svg"].axes[0].patches
        np.testing.assert_allclose([bar.get_height() for bar in bars], diagnostics.response_r2)
