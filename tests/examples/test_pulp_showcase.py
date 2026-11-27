"""Keep the executable showcase and its nested assessment aligned."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure
from sklearn import model_selection


def test_pulp_showcase_manual_selection_and_nested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = Path(__file__).resolve().parents[2]
    source = repository / "examples" / "04_pulp_real_data.py"
    example = tmp_path / source.name
    example.write_bytes(source.read_bytes())
    monkeypatch.syspath_prepend(str(source.parent))

    # Exercise the actual workflow with one repetition to keep the smoke test short.
    repeated_kfold = model_selection.RepeatedKFold

    def one_repetition(*, n_splits: int, n_repeats: int, random_state: int):
        assert n_repeats == 10
        return repeated_kfold(n_splits=n_splits, n_repeats=1, random_state=random_state)

    monkeypatch.setattr(model_selection, "RepeatedKFold", one_repetition)
    # Capture the actual figures before closing, not just the generated filenames.
    figures = {}
    original_savefig = Figure.savefig

    def capture_figure(self, filename, *args, **kwargs):
        figures[Path(filename).name] = self
        return original_savefig(self, filename, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_figure)
    from pipls import validation

    reports = []
    original_report = validation.PiPLSOOFReport.from_cv_results

    def record_report(*args, **kwargs):
        report = original_report(*args, **kwargs)
        reports.append(report)
        return report

    monkeypatch.setattr(
        validation.PiPLSOOFReport, "from_cv_results", staticmethod(record_report),
    )
    namespace = runpy.run_path(str(example))
    search = namespace["search"]
    selection = namespace["selection"]
    model = namespace["model"]
    report = namespace["report"]

    assert search.search_is_exhaustive_
    assert not search.refit
    assert selection.n_components == model.n_components_ == 3
    assert selection.rule is None
    assert selection.predictor_rank == model.predictor_rank_
    assert len(reports) == 1
    assert reports[0] is report
    assert report.validation_kind == "nested"
    assert namespace["oof_diagnostics"].prediction_kind == "nested OOF predictions"
    assert all(fold.n_components == selection.n_components for fold in report.fold_results)
    assert all(fold.selection is not None for fold in report.fold_results)
    np.testing.assert_array_equal(report.oof_prediction_counts, 1)
    assert {p.name for p in namespace["ANALYSIS_DIR"].glob("*.pdf")} == {
        "search_domain.pdf", "component_path.pdf", "selected_component_path.pdf",
        "predictor_rank_profile.pdf", "observed_vs_predicted.pdf", "oof_response_r2.pdf",
        "biplot.pdf", "predictor_directions.pdf", "weighted_response_directions.pdf",
    }

    rank_axis = figures["predictor_rank_profile.pdf"].axes[0]
    profile = namespace["rank_profile"]
    upper = max(1.0, 1.05 * np.max(profile.cv_mse_mean + profile.cv_mse_std))
    assert rank_axis.get_ylim() == pytest.approx((0.0, upper))
    assert rank_axis.get_ylabel() == "Standardized CV-MSE (±1 SD)"
    assert rank_axis.get_legend() is not None

    surface_figure = figures["search_domain.pdf"]
    surface_axis, colorbar_axis = surface_figure.axes
    (image,) = surface_axis.images
    assert image.origin == "lower"
    assert image.get_interpolation() == "nearest"
    assert image.get_cmap().name == "viridis"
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
    # Execute the actual renderer, with one execution of the canonical example.
    renderer = runpy.run_path(str(repository / "tools" / "render_pulp_tutorial.py"))
    original_run_path = runpy.run_path
    executions = []

    def record_execution(filename, **kwargs):
        executions.append(Path(filename))
        return original_run_path(filename, **kwargs)

    monkeypatch.setattr(runpy, "run_path", record_execution)
    manifest_path = renderer["render_pulp_tutorial_assets"](tmp_path / "tutorial")
    assert executions == [source]
    assert len(reports) == 2
    np.testing.assert_allclose(reports[-1].oof_predictions, report.oof_predictions)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["analysis"]["chosen_n_components"] == selection.n_components
    assert manifest["analysis"]["chosen_predictor_rank"] == selection.predictor_rank
    assert manifest["analysis"]["nested_mean_fold_mse"] == pytest.approx(report.mean_fold_mse)
    assert manifest["analysis"]["outer_cross_validation"]["n_repeats"] == 1
    assert len(manifest["figures"]) == 16
    for entry in manifest["figures"]:
        file = manifest_path.parent / entry["filename"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == entry["sha256"]
    tutorial_axis = figures["search_domain.svg"].axes[0]
    tutorial_image = tutorial_axis.images[0]
    np.testing.assert_array_equal(tutorial_image.get_array(), surface)
    np.testing.assert_array_equal(tutorial_axis.get_xticks(), components)
    np.testing.assert_array_equal(tutorial_axis.get_yticks(), ranks)
    assert tutorial_image.get_extent() == image.get_extent()
    assert tutorial_image.get_clim() == image.get_clim()
    np.testing.assert_array_equal(tutorial_image.get_cmap().get_bad(), image.get_cmap().get_bad())
    assert tutorial_axis.get_xlabel() == surface_axis.get_xlabel()
    assert tutorial_axis.get_ylabel() == surface_axis.get_ylabel()

    prediction_axis = figures["observed_vs_predicted.pdf"].axes[0]
    assert prediction_axis.get_ylabel() == "Nested CV-predicted response (standardized)"
    assert figures["residuals_vs_predicted.svg"].axes[0].get_xlabel() == (
        "Nested CV-predicted response (standardized)"
    )
    assert prediction_axis.get_xlim() == prediction_axis.get_ylim()
    assert prediction_axis.get_aspect() == 1.0
    assert figures["observed_vs_predicted.svg"].axes[0].get_ylabel() == prediction_axis.get_ylabel()
    r2_axis = figures["oof_response_r2.pdf"].axes[0]
    assert r2_axis.get_ylim()[0] <= 0.0
    assert r2_axis.get_ylim()[1] == 1.0
    assert r2_axis.get_ylabel() == r"Response-wise Nested CV $R^2$"
