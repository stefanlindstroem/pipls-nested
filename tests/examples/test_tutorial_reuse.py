"""Tutorial renderers consume the canonical numbered examples and their evidence."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize(
    ("tutorial", "example_name", "function_name", "expected_figures"),
    [
        ("quick_start", "01_pulp_quick_start.py", "render_quick_start_tutorial_assets", 1),
        ("synthetic", "02_synthetic_path_selection.py", "render_synthetic_tutorial_assets", 3),
    ],
)
def test_tutorial_uses_numbered_example(
    tutorial, example_name, function_name, expected_figures, tmp_path, monkeypatch,
):
    root = Path(__file__).resolve().parents[2]
    renderer = runpy.run_path(str(root / "tools" / f"render_{tutorial}_tutorial.py"))
    original = runpy.run_path
    executions = []

    def record_execution(path, **kwargs):
        namespace = original(path, **kwargs)
        executions.append((Path(path), namespace))
        return namespace

    monkeypatch.setattr(runpy, "run_path", record_execution)
    output_dir = tmp_path / tutorial
    output_dir.mkdir()
    unrelated = output_dir / "notes.txt"
    unrelated.touch()
    manifest_path = renderer[function_name](output_dir)
    assert unrelated.is_file()
    assert len(executions) == 1
    path, namespace = executions[0]
    assert path == root / "examples" / example_name
    assert manifest_path.is_file()
    assert len(list(manifest_path.parent.glob("*.svg"))) == expected_figures
    model = namespace["model"]
    if tutorial == "quick_start":
        assert model.n_components_ > 0
        diagnostics = namespace["diagnostics"]
        assert diagnostics.prediction_kind == "fitted"
        response_names = namespace["data"].target_names
        axis = namespace["figure"].axes[0]
        assert [text.get_text() for text in axis.get_legend().get_texts()] == list(response_names)
        plotted = {artist.get_label(): artist.get_offsets() for artist in axis.collections}
        for response, name in enumerate(response_names):
            np.testing.assert_allclose(
                plotted[name],
                np.column_stack(
                    (diagnostics.observed_standardized[:, response],
                     diagnostics.estimated_standardized[:, response])
                ),
            )
    else:
        selection = namespace["selection"]
        assert model.n_components_ == selection.n_components
        assert model.predictor_rank_ == selection.predictor_rank
        assert model.predict(namespace["X_test"]).shape == namespace["Y_test"].shape
        diagnostics = namespace["diagnostics"]
        assert diagnostics.prediction_kind == "external"
        figures = namespace["figures"]
        for name, evidence, coordinate in (
            ("component_path", namespace["path"], "n_components"),
            ("predictor_rank_profile", namespace["rank_profile"], "predictor_rank"),
        ):
            line = figures[name].axes[0].containers[0].lines[0]
            np.testing.assert_array_equal(line.get_xdata(), getattr(evidence, coordinate))
            np.testing.assert_allclose(line.get_ydata(), evidence.mean_cv_mse)
        axis = figures["observed_vs_predicted"].axes[0]
        for response, artist in enumerate(axis.collections):
            np.testing.assert_allclose(
                artist.get_offsets(),
                np.column_stack(
                    (diagnostics.observed_standardized[:, response],
                     diagnostics.estimated_standardized[:, response])
                ),
            )
