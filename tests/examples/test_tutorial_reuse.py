"""Tutorial renderers consume the canonical numbered examples and their evidence."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("tutorial", "example_name", "function_name", "expected_figures"),
    [
        ("quick_start", "01_pulp_quick_start.py", "render_quick_start_tutorial_assets", 1),
        ("synthetic", "02_synthetic_path_selection.py", "render_synthetic_tutorial_assets", 4),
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
    manifest_path = renderer[function_name](tmp_path / tutorial)
    assert len(executions) == 1
    path, namespace = executions[0]
    assert path == root / "examples" / example_name
    manifest = json.loads(manifest_path.read_text())
    analysis = manifest["analysis"]
    if tutorial == "quick_start":
        assert analysis["selected_n_components"] == namespace["model"].n_components_
        assert analysis["selected_predictor_rank"] == namespace["model"].predictor_rank_
        assert analysis["mean_standardized_rmse"] == namespace["mean_standardized_rmse"]
    else:
        assert analysis["chosen_n_components"] == namespace["selection"].n_components
        assert analysis["chosen_predictor_rank"] == namespace["selection"].predictor_rank
        assert analysis["external_test_r2"] == namespace["model"].score(
            namespace["X_test"], namespace["Y_test"],
        )
    assert analysis["prediction_kind"] == namespace["diagnostics"].prediction_kind
    assert len(manifest["figures"]) == expected_figures
    for entry in manifest["figures"]:
        file = manifest_path.parent / entry["filename"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == entry["sha256"]
