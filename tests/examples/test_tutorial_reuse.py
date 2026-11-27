"""Tutorial renderers consume the canonical numbered examples and their evidence."""

from __future__ import annotations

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
        assert namespace["diagnostics"].prediction_kind == "fitted"
    else:
        selection = namespace["selection"]
        assert model.n_components_ == selection.n_components
        assert model.predictor_rank_ == selection.predictor_rank
        assert model.predict(namespace["X_test"]).shape == namespace["Y_test"].shape
        assert namespace["diagnostics"].prediction_kind == "external"
