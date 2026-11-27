"""Exercise the maintained spectral workflows on small, deterministic inputs."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.figure import Figure

from pipls import PiPLSSearchCV
from pipls.validation import PiPLSOOFReport


@pytest.mark.parametrize(
    ('dataset', 'filename'),
    [('sugarcane', '05_sugarcane_real_data.py'), ('tobacco', '06_tobacco_real_data.py')],
)
def test_spectral_non_nested_workflow(dataset, filename, monkeypatch, tmp_path, capsys):
    examples = Path(__file__).resolve().parents[2] / 'examples'
    monkeypatch.syspath_prepend(str(examples))
    spec = importlib.util.spec_from_file_location(f'{dataset}_example', examples / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    rng = np.random.default_rng(12)
    X = rng.normal(size=(50, 8))
    Y = X[:, :3] + 0.2 * rng.normal(size=(50, 3))
    data = SimpleNamespace(
        X=X, Y=Y, feature_names=np.arange(8), target_names=['a', 'b', 'c'],
    )
    monkeypatch.setattr(module, f'load_{dataset}', lambda: data)
    monkeypatch.setattr(module, 'ANALYSIS_DIR', tmp_path)
    # Keep the smoke test serial without changing the configured scientific rules.
    monkeypatch.setattr(
        module, 'PiPLSSearchCV', lambda **kwargs: PiPLSSearchCV(**(kwargs | {'n_jobs': 1})),
    )
    reports = []
    original_report = PiPLSOOFReport.from_cv_results

    def record_report(*args, **kwargs):
        report = original_report(*args, **kwargs)
        reports.append(report)
        return report

    monkeypatch.setattr(PiPLSOOFReport, 'from_cv_results', staticmethod(record_report))
    # Inspect saved axes even for the multipage Tobacco PDF.
    saved_axes = []
    original_savefig = Figure.savefig

    def capture_figure(self, *args, **kwargs):
        saved_axes.extend(self.axes)
        return original_savefig(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_figure)
    module.main()
    mse_axes = [axis for axis in saved_axes if "CV-MSE" in axis.get_ylabel()]
    assert len(mse_axes) == (2 if dataset == "tobacco" else 1)
    for axis in mse_axes:
        assert axis.get_ylabel() == "Standardized CV-MSE (±1 SD)"
        lower, upper = axis.get_ylim()
        assert lower == 0.0
        assert upper >= 1.0
    r2_axes = [axis for axis in saved_axes if axis.get_ylabel() == r"Response-wise CV $R^2$"]
    assert r2_axes
    for axis in r2_axes:
        lower, upper = axis.get_ylim()
        assert lower <= 0.0
        assert upper == 1.0
    prediction_axes = [
        axis for axis in saved_axes if axis.get_xlabel() == "Observed response (standardized)"
    ]
    assert prediction_axes
    for axis in prediction_axes:
        assert axis.get_ylabel() == "CV-predicted response (standardized)"
        assert axis.get_xlim() == axis.get_ylim()
        assert axis.get_aspect() == 1.0
    assert [report.validation_kind for report in reports] == ['ordinary']
    assert all(report.has_complete_oof_coverage for report in reports)
    assert all(len(report.fold_results) == 5 for report in reports)
    assert (tmp_path / 'prediction_diagnostics.pdf').is_file()
    assert (tmp_path / 'latent_structure.pdf').is_file()
    assert 'Selection-conditioned CV-MSE:' in capsys.readouterr().out
