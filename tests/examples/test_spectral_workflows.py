"""Exercise the maintained spectral workflows on small, deterministic inputs."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.figure import Figure

from pipls import PiPLSSearchCV
from pipls.selection import FixedComponents
from pipls.validation import OOFReport


@pytest.mark.parametrize(
    ('dataset', 'filename', 'fixed_components'),
    [
        ('sugarcane', '05_sugarcane_real_data.py', None),
        ('sugarcane', '05_sugarcane_real_data.py', 1),
        ('tobacco', '06_tobacco_real_data.py', None),
    ],
)
def test_spectral_non_nested_workflow(
    dataset, filename, fixed_components, monkeypatch, tmp_path, capsys,
):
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
    spectral_axis = np.arange(8)
    if dataset == "tobacco":
        spectral_axis = spectral_axis[::-1]
        monkeypatch.setattr(module, 'RESPONSES_PER_PAGE', 2)
    data = SimpleNamespace(
        X=X, Y=Y, feature_names=spectral_axis, target_names=['a', 'b', 'c'],
    )
    monkeypatch.setattr(module, f'load_{dataset}', lambda: data)
    monkeypatch.setattr(module, 'ANALYSIS_DIR', tmp_path)
    # Keep the smoke test serial; also exercise a prescribed one-component fit.
    def make_search(**kwargs):
        kwargs['n_jobs'] = 1
        if fixed_components is not None:
            kwargs['component_selection'] = FixedComponents(fixed_components)
        return PiPLSSearchCV(**kwargs)

    monkeypatch.setattr(module, 'PiPLSSearchCV', make_search)
    reports = []
    original_report = OOFReport.from_cv_results

    def record_report(*args, **kwargs):
        report = original_report(*args, **kwargs)
        reports.append(report)
        return report

    monkeypatch.setattr(OOFReport, 'from_cv_results', staticmethod(record_report))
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
    assert len(prediction_axes) == (2 if dataset == "tobacco" else 1)
    for axis in prediction_axes:
        assert axis.get_ylabel() == "CV-predicted response (standardized)"
        assert axis.get_xlim() == axis.get_ylim()
        assert axis.get_aspect() == 1.0
        assert any("selection-conditioned CV" in text.get_text() for text in axis.figure.texts)
    spectral_axes = [
        axis for axis in saved_axes
        if axis.get_xlabel() in {"Wavelength (nm)", "Wavenumber (cm$^{-1}$)"}
    ]
    assert len(spectral_axes) == (4 if dataset == "tobacco" else 3)
    for axis in spectral_axes:
        assert axis.get_xlim() == (spectral_axis[0], spectral_axis[-1])
    if fixed_components == 1:
        score_axis = next(axis for axis in saved_axes if axis.get_xlabel() == "Observation")
        assert score_axis.get_ylabel() == "X score component 1"
        assert np.array_equal(score_axis.collections[0].get_offsets()[:, 0], np.arange(len(X)))
        for ylabel in ("X loading", "Y loading"):
            loading_axis = next(axis for axis in saved_axes if axis.get_ylabel() == ylabel)
            assert loading_axis.get_legend_handles_labels()[1] == ["Component 1"]
    assert [report.validation_kind for report in reports] == ['ordinary']
    assert all(report.has_complete_oof_coverage for report in reports)
    assert all(len(report.fold_results) == 5 for report in reports)
    assert (tmp_path / 'prediction_diagnostics.pdf').is_file()
    assert (tmp_path / 'latent_structure.pdf').is_file()
    assert 'Selection-conditioned CV-MSE:' in capsys.readouterr().out
