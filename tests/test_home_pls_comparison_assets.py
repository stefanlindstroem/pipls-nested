from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from matplotlib.figure import Figure

FIGURE_FILENAMES = {
    "pulp": "pulp_component_parsimony.svg",
    "tobacco": "tobacco_component_parsimony.svg",
}


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_renderer(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    repository = _repository_root()
    monkeypatch.syspath_prepend(str(repository / "examples"))
    path = repository / "tools" / "render_home_pls_comparison.py"
    spec = importlib.util.spec_from_file_location("home_pls_comparison_renderer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load renderer module from {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fake_evaluation(case: str) -> SimpleNamespace:
    components = np.arange(1, 4, dtype=np.intp)
    if case == "pulp":
        pipls_mean = np.array([0.52, 0.31, 0.23])
        pls_mean = np.array([0.71, 0.49, 0.39])
        ranks = np.array([9, 9, 9], dtype=np.intp)
        search_method = "exhaustive"
        search_is_exhaustive = True
        max_rank = 14
        n_jobs = None
    else:
        pipls_mean = np.array([0.68, 0.49, 0.34])
        pls_mean = np.array([0.76, 0.67, 0.58])
        ranks = np.array([35, 35, 35], dtype=np.intp)
        search_method = "adaptive"
        search_is_exhaustive = False
        max_rank = 346
        n_jobs = 4

    pipls_path = SimpleNamespace(
        n_components=components,
        predictor_rank=ranks,
        mean_cv_mse=pipls_mean,
        std_cv_mse=np.array([0.08, 0.06, 0.05]),
    )
    pls_path = SimpleNamespace(
        n_components=components,
        mean_cv_mse=pls_mean,
        std_cv_mse=np.array([0.07, 0.06, 0.05]),
        algorithm="NIPALS",
        n_splits=5,
    )
    estimator = SimpleNamespace(
        response_subspace="cross_covariance",
    )
    search = SimpleNamespace(
        estimator=estimator,
        rank_selection_=SimpleNamespace(search_method=search_method),
        search_is_exhaustive_=search_is_exhaustive,
        max_predictor_rank_=max_rank,
        n_jobs=n_jobs,
        n_splits_=5,
        component_path_=pipls_path,
    )
    return SimpleNamespace(
        cv_splits=[object() for _ in range(5)],
        pipls_searches={"cross_covariance": search},
        pls_path=pls_path,
    )


def test_home_renderer_writes_simplified_matched_protocol_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_renderer(monkeypatch)
    calls: list[tuple[str, str, int | None, bool]] = []

    def _fake_evaluate(X, Y, *, searches) -> SimpleNamespace:
        assert list(searches) == ["cross_covariance"]
        search = searches["cross_covariance"]
        calls.append((
            search.estimator.response_subspace,
            search.rank_selection.search_method,
            search.n_jobs,
            search.refit,
        ))
        case = "pulp" if search.rank_selection.search_method == "exhaustive" else "tobacco"
        return _fake_evaluation(case)

    monkeypatch.setattr(module, "evaluate_pls_family_paths", _fake_evaluate)
    figures = {}
    original_savefig = Figure.savefig

    def capture_figure(self, filename, *args, **kwargs):
        figures[Path(filename).name] = self
        return original_savefig(self, filename, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_figure)
    output_dir = tmp_path / "home"
    output_dir.mkdir()
    unrelated = output_dir / "notes.txt"
    unrelated.touch()
    manifest_path = module.render_home_pls_comparison_assets(output_dir)
    assert unrelated.is_file()
    assert manifest_path.is_file()
    assert calls == [
        ("cross_covariance", "exhaustive", None, False),
        ("cross_covariance", "adaptive", 4, False),
    ]
    for case, filename in FIGURE_FILENAMES.items():
        assert (output_dir / filename).is_file()
        axis = figures[filename].axes[0]
        assert axis.get_ylim() == (0.0, 1.0)
        assert axis.get_xlabel() == "Number of components"
        assert axis.get_ylabel() == "Standardized CV-MSE (±1 SD)"
        expected = _fake_evaluation(case)
        lines = [container.lines[0] for container in axis.containers]
        pipls_path = expected.pipls_searches["cross_covariance"].component_path_
        np.testing.assert_array_equal(lines[0].get_ydata(), pipls_path.mean_cv_mse)
        np.testing.assert_array_equal(lines[1].get_ydata(), expected.pls_path.mean_cv_mse)
