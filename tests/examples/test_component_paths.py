from __future__ import annotations

import importlib.util
import pickle
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_example_module(relative_path: str, module_name: str) -> ModuleType:
    path = _repository_root() / "examples" / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load example module from {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PLS_PATH = _load_example_module("_support/pls_component_path.py", "pls_component_path_example")


def test_standard_pls_path_accepts_arrays_and_shared_splits() -> None:
    rng = np.random.default_rng(1729)
    X = pd.DataFrame(rng.normal(size=(30, 6)))
    Y = pd.DataFrame(rng.normal(size=(30, 3)))

    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    first = PLS_PATH.evaluate_pls_component_path(
        X, Y, max_n_components=3, cv=cv
    )
    arrays = PLS_PATH.evaluate_pls_component_path(
        X.to_numpy(), Y.to_numpy(), max_n_components=3, cv=list(cv.split(X, Y))
    )

    np.testing.assert_array_equal(first.n_components, arrays.n_components)
    np.testing.assert_allclose(first.mean_cv_mse, arrays.mean_cv_mse)
    np.testing.assert_allclose(first.std_cv_mse, arrays.std_cv_mse)
    assert first.n_components.tolist() == [1, 2, 3]
    assert first.algorithm == "NIPALS"
    assert first.n_splits == 5
    assert first.n_components.dtype == np.dtype(np.intp)
    assert first.mean_cv_mse.dtype == np.dtype(np.float64)
    assert first.std_cv_mse.dtype == np.dtype(np.float64)
    assert np.isfinite(first.mean_cv_mse).all()
    assert (first.std_cv_mse >= 0.0).all()
    assert not first.n_components.flags.writeable
    assert not first.mean_cv_mse.flags.writeable
    assert not first.std_cv_mse.flags.writeable


def test_standard_pls_path_defensively_copies_and_pickles() -> None:
    components = np.array([1, 2, 3])
    means = np.array([0.9, 0.6, 0.55])
    fold_sd = np.array([0.12, 0.09, 0.08])
    path = PLS_PATH.PLSComponentPath(
        n_components=components,
        mean_cv_mse=means,
        std_cv_mse=fold_sd,
        algorithm="NIPALS",
        n_splits=5,
    )

    components[0] = 7
    means[0] = 7.0
    fold_sd[0] = 7.0
    assert path.n_components.tolist() == [1, 2, 3]
    assert path.mean_cv_mse.tolist() == [0.9, 0.6, 0.55]
    assert path.std_cv_mse.tolist() == [0.12, 0.09, 0.08]

    restored = pickle.loads(pickle.dumps(path))
    np.testing.assert_array_equal(restored.n_components, path.n_components)
    np.testing.assert_allclose(restored.mean_cv_mse, path.mean_cv_mse)
    np.testing.assert_allclose(restored.std_cv_mse, path.std_cv_mse)
    assert not restored.n_components.flags.writeable
    assert not restored.mean_cv_mse.flags.writeable
    assert not restored.std_cv_mse.flags.writeable


def test_nested_pls_path_matches_separate_pls_fits() -> None:
    rng = np.random.default_rng(2718)
    X = pd.DataFrame(rng.normal(size=(30, 6)))
    Y = pd.DataFrame(rng.normal(size=(30, 3)))
    splitter = KFold(n_splits=5, shuffle=True, random_state=0)
    path = PLS_PATH.evaluate_pls_component_path(
        X, Y, max_n_components=3, cv=splitter
    )

    for n_components in range(1, 4):
        split_mse: list[float] = []
        for train, validation in splitter.split(X):
            model = PLSRegression(n_components=n_components, scale=True)
            model.fit(X.iloc[train], Y.iloc[train])
            prediction = model.predict(X.iloc[validation])
            response_scale = Y.iloc[train].std(axis=0, ddof=1).to_numpy()
            residual = Y.iloc[validation].to_numpy() - prediction
            split_mse.append(float(np.mean((residual / response_scale) ** 2)))

        index = n_components - 1
        assert path.mean_cv_mse[index] == pytest.approx(np.mean(split_mse))
        assert path.std_cv_mse[index] == pytest.approx(np.std(split_mse))
