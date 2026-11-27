"""Shared internal index, storage and numerical contracts (N23)."""

from decimal import Decimal

import numpy as np
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipls import PiPLSRegression
from pipls._result_validation import (
    _as_index_array,
    _encode_group_labels,
    _normalize_cv_indices,
    _validate_partition_separation,
)
from pipls._sklearn_compat import _terminal_pipeline_estimator
from pipls.inspection import _safe_column_mean as _inspection_mean
from pipls.metrics import _safe_column_mean as _scoring_mean


@pytest.mark.parametrize("n_samples", [None, 5])
def test_observation_indices_are_defensive_and_read_only(n_samples):
    raw = np.array([3, 0, 2], dtype=np.int64)
    result = _as_index_array(raw, name="indices", n_samples=n_samples)
    raw[:] = 1
    np.testing.assert_array_equal(result, [3, 0, 2])
    assert result.dtype == np.dtype(np.intp)
    assert not result.flags.writeable


@pytest.mark.parametrize(
    ("indices", "n_samples", "message"),
    [
        ([], None, "empty"),
        ([True, False], None, "integer"),
        ([1.0, 2.0], 3, "integer"),
        ([[1, 2]], 3, "one-dimensional"),
        ([0, 0], None, "duplicate"),
        ([-1, 0], None, "nonnegative"),
        ([0, 3], 3, "outside"),
        (np.array([np.iinfo(np.uint64).max], dtype=np.uint64), None, "representable"),
    ],
)
def test_invalid_observation_indices(indices, n_samples, message):
    with pytest.raises(ValueError, match=message):
        _as_index_array(indices, name="indices", n_samples=n_samples)


def test_group_and_observation_separation_are_independent():
    groups = _encode_group_labels(["a", "a", "b"], n_samples=3)
    with pytest.raises(ValueError, match="indices overlap in split 0"):
        _validate_partition_separation(np.array([0]), np.array([0]), context=" in split 0")
    with pytest.raises(ValueError, match="groups overlap"):
        _validate_partition_separation(np.array([0]), np.array([1]), groups=groups)
    _validate_partition_separation(np.array([0]), np.array([2]), groups=groups)
    with pytest.raises(ValueError, match="one label per sample"):
        _encode_group_labels([[0], [1], [2]], n_samples=3)


def test_pipeline_resolution_does_not_fit_or_clone():
    model = PiPLSRegression(n_components=1, predictor_rank=1)
    pipeline = make_pipeline(StandardScaler(), make_pipeline(StandardScaler(), model))
    assert _terminal_pipeline_estimator(model) is model
    assert _terminal_pipeline_estimator(pipeline) is model
    assert not hasattr(model, "predictor_rank_")


def test_column_means_retain_normal_and_overflow_policies():
    values = np.array([[1e308, 0.0, 1.0], [1e308, 0.0, 3.0]])
    expected = np.array([1e308, 0.0, 2.0])
    np.testing.assert_array_equal(_scoring_mean(values), expected)
    np.testing.assert_array_equal(_inspection_mean(values, name="mean"), expected)
    # For ordinary columns scoring retains the direct arithmetic mean.
    ordinary = np.array([[0.1, -4.0], [0.2, 0.0], [0.3, 2.0]])
    np.testing.assert_array_equal(_scoring_mean(ordinary), ordinary.mean(axis=0))


@pytest.mark.parametrize("mask", [[True, False, True], np.array([True, False, True])])
def test_cv_mask_normalization(mask):
    result = _normalize_cv_indices(mask, name="test", n_samples=3)
    np.testing.assert_array_equal(result, [0, 2])
    assert result.dtype == np.dtype(np.intp)
    assert not result.flags.writeable


@pytest.mark.parametrize("mask", [[True], [[True, False, True]], [False] * 3])
def test_invalid_cv_masks(mask):
    with pytest.raises(ValueError, match="mask|empty"):
        _normalize_cv_indices(mask, name="test", n_samples=3)


@pytest.mark.parametrize(
    "missing",
    [None, np.nan, np.inf, -np.inf, np.datetime64("NaT"), Decimal("Infinity"), Decimal("sNaN")],
)
def test_invalid_group_labels(missing):
    with pytest.raises(ValueError, match="nonmissing"):
        _encode_group_labels(["a", missing, "b"], n_samples=3)


def test_group_labels_preserve_mixed_scalar_identities():
    groups = _encode_group_labels([1, "1", 1], n_samples=3)
    _validate_partition_separation(np.array([0]), np.array([1]), groups=groups)
    with pytest.raises(ValueError, match="groups overlap"):
        _validate_partition_separation(np.array([0]), np.array([2]), groups=groups)


def test_pandas_group_labels():
    import pandas as pd

    groups = _encode_group_labels(pd.Categorical(["a", "b", "a"]), n_samples=3)
    np.testing.assert_array_equal(groups, [0, 1, 0])
    for labels in (pd.Categorical(["a", None, "b"]), pd.array([1, pd.NA, 2], dtype="Int64")):
        with pytest.raises(ValueError, match="nonmissing"):
            _encode_group_labels(labels, n_samples=3)


def test_masked_group_labels_rejected():
    with pytest.raises(ValueError, match="nonmissing"):
        _encode_group_labels(np.ma.array([1, 2, 3], mask=[False, True, False]), n_samples=3)
