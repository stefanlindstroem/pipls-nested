from __future__ import annotations

import pickle
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pipls.component_path import Selection
from pipls.decomposition import PiPLSDecomposition
from pipls.validation import FoldResult, OOFReport


def _selection() -> Selection:
    return Selection(
        n_components=2,
        predictor_rank=3,
        predictor_rank_policy="cv",
        mean_test_score=-0.4,
        mean_cv_mse=0.4,
        std_cv_mse=0.1,
        n_splits=5,
    )


def test_selection_is_frozen_and_pickleable() -> None:
    result = _selection()

    assert result.rule is None
    assert result.reference_minimum is None
    assert result.relative_tolerance is None
    assert result.absolute_tolerance is None
    assert result.predictor_rank_evidence is None
    assert result.cv_mse_threshold is None
    with pytest.raises(FrozenInstanceError):
        result.n_components = 1  # type: ignore[misc]

    restored = pickle.loads(pickle.dumps(result))
    assert restored == result


def test_selection_records_tolerance_provenance() -> None:
    minimum = Selection(
        n_components=3,
        predictor_rank=5,
        predictor_rank_policy="cv",
        mean_test_score=-0.40,
        mean_cv_mse=0.40,
        std_cv_mse=0.08,
        n_splits=5,
    )
    selection = Selection(
        n_components=2,
        predictor_rank=4,
        predictor_rank_policy="cv",
        mean_test_score=-0.43,
        mean_cv_mse=0.43,
        std_cv_mse=0.10,
        n_splits=5,
        rule="minimum_cv_mse",
        reference_minimum=minimum,
        relative_tolerance=0.10,
        absolute_tolerance=np.inf,
    )

    assert selection.rule == "minimum_cv_mse"
    assert selection.reference_minimum is minimum
    assert selection.relative_tolerance == pytest.approx(0.10)
    assert np.isposinf(selection.absolute_tolerance)
    assert selection.cv_mse_threshold == pytest.approx(0.44)

    restored = pickle.loads(pickle.dumps(selection))
    assert restored == selection
    assert restored.reference_minimum == minimum
    assert restored.cv_mse_threshold == selection.cv_mse_threshold


def test_decomposition_makes_defensive_read_only_copies_and_preserves_pickle() -> None:
    predictor_directions = np.eye(3, 2, dtype=np.float32)
    dilation = np.array([2.0, 1.0], dtype=np.float32)
    response_directions = np.eye(2, dtype=np.float32)
    decomposition = PiPLSDecomposition(
        predictor_directions=predictor_directions,
        dilation=dilation,
        response_directions=response_directions,
        predictor_numerical_rank=3,
        rank_tolerance=1e-12,
    )
    predictor_directions[0, 0] = 9.0
    dilation[0] = 9.0
    response_directions[0, 0] = 9.0

    assert decomposition.predictor_directions.dtype == np.dtype(np.float64)
    assert decomposition.dilation.dtype == np.dtype(np.float64)
    assert decomposition.response_directions.dtype == np.dtype(np.float64)
    assert decomposition.predictor_directions[0, 0] == 1.0
    assert decomposition.dilation[0] == 2.0
    assert decomposition.response_directions[0, 0] == 1.0
    assert all(
        not array.flags.writeable
        for array in (
            decomposition.predictor_directions,
            decomposition.dilation,
            decomposition.response_directions,
            decomposition.standardized_regression_map,
        )
    )

    restored = pickle.loads(pickle.dumps(decomposition))
    assert isinstance(restored, PiPLSDecomposition)
    assert not restored.predictor_directions.flags.writeable
    np.testing.assert_array_equal(restored.dilation, decomposition.dilation)


def test_oof_report_freezes_arrays_and_preserves_pickle() -> None:
    fold = FoldResult(
        train_indices=np.array([1]), validation_indices=np.array([0, 2]),
        predictions=np.array([[1.0, 2.0], [3.0, 4.0]]), response_scale=np.ones(2),
        n_components=1, predictor_rank=1, rank_policy_description=None, mse=0.25, r2=0.25,
    )
    report = OOFReport(
        fold_results=(fold, fold),
        oof_predictions=np.array([[1.0, 2.0], [np.nan, np.nan], [3.0, 4.0]]),
        oof_prediction_counts=np.array([2, 0, 2], dtype=np.int64),
        pooled_oof_r2=0.25,
    )

    assert type(report.has_complete_oof_coverage) is bool
    assert not report.oof_predictions.flags.writeable
    assert not report.oof_prediction_counts.flags.writeable
    assert not report.has_complete_oof_coverage

    restored = pickle.loads(pickle.dumps(report))
    assert isinstance(restored, OOFReport)
    assert len(restored.fold_results) == 2
    assert not restored.oof_predictions.flags.writeable
    assert not restored.oof_prediction_counts.flags.writeable
    np.testing.assert_array_equal(
        restored.oof_prediction_counts,
        report.oof_prediction_counts,
    )


@pytest.mark.parametrize("multivariate", [False, True])
def test_oof_average_recovers_overflow_without_changing_other_entries(multivariate: bool) -> None:
    values = np.array([1e308, -1e308, np.nextafter(0.0, 1.0)])
    if multivariate:
        values = np.column_stack((values, -values))
    fold = FoldResult(
        train_indices=np.array([3]), validation_indices=np.array([0, 1, 2]),
        predictions=values, response_scale=np.ones(2 if multivariate else 1),
        n_components=1, predictor_rank=1, rank_policy_description=None, mse=0.25, r2=0.25,
    )
    expected = np.full((4, 2) if multivariate else (4,), np.nan)
    expected[:3] = values
    with np.errstate(over="raise", invalid="raise"):
        report = OOFReport((fold, fold), expected, np.array([2, 2, 2, 0]))
        np.testing.assert_array_equal(report.oof_predictions, expected)
        with pytest.raises(ValueError, match="OOF aggregates"):
            invalid = expected.copy()
            invalid[0] = np.inf
            OOFReport((fold, fold), invalid, np.array([2, 2, 2, 0]))


@pytest.mark.parametrize("second_loss", [5e307, 1e308])
def test_oof_summary_rejects_nonfinite_statistics(second_loss: float) -> None:
    folds = tuple(
        FoldResult(
            train_indices=np.array(train), validation_indices=np.array(test),
            predictions=np.zeros(2), response_scale=np.ones(1),
            n_components=1, predictor_rank=1, rank_policy_description=None, mse=loss, r2=-loss,
        )
        for train, test, loss in [([2, 3], [0, 1], 1e308), ([0, 1], [2, 3], second_loss)]
    )
    report = OOFReport(folds, np.zeros(4), np.ones(4, dtype=int), repetition_ids=(0, 0))
    rejected = ["std_fold_mse", "std_fold_r2", "weighted_fold_mse", "repetition_mse"]
    if second_loss == 1e308:
        rejected += ["mean_fold_mse", "mean_fold_r2", "repetition_r2"]
    else:
        assert report.mean_fold_mse == pytest.approx(7.5e307)
        assert report.mean_fold_r2 == pytest.approx(-7.5e307)
        assert report.repetition_r2 == pytest.approx((-7.5e307,))
    for name in rejected:
        with pytest.raises(ValueError, match="Fold summary"):
            getattr(report, name)
