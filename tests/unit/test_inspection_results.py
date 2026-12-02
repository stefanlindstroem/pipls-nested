from __future__ import annotations

import pickle

import numpy as np

from pipls.inspection import (
    BiplotCoordinates,
    LatentStructure,
    ObservationDiagnostics,
    PiPLSDisplayFactors,
)


def test_inspection_records_copy_arrays_and_preserve_pickle_immutability() -> None:
    x_scores = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    x_loadings = np.eye(2, dtype=np.float32)
    y_loadings = np.eye(2, dtype=np.float32)
    coefficients = np.eye(2, dtype=np.float32)
    structure = LatentStructure(x_scores, x_loadings, y_loadings, coefficients)
    x_scores[0, 0] = 9.0

    coordinates = BiplotCoordinates(
        sample_coordinates=np.eye(2, dtype=np.float32),
        predictor_coordinates=np.eye(2, dtype=np.float32),
        component_indices=np.array([0, 1], dtype=np.int64),
        scaling_factors=np.ones(2, dtype=np.float32),
    )
    observations = ObservationDiagnostics(
        score_distance=np.array([1.0, 2.0], dtype=np.float32),
        x_reconstruction_residual=np.array([0.1, 0.2], dtype=np.float32),
    )
    factors = PiPLSDisplayFactors(
        predictor_directions=np.eye(2, dtype=np.float32),
        dilation=np.array([2.0, 1.0], dtype=np.float32),
        response_directions=np.eye(2, dtype=np.float32),
    )

    assert structure.x_scores[0, 0] == 1.0
    for record in (structure, coordinates, observations, factors):
        restored = pickle.loads(pickle.dumps(record))
        for value in vars(restored).values():
            if isinstance(value, np.ndarray):
                assert value.dtype in (np.dtype(np.float64), np.dtype(np.intp))
                assert not value.flags.writeable


def test_display_factors_derive_weighted_response_directions() -> None:
    factors = PiPLSDisplayFactors(
        predictor_directions=np.eye(2, dtype=np.float32),
        dilation=np.array([2.0, 1.0], dtype=np.float32),
        response_directions=np.eye(2, dtype=np.float32),
    )

    weighted = factors.weighted_response_directions
    np.testing.assert_array_equal(weighted, np.diag([2.0, 1.0]))
    assert not weighted.flags.writeable
    assert "weighted_response_directions" not in vars(factors)
