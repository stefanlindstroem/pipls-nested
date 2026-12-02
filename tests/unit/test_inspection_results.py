from __future__ import annotations

import pickle

import numpy as np

from pipls.inspection import (
    BiplotCoordinates,
    ObservationDiagnostics,
)


def test_inspection_records_copy_arrays_and_preserve_pickle_immutability() -> None:
    sample_coordinates = np.eye(2, dtype=np.float32)
    coordinates = BiplotCoordinates(
        sample_coordinates=sample_coordinates,
        predictor_coordinates=np.eye(2, dtype=np.float32),
        component_indices=np.array([0, 1], dtype=np.int64),
        scaling_factors=np.ones(2, dtype=np.float32),
    )
    observations = ObservationDiagnostics(
        score_distance=np.array([1.0, 2.0], dtype=np.float32),
        x_reconstruction_residual=np.array([0.1, 0.2], dtype=np.float32),
    )

    sample_coordinates[0, 0] = 9.0
    assert coordinates.sample_coordinates[0, 0] == 1.0
    for record in (coordinates, observations):
        restored = pickle.loads(pickle.dumps(record))
        for value in vars(restored).values():
            if isinstance(value, np.ndarray):
                assert value.dtype in (np.dtype(np.float64), np.dtype(np.intp))
                assert not value.flags.writeable
