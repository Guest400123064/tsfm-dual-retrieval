"""Local linear readout geometry."""

from __future__ import annotations

import numpy as np


def split_readout(
    jacobian: np.ndarray, vector: np.ndarray
) -> dict[str, np.ndarray | int]:
    """Split a vector into locally output-visible and output-null components."""
    matrix = np.asarray(jacobian, dtype=np.float64)
    direction = np.asarray(vector, dtype=np.float64).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[1] != direction.size:
        raise ValueError("jacobian must be (outputs, dimensions) matching vector")
    _, singular, basis = np.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * np.finfo(matrix.dtype).eps * singular[0]
    visible_basis = basis[singular > tolerance]
    visible = visible_basis.T @ (visible_basis @ direction)
    return {
        "visible": visible,
        "null": direction - visible,
        "singular_values": singular,
        "rank": int(visible_basis.shape[0]),
    }
