"""Band projection and complex gain diagnostics."""

from __future__ import annotations

import numpy as np

from retrieval.data import PATCH


def band_basis(n: int, b: float, k: int = PATCH) -> np.ndarray:
    """Cosine/sine basis for band ``b`` over ``n`` samples."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k <= 0:
        raise ValueError("k must be positive")
    if not np.isfinite(b):
        raise ValueError("b must be finite")
    t = np.arange(n)
    return np.column_stack(
        [np.cos(2 * np.pi * b * t / k), np.sin(2 * np.pi * b * t / k)]
    )


def project(x: np.ndarray, b: float, k: int = PATCH) -> complex:
    r"""Least-squares complex coefficient of ``x`` at band ``b``.

    The fit is exact for a tone at ``b`` and is the correct least-squares
    projection for fractional bands.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be 1-D")
    coef = np.linalg.lstsq(band_basis(x.size, b, k), x, rcond=None)[0]
    return complex(coef[0], -coef[1])


def khat(y_hat: np.ndarray, y: np.ndarray, b: float, k: int = PATCH) -> complex:
    r"""``khat = z(y_hat) / z(y)`` -- phase-aligned complex amplitude ratio."""
    y_hat = np.asarray(y_hat, dtype=float)
    y = np.asarray(y, dtype=float)
    if y_hat.shape != y.shape or y.ndim != 1:
        raise ValueError("y_hat and y must be 1-D with the same shape")
    zy = project(y, b, k)
    if abs(zy) < 1e-15:
        raise ValueError("zero target coefficient; khat is undefined")
    return project(y_hat, b, k) / zy
