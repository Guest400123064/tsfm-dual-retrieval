"""Pure-tone generators."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

PATCH = 32
N_PHASE = 16


def phase_grid(n_phase: int = N_PHASE) -> np.ndarray:
    """Uniform phases on ``[0, 2*pi)``."""
    if n_phase <= 0:
        raise ValueError("n_phase must be positive")
    return 2 * np.pi * np.arange(n_phase) / n_phase


def pure_tone_contexts(
    bands: Sequence[float],
    phases: np.ndarray,
    context: int = 512,
    horizon: int = PATCH,
    amplitude: float = np.sqrt(2.0),
) -> tuple[np.ndarray, np.ndarray]:
    r"""Build pure-tone contexts and the next ``horizon`` samples.

    Each row is a natural continuation of
    ``amplitude * cos(2*pi*b*t/PATCH + phi)`` over ``context + horizon`` samples.
    Rows iterate over bands (outer) then phases (inner).
    """
    if context <= 0 or context % PATCH:
        raise ValueError("context must be a positive multiple of PATCH")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    phases = np.asarray(phases, dtype=float)
    u = np.arange(context + horizon)
    x, y = [], []
    for b in bands:
        full = amplitude * np.cos(2 * np.pi * b * u[None, :] / PATCH + phases[:, None])
        x.append(full[:, :context])
        y.append(full[:, context:])
    return np.concatenate(x).astype(np.float32), np.concatenate(y).astype(np.float32)
