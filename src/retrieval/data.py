"""Pure-tone generators."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

PATCH = 32
N_PHASE = 16


def resample(signal: np.ndarray, length: int) -> np.ndarray:
    """Linearly resample one signal on the unit interval."""
    return np.interp(
        np.linspace(0.0, 1.0, length),
        np.linspace(0.0, 1.0, len(signal)),
        signal,
    )


def standardize_rows(x: np.ndarray, context: int | None = None) -> np.ndarray:
    """Center and scale rows using either the full row or its context prefix."""
    x = np.asarray(x)
    reference = x if context is None else x[:, :context]
    mean = reference.mean(axis=1, keepdims=True)
    scale = np.maximum(reference.std(axis=1, keepdims=True), 1e-8)
    return (x - mean) / scale


def phase_grid(n_phase: int = N_PHASE) -> np.ndarray:
    """Uniform phases on ``[0, 2*pi)``."""
    if n_phase <= 0:
        raise ValueError("n_phase must be positive")
    return 2 * np.pi * np.arange(n_phase) / n_phase


def band_grid(step: float = 0.25, hi: float = 15.0) -> np.ndarray:
    """Canonical probe grid: ``step, 2*step, ..., hi`` (60 bands by default)."""
    return np.round(np.arange(step, hi + 1e-9, step), 2)


def multitone_contexts(
    bands: Sequence[float],
    phases: np.ndarray,
    context: int = 512,
    horizon: int = PATCH,
    amplitudes: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Contexts and targets that are sums of tones sharing one time axis.

    ``bands`` has one entry per component (cycles per ``PATCH`` samples);
    ``phases`` is ``(n_phase,)`` for a single component or
    ``(n_phase, n_components)``. Component amplitudes default to ``sqrt(2)``.
    """
    freqs = np.atleast_1d(np.asarray(bands, dtype=float))
    phases = np.asarray(phases, dtype=float)
    if phases.ndim == 1:
        phases = phases[:, None]
    if phases.shape[1] != freqs.size:
        raise ValueError("phases must have one column per component")
    amps = (
        np.full(freqs.size, np.sqrt(2.0))
        if amplitudes is None
        else np.asarray(amplitudes, dtype=float)
    )
    if amps.shape != freqs.shape:
        raise ValueError("amplitudes must match bands")
    u = np.arange(context + horizon)
    signal = np.zeros((len(phases), u.size))
    for c in range(freqs.size):
        signal += amps[c] * np.cos(
            2 * np.pi * freqs[c] * u[None, :] / PATCH + phases[:, c : c + 1]
        )
    return signal[:, :context].astype(np.float32), signal[:, context:].astype(
        np.float32
    )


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
