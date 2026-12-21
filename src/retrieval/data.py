"""Pure-tone generators and notched pretraining samplers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

PATCH = 32
N_PHASE = 16

# Experiment 5 notch arms: zero training power inside the interval.
NOTCH7 = (6.75, 7.5)
NOTCH8 = (7.75, 8.5)


def phase_grid(n_phase: int = N_PHASE) -> np.ndarray:
    """Uniform phases on ``[0, 2*pi)``."""
    if n_phase <= 0:
        raise ValueError("n_phase must be positive")
    return 2 * np.pi * np.arange(n_phase) / n_phase


def band_grid(step: float = 0.25, hi: float = 15.0) -> np.ndarray:
    """Canonical probe grid: ``step, 2*step, ..., hi`` (60 bands by default)."""
    return np.round(np.arange(step, hi + 1e-9, step), 2)


def in_notches(b: np.ndarray, notches: Sequence[tuple[float, float]]) -> np.ndarray:
    """Boolean mask of bands falling inside any ``(lo, hi)`` notch."""
    b = np.asarray(b, dtype=float)
    mask = np.zeros(b.shape, dtype=bool)
    for lo, hi in notches:
        mask |= (b >= lo) & (b <= hi)
    return mask


def sample_bands(
    rng: np.random.Generator,
    n: int,
    lo: float = 0.25,
    hi: float = 15.5,
    notches: Sequence[tuple[float, float]] = (),
) -> np.ndarray:
    """Uniform draws from ``[lo, hi]`` with notch intervals rejected."""
    if in_notches(np.asarray([lo, hi]), notches).all():
        raise ValueError("notches cover the whole sampling range")
    out = np.empty(0)
    while out.size < n:
        draw = rng.uniform(lo, hi, max(2 * n, 16))
        out = np.concatenate([out, draw[~in_notches(draw, notches)]])
    return out[:n]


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


def training_batch(
    rng: np.random.Generator,
    n_seq: int,
    context: int = 512,
    horizon: int = PATCH,
    lo: float = 0.25,
    hi: float = 15.5,
    notches: Sequence[tuple[float, float]] = (),
    noise_std: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Random single-tone (context, target) pairs for controlled pretraining.

    Bands are uniform on ``[lo, hi]`` minus the notch intervals, phases
    uniform on ``[0, 2*pi)``; optional iid Gaussian observation noise.
    """
    b = sample_bands(rng, n_seq, lo, hi, notches)
    phases = rng.uniform(0, 2 * np.pi, (n_seq, 1))
    u = np.arange(context + horizon)
    signal = np.sqrt(2.0) * np.cos(2 * np.pi * b[:, None] * u[None, :] / PATCH + phases)
    if noise_std:
        signal = signal + noise_std * rng.standard_normal(signal.shape)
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
