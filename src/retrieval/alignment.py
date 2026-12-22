"""Patch de-alignment utilities for Experiment 6.

The wrapper is deliberately fixed-ratio: it never estimates the signal's
period, it only checks whether adjacent patches have collapsed to
near-identical tokens (low continuous IDF) and, if so, resamples the context
by a fixed alpha so integer harmonics land in rotation bands.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np

ALPHA = 30 / 32


def resample(x: np.ndarray, alpha: float) -> np.ndarray:
    """Linear-interpolation resampling of (N, T) rows by factor ``alpha``."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("x must be (N, T)")
    n_out = max(2, round(x.shape[1] * alpha))
    t_in = np.linspace(0.0, 1.0, x.shape[1])
    t_out = np.linspace(0.0, 1.0, n_out)
    return np.stack([np.interp(t_out, t_in, row) for row in x])


def adjacent_cosine(x: np.ndarray, patch: int = 32) -> np.ndarray:
    """Per-row cosine similarity between the last patch and the previous one.

    Adjacency, not max-over-history: a healthy rotation band also repeats its
    patches eventually, and the wrapper should not fire there — it should
    fire when neighboring tokens have collapsed to near-identity (low
    continuous IDF).
    """
    x = np.asarray(x, dtype=float)
    patches = x.reshape(x.shape[0], -1, patch)
    last, prev = patches[:, -1], patches[:, -2]
    num = (last * prev).sum(axis=1)
    return num / (np.linalg.norm(last, axis=1) * np.linalg.norm(prev, axis=1))


def wrapper_forecast(
    forecast_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    alpha: float = ALPHA,
    threshold: float = 0.999,
) -> np.ndarray:
    """De-aligned forecast: resample in, forecast, resample back.

    ``forecast_fn`` maps (N, T) contexts to (N, H) predictions at a fixed
    horizon. Rows whose last patch is near-identical to an earlier patch
    (cosine >= ``threshold``) take the de-aligned route; other rows pass
    through unchanged.
    """
    x = np.asarray(x, dtype=np.float32)
    fired = adjacent_cosine(x) >= threshold
    result = np.empty((len(x), forecast_fn(x[:1]).shape[1]), dtype=np.float32)
    if (~fired).any():
        result[~fired] = forecast_fn(x[~fired])
    if fired.any():
        pred = forecast_fn(resample(x[fired], alpha).astype(np.float32))
        result[fired] = resample(pred, 1 / alpha)[:, : result.shape[1]]
    return result


def warp_beats(
    x: np.ndarray, beats: np.ndarray, length: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Warp every inter-beat segment of a 1-D signal to exactly ``length``.

    Returns the warped signal and the new beat sample indices (the uniform
    grid ``0, length, 2*length, ...``).
    """
    x = np.asarray(x, dtype=float)
    beats = np.asarray(beats, dtype=int)
    beats = beats[(beats >= 0) & (beats < x.size)]
    segments = []
    for start, stop in itertools.pairwise(beats):
        seg = x[start:stop]
        if seg.size < 2:
            continue
        t_in = np.linspace(0.0, 1.0, seg.size)
        t_out = np.linspace(0.0, 1.0, length, endpoint=False)
        segments.append(np.interp(t_out, t_in, seg))
    if not segments:
        raise ValueError("no usable beat segments")
    return np.concatenate(segments), length * np.arange(len(segments) + 1)
