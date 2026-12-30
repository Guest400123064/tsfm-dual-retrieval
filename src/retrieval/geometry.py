"""Descriptive geometry metrics for batched hidden-state trajectories."""

from __future__ import annotations

import numpy as np


def unit(x: np.ndarray) -> np.ndarray:
    """Normalize vectors along the last axis."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def direction_metrics(delta: np.ndarray) -> tuple[np.ndarray, ...]:
    """Measure pairwise alignment, common energy, and mean-offset RMS."""
    directions = unit(delta)
    summed = directions.sum(axis=1)
    batch = delta.shape[1]
    pairwise = (np.sum(summed**2, axis=-1) - batch) / (batch * (batch - 1))
    common = delta.mean(axis=1)
    energy = np.sum(common**2, axis=-1) / np.maximum(
        np.mean(np.sum(delta**2, axis=-1), axis=1), 1e-30
    )
    return pairwise, energy, np.sqrt(np.mean(common**2, axis=-1))


def pooled_direction_offsets(offset: np.ndarray) -> dict[str, np.ndarray]:
    """Pool a ``(time, dim)`` offset with and without its position magnitudes."""
    pooled = offset.mean(axis=0)
    pooled_rms = np.sqrt(np.mean(pooled**2))
    position_rms = np.sqrt(np.mean(offset**2, axis=-1))
    return {
        "global_vector": np.broadcast_to(pooled, offset.shape).copy(),
        "global_direction_position_rms": (
            pooled / np.maximum(pooled_rms, 1e-30) * position_rms[:, None]
        ),
    }


def cross_position_metrics(offset: np.ndarray) -> dict[str, np.ndarray]:
    """Measure direction alignment and magnitude across ``(..., time, dim)``."""
    directions = unit(offset)
    cosine = np.einsum("...id,...jd->...ij", directions, directions)
    adjacent = np.diagonal(cosine, offset=1, axis1=-2, axis2=-1)
    by_lag = np.stack(
        [
            np.diagonal(cosine, offset=lag, axis1=-2, axis2=-1).mean(axis=-1)
            for lag in range(1, offset.shape[-2])
        ],
        axis=-1,
    )
    return {
        "cosine": cosine,
        "offset_rms": np.sqrt(np.mean(offset**2, axis=-1)),
        "adjacent_cosine": adjacent,
        "mean_cosine_by_lag": by_lag,
    }


def trajectory_metrics(x: np.ndarray) -> dict[str, np.ndarray]:
    """Measure position, cross-example, and step geometry of ``(batch, time, dim)``."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or min(x.shape) <= 0:
        raise ValueError("x must be a nonempty (batch, time, dim) array")
    batch, length, _ = x.shape
    energy = np.mean(x**2, axis=(0, 2))
    total_energy = max(float(np.mean(x**2)), 1e-30)
    centered = x - x.mean(axis=1, keepdims=True)
    step = np.diff(x, axis=1)
    step_energy = np.mean(step**2, axis=(0, 2))

    shared_step = np.zeros(length)
    shared_step[1:] = np.mean(step.mean(axis=0) ** 2, axis=-1) / np.maximum(
        step_energy, 1e-30
    )
    step_size = np.zeros(length)
    step_size[1:] = np.sqrt(step_energy)
    coherence = np.zeros(length)
    if length > 2:
        previous = step[:, :-1]
        following = step[:, 1:]
        numerator = np.sum(previous * following, axis=-1)
        denominator = np.linalg.norm(previous, axis=-1) * np.linalg.norm(
            following, axis=-1
        )
        coherence[2:] = np.mean(numerator / np.maximum(denominator, 1e-30), axis=0)

    rank = np.zeros(length)
    if batch > 1:
        for position in range(length):
            states = x[:, position] - x[:, position].mean(axis=0, keepdims=True)
            eigenvalues = np.linalg.eigvalsh(states @ states.T / x.shape[-1])
            eigenvalues = np.clip(eigenvalues, 0, None)
            rank[position] = eigenvalues.sum() ** 2 / max(
                float(np.sum(eigenvalues**2)), 1e-30
            )

    return {
        "rms": np.sqrt(energy),
        "position_deviation": np.mean(centered**2, axis=(0, 2)) / total_energy,
        "shared_state": np.mean(x.mean(axis=0) ** 2, axis=-1)
        / np.maximum(energy, 1e-30),
        "shared_step": shared_step,
        "step_size": step_size,
        "step_coherence": coherence,
        "effective_rank": rank,
    }
