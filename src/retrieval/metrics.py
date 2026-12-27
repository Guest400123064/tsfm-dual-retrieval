"""Forecast error metrics."""

from __future__ import annotations

import numpy as np


def nmse_rows(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return normalized mean squared error for each row."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    return np.mean((prediction - target) ** 2, axis=1) / np.maximum(
        np.mean(target**2, axis=1), 1e-12
    )


def error_cell(errors: np.ndarray) -> dict[str, float | list[float]]:
    """Summarize errors while retaining every observation."""
    errors = np.asarray(errors, dtype=np.float64)
    return {
        "nmse_median": float(np.median(errors)),
        "nmse_q25": float(np.percentile(errors, 25)),
        "nmse_q75": float(np.percentile(errors, 75)),
        "nmse": errors.tolist(),
    }


def nmse_cell(
    prediction: np.ndarray, target: np.ndarray
) -> dict[str, float | list[float]]:
    """Return per-row NMSE and its distributional summary."""
    return error_cell(nmse_rows(prediction, target))


def error_stats(
    errors: np.ndarray, *, values: bool = False, mean: bool = False
) -> dict[str, float | list[float]]:
    """Summarize errors, optionally retaining observations and their mean."""
    errors = np.asarray(errors, dtype=np.float64)
    result: dict[str, float | list[float]] = {
        "median": float(np.median(errors)),
        "q25": float(np.quantile(errors, 0.25)),
        "q75": float(np.quantile(errors, 0.75)),
    }
    if values:
        result["values"] = errors.tolist()
    if mean:
        result["mean"] = float(np.mean(errors))
    return result


def nmse_stats(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    values: bool = False,
    mean: bool = False,
) -> dict[str, float | list[float]]:
    """Return per-row NMSE summary in the archived result schema."""
    return error_stats(nmse_rows(prediction, target), values=values, mean=mean)
