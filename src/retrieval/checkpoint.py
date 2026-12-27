"""Incremental checkpoints for long model sweeps."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np


def cached_arrays(
    cache_dir: Path, name: str, compute: Callable[[], Mapping[str, np.ndarray]]
) -> dict[str, np.ndarray]:
    """Load named arrays or compute and atomically checkpoint them."""
    path = cache_dir / f"{name}.npz"
    if path.exists():
        return load_arrays(cache_dir, name)
    arrays = dict(compute())
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = cache_dir / f".{name}.tmp"
    with temporary.open("wb") as stream:
        np.savez(stream, allow_pickle=False, **arrays)
    temporary.replace(path)
    return arrays


def cached_array(
    cache_dir: Path, name: str, compute: Callable[[], np.ndarray]
) -> np.ndarray:
    """Load one array or compute and atomically checkpoint it.

    The cache key contains no code or configuration hash. Delete affected cells
    after changing their generator or backend.
    """
    return cached_arrays(cache_dir, name, lambda: {"data": compute()})["data"]


def load_arrays(cache_dir: Path, name: str) -> dict[str, np.ndarray]:
    """Load every array from one checkpoint."""
    with np.load(cache_dir / f"{name}.npz") as cached:
        return {key: cached[key] for key in cached.files}
