"""Incremental checkpoints for long CPU sweeps."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np


def cached_array(
    cache_dir: Path, name: str, compute: Callable[[], np.ndarray]
) -> np.ndarray:
    """Return the cached array for ``name``, computing and persisting on miss.

    Each completed cell is written immediately (via a tmp file + rename), so
    an interrupted sweep resumes with every finished cell intact.
    """
    # ponytail: keys on name only, no code/config hash — delete affected cells
    # manually when generators or backends change (version keying if stale
    # reuse ever bites)
    path = cache_dir / f"{name}.npz"
    if path.exists():
        with np.load(path) as cached:
            return cached["data"]
    data = np.asarray(compute())
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f".{name}.tmp"
    with open(tmp, "wb") as f:
        np.savez(f, data=data)
    os.replace(tmp, path)
    return data
