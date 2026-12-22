"""Mixture pretraining corpus for Experiment 5.

Single-tone rows teach the notch treatment; K-cycle white-motif rows give the
attention arm the repeated-token statistics that induction circuits form on;
white-noise rows stand in for broadband background. Component weights are the
mixture ratio under study.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from retrieval import data, motifs
from retrieval.data import PATCH

COMPONENTS = ("tone", "cycle", "noise")


def cycle_row(
    rng: np.random.Generator,
    context: int,
    k_grid: Sequence[int] = (1, 2, 4),
    n: int = PATCH,
) -> tuple[np.ndarray, np.ndarray]:
    """A periodic row of ``k`` random white motifs; target is the next patch."""
    k = int(rng.choice(list(k_grid)))
    tokens = np.stack([motifs.motif("white", rng, n) for _ in range(k)])
    tiled = np.tile(tokens, (context // n // k + 2, 1)).reshape(-1)
    return tiled[:context].astype(np.float32), tiled[context : context + n].astype(
        np.float32
    )


def sample_batch(
    rng: np.random.Generator,
    n_seq: int,
    context: int = 512,
    notches: Sequence[tuple[float, float]] = (),
    weights: Sequence[float] = (0.6, 0.3, 0.1),
    k_grid: Sequence[int] = (1, 2, 4),
    noise_std: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """A mixture batch: ``weights`` over (tone, cycle, noise) rows."""
    p = np.asarray(weights, dtype=float)
    if p.shape != (len(COMPONENTS),) or (p < 0).any() or p.sum() <= 0:
        raise ValueError(f"weights must be nonnegative over {COMPONENTS}")
    kinds = rng.choice(len(COMPONENTS), size=n_seq, p=p / p.sum())
    x = np.empty((n_seq, context), dtype=np.float32)
    y = np.empty((n_seq, PATCH), dtype=np.float32)
    for i, kind in enumerate(kinds):
        name = COMPONENTS[kind]
        if name == "tone":
            b = data.sample_bands(rng, 1, notches=notches)[0]
            u = np.arange(context + PATCH)
            s = np.sqrt(2.0) * np.cos(
                2 * np.pi * b * u / PATCH + rng.uniform(0, 2 * np.pi)
            )
            if noise_std:
                s = s + noise_std * rng.standard_normal(s.shape)
            x[i], y[i] = s[:context], s[context:]
        elif name == "cycle":
            x[i], y[i] = cycle_row(rng, context, k_grid)
        else:
            s = rng.standard_normal(context + PATCH)
            x[i], y[i] = s[:context], s[context:]
    return x, y
