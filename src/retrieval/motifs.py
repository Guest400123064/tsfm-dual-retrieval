"""Random out-of-vocabulary motif sequences for the double-dissociation probe."""

from __future__ import annotations

import numpy as np

from retrieval.data import PATCH

CONSTRUCTIONS = ("smooth", "walk", "white")
N_CYCLES = 3


def _normalize(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    rms = float(np.sqrt((x**2).mean()))
    if rms < 1e-12:
        raise ValueError("degenerate zero-power motif")
    return x / rms


def motif(kind: str, rng: np.random.Generator, n: int = PATCH) -> np.ndarray:
    """One zero-mean, unit-power random waveform of ``n`` samples.

    ``smooth``: band-limited random Fourier series (bins 1-6).
    ``walk``: detrended cumulative white noise (red 1/f^2-like spectrum).
    ``white``: flat-spectrum white noise.
    """
    if kind == "smooth":
        coef = rng.standard_normal(6) + 1j * rng.standard_normal(6)
        spec = np.zeros(n // 2 + 1, dtype=complex)
        spec[1:7] = coef
        return _normalize(np.fft.irfft(spec, n))
    if kind == "walk":
        x = np.cumsum(rng.standard_normal(n))
        t = np.arange(n, dtype=float)
        t = t - t.mean()
        x = x - (x @ t) / (t @ t) * t
        return _normalize(x)
    if kind == "white":
        return _normalize(rng.standard_normal(n))
    raise ValueError(f"unknown construction: {kind}")


def sequence_seed(construction: str, k: int, seed_idx: int) -> int:
    """Order-independent seed for one (construction, K, seed) cell."""
    return CONSTRUCTIONS.index(construction) * 1_000_000 + k * 10_000 + seed_idx


def cycle_sequence(
    kind: str,
    k: int,
    seed: int,
    n_cycles: int = N_CYCLES,
    n: int = PATCH,
) -> tuple[np.ndarray, np.ndarray]:
    """Context of ``n_cycles`` repetitions of a random K-motif cycle, and the
    next patch (``motifs[0]``)."""
    if k <= 0:
        raise ValueError("k must be positive")
    rng = np.random.default_rng(seed)
    motifs = np.stack([motif(kind, rng, n) for _ in range(k)])
    context = np.tile(motifs, (n_cycles, 1)).reshape(-1).astype(np.float32)
    return context, motifs[0].astype(np.float32)


def partial_cycle(
    k: int,
    seed: int,
    length: int,
    n: int = PATCH,
    kind: str = "white",
) -> tuple[np.ndarray, np.ndarray]:
    """First ``length`` patches of a tiled K-motif cycle, and the next patch.

    Same seed gives the same motifs at every length (paired across L), so
    differences between cells come from context length only.
    """
    if k <= 0 or length <= 0:
        raise ValueError("k and length must be positive")
    rng = np.random.default_rng(seed)
    tokens = np.stack([motif(kind, rng, n) for _ in range(k)])
    tiled = np.tile(tokens, (length // k + 2, 1))
    context = tiled[:length].reshape(-1).astype(np.float32)
    target = tiled[length].astype(np.float32)
    return context, target


def oracle_nn(context: np.ndarray, n: int = PATCH) -> np.ndarray:
    """Nearest-neighbor patch retrieval: copy the successor of the context
    patch most similar to the last one (excluding the last patch itself)."""
    patches = np.asarray(context, dtype=float).reshape(-1, n)
    if len(patches) < 2:
        raise ValueError("context must hold at least two patches")
    d = ((patches[:-1] - patches[-1]) ** 2).sum(axis=1)
    return patches[int(np.argmin(d)) + 1]


def persistence(context: np.ndarray, n: int = PATCH) -> np.ndarray:
    """Repeat the last patch."""
    return np.asarray(context, dtype=float)[-n:]
