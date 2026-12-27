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


def cycle_batch(
    kind: str,
    k: int,
    seeds,
    n_cycles: int = N_CYCLES,
    n: int = PATCH,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack independently seeded motif cycles."""
    cases = [cycle_sequence(kind, k, seed, n_cycles=n_cycles, n=n) for seed in seeds]
    contexts, targets = zip(*cases, strict=True)
    return (
        np.stack(contexts).astype(np.float32),
        np.stack(targets).astype(np.float32),
    )


def partial_cycle_batch(
    k: int,
    seeds,
    length: int,
    n: int = PATCH,
    kind: str = "white",
) -> tuple[np.ndarray, np.ndarray]:
    """Stack paired partial cycles."""
    cases = [partial_cycle(k, seed, length, n=n, kind=kind) for seed in seeds]
    contexts, targets = zip(*cases, strict=True)
    return (
        np.stack(contexts).astype(np.float32),
        np.stack(targets).astype(np.float32),
    )


def induction_battery(
    length: int,
    primary: int,
    secondary: int,
    seed: int,
    n: int = PATCH,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Non-periodic induction, query-swap, and successor-swap matched cases."""
    bigrams = (primary, primary + 1, secondary, secondary + 1)
    if length < 6 or min(bigrams) < 0 or max(bigrams) >= length - 1:
        raise ValueError("bigrams must fit before the final query")
    if len(set(bigrams)) != 4:
        raise ValueError("primary and secondary bigrams must not overlap")
    rng = np.random.default_rng(seed)
    tokens = np.stack([motif("white", rng, n) for _ in range(length + 1)])
    base = tokens[:length].copy()
    base[-1] = base[primary]
    query_swap = base.copy()
    query_swap[-1] = base[secondary]
    successor_swap = base.copy()
    successor_swap[primary + 1] = tokens[length]

    def flatten(patches: np.ndarray) -> np.ndarray:
        return patches.reshape(-1).astype(np.float32)

    return {
        "induction": (flatten(base), base[primary + 1].astype(np.float32)),
        "query_swap": (flatten(query_swap), base[secondary + 1].astype(np.float32)),
        "successor_swap": (
            flatten(successor_swap),
            tokens[length].astype(np.float32),
        ),
    }


def supported_induction_battery(
    length: int,
    primary: int,
    secondary: int,
    seed: int,
    n: int = PATCH,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Two consistent A→B examples, with a matched two-successor swap."""
    battery = induction_battery(length, primary, secondary, seed, n)
    context, target = battery["induction"]
    replacement = battery["successor_swap"][1]
    patches = context.reshape(length, n).copy()
    patches[secondary : secondary + 2] = patches[primary : primary + 2]
    successor = patches.copy()
    successor[[primary + 1, secondary + 1]] = replacement
    return {
        "supported": (patches.reshape(-1), target),
        "supported_successor_swap": (successor.reshape(-1), replacement),
    }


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


def seasonal_naive(context: np.ndarray, lag: int, horizon: int) -> np.ndarray:
    """Recursively repeat the last ``lag`` observations."""
    x = np.asarray(context, dtype=float).reshape(-1)
    if lag <= 0 or lag > len(x) or horizon <= 0:
        raise ValueError("require 0 < lag <= len(context) and positive horizon")
    repeats = (horizon + lag - 1) // lag
    return np.tile(x[-lag:], repeats)[:horizon]
