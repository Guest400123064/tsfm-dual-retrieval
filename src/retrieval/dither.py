"""Training-free parity-carrier dithering for zero-IDF escape."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from retrieval.data import PATCH


def carrier_pattern(kind: str, patch: int = PATCH, seed: int = 0) -> np.ndarray:
    """Unit-RMS patch template for parity-alternating carrier dithering."""
    if kind == "dc":
        return np.ones(patch, dtype=np.float64)
    if kind == "cos1":
        return np.sqrt(2.0) * np.cos(2.0 * np.pi * np.arange(patch) / patch)
    if kind == "rand":
        v = np.random.default_rng(seed).standard_normal(patch)
        v = v - v.mean()
        return v / float(np.sqrt(np.mean(v**2)))
    raise ValueError(f"unknown carrier kind: {kind}")


def per_row_rand_patterns(n_rows: int, patch: int = PATCH, seed: int = 0) -> np.ndarray:
    """Draw ``n_rows`` independent zero-mean unit-RMS random patch templates."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n_rows, patch))
    v = v - v.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(v**2, axis=1, keepdims=True))
    return v / np.maximum(rms, 1e-8)


def alternating_carrier(
    n_samples: int,
    pattern: np.ndarray,
    start_patch: int = 0,
) -> np.ndarray:
    """Tile ``(-1)^(start_patch + k) * pattern`` across ``n_samples``."""
    patch = len(pattern)
    n_patches = (n_samples + patch - 1) // patch
    signs = np.where((np.arange(n_patches) + start_patch) % 2 == 0, 1.0, -1.0)
    return (signs[:, None] * pattern[None, :]).reshape(-1)[:n_samples]


def dither_forecast(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    eps: float,
    kind: str = "dc",
    patch: int = PATCH,
    horizon: int = PATCH,
    scale_by_std: bool = True,
    seed: int = 0,
    patterns: np.ndarray | None = None,
    subtract_sign: float = 1.0,
) -> np.ndarray:
    """Inject a parity carrier into ``x`` and subtract it post-forecast.

    When ``kind == "rand"`` and ``patterns is None``, draws an independent
    zero-mean unit-RMS pattern per row using ``seed``. ``subtract_sign``
    controls post-forecast subtraction (``1.0`` normal, ``0.0`` no-subtract
    ablation, ``-1.0`` wrong-sign ablation).
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % patch != 0:
        raise ValueError(
            "x must be 2D with positive context length a multiple of patch"
        )
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if eps == 0.0:
        return np.asarray(predict_fn(x), dtype=np.float32)

    n_ctx_patches = x.shape[1] // patch
    if patterns is None and kind == "rand":
        patterns = per_row_rand_patterns(len(x), patch=patch, seed=seed)

    if patterns is not None:
        pats = np.asarray(patterns, dtype=np.float64)
        if pats.shape != (len(x), patch):
            raise ValueError(f"patterns must have shape {(len(x), patch)}")
        c_ctx = np.stack([alternating_carrier(x.shape[1], p, 0) for p in pats])
        c_hor = np.stack([alternating_carrier(horizon, p, n_ctx_patches) for p in pats])
    else:
        pat = carrier_pattern(kind, patch=patch, seed=seed)
        c_ctx = alternating_carrier(x.shape[1], pat, start_patch=0)[None, :]
        c_hor = alternating_carrier(horizon, pat, start_patch=n_ctx_patches)[None, :]

    if scale_by_std:
        std = x.std(axis=1, keepdims=True).astype(np.float64)
        scale = np.where(std > 1e-8, std, 1.0)
    else:
        scale = np.ones((len(x), 1), dtype=np.float64)

    x_dithered = (x + eps * scale * c_ctx).astype(np.float32)
    pred_dithered = np.asarray(predict_fn(x_dithered), dtype=np.float64)
    return (pred_dithered - subtract_sign * eps * scale * c_hor).astype(np.float32)


def adjacent_patch_difference(x: np.ndarray, patch: int = PATCH) -> float:
    """Return median adjacent-patch RMS change relative to context scale."""
    patches = x.reshape(len(x), -1, patch)
    differences = np.diff(patches, axis=1)
    rms = np.sqrt(np.mean(differences**2, axis=(1, 2)))
    scale = np.std(x, axis=1)
    return float(np.median(rms / np.maximum(scale, 1e-8)))


def adjacent_patch_cosine(x: np.ndarray, patch: int = PATCH) -> np.ndarray:
    """Mean cosine similarity between adjacent patches after context centering."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2 * patch or x.shape[1] % patch != 0:
        raise ValueError("x must be 2D with at least 2 full patches")
    centered = x - x.mean(axis=1, keepdims=True)
    patches = centered.reshape(len(x), -1, patch)
    a, b = patches[:, :-1, :], patches[:, 1:, :]
    num = np.sum(a * b, axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cos = np.where(den > 1e-8, num / np.maximum(den, 1e-8), 0.0)
    return np.mean(cos, axis=1)


def gated_dither_forecast(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    eps: float = 0.25,
    threshold: float = 0.85,
    kind: str = "dc",
    patch: int = PATCH,
    horizon: int = PATCH,
    scale_by_std: bool = True,
    seed: int = 0,
    patterns: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply parity-carrier dithering only to rows exceeding ``threshold`` cosine.

    Rows below ``threshold`` pass straight through ``predict_fn`` untouched.
    For ``kind == "rand"`` without explicit ``patterns``, draws an independent
    unit-RMS pattern per triggered row via ``per_row_rand_patterns``.
    """
    x = np.asarray(x, dtype=np.float32)
    triggered = adjacent_patch_cosine(x, patch=patch) >= threshold
    out = np.empty((len(x), horizon), dtype=np.float32)
    if np.any(~triggered):
        out[~triggered] = np.asarray(predict_fn(x[~triggered]), dtype=np.float32)
    if np.any(triggered):
        sub_pats = None if patterns is None else np.asarray(patterns)[triggered]
        out[triggered] = dither_forecast(
            predict_fn,
            x[triggered],
            eps=eps,
            kind=kind,
            patch=patch,
            horizon=horizon,
            scale_by_std=scale_by_std,
            seed=seed,
            patterns=sub_pats,
        )
    return out, triggered


def prefix_anchor(
    x: np.ndarray,
    kind: str = "neg_first",
    patch: int = PATCH,
    n_prefix: int | None = None,
    ratio: float = 0.0,
) -> np.ndarray:
    """Prepend synthetic patches that break zero-IDF without subtraction.

    ``neg_first`` reflects the first patch around the context mean. The
    position placebo keeps the same length and nearest anchor position but
    fills earlier prefix positions with ordinary copies of the first patch.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] < patch or x.shape[1] % patch != 0:
        raise ValueError(
            "x must be 2D with positive context length a multiple of patch"
        )
    n_ctx = x.shape[1] // patch
    if n_prefix is None:
        n_prefix = max(1, round(n_ctx * ratio)) if ratio > 0.0 else 1
    if n_prefix <= 0:
        raise ValueError("n_prefix must be positive")
    if kind in ("neg_first", "position_placebo"):
        mu = x.mean(axis=1, keepdims=True)
        one = (2.0 * mu - x[:, :patch]).astype(np.float32)
    elif kind == "zero":
        one = np.zeros((len(x), patch), dtype=np.float32)
    else:
        raise ValueError(f"unknown prefix kind: {kind}")
    if kind == "position_placebo" and n_prefix > 1:
        fillers = np.tile(x[:, :patch], (1, n_prefix - 1))
        prefix = np.concatenate([fillers, one], axis=1)
    else:
        prefix = np.tile(one, (1, n_prefix)) if n_prefix > 1 else one
    return np.concatenate([prefix, x], axis=1).astype(np.float32)


def prefix_anchor_forecast(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    kind: str = "neg_first",
    patch: int = PATCH,
    n_prefix: int | None = None,
    ratio: float = 0.0,
) -> np.ndarray:
    """Forecast after prepending a synthetic symmetry-breaking anchor."""
    augmented = prefix_anchor(x, kind, patch, n_prefix, ratio)
    return np.asarray(predict_fn(augmented), dtype=np.float32)


def gated_prefix_anchor_forecast(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    threshold: float = 0.85,
    kind: str = "neg_first",
    patch: int = PATCH,
    horizon: int = PATCH,
    n_prefix: int | None = None,
    ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepend synthetic ``<BOS>`` patch(es) only to rows above ``threshold`` cosine."""
    x = np.asarray(x, dtype=np.float32)
    triggered = adjacent_patch_cosine(x, patch=patch) >= threshold
    out = np.empty((len(x), horizon), dtype=np.float32)
    if np.any(~triggered):
        out[~triggered] = np.asarray(predict_fn(x[~triggered]), dtype=np.float32)
    if np.any(triggered):
        out[triggered] = prefix_anchor_forecast(
            predict_fn,
            x[triggered],
            kind=kind,
            patch=patch,
            n_prefix=n_prefix,
            ratio=ratio,
        )
    return out, triggered
