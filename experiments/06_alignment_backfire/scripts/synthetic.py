"""Stage 1 synthetic chain: quasi-periodic comb, s grid, wrapper on/off.

A jittered harmonic comb (fundamental period P0 plus harmonics) is resampled
so the dominant cycle spans s samples; at s = 32 every harmonic locks onto an
integer copy band. Timestral NMSE is compared across s with and without the
fixed-ratio de-alignment wrapper.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import alignment, backends, checkpoint  # noqa: E402

P0 = 320  # unaligned dominant period in samples
HARMONICS = 8
JITTER = 0.01  # cycle-length std, fraction of P0
S_GRID = (28, 30, 32, 34, 36)
N_CONTEXTS = 32
CONTEXT = 512
HORIZON = 32
MODELS = ("timestral",)


def comb(rng: np.random.Generator, n_samples: int) -> np.ndarray:
    """Jittered harmonic comb over ``n_samples`` unaligned samples."""
    periods = np.maximum(
        (P0 * (1.0 + JITTER * rng.standard_normal(n_samples // P0 + 3))).astype(int),
        1,
    )
    phase = 2 * np.pi * np.cumsum(1.0 / np.repeat(periods, periods))
    phase = phase[:n_samples]
    weights = np.arange(1, HARMONICS + 1) ** -1.5
    return sum(
        w * np.cos(h * phase + rng.uniform(0, 2 * np.pi))
        for h, w in enumerate(weights, start=1)
    )


def contexts_for(signal: np.ndarray, rng: np.ndarray | np.random.Generator):
    starts = rng.integers(0, len(signal) - CONTEXT - HORIZON, N_CONTEXTS)
    x = np.stack([signal[s : s + CONTEXT] for s in starts]).astype(np.float32)
    y = np.stack([signal[s + CONTEXT : s + CONTEXT + HORIZON] for s in starts]).astype(
        np.float32
    )
    return x, y


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/synthetic.json"
    )
    args = parser.parse_args(argv)

    rng = np.random.default_rng(0)
    signal = comb(rng, 200_000)
    output = {
        "design": {
            "p0": P0,
            "harmonics": HARMONICS,
            "jitter": JITTER,
            "s_grid": list(S_GRID),
            "n_contexts": N_CONTEXTS,
            "alpha": alignment.ALPHA,
        },
        "s": {},
    }
    loaded = {}
    cache = args.output.parent / "cells"
    for s in S_GRID:
        warped = alignment.resample(signal[None, :], s / P0)[0]
        x, y = contexts_for(warped, rng)
        entry = {}
        for name in args.models.split(","):
            if name not in loaded:
                loaded[name] = backends.load_model(name, x.shape[1], args.batch)
            for mode in ("raw", "wrapper"):
                started = time.time()
                prediction = checkpoint.cached_array(
                    cache,
                    f"{name}_s{s}_{mode}",
                    lambda name=name, x=x, mode=mode: (
                        backends.forecast(name, loaded[name], x, batch=args.batch)
                        if mode == "raw"
                        else alignment.wrapper_forecast(
                            lambda rows: backends.forecast(
                                name, loaded[name], rows, batch=args.batch
                            ),
                            x,
                        )
                    ),
                )
                error = ((prediction - y) ** 2).mean(axis=1) / (y**2).mean(axis=1)
                entry[f"{name}_{mode}"] = {
                    "nmse_median": float(np.median(error)),
                    "nmse_q25": float(np.percentile(error, 25)),
                    "nmse_q75": float(np.percentile(error, 75)),
                }
                print(
                    f"s={s} {name} {mode}: median "
                    f"{entry[f'{name}_{mode}']['nmse_median']:.4f} "
                    f"({time.time() - started:.1f}s)",
                    flush=True,
                )
        output["s"][f"s{s}"] = entry

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
