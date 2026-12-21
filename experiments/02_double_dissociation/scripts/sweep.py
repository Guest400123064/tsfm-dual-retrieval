"""Double dissociation on random OOV motif cycles: Timestral vs ci-proto."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import backends, checkpoint, motifs  # noqa: E402

K_GRID = (1, 2, 4, 8, 16, 32)
N_SEEDS = 64
HORIZON = 32
MODELS = ("timestral", "ciproto")


def nmse(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return ((prediction - target) ** 2).mean(axis=1) / (target**2).mean(axis=1)


def cell(error: np.ndarray) -> dict:
    return {
        "nmse_median": float(np.median(error)),
        "nmse_q25": float(np.percentile(error, 25)),
        "nmse_q75": float(np.percentile(error, 75)),
        "nmse": error.tolist(),
    }


def build(kind: str, k: int) -> tuple[np.ndarray, np.ndarray]:
    contexts, targets = [], []
    for seed_idx in range(N_SEEDS):
        context, target = motifs.cycle_sequence(
            kind, k, seed=motifs.sequence_seed(kind, k, seed_idx)
        )
        contexts.append(context)
        targets.append(target)
    return np.stack(contexts), np.stack(targets)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    args = parser.parse_args(argv)

    output = {
        "design": {
            "constructions": list(motifs.CONSTRUCTIONS),
            "k_grid": list(K_GRID),
            "n_seeds": N_SEEDS,
            "n_cycles": motifs.N_CYCLES,
            "horizon": HORIZON,
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "constructions": {},
    }
    predictions = {}
    loaded = {}
    cache = args.output.parent / "cells"
    for kind in motifs.CONSTRUCTIONS:
        output["constructions"][kind] = {}
        for k in K_GRID:
            x, y = build(kind, k)
            entry = {
                "oracle_nn": cell(nmse(np.stack([motifs.oracle_nn(c) for c in x]), y)),
                "persistence": cell(
                    nmse(np.stack([motifs.persistence(c) for c in x]), y)
                ),
            }
            for name in args.models.split(","):
                if name not in loaded:
                    print(f"loading {name}", flush=True)
                    loaded[name] = backends.load_model(name, x.shape[1], args.batch)
                started = time.time()
                prediction = checkpoint.cached_array(
                    cache,
                    f"{name}_{kind}_K{k}",
                    lambda name=name, x=x, m=loaded[name]: backends.forecast(
                        name, m, x, batch=args.batch, horizon=HORIZON
                    ),
                )
                entry[name] = cell(nmse(prediction, y))
                predictions[f"{name}_{kind}_K{k}"] = prediction
                print(
                    f"{kind} K={k} {name}: median {entry[name]['nmse_median']:.4f} "
                    f"({time.time() - started:.1f}s)",
                    flush=True,
                )
            output["constructions"][kind][f"K{k}"] = entry

    for name in list(loaded):
        del loaded[name]
        gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    forecasts = args.output.with_name("forecasts.npz")
    np.savez_compressed(forecasts, **predictions)
    print(f"wrote {args.output}")
    print(f"wrote {forecasts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
