"""Controls separating K from context length / repetition count.

Control A (fixed-L): white motifs, total context fixed at 96 patches, K swept
with n_cycles = 96/K — if ci-proto's K-degradation were a long-context side
effect, it would vanish here.
Control B (K=1 cycles): K=1 zero-IDF contexts with n_cycles in {3, 16, 64} —
tests whether Timestral's K=1 failure is length-invariant as Proposition 1
requires.

Cells reuse motifs.sequence_seed, so contexts share motifs with the main
sweep at matched (construction, K).
"""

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

HORIZON = 32
PATCHES_A = 96  # fixed context length for control A
K_GRID_A = (1, 2, 4, 8, 16, 32)
CYCLES_B = (3, 16, 64)
N_SEEDS = 64


def nmse(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return ((prediction - target) ** 2).mean(axis=1) / (target**2).mean(axis=1)


def cell(error: np.ndarray) -> dict:
    return {
        "nmse_median": float(np.median(error)),
        "nmse_q25": float(np.percentile(error, 25)),
        "nmse_q75": float(np.percentile(error, 75)),
        "nmse": error.tolist(),
    }


def build(kind: str, k: int, n_cycles: int) -> tuple[np.ndarray, np.ndarray]:
    contexts, targets = [], []
    for seed_idx in range(N_SEEDS):
        context, target = motifs.cycle_sequence(
            kind,
            k,
            seed=motifs.sequence_seed(kind, k, seed_idx),
            n_cycles=n_cycles,
        )
        contexts.append(context)
        targets.append(target)
    return np.stack(contexts), np.stack(targets)


def run(cells: list[tuple[str, str, int, int]], args) -> dict:
    """Run (label, kind, k, n_cycles) cells for both models."""
    output = {}
    loaded = {}
    cache = Path(args.output).parent / "cells"
    for label, kind, k, n_cycles in cells:
        x, y = build(kind, k, n_cycles)
        entry = {}
        for name in args.models.split(","):
            if name not in loaded:
                print(f"loading {name}", flush=True)
                loaded[name] = backends.load_model(name, x.shape[1], args.batch)
            started = time.time()
            prediction = checkpoint.cached_array(
                cache,
                f"ctrl_{name}_{kind}_K{k}_C{n_cycles}",
                lambda name=name, x=x, m=loaded[name]: backends.forecast(
                    name, m, x, batch=args.batch, horizon=HORIZON
                ),
            )
            entry[name] = cell(nmse(prediction, y))
            print(
                f"{label} {name}: median {entry[name]['nmse_median']:.4f} "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )
        output[label] = entry
    for name in list(loaded):
        del loaded[name]
    gc.collect()
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default="timestral,ciproto")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/controls.json"
    )
    args = parser.parse_args(argv)

    cells_a = [(f"K{k}", "white", k, PATCHES_A // k) for k in K_GRID_A]
    cells_b = [
        (f"{kind}_C{c}", kind, 1, c) for kind in motifs.CONSTRUCTIONS for c in CYCLES_B
    ]
    output = {
        "design": {
            "control_A": f"white, fixed {PATCHES_A} patches, n_cycles=96/K",
            "control_B": f"K=1, n_cycles in {list(CYCLES_B)}",
            "n_seeds": N_SEEDS,
            "horizon": HORIZON,
        },
        "fixed_length": run(cells_a, args),
        "k1_cycles": run(cells_b, args),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
