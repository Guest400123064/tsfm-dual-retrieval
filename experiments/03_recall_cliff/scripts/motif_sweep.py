"""Motif-arm recall cliff: NMSE vs context length on partial K-motif cycles.

The tone arm (sweep.py) showed Timestral extrapolates pure tones
parametrically from L=2 — no recall needed. Here the target is a random
white motif whose ONLY occurrence is in a previous cycle, so retrieval is
forced: for L < M the target is unseen (trivial floor ~1 for everyone); at
L = M the target R_1 sits at position 1 but the query R_M has no observed
successor (1-gram recall = 0 — the discriminator cell between content-based
successor matching and positional cyclic copy); at L = M + 1 the query
matches with a known successor and the 1-gram circuit can fire.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np

from retrieval import backends, checkpoint, motifs
from retrieval.io import write_json
from retrieval.metrics import error_cell as cell
from retrieval.metrics import nmse_rows as nmse

HERE = Path(__file__).resolve().parent

M_GRID = (6, 8, 10, 12)
N_SEEDS = 32
HORIZON = 32
MODELS = ("timestral", "ciproto")


def build(k: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    seeds = [motifs.sequence_seed("white", k, seed) for seed in range(N_SEEDS)]
    return motifs.partial_cycle_batch(k, seeds, length)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/motif_sweep.json"
    )
    args = parser.parse_args(argv)

    output = {
        "design": {
            "m_grid": list(M_GRID),
            "n_seeds": N_SEEDS,
            "kind": "white",
            "horizon": HORIZON,
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "m": {},
    }
    loaded = {}
    cache = args.output.parent / "cells"
    for m in M_GRID:
        output["m"][f"M{m}"] = {}
        for length in range(2, m + 7):
            x, y = build(m, length)
            entry = {
                "oracle_nn": cell(nmse(np.stack([motifs.oracle_nn(c) for c in x]), y))
            }
            for name in args.models.split(","):
                if name not in loaded:
                    print(f"loading {name}", flush=True)
                    loaded[name] = backends.load_model(name, x.shape[1], args.batch)
                started = time.time()
                prediction = checkpoint.cached_array(
                    cache,
                    f"motif_{name}_M{m}_L{length}",
                    lambda name=name, x=x, m=loaded[name]: backends.forecast(
                        name, m, x, batch=args.batch, horizon=HORIZON
                    ),
                )
                entry[name] = cell(nmse(prediction, y))
                print(
                    f"M={m} L={length} {name}: median "
                    f"{entry[name]['nmse_median']:.4f} ({time.time() - started:.1f}s)",
                    flush=True,
                )
            output["m"][f"M{m}"][f"L{length}"] = entry

    for name in list(loaded):
        del loaded[name]
    gc.collect()

    write_json(args.output, output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
