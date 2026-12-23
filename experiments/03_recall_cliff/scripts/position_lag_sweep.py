"""Disentangle induction bigram absolute position from query lag."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from induction_sweep import HORIZON, MODELS, N_SEEDS, build, cell, nmse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import backends, checkpoint, motifs  # noqa: E402

GRIDS = {
    "early_anchor": [(0, length) for length in (6, 8, 10, 12, 14, 16)],
    "fixed_lag7": [(position, position + 8) for position in (0, 2, 4, 6, 8)],
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/position_lag_sweep.json"
    )
    args = parser.parse_args(argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be positive")
    models = [name for name in args.models.split(",") if name]
    output = {
        "design": {
            "grids": GRIDS,
            "n_seeds": args.n_seeds,
            "models": models,
            "horizon": HORIZON,
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "arms": {arm: {} for arm in GRIDS},
    }
    loaded = {}
    cache = args.output.parent / "cells" / "induction"
    for arm, cells in GRIDS.items():
        for primary, length in cells:
            secondary = 2 if primary == 0 else 0
            x, y = build(primary, secondary, args.n_seeds, length=length)["induction"]
            entry = {
                "oracle_nn": cell(nmse(np.stack([motifs.oracle_nn(c) for c in x]), y))
            }
            for name in models:
                if name not in loaded:
                    print(f"loading {name}", flush=True)
                    loaded[name] = backends.load_model(name, x.shape[1], args.batch)
                started = time.time()
                prediction = checkpoint.cached_array(
                    cache,
                    f"position_lag_{name}_{arm}_A{primary}_C{secondary}_L{length}_N{args.n_seeds}",
                    lambda name=name, x=x, model=loaded[name]: backends.forecast(
                        name, model, x, batch=args.batch, horizon=HORIZON
                    ),
                )
                entry[name] = cell(nmse(prediction, y))
                print(
                    f"{arm} A={primary} L={length} lag={length - 1 - primary} "
                    f"{name}: median {entry[name]['nmse_median']:.4f} "
                    f"({time.time() - started:.1f}s)",
                    flush=True,
                )
            output["arms"][arm][f"A{primary}_L{length}"] = entry

    for name in list(loaded):
        del loaded[name]
    gc.collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
