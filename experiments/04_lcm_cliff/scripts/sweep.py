"""Two-tone LCM(M1, M2) alignment cliffs: NMSE vs context length.

Four arms cross two factors: component base bands in-vocabulary (2.x, 3.x,
where Timestral's parametric fallback works) vs near OOV copy notches (7.x,
6.x), and LCM 15 vs 20. Under whole-patch lexical retrieval the error floor
before L = LCM+1 should be high only where the fallback is poor; convergence
at L << LCM in every arm would instead support frequency-subspace
("spectral BM25") matching.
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

from retrieval import backends, checkpoint, data, probe  # noqa: E402

PAIRS = {
    "invA": ((2 + 1 / 3, 3 + 1 / 5), (3, 5)),
    "invB": ((2 + 1 / 4, 3 + 1 / 5), (4, 5)),
    "oovA": ((7 + 1 / 3, 6 + 1 / 5), (3, 5)),
    "oovB": ((7 + 1 / 4, 6 + 1 / 5), (4, 5)),
}
L_GRID = tuple(range(4, 26))
N_PHASE = 16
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    args = parser.parse_args(argv)

    phases = np.random.default_rng(0).uniform(0, 2 * np.pi, (N_PHASE, 2))
    output = {
        "design": {
            "pairs": {
                k: {"bands": list(v[0]), "periods": list(v[1])}
                for k, v in PAIRS.items()
            },
            "l_grid": list(L_GRID),
            "n_phase": N_PHASE,
            "horizon": HORIZON,
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "pairs": {},
    }
    loaded = {}
    cache = args.output.parent / "cells"
    for arm, (bands, periods) in PAIRS.items():
        lcm = int(np.lcm(*periods))
        output["pairs"][arm] = {"lcm": lcm, "bands": list(bands)}
        for length in L_GRID:
            x, y = data.multitone_contexts(
                bands, phases, context=length * data.PATCH, horizon=HORIZON
            )
            entry = {"oracle_ls": cell(nmse(probe.ls_continuation(x, bands), y))}
            for name in args.models.split(","):
                if name not in loaded:
                    print(f"loading {name}", flush=True)
                    loaded[name] = backends.load_model(name, x.shape[1], args.batch)
                started = time.time()
                prediction = checkpoint.cached_array(
                    cache,
                    f"{name}_{arm}_L{length}",
                    lambda name=name, x=x, m=loaded[name]: backends.forecast(
                        name, m, x, batch=args.batch, horizon=HORIZON
                    ),
                )
                entry[name] = cell(nmse(prediction, y))
                print(
                    f"{arm} L={length} {name}: median "
                    f"{entry[name]['nmse_median']:.4f} "
                    f"({time.time() - started:.1f}s)",
                    flush=True,
                )
            output["pairs"][arm][f"L{length}"] = entry

    for name in list(loaded):
        del loaded[name]
    gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
