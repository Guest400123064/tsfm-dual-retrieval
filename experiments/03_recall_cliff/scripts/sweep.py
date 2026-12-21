"""Slow-rotation context recall cliffs: NMSE vs context length at b = base + 1/M.

Two arms: ``b7`` (OOV notch band 7 + 1/M, parametric fallback expected poor)
and ``b8`` (in-vocabulary band 8 + 1/M, fallback expected good). The arm
contrast separates a generic retrieval miss for L <= M from the notch story.
A known-frequency least-squares reference verifies the task is identifiable
at every L >= 2.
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

from retrieval import backends, checkpoint, data  # noqa: E402

ARMS = {"b7": 7.0, "b8": 8.0}
M_GRID = (6, 8, 10, 12)
L_GRID = tuple(range(2, 21))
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


def oracle_ls(x: np.ndarray, band: float, horizon: int = HORIZON) -> np.ndarray:
    """Least-squares continuation of a pure tone of known ``band``."""
    t_fit = np.arange(x.shape[1])
    t_pred = x.shape[1] + np.arange(horizon)
    basis = lambda t: np.stack(  # noqa: E731
        [
            np.cos(2 * np.pi * band * t / data.PATCH),
            np.sin(2 * np.pi * band * t / data.PATCH),
        ],
        axis=1,
    )
    coef, *_ = np.linalg.lstsq(basis(t_fit), x.T, rcond=None)
    return (basis(t_pred) @ coef).T


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    args = parser.parse_args(argv)

    phases = data.phase_grid()
    output = {
        "design": {
            "arms": ARMS,
            "m_grid": list(M_GRID),
            "l_grid": list(L_GRID),
            "n_phase": len(phases),
            "horizon": HORIZON,
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "arms": {},
    }
    loaded = {}
    cache = args.output.parent / "cells"
    for arm, base in ARMS.items():
        output["arms"][arm] = {}
        for m in M_GRID:
            band = base + 1.0 / m
            output["arms"][arm][f"M{m}"] = {}
            for length in L_GRID:
                x, y = data.pure_tone_contexts(
                    [band], phases, context=length * data.PATCH, horizon=HORIZON
                )
                entry = {"oracle_ls": cell(nmse(oracle_ls(x, band), y))}
                for name in args.models.split(","):
                    if name not in loaded:
                        print(f"loading {name}", flush=True)
                        loaded[name] = backends.load_model(name, x.shape[1], args.batch)
                    started = time.time()
                    prediction = checkpoint.cached_array(
                        cache,
                        f"{name}_{arm}_M{m}_L{length}",
                        lambda name=name, x=x, m=loaded[name]: backends.forecast(
                            name, m, x, batch=args.batch, horizon=HORIZON
                        ),
                    )
                    entry[name] = cell(nmse(prediction, y))
                    print(
                        f"{arm} M={m} L={length} {name}: "
                        f"median {entry[name]['nmse_median']:.4f} "
                        f"({time.time() - started:.1f}s)",
                        flush=True,
                    )
                output["arms"][arm][f"M{m}"][f"L{length}"] = entry

    for name in list(loaded):
        del loaded[name]
    gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
