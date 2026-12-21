"""Pure-tone copy-band probe on natural continuations: Timestral vs ci-proto."""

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

from retrieval import backends, data  # noqa: E402

BANDS = np.round(np.arange(0.25, 15.01, 0.25), 2)
PHASES = data.phase_grid()
CONTEXT = 512
HORIZON = 32
MODELS = ("timestral", "ciproto")
EXAMPLE_BANDS = (7.0, 7.25, 8.0)


def score(prediction: np.ndarray, target: np.ndarray) -> list[dict]:
    shape = (len(BANDS), len(PHASES), HORIZON)
    prediction = prediction.reshape(shape)
    target = target.reshape(shape)
    cells = []
    for i, band in enumerate(BANDS):
        error = np.mean((prediction[i] - target[i]) ** 2, axis=-1) / np.mean(
            target[i] ** 2, axis=-1
        )
        cells.append(
            {
                "b": float(band),
                "nmse_mean": float(error.mean()),
                "nmse_sd": float(error.std()),
                "copy": bool(float(band).is_integer()),
            }
        )
    return cells


def examples(
    prediction: np.ndarray, target: np.ndarray, context: np.ndarray
) -> dict[str, dict]:
    shape = (len(BANDS), len(PHASES), HORIZON)
    prediction = prediction.reshape(shape)
    target = target.reshape(shape)
    context = context.reshape(len(BANDS), len(PHASES), CONTEXT)
    output = {}
    for band in EXAMPLE_BANDS:
        i = int(np.flatnonzero(band == BANDS)[0])
        output[f"{band:g}"] = {
            "context": context[i, 0].tolist(),
            "target": target[i, 0].tolist(),
            "prediction": prediction[i, 0].tolist(),
        }
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    args = parser.parse_args(argv)

    x, y = data.pure_tone_contexts(BANDS, PHASES, context=CONTEXT, horizon=HORIZON)
    output = {
        "design": {
            "bands": BANDS.tolist(),
            "n_phase": len(PHASES),
            "context": CONTEXT,
            "horizon": HORIZON,
            "batch": args.batch,
            "band_convention": "b cycles per 32 samples, natural continuation",
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "models": {},
    }
    predictions = {}
    for name in args.models.split(","):
        print(f"{name}: {len(x)} contexts", flush=True)
        started = time.time()
        model = backends.load_model(name, CONTEXT, args.batch)
        prediction = backends.forecast(
            name, model, x, batch=args.batch, horizon=HORIZON
        )
        predictions[name] = prediction
        cells = score(prediction, y)
        output["models"][name] = {
            "id": backends.MODEL_IDS[name],
            "context": CONTEXT,
            "cells": cells,
            "examples": examples(prediction, y, x),
            "seconds": time.time() - started,
        }
        print(
            f"{name}: mean NMSE {np.mean([cell['nmse_mean'] for cell in cells]):.4f} "
            f"({time.time() - started:.1f}s)",
            flush=True,
        )
        del model
        gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    forecasts = args.output.with_name("forecasts.npz")
    np.savez_compressed(forecasts, target=y, bands=BANDS, **predictions)
    print(f"wrote {args.output}")
    print(f"wrote {forecasts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
