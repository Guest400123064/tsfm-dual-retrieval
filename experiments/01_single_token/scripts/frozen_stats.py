"""Repeat Proposition 1 with one fixed normalization frame per series."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from sweep import BANDS, EXP00_FORECASTS, PHASES, contexts, r2_per_band, score

from retrieval import backends, checkpoint
from retrieval.io import write_json

ORIGINAL_FORECASTS = Path(__file__).resolve().parent.parent / "outputs/forecasts.npz"


def summarize(cells):
    values = np.array([cell["nmse_mean"] for cell in cells])
    copy = np.array([cell["copy"] for cell in cells])
    return {
        "copy_nmse_median": float(np.median(values[copy])),
        "rotation_nmse_median": float(np.median(values[~copy])),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--l16", type=Path, default=EXP00_FORECASTS)
    parser.add_argument("--original", type=Path, default=ORIGINAL_FORECASTS)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/frozen_stats.json")
    )
    args = parser.parse_args(argv)
    cache = args.output.parent / "cells"
    x16, target = contexts(16)
    x1 = x16[:, -32:]
    model = backends.load_model("timestral", 512, args.batch)
    predictions = {}
    specifications = {
        "frozen_L16": (x16, False, True),
        "frozen_L1": (x1, False, True),
        "frozen_diag": (x16, True, True),
        "frozen_L16_no_self": (x16, False, False),
        "frozen_L1_no_self": (x1, False, False),
        "frozen_diag_no_self": (x16, True, False),
    }
    for name, (values, diagonal, forecast_self) in specifications.items():
        compute = partial(
            backends.forecast_timestral_frozen,
            model,
            values,
            x16,
            batch=args.batch,
            horizon=32,
            diagonal=diagonal,
            forecast_self=forecast_self,
        )
        predictions[name] = checkpoint.cached_array(cache, f"timestral_{name}", compute)
        print(f"{name} done", flush=True)
    original_l16 = np.load(args.l16)
    original = np.load(args.original)
    predictions["original_L16"] = np.asarray(original_l16["timestral"])
    predictions["original_L1"] = np.asarray(original["timestral_L1"])
    predictions["original_diag"] = np.asarray(original["timestral_diag"])
    copy_rows = np.repeat([float(band).is_integer() for band in BANDS], len(PHASES))
    for suffix in ("", "_no_self"):
        np.testing.assert_allclose(
            predictions[f"frozen_L1{suffix}"],
            predictions[f"frozen_diag{suffix}"],
            rtol=1e-5,
            atol=1e-5,
        )
    np.testing.assert_allclose(
        predictions["frozen_L16_no_self"][copy_rows],
        predictions["frozen_diag_no_self"][copy_rows],
        rtol=1e-5,
        atol=1e-5,
    )

    output = {
        "design": {
            "bands": BANDS.tolist(),
            "normalization": (
                "the final causal L16 loc/scale of each series is shared by every "
                "context patch, L1 input, and forecast denormalization"
            ),
            "predictions": (
                "all bands: frozen diag = frozen L1 with matched forecast-self "
                "masking; copy: no-self L16 = no-self diag = no-self L1"
            ),
            "factorial": (
                "encoder causal/diagonal x forecast-query self on/off; removing "
                "forecast self holds the query's non-context value channel fixed"
            ),
            "postprocessing": (
                "official plus/mirrored average with signed loc; clipping, forecast "
                "caps, and multi-block refinement disabled in all frozen conditions"
            ),
            "diag_mask": (
                "encoder self-attention; forecast queries retain the last context "
                "token; "
                "no-self variants also remove the forecast query's self key"
            ),
        },
        "conditions": {},
        "equivalence": {},
    }
    forecasts = {"bands": BANDS}
    for name, prediction in predictions.items():
        condition_target = contexts(1)[1] if name == "original_L1" else target
        cells = score(prediction, condition_target)
        if name.endswith("_no_self"):
            reference_name = "frozen_L16_no_self"
        elif name.startswith("frozen"):
            reference_name = "frozen_L16"
        else:
            reference_name = "original_L16"
        reference = predictions[reference_name]
        output["conditions"][name] = {
            "cells": cells,
            "r2_copy_vs_own_L16": np.array(r2_per_band(prediction, reference))[
                [cell["copy"] for cell in cells]
            ].tolist(),
            "summary": summarize(cells),
        }
        forecasts[name] = prediction
        blocked_name = (
            "frozen_diag_no_self" if name.endswith("_no_self") else "frozen_diag"
        )
        difference = np.abs(prediction - predictions[blocked_name])
        copy = np.array([float(band).is_integer() for band in BANDS])
        output["equivalence"][name] = {
            "max_abs_all": float(difference.max()),
            "max_abs_copy": float(
                difference.reshape(len(BANDS), len(PHASES), -1)[copy].max()
            ),
        }
    write_json(args.output, output)
    forecast_path = args.output.with_name("frozen_forecasts.npz")
    np.savez_compressed(forecast_path, **forecasts)
    for name, condition in output["conditions"].items():
        print(name, condition["summary"], flush=True)
    print(f"wrote {args.output}", flush=True)
    print(f"wrote {forecast_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
