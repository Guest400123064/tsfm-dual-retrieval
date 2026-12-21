"""Single-token equivalence and diagonal-only masking (Proposition 1 test)."""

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

BANDS = np.round(np.arange(0.25, 15.01, 0.25), 2)
PHASES = data.phase_grid()
HORIZON = 32
L_GRID = (1, 2, 4, 8, 16)
EXP00_FORECASTS = HERE.parents[1] / "00_copy_bands" / "outputs" / "forecasts.npz"


def contexts(n_patches: int) -> tuple[np.ndarray, np.ndarray]:
    return data.pure_tone_contexts(
        BANDS, PHASES, context=32 * n_patches, horizon=HORIZON
    )


def score(prediction: np.ndarray, target: np.ndarray) -> list[dict]:
    prediction = prediction.reshape(len(BANDS), len(PHASES), HORIZON)
    target = target.reshape(len(BANDS), len(PHASES), HORIZON)
    cells = []
    for i, band in enumerate(BANDS):
        error = np.mean((prediction[i] - target[i]) ** 2, axis=-1) / np.mean(
            target[i] ** 2, axis=-1
        )
        gains = np.asarray(
            [
                probe.khat(prediction[i, k], target[i, k], band)
                for k in range(len(PHASES))
            ]
        )
        cells.append(
            {
                "b": float(band),
                "nmse_mean": float(error.mean()),
                "nmse_sd": float(error.std()),
                "copy": bool(float(band).is_integer()),
                "khat_real": float(gains.real.mean()),
                "khat_imag": float(gains.imag.mean()),
            }
        )
    return cells


def r2_per_band(a: np.ndarray, b: np.ndarray) -> list[float]:
    """Waveform agreement per band; only meaningful where both conditions share
    the target (copy bands; rotation-band targets shift with context length)."""
    a = a.reshape(len(BANDS), -1)
    b = b.reshape(len(BANDS), -1)
    res = ((a - b) ** 2).sum(axis=1)
    tot = ((b - b.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    return (1.0 - res / tot).tolist()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--l16", type=Path, default=EXP00_FORECASTS)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    args = parser.parse_args(argv)

    l16 = np.load(args.l16)
    if not np.allclose(l16["bands"], BANDS):
        raise ValueError(f"band grid mismatch in {args.l16}")
    cache = args.output.parent / "cells"

    conditions: dict[str, dict[str, np.ndarray]] = {"timestral": {}, "ciproto": {}}
    started = time.time()

    timestral = backends.load_model("timestral", 512, args.batch)
    x, _ = contexts(1)
    conditions["timestral"]["L1"] = checkpoint.cached_array(
        cache,
        "timestral_L1",
        lambda m=timestral: backends.forecast(
            "timestral", m, x, batch=args.batch, horizon=HORIZON
        ),
    )
    print(f"timestral L1 done ({time.time() - started:.1f}s)", flush=True)
    x16, _ = contexts(16)
    conditions["timestral"]["diag"] = checkpoint.cached_array(
        cache,
        "timestral_diag",
        lambda m=timestral: backends.forecast_timestral_diagonal(
            m, x16, batch=args.batch, horizon=HORIZON
        ),
    )
    print(f"timestral diag done ({time.time() - started:.1f}s)", flush=True)
    del timestral
    gc.collect()

    ciproto = backends.load_model("ciproto", 512, args.batch)
    for n_patches in L_GRID[:-1]:
        x, _ = contexts(n_patches)
        conditions["ciproto"][f"L{n_patches}"] = checkpoint.cached_array(
            cache,
            f"ciproto_L{n_patches}",
            lambda x=x, m=ciproto: backends.forecast(
                "ciproto", m, x, batch=args.batch, horizon=HORIZON
            ),
        )
        print(f"ciproto L{n_patches} done ({time.time() - started:.1f}s)", flush=True)
    del ciproto
    gc.collect()

    conditions["timestral"]["L16"] = np.asarray(l16["timestral"])
    conditions["ciproto"]["L16"] = np.asarray(l16["ciproto"])

    output = {
        "design": {
            "bands": BANDS.tolist(),
            "n_phase": len(PHASES),
            "horizon": HORIZON,
            "l_grid": list(L_GRID),
            "l16_source": str(args.l16),
            "diag_mask": "encoder self-attention only; forecast queries attend to "
            "themselves and the final context token",
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2); "
            "khat = complex band gain; r2_vs_L16 = waveform agreement with the "
            "model's own L16 forecast (interpretable on copy bands only)",
        },
        "models": {},
    }
    predictions = {}
    for name, conds in conditions.items():
        output["models"][name] = {"conditions": {}}
        reference = conds["L16"]
        for tag, prediction in conds.items():
            n_patches = int(tag[1:]) if tag.startswith("L") else 16
            _, y = contexts(n_patches)
            output["models"][name]["conditions"][tag] = {
                "cells": score(prediction, y),
                "r2_vs_L16": r2_per_band(prediction, reference),
            }
            predictions[f"{name}_{tag}"] = prediction
        mean_nmse = {
            tag: float(np.mean([c["nmse_mean"] for c in cond["cells"]]))
            for tag, cond in output["models"][name]["conditions"].items()
        }
        print(f"{name}: {mean_nmse}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    forecasts = args.output.with_name("forecasts.npz")
    np.savez_compressed(forecasts, bands=BANDS, **predictions)
    print(f"wrote {args.output}")
    print(f"wrote {forecasts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
