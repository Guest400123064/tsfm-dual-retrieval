"""Stage 2: MIT-BIH alignment backfire, global and per-beat.

Global alignment resamples each record by s / median_RR (natural jitter
preserved); per-beat alignment warps every beat to exactly 32 samples via
the shipped annotations (maximal token identity, the cleanest backfire
scenario). Timestral NMSE is compared across s with and without the
de-alignment wrapper.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import wfdb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import alignment, backends, checkpoint  # noqa: E402

DATA = HERE.parent / "data" / "mitdb"
RECORDS = ("100", "103", "112", "115", "121")
S_GRID = (28, 30, 32, 34, 36)
N_CONTEXTS = 32
CONTEXT = 512
HORIZON = 32


def load_record(name: str) -> tuple[np.ndarray, np.ndarray, float]:
    record = wfdb.rdrecord(str(DATA / name))
    ann = wfdb.rdann(str(DATA / name), "atr")
    signal = record.p_signal[:, 0].astype(float)
    rr = np.diff(ann.sample)
    return signal, ann.sample, float(np.median(rr))


def contexts_for(signal: np.ndarray, rng: np.random.Generator):
    starts = rng.integers(0, len(signal) - CONTEXT - HORIZON, N_CONTEXTS)
    x = np.stack([signal[s : s + CONTEXT] for s in starts]).astype(np.float32)
    y = np.stack([signal[s + CONTEXT : s + CONTEXT + HORIZON] for s in starts]).astype(
        np.float32
    )
    return x, y


def evaluate(
    name: str,
    model,
    x: np.ndarray,
    y: np.ndarray,
    cache: Path,
    tag: str,
    batch: int,
) -> dict:
    entry = {}
    for mode in ("raw", "wrapper"):
        started = time.time()
        prediction = checkpoint.cached_array(
            cache,
            f"{name}_{tag}_{mode}",
            lambda mode=mode: (
                backends.forecast(name, model, x, batch=batch)
                if mode == "raw"
                else alignment.wrapper_forecast(
                    lambda rows: backends.forecast(name, model, rows, batch=batch), x
                )
            ),
        )
        error = ((prediction - y) ** 2).mean(axis=1) / (y**2).mean(axis=1)
        entry[mode] = {
            "nmse_median": float(np.median(error)),
            "nmse_q25": float(np.percentile(error, 25)),
            "nmse_q75": float(np.percentile(error, 75)),
        }
        print(
            f"{tag} {name} {mode}: median {entry[mode]['nmse_median']:.4f} "
            f"({time.time() - started:.1f}s)",
            flush=True,
        )
    return entry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="timestral")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--output", type=Path, default=HERE.parent / "outputs/ecg.json")
    args = parser.parse_args(argv)

    rng = np.random.default_rng(0)
    cache = args.output.parent / "cells"
    output = {"records": {}}
    name = args.model
    model = backends.load_model(name, CONTEXT, args.batch)
    for rec in RECORDS:
        signal, beats, median_rr = load_record(rec)
        entry = {"median_rr": median_rr}
        for s in S_GRID:
            warped = alignment.resample(signal[None, :], s / median_rr)[0]
            x, y = contexts_for(warped, rng)
            entry[f"global_s{s}"] = evaluate(
                name, model, x, y, cache, f"ecg{rec}_global_s{s}", args.batch
            )
        per_beat, _ = alignment.warp_beats(signal, beats)
        x, y = contexts_for(per_beat, rng)
        entry["per_beat_s32"] = evaluate(
            name, model, x, y, cache, f"ecg{rec}_perbeat_s32", args.batch
        )
        output["records"][rec] = entry

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
