"""Raw-clock/global-resampling ECG with naive baselines and patient-wise gate CV."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import wfdb

from retrieval.backends import forecast, load_model
from retrieval.checkpoint import cached_array
from retrieval.dither import (
    adjacent_patch_cosine,
    dither_forecast,
    prefix_anchor_forecast,
)
from retrieval.motifs import seasonal_naive

DATA = Path(__file__).resolve().parent.parent / "data" / "mitdb"
RECORDS = ("100", "103", "112", "115", "121")
THRESHOLDS = (0.80, 0.85, 0.90, 0.95, 0.985)
MODEL_CONFIGS = {
    "timestral": ("dc", (0.15, 0.25, 0.50)),
    "timesfm3": ("rand", (0.50, 1.00)),
}
SEED = 42
CONTEXT = 512
HORIZON = 32


def _resample_1d(signal: np.ndarray, out_len: int) -> np.ndarray:
    xp = np.linspace(0.0, 1.0, len(signal))
    x = np.linspace(0.0, 1.0, out_len)
    return np.interp(x, xp, signal)


def _load_windows(
    windows_per_record: int, n_beats: int = 28
) -> list[tuple[str, np.ndarray, float, float]]:
    windows = []
    for name in RECORDS:
        path = DATA / name
        rec = wfdb.rdrecord(str(path))
        ann = wfdb.rdann(str(path), "atr")
        signal = rec.p_signal[:, 0].astype(np.float64)
        normal = np.isin(ann.symbol, ["N", "L", "R", "j"])
        beats = ann.sample[normal]
        median_rr = float(np.median(np.diff(beats)))
        valid = []
        index = 10
        while index + n_beats < len(beats):
            selected = beats[index : index + n_beats + 1]
            rr = np.diff(selected)
            if np.all((rr > 0.75 * median_rr) & (rr < 1.25 * median_rr)):
                valid.append(index)
                index += n_beats + 5
            else:
                index += 1
        if not valid:
            raise ValueError(f"no valid ECG windows for record {name}")
        picks = np.linspace(0, len(valid) - 1, windows_per_record, dtype=int)
        for pick in picks:
            start = valid[int(pick)]
            selected = beats[start : start + n_beats + 1]
            past_rr = float(np.median(np.diff(beats[:start])))
            segment = signal[selected[0] : selected[-1]]
            windows.append((name, segment, past_rr, float(rec.fs)))
    return windows


def _make_grid(
    windows: list[tuple[str, np.ndarray, float, float]], s_per_beat: int | None
) -> tuple[np.ndarray, np.ndarray, dict]:
    xs, ys, rates = [], [], []
    raw_rr = float(np.median([rr for _, _, rr, _ in windows]))
    context = 32 * round(raw_rr / 2) if s_per_beat is None else CONTEXT
    horizon = round(raw_rr) if s_per_beat is None else HORIZON
    for _, segment, past_rr, fs in windows:
        if s_per_beat is None:
            full = segment
            rates.append(fs)
        else:
            out_len = round(len(segment) * s_per_beat / past_rr)
            full = _resample_1d(segment, out_len)
            rates.append(fs * s_per_beat / past_rr)
        win = full[: context + horizon]
        if len(win) < context + horizon:
            raise ValueError("resampled ECG window is too short")
        mu = float(win[:context].mean())
        sd = max(float(win[:context].std()), 1e-8)
        win = (win - mu) / sd
        xs.append(win[:context])
        ys.append(win[context:])
    metadata = {
        "records": [name for name, _, _, _ in windows],
        "past_median_rr": [rr for _, _, rr, _ in windows],
        "sampling_rate_hz": rates,
        "s_per_beat": s_per_beat,
        "context": context,
        "horizon": horizon,
    }
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32), metadata


def _errors(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.mean((prediction - target) ** 2, axis=1) / np.maximum(
        np.mean(target**2, axis=1), 1e-12
    )


def _summary(values: np.ndarray, records: np.ndarray) -> dict:
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return {
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "max": float(np.max(values)),
        "per_window": values.tolist(),
        "per_record": {
            record: {
                "median": float(np.median(values[records == record])),
                "max": float(np.max(values[records == record])),
            }
            for record in sorted(set(records))
        },
    }


def _candidate_name(kind: str, threshold: float, eps: float | None = None) -> str:
    suffix = "" if eps is None else f":e{eps:g}"
    return f"{kind}:t{threshold:g}{suffix}"


def _run_dither(name, model, x, kind, eps, horizon):
    return dither_forecast(
        lambda a: forecast(name, model, a, batch=16, horizon=horizon),
        x,
        eps=eps,
        kind=kind,
        horizon=horizon,
        seed=SEED,
    )


def _cross_validate(
    candidate_errors: dict[str, dict[str, dict[str, np.ndarray]]],
    records: np.ndarray,
    model: str,
) -> dict:
    selection = candidate_errors["global_s32"][model]
    folds = []
    selected_errors = {
        grid: np.empty(len(records), dtype=np.float64) for grid in candidate_errors
    }
    for held_out in sorted(set(records)):
        test = records == held_out
        train = ~test
        scores = {}
        for name, errors in selection.items():
            scores[name] = float(
                np.mean(
                    [
                        np.median(errors[train & (records == record)])
                        for record in sorted(set(records[train]))
                    ]
                )
            )
        best = min(scores, key=scores.get)
        folds.append(
            {
                "held_out_record": held_out,
                "selected": best,
                "validation_score": scores[best],
                "test_s32_median": float(np.median(selection[best][test])),
                "test_s32_max": float(np.max(selection[best][test])),
            }
        )
        for grid in candidate_errors:
            selected_errors[grid][test] = candidate_errors[grid][model][best][test]
    return {
        "selection_grid": "global_s32",
        "validation": "leave-one-record-out; mean of per-record training medians",
        "folds": folds,
        "per_grid": {
            grid: _summary(errors, records) for grid, errors in selected_errors.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", default=",".join(MODEL_CONFIGS))
    parser.add_argument("--windows-per-record", type=int, default=4)
    args = parser.parse_args()
    model_names = [name for name in args.models.split(",") if name]
    windows = _load_windows(args.windows_per_record)
    records = np.asarray([name for name, _, _, _ in windows])
    models = {name: load_model(name) for name in model_names}
    cache = args.output.parent / "cells" / f"real_clock_W{args.windows_per_record}"
    output = {
        "design": {
            "records": list(RECORDS),
            "windows_per_record": args.windows_per_record,
            "context": CONTEXT,
            "horizon": HORIZON,
            "thresholds": list(THRESHOLDS),
            "model_configs": {
                name: {"kind": kind, "eps_grid": list(eps)}
                for name, (kind, eps) in MODEL_CONFIGS.items()
                if name in models
            },
            "resampling": (
                "one affine time axis per window; rate uses only prior RR annotations"
            ),
            "raw_clock": (
                "native 360 Hz; context/horizon are 16/1 dataset-median RR intervals"
            ),
            "seed": SEED,
        },
        "grids": {},
    }
    candidate_errors: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    specs = [("raw_native", None)] + [(f"global_s{s}", s) for s in (28, 30, 32, 34, 36)]
    for label, s_per_beat in specs:
        x, y, metadata = _make_grid(windows, s_per_beat)
        horizon = metadata["horizon"]
        cos = adjacent_patch_cosine(x)
        entry = {
            **metadata,
            "adj_cos": _summary(cos, records),
            "persistence": _summary(
                _errors(np.repeat(x[:, -1:], horizon, axis=1), y), records
            ),
        }
        naive_lag = horizon if s_per_beat is None else s_per_beat
        naive = np.stack([seasonal_naive(row, naive_lag, horizon) for row in x])
        entry["seasonal_naive"] = _summary(_errors(naive, y), records)
        entry["models"] = {}
        candidate_errors[label] = {}
        for name, model in models.items():
            kind, eps_grid = MODEL_CONFIGS[name]
            bare = cached_array(
                cache,
                f"v4_{name}_{label}_bare",
                lambda name=name, model=model, x=x, horizon=horizon: forecast(
                    name, model, x, batch=16, horizon=horizon
                ),
            )
            prefix = cached_array(
                cache,
                f"v4_{name}_{label}_prefix",
                lambda name=name, model=model, x=x, horizon=horizon: (
                    prefix_anchor_forecast(
                        lambda a: forecast(name, model, a, batch=16, horizon=horizon),
                        x,
                    )
                ),
            )
            candidates = {"bare": _errors(bare, y)}
            model_entry = {
                "bare": _summary(candidates["bare"], records),
                "prefix_ungated": _summary(_errors(prefix, y), records),
            }
            for threshold in THRESHOLDS:
                triggered = cos >= threshold
                pred = np.where(triggered[:, None], prefix, bare)
                candidates[_candidate_name("prefix", threshold)] = _errors(pred, y)
            for eps in eps_grid:
                dithered = cached_array(
                    cache,
                    f"v4_{name}_{label}_dither_e{eps:g}",
                    partial(_run_dither, name, model, x, kind, eps, horizon),
                )
                model_entry[f"dither_ungated_e{eps:g}"] = _summary(
                    _errors(dithered, y), records
                )
                for threshold in THRESHOLDS:
                    triggered = cos >= threshold
                    pred = np.where(triggered[:, None], dithered, bare)
                    candidates[_candidate_name("dither", threshold, eps)] = _errors(
                        pred, y
                    )
            entry["models"][name] = model_entry
            candidate_errors[label][name] = candidates
            print(
                f"{label:10s} {name:9s} bare={model_entry['bare']['median']:.4f} "
                f"prefix={model_entry['prefix_ungated']['median']:.4f}",
                flush=True,
            )
        output["grids"][label] = entry

    output["gate_cv"] = {
        name: _cross_validate(candidate_errors, records, name) for name in models
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
