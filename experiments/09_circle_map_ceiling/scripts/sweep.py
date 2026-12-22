"""Exp 09: Iso-spectral circle-map nonlinear phase-modulation ceiling."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np

from retrieval.backends import MODEL_IDS, forecast, load_model
from retrieval.checkpoint import cached_array
from retrieval.data import PATCH

CONTEXT = 512
HORIZON = PATCH
CARRIER = 2.37
M_GRID = (0, 1, 2, 3)
BETA_GRID = (0.15, 0.30, 0.45)
N_ROWS = 16
SEED = 2027
MAP_SEED = 2028
GAMMA_SCALE = 1.0 / 3.0
N_SPEC = 16_384
MODELS = ("timestral", "timesfm3", "chronos2", "ciproto")
BATCH = 16

OMEGA = 2.0 * math.pi * CARRIER / PATCH


def _harmonic_phases() -> np.ndarray:
    return 2.0 * math.pi * np.random.default_rng(MAP_SEED).random(int(max(M_GRID)))


def _gamma(m: int, beta: float) -> float:
    return GAMMA_SCALE * beta * OMEGA * math.sqrt(2.0 / m) if m else 0.0


def _circle_map(
    m: int,
    beta: float,
    length: int,
    n_rows: int = N_ROWS,
    seed: int = SEED,
) -> np.ndarray:
    theta = 2.0 * math.pi * np.random.default_rng(seed).random(n_rows)
    phases = _harmonic_phases()
    gamma = _gamma(m, beta)
    x = np.empty((n_rows, length), dtype=np.float64)
    for t in range(length):
        x[:, t] = np.cos(theta)
        advance = np.full(n_rows, OMEGA)
        for j in range(1, m + 1):
            advance += gamma * np.sin(j * theta + phases[j - 1])
        theta = theta + advance
    return x


def _windows(m: int, beta: float) -> tuple[np.ndarray, np.ndarray]:
    full = _circle_map(m, beta, CONTEXT + HORIZON)
    scale = math.sqrt(0.5) / np.sqrt(np.mean(full[:, :CONTEXT] ** 2, axis=1))
    full = full * scale[:, None]
    return (
        full[:, :CONTEXT].astype(np.float32),
        full[:, CONTEXT:].astype(np.float32),
    )


def _nmse_stats(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    per_row = np.mean((pred - target) ** 2, axis=1) / np.mean(target**2, axis=1)
    q25, med, q75 = np.percentile(per_row, [25, 50, 75])
    return {
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "mean": float(np.mean(per_row)),
    }


def _phase_map_diagnostics(m: int, beta: float) -> dict[str, float]:
    phases = _harmonic_phases()
    gamma = _gamma(m, beta)
    grid = np.linspace(0.0, 2.0 * math.pi, 4096, endpoint=False)
    advance = np.full_like(grid, OMEGA)
    derivative = np.ones_like(grid)
    for j in range(1, m + 1):
        advance += gamma * np.sin(j * grid + phases[j - 1])
        derivative += j * gamma * np.cos(j * grid + phases[j - 1])
    return {
        "min_phase_advance": float(advance.min()),
        "min_phase_map_derivative": float(derivative.min()),
        "rms_phase_velocity_modulation": float(
            gamma * math.sqrt(m / 2.0) if m else 0.0
        ),
        "relative_rms_modulation": float(GAMMA_SCALE * beta),
    }


def _spectral_diagnostics(m: int, beta: float) -> dict[str, float]:
    x = _circle_map(m, beta, N_SPEC)
    window = np.hanning(N_SPEC)
    power = np.abs(np.fft.rfft(x * window, axis=1)) ** 2
    freq = np.fft.rfftfreq(N_SPEC, d=1.0 / PATCH)
    halfwidth = 4.0 * PATCH / N_SPEC
    fractions, peaks = [], []
    for row in power:
        peak = freq[int(np.argmax(row))]
        band = np.abs(freq - peak) <= halfwidth
        fractions.append(float(row[band].sum() / row.sum()))
        peaks.append(float(peak))
    carrier = float(np.mean(fractions))
    return {
        "carrier_power_fraction": carrier,
        "off_carrier_power_fraction": 1.0 - carrier,
        "peak_frequency_cycles_per_patch": float(np.mean(peaks)),
        "carrier_band_halfwidth_cycles_per_patch": halfwidth,
        "n_fft_samples": N_SPEC,
    }


def _track_phase(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    amp = np.max(np.abs(x), axis=1)
    theta = np.empty_like(x)
    principal = np.arccos(np.clip(x[:, 0] / amp, -1.0, 1.0))
    theta[:, 0] = np.where(x[:, 1] < x[:, 0], principal, -principal)
    for t in range(1, x.shape[1]):
        principal = np.arccos(np.clip(x[:, t] / amp, -1.0, 1.0))
        target = theta[:, t - 1] + OMEGA
        best = None
        best_dist = None
        for base in (principal, -principal):
            k = np.round((target - base) / (2.0 * math.pi))
            candidate = base + 2.0 * math.pi * k
            dist = np.abs(candidate - target)
            if best is None:
                best, best_dist = candidate, dist
            else:
                closer = dist < best_dist
                best = np.where(closer, candidate, best)
                best_dist = np.where(closer, dist, best_dist)
        theta[:, t] = best
    cos_theta = np.cos(theta)
    amp = np.sum(x * cos_theta, axis=1) / np.sum(cos_theta**2, axis=1)
    return theta, amp


def _global_const_freq(x: np.ndarray) -> np.ndarray:
    t_fit = np.arange(CONTEXT)
    t_pred = CONTEXT + np.arange(HORIZON)
    x = np.asarray(x, dtype=np.float64)
    basis = np.stack([np.cos(OMEGA * t_fit), np.sin(OMEGA * t_fit)], axis=1)
    coef, *_ = np.linalg.lstsq(basis, x.T, rcond=None)
    pred_basis = np.stack([np.cos(OMEGA * t_pred), np.sin(OMEGA * t_pred)], axis=1)
    return (pred_basis @ coef).T


def _linear_phase_fit(x: np.ndarray, start: int, n_fit: int) -> np.ndarray:
    theta, amp = _track_phase(x)
    t_fit = np.arange(start, start + n_fit, dtype=np.float64)
    mean_t = t_fit.mean()
    segment = theta[:, start : start + n_fit]
    slope = ((segment - segment.mean(axis=1, keepdims=True)) * (t_fit - mean_t)).sum(
        axis=1
    ) / ((t_fit - mean_t) ** 2).sum()
    intercept = segment.mean(axis=1) - slope * mean_t
    t_pred = np.arange(CONTEXT, CONTEXT + HORIZON, dtype=np.float64)
    return amp[:, None] * np.cos(intercept[:, None] + slope[:, None] * t_pred[None, :])


def _local_const_freq(x: np.ndarray) -> np.ndarray:
    return _linear_phase_fit(x, CONTEXT - 2 * PATCH, 2 * PATCH)


def _global_linear_phase(x: np.ndarray) -> np.ndarray:
    return _linear_phase_fit(x, 0, CONTEXT)


def _harmonic_oracle(x: np.ndarray, m: int) -> np.ndarray:
    theta, amp = _track_phase(x)
    dtheta = theta[:, 1:CONTEXT] - theta[:, : CONTEXT - 1]
    features = []
    for j in range(1, m + 1):
        features.append(np.sin(j * theta[:, : CONTEXT - 1]))
        features.append(np.cos(j * theta[:, : CONTEXT - 1]))
    design = np.stack([np.ones_like(dtheta), *features], axis=-1)
    coef, *_ = np.linalg.lstsq(
        design.reshape(-1, 1 + 2 * m), dtheta.reshape(-1), rcond=None
    )
    current = theta[:, CONTEXT - 1].copy()
    pred = np.empty((len(x), HORIZON), dtype=np.float64)
    for h in range(HORIZON):
        advance = np.full(len(x), coef[0])
        for j in range(1, m + 1):
            advance += coef[2 * j - 1] * np.sin(j * current)
            advance += coef[2 * j] * np.cos(j * current)
        current = current + advance
        pred[:, h] = amp * np.cos(current)
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("outputs/sweep.json"))
    args = parser.parse_args()
    cache_dir = args.output.parent / "cells"

    windows = {(m, beta): _windows(m, beta) for m in M_GRID for beta in BETA_GRID}
    base_x = windows[(0, BETA_GRID[0])][0]
    m0_diff = max(
        float(np.max(np.abs(windows[(0, beta)][0] - base_x))) for beta in BETA_GRID[1:]
    )
    assert m0_diff == 0.0, f"m=0 differs across beta: {m0_diff}"

    output: dict[str, object] = {
        "design": {
            "carrier_cycles_per_patch": CARRIER,
            "carrier_angular_frequency": OMEGA,
            "patch": PATCH,
            "context": CONTEXT,
            "horizon": HORIZON,
            "m_grid": list(M_GRID),
            "beta_grid": list(BETA_GRID),
            "gamma_scale": GAMMA_SCALE,
            "harmonic_phases": _harmonic_phases().tolist(),
            "n_rows": N_ROWS,
            "seed": SEED,
            "map_seed": MAP_SEED,
            "models": {name: MODEL_IDS[name] for name in MODELS},
            "phase_update": (
                "theta(t+1)=theta(t)+omega+gamma*sum_{j=1..m} "
                "sin(j*theta(t)+phi_j), gamma=gamma_scale*beta*omega*sqrt(2/m)"
            ),
            "m0_across_beta_max_abs_diff": m0_diff,
            "metric": "per-row NMSE=mean((pred-target)^2)/mean(target^2)",
            "carrier_band": (
                "Hann-windowed 16384-sample FFT, power within +/-4 bins of "
                "realized peak"
            ),
        },
        "cells": {},
    }
    cells = output["cells"]
    assert isinstance(cells, dict)

    for m in M_GRID:
        for beta in BETA_GRID:
            key = f"m{m}_beta{beta:.2f}"
            x, y = windows[(m, beta)]
            map_diag = _phase_map_diagnostics(m, beta)
            assert map_diag["min_phase_advance"] > 0.0
            assert map_diag["min_phase_map_derivative"] > 0.0
            spectral = _spectral_diagnostics(m, beta)
            assert m == 0 or spectral["carrier_power_fraction"] > 0.95
            x64 = x.astype(np.float64)
            y64 = y.astype(np.float64)
            cells[key] = {
                "m": m,
                "beta": float(beta),
                "phase_map": map_diag,
                "spectral": spectral,
                "baselines": {
                    "harmonic_oracle": _nmse_stats(_harmonic_oracle(x64, m), y64),
                    "local_const_freq": _nmse_stats(_local_const_freq(x64), y64),
                    "global_const_freq": _nmse_stats(_global_const_freq(x64), y64),
                    "global_linear_phase": _nmse_stats(_global_linear_phase(x64), y64),
                },
                "models": {},
            }
            print(
                f"{key}: carrier={spectral['carrier_power_fraction']:.4f} "
                f"oracle={cells[key]['baselines']['harmonic_oracle']['median']:.6f} "
                f"local={cells[key]['baselines']['local_const_freq']['median']:.4f}",
                flush=True,
            )

    for name in MODELS:
        print(f"loading {name}", flush=True)
        model = load_model(name, CONTEXT, BATCH)
        for m in M_GRID:
            for beta in BETA_GRID:
                key = f"m{m}_beta{beta:.2f}"
                x, y = windows[(m, beta)]
                pred = cached_array(
                    cache_dir,
                    f"{name}_{key}",
                    lambda name=name, model=model, x=x: forecast(
                        name, model, x, batch=BATCH, horizon=HORIZON
                    ),
                )
                stats = _nmse_stats(pred, y)
                cells[key]["models"][name] = stats
                print(
                    f"  {key} {name}: median={stats['median']:.5f}",
                    flush=True,
                )
        del model
        gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
