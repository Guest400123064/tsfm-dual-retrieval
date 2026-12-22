"""Exp 05: cold-start L=1 basin width, harmonic contagion, and reversible dithering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from retrieval.backends import forecast, load_model
from retrieval.data import PATCH, phase_grid
from retrieval.dither import dither_forecast
from retrieval.motifs import motif

CONTEXT = 512
HORIZON = PATCH
N_SEEDS = 16
SEED = 42
AR_BURN_IN = 500


def _nmse_stats(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    per_row = np.mean((pred - target) ** 2, axis=1) / np.mean(target**2, axis=1)
    q25, med, q75 = np.percentile(per_row, [25, 50, 75])
    return {"median": float(med), "q25": float(q25), "q75": float(q75)}


def _unit_rows_ctx(x: np.ndarray, ctx_len: int | None = None) -> np.ndarray:
    ref = x if ctx_len is None else x[:, :ctx_len]
    mu = ref.mean(axis=1, keepdims=True)
    sd = ref.std(axis=1, keepdims=True)
    return (x - mu) / sd


def _band_proj(y: np.ndarray, band: float) -> np.ndarray:
    u = np.arange(y.shape[1], dtype=np.float64)
    basis = np.stack(
        [
            np.cos(2.0 * np.pi * band * u / PATCH),
            np.sin(2.0 * np.pi * band * u / PATCH),
        ],
        axis=1,
    )
    coef, *_ = np.linalg.lstsq(basis, y.T, rcond=None)
    return (basis @ coef).T


def _adj_patch_diff(x_ctx: np.ndarray) -> float:
    patches = x_ctx.reshape(len(x_ctx), -1, PATCH)
    diffs = patches[:, 1:, :] - patches[:, :-1, :]
    rms_diff = np.sqrt(np.mean(diffs**2, axis=(1, 2)))
    ctx_std = np.std(x_ctx, axis=1)
    return float(np.median(rms_diff / np.maximum(ctx_std, 1e-8)))


def _eval_harmonic(
    model,
    full_sig: np.ndarray,
    b1: float,
    c1: np.ndarray,
    b2: float | None = None,
    c2: np.ndarray | None = None,
    mix_ref: np.ndarray | None = None,
) -> dict[str, object]:
    x = full_sig[:, :CONTEXT].astype(np.float32)
    y = full_sig[:, CONTEXT:].astype(np.float32)
    pred = forecast("timestral", model, x, batch=N_SEEDS, horizon=HORIZON)

    p1 = _band_proj(pred, b1)
    y1 = c1[:, CONTEXT:]
    amp1 = float(np.median(np.sqrt(np.mean(p1**2, axis=1) / np.mean(y1**2, axis=1))))
    out: dict[str, object] = {
        "vs_total": _nmse_stats(pred, y),
        "b1_err": _nmse_stats(p1, y1),
        "b1_amp": amp1,
    }
    if b2 is not None and c2 is not None:
        p2 = _band_proj(pred, b2)
        y2 = c2[:, CONTEXT:]
        amp2 = float(
            np.median(np.sqrt(np.mean(p2**2, axis=1) / np.mean(y2**2, axis=1)))
        )
        resid = pred - p1 - p2
        oob = float(np.median(np.mean(resid**2, axis=1) / np.mean(y**2, axis=1)))
        out["b2_err"] = _nmse_stats(p2, y2)
        out["b2_amp"] = amp2
        out["oob"] = oob
    if mix_ref is not None:
        out["vs_mix"] = _nmse_stats(pred, mix_ref[:, CONTEXT:].astype(np.float32))
    return out


def _eval_noise(
    model,
    full_clean: np.ndarray,
    full_pert: np.ndarray,
) -> dict[str, dict[str, float]]:
    x = (full_clean + full_pert)[:, :CONTEXT].astype(np.float32)
    y_clean = full_clean[:, CONTEXT:].astype(np.float32)
    y_total = (full_clean + full_pert)[:, CONTEXT:].astype(np.float32)
    pred = forecast("timestral", model, x, batch=N_SEEDS, horizon=HORIZON)
    return {
        "vs_clean": _nmse_stats(pred, y_clean),
        "vs_total": _nmse_stats(pred, y_total),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model = load_model("timestral", context=CONTEXT)
    rng = np.random.default_rng(SEED)
    total = CONTEXT + HORIZON
    t = np.arange(total)
    # Deterministic phase grid matching Exp 00/01/03 for primary components.
    phi = phase_grid(N_SEEDS)[:, None]
    phi2 = rng.uniform(0.0, 2.0 * np.pi, (N_SEEDS, 1))

    s_b4 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 4.0 * t / PATCH + phi)
    s_b425 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 4.25 * t / PATCH + phi)
    s_b7 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 7.0 * t / PATCH + phi2)
    s_b15 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 15.0 * t / PATCH + phi2)
    s_b037 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 0.37 * t / PATCH + phi)
    s_b002 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 0.02 * t / PATCH + phi)
    zeros = np.zeros_like(s_b4)

    p1 = _unit_rows_ctx(rng.standard_normal((N_SEEDS, PATCH)))
    rep1 = np.tile(p1, (1, total // PATCH))
    iid_base = _unit_rows_ctx(rng.standard_normal((N_SEEDS, total)), ctx_len=CONTEXT)
    ramp_1d = t / CONTEXT - 0.5
    ramp = np.broadcast_to(
        (ramp_1d / np.std(ramp_1d[:CONTEXT]))[None, :], (N_SEEDS, total)
    )

    # Part A: Orthogonal-projection harmonic contagion + rescue
    print("running part A: harmonic contagion (orthogonal projection)")
    mix_b4_b7 = 0.7 * s_b4 + 0.3 * s_b7
    mix_b4_b15 = 0.7 * s_b4 + 0.3 * s_b15
    mix_b425_b7 = 0.7 * s_b425 + 0.3 * s_b7
    mix_b425_b15 = 0.7 * s_b425 + 0.3 * s_b15

    harmonic_contagion = {
        "1.0b4_alone": _eval_harmonic(model, s_b4, 4.0, s_b4),
        "0.7b4_alone": _eval_harmonic(model, 0.7 * s_b4, 4.0, 0.7 * s_b4),
        "0.7b4.25_alone": _eval_harmonic(model, 0.7 * s_b425, 4.25, 0.7 * s_b425),
        "0.3b7_alone": _eval_harmonic(model, 0.3 * s_b7, 7.0, 0.3 * s_b7),
        "0.3b15_alone": _eval_harmonic(model, 0.3 * s_b15, 15.0, 0.3 * s_b15),
        "0.7b4+0.3b7": _eval_harmonic(
            model, mix_b4_b7, 4.0, 0.7 * s_b4, 7.0, 0.3 * s_b7
        ),
        "0.7b4+0.3b15": _eval_harmonic(
            model, mix_b4_b15, 4.0, 0.7 * s_b4, 15.0, 0.3 * s_b15
        ),
        "0.7b4.25+0.3b7": _eval_harmonic(
            model, mix_b425_b7, 4.25, 0.7 * s_b425, 7.0, 0.3 * s_b7
        ),
        "0.7b4.25+0.3b15": _eval_harmonic(
            model, mix_b425_b15, 4.25, 0.7 * s_b425, 15.0, 0.3 * s_b15
        ),
        "mix_plus_0.05_iid": _eval_harmonic(
            model,
            mix_b4_b15 + 0.05 * iid_base,
            4.0,
            0.7 * s_b4,
            15.0,
            0.3 * s_b15,
            mix_ref=mix_b4_b15,
        ),
        "mix_plus_0.15_iid": _eval_harmonic(
            model,
            mix_b4_b15 + 0.15 * iid_base,
            4.0,
            0.7 * s_b4,
            15.0,
            0.3 * s_b15,
            mix_ref=mix_b4_b15,
        ),
        "mix_plus_0.05_b037": _eval_harmonic(
            model,
            mix_b4_b15 + 0.05 * s_b037,
            4.0,
            0.7 * s_b4,
            15.0,
            0.3 * s_b15,
            mix_ref=mix_b4_b15,
        ),
        "mix_plus_0.20_b037": _eval_harmonic(
            model,
            mix_b4_b15 + 0.20 * s_b037,
            4.0,
            0.7 * s_b4,
            15.0,
            0.3 * s_b15,
            mix_ref=mix_b4_b15,
        ),
    }

    # Part B: Paired moment-matched noise (iid vs repK1 vs repK2) across 5 bases
    print("running part B: paired moment-matched noise")
    s_k4 = np.zeros((N_SEEDS, total))
    for i in range(N_SEEDS):
        w = motif("smooth", rng, n=4 * PATCH)
        s_k4[i] = np.tile(w, total // (4 * PATCH) + 1)[:total]

    # Stationary AR(1) with 500-step burn-in, standardized on context only.
    s_ar = np.zeros((N_SEEDS, total))
    for i in range(N_SEEDS):
        z = np.zeros(AR_BURN_IN + total)
        e = rng.standard_normal(AR_BURN_IN + total)
        for step in range(1, AR_BURN_IN + total):
            z[step] = 0.95 * z[step - 1] + e[step]
        seg = z[AR_BURN_IN:]
        s_ar[i] = (seg - seg[:CONTEXT].mean()) / seg[:CONTEXT].std()

    bases = {
        "b4": s_b4,
        "b4.25": s_b425,
        "b0.37": s_b037,
        "k4_smooth": s_k4,
        "ar1_0.95": s_ar,
    }
    # Paired unit-variance draws per base, rescaled across eps.
    moment_matched: dict[str, dict] = {}
    for bname, sig in bases.items():
        moment_matched[bname] = {"clean": _eval_noise(model, sig, zeros)}
        iid_u = _unit_rows_ctx(rng.standard_normal((N_SEEDS, total)), ctx_len=CONTEXT)
        rp1_u = np.tile(
            _unit_rows_ctx(rng.standard_normal((N_SEEDS, PATCH))),
            (1, total // PATCH),
        )
        rp2_u = np.tile(
            _unit_rows_ctx(rng.standard_normal((N_SEEDS, 2 * PATCH))),
            (1, total // (2 * PATCH) + 1),
        )[:, :total]
        for eps in (0.15, 0.4, 0.8):
            key = f"eps_{eps:.2f}"
            moment_matched[bname][key] = {
                "iid": _eval_noise(model, sig, eps * iid_u),
                "repK1": _eval_noise(model, sig, eps * rp1_u),
                "repK2": _eval_noise(model, sig, eps * rp2_u),
            }

    # Part C1: Cold-start basin width (with adj_patch_diff) + b=0.37 length sweep
    print("running part C1: cold-start basin width")
    basin_perts = {
        "iid": iid_base,
        "linear_ramp": ramp,
        "slow_b002": s_b002,
        "slow_b037": s_b037,
    }
    amps = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
    basin_width: dict[str, dict[str, dict]] = {}
    for pname, pert in basin_perts.items():
        basin_width[pname] = {}
        for amp in amps:
            full = rep1 + amp * pert
            x_ctx = full[:, :CONTEXT].astype(np.float32)
            pred = forecast("timestral", model, x_ctx, batch=N_SEEDS, horizon=HORIZON)
            basin_width[pname][f"{amp:.2f}"] = {
                "adj_patch_diff": _adj_patch_diff(x_ctx),
                "vs_total": _nmse_stats(pred, full[:, CONTEXT:]),
                "rep1_after_sub": _nmse_stats(
                    pred - amp * pert[:, CONTEXT:], rep1[:, CONTEXT:]
                ),
                "pred_vs_rep1": _nmse_stats(pred, rep1[:, CONTEXT:]),
            }

    print("running part C1b: b=0.37 context-length sweep")
    full037 = rep1 + 0.20 * s_b037
    slow037_length: dict[str, dict] = {}
    for n_patches in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16):
        ctx_len = n_patches * PATCH
        x_ctx = full037[:, :ctx_len].astype(np.float32)
        pred = forecast("timestral", model, x_ctx, batch=N_SEEDS, horizon=HORIZON)
        slow037_length[f"L{n_patches}"] = {
            "vs_total": _nmse_stats(pred, full037[:, ctx_len : ctx_len + HORIZON]),
            "rep1_after_sub": _nmse_stats(
                pred - 0.20 * s_b037[:, ctx_len : ctx_len + HORIZON],
                rep1[:, ctx_len : ctx_len + HORIZON],
            ),
        }

    # Part C2: Reversible parity-carrier dithering (scale_by_std=True) + ablations
    print("running part C2: reversible carrier dithering + ablations")
    dither_targets = {
        "repK1_white": rep1,
        "b7": s_b7,
        "b15": s_b15,
        "0.7b4+0.3b15": mix_b4_b15,
        "b4.25_healthy": s_b425,
    }
    eps_grid = [0.0, 0.05, 0.10, 0.15, 0.30]
    rand_patterns = _unit_rows_ctx(rng.standard_normal((N_SEEDS, PATCH)))

    def _predict(arr: np.ndarray) -> np.ndarray:
        return forecast("timestral", model, arr, batch=N_SEEDS, horizon=HORIZON)

    carrier_dither: dict[str, dict] = {}
    for kind in ("dc", "cos1", "rand"):
        carrier_dither[kind] = {}
        for tname, sig in dither_targets.items():
            carrier_dither[kind][tname] = {}
            x = sig[:, :CONTEXT].astype(np.float32)
            y = sig[:, CONTEXT:].astype(np.float32)
            pats = rand_patterns if kind == "rand" else None
            for eps in eps_grid:
                pred = dither_forecast(
                    _predict,
                    x,
                    eps=eps,
                    kind=kind,
                    patch=PATCH,
                    horizon=HORIZON,
                    scale_by_std=True,
                    patterns=pats,
                )
                carrier_dither[kind][tname][f"{eps:.2f}"] = _nmse_stats(pred, y)

    # Model-level ablations for DC carrier: recovered vs no_subtract vs wrong_sign
    # plus direct measurement of carrier pass-through gain.
    dither_ablations: dict[str, dict] = {}
    for tname in ("repK1_white", "b15", "0.7b4+0.3b15", "b4.25_healthy"):
        sig = dither_targets[tname]
        x = sig[:, :CONTEXT].astype(np.float32)
        y = sig[:, CONTEXT:].astype(np.float32)
        ctx_std = x.std(axis=1)
        dither_ablations[tname] = {}
        for eps in (0.15, 0.30):
            pred_nosub = dither_forecast(
                _predict,
                x,
                eps=eps,
                kind="dc",
                scale_by_std=True,
                subtract_sign=0.0,
            )
            # L=16 is even -> next-patch carrier sign is +1.0
            delta = (eps * ctx_std)[:, None]
            pred_rec = (pred_nosub - delta).astype(np.float32)
            pred_wrong = (pred_nosub + delta).astype(np.float32)
            # Effective DC pass-through gain = mean(pred_nosub - y) / (eps * std)
            gain = float(np.median(np.mean(pred_nosub - y, axis=1) / (eps * ctx_std)))
            dither_ablations[tname][f"{eps:.2f}"] = {
                "recovered": _nmse_stats(pred_rec, y),
                "no_subtract": _nmse_stats(pred_nosub, y),
                "wrong_sign": _nmse_stats(pred_wrong, y),
                "carrier_passthrough_gain": gain,
            }

    payload = {
        "design": {
            "model": "timestral",
            "context": CONTEXT,
            "horizon": HORIZON,
            "n_seeds": N_SEEDS,
            "seed": SEED,
            "primary_phases": "deterministic phase_grid(16)",
            "dither_scale": "scale_by_std=True (eps in units of context std)",
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "harmonic_contagion": harmonic_contagion,
        "moment_matched_noise": moment_matched,
        "basin_width": basin_width,
        "slow037_length_sweep": slow037_length,
        "carrier_dither": carrier_dither,
        "dither_ablations": dither_ablations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
